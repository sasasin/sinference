package oracle

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/tokenizer"
)

// Config holds qwen4exp model geometry loaded from Shard 1 GGUF metadata.
type Config struct {
	BlockCount    int
	ContextLength int // 262144 (native)
	D             int // 2560
	HC            int // 4
	HCD           int // 10240
	HCLR          int // 320
	VocabSize     int // 248320
	RMSNormEps    float64
	RoPEFreqBase  float64
	RoPEDim       int // 64
	FullAttnIntv  int // 4

	// GDN
	SSMGroupCount int // 16 (HK)
	SSMTimeRank   int // 48 (HV)
	SSMStateSize  int // 128 (S)
	SSMConvKernel int // 4
	SSMInnerSize  int // 6144

	// QSA
	NHead         int // 24
	NHeadKV       int // 2
	HeadDim       int // 256
	CompressRatio int // 4
	IdxHeads      int // 4
	IdxKeyDim     int // 128
	IdxTopK       int // 2048

	// MoE
	ExpertCount     int // 512
	ExpertUsedCount int // 10
	ExpertFFNDim    int // 640
	SharedFFNDim    int // 640

	// PLE (Layer 1)
	PLELayer       int // 1
	PLENGramSize   int // 3
	PLEHeadsPerNG  int // 8 (total 16)
	PLEHeadDim     int // 160
	PLEConvKernel  int // 4
	PLEEOSTokenID  int32
	PLEMultipliers []uint64
	PLEHeadSizes   []uint64
	PLEHeadOffsets []uint64
}

type tensorView struct {
	info *gguf.TensorInfo
	data []byte
}

type layerWeights struct {
	isQSA bool

	// HC attn
	hcAttnNorm   []float32
	hcAttnDown   tensorView
	hcAttnUp     tensorView
	hcAttnInject tensorView

	// HC ffn
	hcFFNNorm   []float32
	hcFFNDown   tensorView
	hcFFNUp     tensorView
	hcFFNInject tensorView

	// PLE (layer 1 only)
	hasPLE       bool
	pleKey       tensorView
	pleValue     tensorView
	pleConv1D    []float32 // [10240 * 4] decoded from BF16
	pleNormConv  []float32
	pleNormKey   []float32
	pleNormQuery []float32

	// GDN (l % 4 != 3)
	attnQKV   tensorView
	attnGate  tensorView
	ssmOut    tensorView
	ssmAlpha  tensorView
	ssmBeta   tensorView
	ssmConv1D []float32 // [10240 * 4]
	ssmA      []float32 // [48]
	ssmDtBias []float32 // [48]
	ssmNorm   []float32 // [128]

	// QSA (l % 4 == 3)
	attnQ      tensorView
	attnK      tensorView
	attnV      tensorView
	attnOutput tensorView
	attnQNorm  []float32 // [256]
	attnKNorm  []float32 // [256]
	idxQProj   tensorView
	idxKProj   tensorView
	idxQNorm   []float32 // [128]
	idxKNorm   []float32 // [128]

	// MoE
	ffnGateInp      tensorView // [2560, 512] F32
	ffnGateInpShexp []float32  // [2560] F32
	ffnGateShexp    tensorView
	ffnUpShexp      tensorView
	ffnDownShexp    tensorView

	ffnGateExps tensorView // [2560, 640, 512]
	ffnUpExps   tensorView // [2560, 640, 512]
	ffnDownExps tensorView // [640, 2560, 512]
	gateExpSz   uint64
	upExpSz     uint64
	downExpSz   uint64
}

// ESPConfig holds optional Experimental Speed Projection (Control Vector orthogonal ablation) parameters.
type ESPConfig struct {
	Enabled    bool
	FirstLayer int
	LastLayer  int
	UnitDirs   [][]float32 // [48][2560] unit vectors
	Scales     []float32   // [48] L2 norms
	Steered    []bool      // [48]
}

// Model holds read-only mmap views of Shard 1, Shard 2, Shard 3 and optional ESP control vector.
type Model struct {
	Cfg       Config
	Tokenizer *tokenizer.Tokenizer
	ESP       ESPConfig

	shard1  *gguf.File
	shard2  *gguf.File
	pleFile *gguf.File

	tokenEmbd    tensorView
	outputWeight tensorView
	outputHCNorm []float32
	outputHCDown tensorView
	outputHCUp   tensorView

	pleTableInfo *gguf.TensorInfo
	pleRowBytes  uint64
	layers       []layerWeights
}

type LoadPaths struct {
	Shard1 string
	Shard2 string
	PLE    string
	ESP    string // optional
}

func LoadModel(paths LoadPaths) (*Model, error) {
	s1, err := gguf.Open(paths.Shard1, gguf.OpenOptions{SkipLargeArrays: false, Mmap: false})
	if err != nil {
		return nil, fmt.Errorf("open shard1: %w", err)
	}
	s2, err := gguf.Open(paths.Shard2, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		_ = s1.Close()
		return nil, fmt.Errorf("open shard2: %w", err)
	}
	pleFile, err := gguf.Open(paths.PLE, gguf.OpenOptions{SkipLargeArrays: true, Mmap: false})
	if err != nil {
		_ = s1.Close()
		_ = s2.Close()
		return nil, fmt.Errorf("open ple: %w", err)
	}
	pleInfo := pleFile.TensorMap["per_layer_token_embd.weight"]
	pleRowBytes, err := gguf.ValidatePLETensor(pleInfo)
	if err != nil {
		_ = s1.Close()
		_ = s2.Close()
		_ = pleFile.Close()
		return nil, err
	}

	tok, err := tokenizer.LoadFromGGUF(s1)
	if err != nil {
		_ = s1.Close()
		_ = s2.Close()
		_ = pleFile.Close()
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}

	u64 := func(k string, def uint64) int {
		if v, ok := s1.Uint64(k); ok {
			return int(v)
		}
		return int(def)
	}
	f64 := func(k string, def float64) float64 {
		if v, ok := s1.Float64(k); ok {
			return v
		}
		return def
	}

	pleMults, ok := s1.Uint64Slice("qwen4exp.ple.layer_multipliers")
	if !ok || len(pleMults) != 3 {
		return nil, fmt.Errorf("missing qwen4exp.ple.layer_multipliers")
	}
	pleSizes, ok := s1.Uint64Slice("qwen4exp.ple.head_vocab_sizes")
	if !ok || len(pleSizes) != 16 {
		return nil, fmt.Errorf("missing qwen4exp.ple.head_vocab_sizes")
	}
	pleOffsets, ok := s1.Uint64Slice("qwen4exp.ple.head_offsets")
	if !ok || len(pleOffsets) != 16 {
		return nil, fmt.Errorf("missing qwen4exp.ple.head_offsets")
	}

	cfg := Config{
		BlockCount:      u64("qwen4exp.block_count", 48),
		ContextLength:   u64("qwen4exp.context_length", 262144),
		D:               u64("qwen4exp.embedding_length", 2560),
		HC:              u64("qwen4exp.hyper_connection.count", 4),
		HCLR:            u64("qwen4exp.hyper_connection.low_rank", 320),
		VocabSize:       tok.VocabSize(),
		RMSNormEps:      f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
		RoPEFreqBase:    f64("qwen4exp.rope.freq_base", 1e7),
		RoPEDim:         u64("qwen4exp.rope.dimension_count", 64),
		FullAttnIntv:    u64("qwen4exp.full_attention_interval", 4),
		SSMGroupCount:   u64("qwen4exp.ssm.group_count", 16),
		SSMTimeRank:     u64("qwen4exp.ssm.time_step_rank", 48),
		SSMStateSize:    u64("qwen4exp.ssm.state_size", 128),
		SSMConvKernel:   u64("qwen4exp.ssm.conv_kernel", 4),
		SSMInnerSize:    u64("qwen4exp.ssm.inner_size", 6144),
		NHead:           u64("qwen4exp.attention.head_count", 24),
		NHeadKV:         u64("qwen4exp.attention.head_count_kv", 2),
		HeadDim:         u64("qwen4exp.attention.key_length", 256),
		CompressRatio:   4,
		IdxHeads:        u64("qwen4exp.attention.indexer.head_count", 4),
		IdxKeyDim:       u64("qwen4exp.attention.indexer.key_length", 128),
		IdxTopK:         u64("qwen4exp.attention.indexer.top_k", 2048),
		ExpertCount:     u64("qwen4exp.expert_count", 512),
		ExpertUsedCount: u64("qwen4exp.expert_used_count", 10),
		ExpertFFNDim:    u64("qwen4exp.expert_feed_forward_length", 640),
		SharedFFNDim:    u64("qwen4exp.expert_shared_feed_forward_length", 640),
		PLELayer:        1,
		PLENGramSize:    u64("qwen4exp.ple.ngram_size", 3),
		PLEHeadsPerNG:   u64("qwen4exp.ple.heads_per_ngram", 8),
		PLEHeadDim:      u64("qwen4exp.embedding_length_per_layer_input", 160),
		PLEConvKernel:   u64("qwen4exp.ple.conv_kernel", 4),
		PLEEOSTokenID:   int32(u64("qwen4exp.ple.eos_token_id", 248044)),
		PLEMultipliers:  pleMults,
		PLEHeadSizes:    pleSizes,
		PLEHeadOffsets:  pleOffsets,
	}
	cfg.HCD = cfg.HC * cfg.D

	m := &Model{
		Cfg:          cfg,
		Tokenizer:    tok,
		shard1:       s1,
		shard2:       s2,
		pleFile:      pleFile,
		pleTableInfo: pleInfo,
		pleRowBytes:  pleRowBytes,
		layers:       make([]layerWeights, cfg.BlockCount),
	}

	getTV := func(name string) (tensorView, error) {
		ti, ok := s2.TensorMap[name]
		if !ok {
			return tensorView{}, fmt.Errorf("missing tensor %s", name)
		}
		raw, err := s2.RawBytes(ti)
		if err != nil {
			return tensorView{}, err
		}
		return tensorView{info: ti, data: raw}, nil
	}
	getF32 := func(name string) ([]float32, error) {
		tv, err := getTV(name)
		if err != nil {
			return nil, err
		}
		out := make([]float32, tv.info.NumElements())
		if err := quant.DequantizeRow(tv.info.Type, tv.data, out); err != nil {
			return nil, fmt.Errorf("decode %s: %w", name, err)
		}
		return out, nil
	}

	var errLoad error
	if m.tokenEmbd, errLoad = getTV("token_embd.weight"); errLoad != nil {
		m.Close()
		return nil, errLoad
	}
	if m.outputWeight, errLoad = getTV("output.weight"); errLoad != nil {
		m.Close()
		return nil, errLoad
	}
	if m.outputHCNorm, errLoad = getF32("output_hc_norm.weight"); errLoad != nil {
		m.Close()
		return nil, errLoad
	}
	if m.outputHCDown, errLoad = getTV("output_hc_down.weight"); errLoad != nil {
		m.Close()
		return nil, errLoad
	}
	if m.outputHCUp, errLoad = getTV("output_hc_up.weight"); errLoad != nil {
		m.Close()
		return nil, errLoad
	}

	for l := 0; l < cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		lw := &m.layers[l]
		lw.isQSA = (l%cfg.FullAttnIntv == cfg.FullAttnIntv-1)

		if lw.hcAttnNorm, err = getF32(p + "hc_attn_norm.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcAttnDown, err = getTV(p + "hc_attn_down.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcAttnUp, err = getTV(p + "hc_attn_up.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcAttnInject, err = getTV(p + "hc_attn_inject.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcFFNNorm, err = getF32(p + "hc_ffn_norm.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcFFNDown, err = getTV(p + "hc_ffn_down.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcFFNUp, err = getTV(p + "hc_ffn_up.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.hcFFNInject, err = getTV(p + "hc_ffn_inject.weight"); err != nil {
			m.Close()
			return nil, err
		}

		if l == cfg.PLELayer {
			lw.hasPLE = true
			if lw.pleKey, err = getTV(p + "ple_key.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.pleValue, err = getTV(p + "ple_value.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.pleConv1D, err = getF32(p + "ple_conv1d.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.pleNormConv, err = getF32(p + "ple_norm_conv.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.pleNormKey, err = getF32(p + "ple_norm_key.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.pleNormQuery, err = getF32(p + "ple_norm_query.weight"); err != nil {
				m.Close()
				return nil, err
			}
		}

		if lw.isQSA {
			if lw.attnQ, err = getTV(p + "attn_q.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnK, err = getTV(p + "attn_k.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnV, err = getTV(p + "attn_v.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnOutput, err = getTV(p + "attn_output.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnQNorm, err = getF32(p + "attn_q_norm.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnKNorm, err = getF32(p + "attn_k_norm.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.idxQProj, err = getTV(p + "indexer.q_proj.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.idxKProj, err = getTV(p + "indexer.k_proj.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.idxQNorm, err = getF32(p + "indexer.q_norm.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.idxKNorm, err = getF32(p + "indexer.k_norm.weight"); err != nil {
				m.Close()
				return nil, err
			}
		} else {
			if lw.attnQKV, err = getTV(p + "attn_qkv.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.attnGate, err = getTV(p + "attn_gate.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmOut, err = getTV(p + "ssm_out.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmAlpha, err = getTV(p + "ssm_alpha.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmBeta, err = getTV(p + "ssm_beta.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmConv1D, err = getF32(p + "ssm_conv1d.weight"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmA, err = getF32(p + "ssm_a"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmDtBias, err = getF32(p + "ssm_dt.bias"); err != nil {
				m.Close()
				return nil, err
			}
			if lw.ssmNorm, err = getF32(p + "ssm_norm.weight"); err != nil {
				m.Close()
				return nil, err
			}
		}

		// MoE
		if lw.ffnGateInp, err = getTV(p + "ffn_gate_inp.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnGateInpShexp, err = getF32(p + "ffn_gate_inp_shexp.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnGateShexp, err = getTV(p + "ffn_gate_shexp.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnUpShexp, err = getTV(p + "ffn_up_shexp.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnDownShexp, err = getTV(p + "ffn_down_shexp.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnGateExps, err = getTV(p + "ffn_gate_exps.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnUpExps, err = getTV(p + "ffn_up_exps.weight"); err != nil {
			m.Close()
			return nil, err
		}
		if lw.ffnDownExps, err = getTV(p + "ffn_down_exps.weight"); err != nil {
			m.Close()
			return nil, err
		}
		lw.gateExpSz = lw.ffnGateExps.info.SizeBytes / uint64(cfg.ExpertCount)
		lw.upExpSz = lw.ffnUpExps.info.SizeBytes / uint64(cfg.ExpertCount)
		lw.downExpSz = lw.ffnDownExps.info.SizeBytes / uint64(cfg.ExpertCount)
	}

	if paths.ESP != "" {
		if err := m.loadESP(paths.ESP, 4, 44, 1.0); err != nil {
			m.Close()
			return nil, fmt.Errorf("load ESP: %w", err)
		}
	}

	return m, nil
}

func (m *Model) loadESP(path string, firstLayer, lastLayer int, scale float64) error {
	ef, err := gguf.Open(path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return err
	}
	defer func() { _ = ef.Close() }()

	n := m.Cfg.BlockCount
	esp := ESPConfig{
		Enabled:    true,
		FirstLayer: firstLayer,
		LastLayer:  lastLayer,
		UnitDirs:   make([][]float32, n),
		Scales:     make([]float32, n),
		Steered:    make([]bool, n),
	}
	for l := firstLayer; l <= lastLayer && l < n; l++ {
		name := fmt.Sprintf("direction.%d", l)
		ti, ok := ef.TensorMap[name]
		if !ok {
			continue
		}
		raw, err := ef.RawBytes(ti)
		if err != nil {
			return err
		}
		v := make([]float32, m.Cfg.D)
		if err := quant.DequantizeRow(ti.Type, raw, v); err != nil {
			return err
		}
		var normSq float64
		for i := range v {
			d := float64(v[i]) * scale
			normSq += d * d
		}
		norm := math.Sqrt(normSq)
		if norm > 0 {
			for i := range v {
				v[i] = float32((float64(v[i]) * scale) / norm)
			}
			esp.UnitDirs[l] = v
			esp.Scales[l] = float32(norm)
			esp.Steered[l] = true
		}
	}
	m.ESP = esp
	return nil
}

func (m *Model) Close() {
	if m.shard1 != nil {
		_ = m.shard1.Close()
		m.shard1 = nil
	}
	if m.shard2 != nil {
		_ = m.shard2.Close()
		m.shard2 = nil
	}
	if m.pleFile != nil {
		_ = m.pleFile.Close()
		m.pleFile = nil
	}
}
