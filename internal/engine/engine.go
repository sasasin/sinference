package engine

import (
	"fmt"
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/oracle"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

// Options configures loading and memory budgets for the 3-tier Vulkan engine.
type Options struct {
	Shard1Path      string
	Shard2Path      string
	Shard3Path      string
	ProfilePath     string
	ESPPath         string
	KeepVRAMMiB     uint64 // VRAM headroom reserved for desktop/OS (default 2048 MiB)
	MaxVRAMSegments int    // if > 0, caps Tier 1 VRAM 512 MiB expert segments (useful for fixed-slot Gate A/B testing)
	CopyRAMExperts  bool   // if true, copies complement experts into 512 MiB off-heap mmap segments; if false, uses Shard 2 mmap zero-copy
	KVResidentCells int           // VRAM resident KV cells per QSA layer (default 32768)
	CPUWorkers      int           // physical-core AVX2 workers (0 = auto 11 on 3900XT)
	VisionGate      <-chan struct{} // optional gate waited on right before sizing Tier 1 VRAM expert segments
}

type gpuTensor struct {
	bda  uint64
	typ  gguf.TensorType
	rows uint32
	cols uint32
}

type gpuLayer struct {
	isQSA bool

	hcAttnNorm   uint64
	hcAttnDown   gpuTensor
	hcAttnUp     gpuTensor
	hcAttnInject gpuTensor

	hcFFNNorm   uint64
	hcFFNDown   gpuTensor
	hcFFNUp     gpuTensor
	hcFFNInject gpuTensor

	// PLE (layer 1 only)
	hasPLE       bool
	pleKey       gpuTensor
	pleValue     gpuTensor
	pleConv1D    []float32
	pleNormConv  []float32
	pleNormKey   []float32
	pleNormQuery []float32

	// GDN
	attnQKV   gpuTensor
	attnGate  gpuTensor
	ssmOut    gpuTensor
	ssmAlpha  gpuTensor
	ssmBeta   gpuTensor
	ssmConv1D uint64
	ssmA      uint64
	ssmDtBias uint64
	ssmNorm   uint64

	// QSA
	attnQ      gpuTensor
	attnK      gpuTensor
	attnV      gpuTensor
	attnOutput gpuTensor
	attnQNorm  uint64
	attnKNorm  uint64
	idxQProj   gpuTensor
	idxKProj   gpuTensor
	idxQNorm   []float32
	idxKNorm   []float32

	// MoE
	ffnGateInp      gpuTensor
	ffnGateInpShexp []float32
	ffnGateShexp    gpuTensor
	ffnUpShexp      gpuTensor
	ffnDownShexp    gpuTensor
}

// Metrics tracks runtime counters for /metrics and benchmarks.
type Metrics struct {
	TotalPromptTokens   atomic.Int64
	TotalGenTokens      atomic.Int64
	ExpertVRAMHits      atomic.Int64
	ExpertRAMMisses     atomic.Int64
	VRAMExpertCount     int
	RAMExpertCount      int
	VRAMExpertSegs      int
	RAMExpertSegs       int
	LoadDurationSec     float64
	VisionGateWaitSec   float64
	Phase2RAMReady      atomic.Bool
	LastPrefillTokPerS  float64
	LastDecodeTokPerS   float64
}

// SessionState holds per-conversation GPU/CPU recurrent & KV state.
type SessionState struct {
	Pos    int
	Tokens []int32
	ESPOn  bool

	// PLE 9-row conv history [9][10240]
	pleConvHist [9][]float32

	// GDN states in VRAM (36 layers)
	gdnStateBufs []*vk.Buffer // indexed by layer (nil for QSA)
	gdnHistBufs  []*vk.Buffer // [3 * 10240] F32 per GDN layer

	// QSA INT8 KV cache in VRAM (12 layers) + Block Indexer state on host
	qsaKCache []*vk.Buffer // [residentCells * 2 * 256] int8
	qsaVCache []*vk.Buffer // [residentCells * 2 * 256] int8
	qsaKScale []*vk.Buffer // [residentCells * 2] F32
	qsaVScale []*vk.Buffer // [residentCells * 2] F32
	idxKRaw   [][][]float32
	idxPooled [][][]float32
	idxDead   [][]float32

	residentCells int
}

// Engine is the 3-tier Vulkan + AVX2 + io_uring inference engine for Qwen3.8-Flash-Next UD-IQ2_XS.
type Engine struct {
	mu        sync.Mutex
	Cfg       oracle.Config
	Tokenizer *tokenizer.Tokenizer
	Metrics   Metrics

	vkCtx   *vk.Context
	cmdPool *vk.CommandPool
	cbA     *vk.CommandBuffer
	cbB     *vk.CommandBuffer
	semGPU  *vk.TimelineSemaphore
	semSeq  uint64

	cpuPool   *cpuexec.Pool
	pleReader *iouring.PLEReader

	shard1 *gguf.File
	shard2 *gguf.File
	shard3 *gguf.File

	// Pipelines
	matVecPipes  map[gguf.TensorType]*vk.ComputePipeline
	pipeHCNorm   *vk.ComputePipeline
	pipeSiLUDiv4 *vk.ComputePipeline
	pipeHCMixUp  *vk.ComputePipeline
	pipeSwiGLU   *vk.ComputePipeline
	pipeVecAdd   *vk.ComputePipeline
	pipeGDNConv  *vk.ComputePipeline
	pipeGDNL2    *vk.ComputePipeline
	pipeGDNRec   *vk.ComputePipeline
	pipeQSANorm  *vk.ComputePipeline
	pipeQSAAttn  *vk.ComputePipeline

	// VRAM buffers owned by Engine
	denseBufs  []*vk.Buffer
	vramSegs   []*VRAMSegment
	ramSegs    []*RAMSegment
	expertLocs []ExpertLoc // [48 * 512]

	// Phase 2 background RAM expansion coordination (cleanly cancelled on Close)
	locMu        sync.RWMutex
	phase2Cancel atomic.Bool
	phase2WG     sync.WaitGroup

	// LUT BDAs in VRAM
	lutXXSBDA   uint64
	lutSBDA     uint64
	lutSignsBDA uint64
	lutIQ4BDA   uint64

	// Non-layer weights
	tokenEmbdInfo *gguf.TensorInfo
	tokenEmbdData []byte
	outputWeight  gpuTensor
	outputHCNorm  uint64
	outputHCDown  gpuTensor
	outputHCUp    gpuTensor
	layers        []gpuLayer

	// ESP control vector in VRAM (optional)
	espLoaded bool
	espDirs   []uint64  // [48] BDA (0 if not steered)
	espScales []float32 // [48]

	// Reusable ReBAR scratch buffers (HOST_VISIBLE | DEVICE_LOCAL | HOST_COHERENT)
	scR        *vk.Buffer
	scXN       *vk.Buffer
	scLo       *vk.Buffer
	scUp       *vk.Buffer
	scX        *vk.Buffer
	scPrevOut  *vk.Buffer
	scPrevInj  *vk.Buffer
	scCPUMiss  *vk.Buffer
	scQKVIn    *vk.Buffer
	scQKVOut   *vk.Buffer
	scZ        *vk.Buffer
	scAlpha    *vk.Buffer
	scBeta     *vk.Buffer
	scGDNOut   *vk.Buffer
	scQFull    *vk.Buffer
	scKCur     *vk.Buffer
	scVCur     *vk.Buffer
	scQSAOut   *vk.Buffer
	scIdxQ     *vk.Buffer
	scIdxKRaw  *vk.Buffer
	scSel      *vk.Buffer
	scRouter   *vk.Buffer
	scExpGate  *vk.Buffer
	scExpUp    *vk.Buffer
	scExpHid   *vk.Buffer
	scShGate   *vk.Buffer
	scShUp     *vk.Buffer
	scShHid    *vk.Buffer
	scPLEEmb   *vk.Buffer
	scPLEKey   *vk.Buffer
	scPLEVal   *vk.Buffer
	scLogits   *vk.Buffer
	scratchAll []*vk.Buffer

	// Host mapped views of ReBAR scratch
	hR       []float32
	hX       []float32
	hCPUMiss []float32
	hIdxQ    []float32
	hIdxKRaw []float32
	hSel     []uint32
	hRouter  []float32
	hPLEEmb  []float32
	hPLEKey  []float32
	hPLEVal  []float32
	hLogits  []float32

	// Active single session (with prefix cache support)
	activeSession *SessionState
	kvResCells    int
}

func Load(opts Options) (*Engine, error) {
	tStart := time.Now()
	if opts.KeepVRAMMiB == 0 {
		opts.KeepVRAMMiB = 2048
	}
	if opts.KVResidentCells == 0 {
		opts.KVResidentCells = 32768
	}

	s1, err := gguf.Open(opts.Shard1Path, gguf.OpenOptions{SkipLargeArrays: false, Mmap: false})
	if err != nil {
		return nil, fmt.Errorf("open shard1: %w", err)
	}
	s2, err := gguf.Open(opts.Shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		s1.Close()
		return nil, fmt.Errorf("open shard2: %w", err)
	}
	s3, err := gguf.Open(opts.Shard3Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: false})
	if err != nil {
		s1.Close()
		s2.Close()
		return nil, fmt.Errorf("open shard3: %w", err)
	}
	tok, err := tokenizer.LoadFromGGUF(s1)
	if err != nil {
		s1.Close()
		s2.Close()
		s3.Close()
		return nil, err
	}

	vkCtx, err := vk.NewContext()
	if err != nil {
		s1.Close()
		s2.Close()
		s3.Close()
		return nil, fmt.Errorf("vk init: %w", err)
	}

	pleInfo := s3.TensorMap["per_layer_token_embd.weight"]
	if pleInfo == nil {
		vkCtx.Close()
		s1.Close()
		s2.Close()
		s3.Close()
		return nil, fmt.Errorf("missing per_layer_token_embd.weight")
	}
	pleReader, err := iouring.NewPLEReader(opts.Shard3Path, pleInfo.FileOffset, 90, 64)
	if err != nil {
		vkCtx.Close()
		s1.Close()
		s2.Close()
		s3.Close()
		return nil, fmt.Errorf("io_uring PLE init: %w", err)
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
	pleMults, _ := s1.Uint64Slice("qwen4exp.ple.layer_multipliers")
	pleSizes, _ := s1.Uint64Slice("qwen4exp.ple.head_vocab_sizes")
	pleOffsets, _ := s1.Uint64Slice("qwen4exp.ple.head_offsets")

	cfg := oracle.Config{
		BlockCount:      u64("qwen4exp.block_count", 48),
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

	e := &Engine{
		Cfg:        cfg,
		Tokenizer:  tok,
		vkCtx:      vkCtx,
		cpuPool:    cpuexec.NewPool(opts.CPUWorkers),
		pleReader:  pleReader,
		shard1:     s1,
		shard2:     s2,
		shard3:     s3,
		layers:     make([]gpuLayer, cfg.BlockCount),
		expertLocs: make([]ExpertLoc, cfg.BlockCount*cfg.ExpertCount),
		kvResCells: opts.KVResidentCells,
	}

	var errInit error
	if e.cmdPool, errInit = vkCtx.CreateCommandPool(); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.cbA, errInit = vkCtx.AllocCommandBuffer(e.cmdPool); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.cbB, errInit = vkCtx.AllocCommandBuffer(e.cmdPool); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.semGPU, errInit = vkCtx.CreateTimelineSemaphore(0); errInit != nil {
		e.Close()
		return nil, errInit
	}

	if err := e.compilePipelines(); err != nil {
		e.Close()
		return nil, fmt.Errorf("compile pipelines: %w", err)
	}
	if err := e.allocScratch(); err != nil {
		e.Close()
		return nil, fmt.Errorf("alloc scratch: %w", err)
	}

	uploader, err := NewStagingUploader(vkCtx)
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("staging uploader: %w", err)
	}
	defer uploader.Close()

	if err := e.uploadDenseAndLUTs(uploader, opts.ESPPath); err != nil {
		e.Close()
		return nil, fmt.Errorf("upload dense weights: %w", err)
	}

	// Create active session BEFORE expert cache allocation so GDN (108 MiB) & KV (390 MiB) VRAM is accounted for!
	sess, err := e.NewSession()
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("alloc session state: %w", err)
	}
	e.activeSession = sess

	if err := e.loadExpertsFast2Stage(uploader, opts); err != nil {
		e.Close()
		return nil, fmt.Errorf("load experts 3-tier: %w", err)
	}

	e.Metrics.LoadDurationSec = time.Since(tStart).Seconds()
	return e, nil
}

func (e *Engine) Close() {
	if e == nil {
		return
	}
	// Cancel and join Phase 2 background RAM expansion BEFORE freeing any RAM segments or files!
	e.phase2Cancel.Store(true)
	e.phase2WG.Wait()
	if e.vkCtx != nil {
		_ = e.vkCtx.DeviceWaitIdle()
	}
	if e.activeSession != nil {
		e.DestroySession(e.activeSession)
		e.activeSession = nil
	}
	for _, s := range e.ramSegs {
		s.Free()
	}
	e.ramSegs = nil
	if e.vkCtx != nil {
		for _, s := range e.vramSegs {
			e.vkCtx.DestroyBuffer(s.Buf)
		}
		e.vramSegs = nil
		for _, b := range e.denseBufs {
			e.vkCtx.DestroyBuffer(b)
		}
		e.denseBufs = nil
		for _, b := range e.scratchAll {
			e.vkCtx.DestroyBuffer(b)
		}
		e.scratchAll = nil
		for _, p := range e.matVecPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		e.vkCtx.DestroyComputePipeline(e.pipeHCNorm)
		e.vkCtx.DestroyComputePipeline(e.pipeSiLUDiv4)
		e.vkCtx.DestroyComputePipeline(e.pipeHCMixUp)
		e.vkCtx.DestroyComputePipeline(e.pipeSwiGLU)
		e.vkCtx.DestroyComputePipeline(e.pipeVecAdd)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNConv)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNL2)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNRec)
		e.vkCtx.DestroyComputePipeline(e.pipeQSANorm)
		e.vkCtx.DestroyComputePipeline(e.pipeQSAAttn)
		e.vkCtx.DestroySemaphore(e.semGPU)
		e.vkCtx.DestroyCommandPool(e.cmdPool)
		e.vkCtx.Close()
		e.vkCtx = nil
	}
	if e.cpuPool != nil {
		e.cpuPool.Close()
		e.cpuPool = nil
	}
	if e.pleReader != nil {
		e.pleReader.Close()
		e.pleReader = nil
	}
	if e.shard1 != nil {
		_ = e.shard1.Close()
	}
	if e.shard2 != nil {
		_ = e.shard2.Close()
	}
	if e.shard3 != nil {
		_ = e.shard3.Close()
	}
}

func (e *Engine) compilePipelines() error {
	e.matVecPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	types := []gguf.TensorType{
		gguf.TypeF32, gguf.TypeBF16, gguf.TypeQ8_0, gguf.TypeQ6_K,
		gguf.TypeQ5_0, gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S,
	}
	for _, tt := range types {
		p, err := e.vkCtx.CreateComputePipeline(spirv.MatVecShader(tt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("MatVec(%s): %w", tt, err)
		}
		e.matVecPipes[tt] = p
	}
	var err error
	if e.pipeHCNorm, err = e.vkCtx.CreateComputePipeline(spirv.HCWriteNormShader(), uint32(unsafe.Sizeof(spirv.HCWriteNormPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeSiLUDiv4, err = e.vkCtx.CreateComputePipeline(spirv.SiLUDiv4Shader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeHCMixUp, err = e.vkCtx.CreateComputePipeline(spirv.HCMixUpShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeSwiGLU, err = e.vkCtx.CreateComputePipeline(spirv.SwiGLUShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeVecAdd, err = e.vkCtx.CreateComputePipeline(spirv.VecAddScaledShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeGDNConv, err = e.vkCtx.CreateComputePipeline(spirv.GDNConvShader(), uint32(unsafe.Sizeof(spirv.GDNConvPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeGDNL2, err = e.vkCtx.CreateComputePipeline(spirv.GDNL2NormShader(), 16, 32); err != nil {
		return err
	}
	if e.pipeGDNRec, err = e.vkCtx.CreateComputePipeline(spirv.GDNRecurrenceShader(), uint32(unsafe.Sizeof(spirv.GDNRecurrencePushConst{})), 32); err != nil {
		return err
	}
	if e.pipeQSANorm, err = e.vkCtx.CreateComputePipeline(spirv.QSANormRoPEKVShader(), uint32(unsafe.Sizeof(spirv.QSANormRoPEKVPushConst{})), 32); err != nil {
		return err
	}
	if e.pipeQSAAttn, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionPushConst{})), 32); err != nil {
		return err
	}
	return nil
}

func (e *Engine) allocScratch() error {
	allocF32 := func(n int) (*vk.Buffer, []float32, error) {
		b, err := e.vkCtx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, unsafe.Slice((*float32)(p), n), nil
	}
	allocU32 := func(n int) (*vk.Buffer, []uint32, error) {
		b, err := e.vkCtx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, unsafe.Slice((*uint32)(p), n), nil
	}

	var err error
	if e.scR, e.hR, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scXN, _, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scLo, _, err = allocF32(e.Cfg.HCLR); err != nil {
		return err
	}
	if e.scUp, _, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scX, e.hX, err = allocF32(e.Cfg.D); err != nil {
		return err
	}
	if e.scPrevOut, _, err = allocF32(e.Cfg.D); err != nil {
		return err
	}
	if e.scPrevInj, _, err = allocF32(e.Cfg.HC); err != nil {
		return err
	}
	if e.scCPUMiss, e.hCPUMiss, err = allocF32(e.Cfg.D); err != nil {
		return err
	}
	if e.scQKVIn, _, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scQKVOut, _, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scZ, _, err = allocF32(e.Cfg.SSMInnerSize); err != nil {
		return err
	}
	if e.scAlpha, _, err = allocF32(e.Cfg.SSMTimeRank); err != nil {
		return err
	}
	if e.scBeta, _, err = allocF32(e.Cfg.SSMTimeRank); err != nil {
		return err
	}
	if e.scGDNOut, _, err = allocF32(e.Cfg.SSMInnerSize); err != nil {
		return err
	}
	if e.scQFull, _, err = allocF32(e.Cfg.NHead * e.Cfg.HeadDim * 2); err != nil {
		return err
	}
	if e.scKCur, _, err = allocF32(e.Cfg.NHeadKV * e.Cfg.HeadDim); err != nil {
		return err
	}
	if e.scVCur, _, err = allocF32(e.Cfg.NHeadKV * e.Cfg.HeadDim); err != nil {
		return err
	}
	if e.scQSAOut, _, err = allocF32(e.Cfg.NHead * e.Cfg.HeadDim); err != nil {
		return err
	}
	if e.scIdxQ, e.hIdxQ, err = allocF32(e.Cfg.IdxHeads * e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scIdxKRaw, e.hIdxKRaw, err = allocF32(e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scSel, e.hSel, err = allocU32(e.Cfg.IdxTopK + 16); err != nil {
		return err
	}
	if e.scRouter, e.hRouter, err = allocF32(e.Cfg.ExpertCount); err != nil {
		return err
	}
	if e.scExpGate, _, err = allocF32(e.Cfg.ExpertFFNDim); err != nil {
		return err
	}
	if e.scExpUp, _, err = allocF32(e.Cfg.ExpertFFNDim); err != nil {
		return err
	}
	if e.scExpHid, _, err = allocF32(e.Cfg.ExpertFFNDim); err != nil {
		return err
	}
	if e.scShGate, _, err = allocF32(e.Cfg.SharedFFNDim); err != nil {
		return err
	}
	if e.scShUp, _, err = allocF32(e.Cfg.SharedFFNDim); err != nil {
		return err
	}
	if e.scShHid, _, err = allocF32(e.Cfg.SharedFFNDim); err != nil {
		return err
	}
	if e.scPLEEmb, e.hPLEEmb, err = allocF32(e.Cfg.D); err != nil {
		return err
	}
	if e.scPLEKey, e.hPLEKey, err = allocF32(e.Cfg.HCD); err != nil {
		return err
	}
	if e.scPLEVal, e.hPLEVal, err = allocF32(e.Cfg.D); err != nil {
		return err
	}
	if e.scLogits, e.hLogits, err = allocF32(e.Cfg.VocabSize); err != nil {
		return err
	}
	return nil
}

// uploadDenseAndLUTs packs all dense weights (~3.60 GiB + 521 MiB lm_head) into 512 MiB DEVICE_LOCAL slabs.
func (e *Engine) uploadDenseAndLUTs(uploader *StagingUploader, espPath string) error {
	var curSlab *vk.Buffer
	var curOff uint64
	const slabSz = SegmentBytes

	allocInSlab := func(data []byte) (uint64, error) {
		need := align64(uint64(len(data)))
		if curSlab == nil || curOff+need > slabSz {
			sz := uint64(slabSz)
			if need > sz {
				sz = need
			}
			b, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
			if err != nil {
				b, err = e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
				if err != nil {
					return 0, err
				}
			}
			e.denseBufs = append(e.denseBufs, b)
			curSlab = b
			curOff = 0
		}
		off := curOff
		if err := uploader.Upload(curSlab, off, data); err != nil {
			return 0, err
		}
		curOff += need
		return curSlab.BDA + off, nil
	}

	// Upload quantization LUTs
	var err error
	if e.lutXXSBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8)); err != nil {
		return err
	}
	if e.lutSBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8)); err != nil {
		return err
	}
	if e.lutSignsBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128)); err != nil {
		return err
	}
	if e.lutIQ4BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16)); err != nil {
		return err
	}

	uploadTensor := func(name string) (gpuTensor, error) {
		ti, ok := e.shard2.TensorMap[name]
		if !ok {
			return gpuTensor{}, fmt.Errorf("missing tensor %s", name)
		}
		raw, err := e.shard2.RawBytes(ti)
		if err != nil {
			return gpuTensor{}, err
		}
		bda, err := allocInSlab(raw)
		if err != nil {
			return gpuTensor{}, err
		}
		cols := uint32(ti.Dims[0])
		rows := uint32(1)
		if len(ti.Dims) > 1 {
			rows = uint32(ti.Dims[1])
		}
		return gpuTensor{bda: bda, typ: ti.Type, rows: rows, cols: cols}, nil
	}

	decodeHostF32 := func(name string) ([]float32, error) {
		ti, ok := e.shard2.TensorMap[name]
		if !ok {
			return nil, fmt.Errorf("missing tensor %s", name)
		}
		raw, err := e.shard2.RawBytes(ti)
		if err != nil {
			return nil, err
		}
		out := make([]float32, ti.NumElements())
		if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
			return nil, err
		}
		return out, nil
	}

	// Keep token_embd on host mmap (single-row IQ4_XS decode is < 2 us)
	e.tokenEmbdInfo = e.shard2.TensorMap["token_embd.weight"]
	if e.tokenEmbdInfo == nil {
		return fmt.Errorf("missing token_embd.weight")
	}
	if e.tokenEmbdData, err = e.shard2.RawBytes(e.tokenEmbdInfo); err != nil {
		return err
	}

	if e.outputWeight, err = uploadTensor("output.weight"); err != nil {
		return err
	}
	tOutNorm, err := uploadTensor("output_hc_norm.weight")
	if err != nil {
		return err
	}
	e.outputHCNorm = tOutNorm.bda
	if e.outputHCDown, err = uploadTensor("output_hc_down.weight"); err != nil {
		return err
	}
	if e.outputHCUp, err = uploadTensor("output_hc_up.weight"); err != nil {
		return err
	}

	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		gl := &e.layers[l]
		gl.isQSA = (l%e.Cfg.FullAttnIntv == e.Cfg.FullAttnIntv-1)

		var gt gpuTensor
		if gt, err = uploadTensor(p + "hc_attn_norm.weight"); err != nil {
			return err
		}
		gl.hcAttnNorm = gt.bda
		if gl.hcAttnDown, err = uploadTensor(p + "hc_attn_down.weight"); err != nil {
			return err
		}
		if gl.hcAttnUp, err = uploadTensor(p + "hc_attn_up.weight"); err != nil {
			return err
		}
		if gl.hcAttnInject, err = uploadTensor(p + "hc_attn_inject.weight"); err != nil {
			return err
		}
		if gt, err = uploadTensor(p + "hc_ffn_norm.weight"); err != nil {
			return err
		}
		gl.hcFFNNorm = gt.bda
		if gl.hcFFNDown, err = uploadTensor(p + "hc_ffn_down.weight"); err != nil {
			return err
		}
		if gl.hcFFNUp, err = uploadTensor(p + "hc_ffn_up.weight"); err != nil {
			return err
		}
		if gl.hcFFNInject, err = uploadTensor(p + "hc_ffn_inject.weight"); err != nil {
			return err
		}

		if l == e.Cfg.PLELayer {
			gl.hasPLE = true
			if gl.pleKey, err = uploadTensor(p + "ple_key.weight"); err != nil {
				return err
			}
			if gl.pleValue, err = uploadTensor(p + "ple_value.weight"); err != nil {
				return err
			}
			if gl.pleConv1D, err = decodeHostF32(p + "ple_conv1d.weight"); err != nil {
				return err
			}
			if gl.pleNormConv, err = decodeHostF32(p + "ple_norm_conv.weight"); err != nil {
				return err
			}
			if gl.pleNormKey, err = decodeHostF32(p + "ple_norm_key.weight"); err != nil {
				return err
			}
			if gl.pleNormQuery, err = decodeHostF32(p + "ple_norm_query.weight"); err != nil {
				return err
			}
		}

		if gl.isQSA {
			if gl.attnQ, err = uploadTensor(p + "attn_q.weight"); err != nil {
				return err
			}
			if gl.attnK, err = uploadTensor(p + "attn_k.weight"); err != nil {
				return err
			}
			if gl.attnV, err = uploadTensor(p + "attn_v.weight"); err != nil {
				return err
			}
			if gl.attnOutput, err = uploadTensor(p + "attn_output.weight"); err != nil {
				return err
			}
			if gt, err = uploadTensor(p + "attn_q_norm.weight"); err != nil {
				return err
			}
			gl.attnQNorm = gt.bda
			if gt, err = uploadTensor(p + "attn_k_norm.weight"); err != nil {
				return err
			}
			gl.attnKNorm = gt.bda
			if gl.idxQProj, err = uploadTensor(p + "indexer.q_proj.weight"); err != nil {
				return err
			}
			if gl.idxKProj, err = uploadTensor(p + "indexer.k_proj.weight"); err != nil {
				return err
			}
			if gl.idxQNorm, err = decodeHostF32(p + "indexer.q_norm.weight"); err != nil {
				return err
			}
			if gl.idxKNorm, err = decodeHostF32(p + "indexer.k_norm.weight"); err != nil {
				return err
			}
		} else {
			if gl.attnQKV, err = uploadTensor(p + "attn_qkv.weight"); err != nil {
				return err
			}
			if gl.attnGate, err = uploadTensor(p + "attn_gate.weight"); err != nil {
				return err
			}
			if gl.ssmOut, err = uploadTensor(p + "ssm_out.weight"); err != nil {
				return err
			}
			if gl.ssmAlpha, err = uploadTensor(p + "ssm_alpha.weight"); err != nil {
				return err
			}
			if gl.ssmBeta, err = uploadTensor(p + "ssm_beta.weight"); err != nil {
				return err
			}
			if gt, err = uploadTensor(p + "ssm_conv1d.weight"); err != nil {
				return err
			}
			gl.ssmConv1D = gt.bda
			if gt, err = uploadTensor(p + "ssm_a"); err != nil {
				return err
			}
			gl.ssmA = gt.bda
			if gt, err = uploadTensor(p + "ssm_dt.bias"); err != nil {
				return err
			}
			gl.ssmDtBias = gt.bda
			if gt, err = uploadTensor(p + "ssm_norm.weight"); err != nil {
				return err
			}
			gl.ssmNorm = gt.bda
		}

		if gl.ffnGateInp, err = uploadTensor(p + "ffn_gate_inp.weight"); err != nil {
			return err
		}
		if gl.ffnGateInpShexp, err = decodeHostF32(p + "ffn_gate_inp_shexp.weight"); err != nil {
			return err
		}
		if gl.ffnGateShexp, err = uploadTensor(p + "ffn_gate_shexp.weight"); err != nil {
			return err
		}
		if gl.ffnUpShexp, err = uploadTensor(p + "ffn_up_shexp.weight"); err != nil {
			return err
		}
		if gl.ffnDownShexp, err = uploadTensor(p + "ffn_down_shexp.weight"); err != nil {
			return err
		}
	}

	// Optional ESP control vector (layers 4..44)
	e.espDirs = make([]uint64, e.Cfg.BlockCount)
	e.espScales = make([]float32, e.Cfg.BlockCount)
	if espPath != "" {
		ef, err := gguf.Open(espPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
		if err != nil {
			return fmt.Errorf("open ESP %s: %w", espPath, err)
		}
		defer ef.Close()
		for l := 4; l <= 44 && l < e.Cfg.BlockCount; l++ {
			ti := ef.TensorMap[fmt.Sprintf("direction.%d", l)]
			if ti == nil {
				continue
			}
			raw, err := ef.RawBytes(ti)
			if err != nil {
				return err
			}
			v := make([]float32, e.Cfg.D)
			if err := quant.DequantizeRow(ti.Type, raw, v); err != nil {
				return err
			}
			var nsq float64
			for _, x := range v {
				nsq += float64(x) * float64(x)
			}
			norm := math.Sqrt(nsq)
			if norm > 0 {
				for i := range v {
					v[i] = float32(float64(v[i]) / norm)
				}
				bda, err := allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
				if err != nil {
					return err
				}
				e.espDirs[l] = bda
				e.espScales[l] = float32(norm)
			}
		}
		e.espLoaded = true
	}

	return nil
}

// loadExperts3Tier loads experts into Tier 1 (Discrete 512 MiB BDA VRAM segments) and Tier 2 (Off-Heap mmap Complement Pool).
func (e *Engine) loadExperts3Tier(uploader *StagingUploader, opts Options) error {
	profile, err := LoadExpertProfile(opts.ProfilePath, e.Cfg.BlockCount, e.Cfg.ExpertCount)
	if err != nil {
		return err
	}

	// Query free VRAM budget to determine number of 512 MiB Tier 1 VRAM segments
	budgets, err := e.vkCtx.QueryMemoryBudget()
	if err != nil {
		return err
	}
	availVRAM := uint64(0)
	if len(budgets) > 1 && budgets[1].Budget > budgets[1].Usage {
		availVRAM = budgets[1].Budget - budgets[1].Usage
	}
	keepBytes := opts.KeepVRAMMiB * (1 << 20)
	maxSegs := 0
	if availVRAM > keepBytes {
		maxSegs = int((availVRAM - keepBytes) / SegmentBytes)
	}
	if opts.MaxVRAMSegments > 0 && maxSegs > opts.MaxVRAMSegments {
		maxSegs = opts.MaxVRAMSegments
	}

	// Pre-resolve shard2 slices for all 48 layers' expert tensors
	type layerExpRaw struct {
		gType, dType    gguf.TensorType
		gRaw, uRaw, dRaw []byte
		gSz, uSz, dSz   uint64
	}
	lRaw := make([]layerExpRaw, e.Cfg.BlockCount)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		gTi := e.shard2.TensorMap[p+"ffn_gate_exps.weight"]
		uTi := e.shard2.TensorMap[p+"ffn_up_exps.weight"]
		dTi := e.shard2.TensorMap[p+"ffn_down_exps.weight"]
		gRaw, _ := e.shard2.RawBytes(gTi)
		uRaw, _ := e.shard2.RawBytes(uTi)
		dRaw, _ := e.shard2.RawBytes(dTi)
		lRaw[l] = layerExpRaw{
			gType: gTi.Type, dType: dTi.Type,
			gRaw: gRaw, uRaw: uRaw, dRaw: dRaw,
			gSz: gTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			uSz: uTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			dSz: dTi.SizeBytes / uint64(e.Cfg.ExpertCount),
		}
	}

	// Fill Tier 1 VRAM segments in profile hotness order, batching uploads into 64 MiB host chunk for speed
	var curVRAM *VRAMSegment
	hostPack := make([]byte, 64<<20)
	packBaseOff := uint64(0)
	packLen := uint64(0)
	flushPack := func() error {
		if packLen == 0 || curVRAM == nil {
			return nil
		}
		if err := uploader.Upload(curVRAM.Buf, packBaseOff, hostPack[:packLen]); err != nil {
			return err
		}
		packLen = 0
		return nil
	}

	var curRAM *RAMSegment
	vramCount := 0
	ramCount := 0

	for _, pe := range profile {
		l := int(pe.Layer)
		eid := uint64(pe.Expert)
		flat := l*e.Cfg.ExpertCount + int(eid)
		lr := &lRaw[l]

		gOff := eid * lr.gSz
		uOff := eid * lr.uSz
		dOff := eid * lr.dSz
		gBytes := lr.gRaw[gOff : gOff+lr.gSz]
		uBytes := lr.uRaw[uOff : uOff+lr.uSz]
		dBytes := lr.dRaw[dOff : dOff+lr.dSz]

		aG := align64(lr.gSz)
		aU := align64(lr.uSz)
		aD := align64(lr.dSz)
		blobSz := aG + aU + aD

		placedVRAM := false
		if maxSegs > 0 {
			if curVRAM == nil || curVRAM.Used+blobSz > SegmentBytes {
				if err := flushPack(); err != nil {
					return err
				}
				if len(e.vramSegs) < maxSegs {
					b, err := e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
					if err != nil {
						b, err = e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
					}
					if err == nil {
						curVRAM = &VRAMSegment{Buf: b}
						e.vramSegs = append(e.vramSegs, curVRAM)
						packBaseOff = 0
						packLen = 0
					}
				}
			}
			if curVRAM != nil && curVRAM.Used+blobSz <= SegmentBytes {
				if packLen+blobSz > uint64(len(hostPack)) {
					if err := flushPack(); err != nil {
						return err
					}
					packBaseOff = curVRAM.Used
				}
				segOff := curVRAM.Used
				copy(hostPack[packLen:packLen+lr.gSz], gBytes)
				copy(hostPack[packLen+aG:packLen+aG+lr.uSz], uBytes)
				copy(hostPack[packLen+aG+aU:packLen+aG+aU+lr.dSz], dBytes)
				packLen += blobSz
				curVRAM.Used += blobSz

				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierVRAM,
					SegIdx:   len(e.vramSegs) - 1,
					Offset:   segOff,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					BDAGate:  curVRAM.Buf.BDA + segOff,
					BDAUp:    curVRAM.Buf.BDA + segOff + aG,
					BDADown:  curVRAM.Buf.BDA + segOff + aG + aU,
				}
				vramCount++
				placedVRAM = true
			}
		}

		if !placedVRAM {
			if opts.CopyRAMExperts {
				if curRAM == nil || curRAM.Used+blobSz > SegmentBytes {
					seg, err := AllocRAMSegment(12)
					if err != nil {
						return err
					}
					e.ramSegs = append(e.ramSegs, seg)
					curRAM = seg
				}
				segOff := curRAM.Used
				copy(curRAM.Mem[segOff:segOff+lr.gSz], gBytes)
				copy(curRAM.Mem[segOff+aG:segOff+aG+lr.uSz], uBytes)
				copy(curRAM.Mem[segOff+aG+aU:segOff+aG+aU+lr.dSz], dBytes)
				curRAM.Used += blobSz
				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierRAM,
					SegIdx:   len(e.ramSegs) - 1,
					Offset:   segOff,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					PtrGate:  unsafe.Pointer(&curRAM.Mem[segOff]),
					PtrUp:    unsafe.Pointer(&curRAM.Mem[segOff+aG]),
					PtrDown:  unsafe.Pointer(&curRAM.Mem[segOff+aG+aU]),
				}
			} else {
				// Zero-copy Shard 2 mmap fallback (disjoint from VRAM, zero Go heap)
				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierRAM,
					SegIdx:   -1,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					PtrGate:  unsafe.Pointer(&gBytes[0]),
					PtrUp:    unsafe.Pointer(&uBytes[0]),
					PtrDown:  unsafe.Pointer(&dBytes[0]),
				}
			}
			ramCount++
		}
	}
	if err := flushPack(); err != nil {
		return err
	}

	e.Metrics.VRAMExpertCount = vramCount
	e.Metrics.RAMExpertCount = ramCount
	e.Metrics.VRAMExpertSegs = len(e.vramSegs)
	e.Metrics.RAMExpertSegs = len(e.ramSegs)
	return nil
}

// NewSession allocates VRAM GDN recurrent state (108 MiB) & QSA INT8 KV resident cache (~390 MiB).
func (e *Engine) NewSession() (*SessionState, error) {
	st := &SessionState{
		gdnStateBufs:  make([]*vk.Buffer, e.Cfg.BlockCount),
		gdnHistBufs:   make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaKCache:     make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaVCache:     make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaKScale:     make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaVScale:     make([]*vk.Buffer, e.Cfg.BlockCount),
		idxKRaw:       make([][][]float32, e.Cfg.BlockCount),
		idxPooled:     make([][][]float32, e.Cfg.BlockCount),
		idxDead:       make([][]float32, e.Cfg.BlockCount),
		residentCells: e.kvResCells,
	}
	for i := 0; i < 9; i++ {
		st.pleConvHist[i] = make([]float32, e.Cfg.HCD)
	}

	allocZeroReBAR := func(sz uint64) (*vk.Buffer, error) {
		b, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			return nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, err
		}
		sl := unsafe.Slice((*byte)(p), sz)
		for i := range sl {
			sl[i] = 0
		}
		return b, nil
	}

	gdnStateSz := uint64(e.Cfg.SSMTimeRank * e.Cfg.SSMStateSize * e.Cfg.SSMStateSize * 4)
	gdnHistSz := uint64(3 * e.Cfg.HCD * 4)
	kvDataSz := uint64(st.residentCells * e.Cfg.NHeadKV * e.Cfg.HeadDim)
	kvScaleSz := uint64(st.residentCells * e.Cfg.NHeadKV * 4)

	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			var err error
			if st.qsaKCache[l], err = allocZeroReBAR(kvDataSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaVCache[l], err = allocZeroReBAR(kvDataSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaKScale[l], err = allocZeroReBAR(kvScaleSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaVScale[l], err = allocZeroReBAR(kvScaleSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			st.idxDead[l] = make([]float32, e.Cfg.IdxKeyDim)
		} else {
			var err error
			if st.gdnStateBufs[l], err = allocZeroReBAR(gdnStateSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.gdnHistBufs[l], err = allocZeroReBAR(gdnHistSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
		}
	}
	return st, nil
}

func (e *Engine) DestroySession(st *SessionState) {
	if st == nil || e.vkCtx == nil {
		return
	}
	for l := 0; l < len(st.gdnStateBufs); l++ {
		e.vkCtx.DestroyBuffer(st.gdnStateBufs[l])
		e.vkCtx.DestroyBuffer(st.gdnHistBufs[l])
		e.vkCtx.DestroyBuffer(st.qsaKCache[l])
		e.vkCtx.DestroyBuffer(st.qsaVCache[l])
		e.vkCtx.DestroyBuffer(st.qsaKScale[l])
		e.vkCtx.DestroyBuffer(st.qsaVScale[l])
	}
}

// ResetSession zeroes all recurrent/conv/indexer state for a fresh conversation (reusing allocated VRAM!).
func (e *Engine) ResetSession(st *SessionState, espOn bool) {
	st.Pos = 0
	st.Tokens = st.Tokens[:0]
	st.ESPOn = espOn
	for i := 0; i < 9; i++ {
		for j := range st.pleConvHist[i] {
			st.pleConvHist[i][j] = 0
		}
	}
	zeroBuf := func(b *vk.Buffer) {
		if b == nil || b.Mapped == nil {
			return
		}
		sl := unsafe.Slice((*byte)(b.Mapped), b.Size)
		clear(sl)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			st.idxKRaw[l] = st.idxKRaw[l][:0]
			st.idxPooled[l] = st.idxPooled[l][:0]
		} else {
			zeroBuf(st.gdnStateBufs[l])
			zeroBuf(st.gdnHistBufs[l])
		}
	}
}

func (e *Engine) lutFor(t gguf.TensorType) (uint64, uint64) {
	switch t {
	case gguf.TypeIQ2_XXS:
		return e.lutXXSBDA, e.lutSignsBDA
	case gguf.TypeIQ2_S:
		return e.lutSBDA, 0
	case gguf.TypeIQ4_NL:
		return e.lutIQ4BDA, 0
	default:
		return 0, 0
	}
}

func (e *Engine) cmdMatVec(cb *vk.CommandBuffer, gt gpuTensor, xBDA, yBDA uint64, scale float32, accum uint32) {
	l1, l2 := e.lutFor(gt.typ)
	pc := spirv.MatVecPushConst{
		WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: gt.rows, Cols: gt.cols,
		Scale: scale, Accum: accum,
	}
	e.vkCtx.CmdBindDispatch(cb, e.matVecPipes[gt.typ], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (gt.rows+3)/4, 1, 1)
}

func (e *Engine) cmdMatVecRaw(cb *vk.CommandBuffer, typ gguf.TensorType, wBDA uint64, rows, cols uint32, xBDA, yBDA uint64, scale float32, accum uint32) {
	l1, l2 := e.lutFor(typ)
	pc := spirv.MatVecPushConst{
		WAddr: wBDA, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: rows, Cols: cols,
		Scale: scale, Accum: accum,
	}
	e.vkCtx.CmdBindDispatch(cb, e.matVecPipes[typ], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (rows+3)/4, 1, 1)
}

func (e *Engine) pleHashRows(tokens []int32, pos int) [16]uint64 {
	eos := e.Cfg.PLEEOSTokenID
	t0 := tokens[pos]
	prev1, prev2 := int32(-1), int32(-1)
	if pos >= 1 {
		prev1 = tokens[pos-1]
	}
	if pos >= 2 {
		prev2 = tokens[pos-2]
	}
	ctx0 := uint64(int64(t0))
	var ctx1, ctx2 uint64
	if prev1 < 0 || prev1 == eos {
		ctx1, ctx2 = uint64(int64(eos)), uint64(int64(eos))
	} else {
		ctx1 = uint64(int64(prev1))
		if prev2 < 0 || prev2 == eos {
			ctx2 = uint64(int64(eos))
		} else {
			ctx2 = uint64(int64(prev2))
		}
	}
	m0, m1, m2 := e.Cfg.PLEMultipliers[0], e.Cfg.PLEMultipliers[1], e.Cfg.PLEMultipliers[2]
	mixed2 := (ctx0 * m0) ^ (ctx1 * m1)
	mixed3 := mixed2 ^ (ctx2 * m2)
	var rows [16]uint64
	for h := 0; h < 8; h++ {
		rows[h] = e.Cfg.PLEHeadOffsets[h] + (mixed2 % e.Cfg.PLEHeadSizes[h])
	}
	for h := 8; h < 16; h++ {
		rows[h] = e.Cfg.PLEHeadOffsets[h] + (mixed3 % e.Cfg.PLEHeadSizes[h])
	}
	return rows
}

func rmsNormCPU(dst, src, w []float32, eps float64) {
	var sq float64
	for _, v := range src {
		fv := float64(v)
		sq += fv * fv
	}
	rs := float32(1.0 / math.Sqrt(sq/float64(len(src))+eps))
	for i, v := range src {
		dst[i] = v * w[i] * rs
	}
}

func applyPartialRoPECPU(vec []float32, pos, ropeDim int, freqBase float64) {
	half := ropeDim / 2
	p := float64(pos)
	for i := 0; i < half; i++ {
		theta := p * math.Pow(freqBase, -2.0*float64(i)/float64(ropeDim))
		c, s := float32(math.Cos(theta)), float32(math.Sin(theta))
		x0, x1 := vec[i], vec[i+half]
		vec[i] = x0*c - x1*s
		vec[i+half] = x0*s + x1*c
	}
}

// ForwardToken executes one complete 48-layer forward step on GPU + parallel AVX2 CPU miss workers + io_uring PLE.
func (e *Engine) ForwardToken(st *SessionState, tokenID int32, computeLogits bool, espOn bool) ([]float32, error) {
	cfg := &e.Cfg
	pos := st.Pos
	st.Tokens = append(st.Tokens, tokenID)

	// 1. Decode token embedding (IQ4_XS) and replicate across 4 HC streams in ReBAR scR
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	embOff := uint64(tokenID) * embRB
	var emb [2560]float32
	if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
		return nil, err
	}
	for c := 0; c < cfg.HC; c++ {
		copy(e.hR[c*cfg.D:(c+1)*cfg.D], emb[:])
	}

	hasPrev := uint32(0)
	pendingCPUMiss := false
	xHostCopy := make([]float32, cfg.D)
	cpuMissOut := make([]float32, cfg.D)

	recordHCRead := func(cb *vk.CommandBuffer, normBDA uint64, down, up, inj gpuTensor, withInj bool, espLayer int) {
		if pendingCPUMiss {
			pcAdd := spirv.ElemPushConst{AAddr: e.scCPUMiss.BDA, BAddr: e.scPrevOut.BDA, Count: uint32(cfg.D), Scale: 1.0}
			e.vkCtx.CmdBindDispatch(cb, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint32(unsafe.Sizeof(pcAdd)), uint32((cfg.D+127)/128), 1, 1)
			e.vkCtx.CmdBarrierCompute(cb)
			pendingCPUMiss = false
		}
		var espAddr uint64
		var espSc float32
		if espOn && e.espLoaded && espLayer >= 0 && espLayer < cfg.BlockCount && e.espDirs[espLayer] != 0 {
			espAddr = e.espDirs[espLayer]
			espSc = e.espScales[espLayer]
		}
		pcHC := spirv.HCWriteNormPushConst{
			RAddr: e.scR.BDA, XNAddr: e.scXN.BDA, NormWAddr: normBDA,
			PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA, ESPDirAddr: espAddr,
			D: uint32(cfg.D), HasPrev: hasPrev, DoNorm: 1, ESPScale: espSc,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeHCNorm, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		e.cmdMatVec(cb, down, e.scXN.BDA, e.scLo.BDA, 1.0, 0)
		if withInj {
			e.cmdMatVec(cb, inj, e.scXN.BDA, e.scPrevInj.BDA, 1.0, 0)
		}
		e.vkCtx.CmdBarrierCompute(cb)

		pcSiLU := spirv.ElemPushConst{AAddr: e.scLo.BDA, Count: uint32(cfg.HCLR)}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSiLUDiv4, unsafe.Pointer(&pcSiLU), uint32(unsafe.Sizeof(pcSiLU)), uint32((cfg.HCLR+63)/64), 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		e.cmdMatVec(cb, up, e.scLo.BDA, e.scUp.BDA, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(cb)

		pcMix := spirv.ElemPushConst{AAddr: e.scXN.BDA, BAddr: e.scUp.BDA, CAddr: e.scX.BDA, Count: uint32(cfg.D)}
		e.vkCtx.CmdBindDispatch(cb, e.pipeHCMixUp, unsafe.Pointer(&pcMix), uint32(unsafe.Sizeof(pcMix)), uint32((cfg.D+127)/128), 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
	}

	for l := 0; l < cfg.BlockCount; l++ {
		gl := &e.layers[l]

		// --- Layer 1 PLE (via io_uring O_DIRECT Shard 3 read) ---
		if gl.hasPLE {
			// Flush Layer 0 MoE residual into R first
			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			if pendingCPUMiss {
				pcAdd := spirv.ElemPushConst{AAddr: e.scCPUMiss.BDA, BAddr: e.scPrevOut.BDA, Count: uint32(cfg.D), Scale: 1.0}
				e.vkCtx.CmdBindDispatch(e.cbA, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint32(unsafe.Sizeof(pcAdd)), uint32((cfg.D+127)/128), 1, 1)
				e.vkCtx.CmdBarrierCompute(e.cbA)
				pendingCPUMiss = false
			}
			pcFlush := spirv.HCWriteNormPushConst{
				RAddr: e.scR.BDA, XNAddr: e.scXN.BDA, NormWAddr: gl.hcAttnNorm,
				PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
				D: uint32(cfg.D), HasPrev: hasPrev, DoNorm: 0,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeHCNorm, unsafe.Pointer(&pcFlush), uint32(unsafe.Sizeof(pcFlush)), 4, 1, 1)
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			// Run io_uring O_DIRECT PLE read in parallel with GPU residual flush!
			rows := e.pleHashRows(st.Tokens, pos)
			var pleRaw [16 * 90]byte
			pleDone := make(chan error, 1)
			go func() {
				pleDone <- e.pleReader.ReadRows(rows[:], pleRaw[:])
			}()
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				<-pleDone
				return nil, err
			}
			if err := <-pleDone; err != nil {
				return nil, err
			}
			hasPrev = 0

			for h := 0; h < 16; h++ {
				if err := quant.DequantizeRow(gguf.TypeIQ4_NL, pleRaw[h*90:(h+1)*90], e.hPLEEmb[h*160:(h+1)*160]); err != nil {
					return nil, err
				}
			}
			// Compute ple_key & ple_value on GPU
			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			e.cmdMatVec(e.cbA, gl.pleKey, e.scPLEEmb.BDA, e.scPLEKey.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.pleValue, e.scPLEEmb.BDA, e.scPLEVal.BDA, 1.0, 0)
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}

			// 10K PLE gating + dilation=3 conv directly on ReBAR R
			pleKeyNorm := make([]float32, cfg.HCD)
			pleQueryNorm := make([]float32, cfg.HCD)
			gated := make([]float32, cfg.HCD)
			normed := make([]float32, cfg.HCD)
			rCopy := append([]float32(nil), e.hR...)
			keyCopy := append([]float32(nil), e.hPLEKey...)
			valCopy := append([]float32(nil), e.hPLEVal...)

			invSqrtD := 1.0 / math.Sqrt(float64(cfg.D))
			for c := 0; c < cfg.HC; c++ {
				off := c * cfg.D
				rmsNormCPU(pleKeyNorm[off:off+cfg.D], keyCopy[off:off+cfg.D], gl.pleNormKey[off:off+cfg.D], cfg.RMSNormEps)
				rmsNormCPU(pleQueryNorm[off:off+cfg.D], rCopy[off:off+cfg.D], gl.pleNormQuery[off:off+cfg.D], cfg.RMSNormEps)
				var dot float64
				for d := 0; d < cfg.D; d++ {
					dot += float64(pleKeyNorm[off+d]) * float64(pleQueryNorm[off+d])
				}
				sc := dot * invSqrtD
				absSc := math.Abs(sc)
				if absSc < 1e-6 {
					absSc = 1e-6
				}
				ss := math.Sqrt(absSc)
				if sc < 0 {
					ss = -ss
				}
				g := float32(1.0 / (1.0 + math.Exp(-ss)))
				for d := 0; d < cfg.D; d++ {
					gated[off+d] = valCopy[d] * g
				}
				rmsNormCPU(normed[off:off+cfg.D], gated[off:off+cfg.D], gl.pleNormConv[off:off+cfg.D], cfg.RMSNormEps)
			}
			for ch := 0; ch < cfg.HCD; ch++ {
				wb := ch * 4
				conv := gl.pleConv1D[wb+0]*st.pleConvHist[0][ch] +
					gl.pleConv1D[wb+1]*st.pleConvHist[3][ch] +
					gl.pleConv1D[wb+2]*st.pleConvHist[6][ch] +
					gl.pleConv1D[wb+3]*normed[ch]
				siluConv := float32(float64(conv) / (1.0 + math.Exp(-float64(conv))))
				rCopy[ch] += gated[ch] + siluConv
			}
			copy(e.hR, rCopy)
			old0 := st.pleConvHist[0]
			for i := 0; i < 8; i++ {
				st.pleConvHist[i] = st.pleConvHist[i+1]
			}
			copy(old0, normed)
			st.pleConvHist[8] = old0
		}

		// --- Mixer + HC_FFN + Router + Shared Gate/Up ---
		if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
			return nil, err
		}
		recordHCRead(e.cbA, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, l-1)

		if !gl.isQSA {
			// GDN full GPU pipeline
			e.cmdMatVec(e.cbA, gl.attnQKV, e.scX.BDA, e.scQKVIn.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.attnGate, e.scX.BDA, e.scZ.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.ssmAlpha, e.scX.BDA, e.scAlpha.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.ssmBeta, e.scX.BDA, e.scBeta.BDA, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcConv := spirv.GDNConvPushConst{
				QKVInAddr: e.scQKVIn.BDA, QKVOutAddr: e.scQKVOut.BDA,
				HistAddr: st.gdnHistBufs[l].BDA, WeightAddr: gl.ssmConv1D,
				Channels: uint32(cfg.HCD),
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeGDNConv, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			var pcL2 struct {
				Addr uint64
				Pad0 uint32
				Pad1 uint32
			}
			pcL2.Addr = e.scQKVOut.BDA
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeGDNL2, unsafe.Pointer(&pcL2), 16, 32, 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcRec := spirv.GDNRecurrencePushConst{
				QKVAddr: e.scQKVOut.BDA, ZAddr: e.scZ.BDA,
				AlphaAddr: e.scAlpha.BDA, BetaAddr: e.scBeta.BDA,
				DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA,
				NormWAddr: gl.ssmNorm, StateAddr: st.gdnStateBufs[l].BDA,
				OutAddr: e.scGDNOut.BDA,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeGDNRec, unsafe.Pointer(&pcRec), uint32(unsafe.Sizeof(pcRec)), uint32(cfg.SSMTimeRank), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			e.cmdMatVec(e.cbA, gl.ssmOut, e.scGDNOut.BDA, e.scPrevOut.BDA, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(e.cbA)
		} else {
			// QSA Part 1: Q/K/V/Indexer proj + Norm + RoPE + INT8 KV store
			cellSlot := uint32(pos % st.residentCells)
			e.cmdMatVec(e.cbA, gl.attnQ, e.scX.BDA, e.scQFull.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.attnK, e.scX.BDA, e.scKCur.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.attnV, e.scX.BDA, e.scVCur.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.idxQProj, e.scX.BDA, e.scIdxQ.BDA, 1.0, 0)
			e.cmdMatVec(e.cbA, gl.idxKProj, e.scX.BDA, e.scIdxKRaw.BDA, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcQNorm := spirv.QSANormRoPEKVPushConst{
				QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
				QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
				KCacheAddr: st.qsaKCache[l].BDA, VCacheAddr: st.qsaVCache[l].BDA,
				KScaleAddr: st.qsaKScale[l].BDA, VScaleAddr: st.qsaVScale[l].BDA,
				Pos: uint32(pos), CellSlot: cellSlot,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeQSANorm, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), 1, 1)
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}

			// Host Block Indexer update & top-K selection (instant when n_kv <= 2051)
			rawK := make([]float32, cfg.IdxKeyDim)
			copy(rawK, e.hIdxKRaw)
			st.idxKRaw[l] = append(st.idxKRaw[l], rawK)
			if pos == 0 {
				rmsNormCPU(st.idxDead[l], rawK, gl.idxKNorm, cfg.RMSNormEps)
			}
			nKV := pos + 1
			if nKV%cfg.CompressRatio == 0 {
				b := nKV/cfg.CompressRatio - 1
				meanK := make([]float32, cfg.IdxKeyDim)
				for j := 0; j < cfg.CompressRatio; j++ {
					src := st.idxKRaw[l][b*cfg.CompressRatio+j]
					for d := 0; d < cfg.IdxKeyDim; d++ {
						meanK[d] += src[d]
					}
				}
				invR := float32(1.0 / float64(cfg.CompressRatio))
				for d := 0; d < cfg.IdxKeyDim; d++ {
					meanK[d] *= invR
				}
				pooled := make([]float32, cfg.IdxKeyDim)
				rmsNormCPU(pooled, meanK, gl.idxKNorm, cfg.RMSNormEps)
				applyPartialRoPECPU(pooled, b*cfg.CompressRatio, cfg.RoPEDim, cfg.RoPEFreqBase)
				st.idxPooled[l] = append(st.idxPooled[l], pooled)
			}

			var width uint32
			if nKV <= cfg.IdxTopK+cfg.CompressRatio-1 {
				width = uint32(nKV)
				for t := 0; t < nKV; t++ {
					e.hSel[t] = uint32(t % st.residentCells)
				}
			} else {
				idxQCopy := append([]float32(nil), e.hIdxQ...)
				for ih := 0; ih < cfg.IdxHeads; ih++ {
					iq := idxQCopy[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
					rmsNormCPU(iq, iq, gl.idxQNorm, cfg.RMSNormEps)
					applyPartialRoPECPU(iq, pos, cfg.RoPEDim, cfg.RoPEFreqBase)
				}
				nBlocks := len(st.idxPooled[l])
				type bSc struct {
					b int
					s float32
				}
				scores := make([]bSc, nBlocks)
				for b := 0; b < nBlocks; b++ {
					pb := st.idxPooled[l][b]
					var sc float32
					for ih := 0; ih < cfg.IdxHeads; ih++ {
						iq := idxQCopy[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
						var dot float32
						for d := 0; d < cfg.IdxKeyDim; d++ {
							dot += iq[d] * pb[d]
						}
						if dot > 0 {
							sc += dot
						}
					}
					scores[b] = bSc{b: b, s: sc}
				}
				sort.Slice(scores, func(i, j int) bool {
					if scores[i].s != scores[j].s {
						return scores[i].s > scores[j].s
					}
					return scores[i].b < scores[j].b
				})
				topB := cfg.IdxTopK / cfg.CompressRatio
				if topB > nBlocks {
					topB = nBlocks
				}
				chosen := make([]int, topB)
				for i := 0; i < topB; i++ {
					chosen[i] = scores[i].b
				}
				sort.Ints(chosen)
				idx := 0
				for _, b := range chosen {
					for j := 0; j < cfg.CompressRatio; j++ {
						e.hSel[idx] = uint32((b*cfg.CompressRatio + j) % st.residentCells)
						idx++
					}
				}
				for t := nBlocks * cfg.CompressRatio; t < nKV; t++ {
					e.hSel[idx] = uint32(t % st.residentCells)
					idx++
				}
				width = uint32(idx)
			}

			// QSA Part 2: Sparse Attention + attn_output
			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			pcAttn := spirv.QSAAttentionPushConst{
				QFullAddr: e.scQFull.BDA,
				KCacheAddr: st.qsaKCache[l].BDA, VCacheAddr: st.qsaVCache[l].BDA,
				KScaleAddr: st.qsaKScale[l].BDA, VScaleAddr: st.qsaVScale[l].BDA,
				SelAddr: e.scSel.BDA, OutAddr: e.scQSAOut.BDA,
				Width: width,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeQSAAttn, unsafe.Pointer(&pcAttn), uint32(unsafe.Sizeof(pcAttn)), uint32(cfg.NHead), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.cmdMatVec(e.cbA, gl.attnOutput, e.scQSAOut.BDA, e.scPrevOut.BDA, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(e.cbA)
		}
		hasPrev = 1

		// HC_FFN Read + Router + Shared Expert Gate/Up
		recordHCRead(e.cbA, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, -1)
		e.cmdMatVec(e.cbA, gl.ffnGateInp, e.scX.BDA, e.scRouter.BDA, 1.0, 0)
		e.cmdMatVec(e.cbA, gl.ffnGateShexp, e.scX.BDA, e.scShGate.BDA, 1.0, 0)
		e.cmdMatVec(e.cbA, gl.ffnUpShexp, e.scX.BDA, e.scShUp.BDA, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(e.cbA)
		pcShSwi := spirv.ElemPushConst{AAddr: e.scShGate.BDA, BAddr: e.scShUp.BDA, CAddr: e.scShHid.BDA, Count: uint32(cfg.SharedFFNDim)}
		e.vkCtx.CmdBindDispatch(e.cbA, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint32(unsafe.Sizeof(pcShSwi)), uint32((cfg.SharedFFNDim+63)/64), 1, 1)

		if err := e.vkCtx.EndCmd(e.cbA); err != nil {
			return nil, err
		}
		if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
			return nil, err
		}

		// Router Softmax -> Top-10 -> Partition VRAM Hits vs CPU Misses
		var routerLocal [512]float32
		copy(routerLocal[:], e.hRouter)
		copy(xHostCopy, e.hX)

		maxR := routerLocal[0]
		for i := 1; i < cfg.ExpertCount; i++ {
			if routerLocal[i] > maxR {
				maxR = routerLocal[i]
			}
		}
		type expCand struct {
			id int
			p  float64
		}
		var cands [512]expCand
		var sumExp float64
		for i := 0; i < cfg.ExpertCount; i++ {
			ev := math.Exp(float64(routerLocal[i] - maxR))
			cands[i] = expCand{id: i, p: ev}
			sumExp += ev
		}
		for i := 0; i < cfg.ExpertCount; i++ {
			cands[i].p /= sumExp
		}
		// Partial top-10 selection (tie-break lower id)
		var top10 [10]expCand
		for k := 0; k < cfg.ExpertUsedCount; k++ {
			best := k
			for j := k + 1; j < cfg.ExpertCount; j++ {
				if cands[j].p > cands[best].p || (cands[j].p == cands[best].p && cands[j].id < cands[best].id) {
					best = j
				}
			}
			cands[k], cands[best] = cands[best], cands[k]
			top10[k] = cands[k]
		}
		var sumTop float64
		for k := 0; k < cfg.ExpertUsedCount; k++ {
			sumTop += top10[k].p
		}
		denom := sumTop
		if minD := math.Ldexp(1.0, -14); denom < minD {
			denom = minD
		}

		var sgDot float64
		for d := 0; d < cfg.D; d++ {
			sgDot += float64(gl.ffnGateInpShexp[d]) * float64(xHostCopy[d])
		}
		sg := float32(1.0 / (1.0 + math.Exp(-sgDot)))

		type gpuHit struct {
			loc *ExpertLoc
			w   float32
		}
		var hits []gpuHit
		var misses []cpuexec.MissExpert
		e.locMu.RLock()
		for k := 0; k < cfg.ExpertUsedCount; k++ {
			w := float32(top10[k].p / denom)
			loc := &e.expertLocs[l*cfg.ExpertCount+top10[k].id]
			if loc.Tier == TierVRAM {
				hits = append(hits, gpuHit{loc: loc, w: w})
			} else {
				misses = append(misses, cpuexec.MissExpert{
					GatePtr:  loc.PtrGate,
					UpPtr:    loc.PtrUp,
					DownPtr:  loc.PtrDown,
					GateType: loc.GateType,
					DownType: loc.DownType,
					Weight:   w,
				})
			}
		}
		e.locMu.RUnlock()
		e.Metrics.ExpertVRAMHits.Add(int64(len(hits)))
		e.Metrics.ExpertRAMMisses.Add(int64(len(misses)))

		// Record CB B: Shared Expert Down + All VRAM-Hit Routed Experts
		if err := e.vkCtx.BeginCmd(e.cbB, vk.CmdUsageOneTime); err != nil {
			return nil, err
		}
		e.cmdMatVec(e.cbB, gl.ffnDownShexp, e.scShHid.BDA, e.scPrevOut.BDA, sg, 0)
		if len(hits) > 0 {
			e.vkCtx.CmdBarrierCompute(e.cbB)
		}
		for _, h := range hits {
			e.cmdMatVecRaw(e.cbB, h.loc.GateType, h.loc.BDAGate, uint32(cfg.ExpertFFNDim), uint32(cfg.D), e.scX.BDA, e.scExpGate.BDA, 1.0, 0)
			e.cmdMatVecRaw(e.cbB, h.loc.GateType, h.loc.BDAUp, uint32(cfg.ExpertFFNDim), uint32(cfg.D), e.scX.BDA, e.scExpUp.BDA, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(e.cbB)
			pcSwi := spirv.ElemPushConst{AAddr: e.scExpGate.BDA, BAddr: e.scExpUp.BDA, CAddr: e.scExpHid.BDA, Count: uint32(cfg.ExpertFFNDim)}
			e.vkCtx.CmdBindDispatch(e.cbB, e.pipeSwiGLU, unsafe.Pointer(&pcSwi), uint32(unsafe.Sizeof(pcSwi)), uint32((cfg.ExpertFFNDim+63)/64), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbB)
			e.cmdMatVecRaw(e.cbB, h.loc.DownType, h.loc.BDADown, uint32(cfg.D), uint32(cfg.ExpertFFNDim), e.scExpHid.BDA, e.scPrevOut.BDA, h.w, 1)
			e.vkCtx.CmdBarrierCompute(e.cbB)
		}
		if err := e.vkCtx.EndCmd(e.cbB); err != nil {
			return nil, err
		}

		// OVERLAP: Submit GPU Hits asynchronously while 11 physical AVX2 cores execute CPU Misses!
		e.semSeq++
		sigVal := e.semSeq
		if err := e.vkCtx.SubmitTimeline(0, e.cbB, nil, 0, 0, e.semGPU, sigVal, vk.StageAllCommands); err != nil {
			return nil, err
		}
		if len(misses) > 0 {
			e.cpuPool.RunExperts(misses, xHostCopy, cpuMissOut, cfg.D, cfg.ExpertFFNDim)
			copy(e.hCPUMiss, cpuMissOut)
			pendingCPUMiss = true
		}
		if err := e.vkCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
			return nil, err
		}
		hasPrev = 1
	}

	st.Pos++
	if !computeLogits {
		return nil, nil
	}

	// Final output_hc collapse + output.weight (Q6_K, 248,320 rows)
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	recordHCRead(e.cbA, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, cfg.BlockCount-1)
	e.cmdMatVec(e.cbA, e.outputWeight, e.scX.BDA, e.scLogits.BDA, 1.0, 0)
	if err := e.vkCtx.EndCmd(e.cbA); err != nil {
		return nil, err
	}
	if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
		return nil, err
	}
	out := make([]float32, cfg.VocabSize)
	copy(out, e.hLogits)
	return out, nil
}

// GenerateRequest describes a generation call to the engine.
type GenerateRequest struct {
	PromptTokens []int32
	MaxTokens    int
	Sampling     SamplingParams
	ESPOn        bool
	StopTokens   []int32
	OnToken      func(tok int32, text string) bool // return false to stop early
}

// GenerateResult returns generated tokens and timing stats.
type GenerateResult struct {
	Tokens         []int32
	PromptTokens   int
	CachedPrefix   int
	PrefillMS      float64
	DecodeMS       float64
	FinishReason   string
}

// Generate runs prefill (with automatic prefix cache reuse when ESPOn & prefix match!) and decode.
func (e *Engine) Generate(req GenerateRequest) (*GenerateResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if len(req.PromptTokens) == 0 {
		return nil, fmt.Errorf("empty prompt tokens")
	}
	st := e.activeSession

	// Prefix cache check (strictly enforces ESPOn isolation per Section 3.6(D)!)
	common := 0
	if st.ESPOn == req.ESPOn && len(st.Tokens) > 0 {
		lim := len(st.Tokens)
		if len(req.PromptTokens) < lim {
			lim = len(req.PromptTokens)
		}
		for common < lim && st.Tokens[common] == req.PromptTokens[common] {
			common++
		}
		// Only reuse exact prefix if we haven't diverged past it (full prefix match; Phase 2 single-session checkpoint)
		if common != len(st.Tokens) {
			common = 0
		}
		// Need at least 1 token to run to obtain logits for next token
		if common == len(req.PromptTokens) && common > 0 {
			common = 0
		}
	}
	if common == 0 {
		e.ResetSession(st, req.ESPOn)
	}

	tPrefill := time.Now()
	var logits []float32
	var err error
	toPrefill := req.PromptTokens[common:]
	for i, tid := range toPrefill {
		needLogits := (i == len(toPrefill)-1)
		logits, err = e.ForwardToken(st, tid, needLogits, req.ESPOn)
		if err != nil {
			return nil, fmt.Errorf("prefill pos %d: %w", common+i, err)
		}
	}
	prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0
	e.Metrics.TotalPromptTokens.Add(int64(len(toPrefill)))
	if prefillMS > 0 {
		e.Metrics.LastPrefillTokPerS = float64(len(toPrefill)) / (prefillMS / 1000.0)
	}

	// Track whether we start inside <think>
	inThinking := false
	for _, tid := range req.PromptTokens {
		inThinking = UpdateThinkingState(inThinking, tid)
	}

	isStop := func(t int32) bool {
		if t == tokenizer.TokenEOS || t == tokenizer.TokenBOS {
			return true
		}
		for _, s := range req.StopTokens {
			if t == s {
				return true
			}
		}
		return false
	}

	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	tDecode := time.Now()
	var gen []int32
	finishReason := "length"
	for step := 0; step < maxTok; step++ {
		nextID := Sample(logits, req.Sampling, inThinking, uint64(st.Pos))
		if isStop(nextID) {
			finishReason = "stop"
			break
		}
		gen = append(gen, nextID)
		inThinking = UpdateThinkingState(inThinking, nextID)
		if req.OnToken != nil {
			if !req.OnToken(nextID, string(e.Tokenizer.DecodeTokenBytes(nextID))) {
				finishReason = "stop"
				break
			}
		}
		if step+1 < maxTok {
			logits, err = e.ForwardToken(st, nextID, true, req.ESPOn)
			if err != nil {
				return nil, fmt.Errorf("decode step %d: %w", step, err)
			}
		}
	}
	decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
	e.Metrics.TotalGenTokens.Add(int64(len(gen)))
	if decodeMS > 0 && len(gen) > 0 {
		e.Metrics.LastDecodeTokPerS = float64(len(gen)) / (decodeMS / 1000.0)
	}

	return &GenerateResult{
		Tokens:       gen,
		PromptTokens: len(req.PromptTokens),
		CachedPrefix: common,
		PrefillMS:    prefillMS,
		DecodeMS:     decodeMS,
		FinishReason: finishReason,
	}, nil
}
