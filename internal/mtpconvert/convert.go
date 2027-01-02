package mtpconvert

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

// Options configures BF16 -> quantized MTP GGUF conversion.
type Options struct {
	InputPath  string
	OutputPath string
	GateUpType gguf.TensorType // 0 defaults to TypeQ2_0; supported: TypeQ2_0, TypeIQ4_NL, TypeQ8_0
	DownType   gguf.TensorType // 0 defaults to TypeQ2_0; supported: TypeQ2_0, TypeIQ4_NL, TypeQ8_0
	Workers    int             // <= 0 uses runtime.NumCPU()
	Logf       func(format string, args ...any)
}

// ParseExpertType parses a CLI expert quantization type name ("iq4_nl", "q2_0", "q8_0").
func ParseExpertType(s string) (gguf.TensorType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "iq4_nl":
		return gguf.TypeIQ4_NL, nil
	case "q2_0":
		return gguf.TypeQ2_0, nil
	case "q8_0":
		return gguf.TypeQ8_0, nil
	default:
		return 0, fmt.Errorf("unsupported MTP expert type %q (supported: q2_0, iq4_nl, q8_0)", s)
	}
}

func validateExpertType(t gguf.TensorType) (gguf.TensorType, error) {
	if t == 0 {
		return gguf.TypeQ2_0, nil
	}
	switch t {
	case gguf.TypeQ2_0, gguf.TypeIQ4_NL, gguf.TypeQ8_0:
		return t, nil
	default:
		return 0, fmt.Errorf("unsupported MTP expert tensor type %s (supported: Q2_0, IQ4_NL, Q8_0)", t)
	}
}

// Stats reports conversion metrics.
type Stats struct {
	InputBytes      int64
	OutputBytes     int64
	TensorCount     int
	QuantizedBlocks int64
	Elapsed         time.Duration
}

type tensorKind int

const (
	kindNormSub1 tensorKind = iota
	kindCopyBF16
	kindToBF16
	kindSplitFirst
	kindSplitSecond
	kindConcatRows
	kindExpertsGateUpQ2
	kindExpertsDownQ2
)

type outSpec struct {
	dstName string
	srcA    string // suffix after prefix (e.g. "nextn.enorm.weight")
	srcB    string // optional second source suffix
	kind    tensorKind
}

// canonicalOutputs lists all 31 MTP tensors expected by internal/engine.LoadMTP.
var canonicalOutputs = []outSpec{
	// 9 RMSNorm weights (subtract 1.0 to match LoadMTP's +1.0 HF 0-centered convention)
	{dstName: "mtp.pre_fc_norm_embedding.weight", srcA: "nextn.enorm.weight", kind: kindNormSub1},
	{dstName: "mtp.pre_fc_norm_hidden.weight", srcA: "nextn.hnorm.weight", kind: kindNormSub1},
	{dstName: "mtp.hyper_connection_mixer.hc_norm.weight", srcA: "nextn.hc_head_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.attn_hyper_connection.hc_norm.weight", srcA: "hc_attn_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", srcA: "hc_ffn_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.self_attn.q_norm.weight", srcA: "attn_q_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.self_attn.k_norm.weight", srcA: "attn_k_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.self_attn.indexer.q_layernorm.weight", srcA: "indexer.q_norm.weight", kind: kindNormSub1},
	{dstName: "mtp.layers.0.self_attn.indexer.k_layernorm.weight", srcA: "indexer.k_norm.weight", kind: kindNormSub1},

	// eh_proj split along inner (column) dimension into [fc_embedding | fc_hidden]
	{dstName: "mtp.fc_embedding.weight", srcA: "nextn.eh_proj.weight", kind: kindSplitFirst},
	{dstName: "mtp.fc_hidden.weight", srcA: "nextn.eh_proj.weight", kind: kindSplitSecond},

	// Indexer Q/K row concatenation
	{dstName: "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", srcA: "indexer.q_proj.weight", srcB: "indexer.k_proj.weight", kind: kindConcatRows},

	// Router gates (F32 -> BF16)
	{dstName: "mtp.layers.0.mlp.gate.weight", srcA: "ffn_gate_inp.weight", kind: kindToBF16},
	{dstName: "mtp.layers.0.mlp.shared_expert_gate.weight", srcA: "ffn_gate_inp_shexp.weight", kind: kindToBF16},

	// 15 direct BF16 dense weights
	{dstName: "mtp.hyper_connection_mixer.input_mix_weight_down.weight", srcA: "nextn.hc_head_down.weight", kind: kindCopyBF16},
	{dstName: "mtp.hyper_connection_mixer.input_mix_weight_up.weight", srcA: "nextn.hc_head_up.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", srcA: "hc_attn_inject.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", srcA: "hc_attn_down.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", srcA: "hc_attn_up.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", srcA: "hc_ffn_inject.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", srcA: "hc_ffn_down.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", srcA: "hc_ffn_up.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.self_attn.q_proj.weight", srcA: "attn_q.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.self_attn.k_proj.weight", srcA: "attn_k.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.self_attn.v_proj.weight", srcA: "attn_v.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.self_attn.o_proj.weight", srcA: "attn_output.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp.shared_expert.gate_proj.weight", srcA: "ffn_gate_shexp.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp.shared_expert.up_proj.weight", srcA: "ffn_up_shexp.weight", kind: kindCopyBF16},
	{dstName: "mtp.layers.0.mlp.shared_expert.down_proj.weight", srcA: "ffn_down_shexp.weight", kind: kindCopyBF16},

	// 2 MoE Expert tensors quantized to Type 42 (Q2_0)
	{dstName: "mtp.layers.0.mlp.experts.gate_up_proj", srcA: "ffn_gate_exps.weight", srcB: "ffn_up_exps.weight", kind: kindExpertsGateUpQ2},
	{dstName: "mtp.layers.0.mlp.experts.down_proj", srcA: "ffn_down_exps.weight", kind: kindExpertsDownQ2},
}

// Convert converts an Unsloth/llama.cpp BF16 MTP GGUF (such as mtp-Qwen3.8-Flash-Next-shared-BF16.gguf)
// into a sinference-compatible Q2_0 (Type 42) mtp-q2_0.gguf file.
func Convert(opts Options) (Stats, error) {
	t0 := time.Now()
	if opts.InputPath == "" {
		return Stats{}, fmt.Errorf("InputPath is required")
	}
	if opts.OutputPath == "" {
		return Stats{}, fmt.Errorf("OutputPath is required")
	}
	gateUpType, err := validateExpertType(opts.GateUpType)
	if err != nil {
		return Stats{}, fmt.Errorf("GateUpType: %w", err)
	}
	downType, err := validateExpertType(opts.DownType)
	if err != nil {
		return Stats{}, fmt.Errorf("DownType: %w", err)
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	logf := opts.Logf
	if logf == nil {
		logf = func(string, ...any) {}
	}

	gf, err := gguf.Open(opts.InputPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return Stats{}, fmt.Errorf("open input GGUF: %w", err)
	}
	defer func() { _ = gf.Close() }()

	prefix, err := detectBlockPrefix(gf)
	if err != nil {
		return Stats{}, err
	}
	logf("opened %s (%d tensors, %.2f MiB, prefix=%q, gate_up=%s, down=%s, workers=%d)",
		opts.InputPath, len(gf.Tensors), float64(gf.FileSize)/(1024*1024), prefix, gateUpType, downType, workers)

	// Sort output tensor declarations deterministically by dstName.
	ordered := append([]outSpec(nil), canonicalOutputs...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].dstName < ordered[j].dstName })

	// Resolve and validate all output tensor specs before writing anything.
	writeSpecs := make([]gguf.WriteTensorSpec, len(ordered))
	for i, spec := range ordered {
		ws, err := resolveOutputSpec(gf, prefix, spec, gateUpType, downType)
		if err != nil {
			return Stats{}, fmt.Errorf("resolve %s: %w", spec.dstName, err)
		}
		writeSpecs[i] = ws
	}

	if err := os.MkdirAll(filepath.Dir(opts.OutputPath), 0o755); err != nil {
		return Stats{}, fmt.Errorf("create output directory: %w", err)
	}
	tmpPath := opts.OutputPath + ".tmp"
	outFile, err := os.Create(tmpPath)
	if err != nil {
		return Stats{}, fmt.Errorf("create output temp file: %w", err)
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = outFile.Close()
			_ = os.Remove(tmpPath)
		}
	}()

	kvs := []gguf.KVEntry{
		{Key: "general.architecture", Type: gguf.ValString, Value: "qwen4exp_mtp"},
		{Key: "general.type", Type: gguf.ValString, Value: "model"},
		{Key: "general.alignment", Type: gguf.ValUint32, Value: uint32(gguf.DefaultAlignment)},
		{Key: "general.quantization_version", Type: gguf.ValUint32, Value: uint32(2)},
		{Key: "general.file_type", Type: gguf.ValUint32, Value: uint32(gateUpType)},
	}
	gw, err := gguf.NewWriter(outFile, gguf.DefaultAlignment, kvs, writeSpecs)
	if err != nil {
		return Stats{}, fmt.Errorf("init GGUF writer: %w", err)
	}

	job := &convertJob{
		gw:         gw,
		gf:         gf,
		prefix:     prefix,
		gateUpType: gateUpType,
		downType:   downType,
		workers:    workers,
		logf:       logf,
	}
	var totalQBlocks int64
	for i, spec := range ordered {
		nb, err := job.writeTensor(spec, writeSpecs[i])
		if err != nil {
			return Stats{}, err
		}
		totalQBlocks += nb
	}

	outSize, err := finalizeOutputFile(gw, outFile, tmpPath, opts.OutputPath)
	if err != nil {
		return Stats{}, err
	}
	cleanup = false

	return Stats{
		InputBytes:      gf.FileSize,
		OutputBytes:     outSize,
		TensorCount:     len(writeSpecs),
		QuantizedBlocks: totalQBlocks,
		Elapsed:         time.Since(t0),
	}, nil
}

func finalizeOutputFile(gw *gguf.Writer, outFile *os.File, tmpPath, outPath string) (int64, error) {
	if err := gw.Finish(); err != nil {
		return 0, fmt.Errorf("finish GGUF: %w", err)
	}
	if err := outFile.Sync(); err != nil {
		return 0, fmt.Errorf("sync output file: %w", err)
	}
	st, err := outFile.Stat()
	if err != nil {
		return 0, fmt.Errorf("stat output file: %w", err)
	}
	if err := outFile.Close(); err != nil {
		return 0, fmt.Errorf("close output file: %w", err)
	}
	if err := os.Rename(tmpPath, outPath); err != nil {
		return 0, fmt.Errorf("rename %s -> %s: %w", tmpPath, outPath, err)
	}
	return st.Size(), nil
}

type convertJob struct {
	gw         *gguf.Writer
	gf         *gguf.File
	prefix     string
	gateUpType gguf.TensorType
	downType   gguf.TensorType
	workers    int
	logf       func(format string, args ...any)
}

func (j *convertJob) writeTensor(spec outSpec, ws gguf.WriteTensorSpec) (int64, error) {
	switch spec.kind {
	case kindNormSub1:
		data, err := convertNormSub1(j.gf, j.gf.TensorMap[j.prefix+spec.srcA])
		if err != nil {
			return 0, fmt.Errorf("%s: %w", spec.dstName, err)
		}
		return 0, j.gw.WriteTensor(spec.dstName, data)
	case kindCopyBF16, kindToBF16:
		data, err := convertToBF16(j.gf, j.gf.TensorMap[j.prefix+spec.srcA])
		if err != nil {
			return 0, fmt.Errorf("%s: %w", spec.dstName, err)
		}
		return 0, j.gw.WriteTensor(spec.dstName, data)
	case kindSplitFirst, kindSplitSecond:
		data, err := splitEHProjHalf(j.gf, j.gf.TensorMap[j.prefix+spec.srcA], spec.kind == kindSplitSecond)
		if err != nil {
			return 0, fmt.Errorf("%s: %w", spec.dstName, err)
		}
		return 0, j.gw.WriteTensor(spec.dstName, data)
	case kindConcatRows:
		return 0, j.writeConcatRows(spec)
	case kindExpertsGateUpQ2:
		tStart := time.Now()
		nb, err := streamExpertsGateUpQuant(gateUpQuantArgs{
			gw:      j.gw,
			dstName: spec.dstName,
			gf:      j.gf,
			tiGate:  j.gf.TensorMap[j.prefix+spec.srcA],
			tiUp:    j.gf.TensorMap[j.prefix+spec.srcB],
			dstType: j.gateUpType,
			workers: j.workers,
		})
		if err != nil {
			return 0, fmt.Errorf("%s: %w", spec.dstName, err)
		}
		j.logf("quantized %s (%s %v, %d blocks) in %.2fs", spec.dstName, j.gateUpType, ws.Dims, nb, time.Since(tStart).Seconds())
		return nb, nil
	case kindExpertsDownQ2:
		tStart := time.Now()
		nb, err := streamExpertsDownQuant(j.gw, spec.dstName, j.gf, j.gf.TensorMap[j.prefix+spec.srcA], j.downType, j.workers)
		if err != nil {
			return 0, fmt.Errorf("%s: %w", spec.dstName, err)
		}
		j.logf("quantized %s (%s %v, %d blocks) in %.2fs", spec.dstName, j.downType, ws.Dims, nb, time.Since(tStart).Seconds())
		return nb, nil
	default:
		return 0, fmt.Errorf("unknown tensorKind %d", spec.kind)
	}
}

func (j *convertJob) writeConcatRows(spec outSpec) error {
	rawA, err := convertToBF16(j.gf, j.gf.TensorMap[j.prefix+spec.srcA])
	if err != nil {
		return fmt.Errorf("%s (A): %w", spec.dstName, err)
	}
	rawB, err := convertToBF16(j.gf, j.gf.TensorMap[j.prefix+spec.srcB])
	if err != nil {
		return fmt.Errorf("%s (B): %w", spec.dstName, err)
	}
	w, sz, err := j.gw.BeginTensor(spec.dstName)
	if err != nil {
		return err
	}
	if uint64(len(rawA)+len(rawB)) != sz {
		return fmt.Errorf("%s: concat len %d != %d", spec.dstName, len(rawA)+len(rawB), sz)
	}
	if _, err := w.Write(rawA); err != nil {
		return err
	}
	if _, err := w.Write(rawB); err != nil {
		return err
	}
	return j.gw.EndTensor(sz)
}

func detectBlockPrefix(gf *gguf.File) (string, error) {
	const suffix = "nextn.eh_proj.weight"
	for _, ti := range gf.Tensors {
		if before, ok := strings.CutSuffix(ti.Name, suffix); ok {
			return before, nil
		}
	}
	return "", fmt.Errorf("input GGUF does not contain *%s (not a Qwen3.8-Flash-Next BF16 MTP GGUF)", suffix)
}

func resolveOutputSpec(gf *gguf.File, prefix string, spec outSpec, gateUpType, downType gguf.TensorType) (gguf.WriteTensorSpec, error) {
	tiA, ok := gf.TensorMap[prefix+spec.srcA]
	if !ok {
		return gguf.WriteTensorSpec{}, fmt.Errorf("missing source tensor %q", prefix+spec.srcA)
	}
	switch spec.kind {
	case kindNormSub1:
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: append([]uint64(nil), tiA.Dims...),
			Type: gguf.TypeF32,
		}, nil

	case kindCopyBF16, kindToBF16:
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: append([]uint64(nil), tiA.Dims...),
			Type: gguf.TypeBF16,
		}, nil

	case kindSplitFirst, kindSplitSecond:
		if len(tiA.Dims) != 2 || tiA.Dims[0]%2 != 0 {
			return gguf.WriteTensorSpec{}, fmt.Errorf("%s dims=%v cannot split dim[0] in half", tiA.Name, tiA.Dims)
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: []uint64{tiA.Dims[0] / 2, tiA.Dims[1]},
			Type: gguf.TypeBF16,
		}, nil

	case kindConcatRows:
		tiB, ok := gf.TensorMap[prefix+spec.srcB]
		if !ok {
			return gguf.WriteTensorSpec{}, fmt.Errorf("missing source tensor %q", prefix+spec.srcB)
		}
		if len(tiA.Dims) != 2 || len(tiB.Dims) != 2 || tiA.Dims[0] != tiB.Dims[0] {
			return gguf.WriteTensorSpec{}, fmt.Errorf("cannot concat %s %v and %s %v", tiA.Name, tiA.Dims, tiB.Name, tiB.Dims)
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: []uint64{tiA.Dims[0], tiA.Dims[1] + tiB.Dims[1]},
			Type: gguf.TypeBF16,
		}, nil

	case kindExpertsGateUpQ2:
		tiB, ok := gf.TensorMap[prefix+spec.srcB]
		if !ok {
			return gguf.WriteTensorSpec{}, fmt.Errorf("missing source tensor %q", prefix+spec.srcB)
		}
		if len(tiA.Dims) != 3 || len(tiB.Dims) != 3 ||
			tiA.Dims[0] != tiB.Dims[0] || tiA.Dims[1] != tiB.Dims[1] || tiA.Dims[2] != tiB.Dims[2] {
			return gguf.WriteTensorSpec{}, fmt.Errorf("gate/up expert shape mismatch: %v vs %v", tiA.Dims, tiB.Dims)
		}
		qk, _, _ := gateUpType.BlockSpec()
		if tiA.Dims[0]%qk != 0 {
			return gguf.WriteTensorSpec{}, fmt.Errorf("expert inner dim %d not multiple of %d for %s", tiA.Dims[0], qk, gateUpType)
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: []uint64{tiA.Dims[0], tiA.Dims[1] * 2, tiA.Dims[2]},
			Type: gateUpType,
		}, nil

	case kindExpertsDownQ2:
		qk, _, _ := downType.BlockSpec()
		if len(tiA.Dims) != 3 || tiA.Dims[0]%qk != 0 {
			return gguf.WriteTensorSpec{}, fmt.Errorf("down expert dims=%v invalid for %s", tiA.Dims, downType)
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: append([]uint64(nil), tiA.Dims...),
			Type: downType,
		}, nil

	default:
		return gguf.WriteTensorSpec{}, fmt.Errorf("unknown tensorKind %d", spec.kind)
	}
}

func convertNormSub1(gf *gguf.File, ti *gguf.TensorInfo) ([]byte, error) {
	raw, err := gf.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	n := int(ti.NumElements())
	vals := make([]float32, n)
	if err := quant.DequantizeRow(ti.Type, raw, vals); err != nil {
		return nil, err
	}
	out := make([]byte, n*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v-1.0))
	}
	return out, nil
}

func convertToBF16(gf *gguf.File, ti *gguf.TensorInfo) ([]byte, error) {
	raw, err := gf.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	if ti.Type == gguf.TypeBF16 {
		return raw, nil
	}
	n := int(ti.NumElements())
	vals := make([]float32, n)
	if err := quant.DequantizeRow(ti.Type, raw, vals); err != nil {
		return nil, err
	}
	out := make([]byte, n*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(out[i*2:], quant.F32ToBF16(v))
	}
	return out, nil
}

func splitEHProjHalf(gf *gguf.File, ti *gguf.TensorInfo, secondHalf bool) ([]byte, error) {
	rawBF16, err := convertToBF16(gf, ti)
	if err != nil {
		return nil, err
	}
	cols := int(ti.Dims[0])
	rows := int(ti.Dims[1])
	halfCols := cols / 2
	rowBytes := cols * 2
	halfBytes := halfCols * 2
	colOff := 0
	if secondHalf {
		colOff = halfBytes
	}
	out := make([]byte, rows*halfBytes)
	for r := range rows {
		copy(out[r*halfBytes:(r+1)*halfBytes], rawBF16[r*rowBytes+colOff:r*rowBytes+colOff+halfBytes])
	}
	return out, nil
}

func quantizeSlice(srcType, dstType gguf.TensorType, src []byte, dst []byte, nElems int) error {
	if srcType == gguf.TypeBF16 {
		switch dstType {
		case gguf.TypeQ2_0:
			return quant.QuantizeBF16ToQ2_0(src, dst, nElems, 1)
		case gguf.TypeIQ4_NL:
			return quant.QuantizeBF16ToIQ4_NL(src, dst, nElems, 1)
		case gguf.TypeQ8_0:
			return quant.QuantizeBF16ToQ8_0(src, dst, nElems, 1)
		}
	}
	// Fallback for F32 / F16 input experts.
	vals := make([]float32, nElems)
	if err := quant.DequantizeRow(srcType, src, vals); err != nil {
		return err
	}
	switch dstType {
	case gguf.TypeQ2_0:
		nb := nElems / 64
		for b := range nb {
			quant.QuantizeQ2_0Block(vals[b*64:(b+1)*64], dst[b*18:b*18+18])
		}
		return nil
	case gguf.TypeIQ4_NL:
		nb := nElems / 32
		for b := range nb {
			quant.QuantizeIQ4_NLBlock(vals[b*32:(b+1)*32], dst[b*18:b*18+18])
		}
		return nil
	case gguf.TypeQ8_0:
		nb := nElems / 32
		for b := range nb {
			quant.QuantizeQ8_0Block(vals[b*32:(b+1)*32], dst[b*34:b*34+34])
		}
		return nil
	default:
		return fmt.Errorf("unsupported target expert type %s", dstType)
	}
}

type gateUpQuantArgs struct {
	gw      *gguf.Writer
	dstName string
	gf      *gguf.File
	tiGate  *gguf.TensorInfo
	tiUp    *gguf.TensorInfo
	dstType gguf.TensorType
	workers int
}

func streamExpertsGateUpQuant(a gateUpQuantArgs) (int64, error) {
	rawGate, err := a.gf.RawBytes(a.tiGate)
	if err != nil {
		return 0, err
	}
	rawUp, err := a.gf.RawBytes(a.tiUp)
	if err != nil {
		return 0, err
	}
	w, totalSz, err := a.gw.BeginTensor(a.dstName)
	if err != nil {
		return 0, err
	}

	qkU64, bbU64, _ := a.dstType.BlockSpec()
	qk, bb := int(qkU64), int(bbU64)
	nExp := int(a.tiGate.Dims[2])
	elemsPerHalf := int(a.tiGate.Dims[0] * a.tiGate.Dims[1])
	blocksPerHalf := elemsPerHalf / qk
	qHalfBytes := blocksPerHalf * bb
	qExpBytes := qHalfBytes * 2
	srcGateStride := len(rawGate) / nExp
	srcUpStride := len(rawUp) / nExp

	batchExps := min(max(a.workers, 1), 16, nExp)
	buf := make([]byte, batchExps*qExpBytes)

	var written uint64
	for e0 := 0; e0 < nExp; e0 += batchExps {
		cnt := min(batchExps, nExp-e0)
		if err := parallelFor(cnt*2, a.workers, func(task int) error {
			localE := task / 2
			isUp := (task % 2) == 1
			e := e0 + localE
			if !isUp {
				src := rawGate[e*srcGateStride : (e+1)*srcGateStride]
				dst := buf[localE*qExpBytes : localE*qExpBytes+qHalfBytes]
				return quantizeSlice(a.tiGate.Type, a.dstType, src, dst, elemsPerHalf)
			}
			src := rawUp[e*srcUpStride : (e+1)*srcUpStride]
			dst := buf[localE*qExpBytes+qHalfBytes : (localE+1)*qExpBytes]
			return quantizeSlice(a.tiUp.Type, a.dstType, src, dst, elemsPerHalf)
		}); err != nil {
			return 0, err
		}
		chunk := buf[:cnt*qExpBytes]
		if _, err := writeAll(w, chunk); err != nil {
			return 0, err
		}
		written += uint64(len(chunk))
	}
	if written != totalSz {
		return 0, fmt.Errorf("wrote %d bytes != expected %d", written, totalSz)
	}
	if err := a.gw.EndTensor(written); err != nil {
		return 0, err
	}
	return int64(nExp) * int64(blocksPerHalf) * 2, nil
}

func streamExpertsDownQuant(
	gw *gguf.Writer,
	dstName string,
	gf *gguf.File,
	tiDown *gguf.TensorInfo,
	dstType gguf.TensorType,
	workers int,
) (int64, error) {
	rawDown, err := gf.RawBytes(tiDown)
	if err != nil {
		return 0, err
	}
	w, totalSz, err := gw.BeginTensor(dstName)
	if err != nil {
		return 0, err
	}

	qkU64, bbU64, _ := dstType.BlockSpec()
	qk, bb := int(qkU64), int(bbU64)
	nExp := int(tiDown.Dims[2])
	elemsPerExp := int(tiDown.Dims[0] * tiDown.Dims[1])
	blocksPerExp := elemsPerExp / qk
	qExpBytes := blocksPerExp * bb
	srcStride := len(rawDown) / nExp

	batchExps := max(workers, 1)
	if batchExps > 16 {
		batchExps = 16
	}
	if batchExps > nExp {
		batchExps = nExp
	}
	buf := make([]byte, batchExps*qExpBytes)

	var written uint64
	for e0 := 0; e0 < nExp; e0 += batchExps {
		cnt := batchExps
		if e0+cnt > nExp {
			cnt = nExp - e0
		}
		if err := parallelFor(cnt, workers, func(localE int) error {
			e := e0 + localE
			src := rawDown[e*srcStride : (e+1)*srcStride]
			dst := buf[localE*qExpBytes : (localE+1)*qExpBytes]
			return quantizeSlice(tiDown.Type, dstType, src, dst, elemsPerExp)
		}); err != nil {
			return 0, err
		}
		chunk := buf[:cnt*qExpBytes]
		if _, err := writeAll(w, chunk); err != nil {
			return 0, err
		}
		written += uint64(len(chunk))
	}
	if written != totalSz {
		return 0, fmt.Errorf("wrote %d bytes != expected %d", written, totalSz)
	}
	if err := gw.EndTensor(written); err != nil {
		return 0, err
	}
	return int64(nExp) * int64(blocksPerExp), nil
}

func parallelFor(n int, workers int, fn func(i int) error) error {
	if n <= 1 || workers <= 1 {
		for i := range n {
			if err := fn(i); err != nil {
				return err
			}
		}
		return nil
	}
	workers = min(workers, n)
	p := &parallelState{n: n, fn: fn}
	var wg sync.WaitGroup
	for range workers {
		wg.Go(p.runWorker)
	}
	wg.Wait()
	return p.firstErr
}

type parallelState struct {
	mu       sync.Mutex
	n        int
	nextIdx  int
	firstErr error
	fn       func(i int) error
}

func (p *parallelState) runWorker() {
	for {
		p.mu.Lock()
		if p.firstErr != nil || p.nextIdx >= p.n {
			p.mu.Unlock()
			return
		}
		i := p.nextIdx
		p.nextIdx++
		p.mu.Unlock()
		if err := p.fn(i); err != nil {
			p.mu.Lock()
			if p.firstErr == nil {
				p.firstErr = err
			}
			p.mu.Unlock()
			return
		}
	}
}

func writeAll(w io.Writer, p []byte) (int, error) {
	total := 0
	for total < len(p) {
		n, err := w.Write(p[total:])
		total += n
		if err != nil {
			return total, err
		}
	}
	return total, nil
}
