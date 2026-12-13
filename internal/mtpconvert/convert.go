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

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
)

// Options configures BF16 -> Q2_0 (Type 42) MTP GGUF conversion.
type Options struct {
	InputPath  string
	OutputPath string
	Workers    int // <= 0 uses runtime.NumCPU()
	Logf       func(format string, args ...any)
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
	defer gf.Close()

	prefix, err := detectBlockPrefix(gf)
	if err != nil {
		return Stats{}, err
	}
	logf("opened %s (%d tensors, %.2f MiB, prefix=%q, workers=%d)",
		opts.InputPath, len(gf.Tensors), float64(gf.FileSize)/(1024*1024), prefix, workers)

	// Sort output tensor declarations deterministically by dstName.
	ordered := append([]outSpec(nil), canonicalOutputs...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].dstName < ordered[j].dstName })

	// Resolve and validate all output tensor specs before writing anything.
	writeSpecs := make([]gguf.WriteTensorSpec, len(ordered))
	for i, spec := range ordered {
		ws, err := resolveOutputSpec(gf, prefix, spec)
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
		{Key: "general.file_type", Type: gguf.ValUint32, Value: uint32(gguf.TypeQ2_0)},
	}
	gw, err := gguf.NewWriter(outFile, gguf.DefaultAlignment, kvs, writeSpecs)
	if err != nil {
		return Stats{}, fmt.Errorf("init GGUF writer: %w", err)
	}

	var totalQBlocks int64
	for i, spec := range ordered {
		switch spec.kind {
		case kindNormSub1:
			ti := gf.TensorMap[prefix+spec.srcA]
			data, err := convertNormSub1(gf, ti)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			if err := gw.WriteTensor(spec.dstName, data); err != nil {
				return Stats{}, err
			}

		case kindCopyBF16:
			ti := gf.TensorMap[prefix+spec.srcA]
			data, err := convertToBF16(gf, ti)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			if err := gw.WriteTensor(spec.dstName, data); err != nil {
				return Stats{}, err
			}

		case kindToBF16:
			ti := gf.TensorMap[prefix+spec.srcA]
			data, err := convertToBF16(gf, ti)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			if err := gw.WriteTensor(spec.dstName, data); err != nil {
				return Stats{}, err
			}

		case kindSplitFirst, kindSplitSecond:
			ti := gf.TensorMap[prefix+spec.srcA]
			data, err := splitEHProjHalf(gf, ti, spec.kind == kindSplitSecond)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			if err := gw.WriteTensor(spec.dstName, data); err != nil {
				return Stats{}, err
			}

		case kindConcatRows:
			tiA := gf.TensorMap[prefix+spec.srcA]
			tiB := gf.TensorMap[prefix+spec.srcB]
			rawA, err := convertToBF16(gf, tiA)
			if err != nil {
				return Stats{}, fmt.Errorf("%s (A): %w", spec.dstName, err)
			}
			rawB, err := convertToBF16(gf, tiB)
			if err != nil {
				return Stats{}, fmt.Errorf("%s (B): %w", spec.dstName, err)
			}
			w, sz, err := gw.BeginTensor(spec.dstName)
			if err != nil {
				return Stats{}, err
			}
			if uint64(len(rawA)+len(rawB)) != sz {
				return Stats{}, fmt.Errorf("%s: concat len %d != %d", spec.dstName, len(rawA)+len(rawB), sz)
			}
			if _, err := w.Write(rawA); err != nil {
				return Stats{}, err
			}
			if _, err := w.Write(rawB); err != nil {
				return Stats{}, err
			}
			if err := gw.EndTensor(sz); err != nil {
				return Stats{}, err
			}

		case kindExpertsGateUpQ2:
			tiGate := gf.TensorMap[prefix+spec.srcA]
			tiUp := gf.TensorMap[prefix+spec.srcB]
			tStart := time.Now()
			nb, err := streamExpertsGateUpQ2(gw, spec.dstName, gf, tiGate, tiUp, workers)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			totalQBlocks += nb
			logf("quantized %s (%v, %d blocks) in %.2fs", spec.dstName, writeSpecs[i].Dims, nb, time.Since(tStart).Seconds())

		case kindExpertsDownQ2:
			tiDown := gf.TensorMap[prefix+spec.srcA]
			tStart := time.Now()
			nb, err := streamExpertsDownQ2(gw, spec.dstName, gf, tiDown, workers)
			if err != nil {
				return Stats{}, fmt.Errorf("%s: %w", spec.dstName, err)
			}
			totalQBlocks += nb
			logf("quantized %s (%v, %d blocks) in %.2fs", spec.dstName, writeSpecs[i].Dims, nb, time.Since(tStart).Seconds())
		}
	}

	if err := gw.Finish(); err != nil {
		return Stats{}, fmt.Errorf("finish GGUF: %w", err)
	}
	if err := outFile.Sync(); err != nil {
		return Stats{}, fmt.Errorf("sync output file: %w", err)
	}
	st, err := outFile.Stat()
	if err != nil {
		return Stats{}, fmt.Errorf("stat output file: %w", err)
	}
	if err := outFile.Close(); err != nil {
		return Stats{}, fmt.Errorf("close output file: %w", err)
	}
	if err := os.Rename(tmpPath, opts.OutputPath); err != nil {
		return Stats{}, fmt.Errorf("rename %s -> %s: %w", tmpPath, opts.OutputPath, err)
	}
	cleanup = false

	return Stats{
		InputBytes:      gf.FileSize,
		OutputBytes:     st.Size(),
		TensorCount:     len(writeSpecs),
		QuantizedBlocks: totalQBlocks,
		Elapsed:         time.Since(t0),
	}, nil
}

func detectBlockPrefix(gf *gguf.File) (string, error) {
	const suffix = "nextn.eh_proj.weight"
	for _, ti := range gf.Tensors {
		if strings.HasSuffix(ti.Name, suffix) {
			return strings.TrimSuffix(ti.Name, suffix), nil
		}
	}
	return "", fmt.Errorf("input GGUF does not contain *%s (not a Qwen3.8-Flash-Next BF16 MTP GGUF)", suffix)
}

func resolveOutputSpec(gf *gguf.File, prefix string, spec outSpec) (gguf.WriteTensorSpec, error) {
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
		if tiA.Dims[0]%64 != 0 {
			return gguf.WriteTensorSpec{}, fmt.Errorf("expert inner dim %d not multiple of 64", tiA.Dims[0])
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: []uint64{tiA.Dims[0], tiA.Dims[1] * 2, tiA.Dims[2]},
			Type: gguf.TypeQ2_0,
		}, nil

	case kindExpertsDownQ2:
		if len(tiA.Dims) != 3 || tiA.Dims[0]%64 != 0 {
			return gguf.WriteTensorSpec{}, fmt.Errorf("down expert dims=%v invalid for Q2_0", tiA.Dims)
		}
		return gguf.WriteTensorSpec{
			Name: spec.dstName,
			Dims: append([]uint64(nil), tiA.Dims...),
			Type: gguf.TypeQ2_0,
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
	for r := 0; r < rows; r++ {
		copy(out[r*halfBytes:(r+1)*halfBytes], rawBF16[r*rowBytes+colOff:r*rowBytes+colOff+halfBytes])
	}
	return out, nil
}

func quantizeSliceToQ2_0(typ gguf.TensorType, src []byte, dst []byte, nElems int) error {
	if typ == gguf.TypeBF16 {
		return quant.QuantizeBF16ToQ2_0(src, dst, nElems, 1)
	}
	// Fallback for F32 / F16 input experts.
	vals := make([]float32, nElems)
	if err := quant.DequantizeRow(typ, src, vals); err != nil {
		return err
	}
	nb := nElems / 64
	for b := 0; b < nb; b++ {
		quant.QuantizeQ2_0Block(vals[b*64:(b+1)*64], dst[b*18:b*18+18])
	}
	return nil
}

func streamExpertsGateUpQ2(
	gw *gguf.Writer,
	dstName string,
	gf *gguf.File,
	tiGate, tiUp *gguf.TensorInfo,
	workers int,
) (int64, error) {
	rawGate, err := gf.RawBytes(tiGate)
	if err != nil {
		return 0, err
	}
	rawUp, err := gf.RawBytes(tiUp)
	if err != nil {
		return 0, err
	}
	w, totalSz, err := gw.BeginTensor(dstName)
	if err != nil {
		return 0, err
	}

	nExp := int(tiGate.Dims[2])
	elemsPerHalf := int(tiGate.Dims[0] * tiGate.Dims[1])
	blocksPerHalf := elemsPerHalf / 64
	qHalfBytes := blocksPerHalf * 18
	qExpBytes := qHalfBytes * 2
	srcGateStride := len(rawGate) / nExp
	srcUpStride := len(rawUp) / nExp

	batchExps := workers
	if batchExps < 1 {
		batchExps = 1
	}
	if batchExps > 32 {
		batchExps = 32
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
		if err := parallelFor(cnt*2, workers, func(task int) error {
			localE := task / 2
			isUp := (task % 2) == 1
			e := e0 + localE
			if !isUp {
				src := rawGate[e*srcGateStride : (e+1)*srcGateStride]
				dst := buf[localE*qExpBytes : localE*qExpBytes+qHalfBytes]
				return quantizeSliceToQ2_0(tiGate.Type, src, dst, elemsPerHalf)
			}
			src := rawUp[e*srcUpStride : (e+1)*srcUpStride]
			dst := buf[localE*qExpBytes+qHalfBytes : (localE+1)*qExpBytes]
			return quantizeSliceToQ2_0(tiUp.Type, src, dst, elemsPerHalf)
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
	return int64(nExp) * int64(blocksPerHalf) * 2, nil
}

func streamExpertsDownQ2(
	gw *gguf.Writer,
	dstName string,
	gf *gguf.File,
	tiDown *gguf.TensorInfo,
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

	nExp := int(tiDown.Dims[2])
	elemsPerExp := int(tiDown.Dims[0] * tiDown.Dims[1])
	blocksPerExp := elemsPerExp / 64
	qExpBytes := blocksPerExp * 18
	srcStride := len(rawDown) / nExp

	batchExps := workers
	if batchExps < 1 {
		batchExps = 1
	}
	if batchExps > 32 {
		batchExps = 32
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
			return quantizeSliceToQ2_0(tiDown.Type, src, dst, elemsPerExp)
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
		for i := 0; i < n; i++ {
			if err := fn(i); err != nil {
				return err
			}
		}
		return nil
	}
	if workers > n {
		workers = n
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
		nextIdx  int
	)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				if firstErr != nil || nextIdx >= n {
					mu.Unlock()
					return
				}
				i := nextIdx
				nextIdx++
				mu.Unlock()

				if err := fn(i); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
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
