package mtpconvert

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

func makeF32Bytes(vals []float32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func makeBF16Bytes(vals []float32) []byte {
	b := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[i*2:], quant.F32ToBF16(v))
	}
	return b
}

func TestConvertSyntheticEndToEnd(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in-shared-bf16.gguf")
	outPath := filepath.Join(dir, "out-mtp-q2_0.gguf")

	// Scaled-down dimensions (keeping inner expert dims multiple of 64).
	const (
		dim   = 64
		hcDim = 128
		rank  = 32
		ffDim = 64
		nExp  = 4
	)

	type srcTensor struct {
		name string
		dims []uint64
		typ  gguf.TensorType
		data []byte
	}
	var srcs []srcTensor
	addF32 := func(name string, dims []uint64, fn func(i int) float32) {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = fn(i)
		}
		srcs = append(srcs, srcTensor{name: "blk.48." + name, dims: dims, typ: gguf.TypeF32, data: makeF32Bytes(vals)})
	}
	addBF16 := func(name string, dims []uint64, fn func(i int) float32) {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = fn(i)
		}
		srcs = append(srcs, srcTensor{name: "blk.48." + name, dims: dims, typ: gguf.TypeBF16, data: makeBF16Bytes(vals)})
	}

	// 9 Norms (already +1.0 as in Unsloth BF16)
	addF32("nextn.enorm.weight", []uint64{dim}, func(i int) float32 { return 1.0 + float32(i)*0.01 })
	addF32("nextn.hnorm.weight", []uint64{hcDim}, func(i int) float32 { return 1.0 - float32(i)*0.005 })
	addF32("nextn.hc_head_norm.weight", []uint64{hcDim}, func(i int) float32 { return 1.25 })
	addF32("hc_attn_norm.weight", []uint64{hcDim}, func(i int) float32 { return 0.75 })
	addF32("hc_ffn_norm.weight", []uint64{hcDim}, func(i int) float32 { return 1.5 })
	addF32("attn_q_norm.weight", []uint64{32}, func(i int) float32 { return 2.0 })
	addF32("attn_k_norm.weight", []uint64{32}, func(i int) float32 { return 1.125 })
	addF32("indexer.q_norm.weight", []uint64{16}, func(i int) float32 { return 1.0 })
	addF32("indexer.k_norm.weight", []uint64{16}, func(i int) float32 { return 0.5 })

	// eh_proj [2*dim, dim]: first half positive, second half negative
	addBF16("nextn.eh_proj.weight", []uint64{2 * dim, dim}, func(i int) float32 {
		r := i / (2 * dim)
		c := i % (2 * dim)
		if c < dim {
			return float32(r+1) + float32(c)*0.01
		}
		return -(float32(r+1) + float32(c-dim)*0.01)
	})

	// Indexer q/k
	addBF16("indexer.q_proj.weight", []uint64{dim, 16}, func(i int) float32 { return float32(i%17) * 0.25 })
	addBF16("indexer.k_proj.weight", []uint64{dim, 8}, func(i int) float32 { return -float32(i%13) * 0.25 })

	// Router gates (F32 -> BF16)
	addF32("ffn_gate_inp.weight", []uint64{dim, nExp}, func(i int) float32 { return float32(i-10) * 0.125 })
	addF32("ffn_gate_inp_shexp.weight", []uint64{dim, 1}, func(i int) float32 { return float32(i) * 0.0625 })

	// 15 direct BF16 dense tensors
	addBF16("nextn.hc_head_down.weight", []uint64{hcDim, rank}, func(i int) float32 { return 0.5 })
	addBF16("nextn.hc_head_up.weight", []uint64{rank, hcDim}, func(i int) float32 { return -0.5 })
	addBF16("hc_attn_inject.weight", []uint64{hcDim, 4}, func(i int) float32 { return 0.25 })
	addBF16("hc_attn_down.weight", []uint64{hcDim, rank}, func(i int) float32 { return 0.125 })
	addBF16("hc_attn_up.weight", []uint64{rank, hcDim}, func(i int) float32 { return -0.125 })
	addBF16("hc_ffn_inject.weight", []uint64{hcDim, 4}, func(i int) float32 { return 0.75 })
	addBF16("hc_ffn_down.weight", []uint64{hcDim, rank}, func(i int) float32 { return 0.25 })
	addBF16("hc_ffn_up.weight", []uint64{rank, hcDim}, func(i int) float32 { return -0.25 })
	addBF16("attn_q.weight", []uint64{dim, dim * 2}, func(i int) float32 { return 0.125 })
	addBF16("attn_k.weight", []uint64{dim, dim / 2}, func(i int) float32 { return 0.25 })
	addBF16("attn_v.weight", []uint64{dim, dim / 2}, func(i int) float32 { return -0.25 })
	addBF16("attn_output.weight", []uint64{dim, dim}, func(i int) float32 { return 0.5 })
	addBF16("ffn_gate_shexp.weight", []uint64{dim, ffDim}, func(i int) float32 { return 0.125 })
	addBF16("ffn_up_shexp.weight", []uint64{dim, ffDim}, func(i int) float32 { return 0.25 })
	addBF16("ffn_down_shexp.weight", []uint64{ffDim, dim}, func(i int) float32 { return -0.125 })

	// 3 MoE Expert tensors using exact Q2_0 codebook points per expert for deterministic verification!
	addBF16("ffn_gate_exps.weight", []uint64{dim, ffDim, nExp}, func(i int) float32 {
		e := i / (dim * ffDim)
		d := float32(e+1) * 0.125
		return d * float32((i%4)-1)
	})
	addBF16("ffn_up_exps.weight", []uint64{dim, ffDim, nExp}, func(i int) float32 {
		e := i / (dim * ffDim)
		d := -float32(e+1) * 0.125
		return d * float32((i%4)-1)
	})
	addBF16("ffn_down_exps.weight", []uint64{ffDim, dim, nExp}, func(i int) float32 {
		e := i / (dim * ffDim)
		d := float32(e+2) * 0.0625
		return d * float32((i%4)-1)
	})

	// Write synthetic input GGUF
	inFile, err := os.Create(inPath)
	if err != nil {
		t.Fatalf("create in: %v", err)
	}
	specs := make([]gguf.WriteTensorSpec, len(srcs))
	for i, s := range srcs {
		specs[i] = gguf.WriteTensorSpec{Name: s.name, Dims: s.dims, Type: s.typ}
	}
	gw, err := gguf.NewWriter(inFile, 32, []gguf.KVEntry{
		{Key: "general.architecture", Type: gguf.ValString, Value: "qwen4exp"},
	}, specs)
	if err != nil {
		t.Fatalf("NewWriter: %v", err)
	}
	for _, s := range srcs {
		if err := gw.WriteTensor(s.name, s.data); err != nil {
			t.Fatalf("WriteTensor %s: %v", s.name, err)
		}
	}
	if err := gw.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
	_ = inFile.Close()

	// Run Convert
	stats, err := Convert(Options{
		InputPath:  inPath,
		OutputPath: outPath,
		Workers:    2,
	})
	if err != nil {
		t.Fatalf("Convert: %v", err)
	}
	if stats.TensorCount != 31 {
		t.Fatalf("TensorCount=%d, want 31", stats.TensorCount)
	}

	// Verify converted GGUF
	outGF, err := gguf.Open(outPath, gguf.OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("Open output: %v", err)
	}
	defer func() { _ = outGF.Close() }()
	if len(outGF.Tensors) != 31 {
		t.Fatalf("output tensors=%d, want 31", len(outGF.Tensors))
	}

	// 1. Verify norm -1.0
	enormTi := outGF.TensorMap["mtp.pre_fc_norm_embedding.weight"]
	enormRaw, _ := outGF.RawBytes(enormTi)
	enormVals := make([]float32, dim)
	_ = quant.DequantizeRow(enormTi.Type, enormRaw, enormVals)
	for i := range dim {
		want := float32(i) * 0.01
		if math.Abs(float64(enormVals[i]-want)) > 1e-6 {
			t.Fatalf("enorm[%d]=%v, want %v", i, enormVals[i], want)
		}
	}

	// 2. Verify eh_proj split
	fcEmbTi := outGF.TensorMap["mtp.fc_embedding.weight"]
	fcHidTi := outGF.TensorMap["mtp.fc_hidden.weight"]
	fcEmbRaw, _ := outGF.RawBytes(fcEmbTi)
	fcHidRaw, _ := outGF.RawBytes(fcHidTi)
	fcEmbVals := make([]float32, dim*dim)
	fcHidVals := make([]float32, dim*dim)
	_ = quant.DequantizeRow(fcEmbTi.Type, fcEmbRaw, fcEmbVals)
	_ = quant.DequantizeRow(fcHidTi.Type, fcHidRaw, fcHidVals)
	for r := range dim {
		for c := range dim {
			if fcEmbVals[r*dim+c] <= 0 {
				t.Fatalf("fc_embedding[%d,%d]=%v expected > 0", r, c, fcEmbVals[r*dim+c])
			}
			if fcHidVals[r*dim+c] >= 0 {
				t.Fatalf("fc_hidden[%d,%d]=%v expected < 0", r, c, fcHidVals[r*dim+c])
			}
		}
	}

	// 3. Verify indexer Q+K concat
	inGF, _ := gguf.Open(inPath, gguf.OpenOptions{Mmap: true})
	defer func() { _ = inGF.Close() }()
	qRaw, _ := inGF.RawBytes(inGF.TensorMap["blk.48.indexer.q_proj.weight"])
	kRaw, _ := inGF.RawBytes(inGF.TensorMap["blk.48.indexer.k_proj.weight"])
	qkRaw, _ := outGF.RawBytes(outGF.TensorMap["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"])
	wantQK := append(append([]byte(nil), qRaw...), kRaw...)
	if !bytes.Equal(qkRaw, wantQK) {
		t.Fatalf("index_qk_proj concat mismatch")
	}

	// 4. Verify F32 -> BF16 gate
	gateTi := outGF.TensorMap["mtp.layers.0.mlp.gate.weight"]
	if gateTi.Type != gguf.TypeBF16 {
		t.Fatalf("mlp.gate type=%s, want BF16", gateTi.Type)
	}

	// 5. Verify MoE gate_up_proj expert interleaving & exact Q2_0 recovery
	guTi := outGF.TensorMap["mtp.layers.0.mlp.experts.gate_up_proj"]
	if guTi.Type != gguf.TypeQ2_0 {
		t.Fatalf("gate_up_proj type=%s, want Q2_0", guTi.Type)
	}
	guRaw, _ := outGF.RawBytes(guTi)
	expStride := int(guTi.SizeBytes) / nExp
	halfBytes := expStride / 2
	dec := make([]float32, dim*ffDim)
	for e := range nExp {
		// Gate half (d > 0)
		if err := quant.DequantizeRow(gguf.TypeQ2_0, guRaw[e*expStride:e*expStride+halfBytes], dec); err != nil {
			t.Fatalf("dequant gate e=%d: %v", e, err)
		}
		dGate := float32(e+1) * 0.125
		for i := range 64 {
			want := dGate * float32((i%4)-1)
			if math.Abs(float64(dec[i]-want)) > 1e-4 {
				t.Fatalf("gate e=%d [%d]: got %v, want %v", e, i, dec[i], want)
			}
		}
		// Up half (d < 0)
		if err := quant.DequantizeRow(gguf.TypeQ2_0, guRaw[e*expStride+halfBytes:(e+1)*expStride], dec); err != nil {
			t.Fatalf("dequant up e=%d: %v", e, err)
		}
		dUp := -float32(e+1) * 0.125
		for i := range 64 {
			want := dUp * float32((i%4)-1)
			if math.Abs(float64(dec[i]-want)) > 1e-4 {
				t.Fatalf("up e=%d [%d]: got %v, want %v", e, i, dec[i], want)
			}
		}
	}
}

func TestConvertVerifyRealModelTensors(t *testing.T) {
	bf16Path := os.Getenv("SINFERENCE_MTP_BF16")
	newPath := os.Getenv("SINFERENCE_MTP_OUT")
	if bf16Path == "" || newPath == "" {
		t.Skip("set SINFERENCE_MTP_BF16 and SINFERENCE_MTP_OUT to run real-model audit")
	}
	oldPath := os.Getenv("SINFERENCE_MTP_REF")

	bfF, err := gguf.Open(bf16Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatalf("open bf16: %v", err)
	}
	defer func() { _ = bfF.Close() }()
	newF, err := gguf.Open(newPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatalf("open new: %v", err)
	}
	defer func() { _ = newF.Close() }()

	if len(newF.Tensors) != 31 {
		t.Fatalf("new tensor count=%d, want 31", len(newF.Tensors))
	}

	// Verify Q2_0 reconstruction cosine & RMSE against BF16 ground truth on first 8 experts of down_proj & gate_up_proj.
	checkCos := func(label string, bfRaw []byte, qRaw []byte, nElems int) {
		bfVals := make([]float32, nElems)
		qVals := make([]float32, nElems)
		if err := quant.DequantizeRow(gguf.TypeBF16, bfRaw[:nElems*2], bfVals); err != nil {
			t.Fatalf("%s dequant bf16: %v", label, err)
		}
		if err := quant.DequantizeRow(gguf.TypeQ2_0, qRaw[:(nElems/64)*18], qVals); err != nil {
			t.Fatalf("%s dequant q2_0: %v", label, err)
		}
		var dot, na, nb, mse float64
		for i := range bfVals {
			fa, fb := float64(bfVals[i]), float64(qVals[i])
			dot += fa * fb
			na += fa * fa
			nb += fb * fb
			d := fa - fb
			mse += d * d
		}
		cos := dot / math.Sqrt(na*nb)
		rmse := math.Sqrt(mse / float64(nElems))
		t.Logf("%-22s (%d elems): cos=%.6f rmse=%.6f", label, nElems, cos, rmse)
		if cos < 0.90 {
			t.Fatalf("%s cos=%.6f < 0.90", label, cos)
		}
	}

	const checkExps = 8
	const expElems = 640 * 2560
	bfDownRaw, _ := bfF.RawBytes(bfF.TensorMap["blk.48.ffn_down_exps.weight"])
	newDownRaw, _ := newF.RawBytes(newF.TensorMap["mtp.layers.0.mlp.experts.down_proj"])
	checkCos("new down_proj vs BF16", bfDownRaw, newDownRaw, expElems*checkExps)

	bfGateRaw, _ := bfF.RawBytes(bfF.TensorMap["blk.48.ffn_gate_exps.weight"])
	bfUpRaw, _ := bfF.RawBytes(bfF.TensorMap["blk.48.ffn_up_exps.weight"])
	newGURaw, _ := newF.RawBytes(newF.TensorMap["mtp.layers.0.mlp.experts.gate_up_proj"])
	halfQBytes := (expElems / 64) * 18
	checkCos("new gate[0] vs BF16", bfGateRaw[:expElems*2], newGURaw[:halfQBytes], expElems)
	checkCos("new up[0] vs BF16", bfUpRaw[:expElems*2], newGURaw[halfQBytes:2*halfQBytes], expElems)

	if oldPath != "" {
		oldF, err := gguf.Open(oldPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
		if err != nil {
			t.Fatalf("open ref: %v", err)
		}
		defer func() { _ = oldF.Close() }()

		exact := 0
		for _, ot := range oldF.Tensors {
			nt, ok := newF.TensorMap[ot.Name]
			if !ok {
				t.Fatalf("missing tensor %s in converted file", ot.Name)
			}
			if ot.Type != nt.Type || ot.SizeBytes != nt.SizeBytes || len(ot.Dims) != len(nt.Dims) {
				t.Fatalf("schema mismatch on %s: ref=(%v,%s,%d) new=(%v,%s,%d)",
					ot.Name, ot.Dims, ot.Type, ot.SizeBytes, nt.Dims, nt.Type, nt.SizeBytes)
			}
			for d := range ot.Dims {
				if ot.Dims[d] != nt.Dims[d] {
					t.Fatalf("dims mismatch on %s: ref=%v new=%v", ot.Name, ot.Dims, nt.Dims)
				}
			}
			if ot.Type != gguf.TypeQ2_0 {
				ob, _ := oldF.RawBytes(ot)
				nb, _ := newF.RawBytes(nt)
				if bytes.Equal(ob, nb) {
					exact++
				} else {
					ov := make([]float32, ot.NumElements())
					nv := make([]float32, nt.NumElements())
					_ = quant.DequantizeRow(ot.Type, ob, ov)
					_ = quant.DequantizeRow(nt.Type, nb, nv)
					var maxD float64
					for i := range ov {
						if d := math.Abs(float64(ov[i] - nv[i])); d > maxD {
							maxD = d
						}
					}
					t.Logf("non-Q2 diff %s (%s): maxDiff=%.3e", ot.Name, ot.Type, maxD)
				}
			}
		}
		t.Logf("Non-Q2 bit-exact matches vs ref: %d / 29", exact)
		oldDownRaw, _ := oldF.RawBytes(oldF.TensorMap["mtp.layers.0.mlp.experts.down_proj"])
		checkCos("ref down_proj vs BF16", bfDownRaw, oldDownRaw, expElems*checkExps)
	}
}
