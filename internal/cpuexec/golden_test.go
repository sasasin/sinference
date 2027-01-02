package cpuexec

import (
	"encoding/binary"
	"hash/fnv"
	"math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

func TestPoolOwnsCopiedTables(t *testing.T) {
	pool := NewPool(2)
	defer pool.Close()
	if !pool.tablesOwned() {
		t.Fatalf("expected C pool to hold independent byte-exact copies of quant tables")
	}
}

func hashF32Slice(s []float32) uint64 {
	h := fnv.New64a()
	var buf [4]byte
	for _, v := range s {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		_, _ = h.Write(buf[:])
	}
	return h.Sum64()
}

func hashI32Slice(s []int32) uint64 {
	h := fnv.New64a()
	var buf [4]byte
	for _, v := range s {
		binary.LittleEndian.PutUint32(buf[:], uint32(v))
		_, _ = h.Write(buf[:])
	}
	return h.Sum64()
}

func hashI8Slice(s []int8) uint64 {
	h := fnv.New64a()
	buf := make([]byte, len(s))
	for i, v := range s {
		buf[i] = byte(v)
	}
	_, _ = h.Write(buf)
	return h.Sum64()
}

func quantBlockInfo(typ gguf.TensorType) (blockElems, blockBytes int) {
	switch typ {
	case gguf.TypeQ5_0:
		return 32, 22
	case gguf.TypeQ8_0:
		return 32, 34
	case gguf.TypeIQ4_NL:
		return 32, 18
	case gguf.TypeQ2_0:
		return 64, 18
	case gguf.TypeIQ2_XXS:
		return 256, 66
	case gguf.TypeIQ2_S:
		return 256, 82
	default:
		panic("unsupported test quant type")
	}
}

func makeSynthQuantMatrix(typ gguf.TensorType, rows, cols int, seed uint64) []byte {
	elems, bbytes := quantBlockInfo(typ)
	nblk := (rows * cols) / elems
	out := make([]byte, nblk*bbytes)
	st := seed
	next := func() uint64 {
		st ^= st << 13
		st ^= st >> 7
		st ^= st << 17
		return st
	}
	// Small normal finite FP16 scales in [~0.001 .. 0.0078] (model-realistic magnitudes, no subnormals/NaN/Inf).
	scales := [4]uint16{0x1400, 0x1800, 0x1C00, 0x2000}
	for b := range nblk {
		off := b * bbytes
		sc := scales[next()%4]
		binary.LittleEndian.PutUint16(out[off:off+2], sc)
		for i := 2; i < bbytes; i++ {
			out[off+i] = byte(next())
		}
	}
	return out
}

func compareF32(got, want []float32) (cos, maxDiff float64) {
	var dot, na, nb float64
	for i := range want {
		a, b := float64(got[i]), float64(want[i])
		dot += a * b
		na += a * a
		nb += b * b
		if d := math.Abs(a - b); d > maxDiff {
			maxDiff = d
		}
	}
	cos = dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
	return cos, maxDiff
}

func TestCPUKernelsGolden0ULP(t *testing.T) {
	pool := NewPool(4)
	defer pool.Close()

	const (
		D       = 256
		FFN     = 256
		batchT  = 4
		nHeads  = 4
		keyDim  = 128
		nBlocks = 64
		topK    = 16
	)

	x := make([]float32, batchT*D)
	for i := range x {
		x[i] = float32(((i*37+13)%97)-48) * 0.025
	}

	type combo struct {
		name      string
		gateType  gguf.TensorType
		downType  gguf.TensorType
		wantT1    uint64
		wantBatch uint64
	}
	combos := []combo{
		{"IQ2_XXS+IQ4_NL", gguf.TypeIQ2_XXS, gguf.TypeIQ4_NL, 0x6ec261c57dd2f952, 0x5a3925f0370b5433},
		{"IQ2_XXS+Q2_0", gguf.TypeIQ2_XXS, gguf.TypeQ2_0, 0x7b67ef420d45fa9e, 0xa6ca5724a7a6eebc},
		{"IQ2_S+IQ4_NL", gguf.TypeIQ2_S, gguf.TypeIQ4_NL, 0xe2125cfc60496a0e, 0x507705c11e03914d},
		{"IQ2_S+Q5_0", gguf.TypeIQ2_S, gguf.TypeQ5_0, 0x6feb7d7374948c1a, 0x643951c5094e7ad0},
		{"Q8_0+Q8_0", gguf.TypeQ8_0, gguf.TypeQ8_0, 0xe0ba604335186b43, 0x46732840e610eddc},
	}

	for idx, c := range combos {
		t.Run(c.name, func(t *testing.T) {
			seed := uint64(0x9E3779B97F4A7C15) + uint64(idx+1)*0xBF58476D1CE4E5B9
			gW := makeSynthQuantMatrix(c.gateType, FFN, D, seed^0x111)
			uW := makeSynthQuantMatrix(c.gateType, FFN, D, seed^0x222)
			dW := makeSynthQuantMatrix(c.downType, D, FFN, seed^0x333)
			var pinner runtime.Pinner
			pinner.Pin(&gW[0])
			pinner.Pin(&uW[0])
			pinner.Pin(&dW[0])
			defer pinner.Unpin()

			// T=1
			ex1 := []MissExpert{{
				GatePtr:  unsafe.Pointer(&gW[0]),
				UpPtr:    unsafe.Pointer(&uW[0]),
				DownPtr:  unsafe.Pointer(&dW[0]),
				GateType: c.gateType,
				DownType: c.downType,
				Weight:   0.75,
				TokenIdx: 0,
			}}
			got1 := make([]float32, D)
			pool.RunExperts(ex1, x[:D], got1, D, FFN)

			gv := make([]float32, FFN)
			uv := make([]float32, FFN)
			ref1 := make([]float32, D)
			quant.MatVecF32(c.gateType, gW, FFN, D, x[:D], gv)
			quant.MatVecF32(c.gateType, uW, FFN, D, x[:D], uv)
			for i := range FFN {
				gv[i] = float32(float64(gv[i])/(1.0+math.Exp(-float64(gv[i])))) * uv[i]
			}
			quant.MatVecF32(c.downType, dW, D, FFN, gv, ref1)
			for i := range D {
				ref1[i] *= 0.75
			}
			cos1, maxDiff1 := compareF32(got1, ref1)
			if cos1 < 0.9999 || maxDiff1 > 1e-4 {
				t.Fatalf("%s T=1 ref mismatch: cos=%.8f maxDiff=%.3e", c.name, cos1, maxDiff1)
			}
			h1 := hashF32Slice(got1)

			// T=4 grouped batch (same expert evaluated across all 4 tokens)
			exB := make([]MissExpert, batchT)
			refB := make([]float32, batchT*D)
			for tok := range batchT {
				wt := float32(0.25 + float64(tok)*0.15)
				exB[tok] = MissExpert{
					GatePtr:  unsafe.Pointer(&gW[0]),
					UpPtr:    unsafe.Pointer(&uW[0]),
					DownPtr:  unsafe.Pointer(&dW[0]),
					GateType: c.gateType,
					DownType: c.downType,
					Weight:   wt,
					TokenIdx: uint32(tok),
				}
				quant.MatVecF32(c.gateType, gW, FFN, D, x[tok*D:(tok+1)*D], gv)
				quant.MatVecF32(c.gateType, uW, FFN, D, x[tok*D:(tok+1)*D], uv)
				for i := range FFN {
					gv[i] = float32(float64(gv[i])/(1.0+math.Exp(-float64(gv[i])))) * uv[i]
				}
				quant.MatVecF32(c.downType, dW, D, FFN, gv, refB[tok*D:(tok+1)*D])
				for i := range D {
					refB[tok*D+i] *= wt
				}
			}
			gotB := make([]float32, batchT*D)
			pool.RunExpertsBatch(exB, x, gotB, batchT, D, FFN)
			cosB, maxDiffB := compareF32(gotB, refB)
			if cosB < 0.9999 || maxDiffB > 1e-4 {
				t.Fatalf("%s T=4 ref mismatch: cos=%.8f maxDiff=%.3e", c.name, cosB, maxDiffB)
			}
			hB := hashF32Slice(gotB)

			t.Logf("GOLDEN %s: T1=0x%016x (cos=%.8f diff=%.2e) Batch=0x%016x (cos=%.8f diff=%.2e)",
				c.name, h1, cos1, maxDiff1, hB, cosB, maxDiffB)
			if c.wantT1 != 0 && h1 != c.wantT1 {
				t.Fatalf("%s T=1 golden hash mismatch: got 0x%016x, want 0x%016x", c.name, h1, c.wantT1)
			}
			if c.wantBatch != 0 && hB != c.wantBatch {
				t.Fatalf("%s T=4 golden hash mismatch: got 0x%016x, want 0x%016x", c.name, hB, c.wantBatch)
			}
		})
	}

	// QSA F32, QuantizeBlocksS8, QSA S8, SelectTopKBatch
	t.Run("QSA_And_TopK", func(t *testing.T) {
		const qsaT = 3
		q := make([]float32, qsaT*nHeads*keyDim)
		k := make([]float32, nBlocks*keyDim)
		for i := range q {
			q[i] = float32(((i*29+7)%61)-30) * 0.05
		}
		for i := range k {
			k[i] = float32(((i*43+11)%67)-33) * 0.05
		}
		scF32 := make([]float32, qsaT*nBlocks)
		pool.ScoreQSABlocks(q, k, scF32, QSAIndexDims{BatchT: qsaT, NHeads: nHeads, KeyDim: keyDim, NBlocks: nBlocks})

		kS8 := make([]int8, nBlocks*keyDim)
		kSc := make([]float32, nBlocks)
		QuantizeBlocksS8(k, kS8, kSc, nBlocks, keyDim)

		scS8 := make([]float32, qsaT*nBlocks)
		pool.ScoreQSABlocksS8(q, kS8, kSc, scS8, QSAIndexDims{BatchT: qsaT, NHeads: nHeads, KeyDim: keyDim, NBlocks: nBlocks})

		nBlocksTok := []int32{nBlocks - 2, nBlocks - 1, nBlocks}
		chosen := make([]int32, qsaT*topK)
		counts := make([]int32, qsaT)
		pool.SelectTopKBatch(scS8, nBlocksTok, chosen, counts, TopKBatchArgs{ScoreStride: nBlocks, BlockOffset: 3, TopK: topK, BatchT: qsaT})

		gotF32H := hashF32Slice(scF32)
		gotQuantS8H := hashI8Slice(kS8)
		gotQuantScH := hashF32Slice(kSc)
		gotS8H := hashF32Slice(scS8)
		gotTopKH := hashI32Slice(chosen)
		const (
			wantF32H     uint64 = 0x962c458deceb5c8b
			wantQuantS8H uint64 = 0x682d46b145231013
			wantQuantScH uint64 = 0xece4f99682db5725
			wantS8H      uint64 = 0x4696e0550f8d296e
			wantTopKH    uint64 = 0x10431961ab957fd0
		)
		if gotF32H != wantF32H {
			t.Fatalf("QSA F32 golden mismatch: got 0x%016x want 0x%016x", gotF32H, wantF32H)
		}
		if gotQuantS8H != wantQuantS8H {
			t.Fatalf("QuantizeBlocksS8 s8 golden mismatch: got 0x%016x want 0x%016x", gotQuantS8H, wantQuantS8H)
		}
		if gotQuantScH != wantQuantScH {
			t.Fatalf("QuantizeBlocksS8 scale golden mismatch: got 0x%016x want 0x%016x", gotQuantScH, wantQuantScH)
		}
		if gotS8H != wantS8H {
			t.Fatalf("QSA S8 golden mismatch: got 0x%016x want 0x%016x", gotS8H, wantS8H)
		}
		if gotTopKH != wantTopKH {
			t.Fatalf("SelectTopKBatch golden mismatch: got 0x%016x want 0x%016x", gotTopKH, wantTopKH)
		}
		t.Logf("GOLDEN QSA PASS: F32=0x%016x QuantS8=0x%016x QuantSc=0x%016x S8=0x%016x TopK=0x%016x",
			gotF32H, gotQuantS8H, gotQuantScH, gotS8H, gotTopKH)
	})
}
