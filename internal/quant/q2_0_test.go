package quant

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
)

func TestF32ToFP16AndBF16(t *testing.T) {
	vals := []float32{0, -0, 1.0, -1.0, 0.5, -0.25, 3.1415926, -123.456, 65504.0, -65504.0, 1e-5, -1e-5, 1e-7}
	for _, v := range vals {
		h := F32ToFP16(v)
		got := FP16ToF32(h)
		if v == 0 {
			if got != 0 {
				t.Fatalf("FP16(%v) = %v", v, got)
			}
			continue
		}
		rel := math.Abs(float64(got-v)) / math.Max(math.Abs(float64(v)), 1e-6)
		if math.Abs(float64(v)) >= 1e-4 && rel > 1e-3 {
			t.Fatalf("FP16(%v) -> %v (rel=%e)", v, got, rel)
		}

		b := F32ToBF16(v)
		gotB := BF16ToF32(b)
		relB := math.Abs(float64(gotB-v)) / math.Abs(float64(v))
		if relB > 5e-3 {
			t.Fatalf("BF16(%v) -> %v (rel=%e)", v, gotB, relB)
		}
	}
	// Check mantissa-carry edge case in F32ToFP16: 1.9999 -> 2.0 (not corrupted exp)
	if got := FP16ToF32(F32ToFP16(1.9999)); got != 2.0 {
		t.Fatalf("F32ToFP16(1.9999) = %v, want 2.0", got)
	}
	if got := FP16ToF32(F32ToFP16(100000.0)); got != 65504.0 {
		t.Fatalf("F32ToFP16(100000.0) = %v, want 65504.0", got)
	}
}

func TestQuantizeQ2_0ExactCodebookAndGaussian(t *testing.T) {
	// 1. Exact positive asymmetric codebook {-d, 0, +d, +2d}
	dPos := float32(0.25)
	in := make([]float32, 64)
	for i := 0; i < 64; i++ {
		in[i] = dPos * float32((i%4)-1)
	}
	var blk [18]byte
	QuantizeQ2_0Block(in, blk[:])
	out := make([]float32, 64)
	if err := DequantizeRow(gguf.TypeQ2_0, blk[:], out); err != nil {
		t.Fatalf("DequantizeRow: %v", err)
	}
	for i := 0; i < 64; i++ {
		if math.Abs(float64(out[i]-in[i])) > 1e-5 {
			t.Fatalf("pos exact[%d]: got %v, want %v", i, out[i], in[i])
		}
	}

	// 2. Exact negative asymmetric codebook {-2|d|, -|d|, 0, +|d|}
	dNeg := float32(-0.125)
	for i := 0; i < 64; i++ {
		in[i] = dNeg * float32((i%4)-1)
	}
	QuantizeQ2_0Block(in, blk[:])
	if err := DequantizeRow(gguf.TypeQ2_0, blk[:], out); err != nil {
		t.Fatalf("DequantizeRow neg: %v", err)
	}
	for i := 0; i < 64; i++ {
		if math.Abs(float64(out[i]-in[i])) > 1e-5 {
			t.Fatalf("neg exact[%d]: got %v, want %v", i, out[i], in[i])
		}
	}

	// 3. All zeros
	zero := make([]float32, 64)
	QuantizeQ2_0Block(zero, blk[:])
	if err := DequantizeRow(gguf.TypeQ2_0, blk[:], out); err != nil {
		t.Fatalf("DequantizeRow zero: %v", err)
	}
	for i := 0; i < 64; i++ {
		if out[i] != 0 {
			t.Fatalf("zero[%d] = %v", i, out[i])
		}
	}

	// 4. Parallel BF16 -> Q2_0 on Gaussian weights: expect cosine similarity > 0.92
	rng := rand.New(rand.NewSource(42))
	const n = 64 * 1024
	rawBF16 := make([]byte, n*2)
	ref := make([]float32, n)
	for i := 0; i < n; i++ {
		v := float32(rng.NormFloat64() * 0.05)
		b := F32ToBF16(v)
		binary.LittleEndian.PutUint16(rawBF16[i*2:], b)
		ref[i] = BF16ToF32(b)
	}
	qDst := make([]byte, (n/64)*18)
	if err := QuantizeBF16ToQ2_0(rawBF16, qDst, n, 4); err != nil {
		t.Fatalf("QuantizeBF16ToQ2_0: %v", err)
	}
	dec := make([]float32, n)
	if err := DequantizeRow(gguf.TypeQ2_0, qDst, dec); err != nil {
		t.Fatalf("DequantizeRow: %v", err)
	}
	var dot, nRef, nDec float64
	for i := 0; i < n; i++ {
		dot += float64(ref[i]) * float64(dec[i])
		nRef += float64(ref[i]) * float64(ref[i])
		nDec += float64(dec[i]) * float64(dec[i])
	}
	cos := dot / math.Sqrt(nRef*nDec)
	t.Logf("Gaussian BF16->Q2_0 (%d elems): cos=%.6f", n, cos)
	if cos < 0.92 {
		t.Fatalf("cosine similarity too low: %.6f < 0.92", cos)
	}
}

func TestQuantizeQ8_0AndIQ4_NL(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	const n = 64 * 1024
	rawBF16 := make([]byte, n*2)
	ref := make([]float32, n)
	for i := 0; i < n; i++ {
		v := float32(rng.NormFloat64() * 0.05)
		b := F32ToBF16(v)
		binary.LittleEndian.PutUint16(rawBF16[i*2:], b)
		ref[i] = BF16ToF32(b)
	}

	cosOf := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(na*nb)
	}

	// Q8_0
	q8Dst := make([]byte, (n/32)*34)
	if err := QuantizeBF16ToQ8_0(rawBF16, q8Dst, n, 4); err != nil {
		t.Fatalf("QuantizeBF16ToQ8_0: %v", err)
	}
	dec8 := make([]float32, n)
	if err := DequantizeRow(gguf.TypeQ8_0, q8Dst, dec8); err != nil {
		t.Fatalf("DequantizeRow Q8_0: %v", err)
	}
	cos8 := cosOf(ref, dec8)
	t.Logf("Gaussian BF16->Q8_0 (%d elems): cos=%.6f", n, cos8)
	if cos8 < 0.9999 {
		t.Fatalf("Q8_0 cosine too low: %.6f", cos8)
	}

	// IQ4_NL
	q4Dst := make([]byte, (n/32)*18)
	if err := QuantizeBF16ToIQ4_NL(rawBF16, q4Dst, n, 4); err != nil {
		t.Fatalf("QuantizeBF16ToIQ4_NL: %v", err)
	}
	dec4 := make([]float32, n)
	if err := DequantizeRow(gguf.TypeIQ4_NL, q4Dst, dec4); err != nil {
		t.Fatalf("DequantizeRow IQ4_NL: %v", err)
	}
	cos4 := cosOf(ref, dec4)
	t.Logf("Gaussian BF16->IQ4_NL (%d elems): cos=%.6f", n, cos4)
	if cos4 < 0.992 {
		t.Fatalf("IQ4_NL cosine too low: %.6f", cos4)
	}
}
