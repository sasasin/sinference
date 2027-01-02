package quant

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

func TestFP16AndBF16(t *testing.T) {
	cases := []struct {
		h    uint16
		want float32
	}{
		{0x0000, 0.0},
		{0x3C00, 1.0},
		{0xBC00, -1.0},
		{0x3800, 0.5},
		{0x4000, 2.0},
		{0x0001, float32(math.Pow(2, -24))}, // smallest subnormal
	}
	for _, tc := range cases {
		got := FP16ToF32(tc.h)
		if got != tc.want {
			t.Errorf("FP16ToF32(0x%04x) = %v, want %v", tc.h, got, tc.want)
		}
	}
	if BF16ToF32(0x3F80) != 1.0 || BF16ToF32(0xBF80) != -1.0 {
		t.Fatalf("BF16ToF32 failed")
	}
}

func TestSyntheticAll10Formats(t *testing.T) {
	// Test Q2_0 (type 42): 64 elems, 18 bytes, {0,1,2,3} -> {-1, 0, +1, +2}
	{
		var blk [18]byte
		binary.LittleEndian.PutUint16(blk[0:2], 0x4000) // d = 2.0
		// byte 0 = 0b11_10_01_00 = 0xE4 -> elems 0..3 = {0,1,2,3} -> {-1, 0, +1, +2} * 2 = {-2, 0, +2, +4}
		blk[2] = 0xE4
		dst := make([]float32, 64)
		if err := DequantizeRow(gguf.TypeQ2_0, blk[:], dst); err != nil {
			t.Fatal(err)
		}
		want := []float32{-2, 0, 2, 4}
		for i, w := range want {
			if dst[i] != w {
				t.Fatalf("Q2_0 dst[%d] = %v, want %v", i, dst[i], w)
			}
		}
	}

	// Test IQ4_NL split-half nibble order!
	{
		var blk [18]byte
		binary.LittleEndian.PutUint16(blk[0:2], 0x3C00) // d = 1.0
		// qs[0] = 0xF0 -> low nibble 0 (kvaluesIQ4NL[0]=-127) goes to dst[0], high nibble 15 (kvaluesIQ4NL[15]=113) goes to dst[16]
		blk[2] = 0xF0
		dst := make([]float32, 32)
		if err := DequantizeRow(gguf.TypeIQ4_NL, blk[:], dst); err != nil {
			t.Fatal(err)
		}
		if dst[0] != -127 || dst[16] != 113 {
			t.Fatalf("IQ4_NL split-half failed: dst[0]=%v dst[16]=%v", dst[0], dst[16])
		}
	}

	// Test Q5_0 split-half + qh high bits
	{
		var blk [22]byte
		binary.LittleEndian.PutUint16(blk[0:2], 0x3C00) // d = 1.0
		// Set bit 0 (elem 0 high bit = 1) and bit 16 (elem 16 high bit = 1)
		binary.LittleEndian.PutUint32(blk[2:6], (1<<0)|(1<<16))
		blk[6] = 0xF1 // elem 0 low=1 | 16 = 17 -> 17-16 = +1; elem 16 high=15 | 16 = 31 -> 31-16 = +15
		dst := make([]float32, 32)
		if err := DequantizeRow(gguf.TypeQ5_0, blk[:], dst); err != nil {
			t.Fatal(err)
		}
		if dst[0] != 1 || dst[16] != 15 {
			t.Fatalf("Q5_0 failed: dst[0]=%v dst[16]=%v", dst[0], dst[16])
		}
	}

	// Test Q8_0
	{
		var blk [34]byte
		binary.LittleEndian.PutUint16(blk[0:2], 0x3800) // d = 0.5
		vNeg10 := int8(-10)
		blk[2] = byte(vNeg10)
		blk[33] = byte(int8(20))
		dst := make([]float32, 32)
		if err := DequantizeRow(gguf.TypeQ8_0, blk[:], dst); err != nil {
			t.Fatal(err)
		}
		if dst[0] != -5 || dst[31] != 10 {
			t.Fatalf("Q8_0 failed: dst[0]=%v dst[31]=%v", dst[0], dst[31])
		}
	}
}

func TestRealModelAll10QuantTypes(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	shard2Path := testutil.Shard2()
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("model shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: false})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()

	// Pick one representative tensor for each of the 10 quant types in Shard 2
	samples := map[gguf.TensorType]string{
		gguf.TypeF32:     "blk.0.hc_attn_norm.weight",
		gguf.TypeBF16:    "blk.0.hc_attn_inject.weight",
		gguf.TypeQ8_0:    "blk.0.attn_qkv.weight",
		gguf.TypeQ6_K:    "blk.0.attn_gate.weight",
		gguf.TypeQ5_0:    "blk.4.ffn_down_exps.weight",
		gguf.TypeIQ4_NL:  "blk.0.ffn_down_exps.weight",
		gguf.TypeIQ4_XS:  "token_embd.weight",
		gguf.TypeQ2_0:    "blk.1.ffn_down_exps.weight",
		gguf.TypeIQ2_XXS: "blk.0.ffn_gate_exps.weight",
		gguf.TypeIQ2_S:   "blk.3.ffn_gate_exps.weight",
	}

	for tt, name := range samples {
		ti, ok := f.TensorMap[name]
		if !ok {
			t.Fatalf("missing tensor %s", name)
		}
		if ti.Type != tt {
			t.Fatalf("tensor %s type=%s want %s", name, ti.Type, tt)
		}
		rb, err := ti.RowBytes()
		if err != nil {
			t.Fatalf("RowBytes(%s): %v", name, err)
		}
		row := make([]byte, rb)
		if _, err := f.ReadAt(row, int64(ti.FileOffset)); err != nil {
			t.Fatalf("ReadAt(%s): %v", name, err)
		}
		cols := int(ti.Dims[0])
		dst := make([]float32, cols)
		if err := DequantizeRow(tt, row, dst); err != nil {
			t.Fatalf("DequantizeRow(%s, %s): %v", name, tt, err)
		}

		// Cross-check DotF32 vs DequantizeRow + naive FP32 dot!
		x := make([]float32, cols)
		var refDot float64
		var sumSq float64
		for i := range cols {
			if math.IsNaN(float64(dst[i])) || math.IsInf(float64(dst[i]), 0) {
				t.Fatalf("NaN/Inf in %s (%s) at %d", name, tt, i)
			}
			x[i] = float32(((i*37)%19)-9) * 0.1
			refDot += float64(dst[i]) * float64(x[i])
			sumSq += float64(dst[i]) * float64(dst[i])
		}
		rms := math.Sqrt(sumSq / float64(cols))
		gotDot := DotF32(tt, row, x)
		diff := math.Abs(float64(gotDot) - refDot)
		tol := 1e-4 * (math.Abs(refDot) + 1.0)
		if diff > tol {
			t.Fatalf("DotF32 vs DequantizeRow mismatch for %s (%s): got=%v ref=%v diff=%v", name, tt, gotDot, refDot, diff)
		}
		t.Logf("%-8s %-30s cols=%5d rms=%.5f dot=%.5f (diff=%.2e) OK", tt, name, cols, rms, gotDot, diff)
	}
}
