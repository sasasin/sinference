package quant

import (
	"math"
	"math/rand"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
)

func decodeQ6KSoAReference(soa []byte, rows, cols int) []float32 {
	nb := cols / 256
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for b := 0; b < nb; b++ {
			blk := soa[(r*nb+b)*210 : (r*nb+b)*210+210]
			ql := blk[0:128]
			qh := blk[128:192]
			sc := blk[192:208]
			d := FP16ToF32(uint16(blk[208]) | uint16(blk[209])<<8)

			dst := out[r*cols+b*256:]
			for half := 0; half < 2; half++ {
				for l := 0; l < 32; l++ {
					is := l >> 4
					g4 := l >> 2
					rem := l & 3
					ql0 := ql[g4*16+half*8+0+rem]
					ql32 := ql[g4*16+half*8+4+rem]
					qhB := qh[g4*8+half*4+rem]
					q1 := int32((ql0&0x0F)|((qhB>>0)&3)<<4) - 32
					q2 := int32((ql32&0x0F)|((qhB>>2)&3)<<4) - 32
					q3 := int32((ql0>>4)|((qhB>>4)&3)<<4) - 32
					q4 := int32((ql32>>4)|((qhB>>6)&3)<<4) - 32
					scOff := half*8 + is
					dst[half*128+0+l] = d * float32(int8(sc[scOff+0])) * float32(q1)
					dst[half*128+32+l] = d * float32(int8(sc[scOff+2])) * float32(q2)
					dst[half*128+64+l] = d * float32(int8(sc[scOff+4])) * float32(q3)
					dst[half*128+96+l] = d * float32(int8(sc[scOff+6])) * float32(q4)
				}
			}
		}
	}
	return out
}

func TestRepackQ6KToSoA(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	cases := []struct{ rows, cols int }{
		{1, 256},
		{3, 512},
		{7, 768},    // odd rows AND odd nb!
		{16, 2560},  // 16 rows
		{17, 2560},  // odd rows
		{33, 512},   // odd rows
		{513, 1024}, // triggers 12-worker parallel path with odd rows!
	}
	for _, tc := range cases {
		nb := tc.cols / 256
		raw := make([]byte, tc.rows*nb*210)
		for blk := 0; blk < tc.rows*nb; blk++ {
			off := blk * 210
			for i := 0; i < 208; i++ {
				raw[off+i] = byte(rng.Intn(256))
			}
			d16 := F32ToFP16(float32(rng.Float64()*0.05 + 0.001))
			raw[off+208] = byte(d16)
			raw[off+209] = byte(d16 >> 8)
		}
		soa, err := RepackQ6_KToSoA(raw, tc.rows, tc.cols)
		if err != nil {
			t.Fatalf("RepackQ6_KToSoA(%d,%d): %v", tc.rows, tc.cols, err)
		}
		if len(soa) != len(raw) {
			t.Fatalf("len mismatch: got %d want %d", len(soa), len(raw))
		}
		want := make([]float32, tc.rows*tc.cols)
		if err := DequantizeRow(gguf.TypeQ6_K, raw, want); err != nil {
			t.Fatalf("DequantizeRow: %v", err)
		}
		got := decodeQ6KSoAReference(soa, tc.rows, tc.cols)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("(%d,%d) bit mismatch at %d: got=%g want=%g", tc.rows, tc.cols, i, got[i], want[i])
			}
		}
	}
}
