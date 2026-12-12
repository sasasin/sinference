package oracle

import (
	"math"
	"testing"
)

func TestPLEHashTraps(t *testing.T) {
	m := &Model{
		Cfg: Config{
			PLEEOSTokenID:  248044,
			PLEMultipliers: []uint64{23703573157769, 20109073645365, 8052911324071},
			PLEHeadSizes: []uint64{
				20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
				20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
			},
			PLEHeadOffsets: []uint64{
				0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
				160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
			},
		},
	}

	// Trap 1A: EOS in prev1 truncates BOTH prev1 and prev2 to EOS
	toksA := []int32{100, 248044, 42}
	toksB := []int32{999, 248044, 42}
	rA := m.PLEHashRows(toksA, 2)
	rB := m.PLEHashRows(toksB, 2)
	if rA != rB {
		t.Fatalf("EOS in prev1 did not truncate prev2: %v vs %v", rA, rB)
	}

	// Trap 1B: Token itself being EOS does NOT truncate its preceding context!
	toksC := []int32{100, 200, 248044}
	toksD := []int32{999, 200, 248044}
	rC := m.PLEHashRows(toksC, 2)
	rD := m.PLEHashRows(toksD, 2)
	if rC[8] == rD[8] {
		t.Fatalf("EOS as current token wrongly truncated prev2!")
	}
	// 2-gram heads (0..7) should match between toksC and toksD since prev1=200 & t0=248044 match
	for h := 0; h < 8; h++ {
		if rC[h] != rD[h] {
			t.Fatalf("2-gram head %d mismatch: %d vs %d", h, rC[h], rD[h])
		}
	}

	// Token ID 0 is a real token, distinct from missing (-1 -> EOS)
	toksZero := []int32{0, 42}
	toksStart := []int32{42}
	rZero := m.PLEHashRows(toksZero, 1)
	rStart := m.PLEHashRows(toksStart, 0)
	if rZero[0] == rStart[0] {
		t.Fatalf("token ID 0 was wrongly treated as NULL/EOS")
	}

	// Verify all row indices stay within each head's [offset, offset+size)
	for h := 0; h < 16; h++ {
		lo := m.Cfg.PLEHeadOffsets[h]
		hi := lo + m.Cfg.PLEHeadSizes[h]
		if rC[h] < lo || rC[h] >= hi {
			t.Fatalf("head %d row %d out of range [%d, %d)", h, rC[h], lo, hi)
		}
	}
}

func TestPartialNEOXRoPE(t *testing.T) {
	v := make([]float32, 128)
	for i := range v {
		v[i] = float32(i + 1)
	}
	origTail := append([]float32(nil), v[64:]...)
	applyPartialNEOXRoPE(v, 5, 64, 1e7)

	// Dims >= 64 must be untouched
	for i := 64; i < 128; i++ {
		if v[i] != origTail[i-64] {
			t.Fatalf("dim %d modified by partial RoPE: got %v want %v", i, v[i], origTail[i-64])
		}
	}
	// Pair (0, 32) rotated by theta = 5 * 1.0 = 5 rad; norm must be preserved
	normBefore := 1.0*1.0 + 33.0*33.0
	normAfter := float64(v[0])*float64(v[0]) + float64(v[32])*float64(v[32])
	if math.Abs(normBefore-normAfter) > 1e-3 {
		t.Fatalf("RoPE norm mismatch: before=%v after=%v", normBefore, normAfter)
	}
}
