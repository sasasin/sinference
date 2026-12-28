package rdna4

import "testing"

func TestVOPDEncodingMatchesLLVMMC(t *testing.T) {
	a := NewAsm()
	// v_dual_sub_f32 v52, s36, v0 :: v_dual_sub_f32 v53, s36, v2 -> [0x24,0x00,0x4a,0xc9,0x24,0x04,0x34,0x34]
	a.VDualSubF32(52, 36, 0, 53, 36, 2)
	// v_dual_fmac_f32 v32, v52, v52 :: v_dual_fmac_f32 v33, v53, v53 -> [0x34,0x69,0x00,0xc8,0x35,0x6b,0x20,0x20]
	a.VDualFmacF32(32, VReg(52), 52, 33, VReg(53), 53)
	// v_dual_fmac_f32 v16, v34, v34 :: v_dual_sub_f32 v37, s36, v3 -> [0x22,0x45,0x0a,0xc8,0x24,0x06,0x24,0x10]
	a.VDualFmacSubF32(16, VReg(34), 34, 37, 36, 3)
	// v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 1 -> [0x80,0x00,0x10,0xca,0x81,0x00,0x10,0x10]
	a.VDualMovB32(16, SImm(0), 17, SImm(1))
	// v_dual_cndmask_b32 v48, v52, v53 :: v_dual_cndmask_b32 v49, v54, v55 -> [0x34,0x6b,0x52,0xca,0x36,0x6f,0x30,0x30]
	a.VDualCndMaskB32(48, VReg(52), 53, 49, VReg(54), 55)
	// v_dual_min_num_f32 v16, v16, v17 :: v_dual_min_num_f32 v19, v18, v19 -> [0x10,0x23,0xd6,0xca,0x12,0x27,0x12,0x10]
	a.VDualMinNumF32(16, VReg(16), 17, 19, VReg(18), 19)
	// v_dual_fmac_f32 v32, v52, v52 :: v_dual_and_b32 v53, s57, v53 -> [0x34,0x69,0x24,0xc8,0x39,0x6a,0x34,0x20]
	a.VDualFmacAndB32(32, VReg(52), 52, 53, 57, 53)

	words, err := a.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	want := []uint32{
		0xc94a0024, 0x34340424,
		0xc8006934, 0x20206b35,
		0xc80a4522, 0x10240624,
		0xca100080, 0x10100081,
		0xca526b34, 0x30306f36,
		0xcad62310, 0x10122712,
		0xc8246934, 0x20346a39,
	}
	if len(words) != len(want) {
		t.Fatalf("len=%d want=%d", len(words), len(want))
	}
	for i := range want {
		if words[i] != want[i] {
			t.Fatalf("word[%d] = 0x%08x, want 0x%08x", i, words[i], want[i])
		}
	}
}
