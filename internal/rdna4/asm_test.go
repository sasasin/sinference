package rdna4

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func findLLVMObjdump() string {
	for _, p := range []string{
		"/opt/rocm/llvm/bin/llvm-objdump",
		"/opt/rocm/core-10.2/lib/llvm/bin/llvm-objdump",
	} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	if p, err := exec.LookPath("llvm-objdump"); err == nil {
		return p
	}
	return ""
}

func disassembleHSACO(t *testing.T, elf []byte) string {
	t.Helper()
	objdump := findLLVMObjdump()
	if objdump == "" {
		t.Skip("llvm-objdump not found; skipping disassembly verification")
	}
	tmp := filepath.Join(t.TempDir(), "test.hsaco")
	if err := os.WriteFile(tmp, elf, 0o600); err != nil {
		t.Fatalf("write temp hsaco: %v", err)
	}
	out, err := exec.CommandContext(t.Context(), objdump, "-d", "--mcpu=gfx1201", tmp).CombinedOutput()
	if err != nil {
		t.Fatalf("llvm-objdump failed: %v\n%s", err, string(out))
	}
	return string(out)
}

func TestAsmAllEncodingsAgainstLLVMObjdump(t *testing.T) {
	a := NewAsm()

	// SMEM
	a.SLoadB32(4, 0, 0x8)
	a.SLoadB64(2, 0, 0x0)
	a.SLoadB128(4, 0, 0x10)
	a.SLoadB256(8, 0, 0x20)
	a.SLoadB512(16, 0, 0x0)

	// SOP1 / SOP2 / SOPC / SOPP
	a.SMovB32(4, 5)
	a.SMovB32(RegExecLo, 8)
	a.SMovB32Lit(6, 0x12345678)
	a.SNotB32(4, 5)
	a.SAndSaveExecB32(8, RegVccLo)
	a.SOrSaveExecB32(8, RegVccLo)
	a.SAddCoU32(4, 5, 6)
	a.SSubCoU32(4, 5, 6)
	a.SAddCoI32(4, 5, 6)
	a.SSubCoI32(4, 5, 6)
	a.SAddCoCiU32(4, 5, 6)
	a.SSubCoCiU32(4, 5, 6)
	a.SLshlB32(4, 5, 6)
	a.SLshrB32(4, 5, 6)
	a.SAshrI32(4, 5, 6)
	a.SMinI32(4, 5, 6)
	a.SMinU32(4, 5, 6)
	a.SMaxI32(4, 5, 6)
	a.SMaxU32(4, 5, 6)
	a.SAndB32(4, 5, 6)
	a.SOrB32(4, 5, 6)
	a.SXorB32(4, 5, 6)
	a.SMulI32(4, 5, 6)
	a.SMulHiU32(4, 5, 6)
	a.SMulHiI32(4, 5, 6)
	a.SCSelectB32(4, 5, 6)
	a.SCmpEqI32(4, 5)
	a.SCmpLgI32(4, 5)
	a.SCmpGtI32(4, 5)
	a.SCmpGeI32(4, 5)
	a.SCmpLtI32(4, 5)
	a.SCmpLeI32(4, 5)
	a.SCmpEqU32(4, 5)
	a.SCmpLgU32(4, 5)
	a.SCmpGtU32(4, 5)
	a.SCmpGeU32(4, 5)
	a.SCmpLtU32(4, 5)
	a.SCmpLeU32(4, 5)

	a.Label("loop")
	a.SNop(0)
	a.SSleep(1)
	a.SClause(2)
	a.SBarrier()
	a.SWaitLoadCnt(0)
	a.SWaitStoreCnt(0)
	a.SWaitDSCnt(0)
	a.SWaitKMCnt(0)
	a.SWaitAlu(0)
	a.SSetPrio(1)
	a.SCBranchSCC1("loop")

	// VOP1
	a.VMovB32(1, VReg(2))
	a.VMovB32(1, SFltPos1)
	a.VMovB32(1, SNeg(-1))
	a.VReadFirstLaneB32(4, 2)
	a.VCvtF32I32(1, VReg(2))
	a.VCvtF32U32(1, VReg(2))
	a.VCvtU32F32(1, VReg(2))
	a.VCvtI32F32(1, VReg(2))
	a.VCvtF16F32(1, VReg(2))
	a.VCvtF32F16(1, VReg(2))
	a.VTruncF32(1, VReg(2))
	a.VRndneF32(1, VReg(2))
	a.VFloorF32(1, VReg(2))
	a.VExpF32(1, VReg(2))
	a.VLogF32(1, VReg(2))
	a.VRcpF32(1, VReg(2))
	a.VRsqF32(1, VReg(2))
	a.VSqrtF32(1, VReg(2))
	a.VSinF32(1, VReg(2))
	a.VCosF32(1, VReg(2))
	a.VNotB32(1, VReg(2))

	// VOP2
	a.VCndMaskB32(1, VReg(2), 3)
	a.VAddF32(1, VReg(2), 3)
	a.VSubF32(1, VReg(2), 3)
	a.VSubRevF32(1, VReg(2), 3)
	a.VMulF32(1, VReg(2), 3)
	a.VFmacF32(1, VReg(2), 3)
	a.VMinNumF32(1, VReg(2), 3)
	a.VMaxNumF32(1, VReg(2), 3)
	a.VMinI32(1, VReg(2), 3)
	a.VMaxI32(1, VReg(2), 3)
	a.VMinU32(1, VReg(2), 3)
	a.VMaxU32(1, VReg(2), 3)
	a.VLshlrevB32(1, VReg(2), 3)
	a.VLshrrevB32(1, VReg(2), 3)
	a.VAshrrevI32(1, VReg(2), 3)
	a.VAndB32(1, VReg(2), 3)
	a.VOrB32(1, VReg(2), 3)
	a.VXorB32(1, VReg(2), 3)
	a.VAddNcU32(1, VReg(2), 3)
	a.VSubNcU32(1, VReg(2), 3)
	a.VSubRevNcU32(1, VReg(2), 3)
	a.VCvtPkRtzF16F32(1, VReg(2), 3)

	// VOPC
	a.VCmpLtF32(VReg(1), 2)
	a.VCmpEqF32(VReg(1), 2)
	a.VCmpLeF32(VReg(1), 2)
	a.VCmpGtF32(VReg(1), 2)
	a.VCmpGeF32(VReg(1), 2)
	a.VCmpNeqF32(VReg(1), 2)
	a.VCmpLtI32(VReg(1), 2)
	a.VCmpEqI32(VReg(1), 2)
	a.VCmpLeI32(VReg(1), 2)
	a.VCmpGtI32(VReg(1), 2)
	a.VCmpNeI32(VReg(1), 2)
	a.VCmpGeI32(VReg(1), 2)
	a.VCmpLtU32(VReg(1), 2)
	a.VCmpEqU32(VReg(1), 2)
	a.VCmpLeU32(VReg(1), 2)
	a.VCmpGtU32(VReg(1), 2)
	a.VCmpNeU32(VReg(1), 2)
	a.VCmpGeU32(VReg(1), 2)

	// VOP3
	a.VFmaF32(1, VReg(2), VReg(3), VReg(4))
	a.VFmaF32Mod(1, VReg(2), VReg(3), VReg(4), NegSrc0)
	a.VAddF32Mod(1, VReg(2), VReg(3), AbsSrc0|NegSrc1)
	a.VMaxNumF32Mod(1, VReg(2), VReg(3), AbsSrc0|AbsSrc1)
	a.VCmpLtF32E64(4, VReg(1), VReg(2))
	a.VCndMaskB32E64(1, VReg(2), VReg(3), 4)
	a.VMed3NumF32(1, VReg(2), VReg(3), VReg(4))
	a.VMulLoU32(1, VReg(2), VReg(3))
	a.VMulHiU32(1, VReg(2), VReg(3))
	a.VMulHiI32(1, VReg(2), VReg(3))
	a.VMadU32U24(1, VReg(2), VReg(3), VReg(4))
	a.VAddCoU32(1, RegVccLo, VReg(2), VReg(3))
	a.VSubCoU32(1, RegVccLo, VReg(2), VReg(3))
	a.VAddCoCiU32(1, RegVccLo, VReg(2), VReg(3), RegVccLo)
	a.VBfeU32(1, VReg(2), VReg(3), VReg(4))
	a.VBfeI32(1, VReg(2), VReg(3), VReg(4))
	a.VBfiB32(1, VReg(2), VReg(3), VReg(4))
	a.VAlignBitB32(1, VReg(2), VReg(3), VReg(4))
	a.VPermB32(1, VReg(2), VReg(3), VReg(4))
	a.VLshlAddU32(1, VReg(2), SImm(2), VReg(3))
	a.VAddLshlU32(1, VReg(2), VReg(3), SImm(2))
	a.VAndOrB32(1, VReg(2), VReg(3), VReg(4))
	a.VMbcntLoU32B32(1, SNeg(-1), SImm(0))
	a.VReadLaneB32(4, 2, SImm(5))
	a.VWriteLaneB32(1, 4, SImm(5))
	a.VPermLane16B32(1, 2, 4, 5)
	a.VPermLaneX16B32(1, 2, 4, 5)

	// VOP3P & WMMA
	a.VPkFmaF16(1, VReg(2), VReg(3), VReg(4))
	a.VPkAddF16(1, VReg(2), VReg(3))
	a.VPkMulF16(1, VReg(2), VReg(3))
	a.VDot2F32F16(1, VReg(2), VReg(3), VReg(4))
	a.VDot2F32BF16(1, VReg(2), VReg(3), VReg(4))
	a.VDot4I32I8(1, VReg(2), VReg(3), VReg(4))
	a.VDot4U32U8(1, VReg(2), VReg(3), VReg(4))
	a.VDot8I32IU4(1, VReg(2), VReg(3), VReg(4))
	a.VWmmaS8(0, 8, 10, 0)
	a.VWmmaU8S8(0, 8, 10, 0)
	a.VWmmaF16F32(0, 8, 12, 0)
	a.VWmmaF16F16(0, 8, 12, 0)
	a.VWmmaBF16F32(0, 8, 12, 0)
	a.VWmmaFP8F32(0, 8, 10, 0)

	// DPP16
	a.VMovB32DPP(1, 2, DPPRowShr1)
	a.VMovB32DPP(1, 2, DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(1, 1, 2, DPPRowShr1)
	a.VMinNumF32DPP(1, 1, 2, DPPRowShr1)
	a.VMaxNumF32DPP(1, 1, 2, DPPRowShr1)
	a.VOrB32DPP(1, 1, 2, DPPRowShr1)
	a.VAddNcU32DPP(1, 1, 2, DPPRowShr1)

	// VGLOBAL
	a.GlobalLoadU8(1, 2, 4, 16)
	a.GlobalLoadI8(1, 2, 4, 16)
	a.GlobalLoadU16(1, 2, 4, 16)
	a.GlobalLoadI16(1, 2, 4, 16)
	a.GlobalLoadB32(1, 2, 4, 16)
	a.GlobalLoadB32Ex(1, 2, 4, 0, THLoadNT, ScopeDEV)
	a.GlobalLoadB64(1, 3, 4, 16)
	a.GlobalLoadB96(1, 4, 4, 16)
	a.GlobalLoadB128(1, 5, 4, 16)
	a.GlobalLoadB128(4, 2, VGlobalSAddrOff, 16)
	a.GlobalStoreB8(2, 1, 4, 16)
	a.GlobalStoreB16(2, 1, 4, 16)
	a.GlobalStoreB32(2, 1, 4, 16)
	a.GlobalStoreB32Ex(2, 1, 4, 0, THStoreNT, ScopeSYS)
	a.GlobalStoreB64(2, 4, 4, 16)
	a.GlobalStoreB128(2, 4, 4, 16)
	a.GlobalStoreB128NT(2, 4, VGlobalSAddrOff, 16)
	a.GlobalAtomicSwapB32(1, 2, 3, 4, AtomicOpts{Off: 0, Ret: true, Scope: ScopeDEV})
	a.GlobalAtomicCmpSwapB32(1, 2, 4, 4, AtomicOpts{Off: 0, Ret: true, Scope: ScopeDEV})
	a.GlobalAtomicAddU32(1, 2, 3, 4, AtomicOpts{Off: 0, Ret: true, Scope: ScopeDEV})
	a.GlobalAtomicSubU32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})
	a.GlobalAtomicMinU32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})
	a.GlobalAtomicMaxU32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})
	a.GlobalAtomicAndB32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})
	a.GlobalAtomicOrB32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})
	a.GlobalAtomicAddF32(0, 2, 3, 4, AtomicOpts{Off: 0, Ret: false, Scope: ScopeDEV})

	// Hierarchical RDNA4 Temporal Hints (TH)
	a.GlobalLoadB128Ex(8, 2, 4, 0, THLoadHT, ScopeCU)
	a.GlobalLoadB128Ex(8, 2, 4, 0, THLoadLU, ScopeCU)
	a.GlobalLoadB128Ex(8, 2, 4, 0, THLoadNTRT, ScopeCU)
	a.GlobalLoadB128Ex(8, 2, 4, 0, THLoadRTNT, ScopeCU)
	a.GlobalLoadB128Ex(8, 2, 4, 0, THLoadNTHT, ScopeCU)
	a.GlobalStoreB128Ex(2, 8, 4, 0, THStoreHT, ScopeCU)
	a.GlobalStoreB128Ex(2, 8, 4, 0, THStoreNTRT, ScopeCU)
	a.GlobalStoreB128Ex(2, 8, 4, 0, THStoreRTNT, ScopeCU)
	a.GlobalStoreB128Ex(2, 8, 4, 0, THStoreNTHT, ScopeCU)

	// DS / LDS
	a.DSLoadU8(1, 2, 16)
	a.DSLoadU16(1, 2, 16)
	a.DSLoadB32(1, 2, 16)
	a.DSLoadB64(1, 3, 16)
	a.DSLoadB128(1, 5, 16)
	a.DSStoreB8(2, 1, 16)
	a.DSStoreB16(2, 1, 16)
	a.DSStoreB32(2, 1, 16)
	a.DSStoreB64(2, 4, 16)
	a.DSStoreB128(2, 4, 16)
	a.DSAddU32(2, 1, 16)
	a.DSMaxU32(2, 1, 16)
	a.DSBpermuteB32(1, 2, 3)
	a.DSSwizzleB32(1, 2, 0x80B1)

	// True16-safe VOP3 FP16 conversions on VGPR >= 128
	a.VCvtF32F16E64(1, VReg(130), false)
	a.VCvtF32F16E64(1, VReg(130), true)
	a.VCvtF16F32E64(130, VReg(2))

	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}

	elf := BuildHSACO(KernelSpec{
		Name:        "isa_verify",
		VGPRCount:   144,
		SGPRCount:   32,
		LDSBytes:    4096,
		KernargSize: 32,
		MaxWGSize:   256,
		WGPModeZero: true,
		Code:        code,
	})

	dis := disassembleHSACO(t, elf)

	// Fail on any invalid/unrecognized instruction word!
	if strings.Contains(dis, "<invalid>") || strings.Contains(dis, "code_not_found") {
		t.Fatalf("disassembly contains invalid instructions:\n%s", dis)
	}

	mustContain := []string{
		"s_load_b512 s[16:31], s[0:1], 0x0",
		"s_and_saveexec_b32 s8, vcc_lo",
		"s_barrier_signal -1",
		"s_barrier_wait 0xffff",
		"s_wait_loadcnt 0x0",
		"s_wait_storecnt 0x0",
		"s_wait_dscnt 0x0",
		"s_wait_kmcnt 0x0",
		"v_readfirstlane_b32 s4, v2",
		"v_exp_f32_e32 v1, v2",
		"v_rsq_f32_e32 v1, v2",
		"v_cvt_pk_rtz_f16_f32_e32 v1, v2, v3",
		"v_fma_f32 v1, -v2, v3, v4",
		"v_add_f32_e64 v1, |v2|, -v3",
		"v_max_num_f32_e64 v1, |v2|, |v3|",
		"v_perm_b32 v1, v2, v3, v4",
		"v_permlanex16_b32 v1, v2, s4, s5",
		"v_pk_fma_f16 v1, v2, v3, v4",
		"v_dot4_i32_iu8 v1, v2, v3, v4 neg_lo:[1,1,0]",
		"v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7] neg_lo:[1,1,0]",
		"v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7] neg_lo:[0,1,0]",
		"v_wmma_f32_16x16x16_f16 v[0:7], v[8:11], v[12:15], v[0:7]",
		"v_wmma_f16_16x16x16_f16 v[0:3], v[8:11], v[12:15], v[0:3]",
		"v_wmma_f32_16x16x16_bf16 v[0:7], v[8:11], v[12:15], v[0:7]",
		"v_wmma_f32_16x16x16_fp8_fp8 v[0:7], v[8:9], v[10:11], v[0:7]",
		"v_mov_b32_dpp v1, v2 row_shr:1",
		"v_add_f32_dpp v1, v1, v2 row_shr:1",
		"global_load_b128 v[4:7], v[2:3], off offset:16",
		"global_store_b32 v2, v1, s[4:5] th:TH_STORE_NT scope:SCOPE_SYS",
		"global_atomic_add_u32 v1, v2, v3, s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV",
		"global_atomic_add_f32 v2, v3, s[4:5] scope:SCOPE_DEV",
		"global_load_b128 v[8:11], v2, s[4:5] th:TH_LOAD_HT",
		"global_load_b128 v[8:11], v2, s[4:5] th:TH_LOAD_LU",
		"global_load_b128 v[8:11], v2, s[4:5] th:TH_LOAD_NT_RT",
		"global_load_b128 v[8:11], v2, s[4:5] th:TH_LOAD_RT_NT",
		"global_load_b128 v[8:11], v2, s[4:5] th:TH_LOAD_NT_HT",
		"global_store_b128 v2, v[8:11], s[4:5] th:TH_STORE_HT",
		"global_store_b128 v2, v[8:11], s[4:5] th:TH_STORE_NT_RT",
		"global_store_b128 v2, v[8:11], s[4:5] th:TH_STORE_RT_NT",
		"global_store_b128 v2, v[8:11], s[4:5] th:TH_STORE_NT_HT",
		"ds_load_b128 v[1:4], v5 offset:16",
		"ds_store_b128 v2, v[4:7] offset:16",
		"ds_bpermute_b32 v1, v2, v3",
		"v_cvt_f32_f16_e64 v1, v130.l",
		"v_cvt_f32_f16_e64 v1, v130.h",
		"v_cvt_f16_f32_e64 v130.l, v2",
		"s_endpgm",
	}
	for _, want := range mustContain {
		if !strings.Contains(dis, want) {
			t.Errorf("missing expected disassembled instruction %q\nfull disassembly:\n%s", want, dis)
		}
	}
}

func TestBuildMultiHSACOAndInspectKD(t *testing.T) {
	a0 := NewAsm()
	a0.SEndPgm()
	c0, _ := a0.Finalize()

	a1 := NewAsm()
	a1.SNop(0)
	a1.SEndPgm()
	c1, _ := a1.Finalize()

	elf := BuildMultiHSACO([]KernelSpec{
		{Name: "k_alpha", VGPRCount: 24, SGPRCount: 16, LDSBytes: 0, KernargSize: 16, Code: c0},
		{Name: "k_beta", VGPRCount: 120, SGPRCount: 48, LDSBytes: 20480, KernargSize: 64, EnableWGIdY: true, WGPModeZero: true, Code: c1},
	})

	kd0, err := InspectKD(elf, "k_alpha.kd")
	if err != nil {
		t.Fatalf("InspectKD k_alpha: %v", err)
	}
	kd1, err := InspectKD(elf, "k_beta.kd")
	if err != nil {
		t.Fatalf("InspectKD k_beta: %v", err)
	}
	if kd0.LDSBytes != 0 || kd0.KernargSize != 16 || kd0.CodeSize != 4 {
		t.Fatalf("unexpected kd0: %+v", kd0)
	}
	if kd1.LDSBytes != 20480 || kd1.KernargSize != 64 || kd1.CodeSize != 8 {
		t.Fatalf("unexpected kd1: %+v", kd1)
	}
	if (kd1.Rsrc1 & 0x3F) != 14 { // (120/8)-1 = 14
		t.Fatalf("expected granVGPR=14 for 120 VGPRs, got %d", kd1.Rsrc1&0x3F)
	}
	if (kd1.Rsrc1 & 0x20000000) != 0 {
		t.Fatalf("expected WGP_MODE=0 when WGPModeZero=true, rsrc1=0x%08x", kd1.Rsrc1)
	}
	if (kd1.Rsrc2 & (1 << 8)) == 0 {
		t.Fatalf("expected ENABLE_SGPR_WORKGROUP_ID_Y set, rsrc2=0x%08x", kd1.Rsrc2)
	}

	dis := disassembleHSACO(t, elf)
	if !strings.Contains(dis, "<k_alpha>:") || !strings.Contains(dis, "<k_beta>:") {
		t.Fatalf("multi-kernel disassembly missing symbols:\n%s", dis)
	}
}

func TestAsmSub3WaitDelayDeallocEncodings(t *testing.T) {
	a := NewAsm()
	a.SDelayAlu(MakeDelayAlu(DelayVALUDep1, DelaySkipNext, DelayVALUDep2))
	a.SDelayAlu(MakeDelayAlu(DelayTrans32Dep1, DelaySkipSame, DelayNone))
	a.SWaitLoadCntDSCnt(2, 3)
	a.SWaitStoreCntDSCnt(1, 2)
	a.SWaitAlu(WaitAluDepCtrSASDst0)
	a.SWaitAlu(WaitAluDepCtrVMVSrc0)
	a.SWaitAlu(MakeWaitAlu(1, 7, 1))
	a.SSendMsg(MsgDeallocVGPRs)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	want := []uint32{
		0xBF870111, // s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)
		0xBF870005, // s_delay_alu instid0(TRANS32_DEP_1)
		0xBFC80203, // s_wait_loadcnt_dscnt 0x203
		0xBFC90102, // s_wait_storecnt_dscnt 0x102
		0xBF88FF9E, // s_wait_alu depctr_sa_sdst(0)
		0xBF88FF83, // s_wait_alu depctr_vm_vsrc(0)
		0xBF881F9F, // s_wait_alu depctr_va_vdst(1)
		0xBFB60003, // s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
		0xBFB00000, // s_endpgm
	}
	if len(words) != len(want) {
		t.Fatalf("word count mismatch: got %d want %d", len(words), len(want))
	}
	for i := range want {
		if words[i] != want[i] {
			t.Errorf("word[%d] = 0x%08x, want 0x%08x", i, words[i], want[i])
		}
	}

	elf := BuildHSACO(KernelSpec{Name: "sub3_enc", VGPRCount: 8, SGPRCount: 16, Code: words})
	dis := disassembleHSACO(t, elf)
	for _, s := range []string{
		"s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)",
		"s_delay_alu instid0(TRANS32_DEP_1)",
		"s_wait_loadcnt_dscnt 0x203",
		"s_wait_storecnt_dscnt 0x102",
		"s_wait_alu depctr_sa_sdst(0)",
		"s_wait_alu depctr_vm_vsrc(0)",
		"s_wait_alu depctr_va_vdst(1)",
		"s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)",
	} {
		if !strings.Contains(dis, s) {
			t.Errorf("missing disassembled instruction %q\nfull disassembly:\n%s", s, dis)
		}
	}
}

func TestAsmSub4FmaMixAndSALUFloatEncodings(t *testing.T) {
	a := NewAsm()
	a.VFmaMixF32(0, VReg(1), VReg(2), VReg(3), 0, 0)
	a.VFmaMixF32Lo16(0, VReg(1), VReg(2), VReg(3))
	a.VFmaMixF32Hi16(0, VReg(1), VReg(2), VReg(3))
	a.VFmaMixF32PairLo16(0, VReg(1), VReg(2), VReg(3))
	a.VFmaMixF32PairHi16(0, VReg(1), VReg(2), VReg(3))
	a.VFmaMixLoF16(0, VReg(1), VReg(2), VReg(3), 0, 7)
	a.VFmaMixHiF16(0, VReg(1), VReg(2), VReg(3), 0, 7)
	a.VPkMaxNumF16(0, VReg(1), VReg(2))
	a.SAddF32(4, 5, 6)
	a.SSubF32(4, 5, 6)
	a.SMinNumF32(4, 5, 6)
	a.SMaxNumF32(4, 5, 6)
	a.SMulF32(4, 5, 6)
	a.SFmacF32(4, 5, 6)
	a.SCvtF32I32(4, 5)
	a.SCvtF32U32(4, 5)
	a.SCvtI32F32(4, 5)
	a.SCvtU32F32(4, 5)
	a.SCvtF16F32(4, 5)
	a.SCvtF32F16(4, 5)
	a.SCmpLtF32(4, 5)
	a.SCmpGtF32(4, 5)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	elf := BuildHSACO(KernelSpec{Name: "sub4_enc", VGPRCount: 8, SGPRCount: 16, Code: words})
	dis := disassembleHSACO(t, elf)
	for _, s := range []string{
		"v_fma_mix_f32 v0, v1, v2, v3",
		"v_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,0,0]",
		"v_fma_mix_f32 v0, v1, v2, v3 op_sel:[1,0,0] op_sel_hi:[1,0,0]",
		"v_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,1,0]",
		"v_fma_mix_f32 v0, v1, v2, v3 op_sel:[1,1,0] op_sel_hi:[1,1,0]",
		"v_fma_mixlo_f16 v0, v1, v2, v3 op_sel_hi:[1,1,1]",
		"v_fma_mixhi_f16 v0, v1, v2, v3 op_sel_hi:[1,1,1]",
		"v_pk_max_num_f16 v0, v1, v2",
		"s_add_f32 s4, s5, s6",
		"s_sub_f32 s4, s5, s6",
		"s_min_num_f32 s4, s5, s6",
		"s_max_num_f32 s4, s5, s6",
		"s_mul_f32 s4, s5, s6",
		"s_fmac_f32 s4, s5, s6",
		"s_cvt_f32_i32 s4, s5",
		"s_cvt_f32_u32 s4, s5",
		"s_cvt_i32_f32 s4, s5",
		"s_cvt_u32_f32 s4, s5",
		"s_cvt_f16_f32 s4, s5",
		"s_cvt_f32_f16 s4, s5",
		"s_cmp_lt_f32 s4, s5",
		"s_cmp_gt_f32 s4, s5",
	} {
		if !strings.Contains(dis, s) {
			t.Errorf("missing disassembled instruction %q\nfull disassembly:\n%s", s, dis)
		}
	}
}

func TestAsmSub5TwoAddrLDSAndFusedALU3Encodings(t *testing.T) {
	a := NewAsm()
	a.DSLoad2AddrB32(4, 1, 0, 1)
	a.DSLoad2AddrStride64B32(4, 1, 0, 1)
	a.DSLoad2AddrB64(4, 1, 0, 1)
	a.DSLoad2AddrStride64B64(4, 1, 0, 1)
	a.DSStore2AddrB32(1, 4, 5, 0, 1)
	a.DSStore2AddrStride64B32(1, 4, 5, 0, 1)
	a.DSStore2AddrB64(1, 4, 6, 0, 1)
	a.DSStore2AddrStride64B64(1, 4, 6, 0, 1)
	a.VMin3U32(0, VReg(1), VReg(2), VReg(3))
	a.VMax3U32(0, VReg(1), VReg(2), VReg(3))
	a.VMin3NumF32(0, VReg(1), VReg(2), VReg(3))
	a.VMax3NumF32(0, VReg(1), VReg(2), VReg(3))
	a.VAdd3U32(0, VReg(1), VReg(2), VReg(3))
	a.VLshlOrB32(0, VReg(1), SImm(4), VReg(2))
	a.VAndOrB32Lit(0, VReg(1), 0xFF, VReg(2))
	a.VMadCoU64U32(0, RegVccLo, VReg(2), VReg(3), VReg(4))
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	elf := BuildHSACO(KernelSpec{Name: "sub5_enc", VGPRCount: 8, SGPRCount: 16, Code: words})
	dis := disassembleHSACO(t, elf)
	for _, s := range []string{
		"ds_load_2addr_b32 v[4:5], v1 offset1:1",
		"ds_load_2addr_stride64_b32 v[4:5], v1 offset1:1",
		"ds_load_2addr_b64 v[4:7], v1 offset1:1",
		"ds_load_2addr_stride64_b64 v[4:7], v1 offset1:1",
		"ds_store_2addr_b32 v1, v4, v5 offset1:1",
		"ds_store_2addr_stride64_b32 v1, v4, v5 offset1:1",
		"ds_store_2addr_b64 v1, v[4:5], v[6:7] offset1:1",
		"ds_store_2addr_stride64_b64 v1, v[4:5], v[6:7] offset1:1",
		"v_min3_u32 v0, v1, v2, v3",
		"v_max3_u32 v0, v1, v2, v3",
		"v_min3_num_f32 v0, v1, v2, v3",
		"v_max3_num_f32 v0, v1, v2, v3",
		"v_add3_u32 v0, v1, v2, v3",
		"v_lshl_or_b32 v0, v1, 4, v2",
		"v_and_or_b32 v0, v1, 0xff, v2",
		"v_mad_co_u64_u32 v[0:1], vcc_lo, v2, v3, v[4:5]",
	} {
		if !strings.Contains(dis, s) {
			t.Errorf("missing disassembled instruction %q\nfull disassembly:\n%s", s, dis)
		}
	}
}

func TestAsmSub6TrAndBufferLoadEncodings(t *testing.T) {
	a := NewAsm()
	a.GlobalLoadTrB128(4, 1, 4, 16)
	a.GlobalLoadTrB64(4, 1, 4, 8)
	a.BufferLoadB32(4, 1, 0, 0)
	a.BufferLoadB32(4, 1, 4, 0)
	a.BufferLoadB64(4, 1, 12, 8)
	a.BufferLoadB128(4, 1, 12, 16)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	elf := BuildHSACO(KernelSpec{Name: "sub6_enc", VGPRCount: 8, SGPRCount: 16, Code: words})
	dis := disassembleHSACO(t, elf)
	for _, s := range []string{
		"global_load_tr_b128 v[4:7], v1, s[4:5] offset:16",
		"global_load_tr_b64 v[4:5], v1, s[4:5] offset:8",
		"buffer_load_b32 v4, v1, s[0:3], null offen",
		"buffer_load_b32 v4, v1, s[4:7], null offen",
		"buffer_load_b64 v[4:5], v1, s[12:15], null offen offset:8",
		"buffer_load_b128 v[4:7], v1, s[12:15], null offen offset:16",
	} {
		if !strings.Contains(dis, s) {
			t.Errorf("missing disassembled instruction %q\nfull disassembly:\n%s", s, dis)
		}
	}
}
