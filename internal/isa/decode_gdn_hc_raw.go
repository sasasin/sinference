package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildHCWriteNormBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for HCWriteNormBatchSpec:
//   - Grid = (4, T, 1), localX = 256 (8 waves), EnableWGIdY = true.
//   - Register-caches all <=3 Vec4F32s of R per thread (D <= 3072 -> 12 VGPRs!) so R is read
//     ONLY ONCE from GDDR6 instead of 3 times across HasPrev + sumSq + normWrite!
//   - Overlaps R store + NormW load with the single 8-wave sumSq LDS reduction barrier.
//   - Fits in 40 VGPRs (W/SM=16 max occupancy!).
func BuildHCWriteNormBatchRawSpec() rdna4.KernelSpec {
	const (
		sRLo, sRHi           = 4, 5   // 4-aligned for SLoadB128 (4..7)
		sXNLo, sXNHi         = 6, 7
		sNWLo, sNWHi         = 8, 9   // 4-aligned for SLoadB128 (8..11)
		sPrevLo, sPrevHi     = 10, 11
		sInjLo, sInjHi       = 12, 13 // 4-aligned for SLoadB128 (12..15)
		sEspDirLo, sEspDirHi = 14, 15
		sEspFlgLo, sEspFlgHi = 16, 17 // 2-aligned for SLoadB64 (16..17)
		sDV4                 = 18
		sSubID               = 19
		sD                   = 20 // 4-aligned for SLoadB128 (20..23: D, HasPrev, DoNorm, ESPScale!)
		sHasPrev             = 21
		sDoNorm              = 22
		sEspScale            = 23
		sMissLo, sMissHi     = 24, 25 // 4-aligned for SLoadB128 (24..27: CPUMissAddr, MoEHdrAddr!)
		sHdrLo, sHdrHi       = 26, 27
		sSc                  = 28 // 2.0 * sigmoid(0.25 * inj)
		sAddMiss             = 29
		sEspFlag             = 30
		sSaveExec            = 31
		sM0                  = 32 // lane mask: lid < dV4
		sM1                  = 33 // lane mask: lid+256 < dV4
		sM2                  = 34 // lane mask: lid+512 < dV4
		sInjIdx              = 35 // tok*4 + c (preserved until skip_prev!)
		sTmp0                = 36 // EVEN-aligned 64-bit scratch pair (36:37)!
		sTmp1                = 37
		sRPtrLo, sRPtrHi     = 38, 39
		sXNPtrLo, sXNPtrHi   = 40, 41
		sNWPtrLo, sNWPtrHi   = 42, 43
		sPPtrLo, sPPtrHi     = 44, 45
		sMPtrLo, sMPtrHi     = 46, 47
	)

	// VGPR map (40 VGPRs -> W/SM=16!):
	//   v[0..11]  : vR0[0:3], vR1[0:3], vR2[0:3] (register-cached R!)
	//   v[12..23] : vP0[0:3], vP1[0:3], vP2[0:3] (prevOut / espDir / normW)
	//   v[24..35] : vM0[0:3], vM1[0:3], vM2[0:3] (cpuMiss scratch when addMiss!=0)
	//   v36       : vLid
	//   v37       : vOff0 (lid * 16)
	//   v38       : vT0
	//   v39       : vT1
	const (
		vR0   = 0
		vR1   = 4
		vR2   = 8
		vP0   = 12
		vP1   = 16
		vP2   = 20
		vM0   = 24
		vM1   = 28
		vM2   = 32
		vLid  = 36
		vOff0 = 37
		vT0   = 38
		vT1   = 39
	)

	const (
		bitsNegLog2E uint32 = 0xBFB8AA3B
		bitsQuarter  uint32 = 0x3E800000
		bitsEps      uint32 = 0x358637BD // 1e-6f
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // c = wgIdX (0..3)
	a.SMovB32(3, rdna4.RegTTmp7) // tok = wgIdY (0..T-1)

	// Load all 88 B of HCWriteNormBatchPushConst
	a.SLoadB128(sRLo, 0, 0x00)      // RAddr, XNAddr
	a.SLoadB128(sNWLo, 0, 0x10)     // NormWAddr, PrevOutAddr
	a.SLoadB128(sInjLo, 0, 0x20)    // PrevInjAddr, ESPDirAddr
	a.SLoadB64(sEspFlgLo, 0, 0x30)  // ESPFlagAddr
	a.SLoadB128(sD, 0, 0x38)        // D, HasPrev, DoNorm, ESPScale
	a.SLoadB128(sMissLo, 0, 0x48)   // CPUMissAddr, MoEHdrAddr
	a.SWaitKMCnt(0)

	// Wave subID = lid >> 5
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))

	// dV4 = D >> 2; byte offsets for this (tok, c)
	a.SLshrB32(sDV4, sD, rdna4.SImm(2))
	a.SLshlB32(sTmp0, sD, rdna4.SImm(2)) // D * 4 bytes

	// nwOffB = c * D * 4
	a.SMulI32(sTmp1, 2, sTmp0)
	a.SAddCoU32(sNWPtrLo, sNWLo, sTmp1)
	a.SAddCoCiU32(sNWPtrHi, sNWHi, rdna4.SImm(0))

	// tokPOffB = tok * D * 4
	a.SMulI32(sTmp1, 3, sTmp0)
	a.SAddCoU32(sPPtrLo, sPrevLo, sTmp1)
	a.SAddCoCiU32(sPPtrHi, sPrevHi, rdna4.SImm(0))
	a.SAddCoU32(sMPtrLo, sMissLo, sTmp1)
	a.SAddCoCiU32(sMPtrHi, sMissHi, rdna4.SImm(0))

	// tokROffB = (tok*4 + c) * D * 4
	a.SLshlB32(sInjIdx, 3, rdna4.SImm(2))
	a.SAddCoU32(sInjIdx, sInjIdx, 2) // tok*4 + c
	a.SMulI32(sSc, sInjIdx, sTmp0)   // reuse sSc temporarily for lo32
	a.SMulHiU32(sAddMiss, sInjIdx, sTmp0)
	a.SAddCoU32(sRPtrLo, sRLo, sSc)
	a.SAddCoCiU32(sRPtrHi, sRHi, sAddMiss)
	a.SAddCoU32(sXNPtrLo, sXNLo, sSc)
	a.SAddCoCiU32(sXNPtrHi, sXNHi, sAddMiss)

	// Per-chunk active masks (each thread handles up to 3 Vec4F32s = 12 floats: lid, lid+256, lid+512)
	a.VLshlrevB32(vOff0, rdna4.SImm(4), vLid)
	a.VCmpGtU32(sDV4, vLid)
	a.SMovB32(sM0, rdna4.RegVccLo)
	a.VAddNcU32Lit(vT0, 256, vLid)
	a.VCmpGtU32(sDV4, vT0)
	a.SMovB32(sM1, rdna4.RegVccLo)
	a.VAddNcU32Lit(vT0, 512, vLid)
	a.VCmpGtU32(sDV4, vT0)
	a.SMovB32(sM2, rdna4.RegVccLo)

	// Helper: load 3 Vec4 chunks under sM0/sM1/sM2 from sBasePtr into vDst[0..11]
	// Note: GlobalLoadB128 immediate offset is signed 13-bit (-4096..+4095); +4096 overflows!
	// So use sBasePtr+0, and for chunk 1 (+4096 B) & chunk 2 (+8192 B), use vT0/vT1 or 2-step add.
	// Better yet: compute vOff1 = vOff0 + 4096, vOff2 = vOff0 + 8192 on demand in vT0/vT1? No, we have
	// sRPtr etc. — let's just put vOff1 in vM0+0? No, vM0 is used! Just pass offset via VAddNcU32Lit(vT0, 4096, vOff0)!
	emitLoad3 := func(vDst, sBaseLo uint32, scope uint32, tag string) {
		a.SAndSaveExecB32(sSaveExec, sM0)
		a.SCBranchExecZ(tag + "_sk0")
		a.GlobalLoadB128Ex(vDst+0, vOff0, sBaseLo, 0, 0, scope)
		a.Label(tag + "_sk0")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SAndSaveExecB32(sSaveExec, sM1)
		a.SCBranchExecZ(tag + "_sk1")
		a.VAddNcU32Lit(vT0, 4096, vOff0)
		a.GlobalLoadB128Ex(vDst+4, vT0, sBaseLo, 0, 0, scope)
		a.Label(tag + "_sk1")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SAndSaveExecB32(sSaveExec, sM2)
		a.SCBranchExecZ(tag + "_sk2")
		a.VAddNcU32Lit(vT1, 8192, vOff0)
		a.GlobalLoadB128Ex(vDst+8, vT1, sBaseLo, 0, 0, scope)
		a.Label(tag + "_sk2")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitStore3 := func(vSrc, sBaseLo uint32, tag string) {
		a.SAndSaveExecB32(sSaveExec, sM0)
		a.SCBranchExecZ(tag + "_sk0")
		a.GlobalStoreB128(vOff0, vSrc+0, sBaseLo, 0)
		a.Label(tag + "_sk0")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SAndSaveExecB32(sSaveExec, sM1)
		a.SCBranchExecZ(tag + "_sk1")
		a.VAddNcU32Lit(vT0, 4096, vOff0)
		a.GlobalStoreB128(vT0, vSrc+4, sBaseLo, 0)
		a.Label(tag + "_sk1")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SAndSaveExecB32(sSaveExec, sM2)
		a.SCBranchExecZ(tag + "_sk2")
		a.VAddNcU32Lit(vT1, 8192, vOff0)
		a.GlobalStoreB128(vT1, vSrc+8, sBaseLo, 0)
		a.Label(tag + "_sk2")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Helper: 8-wave workgroup sum of vT0 -> result in vT0 across ALL lanes (1 barrier!)
	emitWGSum := func(tag string, needPostBarrier bool) {
		rdna4.EmitWave32ReduceSumF32(a, vT0, vT1)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
		a.VMovB32(vT1, sTmp0)
		a.DSStoreB32(vT1, vT0, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.SWaitDSCnt(0)
		a.SBarrier()
		a.VMovB32(vT1, rdna4.SImm(0))
		a.SClause(1)
		a.DSLoadB128(vM0+0, vT1, 0)
		a.DSLoadB128(vM0+4, vT1, 16)
		a.SWaitDSCnt(0)
		a.VAddF32(vM0+0, rdna4.VReg(vM0+0), vM0+1)
		a.VAddF32(vM0+2, rdna4.VReg(vM0+2), vM0+3)
		a.VAddF32(vM0+4, rdna4.VReg(vM0+4), vM0+5)
		a.VAddF32(vM0+6, rdna4.VReg(vM0+6), vM0+7)
		a.VAddF32(vM0+0, rdna4.VReg(vM0+0), vM0+2)
		a.VAddF32(vM0+4, rdna4.VReg(vM0+4), vM0+6)
		a.VAddF32(vT0, rdna4.VReg(vM0+0), vM0+4)
		if needPostBarrier {
			a.SBarrier()
		}
		_ = tag
	}

	// 1. Issue single-pass R load RIGHT NOW!
	emitLoad3(vR0, sRPtrLo, rdna4.ScopeCU, "ld_r")

	// 2. Optional HasPrev (flush PrevOut + optional CPUMiss into R)
	a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("skip_prev")

	// Load inj scalar: PrevInjAddr[(tok*4 + c)*4] (sTmp0:sTmp1 = 36:37 is even-aligned!)
	a.SLshlB32(sTmp1, sInjIdx, rdna4.SImm(2)) // (tok*4 + c) * 4
	a.SAddCoU32(sTmp0, sInjLo, sTmp1)
	a.SAddCoCiU32(sTmp1, sInjHi, rdna4.SImm(0))
	a.SLoadB32(sSc, sTmp0, 0)

	// Determine sAddMiss
	a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(2))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(4))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("skip_hdr_chk")
	a.SLoadB32(sTmp0, sHdrLo, 12) // MoEHdrAddr[3] = MissCount
	a.SWaitKMCnt(0)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.Label("skip_hdr_chk")

	// Issue PrevOut (and CPUMiss if sAddMiss != 0) loads WHILE R is still arriving!
	emitLoad3(vP0, sPPtrLo, rdna4.ScopeCU, "ld_prev")
	a.SCmpEqU32(sAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ld_miss")
	emitLoad3(vM0, sMPtrLo, rdna4.ScopeSYS, "ld_miss")
	a.Label("skip_ld_miss")

	// Compute sc = 2.0 * sigmoid(0.25 * inj) = 2.0 * rcp(1 + exp(-0.25 * inj))
	a.SWaitKMCnt(0)
	a.VMovB32(vT0, sSc)
	a.VMulF32Lit(vT0, bitsQuarter, vT0)
	a.VMulF32Lit(vT0, bitsNegLog2E, vT0)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VAddF32(vT0, rdna4.SFltPos1, vT0)
	a.VRcpF32(vT0, rdna4.VReg(vT0))
	a.VMulF32(vT0, rdna4.SFltPos2, vT0)
	a.VReadFirstLaneB32(sSc, vT0)

	a.SWaitLoadCnt(0)
	a.SCmpEqU32(sAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("prev_no_miss")
	for i := uint32(0); i < 12; i++ {
		a.VAddF32(vP0+i, rdna4.VReg(vP0+i), vM0+i)
	}
	a.Label("prev_no_miss")
	for i := uint32(0); i < 12; i++ {
		a.VFmacF32(vR0+i, sSc, vP0+i)
	}

	// If ESPScale == 0 (fast path), store updated R right now so it overlaps with DoNorm!
	a.SCmpLgU32(sEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("check_esp")
	emitStore3(vR0, sRPtrLo, "st_r_fast")
	a.SBranch("do_norm_sec")

	a.Label("skip_prev")
	a.SWaitLoadCnt(0)

	// 3. Optional ESP projection / steering
	a.Label("check_esp")
	a.SCmpEqU32(sEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("do_norm_sec")
	a.SLoadB32(sEspFlag, sEspFlgLo, 0)
	a.SWaitKMCnt(0)
	a.SCmpLgU32(sEspFlag, rdna4.SImm(0))
	a.SCBranchSCC1("esp_active")
	// ESP inactive, but if HasPrev modified R we still need to flush R!
	a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("do_norm_sec")
	emitStore3(vR0, sRPtrLo, "st_r_noesp")
	a.SBranch("do_norm_sec")

	a.Label("esp_active")
	emitLoad3(vP0, sEspDirLo, rdna4.ScopeCU, "ld_esp")
	a.SWaitLoadCnt(0)
	a.VMovB32(vT0, rdna4.SImm(0))
	masks := [3]uint32{sM0, sM1, sM2}
	for ch := uint32(0); ch < 3; ch++ {
		a.SAndSaveExecB32(sSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("esp_dot_sk%d", ch))
		for k := uint32(0); k < 4; k++ {
			a.VFmacF32(vT0, rdna4.VReg(vR0+ch*4+k), vP0+ch*4+k)
		}
		a.Label(fmt.Sprintf("esp_dot_sk%d", ch))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitWGSum("esp", true) // vT0 = dot; post-barrier so smem is safe for DoNorm!
	// coeff = (espFlag == 2) ? -espScale : (espScale * dot)
	a.VMulF32(vT0, sEspScale, vT0)
	a.SCmpEqU32(sEspFlag, rdna4.SImm(2))
	a.SCBranchSCC0("esp_have_coeff")
	a.SMovB32Lit(sTmp1, 0x80000000)
	a.VMovB32(vT1, sEspScale)
	a.VXorB32(vT0, sTmp1, vT1)
	a.Label("esp_have_coeff")
	a.VReadFirstLaneB32(sTmp0, vT0)
	// vR -= coeff * vP  <=>  vR = FMA(-coeff, vP, vR)
	a.SMovB32Lit(sTmp1, 0x80000000)
	a.SXorB32(sTmp0, sTmp0, sTmp1)
	for i := uint32(0); i < 12; i++ {
		a.VFmacF32(vR0+i, sTmp0, vP0+i)
	}
	emitStore3(vR0, sRPtrLo, "st_r_esp")

	// 4. Optional RMSNorm (ZERO re-read of R! Overlap NormW load with sumSq barrier!)
	a.Label("do_norm_sec")
	a.SCmpEqU32(sDoNorm, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")

	// Start loading NormW[0..2] right now while we compute sumSq & wait on barrier!
	emitLoad3(vP0, sNWPtrLo, rdna4.ScopeCU, "ld_nw")

	a.VMovB32(vT0, rdna4.SImm(0))
	for ch := uint32(0); ch < 3; ch++ {
		a.SAndSaveExecB32(sSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("sq_sk%d", ch))
		for k := uint32(0); k < 4; k++ {
			a.VFmacF32(vT0, rdna4.VReg(vR0+ch*4+k), vR0+ch*4+k)
		}
		a.Label(fmt.Sprintf("sq_sk%d", ch))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitWGSum("norm", false) // vT0 = totSq

	// invRMS = 1 / sqrt(totSq / float(D) + 1e-6) using IEEE NR FDiv matching IR!
	a.VCvtF32U32(vT1, sD)
	a.VRcpF32(vM0, rdna4.VReg(vT1))
	a.VFmaF32Mod(vM0+1, rdna4.VReg(vT1), rdna4.VReg(vM0), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vM0, rdna4.VReg(vM0+1), rdna4.VReg(vM0), rdna4.VReg(vM0))
	a.VMulF32(vT0, rdna4.VReg(vT0), vM0) // totSq / D
	a.VAddF32Lit(vT0, bitsEps, vT0)
	a.VSqrtF32(vT0, rdna4.VReg(vT0))
	a.VRcpF32(vT1, rdna4.VReg(vT0))
	a.VFmaF32Mod(vM0+1, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vT1, rdna4.VReg(vM0+1), rdna4.VReg(vT1), rdna4.VReg(vT1))
	a.VReadFirstLaneB32(sTmp0, vT1) // sTmp0 = invRMS

	a.SWaitLoadCnt(0) // wait for NormW
	for i := uint32(0); i < 12; i++ {
		a.VMulF32(vP0+i, rdna4.VReg(vR0+i), vP0+i)
		a.VMulF32(vP0+i, sTmp0, vP0+i)
	}
	emitStore3(vP0, sXNPtrLo, "st_xn")

	a.Label("epilogue")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildHCWriteNormBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "hc_write_norm_batch",
		VGPRCount:   40,
		SGPRCount:   64,
		LDSBytes:    32,
		KernargSize: 88,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 3},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(hc_write_norm_batch): %v", err))
	}
	return spec
}

// BuildGDNRecurrenceBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for GDNRecurrenceBatchSpec:
//   - Grid = (48, 1, 1), localX = 512 (16 waves = 4 kStrips x 128 vi).
//   - 4x SClause(7) SGPR-based state loads/stores (0 64-bit VGPR address adds).
//   - Caches all 32 K-values per kStrip in VGPRs via 8x SClause(7) DSLoadB128 (0 second smemK read!).
//   - Separate smemKvStrip & smemOStrip + double-buffered smemQ[2]/smemK[2] cuts barriers from 5 -> 3/tok!
//   - Scalar SLoadB32 for uniform alpha/beta/dtBias/ssmA; prefetches Z[t] during K-V recurrence!
//   - Fits in 88 VGPRs (<= 96 -> W/SM=16 max occupancy!).
func BuildGDNRecurrenceBatchRawSpec() rdna4.KernelSpec {
	const (
		sQKVLo, sQKVHi   = 4, 5
		sZLo, sZHi       = 6, 7
		sAlpLo, sAlpHi   = 8, 9
		sBetLo, sBetHi   = 10, 11
		sDtLo, sDtHi     = 12, 13
		sALo, sAHi       = 14, 15
		sNWLo, sNWHi     = 16, 17
		sStLo, sStHi     = 18, 19
		sLogLo, sLogHi   = 20, 21
		sOutLo, sOutHi   = 22, 23
		sBatchT          = 24
		sCommitMode      = 25
		sKStrip          = 26 // uniform across Wave32 (0..3)
		sSubInStrip      = 27 // uniform across Wave32 (0..3)
		sDtBias          = 28 // uniform f32
		sSsmA            = 29 // uniform f32
		sCurQKVLo        = 30
		sCurQKVHi        = 31
		sCurZLo          = 32
		sCurZHi          = 33
		sCurOutLo        = 34
		sCurOutHi        = 35
		sCurLogLo        = 36
		sCurLogHi        = 37
		sStPtrLo         = 38
		sStPtrHi         = 39
		sT               = 40
		sGt              = 41
		sBt              = 42
		sSlotOff         = 43 // 0 or 512 (double-buffer slot for smemQ/smemK)
		sTmp0            = 44 // EVEN-aligned 64-bit scratch pair (44:45)!
		sTmp1            = 45
		sNxtSlotOff      = 46
		sAlphaRaw        = 47
		sBetaRaw         = 48
		sQBaseOff        = 49 // qh * 128 * 4
		sVBaseOff        = 50 // (4096 + vh * 128) * 4
		sZBaseOff        = 51 // (vh * 128) * 4
		sSaveExec        = 52
		sKStripOff       = 53 // kStrip * 128 bytes
	)

	// LDS map (6,160 B total):
	//   [0 .. 1023]    : smemQ[2][128]   (512 B per slot)
	//   [1024 .. 2047] : smemK[2][128]   (512 B per slot)
	//   [2048 .. 4095] : smemKvStrip[512]
	//   [4096 .. 6143] : smemOStrip[512]
	//   [6144 .. 6159] : smemRed[4]
	const (
		ldsQBase   uint16 = 0
		ldsKBase   uint16 = 1024
		ldsKvStrip uint16 = 2048
		ldsOStrip  uint16 = 4096
		ldsRed     uint16 = 6144
	)

	// VGPR map (88 VGPRs <= 96 -> W/SM=16!):
	//   v[0..31]  : vS[0..31]
	//   v[32..63] : vK[0..31] (all 32 K floats for this kStrip loaded ONCE via 8x DSLoadB128!)
	//   v[64..67] : vQ0[0..3] (ping-pong Q DSLoadB128)
	//   v[68..71] : vQ1[0..3] (ping-pong Q DSLoadB128)
	//   v72       : vLid
	//   v73       : vViOff (vi * 4)
	//   v74       : vLidOff (lid * 4)
	//   v75       : vNormW
	//   v76       : vVVal
	//   v77       : vZVal
	//   v78       : vDelta / vAcc
	//   v79       : vT0
	//   v80       : vT1
	//   v81       : vT2
	//   v82       : vT3
	//   v83       : vKSlotOff (sKStripOff + slotOff)
	const (
		vS        = 0
		vK        = 32
		vQ0       = 64
		vQ1       = 68
		vLid      = 72
		vViOff    = 73
		vLidOff   = 74
		vNormW    = 75
		vVVal     = 76
		vZVal     = 77
		vAcc      = 78
		vT0       = 79
		vT1       = 80
		vT2       = 81
		vT3       = 82
		vKSlotOff = 83
	)

	bitsInvSqrt128 := math.Float32bits(float32(1.0 / math.Sqrt(128.0)))
	const (
		bitsLog2E    uint32 = 0x3FB8AA3B
		bitsNegLog2E uint32 = 0xBFB8AA3B
		bitsLn2      uint32 = 0x3F317218
		bits20       uint32 = 0x41A00000
		bits128      uint32 = 0x43000000
		bitsEps      uint32 = 0x358637BD
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // vh = wgIdX (0..47)

	// Load all 96 B kernargs
	a.SLoadB128(sQKVLo, 0, 0x00) // QKV, Z
	a.SLoadB128(sAlpLo, 0, 0x10) // Alpha, Beta
	a.SLoadB128(sDtLo, 0, 0x20)  // DtBias, SSMA
	a.SLoadB128(sNWLo, 0, 0x30)  // NormW, State
	a.SLoadB128(sLogLo, 0, 0x48) // Log, Out
	a.SLoadB64(sBatchT, 0, 0x58) // BatchT, CommitMode
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// Wave-uniform coordinates: kStrip = lid >> 7 (0..3), subInStrip = (lid & 127) >> 5 (0..3)
	a.VLshrrevB32(vT0, rdna4.SImm(7), vLid)
	a.VReadLaneB32(sKStrip, vT0, rdna4.SImm(0))
	a.VAndB32Lit(vT0, 127, vLid) // vi (0..127)
	a.VLshrrevB32(vT1, rdna4.SImm(5), vT0)
	a.VReadLaneB32(sSubInStrip, vT1, rdna4.SImm(0))
	a.VLshlrevB32(vViOff, rdna4.SImm(2), vT0)
	a.VLshlrevB32(vLidOff, rdna4.SImm(2), vLid)
	a.SLshlB32(sKStripOff, sKStrip, rdna4.SImm(7)) // kStrip * 128 B

	// Load uniform dtBias[vh], ssmA[vh] + per-thread normW[vi]
	a.SLshlB32(sTmp0, 2, rdna4.SImm(2)) // vh * 4
	a.SAddCoU32(sDtLo, sDtLo, sTmp0)
	a.SAddCoCiU32(sDtHi, sDtHi, rdna4.SImm(0))
	a.SAddCoU32(sALo, sALo, sTmp0)
	a.SAddCoCiU32(sAHi, sAHi, rdna4.SImm(0))
	a.SLoadB32(sDtBias, sDtLo, 0)
	a.SLoadB32(sSsmA, sALo, 0)
	a.SAddCoU32(sAlpLo, sAlpLo, sTmp0) // AlphaAddr + vh*4
	a.SAddCoCiU32(sAlpHi, sAlpHi, rdna4.SImm(0))
	a.SAddCoU32(sBetLo, sBetLo, sTmp0) // BetaAddr + vh*4
	a.SAddCoCiU32(sBetHi, sBetHi, rdna4.SImm(0))

	// Base offsets in QKV/Z/Out for this vh
	a.SAndB32(sTmp0, 2, rdna4.SImm(15))          // qh = vh & 15
	a.SLshlB32(sQBaseOff, sTmp0, rdna4.SImm(9))  // qh * 128 * 4
	a.SLshlB32(sZBaseOff, 2, rdna4.SImm(9))      // vh * 128 * 4
	a.SAddCoU32Lit(sVBaseOff, sZBaseOff, 4096*4) // (4096 + vh*128) * 4

	// Compute sStPtr = StateAddr + (vh * 16384 + kStrip * 4096) * 4
	a.SLshlB32(sTmp0, 2, rdna4.SImm(16))         // vh * 65536 B
	a.SLshlB32(sTmp1, sKStrip, rdna4.SImm(14))   // kStrip * 16384 B
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sStPtrLo, sStLo, sTmp0)
	a.SAddCoCiU32(sStPtrHi, sStHi, rdna4.SImm(0))

	// Issue NormW[vi] + ALL 32 vS[0..31] state loads in 4x SClause(7) bursts!
	a.GlobalLoadB32(vNormW, vViOff, sNWLo, 0)
	a.SMovB32(sTmp0, sStPtrLo)
	a.SMovB32(sTmp1, sStPtrHi)
	for grp := uint32(0); grp < 4; grp++ {
		a.SClause(7)
		for j := uint32(0); j < 8; j++ {
			a.GlobalLoadB32(vS+grp*8+j, vViOff, sTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
	}

	// Prologue: load t=0 Q & K into slot 0 (smemQ[0], smemK[0]) WHILE vS[0..31] arrive from GDDR6!
	a.SMovB32(sCurQKVLo, sQKVLo)
	a.SMovB32(sCurQKVHi, sQKVHi)
	a.SMovB32(sCurZLo, sZLo)
	a.SMovB32(sCurZHi, sZHi)
	a.SMovB32(sCurOutLo, sOutLo)
	a.SMovB32(sCurOutHi, sOutHi)
	// sCurLog = LogAddr + vh * 257 * 4
	a.SMulI32Lit(sTmp0, 2, 257*4)
	a.SAddCoU32(sCurLogLo, sLogLo, sTmp0)
	a.SAddCoCiU32(sCurLogHi, sLogHi, rdna4.SImm(0))

	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("prol_skip_qk")
	a.SAddCoU32(sTmp0, sCurQKVLo, sQBaseOff)
	a.SAddCoCiU32(sTmp1, sCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(vT0, vViOff, sTmp0, 0) // Q[0]
	a.SAddCoU32Lit(sTmp0, sTmp0, 2048*4)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(vT1, vViOff, sTmp0, 0) // K[0]
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB32(vViOff, vT0, ldsQBase)
	a.DSStoreB32(vViOff, vT1, ldsKBase)
	a.Label("prol_skip_qk")

	a.SWaitKMCnt(0) // dtBias, ssmA ready
	a.SWaitLoadCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sT, rdna4.SImm(0))
	a.SMovB32(sSlotOff, rdna4.SImm(0))

	// =========================================================================
	// Main Token Loop (t = 0 .. BatchT-1) — ONLY 3 SBarrier()s per token!
	// =========================================================================
	a.Label("t_loop")
	// 1. Issue alpha[t], beta[t] (scalar), vVal[t] (all strips), and zVal[t] (strip 0) WHILE reading vK[0..31]!
	a.SLoadB32(sAlphaRaw, sAlpLo, 0)
	a.SLoadB32(sBetaRaw, sBetLo, 0)
	a.SAddCoU32(sTmp0, sCurQKVLo, sVBaseOff)
	a.SAddCoCiU32(sTmp1, sCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(vVVal, vViOff, sTmp0, 0)
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_z_ld")
	a.SAddCoU32(sTmp0, sCurZLo, sZBaseOff)
	a.SAddCoCiU32(sTmp1, sCurZHi, rdna4.SImm(0))
	a.GlobalLoadB32(vZVal, vViOff, sTmp0, 0)
	a.Label("skip_z_ld")

	// Load ALL 32 K floats for this kStrip from smemK[slot] ONCE into vK[0..31] (8x DSLoadB128!)
	a.SAddCoU32(sTmp0, sKStripOff, sSlotOff)
	a.VMovB32(vKSlotOff, sTmp0)
	a.SClause(7)
	for g := uint32(0); g < 8; g++ {
		a.DSLoadB128(vK+g*4, vKSlotOff, ldsKBase+uint16(g*16))
	}
	a.SWaitDSCnt(0)

	// kvPart = sum_{j=0..31} vS[j] * vK[j] (exact sequential order for bit-exact recurrence)
	a.VMulF32(vAcc, rdna4.VReg(vS+0), vK+0)
	for j := uint32(1); j < 32; j++ {
		a.VFmacF32(vAcc, rdna4.VReg(vS+j), vK+j)
	}
	a.DSStoreB32(vLidOff, vAcc, ldsKvStrip)

	// Compute gt & bt while DSStore drains (overlapping with memory!)
	a.SWaitKMCnt(0)
	// u = alpha + dtBias; sp = (u > 20) ? u : log(1 + exp(u)); gt = exp(sp * ssmA)
	a.VMovB32(vT0, sAlphaRaw)
	a.VAddF32(vT0, sDtBias, vT0)
	a.VMulF32Lit(vT1, bitsLog2E, vT0)
	a.VExpF32(vT1, rdna4.VReg(vT1))
	a.VAddF32(vT1, rdna4.SFltPos1, vT1)
	a.VLogF32(vT1, rdna4.VReg(vT1))
	a.VMulF32Lit(vT1, bitsLn2, vT1)
	a.VMovB32Lit(vT2, bits20)
	a.VCmpGtF32(rdna4.VReg(vT0), vT2)
	a.VCndMaskB32E64(vT1, rdna4.VReg(vT1), rdna4.VReg(vT0), rdna4.RegVccLo)
	a.VMulF32(vT1, sSsmA, vT1)
	a.VMulF32Lit(vT1, bitsLog2E, vT1)
	a.VExpF32(vT1, rdna4.VReg(vT1))
	a.VReadFirstLaneB32(sGt, vT1)

	// bt = rcp(1 + exp(-beta))
	a.VMovB32(vT0, sBetaRaw)
	a.VMulF32Lit(vT0, bitsNegLog2E, vT0)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VAddF32(vT0, rdna4.SFltPos1, vT0)
	a.VRcpF32(vT0, rdna4.VReg(vT0))
	a.VReadFirstLaneB32(sBt, vT0)

	// Barrier #1: smemKvStrip ready!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 2. Reduce kv across 4 strips -> delta = (vVal - gt * kv) * bt
	a.SClause(3)
	a.DSLoadB32(vT0, vViOff, ldsKvStrip+0)
	a.DSLoadB32(vT1, vViOff, ldsKvStrip+512)
	a.DSLoadB32(vT2, vViOff, ldsKvStrip+1024)
	a.DSLoadB32(vT3, vViOff, ldsKvStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
	a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT2) // kv
	a.SWaitLoadCnt(0)                     // vVVal (& vZVal) ready!
	a.VFmaF32Mod(vT0, sGt, rdna4.VReg(vT0), rdna4.VReg(vVVal), rdna4.NegSrc0) // vVal - gt*kv
	a.VMulF32(vAcc, sBt, vT0) // vAcc = delta!

	// Optional CommitMode == 0 log write (strip 0 only!)
	a.SCmpEqU32(sCommitMode, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	// logBuf[logBase + 0] = gt (vi==0), [1+vi] = smemK[slot][vi], [129+vi] = delta
	a.VAddNcU32(vT1, sSlotOff, vViOff)
	a.DSLoadB32(vT2, vT1, ldsKBase)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_log_gt")
	a.VMovB32(vT3, sGt)
	a.GlobalStoreB32(vViOff, vT3, sCurLogLo, 0)
	a.Label("skip_log_gt")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(vViOff, vT2, sCurLogLo, 4)
	a.GlobalStoreB32(vViOff, vAcc, sCurLogLo, 129*4)
	a.Label("skip_log")

	// 3. State update vS[j] = gt*vS[j] + vK[j]*delta (VOPD bit-exact!) AND oPart = sum vS[j] * Q[j] (exact sequential)
	//    Ping-pong DSLoadB128 of smemQ[slot] (8 chunks of 4 floats = 32 floats)
	a.DSLoadB128(vQ0, vKSlotOff, ldsQBase+0)
	a.VMovB32(vT0, rdna4.SImm(0)) // oPart
	for g := uint32(0); g < 8; g++ {
		curQ, nxtQ := uint32(vQ0), uint32(vQ1)
		if g&1 == 1 {
			curQ, nxtQ = uint32(vQ1), uint32(vQ0)
		}
		if g < 7 {
			a.DSLoadB128(nxtQ, vKSlotOff, ldsQBase+uint16((g+1)*16))
		}
		// Update 4 state elements (doesn't need curQ yet -> overlaps with DSLoadB128!)
		base := vS + g*4
		kBase := vK + g*4
		a.VDualMulF32(base+0, sGt, base+0, base+1, sGt, base+1)
		a.VDualMulF32(base+2, sGt, base+2, base+3, sGt, base+3)
		a.VDualFmacF32(base+0, rdna4.VReg(kBase+0), vAcc, base+1, rdna4.VReg(kBase+1), vAcc)
		a.VDualFmacF32(base+2, rdna4.VReg(kBase+2), vAcc, base+3, rdna4.VReg(kBase+3), vAcc)
		if g < 7 {
			a.SWaitDSCnt(1)
		} else {
			a.SWaitDSCnt(0)
		}
		for k := uint32(0); k < 4; k++ {
			a.VFmacF32(vT0, rdna4.VReg(base+k), curQ+k)
		}
	}
	// Store oPart into SEPARATE smemOStrip (ZERO pre-store barrier needed!)
	a.DSStoreB32(vLidOff, vT0, ldsOStrip)

	// Advance token pointers & prefetch t+1's Q & K on strip 0 while Barrier #2 syncs!
	a.SAddCoU32(sT, sT, rdna4.SImm(1))
	a.SAddCoU32Lit(sCurQKVLo, sCurQKVLo, 10240*4)
	a.SAddCoCiU32(sCurQKVHi, sCurQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sAlpLo, sAlpLo, 48*4)
	a.SAddCoCiU32(sAlpHi, sAlpHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sBetLo, sBetLo, 48*4)
	a.SAddCoCiU32(sBetHi, sBetHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sCurLogLo, sCurLogLo, 48*257*4)
	a.SAddCoCiU32(sCurLogHi, sCurLogHi, rdna4.SImm(0))
	a.SMovB32Lit(sTmp0, 512)
	a.SXorB32(sNxtSlotOff, sSlotOff, sTmp0)

	// Barrier #2: smemOStrip ready!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 4. Strip 0: reduce O across 4 strips, compute Wave32 sum-of-squares, AND prefetch t+1 Q/K into nxtSlot!
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_a")
	// Issue t+1 Q & K global loads FIRST if sT < sBatchT (overlaps with O reduction!)
	a.SCmpLtU32(sT, sBatchT)
	a.SCBranchSCC0("skip_nxt_qk_ld")
	a.SAddCoU32(sTmp0, sCurQKVLo, sQBaseOff)
	a.SAddCoCiU32(sTmp1, sCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(vQ0+0, vViOff, sTmp0, 0) // Q[t+1]
	a.SAddCoU32Lit(sTmp0, sTmp0, 2048*4)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(vQ0+1, vViOff, sTmp0, 0) // K[t+1]
	a.Label("skip_nxt_qk_ld")

	a.SClause(3)
	a.DSLoadB32(vT0, vViOff, ldsOStrip+0)
	a.DSLoadB32(vT1, vViOff, ldsOStrip+512)
	a.DSLoadB32(vT2, vViOff, ldsOStrip+1024)
	a.DSLoadB32(vT3, vViOff, ldsOStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
	a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
	a.VMulF32Lit(vAcc, bitsInvSqrt128, vT0) // vAcc = oScaled (kept in VGPR — 0 LDS spill!)

	a.VMulF32(vT1, rdna4.VReg(vAcc), vAcc)
	rdna4.EmitWave32ReduceSumF32(a, vT1, vT2)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sSubInStrip, rdna4.SImm(2))
	a.VMovB32(vT2, sTmp0)
	a.DSStoreB32(vT2, vT1, ldsRed)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	// Commit t+1 Q & K into smemQ[nxtSlot]/smemK[nxtSlot] BEFORE Barrier #3!
	a.SCmpLtU32(sT, sBatchT)
	a.SCBranchSCC0("skip_strip0_a")
	a.SWaitLoadCnt(0)
	a.VAddNcU32(vT2, sNxtSlotOff, vViOff)
	a.SClause(1)
	a.DSStoreB32(vT2, vQ0+0, ldsQBase)
	a.DSStoreB32(vT2, vQ0+1, ldsKBase)
	a.Label("skip_strip0_a")

	// Barrier #3 (FUSED!): smemRed ready for Strip 0 AND smemQ[t+1]/smemK[t+1] ready for ALL 4 strips!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Strip 0 finishes RMSNorm + Sigmoid(z) + Out store!
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_b")
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSLoadB128(vQ1, vT0, ldsRed)
	a.SWaitDSCnt(0)
	a.VAddF32(vQ1+0, rdna4.VReg(vQ1+0), vQ1+1)
	a.VAddF32(vQ1+2, rdna4.VReg(vQ1+2), vQ1+3)
	a.VAddF32(vT0, rdna4.VReg(vQ1+0), vQ1+2) // totSq
	// invRMS = 1 / sqrt(totSq / 128 + 1e-6)
	a.VMovB32Lit(vT1, bits128)
	a.VRcpF32(vT2, rdna4.VReg(vT1))
	a.VFmaF32Mod(vT3, rdna4.VReg(vT1), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
	a.VMulF32(vT0, rdna4.VReg(vT0), vT2)
	a.VAddF32Lit(vT0, bitsEps, vT0)
	a.VSqrtF32(vT0, rdna4.VReg(vT0))
	a.VRcpF32(vT1, rdna4.VReg(vT0))
	a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vT1, rdna4.VReg(vT3), rdna4.VReg(vT1), rdna4.VReg(vT1)) // invRMS

	a.VMulF32(vAcc, rdna4.VReg(vAcc), vNormW)
	a.VMulF32(vAcc, rdna4.VReg(vAcc), vT1)
	// Sigmoid(z) = rcp(1 + exp(-z))
	a.VMulF32Lit(vT0, bitsNegLog2E, vZVal)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VAddF32(vT0, rdna4.SFltPos1, vT0)
	a.VRcpF32(vT0, rdna4.VReg(vT0))
	a.VMulF32(vAcc, rdna4.VReg(vAcc), vT0)

	a.SAddCoU32(sTmp0, sCurOutLo, sZBaseOff)
	a.SAddCoCiU32(sTmp1, sCurOutHi, rdna4.SImm(0))
	a.GlobalStoreB32(vViOff, vAcc, sTmp0, 0)
	a.Label("skip_strip0_b")

	// Advance Z/Out pointers & swap double-buffer slot; loop if sT < sBatchT!
	a.SAddCoU32Lit(sCurZLo, sCurZLo, 6144*4)
	a.SAddCoCiU32(sCurZHi, sCurZHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 6144*4)
	a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	a.SMovB32(sSlotOff, sNxtSlotOff)
	a.SCmpLtU32(sT, sBatchT)
	a.SCBranchSCC1("t_loop")

	// Commit updated vS[0..31] back to StateAddr if CommitMode != 0
	a.SCmpEqU32(sCommitMode, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(sTmp0, sStPtrLo)
	a.SMovB32(sTmp1, sStPtrHi)
	for grp := uint32(0); grp < 4; grp++ {
		a.SClause(7)
		for j := uint32(0); j < 8; j++ {
			a.GlobalStoreB32(vViOff, vS+grp*8+j, sTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
	}

	a.Label("epilogue")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNRecurrenceBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "gdn_recurrence_batch",
		VGPRCount:   88,
		SGPRCount:   64,
		LDSBytes:    6160,
		KernargSize: 96,
		MaxWGSize:   512,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 4, Kind: 2},
			{Offset: 0x5C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(gdn_recurrence_batch): %v", err))
	}
	return spec
}

// BuildGDNConvRecurrenceBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing GDNConvL2Batch (Conv1D + SiLU + Q/K L2Norm) + GDNRecurrenceBatch:
//   - Grid = (48, 1, 1), localX = 512 (16 waves = 4 kStrips x 128 vi).
//   - HistAddr is read-only (zero cross-WG race); commit-mode callers overlap GDNConvCommit with ssmOut.
//   - Strip 0 prepares Q (L2Norm), Strip 1 prepares K (L2Norm), Strip 2 prepares V (smemV double-buffer).
//   - Overlaps token t+1 Conv1D+SiLU+L2Norm directly inside the existing 3 barriers/token loop!
//   - Fits in 96 VGPRs, 64 SGPRs, 7216 B LDS.
func BuildGDNConvRecurrenceBatchRawSpec() rdna4.KernelSpec {
	const (
		sQKVLo, sQKVHi     = 4, 5   // 0x00: QKVInAddr
		sZLo, sZHi         = 6, 7   // 0x08: ZAddr
		sAlpLo, sAlpHi     = 8, 9   // 0x10: AlphaAddr
		sBetLo, sBetHi     = 10, 11 // 0x18: BetaAddr
		sDtLo, sDtHi       = 12, 13 // 0x20: DtBiasAddr
		sALo, sAHi         = 14, 15 // 0x28: SSMAAdr
		sNWLo, sNWHi       = 16, 17 // 0x30: NormWAddr
		sStLo, sStHi       = 18, 19 // 0x38: StateAddr
		sHistLo, sHistHi   = 20, 21 // 0x40: HistAddr (read-only)
		sConvWLo, sConvWHi = 22, 23 // 0x48: ConvWAddr
		sLogLo, sLogHi     = 24, 25 // 0x50: LogAddr
		sOutLo, sOutHi     = 26, 27 // 0x58: OutAddr
		sBatchT            = 28     // 0x60
		sCommitMode        = 29     // 0x64
		sKStrip            = 30     // 0..3
		sSubInStrip        = 31     // 0..3
		sDtBias            = 32
		sSsmA              = 33
		sCurQKVLo          = 34
		sCurQKVHi          = 35
		sCurZLo            = 36
		sCurZHi            = 37
		sCurOutLo          = 38
		sCurOutHi          = 39
		sCurLogLo          = 40
		sCurLogHi          = 41
		sStPtrLo           = 42
		sStPtrHi           = 43
		sT                 = 44
		sGt                = 45
		sBt                = 46
		sSlotOff           = 47 // 0 or 512
		sTmp0              = 48 // EVEN-aligned scratch pair (48:49)
		sTmp1              = 49
		sNxtSlotOff        = 50
		sAlphaRaw          = 51
		sBetaRaw           = 52
		sChBase            = 53 // Q=qh*128, K=2048+qh*128, V=4096+vh*128
		sZBaseOff          = 54 // vh*128*4
		sSaveExec          = 55
		sKStripOff         = 56 // kStrip * 128 B
		sChByteOff         = 57 // sChBase * 4
	)

	// LDS map (7,216 B total):
	const (
		ldsQBase   uint16 = 0
		ldsKBase   uint16 = 1024
		ldsVBase   uint16 = 2048
		ldsKvStrip uint16 = 3072
		ldsOStrip  uint16 = 5120
		ldsRed     uint16 = 7168
		ldsRedQ    uint16 = 7184
		ldsRedK    uint16 = 7200
	)

	// VGPR map (96 VGPRs):
	const (
		vS         = 0  // 0..31
		vK         = 32 // 32..63
		vQ0        = 64 // 64..67 (4-aligned)
		vQ1        = 68 // 68..71 (4-aligned)
		vLid       = 72
		vViOff     = 73
		vLidOff    = 74
		vNormW     = 75
		vVVal      = 76
		vZVal      = 77
		vAcc       = 78
		vT0        = 79
		vT1        = 80
		vT2        = 81
		vT3        = 82
		vKSlotOff  = 83
		vH0        = 84
		vH1        = 85
		vH2        = 86
		vSV        = 87
		vW         = 88 // 88..91 (4-aligned for GlobalLoadB128!)
		vXIn       = 92
		vChOff     = 93 // (sChBase + vi) * 4
		vViSlotOff = 94
	)

	bitsInvSqrt128 := math.Float32bits(float32(1.0 / math.Sqrt(128.0)))
	const (
		bitsLog2E    uint32 = 0x3FB8AA3B
		bitsNegLog2E uint32 = 0xBFB8AA3B
		bitsLn2      uint32 = 0x3F317218
		bits20       uint32 = 0x41A00000
		bits128      uint32 = 0x43000000
		bitsEps      uint32 = 0x358637BD
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // vh = wgIdX (0..47)

	// Load all 112 B kernargs
	a.SLoadB128(sQKVLo, 0, 0x00)   // QKVIn, Z
	a.SLoadB128(sAlpLo, 0, 0x10)   // Alpha, Beta
	a.SLoadB128(sDtLo, 0, 0x20)    // DtBias, SSMA
	a.SLoadB128(sNWLo, 0, 0x30)    // NormW, State
	a.SLoadB128(sHistLo, 0, 0x40)  // Hist, ConvW
	a.SLoadB128(sLogLo, 0, 0x50)   // Log, Out
	a.SLoadB64(sBatchT, 0, 0x60)   // BatchT, CommitMode
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// Wave-uniform coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(7), vLid)
	a.VReadLaneB32(sKStrip, vT0, rdna4.SImm(0))
	a.VAndB32Lit(vT0, 127, vLid) // vi (0..127)
	a.VLshrrevB32(vT1, rdna4.SImm(5), vT0)
	a.VReadLaneB32(sSubInStrip, vT1, rdna4.SImm(0))
	a.VLshlrevB32(vViOff, rdna4.SImm(2), vT0)
	a.VLshlrevB32(vLidOff, rdna4.SImm(2), vLid)
	a.SLshlB32(sKStripOff, sKStrip, rdna4.SImm(7)) // kStrip * 128 B

	// Load uniform dtBias[vh], ssmA[vh] & advance alpha/beta pointers
	a.SLshlB32(sTmp0, 2, rdna4.SImm(2)) // vh * 4
	a.SAddCoU32(sDtLo, sDtLo, sTmp0)
	a.SAddCoCiU32(sDtHi, sDtHi, rdna4.SImm(0))
	a.SAddCoU32(sALo, sALo, sTmp0)
	a.SAddCoCiU32(sAHi, sAHi, rdna4.SImm(0))
	a.SLoadB32(sDtBias, sDtLo, 0)
	a.SLoadB32(sSsmA, sALo, 0)
	a.SAddCoU32(sAlpLo, sAlpLo, sTmp0)
	a.SAddCoCiU32(sAlpHi, sAlpHi, rdna4.SImm(0))
	a.SAddCoU32(sBetLo, sBetLo, sTmp0)
	a.SAddCoCiU32(sBetHi, sBetHi, rdna4.SImm(0))

	// Channel base per strip:
	//   kStrip==0: qh*128; kStrip==1: 2048 + qh*128; kStrip==2: 4096 + vh*128
	a.SAndB32(sTmp0, 2, rdna4.SImm(15))        // qh = vh & 15
	a.SLshlB32(sChBase, sTmp0, rdna4.SImm(7))  // qh * 128
	a.SCmpEqU32(sKStrip, rdna4.SImm(1))
	a.SCBranchSCC0("ch_not_1")
	a.SAddCoU32Lit(sChBase, sChBase, 2048)
	a.SBranch("ch_done")
	a.Label("ch_not_1")
	a.SCmpEqU32(sKStrip, rdna4.SImm(2))
	a.SCBranchSCC0("ch_done")
	a.SLshlB32(sChBase, 2, rdna4.SImm(7)) // vh * 128
	a.SAddCoU32Lit(sChBase, sChBase, 4096)
	a.Label("ch_done")
	a.SLshlB32(sChByteOff, sChBase, rdna4.SImm(2))
	a.VAddNcU32(vChOff, sChByteOff, vViOff)

	a.SLshlB32(sZBaseOff, 2, rdna4.SImm(9)) // vh * 128 * 4

	// Compute sStPtr = StateAddr + (vh * 16384 + kStrip * 4096) * 4
	a.SLshlB32(sTmp0, 2, rdna4.SImm(16))       // vh * 65536 B
	a.SLshlB32(sTmp1, sKStrip, rdna4.SImm(14)) // kStrip * 16384 B
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sStPtrLo, sStLo, sTmp0)
	a.SAddCoCiU32(sStPtrHi, sStHi, rdna4.SImm(0))

	// Issue NormW[vi] + ALL 32 vS[0..31] state loads in 4x SClause(7) bursts!
	a.GlobalLoadB32(vNormW, vViOff, sNWLo, 0)
	a.SMovB32(sTmp0, sStPtrLo)
	a.SMovB32(sTmp1, sStPtrHi)
	for grp := uint32(0); grp < 4; grp++ {
		a.SClause(7)
		for j := uint32(0); j < 8; j++ {
			a.GlobalLoadB32(vS+grp*8+j, vViOff, sTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
	}

	// Prologue pointers
	a.SMovB32(sCurQKVLo, sQKVLo)
	a.SMovB32(sCurQKVHi, sQKVHi)
	a.SMovB32(sCurZLo, sZLo)
	a.SMovB32(sCurZHi, sZHi)
	a.SMovB32(sCurOutLo, sOutLo)
	a.SMovB32(sCurOutHi, sOutHi)
	a.SMulI32Lit(sTmp0, 2, 257*4)
	a.SAddCoU32(sCurLogLo, sLogLo, sTmp0)
	a.SAddCoCiU32(sCurLogHi, sLogHi, rdna4.SImm(0))

	// Helper: emit IEEE NR inv = 1 / sqrt(tot + 1e-6) into vDst using vT0, vT1, vT2 (preserving vSV).
	emitInvSqrtEps := func(vDst, vTot, vA, vB uint32) {
		a.VAddF32Lit(vTot, bitsEps, vTot)
		a.VSqrtF32(vTot, rdna4.VReg(vTot))
		a.VRcpF32(vDst, rdna4.VReg(vTot))
		a.VFmaF32Mod(vA, rdna4.VReg(vTot), rdna4.VReg(vDst), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vDst, rdna4.VReg(vA), rdna4.VReg(vDst), rdna4.VReg(vDst))
		_ = vB
	}

	// Helper: compute Conv1D + SiLU on strips 0, 1, 2 from vH0..vH2, vW[0..3], vXIn; shift hist;
	// write smemRedQ (strip 0), smemRedK (strip 1), smemV[vDstSlotOff] (strip 2).
	emitConvPrepStore := func(tag string, vDstSlotOff uint32) {
		a.SCmpLtU32(sKStrip, rdna4.SImm(3))
		a.SCBranchSCC0(tag + "_done")
		a.VMulF32(vSV, rdna4.VReg(vW+0), vH0)
		a.VFmacF32(vSV, rdna4.VReg(vW+1), vH1)
		a.VFmacF32(vSV, rdna4.VReg(vW+2), vH2)
		a.VFmacF32(vSV, rdna4.VReg(vW+3), vXIn)
		// Shift register-cached history
		a.VMovB32(vH0, rdna4.VReg(vH1))
		a.VMovB32(vH1, rdna4.VReg(vH2))
		a.VMovB32(vH2, rdna4.VReg(vXIn))
		// SiLU(vSV) = vSV * rcp(1 + exp(-vSV))
		a.VMulF32Lit(vT0, bitsNegLog2E, vSV)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT0, rdna4.VReg(vT0))
		a.VMulF32(vSV, rdna4.VReg(vSV), vT0)

		a.SCmpEqU32(sKStrip, rdna4.SImm(2))
		a.SCBranchSCC0(tag + "_qk")
		// Strip 2: store V[t, vi] into smemV[slot]
		a.DSStoreB32(vDstSlotOff, vSV, ldsVBase)
		a.SBranch(tag + "_done")

		a.Label(tag + "_qk")
		a.VMulF32(vT0, rdna4.VReg(vSV), vSV)
		rdna4.EmitWave32ReduceSumF32(a, vT0, vT1)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.SLshlB32(sTmp0, sSubInStrip, rdna4.SImm(2))
		a.VMovB32(vT1, sTmp0)
		a.SCmpEqU32(sKStrip, rdna4.SImm(0))
		a.SCBranchSCC0(tag + "_kred")
		a.DSStoreB32(vT1, vT0, ldsRedQ)
		a.SBranch(tag + "_rdone")
		a.Label(tag + "_kred")
		a.DSStoreB32(vT1, vT0, ldsRedK)
		a.Label(tag + "_rdone")
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(tag + "_done")
	}

	// Helper: finish L2Norm for Strip 0 (smemRedQ -> smemQ[slot]) and Strip 1 (smemRedK -> smemK[slot]).
	emitL2NormFinish := func(tag string, vDstSlotOff uint32) {
		a.SCmpLtU32(sKStrip, rdna4.SImm(2))
		a.SCBranchSCC0(tag + "_done")
		a.VMovB32(vT0, rdna4.SImm(0))
		a.SCmpEqU32(sKStrip, rdna4.SImm(0))
		a.SCBranchSCC0(tag + "_k")
		a.DSLoadB128(vQ0, vT0, ldsRedQ)
		a.SBranch(tag + "_wait")
		a.Label(tag + "_k")
		a.DSLoadB128(vQ0, vT0, ldsRedK)
		a.Label(tag + "_wait")
		a.SWaitDSCnt(0)
		a.VAddF32(vQ0+0, rdna4.VReg(vQ0+0), vQ0+1)
		a.VAddF32(vQ0+2, rdna4.VReg(vQ0+2), vQ0+3)
		a.VAddF32(vT0, rdna4.VReg(vQ0+0), vQ0+2)
		emitInvSqrtEps(vT1, vT0, vT2, vT3)
		a.VMulF32(vT0, rdna4.VReg(vSV), vT1)
		a.SCmpEqU32(sKStrip, rdna4.SImm(0))
		a.SCBranchSCC0(tag + "_kst")
		a.DSStoreB32(vDstSlotOff, vT0, ldsQBase)
		a.SBranch(tag + "_done")
		a.Label(tag + "_kst")
		a.DSStoreB32(vDstSlotOff, vT0, ldsKBase)
		a.Label(tag + "_done")
	}

	// Prologue: Strips 0,1,2 load Hist[0..2], ConvW[0..3] (B128), and QKVIn[0] WHILE vS[0..31] arrive!
	a.SCmpLtU32(sKStrip, rdna4.SImm(3))
	a.SCBranchSCC0("prol_skip_conv_ld")
	a.SMovB32(sTmp0, sHistLo)
	a.SMovB32(sTmp1, sHistHi)
	a.GlobalLoadB32(vH0, vChOff, sTmp0, 0)
	a.SAddCoU32Lit(sTmp0, sTmp0, 10240*4)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(vH1, vChOff, sTmp0, 0)
	a.SAddCoU32Lit(sTmp0, sTmp0, 10240*4)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(vH2, vChOff, sTmp0, 0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vChOff) // (chBase + vi) * 16 B
	a.GlobalLoadB128(vW, vT0, sConvWLo, 0)
	a.GlobalLoadB32(vXIn, vChOff, sCurQKVLo, 0)
	a.Label("prol_skip_conv_ld")

	// Advance sCurQKV to token 1 immediately so inside t_loop it always points to t+1!
	a.SAddCoU32Lit(sCurQKVLo, sCurQKVLo, 10240*4)
	a.SAddCoCiU32(sCurQKVHi, sCurQKVHi, rdna4.SImm(0))

	a.SWaitKMCnt(0)
	a.SWaitLoadCnt(0)
	emitConvPrepStore("prol_conv", vViOff)
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitL2NormFinish("prol_l2", vViOff)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sT, rdna4.SImm(0))
	a.SMovB32(sSlotOff, rdna4.SImm(0))

	// =========================================================================
	// Main Token Loop (t = 0 .. BatchT-1) — STILL ONLY 3 SBarrier()s per token!
	// =========================================================================
	a.Label("t_loop")
	a.SMovB32Lit(sTmp0, 512)
	a.SXorB32(sNxtSlotOff, sSlotOff, sTmp0)

	// 1. Issue alpha[t], beta[t] (scalar), zVal[t] (strip 0), AND QKVIn[t+1] (strips 0..2)!
	a.SLoadB32(sAlphaRaw, sAlpLo, 0)
	a.SLoadB32(sBetaRaw, sBetLo, 0)
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_z_ld")
	a.SAddCoU32(sTmp0, sCurZLo, sZBaseOff)
	a.SAddCoCiU32(sTmp1, sCurZHi, rdna4.SImm(0))
	a.GlobalLoadB32(vZVal, vViOff, sTmp0, 0)
	a.Label("skip_z_ld")

	a.SAddCoU32(sTmp0, sT, rdna4.SImm(1))
	a.SCmpLtU32(sTmp0, sBatchT)
	a.SCBranchSCC0("skip_nxt_x_ld")
	a.SCmpLtU32(sKStrip, rdna4.SImm(3))
	a.SCBranchSCC0("skip_nxt_x_ld")
	a.GlobalLoadB32(vXIn, vChOff, sCurQKVLo, 0)
	a.Label("skip_nxt_x_ld")

	// Load ALL 32 K floats for this kStrip from smemK[slot] ONCE into vK[0..31]!
	a.SAddCoU32(sTmp0, sKStripOff, sSlotOff)
	a.VMovB32(vKSlotOff, sTmp0)
	a.SClause(7)
	for g := uint32(0); g < 8; g++ {
		a.DSLoadB128(vK+g*4, vKSlotOff, ldsKBase+uint16(g*16))
	}
	a.SWaitDSCnt(0)

	// kvPart = sum_{j=0..31} vS[j] * vK[j] (exact sequential order!)
	a.VMulF32(vAcc, rdna4.VReg(vS+0), vK+0)
	for j := uint32(1); j < 32; j++ {
		a.VFmacF32(vAcc, rdna4.VReg(vS+j), vK+j)
	}
	a.DSStoreB32(vLidOff, vAcc, ldsKvStrip)

	// Compute gt & bt while loads drain!
	a.SWaitKMCnt(0)
	a.VMovB32(vT0, sAlphaRaw)
	a.VAddF32(vT0, sDtBias, vT0)
	a.VMulF32Lit(vT1, bitsLog2E, vT0)
	a.VExpF32(vT1, rdna4.VReg(vT1))
	a.VAddF32(vT1, rdna4.SFltPos1, vT1)
	a.VLogF32(vT1, rdna4.VReg(vT1))
	a.VMulF32Lit(vT1, bitsLn2, vT1)
	a.VMovB32Lit(vT2, bits20)
	a.VCmpGtF32(rdna4.VReg(vT0), vT2)
	a.VCndMaskB32E64(vT1, rdna4.VReg(vT1), rdna4.VReg(vT0), rdna4.RegVccLo)
	a.VMulF32(vT1, sSsmA, vT1)
	a.VMulF32Lit(vT1, bitsLog2E, vT1)
	a.VExpF32(vT1, rdna4.VReg(vT1))
	a.VReadFirstLaneB32(sGt, vT1)

	a.VMovB32(vT0, sBetaRaw)
	a.VMulF32Lit(vT0, bitsNegLog2E, vT0)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VAddF32(vT0, rdna4.SFltPos1, vT0)
	a.VRcpF32(vT0, rdna4.VReg(vT0))
	a.VReadFirstLaneB32(sBt, vT0)

	// Complete zVal[t] & QKVIn[t+1], then compute Conv1D+SiLU for t+1 before Barrier #1!
	a.SWaitLoadCnt(0)
	a.SAddCoU32(sTmp0, sT, rdna4.SImm(1))
	a.SCmpLtU32(sTmp0, sBatchT)
	a.SCBranchSCC0("skip_nxt_conv")
	a.VAddNcU32(vViSlotOff, sNxtSlotOff, vViOff)
	emitConvPrepStore("loop_conv", vViSlotOff)
	a.Label("skip_nxt_conv")

	// Barrier #1: smemKvStrip, smemRedQ/K (t+1), and smemV[nxtSlot] ready!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 2. Reduce kv across 4 strips AND load vVVal from smemV[slot][vi] (ZERO GDDR6 read!)
	a.VAddNcU32(vViSlotOff, sSlotOff, vViOff)
	a.SClause(4)
	a.DSLoadB32(vT0, vViOff, ldsKvStrip+0)
	a.DSLoadB32(vT1, vViOff, ldsKvStrip+512)
	a.DSLoadB32(vT2, vViOff, ldsKvStrip+1024)
	a.DSLoadB32(vT3, vViOff, ldsKvStrip+1536)
	a.DSLoadB32(vVVal, vViSlotOff, ldsVBase)
	a.SWaitDSCnt(0)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
	a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
	a.VFmaF32Mod(vT0, sGt, rdna4.VReg(vT0), rdna4.VReg(vVVal), rdna4.NegSrc0)
	a.VMulF32(vAcc, sBt, vT0) // vAcc = delta!

	// Optional CommitMode == 0 log write (strip 0 only!)
	a.SCmpEqU32(sCommitMode, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.DSLoadB32(vT2, vViSlotOff, ldsKBase)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_log_gt")
	a.VMovB32(vT3, sGt)
	a.GlobalStoreB32(vViOff, vT3, sCurLogLo, 0)
	a.Label("skip_log_gt")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(vViOff, vT2, sCurLogLo, 4)
	a.GlobalStoreB32(vViOff, vAcc, sCurLogLo, 129*4)
	a.Label("skip_log")

	// Finish L2Norm for t+1 (strips 0 & 1 -> smemQ/K[nxtSlot]) right BEFORE oPart loop!
	a.SAddCoU32(sTmp0, sT, rdna4.SImm(1))
	a.SCmpLtU32(sTmp0, sBatchT)
	a.SCBranchSCC0("skip_nxt_l2")
	a.VAddNcU32(vViSlotOff, sNxtSlotOff, vViOff)
	emitL2NormFinish("loop_l2", vViSlotOff)
	a.Label("skip_nxt_l2")

	// 3. State update vS[j] = gt*vS[j] + vK[j]*delta (VOPD bit-exact!) AND oPart = sum vS[j]*Q[j]
	a.DSLoadB128(vQ0, vKSlotOff, ldsQBase+0)
	a.VMovB32(vT0, rdna4.SImm(0)) // oPart
	for g := uint32(0); g < 8; g++ {
		curQ, nxtQ := uint32(vQ0), uint32(vQ1)
		if g&1 == 1 {
			curQ, nxtQ = uint32(vQ1), uint32(vQ0)
		}
		if g < 7 {
			a.DSLoadB128(nxtQ, vKSlotOff, ldsQBase+uint16((g+1)*16))
		}
		base := vS + g*4
		kBase := vK + g*4
		a.VDualMulF32(base+0, sGt, base+0, base+1, sGt, base+1)
		a.VDualMulF32(base+2, sGt, base+2, base+3, sGt, base+3)
		a.VDualFmacF32(base+0, rdna4.VReg(kBase+0), vAcc, base+1, rdna4.VReg(kBase+1), vAcc)
		a.VDualFmacF32(base+2, rdna4.VReg(kBase+2), vAcc, base+3, rdna4.VReg(kBase+3), vAcc)
		if g < 7 {
			a.SWaitDSCnt(1)
		} else {
			a.SWaitDSCnt(0)
		}
		for k := uint32(0); k < 4; k++ {
			a.VFmacF32(vT0, rdna4.VReg(base+k), curQ+k)
		}
	}
	a.DSStoreB32(vLidOff, vT0, ldsOStrip)

	// Advance token pointers
	a.SAddCoU32(sT, sT, rdna4.SImm(1))
	a.SAddCoU32Lit(sCurQKVLo, sCurQKVLo, 10240*4)
	a.SAddCoCiU32(sCurQKVHi, sCurQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sAlpLo, sAlpLo, 48*4)
	a.SAddCoCiU32(sAlpHi, sAlpHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sBetLo, sBetLo, 48*4)
	a.SAddCoCiU32(sBetHi, sBetHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sCurLogLo, sCurLogLo, 48*257*4)
	a.SAddCoCiU32(sCurLogHi, sCurLogHi, rdna4.SImm(0))

	// Barrier #2: smemOStrip AND smemQ/K[nxtSlot] ready!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 4. Strip 0: reduce O across 4 strips, compute Wave32 sum-of-squares
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_a")
	a.SClause(3)
	a.DSLoadB32(vT0, vViOff, ldsOStrip+0)
	a.DSLoadB32(vT1, vViOff, ldsOStrip+512)
	a.DSLoadB32(vT2, vViOff, ldsOStrip+1024)
	a.DSLoadB32(vT3, vViOff, ldsOStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
	a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
	a.VMulF32Lit(vAcc, bitsInvSqrt128, vT0)

	a.VMulF32(vT1, rdna4.VReg(vAcc), vAcc)
	rdna4.EmitWave32ReduceSumF32(a, vT1, vT2)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sSubInStrip, rdna4.SImm(2))
	a.VMovB32(vT2, sTmp0)
	a.DSStoreB32(vT2, vT1, ldsRed)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_strip0_a")

	// Barrier #3: smemRed ready for Strip 0!
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Strip 0 finishes RMSNorm + Sigmoid(z) + Out store!
	a.SCmpEqU32(sKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_b")
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSLoadB128(vQ1, vT0, ldsRed)
	a.SWaitDSCnt(0)
	a.VAddF32(vQ1+0, rdna4.VReg(vQ1+0), vQ1+1)
	a.VAddF32(vQ1+2, rdna4.VReg(vQ1+2), vQ1+3)
	a.VAddF32(vT0, rdna4.VReg(vQ1+0), vQ1+2)
	a.VMovB32Lit(vT1, bits128)
	a.VRcpF32(vT2, rdna4.VReg(vT1))
	a.VFmaF32Mod(vT3, rdna4.VReg(vT1), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
	a.VMulF32(vT0, rdna4.VReg(vT0), vT2)
	emitInvSqrtEps(vT1, vT0, vT3, vT2)

	a.VMulF32(vAcc, rdna4.VReg(vAcc), vNormW)
	a.VMulF32(vAcc, rdna4.VReg(vAcc), vT1)
	a.VMulF32Lit(vT0, bitsNegLog2E, vZVal)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VAddF32(vT0, rdna4.SFltPos1, vT0)
	a.VRcpF32(vT0, rdna4.VReg(vT0))
	a.VMulF32(vAcc, rdna4.VReg(vAcc), vT0)

	a.SAddCoU32(sTmp0, sCurOutLo, sZBaseOff)
	a.SAddCoCiU32(sTmp1, sCurOutHi, rdna4.SImm(0))
	a.GlobalStoreB32(vViOff, vAcc, sTmp0, 0)
	a.Label("skip_strip0_b")

	a.SAddCoU32Lit(sCurZLo, sCurZLo, 6144*4)
	a.SAddCoCiU32(sCurZHi, sCurZHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 6144*4)
	a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	a.SMovB32(sSlotOff, sNxtSlotOff)
	a.SCmpLtU32(sT, sBatchT)
	a.SCBranchSCC1("t_loop")

	// Commit updated vS[0..31] back to StateAddr if CommitMode != 0
	a.SCmpEqU32(sCommitMode, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(sTmp0, sStPtrLo)
	a.SMovB32(sTmp1, sStPtrHi)
	for grp := uint32(0); grp < 4; grp++ {
		a.SClause(7)
		for j := uint32(0); j < 8; j++ {
			a.GlobalStoreB32(vViOff, vS+grp*8+j, sTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
	}

	a.Label("epilogue")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNConvRecurrenceBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "gdn_conv_recurrence_batch",
		VGPRCount:   96,
		SGPRCount:   64,
		LDSBytes:    7216,
		KernargSize: 112,
		MaxWGSize:   512,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 4, Kind: 2},
			{Offset: 0x64, Size: 4, Kind: 2},
			{Offset: 0x68, Size: 4, Kind: 2},
			{Offset: 0x6C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(gdn_conv_recurrence_batch): %v", err))
	}
	return spec
}
