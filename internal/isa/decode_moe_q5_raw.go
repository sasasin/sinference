package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMoEUniqDownV2Q50RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for Q5_0 weights (16 rows/WG = 4 rows/wave, 2 pairs of 2 rows/wave).
// 100% compatible with BatchMultiExpertPushConst (64 B) & Grid = (ceil(Rows/16), NumUnique, 1), localX = 128.
// Uses scalar early-exit, SGPR pointers, 128-bit DSStoreB128 staging (pair1 prefetched during pair0),
// hardware DSLoadU16/DSLoadU8 (zero unaligned shift/extract), and 64 VGPRs (W/SM=16!).
func BuildMoEUniqDownV2Q50RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeQ5_0)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sDAddrLo, sDAddrHi     = 24, 25
		sP1AddrLo, sP1AddrHi   = 26, 27
		sCount                 = 28
		sSubID                 = 29
		sRowWaveBase           = 30
		sNb                    = 31
		sRowBytes              = 32
		sNChunks               = 33
		sRemV4                 = 34
		sSubBase               = 35
		sHid0                  = 36 // 36..39 (4-aligned for SLoadB128!)
		sXTok0                 = 40 // 40:41..46:47
		sSaveExec              = 48
		sSaveExec2             = 49
		sNeg16                 = 50 // -16.0f
		sRow0                  = 51
		sRow1                  = 52
	)

	// LDS map (3,584 B total):
	//   4 waves x 896 B (2 rows x 20 blocks x 22 B = 880 B <= 896 B!)
	const waveBytes uint32 = 896

	// VGPR map (64 VGPRs -> W/SM=16!):
	const (
		vAcc    = 0  // 0..3
		vP0     = 4  // 4..7
		vPLast  = 8  // 8..11
		vXLo    = 12 // 12..15
		vXHi    = 16 // 16..19
		vLo     = 20 // 20..23
		vHi     = 24 // 24..27
		vLid    = 28
		vLane   = 29
		vLdOff0 = 30
		vLdOff1 = 31
		vSmWr0  = 32
		vSmWr1  = 33
		vRHalfB = 34
		vLane16 = 35
		vC      = 36
		vD      = 37
		vB0     = 38
		vB1     = 39
		vB2     = 40
		vB3     = 41
		vQhLo   = 42
		vQhHi   = 43
		vT0     = 44
		vT1     = 45
		vT2     = 46
		vT3     = 47
		vXOff   = 48
		vRHalf  = 49
		vJBase  = 50
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	// Load plan entry
	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRHalf, rdna4.SImm(4), vLane)
	a.VAndB32(vLane16, rdna4.SImm(15), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 22)
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)
	a.SMovB32Lit(sNeg16, 0xC1800000) // -16.0f

	// pairV4 = (rowBytes * 2) >> 4 = rowBytes >> 3; remV4 = max(0, pairV4 - 32)
	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(3))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sHid0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sHid0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sHidBaseLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sHidBaseHi, sSaveExec)
	}

	a.SMulI32(sTmp0, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sTmp1, sRowWaveBase, sRowBytes)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sTmp1)
	a.SLshlB32(sTmp0, sRowBytes, rdna4.SImm(1))
	a.SAddCoU32(sP1AddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sP1AddrHi, sDAddrHi, rdna4.SImm(0))

	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRHalfB, rdna4.VReg(vRHalf), sRowBytes)
	a.VAddNcU32(vRHalfB, sSubBase, vRHalfB)

	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	emitLoadPair := func(sAddrLo uint32, tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitPair := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	emitLoadPair(sDAddrLo, "p0_ld_skip")
	a.SWaitLoadCnt(0)
	emitCommitPair("p0_st_skip")

	emitEvalPair := func(pairIdx uint32, prefetchNext bool) {
		for k := uint32(0); k < 4; k++ {
			a.VMovB32(vAcc+k, rdna4.SImm(0))
		}
		a.VMovB32(vC, rdna4.VReg(vLane16))
		a.Label(fmt.Sprintf("p%d_cloop", pairIdx))
		a.VCmpGtU32(sNChunks, vC)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("p%d_cdone", pairIdx))

		// b = vC >> 2 (vT0), q4 = vC & 3 (vT1), jBase = q4 * 4 (vJBase)
		a.VLshrrevB32(vT0, rdna4.SImm(2), vC)
		a.VAndB32(vT1, rdna4.SImm(3), vC)
		a.VLshlrevB32(vJBase, rdna4.SImm(2), vT1)
		// bOff = vRHalfB + b * 22 (vT2), qsOff = bOff + q4 * 4 (vT3)
		a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 22, rdna4.VReg(vRHalfB))
		a.VAddNcU32(vT3, rdna4.VReg(vT2), vJBase)

		// Hardware DSLoadU16 (d, qhLo, qhHi) + 4x DSLoadU8 (qs[0..3]) in ONE SClause(6)!
		a.SClause(6)
		a.DSLoadU16(vD, vT2, 0)
		a.DSLoadU16(vQhLo, vT2, 2)
		a.DSLoadU16(vQhHi, vT2, 4)
		a.DSLoadU8(vB0, vT3, 6)
		a.DSLoadU8(vB1, vT3, 7)
		a.DSLoadU8(vB2, vT3, 8)
		a.DSLoadU8(vB3, vT3, 9)

		// vXOff = (b << 7) + (q4 << 4)
		a.VLshlrevB32(vXOff, rdna4.SImm(7), vT0)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
		a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

		a.SClause(1)
		a.GlobalLoadB128(vXLo, vXOff, sXTok0, 0)
		a.GlobalLoadB128(vXHi, vXOff, sXTok0, 64)

		a.SWaitDSCnt(0)
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
		// Shift qhLo & qhHi right by jBase so bits [0..3] match k=0..3!
		a.VLshrrevB32(vQhLo, rdna4.VReg(vJBase), vQhLo)
		a.VLshrrevB32(vQhHi, rdna4.VReg(vJBase), vQhHi)

		for k := uint32(0); k < 4; k++ {
			// lo: (qb & 15) | (((qhLo >> k) & 1) << 4) - 16
			a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
			if k == 0 {
				a.VAndB32(vT1, rdna4.SImm(1), vQhLo)
			} else {
				a.VBfeU32(vT1, rdna4.VReg(vQhLo), rdna4.SImm(k), rdna4.SImm(1))
			}
			a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(4), rdna4.VReg(vT0))
			a.VCvtF32U32(vLo+k, rdna4.VReg(vT0))
			a.VAddF32(vLo+k, sNeg16, vLo+k)

			// hi: (qb >> 4) | (((qhHi >> k) & 1) << 4) - 16
			a.VLshrrevB32(vT0, rdna4.SImm(4), vB0+k)
			if k == 0 {
				a.VAndB32(vT1, rdna4.SImm(1), vQhHi)
			} else {
				a.VBfeU32(vT1, rdna4.VReg(vQhHi), rdna4.SImm(k), rdna4.SImm(1))
			}
			a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(4), rdna4.VReg(vT0))
			a.VCvtF32U32(vHi+k, rdna4.VReg(vT0))
			a.VAddF32(vHi+k, sNeg16, vHi+k)
		}

		emitDot := func(t uint32) {
			a.VMulF32(vT0, rdna4.VReg(vLo+0), vXLo+0)
			a.VMulF32(vT1, rdna4.VReg(vHi+0), vXHi+0)
			for k := uint32(1); k < 4; k++ {
				a.VFmacF32(vT0, rdna4.VReg(vLo+k), vXLo+k)
				a.VFmacF32(vT1, rdna4.VReg(vHi+k), vXHi+k)
			}
			a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
			a.VFmacF32(vAcc+t, rdna4.VReg(vD), vT0)
		}

		a.SWaitLoadCnt(0)
		emitDot(0)

		for t := uint32(1); t < 4; t++ {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("p%d_tdone", pairIdx))
			a.SClause(1)
			a.GlobalLoadB128(vXLo, vXOff, sXTok0+t*2, 0)
			a.GlobalLoadB128(vXHi, vXOff, sXTok0+t*2, 64)
			a.SWaitLoadCnt(0)
			emitDot(t)
		}
		a.Label(fmt.Sprintf("p%d_tdone", pairIdx))

		a.VAddNcU32(vC, rdna4.SImm(16), vC)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SBranch(fmt.Sprintf("p%d_cloop", pairIdx))
		a.Label(fmt.Sprintf("p%d_cdone", pairIdx))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		if prefetchNext {
			a.SAddCoU32(sTmp0, sRowWaveBase, rdna4.SImm(2))
			a.SCmpLtU32(sTmp0, sRows)
			a.SCBranchSCC0("skip_p1_pref")
			emitLoadPair(sP1AddrLo, "p1_ld_skip")
			a.Label("skip_p1_pref")
		}

		a.SAddCoU32(sRow0, sRowWaveBase, rdna4.SImm(pairIdx*2))
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		for k := uint32(0); k < 4; k++ {
			if k > 0 {
				a.SCmpLeU32(sCount, rdna4.SImm(k))
				a.SCBranchSCC1(fmt.Sprintf("p%d_edone", pairIdx))
			}
			a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.DSSwizzleB32(vT0, vAcc+k, 0x101F)
			a.SWaitDSCnt(0)
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.DSSwizzleB32(vT0, vAcc+k, 0x201F)
			a.SWaitDSCnt(0)
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)

			a.SMulI32(sTmp0, sHid0+k, sRows)
			a.SAddCoU32(sTmp1, sTmp0, sRow0)
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
			a.SCmpLtU32(sRow0, sRows)
			a.SCBranchSCC0(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMovB32(vT0, sTmp1)
			a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			a.Label(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))

			a.SCmpLtU32(sRow1, sRows)
			a.SCBranchSCC0(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
			a.SAddCoU32(sTmp1, sTmp0, sRow1)
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
			a.SMovB32Lit(rdna4.RegExecLo, 0x00010000)
			a.VMovB32(vT0, sTmp1)
			a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			a.Label(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
		}
		a.Label(fmt.Sprintf("p%d_edone", pairIdx))

		if prefetchNext {
			a.SAddCoU32(sTmp0, sRowWaveBase, rdna4.SImm(2))
			a.SCmpLtU32(sTmp0, sRows)
			a.SCBranchSCC0("all_done")
			a.SWaitLoadCnt(0)
			emitCommitPair("p1_st_skip")
		}
	}

	emitEvalPair(0, true)
	emitEvalPair(1, false)

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q50RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      3584,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero: true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
