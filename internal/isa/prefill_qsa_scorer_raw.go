package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// QSAScorerMode selects which of the 3 S8 WMMA QSA block scorers to build.
const (
	QSAScorerModeCoarse   = 0 // QSACoarseScorerS8 (QSACoarseScorerPushConst, 64 B)
	QSAScorerModeFine     = 1 // QSABlockScorerS8CoopV4 (QSAScorerPushConst, 128 B)
	QSAScorerModeIndirect = 2 // QSABlockScorerS8IndirectV4 (QSAScorerPushConst, 128 B)
)

const (
	qsLdsK      uint16 = 0
	qsLdsQ      uint16 = 18432
	qsLdsSc     uint16 = 27648
	qsLdsScQ    uint16 = 27648 + 512
	qsLdsCand   uint16 = 28416
	qsSmStrideB uint32 = 144 // 36 u32
	qsEpStrideB uint32 = 272 // 68 u32 (reusing qsLdsK)

	// SGPR map (aligned for SLoadB128/B256)
	qs_sWgB          = 2
	qs_sWgT          = 3
	qs_sQLo          = 4
	qs_sQHi          = 5
	qs_sKLo          = 6
	qs_sScV4Lo       = 8
	qs_sGMLo         = 10
	qs_sSGLo         = 12
	qs_sCandLo       = 14
	qs_sCandHi       = 15
	qs_sBasePos      = 16
	qs_sT            = 17
	qs_sNTiles       = 18
	qs_sNBlocks      = 19
	qs_sSinkBlocks   = 20
	qs_sRecentBlocks = 21
	qs_sSubQ         = 22
	qs_sIsSubQ32     = 23
	qs_sTilesPerWG   = 24
	qs_sCandCount    = 25
	qs_sTileBase     = 26
	qs_sNBlocksEff   = 27
	qs_sM0           = 28
	qs_sQ0           = 29
	qs_sNQLimit      = 30
	qs_sB0           = 31
	qs_sNGroups      = 32
	qs_sNSuperGroups = 33
	qs_sNGMV4Stride  = 34
	qs_sFClampHi     = 35
	qs_sEvenMask     = 36
	qs_sPermX4Lo     = 37
	qs_sPermX4Hi     = 38
	qs_sPermX8Lo     = 39
	qs_sPermX8Hi     = 40
	qs_sH            = 41
	qs_sPass         = 42
	qs_sNPasses      = 43
	qs_sSaveExec     = 44
	qs_sSaveExec2    = 45
	qs_sTmp0         = 46
	qs_sTmp1         = 47
	qs_sTmp2         = 48
	qs_sTmp3         = 49
	qs_sQCurLo       = 50
	qs_sQCurHi       = 51
	qs_sQSCurLo      = 52
	qs_sQSCurHi      = 53
	qs_sQOkMask      = 54
	qs_sQOkScMask    = 55
	qs_sPtrLo        = 56
	qs_sPtrHi        = 57
	qs_sLoadTmp0     = 60
	qs_sLoadTmp1     = 61
	qs_sLoadTmp2     = 62
	qs_sLoadTmp3     = 63
	qs_sScRowStrideB = 64
	qs_sGMRowStrideB = 65
	qs_sSGRowStrideB = 66
	qs_sGGlobBase    = 67
	qs_sGMV4BaseB    = 68
	qs_sSGByteOff    = 69
	qs_sGMLeaderMask = 70
	qs_sSGLeaderMask = 71

	// VGPR layout (112 VGPRs -> W/SM=13)
	qs_vAcc      = 0
	qs_vCurC     = 32
	qs_vNextQ0   = 64
	qs_vNextQ1   = 68
	qs_vNextQSc  = 72
	qs_vA0       = 73
	qs_vA1       = 75
	qs_vB0       = 77
	qs_vB1       = 79
	qs_vLid      = 81
	qs_vLane     = 82
	qs_vSubMInWG = 83
	qs_vSubNInWG = 84
	qs_vRnLane   = 85
	qs_vRmBase   = 86
	qs_vSmRdQ    = 87
	qs_vSmRdK    = 88
	qs_vQRowOffB = 89
	qs_vQScOffB  = 90
	qs_vSmQWr    = 91
	qs_vKSc0     = 92
	qs_vKSc1     = 93
	qs_vBGlob0   = 94
	qs_vBGlob1   = 95
	qs_vBOk0     = 96
	qs_vBOk1     = 97
	qs_vBPair0B  = 98
	qs_vBPair1B  = 99
	qs_vT0       = 100
	qs_vT1       = 101
	qs_vT2       = 102
	qs_vT3       = 103
	qs_vT4       = 104
	qs_vT5       = 105
	qs_vT6       = 106
	qs_vTmpA     = 108
	qs_vTmpB     = 109
	qs_vTmpC     = 110
	qs_vTmpD     = 111
	// Stage-2 epilogue reuses dead vCurC..vNextQSc (32..72)
	qs_vW0      = 32
	qs_vOutW    = 36
	qs_vR0      = 40
	qs_vR1      = 44
	qs_vR2      = 48
	qs_vR3      = 52
	qs_vGMV4    = 56
	qs_vGMVal   = 60
	qs_vSGMax   = 61
	qs_vStR     = 63
	qs_vStC16   = 64
	qs_vStCU32B = 65
	qs_vGGlob   = 66
	qs_vTLoc    = 67
	qs_vTGlob   = 68
	qs_vRowOffB = 69
	qs_vRStart  = 70
	qs_vTValB   = 71
	qs_vZero    = 72
)

func emitQSPrologueAndKernargs(a *rdna4.Asm, mode int) {
	a.VMovB32(qs_vLid, rdna4.VReg(0))
	a.SMovB32(qs_sWgB, rdna4.RegTTmp9)
	a.SMovB32(qs_sWgT, rdna4.RegTTmp7)

	a.SMovB32Lit(qs_sFClampHi, 0x477FE000)
	a.SMovB32Lit(qs_sEvenMask, 0x55555555)
	a.SMovB32Lit(qs_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(qs_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(qs_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(qs_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(qs_sGMLeaderMask, 0x01010101)
	a.SMovB32Lit(qs_sSGLeaderMask, 0x00010001)

	if mode == QSAScorerModeCoarse {
		emitQSKernargsCoarse(a)
	} else {
		emitQSKernargsFineInd(a, mode)
	}
	for r := range uint32(32) {
		a.VMovB32(qs_vAcc+r, rdna4.SImm(0))
	}
}

func emitQSKernargsCoarse(a *rdna4.Asm) {
	a.SLoadB256(qs_sQLo, 0, 0x00)
	a.SLoadB256(qs_sBasePos, 0, 0x20)
	a.SWaitKMCnt(0)

	a.SMovB32(qs_sIsSubQ32, rdna4.SImm(0))
	a.SMovB32(qs_sTilesPerWG, rdna4.SImm(16))
	a.SMovB32(qs_sNPasses, rdna4.SImm(1))
	a.SCmpEqU32(qs_sSubQ, rdna4.SImm(32))
	a.SCBranchSCC0("coarse_subq16")
	a.SMovB32(qs_sIsSubQ32, rdna4.SImm(1))
	a.SMovB32(qs_sTilesPerWG, rdna4.SImm(32))
	a.SMovB32(qs_sNPasses, rdna4.SImm(2))
	a.Label("coarse_subq16")

	a.SMulI32(qs_sM0, qs_sWgT, qs_sTilesPerWG)
	a.SLshlB32(qs_sQ0, qs_sWgT, rdna4.SImm(6))
	a.SCmpEqU32(qs_sIsSubQ32, rdna4.SImm(0))
	a.SCBranchSCC1("coarse_nq4")
	a.SLshlB32(qs_sNQLimit, qs_sNTiles, rdna4.SImm(1))
	a.SBranch("coarse_nq_done")
	a.Label("coarse_nq4")
	a.SLshlB32(qs_sNQLimit, qs_sNTiles, rdna4.SImm(2))
	a.Label("coarse_nq_done")

	a.SLshlB32(qs_sB0, qs_sWgB, rdna4.SImm(7))
	a.SAddCoU32(qs_sTmp0, qs_sM0, qs_sTilesPerWG)
	a.SMinU32(qs_sTmp0, qs_sTmp0, qs_sNTiles)
	a.SLshlB32(qs_sTmp0, qs_sTmp0, rdna4.SImm(6))
	a.SMinU32(qs_sTmp0, qs_sTmp0, qs_sT)
	a.SAddCoU32(qs_sTmp0, qs_sBasePos, qs_sTmp0)
	a.SLshrB32(qs_sTmp0, qs_sTmp0, rdna4.SImm(2))

	a.SCmpLtU32(qs_sM0, qs_sNTiles)
	a.SCBranchSCC0("done")
	a.SCmpLtU32(qs_sB0, qs_sTmp0)
	a.SCBranchSCC0("done")
	a.SMovB32(qs_sNBlocksEff, qs_sNBlocks)
}

func emitQSKernargsFineInd(a *rdna4.Asm, mode int) {
	a.SLoadB256(qs_sQLo, 0, 0x00)
	a.SLoadB128(qs_sLoadTmp0, 0, 0x30)
	a.SLoadB64(qs_sSGLo, 0, 0x68)
	a.SWaitKMCnt(0)
	a.SMovB32(qs_sBasePos, qs_sLoadTmp0)
	a.SMovB32(qs_sT, qs_sLoadTmp1)
	a.SMovB32(qs_sNBlocks, qs_sLoadTmp2)
	a.SLoadB128(qs_sLoadTmp0, 0, 0x70)
	a.SWaitKMCnt(0)

	a.SMovB32(qs_sCandLo, qs_sLoadTmp0)
	a.SMovB32(qs_sCandHi, qs_sLoadTmp1)
	a.SMovB32(qs_sCandCount, qs_sLoadTmp2)
	a.SMovB32(qs_sTileBase, qs_sLoadTmp3)
	a.SMovB32(qs_sNPasses, rdna4.SImm(4))

	a.SLshlB32(qs_sM0, qs_sWgT, rdna4.SImm(6))
	a.SMovB32(qs_sQ0, qs_sM0)
	a.SMovB32(qs_sNQLimit, qs_sT)
	a.SLshlB32(qs_sB0, qs_sWgB, rdna4.SImm(7))

	if mode == QSAScorerModeFine {
		a.SAddCoU32(qs_sTmp0, qs_sM0, rdna4.SImm(64))
		a.SAddCoU32(qs_sTmp0, qs_sBasePos, qs_sTmp0)
		a.SLshrB32(qs_sTmp0, qs_sTmp0, rdna4.SImm(2))
		a.SCmpLtU32(qs_sM0, qs_sT)
		a.SCBranchSCC0("done")
		a.SCmpLtU32(qs_sB0, qs_sTmp0)
		a.SCBranchSCC0("done")
		a.SMovB32(qs_sNBlocksEff, qs_sNBlocks)
	} else {
		a.SCmpLtU32(qs_sM0, qs_sT)
		a.SCBranchSCC0("done")
		a.SCmpLtU32(qs_sB0, qs_sCandCount)
		a.SCBranchSCC0("done")
		a.SMovB32(qs_sNBlocksEff, qs_sCandCount)
	}
}

func emitQSIndirectCandAndLoadK(a *rdna4.Asm, mode int) {
	if mode == QSAScorerModeIndirect {
		a.SAddCoU32(qs_sTmp0, qs_sTileBase, qs_sWgT)
		a.SMulI32(qs_sTmp1, qs_sTmp0, qs_sCandCount)
		a.SMulHiU32(qs_sTmp2, qs_sTmp0, qs_sCandCount)
		a.SLshrB32(qs_sTmp3, qs_sTmp1, rdna4.SImm(30))
		a.SLshlB32(qs_sTmp2, qs_sTmp2, rdna4.SImm(2))
		a.SOrB32(qs_sTmp2, qs_sTmp2, qs_sTmp3)
		a.SLshlB32(qs_sTmp1, qs_sTmp1, rdna4.SImm(2))
		a.SAddCoU32(qs_sPtrLo, qs_sCandLo, qs_sTmp1)
		a.SAddCoCiU32(qs_sPtrHi, qs_sCandHi, qs_sTmp2)

		a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(qs_sTmp0, 128)
		a.VCmpGtU32(qs_sTmp0, qs_vLid)
		a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("ind_cand_skip")
		a.VAddNcU32(qs_vT0, qs_sB0, qs_vLid)
		a.VMovB32Lit(qs_vT1, 0xFFFFFFFF)
		a.VCmpGtU32(qs_sCandCount, qs_vT0)
		a.SAndSaveExecB32(qs_sSaveExec2, rdna4.RegVccLo)
		a.VLshlrevB32(qs_vT2, rdna4.SImm(2), qs_vT0)
		a.GlobalLoadB32(qs_vT1, qs_vT2, qs_sPtrLo, 0)
		a.SWaitLoadCnt(0)
		a.Label("ind_cand_skip")
		a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
		a.VCmpGtU32(qs_sTmp0, qs_vLid)
		a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("ind_cand_st_skip")
		a.VLshlrevB32(qs_vT2, rdna4.SImm(2), qs_vLid)
		a.DSStoreB32(qs_vT2, qs_vT1, qsLdsCand)
		a.Label("ind_cand_st_skip")
		a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.VLshrrevB32(qs_vT0, rdna4.SImm(3), qs_vLid)
	a.VAndB32(qs_vT1, rdna4.SImm(7), qs_vLid)
	a.VLshlrevB32(qs_vT1, rdna4.SImm(4), qs_vT1)
	a.VMadU32U24Lit(qs_vT2, rdna4.VReg(qs_vT0), qsSmStrideB, rdna4.VReg(qs_vT1))

	for rStep := uint32(0); rStep < 128; rStep += 32 {
		emitQSLoadKRow(a, mode, rStep)
	}

	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(qs_sTmp0, 128)
	a.VCmpGtU32(qs_sTmp0, qs_vLid)
	a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("ksc_skip")
	if mode == QSAScorerModeIndirect {
		a.VLshlrevB32(qs_vT3, rdna4.SImm(2), qs_vLid)
		a.DSLoadB32(qs_vT4, qs_vT3, qsLdsCand)
		a.SWaitDSCnt(0)
	} else {
		a.VAddNcU32(qs_vT4, qs_sB0, qs_vLid)
	}
	a.VMovB32(qs_vT6, rdna4.SImm(0))
	a.SAndSaveExecB32(qs_sSaveExec2, rdna4.RegExecLo)
	a.VCmpGtU32(qs_sNBlocks, qs_vT4)
	a.SAndSaveExecB32(qs_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("ksc_ld_skip")
	a.VMulLoU32Lit(qs_vT5, rdna4.VReg(qs_vT4), 144)
	a.GlobalLoadB32(qs_vT6, qs_vT5, qs_sKLo, 128)
	a.SWaitLoadCnt(0)
	a.Label("ksc_ld_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec2)
	a.VLshlrevB32(qs_vT3, rdna4.SImm(2), qs_vLid)
	a.DSStoreB32(qs_vT3, qs_vT6, qsLdsSc)
	a.Label("ksc_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
}

func emitQSLoadKRow(a *rdna4.Asm, mode int, rStep uint32) {
	if mode == QSAScorerModeIndirect {
		if rStep <= 64 {
			a.VAddNcU32(qs_vT3, rdna4.SImm(rStep), qs_vT0)
		} else {
			a.VAddNcU32Lit(qs_vT3, rStep, qs_vT0)
		}
		a.VLshlrevB32(qs_vT3, rdna4.SImm(2), qs_vT3)
		a.DSLoadB32(qs_vT4, qs_vT3, qsLdsCand)
		a.SWaitDSCnt(0)
	} else {
		if rStep <= 64 {
			a.VAddNcU32(qs_vT4, rdna4.SImm(rStep), qs_vT0)
		} else {
			a.VAddNcU32Lit(qs_vT4, rStep, qs_vT0)
		}
		a.VAddNcU32(qs_vT4, qs_sB0, qs_vT4)
	}
	a.VMovB32(qs_vNextQ0+0, rdna4.SImm(0))
	a.VMovB32(qs_vNextQ0+1, rdna4.SImm(0))
	a.VMovB32(qs_vNextQ0+2, rdna4.SImm(0))
	a.VMovB32(qs_vNextQ0+3, rdna4.SImm(0))

	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qs_sNBlocks, qs_vT4)
	a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(fmt.Sprintf("k_ld_skip_%d", rStep))
	a.VMulLoU32Lit(qs_vT5, rdna4.VReg(qs_vT4), 144)
	a.VAddNcU32(qs_vT5, rdna4.VReg(qs_vT5), qs_vT1)
	a.GlobalLoadB128(qs_vNextQ0, qs_vT5, qs_sKLo, 0)
	a.SWaitLoadCnt(0)
	a.Label(fmt.Sprintf("k_ld_skip_%d", rStep))
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
	a.DSStoreB128(qs_vT2, qs_vNextQ0, qsLdsK+uint16(rStep*qsSmStrideB))
}

func emitQSPrefetchHead(a *rdna4.Asm, label string, headOffB, scOffB int32) {
	for r := range uint32(8) {
		a.VMovB32(qs_vNextQ0+r, rdna4.SImm(0))
	}
	a.VMovB32(qs_vNextQSc, rdna4.SImm(0))

	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(qs_sSaveExec, qs_sQOkMask)
	a.SCBranchExecZ(label + "_q_skip")
	a.SClause(1)
	a.GlobalLoadB128(qs_vNextQ0, qs_vQRowOffB, qs_sQCurLo, headOffB)
	a.GlobalLoadB128(qs_vNextQ1, qs_vQRowOffB, qs_sQCurLo, headOffB+64)
	a.Label(label + "_q_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)

	a.SAndSaveExecB32(qs_sSaveExec, qs_sQOkScMask)
	a.SCBranchExecZ(label + "_sc_skip")
	a.GlobalLoadB32(qs_vNextQSc, qs_vQScOffB, qs_sQSCurLo, scOffB)
	a.Label(label + "_sc_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
}

func emitQSStoreQToLDS(a *rdna4.Asm, label string) {
	a.SClause(1)
	a.DSStoreB128(qs_vSmQWr, qs_vNextQ0, qsLdsQ)
	a.DSStoreB128(qs_vSmQWr, qs_vNextQ1, qsLdsQ+64)
	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(qs_sTmp0, 64)
	a.VCmpGtU32(qs_sTmp0, qs_vLid)
	a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(label + "_sc_st_skip")
	a.VLshlrevB32(qs_vT3, rdna4.SImm(2), qs_vLid)
	a.DSStoreB32(qs_vT3, qs_vNextQSc, qsLdsScQ)
	a.Label(label + "_sc_st_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
}

func emitQSHeadSetupAndLoop(a *rdna4.Asm) {
	a.VLshrrevB32(qs_vT0, rdna4.SImm(2), qs_vLid)
	a.VAndB32(qs_vT1, rdna4.SImm(3), qs_vLid)
	a.VLshlrevB32(qs_vT1, rdna4.SImm(4), qs_vT1)
	a.VMadU32U24Lit(qs_vSmQWr, rdna4.VReg(qs_vT0), qsSmStrideB, rdna4.VReg(qs_vT1))

	a.VAddNcU32(qs_vT2, qs_sQ0, qs_vT0)
	a.VCmpGtU32(qs_sNQLimit, qs_vT2)
	a.SMovB32(qs_sQOkMask, rdna4.RegVccLo)
	a.VMulLoU32Lit(qs_vQRowOffB, rdna4.VReg(qs_vT2), 528)
	a.VAddNcU32(qs_vQRowOffB, rdna4.VReg(qs_vQRowOffB), qs_vT1)

	a.SMovB32Lit(qs_sTmp0, 64)
	a.VAddNcU32(qs_vT3, qs_sQ0, qs_vLid)
	a.VCmpGtU32(qs_sTmp0, qs_vLid)
	a.SAndB32(qs_sQOkScMask, rdna4.RegVccLo, rdna4.RegExecLo)
	a.VCmpGtU32(qs_sNQLimit, qs_vT3)
	a.SAndB32(qs_sQOkScMask, qs_sQOkScMask, rdna4.RegVccLo)
	a.VMulLoU32Lit(qs_vQScOffB, rdna4.VReg(qs_vT3), 528)

	a.SMovB32(qs_sQCurLo, qs_sQLo)
	a.SMovB32(qs_sQCurHi, qs_sQHi)
	a.SAddCoU32Lit(qs_sQSCurLo, qs_sQLo, 512)
	a.SAddCoCiU32(qs_sQSCurHi, qs_sQHi, rdna4.SImm(0))

	emitQSPrefetchHead(a, "h0", 0, 0)
	a.SWaitLoadCnt(0)
	emitQSStoreQToLDS(a, "h0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VAndB32(qs_vLane, rdna4.SImm(31), qs_vLid)
	a.VLshrrevB32(qs_vT0, rdna4.SImm(5), qs_vLid)
	a.VLshrrevB32(qs_vT1, rdna4.SImm(2), qs_vT0)
	a.VLshlrevB32(qs_vSubMInWG, rdna4.SImm(5), qs_vT1)
	a.VAndB32(qs_vT2, rdna4.SImm(3), qs_vT0)
	a.VLshlrevB32(qs_vSubNInWG, rdna4.SImm(5), qs_vT2)
	a.VAndB32(qs_vRnLane, rdna4.SImm(15), qs_vLane)
	a.VLshrrevB32(qs_vT3, rdna4.SImm(4), qs_vLane)
	a.VLshlrevB32(qs_vRmBase, rdna4.SImm(3), qs_vT3)

	a.VAddNcU32(qs_vT4, rdna4.VReg(qs_vSubMInWG), qs_vRnLane)
	a.VMadU32U24Lit(qs_vSmRdQ, rdna4.VReg(qs_vT4), qsSmStrideB, rdna4.VReg(qs_vRmBase))
	a.VAddNcU32(qs_vT4, rdna4.VReg(qs_vSubNInWG), qs_vRnLane)
	a.VMadU32U24Lit(qs_vSmRdK, rdna4.VReg(qs_vT4), qsSmStrideB, rdna4.VReg(qs_vRmBase))

	fragBuf := [2][4]uint32{
		{qs_vA0, qs_vA1, qs_vB0, qs_vB1},
		{qs_vT0, qs_vT2, qs_vT4, qs_vT6},
	}
	issueKS := func(ks uint16) {
		f := fragBuf[ks&1]
		kOff := ks * 16
		a.SClause(3)
		a.DSLoadB64(f[0], qs_vSmRdQ, qsLdsQ+kOff)
		a.DSLoadB64(f[1], qs_vSmRdQ, qsLdsQ+uint16(16*qsSmStrideB)+kOff)
		a.DSLoadB64(f[2], qs_vSmRdK, qsLdsK+kOff)
		a.DSLoadB64(f[3], qs_vSmRdK, qsLdsK+uint16(16*qsSmStrideB)+kOff)
	}

	a.SMovB32(qs_sH, rdna4.SImm(0))
	a.Label("head_loop")
	a.SCmpLtU32(qs_sH, rdna4.SImm(3))
	a.SCBranchSCC0("no_next_q")
	emitQSPrefetchHead(a, "hn", 128, 4)
	a.Label("no_next_q")

	for r := uint32(0); r < 32; r += 2 {
		a.VDualMovB32(qs_vCurC+r, rdna4.SImm(0), qs_vCurC+r+1, rdna4.SImm(0))
	}
	issueKS(0)
	for ks := range uint16(8) {
		if ks < 7 {
			issueKS(ks + 1)
			a.SWaitDSCnt(4)
		} else {
			a.SWaitDSCnt(0)
		}
		f := fragBuf[ks&1]
		a.VWmmaS8(qs_vCurC+0, f[0], f[2], qs_vCurC+0)
		a.VWmmaS8(qs_vCurC+8, f[0], f[3], qs_vCurC+8)
		a.VWmmaS8(qs_vCurC+16, f[1], f[2], qs_vCurC+16)
		a.VWmmaS8(qs_vCurC+24, f[1], f[3], qs_vCurC+24)
	}

	emitQSAccumHead(a)

	a.SCmpLtU32(qs_sH, rdna4.SImm(3))
	a.SCBranchSCC0("head_done")
	a.SWaitLoadCnt(0)
	a.SBarrier()
	emitQSStoreQToLDS(a, "h_commit")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32Lit(qs_sQCurLo, qs_sQCurLo, 128)
	a.SAddCoCiU32(qs_sQCurHi, qs_sQCurHi, rdna4.SImm(0))
	a.SAddCoU32(qs_sQSCurLo, qs_sQSCurLo, rdna4.SImm(4))
	a.SAddCoCiU32(qs_sQSCurHi, qs_sQSCurHi, rdna4.SImm(0))
	a.SAddCoU32(qs_sH, qs_sH, rdna4.SImm(1))
	a.SBranch("head_loop")
	a.Label("head_done")
}

func emitQSAccumHead(a *rdna4.Asm) {
	a.VAddNcU32(qs_vT0, rdna4.VReg(qs_vSubMInWG), qs_vRmBase)
	a.VLshlrevB32(qs_vT0, rdna4.SImm(2), qs_vT0)
	for tm := range uint32(2) {
		tmBaseOff := uint16(tm * 16 * 4)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSLoadB32(qs_vA0+e, qs_vT0, qsLdsScQ+tmBaseOff+uint16(e*4))
		}
		a.SWaitDSCnt(0)
		for e := uint32(0); e < 8; e += 2 {
			qSc0, qSc1 := qs_vA0+e, qs_vA0+e+1
			idx00 := (tm*2+0)*8 + e
			idx01 := (tm*2+1)*8 + e
			a.VMaxI32(qs_vTmpA, rdna4.SImm(0), qs_vCurC+idx00)
			a.VMaxI32(qs_vTmpB, rdna4.SImm(0), qs_vCurC+idx00+1)
			a.VMaxI32(qs_vTmpC, rdna4.SImm(0), qs_vCurC+idx01)
			a.VMaxI32(qs_vTmpD, rdna4.SImm(0), qs_vCurC+idx01+1)
			a.VCvtF32I32(qs_vTmpA, rdna4.VReg(qs_vTmpA))
			a.VCvtF32I32(qs_vTmpB, rdna4.VReg(qs_vTmpB))
			a.VCvtF32I32(qs_vTmpC, rdna4.VReg(qs_vTmpC))
			a.VCvtF32I32(qs_vTmpD, rdna4.VReg(qs_vTmpD))
			a.VDualFmacF32(qs_vAcc+idx00, rdna4.VReg(qSc0), qs_vTmpA, qs_vAcc+idx00+1, rdna4.VReg(qSc1), qs_vTmpB)
			a.VDualFmacF32(qs_vAcc+idx01, rdna4.VReg(qSc0), qs_vTmpC, qs_vAcc+idx01+1, rdna4.VReg(qSc1), qs_vTmpD)
		}
	}
}

func emitQSEpiStage1(a *rdna4.Asm, mode int) {
	a.SBarrier()
	for tn := range uint32(2) {
		a.VAddNcU32(qs_vT0, rdna4.VReg(qs_vSubNInWG), qs_vRnLane)
		if tn == 1 {
			a.VAddNcU32(qs_vT0, rdna4.SImm(16), qs_vT0)
		}
		a.VLshlrevB32(qs_vT1, rdna4.SImm(2), qs_vT0)
		kScReg, bPairReg, bGlobReg := uint32(qs_vKSc0), uint32(qs_vBPair0B), uint32(qs_vBGlob0)
		if tn == 1 {
			kScReg, bPairReg, bGlobReg = qs_vKSc1, qs_vBPair1B, qs_vBGlob1
		}
		a.DSLoadB32(kScReg, qs_vT1, qsLdsSc)
		a.VLshrrevB32(bPairReg, rdna4.SImm(1), qs_vT0)
		a.VLshlrevB32(bPairReg, rdna4.SImm(2), bPairReg)
		if mode == QSAScorerModeIndirect {
			a.DSLoadB32(bGlobReg, qs_vT1, qsLdsCand)
		} else {
			a.VAddNcU32(bGlobReg, qs_sB0, qs_vT0)
		}
	}
	a.SWaitDSCnt(0)

	a.VMovB32(qs_vTmpA, rdna4.SImm(1))
	a.VCmpGtU32(qs_sNBlocks, qs_vBGlob0)
	a.VCndMaskB32(qs_vBOk0, rdna4.SImm(0), qs_vTmpA)
	a.VCmpGtU32(qs_sNBlocks, qs_vBGlob1)
	a.VCndMaskB32(qs_vBOk1, rdna4.SImm(0), qs_vTmpA)

	for tm := range uint32(2) {
		for e := range uint32(8) {
			a.VAddNcU32(qs_vT0, rdna4.VReg(qs_vSubMInWG), qs_vRmBase)
			a.VAddNcU32(qs_vT0, rdna4.SImm(tm*16+e), qs_vT0)
			a.VMulLoU32Lit(qs_vT1, rdna4.VReg(qs_vT0), qsEpStrideB)
			if mode != QSAScorerModeCoarse {
				a.VAddNcU32(qs_vT2, qs_sM0, qs_vT0)
				a.VAddNcU32(qs_vT2, qs_sBasePos, qs_vT2)
				a.VAddNcU32(qs_vT2, rdna4.SImm(1), qs_vT2)
				a.VLshrrevB32(qs_vT2, rdna4.SImm(2), qs_vT2)
			}
			for tn := range uint32(2) {
				idx := (tm*2+tn)*8 + e
				kScReg, bGlobReg, bOkReg, bPairReg := uint32(qs_vKSc0), uint32(qs_vBGlob0), uint32(qs_vBOk0), uint32(qs_vBPair0B)
				if tn == 1 {
					kScReg, bGlobReg, bOkReg, bPairReg = qs_vKSc1, qs_vBGlob1, qs_vBOk1, qs_vBPair1B
				}
				a.VMulF32(qs_vTmpA, rdna4.VReg(qs_vAcc+idx), kScReg)
				a.VMed3NumF32(qs_vTmpA, rdna4.VReg(qs_vTmpA), rdna4.SImm(0), qs_sFClampHi)
				if mode != QSAScorerModeCoarse {
					a.VCmpLtU32(rdna4.VReg(bGlobReg), qs_vT2)
					a.VCndMaskB32(qs_vTmpC, rdna4.SImm(0), bOkReg)
					a.VCmpNeU32(rdna4.SImm(0), qs_vTmpC)
					a.VCndMaskB32(qs_vTmpA, rdna4.SImm(0), qs_vTmpA)
				}
				a.VMovB32DPP(qs_vTmpB, qs_vTmpA, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(qs_vTmpC, rdna4.VReg(qs_vTmpA))
				a.VCvtF16F32E64(qs_vTmpD, rdna4.VReg(qs_vTmpB))
				a.VPackB32F16(qs_vTmpC, rdna4.VReg(qs_vTmpC), rdna4.VReg(qs_vTmpD))

				a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
				a.SAndSaveExecB32(qs_sSaveExec, qs_sEvenMask)
				a.VAddNcU32(qs_vT3, rdna4.VReg(qs_vT1), bPairReg)
				a.DSStoreB32(qs_vT3, qs_vTmpC, qsLdsK)
				a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
			}
		}
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitQSHalfWaveMax(a *rdna4.Asm, vVal, vTmp uint32) {
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, qs_sPermX4Lo, qs_sPermX4Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, qs_sPermX8Lo, qs_sPermX8Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
}

func emitQSEpiStage2Coarse(a *rdna4.Asm) {
	a.SLshlB32(qs_sTmp0, qs_sPass, rdna4.SImm(4))
	a.VAddNcU32(qs_vTLoc, qs_sTmp0, qs_vStR)
	a.VAddNcU32(qs_vTGlob, qs_sM0, qs_vTLoc)

	a.VAddNcU32(qs_vT0, rdna4.SImm(1), qs_vTGlob)
	a.VLshlrevB32(qs_vT0, rdna4.SImm(6), qs_vT0)
	a.VMinU32(qs_vT0, qs_sT, qs_vT0)
	a.VAddNcU32(qs_vT0, qs_sBasePos, qs_vT0)
	a.VLshrrevB32(qs_vT0, rdna4.SImm(2), qs_vT0)
	a.VMinU32(qs_vTValB, qs_sNBlocks, qs_vT0)
	a.VSubRevNcU32(qs_vRStart, qs_sRecentBlocks, qs_vTValB)
	a.VCmpLtU32(qs_sRecentBlocks, qs_vTValB)
	a.VCndMaskB32(qs_vRStart, rdna4.SImm(0), qs_vRStart)

	a.SCmpEqU32(qs_sIsSubQ32, rdna4.SImm(0))
	a.SCBranchSCC1("c_m0_4")
	a.VLshlrevB32(qs_vT0, rdna4.SImm(1), qs_vTLoc)
	a.VMadU32U24Lit(qs_vRowOffB, rdna4.VReg(qs_vT0), qsEpStrideB, rdna4.VReg(qs_vStCU32B))
	a.SClause(1)
	a.DSLoadB128(qs_vR0, qs_vRowOffB, qsLdsK)
	a.DSLoadB128(qs_vR1, qs_vRowOffB, qsLdsK+uint16(qsEpStrideB))
	a.SWaitDSCnt(0)
	for wi := range uint32(4) {
		a.VMovB32(qs_vR2+wi, rdna4.VReg(qs_vR0+wi))
		a.VMovB32(qs_vR3+wi, rdna4.VReg(qs_vR1+wi))
	}
	a.SBranch("c_rows_ready")

	a.Label("c_m0_4")
	a.VLshlrevB32(qs_vT0, rdna4.SImm(2), qs_vTLoc)
	a.VMadU32U24Lit(qs_vRowOffB, rdna4.VReg(qs_vT0), qsEpStrideB, rdna4.VReg(qs_vStCU32B))
	a.SClause(3)
	a.DSLoadB128(qs_vR0, qs_vRowOffB, qsLdsK)
	a.DSLoadB128(qs_vR1, qs_vRowOffB, qsLdsK+uint16(qsEpStrideB))
	a.DSLoadB128(qs_vR2, qs_vRowOffB, qsLdsK+uint16(2*qsEpStrideB))
	a.DSLoadB128(qs_vR3, qs_vRowOffB, qsLdsK+uint16(3*qsEpStrideB))
	a.SWaitDSCnt(0)

	a.Label("c_rows_ready")
	a.VLshlrevB32(qs_vT6, rdna4.SImm(3), qs_vGGlob)
	a.VMovB32(qs_vGMVal, rdna4.SImm(0))
	for wi := range uint32(4) {
		a.VCvtF32F16E64(qs_vT0, rdna4.VReg(qs_vR0+wi), false)
		a.VCvtF32F16E64(qs_vT1, rdna4.VReg(qs_vR1+wi), false)
		a.VMaxNumF32(qs_vT0, rdna4.VReg(qs_vT0), qs_vT1)
		a.VCvtF32F16E64(qs_vT1, rdna4.VReg(qs_vR2+wi), false)
		a.VCvtF32F16E64(qs_vT2, rdna4.VReg(qs_vR3+wi), false)
		a.VMaxNumF32(qs_vT1, rdna4.VReg(qs_vT1), qs_vT2)
		a.VMaxNumF32(qs_vT0, rdna4.VReg(qs_vT0), qs_vT1)

		a.VCvtF32F16E64(qs_vT1, rdna4.VReg(qs_vR0+wi), true)
		a.VCvtF32F16E64(qs_vT2, rdna4.VReg(qs_vR1+wi), true)
		a.VMaxNumF32(qs_vT1, rdna4.VReg(qs_vT1), qs_vT2)
		a.VCvtF32F16E64(qs_vT2, rdna4.VReg(qs_vR2+wi), true)
		a.VCvtF32F16E64(qs_vT3, rdna4.VReg(qs_vR3+wi), true)
		a.VMaxNumF32(qs_vT2, rdna4.VReg(qs_vT2), qs_vT3)
		a.VMaxNumF32(qs_vT1, rdna4.VReg(qs_vT1), qs_vT2)

		for bp := range uint32(2) {
			mxReg := uint32(qs_vT0)
			if bp == 1 {
				mxReg = qs_vT1
			}
			a.VAddNcU32(qs_vT4, rdna4.SImm(wi*2+bp), qs_vT6)
			a.VCmpGtU32(qs_sSinkBlocks, qs_vT4)
			a.SOrB32(qs_sTmp0, rdna4.RegVccLo, rdna4.SImm(0))
			a.VCmpGeU32(rdna4.VReg(qs_vT4), qs_vRStart)
			a.SOrB32(qs_sTmp0, qs_sTmp0, rdna4.RegVccLo)
			a.VCndMaskB32E64(mxReg, rdna4.VReg(mxReg), qs_sFClampHi, qs_sTmp0)
			a.VCmpLtU32(rdna4.VReg(qs_vT4), qs_vTValB)
			a.VCndMaskB32(mxReg, rdna4.SImm(0), mxReg)
		}
		a.VCvtF16F32E64(qs_vT2, rdna4.VReg(qs_vT0))
		a.VCvtF16F32E64(qs_vT3, rdna4.VReg(qs_vT1))
		a.VPackB32F16(qs_vOutW+wi, rdna4.VReg(qs_vT2), rdna4.VReg(qs_vT3))
		a.VMaxNumF32(qs_vT0, rdna4.VReg(qs_vT0), qs_vT1)
		a.VMaxNumF32(qs_vGMVal, rdna4.VReg(qs_vGMVal), qs_vT0)
	}

	a.VMovB32(qs_vSGMax, rdna4.VReg(qs_vGMVal))
	emitQSHalfWaveMax(a, qs_vSGMax, qs_vT0)

	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qs_sNTiles, qs_vTGlob)
	a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("c_ep_skip")

	a.VCmpGtU32(qs_sNGroups, qs_vGGlob)
	a.SAndSaveExecB32(qs_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("c_sc_skip")
	a.VMulLoU32(qs_vT0, rdna4.VReg(qs_vTGlob), qs_sScRowStrideB)
	a.VLshlAddU32(qs_vT0, rdna4.VReg(qs_vGGlob), rdna4.SImm(4), rdna4.VReg(qs_vT0))
	a.GlobalStoreB128NT(qs_vT0, qs_vOutW, qs_sScV4Lo, 0)
	a.Label("c_sc_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec2)

	a.SAndSaveExecB32(qs_sSaveExec2, qs_sSGLeaderMask)
	a.SCBranchExecZ("c_sg_skip")
	a.VMulLoU32(qs_vT0, rdna4.VReg(qs_vTGlob), qs_sSGRowStrideB)
	a.VAddNcU32(qs_vT0, qs_sSGByteOff, qs_vT0)
	a.GlobalStoreB32NT(qs_vT0, qs_vSGMax, qs_sGMLo, 0)
	a.Label("c_sg_skip")
	a.Label("c_ep_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
}

func emitQSEpiStage2Fine(a *rdna4.Asm) {
	a.SLshlB32(qs_sTmp0, qs_sPass, rdna4.SImm(4))
	a.VAddNcU32(qs_vTLoc, qs_sTmp0, qs_vStR)
	a.VAddNcU32(qs_vTGlob, qs_sM0, qs_vTLoc)
	a.VMadU32U24Lit(qs_vRowOffB, rdna4.VReg(qs_vTLoc), qsEpStrideB, rdna4.VReg(qs_vStCU32B))
	a.DSLoadB128(qs_vW0, qs_vRowOffB, qsLdsK)
	a.SWaitDSCnt(0)

	a.VMovB32(qs_vGMVal, rdna4.SImm(0))
	for wi := range uint32(4) {
		a.VCvtF32F16E64(qs_vT0, rdna4.VReg(qs_vW0+wi), false)
		a.VCvtF32F16E64(qs_vT1, rdna4.VReg(qs_vW0+wi), true)
		a.VMaxNumF32(qs_vT0, rdna4.VReg(qs_vT0), qs_vT1)
		a.VMaxNumF32(qs_vGMVal, rdna4.VReg(qs_vGMVal), qs_vT0)
	}

	a.VMovB32(qs_vSGMax, rdna4.VReg(qs_vGMVal))
	emitQSHalfWaveMax(a, qs_vSGMax, qs_vT0)

	a.VMovB32DPP(qs_vT0, qs_vGMVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VCvtF16F32E64(qs_vT1, rdna4.VReg(qs_vGMVal))
	a.VCvtF16F32E64(qs_vT2, rdna4.VReg(qs_vT0))
	a.VPackB32F16(qs_vGMV4+0, rdna4.VReg(qs_vT1), rdna4.VReg(qs_vT2))
	a.VMovB32DPP(qs_vGMV4+1, qs_vGMV4+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(qs_vGMV4+2, qs_vGMV4+0, qs_sPermX4Lo, qs_sPermX4Hi)
	a.VPermLane16B32(qs_vGMV4+3, qs_vGMV4+1, qs_sPermX4Lo, qs_sPermX4Hi)

	a.SMovB32(qs_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qs_sT, qs_vTGlob)
	a.SAndSaveExecB32(qs_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("f_ep_skip")

	a.VCmpGtU32(qs_sNGroups, qs_vGGlob)
	a.SAndSaveExecB32(qs_sSaveExec2, rdna4.RegVccLo)
	a.VCmpLtF32(rdna4.SImm(0), qs_vGMVal)
	a.SAndSaveExecB32(qs_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("f_sc_skip")
	a.VMulLoU32(qs_vT0, rdna4.VReg(qs_vTGlob), qs_sScRowStrideB)
	a.VLshlAddU32(qs_vT0, rdna4.VReg(qs_vGGlob), rdna4.SImm(4), rdna4.VReg(qs_vT0))
	a.GlobalStoreB128NT(qs_vT0, qs_vW0, qs_sScV4Lo, 0)
	a.Label("f_sc_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec2)

	a.SAndSaveExecB32(qs_sSaveExec2, qs_sGMLeaderMask)
	a.SCBranchExecZ("f_gm_skip")
	a.VMulLoU32(qs_vT0, rdna4.VReg(qs_vTGlob), qs_sGMRowStrideB)
	a.VLshrrevB32(qs_vT1, rdna4.SImm(3), qs_vStC16)
	a.VLshlAddU32(qs_vT1, rdna4.VReg(qs_vT1), rdna4.SImm(4), qs_sGMV4BaseB)
	a.VAddNcU32(qs_vT0, rdna4.VReg(qs_vT0), qs_vT1)
	a.GlobalStoreB128NT(qs_vT0, qs_vGMV4, qs_sGMLo, 0)
	a.Label("f_gm_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec2)

	a.SAndSaveExecB32(qs_sSaveExec2, qs_sSGLeaderMask)
	a.SCBranchExecZ("f_sg_skip")
	a.VMulLoU32(qs_vT0, rdna4.VReg(qs_vTGlob), qs_sSGRowStrideB)
	a.VAddNcU32(qs_vT0, qs_sSGByteOff, qs_vT0)
	a.GlobalStoreB32NT(qs_vT0, qs_vSGMax, qs_sSGLo, 0)
	a.Label("f_sg_skip")
	a.Label("f_ep_skip")
	a.SMovB32(rdna4.RegExecLo, qs_sSaveExec)
}

func qsaScorerKernargFields(mode int) []rdna4.KernargField {
	if mode == 0 {
		return []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		}
	}
	kFields := []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1},
		{Offset: 0x08, Size: 8, Kind: 1},
		{Offset: 0x10, Size: 8, Kind: 1},
		{Offset: 0x18, Size: 8, Kind: 1},
		{Offset: 0x30, Size: 4, Kind: 2},
		{Offset: 0x34, Size: 4, Kind: 2},
		{Offset: 0x38, Size: 4, Kind: 2},
		{Offset: 0x3C, Size: 4, Kind: 2},
		{Offset: 0x68, Size: 8, Kind: 1},
	}
	if mode == 2 {
		kFields = append(kFields,
			rdna4.KernargField{Offset: 0x70, Size: 8, Kind: 1},
			rdna4.KernargField{Offset: 0x78, Size: 4, Kind: 2},
			rdna4.KernargField{Offset: 0x7C, Size: 4, Kind: 2},
		)
	}
	return kFields
}

// BuildQSAScorerS8RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8 WMMA QSA Indexer Block Scorer for all 3 modes (Coarse, Fine, Indirect).
func BuildQSAScorerS8RawSpec(mode int) rdna4.KernelSpec {
	name := "qsa_coarse_scorer_s8"
	kernargSize := uint32(64)
	switch mode {
	case QSAScorerModeFine:
		name = "qsa_block_scorer_s8_coop_v4"
		kernargSize = 128
	case QSAScorerModeIndirect:
		name = "qsa_block_scorer_s8_indirect_v4"
		kernargSize = 128
	}
	ldsBytes := uint32(28416)
	if mode == QSAScorerModeIndirect {
		ldsBytes = 28928
	}

	a := rdna4.NewAsm()
	emitQSPrologueAndKernargs(a, mode)
	emitQSIndirectCandAndLoadK(a, mode)
	emitQSHeadSetupAndLoop(a)
	emitQSEpiStage1(a, mode)

	a.SAddCoU32(qs_sNGroups, qs_sNBlocksEff, rdna4.SImm(7))
	a.SLshrB32(qs_sNGroups, qs_sNGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(qs_sNSuperGroups, qs_sNBlocksEff, 127)
	a.SLshrB32(qs_sNSuperGroups, qs_sNSuperGroups, rdna4.SImm(7))
	a.SLshlB32(qs_sNGMV4Stride, qs_sNSuperGroups, rdna4.SImm(1))
	a.SLshlB32(qs_sScRowStrideB, qs_sNGroups, rdna4.SImm(4))
	a.SLshlB32(qs_sGMRowStrideB, qs_sNGMV4Stride, rdna4.SImm(4))
	a.SLshlB32(qs_sSGRowStrideB, qs_sNSuperGroups, rdna4.SImm(2))
	a.SLshlB32(qs_sGGlobBase, qs_sWgB, rdna4.SImm(4))
	a.SLshlB32(qs_sGMV4BaseB, qs_sWgB, rdna4.SImm(5))
	a.SLshlB32(qs_sSGByteOff, qs_sWgB, rdna4.SImm(2))

	a.VMovB32(qs_vZero, rdna4.SImm(0))
	a.VLshrrevB32(qs_vStR, rdna4.SImm(4), qs_vLid)
	a.VAndB32(qs_vStC16, rdna4.SImm(15), qs_vLid)
	a.VLshlrevB32(qs_vStCU32B, rdna4.SImm(4), qs_vStC16)
	a.VAddNcU32(qs_vGGlob, qs_sGGlobBase, qs_vStC16)

	a.SMovB32(qs_sPass, rdna4.SImm(0))
	a.Label("ep2_loop")
	if mode == QSAScorerModeCoarse {
		emitQSEpiStage2Coarse(a)
	} else {
		emitQSEpiStage2Fine(a)
	}
	a.SAddCoU32(qs_sPass, qs_sPass, rdna4.SImm(1))
	a.SCmpLtU32(qs_sPass, qs_sNPasses)
	a.SCBranchSCC1("ep2_loop")

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAScorerS8RawSpec(%d): %v", mode, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		Code:          code,
		VGPRCount:     112,
		SGPRCount:     80,
		LDSBytes:      ldsBytes,
		MaxWGSize:     256,
		EnableWGIdY:   true,
		KernargSize:   kernargSize,
		WGPModeZero:   true,
		KernargFields: qsaScorerKernargFields(mode),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
