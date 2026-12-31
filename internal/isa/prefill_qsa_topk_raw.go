package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	qtkLdsHist   = 0     // 2048 * 4 = 8192 B
	qtkLdsChosen = 8192  // 512 * 4 = 2048 B
	qtkLdsSurv   = 10240 // 1024 * 4 = 4096 B
	qtkLdsCtrl   = 14336 // 20 * 4 = 80 B
	qtkLdsMaxRed = 14416 // 8 * 4 = 32 B

	// Hardware IDs & kernarg QSAScorerPushConst (128 B = 32 SGPRs, s4..s35)
	qtk_sTIdx      = 2
	qtk_sSubID     = 3
	qtk_sNeedBar   = 4 // s4..s6 free after SLoadB256(4, 0, 0x00)
	qtk_sTmp4      = 5
	qtk_sTmp5      = 6
	qtk_sScLo      = 8
	qtk_sGmLo      = 10
	qtk_sSelLo     = 12
	qtk_sWidLo     = 14
	qtk_sPCBasePos = 16
	qtk_sT         = 17
	qtk_sPCNBlocks = 18
	qtk_sResCells  = 19
	qtk_sSelStride = 20
	qtk_sTopKB     = 21
	qtk_sUsedLo    = 22
	qtk_sUsedHi    = 23
	qtk_sChosLo    = 24
	qtk_sChosHi    = 25
	qtk_sFlagsPC   = 26
	qtk_sLiveLo    = 28
	qtk_sLiveHi    = 29
	qtk_sSgLo      = 30
	qtk_sCandLo    = 32
	qtk_sCandHi    = 33
	qtk_sCandCount = 34
	qtk_sTileBase  = 35

	// Computed scalars (all 64-bit sbase pairs strictly EVEN!)
	qtk_sBasePos      = 36
	qtk_sNBlocks      = 37
	qtk_sNKV          = 38
	qtk_sNValidKV     = 39
	qtk_sNValid       = 40
	qtk_sNBlocksEff   = 41
	qtk_sNGroups      = 42
	qtk_sNSuperGroups = 43
	qtk_sNValidGroups = 44
	qtk_sNValidSG     = 45
	qtk_sNFullGroups  = 46
	qtk_sNFullSG      = 47
	qtk_sSelRowLo     = 48
	qtk_sScRowLo      = 50
	qtk_sGmRowLo      = 52
	qtk_sSgRowLo      = 54
	qtk_sChosRowLo    = 56
	qtk_sCandRowLo    = 58
	qtk_sIsRefCount   = 60
	qtk_sHasUsedBits  = 61
	qtk_sHasChosen    = 62
	qtk_sHasCand      = 63
	qtk_sBktScale     = 64
	qtk_sSgFloorBkt   = 65
	qtk_sGmFloorBkt   = 66
	qtk_sNSurv        = 67
	qtk_sOvFlag       = 68
	qtk_sThreshBkt    = 69
	qtk_sStrictCnt    = 70
	qtk_sEqLimit      = 71
	qtk_sCntEq        = 72
	qtk_sCurEq        = 73
	qtk_sStage        = 74
	qtk_sSi           = 75
	qtk_sSub          = 76
	qtk_sMaxStageEnd  = 77
	qtk_sLoopI        = 78
	qtk_sSaveExec     = 79
	qtk_sSaveExec2    = 80
	qtk_sSaveExec3    = 81
	qtk_sTmp0         = 82
	qtk_sTmp1         = 83
	qtk_sTmp2         = 84
	qtk_sTmp3         = 85
	qtk_sPermX4Lo     = 86
	qtk_sPermX4Hi     = 87
	qtk_sPermX8Lo     = 88
	qtk_sPermX8Hi     = 89
	qtk_sHi16Mask     = 90
	qtk_sF2047        = 91
	qtk_sFTiny        = 92
	qtk_sWaveTot      = 93
	qtk_sLo16Sum      = 94
	qtk_sArrOff       = 95
	qtk_sKSize        = 96
	qtk_sSubM1        = 97
	qtk_sJDist        = 98
	qtk_sMaxU32       = 99
	qtk_sSaveExec4    = 100
	qtk_sSaveExec5    = 101
	qtk_sRem          = 102
	qtk_sHasMin       = 103

	// VGPR layout (48 VGPRs)
	qtk_vLid       = 0
	qtk_vSubID     = 1
	qtk_vLane      = 2
	qtk_vSgInChunk = 3
	qtk_vInSG      = 4
	qtk_vInSGWord  = 5
	qtk_vInSGOdd   = 6
	qtk_vSmWOff    = 7
	qtk_vW0        = 8
	qtk_vW1        = 9
	qtk_vW2        = 10
	qtk_vW3        = 11
	qtk_vZ0        = 8
	qtk_vO0        = 8
	qtk_vH0        = 12
	qtk_vH1        = 13
	qtk_vH2        = 14
	qtk_vH3        = 15
	qtk_vH4        = 16
	qtk_vH5        = 17
	qtk_vH6        = 18
	qtk_vH7        = 19
	qtk_vD0        = 12
	qtk_vD2        = 14
	qtk_vD4        = 16
	qtk_vD6        = 18
	qtk_vD10       = 22
	qtk_vSG        = 20
	qtk_vG         = 21
	qtk_vBStart    = 22
	qtk_vGMVal     = 23
	qtk_vLo        = 20
	qtk_vHi        = 21
	qtk_vVLo       = 22
	qtk_vVHi       = 23
	qtk_vGMBkt     = 24
	qtk_vEqCnt     = 25
	qtk_vMaxP      = 25
	qtk_vEqMask    = 26
	qtk_vIdx       = 26
	qtk_vEqRank    = 27
	qtk_vCur       = 27
	qtk_vVal       = 28
	qtk_vBkt       = 29
	qtk_vPG        = 30
	qtk_vSIdx      = 30
	qtk_vZero      = 31
	qtk_vOne       = 32
	qtk_vCSum      = 33
	qtk_vInc       = 34
	qtk_vExcl      = 35
	qtk_vT0        = 36
	qtk_vT1        = 37
	qtk_vT2        = 38
	qtk_vT3        = 39
	qtk_vT4        = 40
	qtk_vTmpA      = 40
	qtk_vTmpB      = 41
	qtk_vTmpC      = 42
	qtk_vTmpD      = 43
	qtk_vB         = 44
	qtk_vSlot      = 45
	qtk_vWordOff   = 45
	qtk_vBitMask   = 46
	qtk_vOld       = 46
	qtk_vSct       = 47
)

type qtkBuilder struct {
	a          *rdna4.Asm
	lblCounter int
}

func (q *qtkBuilder) uniq(prefix string) string {
	q.lblCounter++
	return fmt.Sprintf("%s_%d", prefix, q.lblCounter)
}

func (q *qtkBuilder) emitRowBase64(sDstLo, sBaseLo, sRowIdx, sRowStride, elemShift uint32) {
	a := q.a
	a.SMulI32(qtk_sTmp0, sRowIdx, sRowStride)
	a.SMulHiU32(qtk_sTmp1, sRowIdx, sRowStride)
	if elemShift > 0 {
		a.SLshrB32(qtk_sTmp2, qtk_sTmp0, rdna4.SImm(32-elemShift))
		a.SLshlB32(qtk_sTmp1, qtk_sTmp1, rdna4.SImm(elemShift))
		a.SOrB32(qtk_sTmp1, qtk_sTmp1, qtk_sTmp2)
		a.SLshlB32(qtk_sTmp0, qtk_sTmp0, rdna4.SImm(elemShift))
	}
	a.SAddCoU32(sDstLo, sBaseLo, qtk_sTmp0)
	a.SAddCoCiU32(sDstLo+1, sBaseLo+1, qtk_sTmp1)
}

func (q *qtkBuilder) emitMapCell(vDst, vP uint32) {
	a := q.a
	lblSkip := q.uniq("mc_skip")
	a.VMovB32(vDst, rdna4.VReg(vP))
	a.SCmpEqU32(qtk_sResCells, rdna4.SImm(0))
	a.SCBranchSCC1(lblSkip)

	a.VMovB32(qtk_vD10, rdna4.SImm(0))
	a.VMovB32Lit(qtk_vD10+1, 0x3FF00000)
	a.VCvtF64U32(qtk_vD0, rdna4.VReg(vP))
	a.VCvtF64U32(qtk_vD2, qtk_sResCells)
	a.VRcpF64(qtk_vD4, rdna4.VReg(qtk_vD2))
	a.VFmaF64Mod(qtk_vD6, rdna4.VReg(qtk_vD2), rdna4.VReg(qtk_vD4), rdna4.VReg(qtk_vD10), rdna4.NegSrc0)
	a.VFmaF64(qtk_vD4, rdna4.VReg(qtk_vD6), rdna4.VReg(qtk_vD4), rdna4.VReg(qtk_vD4))
	a.VMulF64(qtk_vD6, rdna4.VReg(qtk_vD0), qtk_vD4)
	a.VCvtU32F64(qtk_vTmpA, rdna4.VReg(qtk_vD6))

	a.VMulLoU32(qtk_vD0, rdna4.VReg(qtk_vTmpA), qtk_sResCells)
	a.VMulHiU32(qtk_vD0+1, rdna4.VReg(qtk_vTmpA), qtk_sResCells)

	a.VCmpE64(0x4D, qtk_sTmp0, rdna4.VReg(qtk_vD0+1), rdna4.SImm(0))
	a.VCmpE64(0x4C, qtk_sTmp1, rdna4.VReg(qtk_vD0), rdna4.VReg(vP))
	a.SOrB32(qtk_sTmp0, qtk_sTmp0, qtk_sTmp1)
	a.VSubRevNcU32(qtk_vTmpB, qtk_sResCells, qtk_vD0)
	a.VCndMaskB32E64(qtk_vD0, rdna4.VReg(qtk_vD0), rdna4.VReg(qtk_vTmpB), qtk_sTmp0)

	a.VSubNcU32(qtk_vTmpC, rdna4.VReg(vP), qtk_vD0)
	a.VCmpE64(0x4E, qtk_sTmp0, rdna4.VReg(qtk_vTmpC), qtk_sResCells)
	a.VSubRevNcU32(qtk_vTmpD, qtk_sResCells, qtk_vTmpC)
	a.VCndMaskB32E64(vDst, rdna4.VReg(qtk_vTmpC), rdna4.VReg(qtk_vTmpD), qtk_sTmp0)
	a.Label(lblSkip)
}

func (q *qtkBuilder) emitScoreToBkt(vDstBkt, vSrcF32 uint32) {
	a := q.a
	a.VMaxNumF32(qtk_vSct, rdna4.SImm(0), vSrcF32)
	a.VMulF32(qtk_vSct, qtk_sBktScale, qtk_vSct)
	a.VMed3NumF32(qtk_vSct, rdna4.VReg(qtk_vSct), rdna4.SImm(0), qtk_sF2047)
	a.VCvtU32F32(vDstBkt, rdna4.VReg(qtk_vSct))
}

func (q *qtkBuilder) emitMarkPageUsed(vPage, sExecSave uint32) {
	a := q.a
	lblRC := q.uniq("mpu_rc")
	lblBits := q.uniq("mpu_bits")
	lblDone := q.uniq("mpu_done")

	a.SCmpEqU32(qtk_sIsRefCount, rdna4.SImm(0))
	a.SCBranchSCC1(lblBits)

	a.Label(lblRC)
	a.VLshlrevB32(qtk_vWordOff, rdna4.SImm(2), vPage)
	a.GlobalLoadB32(qtk_vT0, qtk_vWordOff, qtk_sChosLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(sExecSave, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(8), qtk_vT0)
	a.SAndSaveExecB32(sExecSave, rdna4.RegVccLo)
	a.SCBranchExecZ(lblDone)
	a.GlobalAtomicAddU32(qtk_vOld, qtk_vWordOff, qtk_vOne, qtk_sChosLo, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeDEV})
	a.SWaitLoadCnt(0)
	a.SCmpEqU32(qtk_sHasUsedBits, rdna4.SImm(0))
	a.SCBranchSCC1(lblDone)
	a.VCmpEqU32(rdna4.SImm(0), qtk_vOld)
	a.SAndSaveExecB32(qtk_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ(lblDone)
	a.VLshrrevB32(qtk_vWordOff, rdna4.SImm(5), vPage)
	a.VLshlrevB32(qtk_vWordOff, rdna4.SImm(2), qtk_vWordOff)
	a.VAndB32(qtk_vBitMask, rdna4.SImm(31), vPage)
	a.VLshlrevB32(qtk_vBitMask, rdna4.VReg(qtk_vBitMask), qtk_vOne)
	a.GlobalAtomicOrB32(0, qtk_vWordOff, qtk_vBitMask, qtk_sUsedLo, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: rdna4.ScopeDEV})
	a.SBranch(lblDone)

	a.Label(lblBits)
	a.SMovB32(sExecSave, rdna4.RegExecLo)
	a.SCmpEqU32(qtk_sHasUsedBits, rdna4.SImm(0))
	a.SCBranchSCC1(lblDone)
	a.VLshrrevB32(qtk_vWordOff, rdna4.SImm(5), vPage)
	a.VLshlrevB32(qtk_vWordOff, rdna4.SImm(2), qtk_vWordOff)
	a.VAndB32(qtk_vBitMask, rdna4.SImm(31), vPage)
	a.VLshlrevB32(qtk_vBitMask, rdna4.VReg(qtk_vBitMask), qtk_vOne)
	a.GlobalLoadB32(qtk_vT0, qtk_vWordOff, qtk_sUsedLo, 0)
	a.SWaitLoadCnt(0)
	a.VAndB32(qtk_vT0, rdna4.VReg(qtk_vT0), qtk_vBitMask)
	a.VCmpEqU32(rdna4.SImm(0), qtk_vT0)
	a.SAndSaveExecB32(qtk_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ(lblDone)
	a.GlobalAtomicOrB32(0, qtk_vWordOff, qtk_vBitMask, qtk_sUsedLo, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: rdna4.ScopeDEV})

	a.Label(lblDone)
	a.SMovB32(rdna4.RegExecLo, sExecSave)
}

func (q *qtkBuilder) emitZeroHist() {
	a := q.a
	for i := range uint32(4) {
		a.VMovB32(qtk_vZ0+i, rdna4.SImm(0))
	}
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(4), qtk_vLid)
	a.DSStoreB128(qtk_vT0, qtk_vZ0, qtkLdsHist)
	a.DSStoreB128(qtk_vT0, qtk_vZ0, qtkLdsHist+4096)
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (q *qtkBuilder) emitLoadGMCoalesced(vDstGM, vCurSG uint32) {
	a := q.a
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(3), vCurSG)
	a.VAddNcU32(qtk_vT0, rdna4.VReg(qtk_vT0), qtk_vInSGWord)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vT0)
	a.GlobalLoadB32(qtk_vT1, qtk_vT0, qtk_sGmRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(qtk_vT2, rdna4.VReg(qtk_vT1), false)
	a.VCvtF32F16E64(qtk_vT3, rdna4.VReg(qtk_vT1), true)
	a.VCmpE64(0x4D, qtk_sTmp0, rdna4.VReg(qtk_vInSGOdd), rdna4.SImm(0))
	a.VCndMaskB32E64(vDstGM, rdna4.VReg(qtk_vT2), rdna4.VReg(qtk_vT3), qtk_sTmp0)
}

func (q *qtkBuilder) emitCompactStoreHit(vCurSG, vCurVal, sExecFull, sMinBkt uint32, includeTail bool) {
	a := q.a
	lblNoH := q.uniq("csg_noh")
	lblO := q.uniq("csg_ov")
	lblH := q.uniq("csg_hit")
	q.emitScoreToBkt(qtk_vBkt, vCurVal)
	a.VCmpE64(0x4E, qtk_sTmp0, rdna4.VReg(qtk_vBkt), sMinBkt)
	if includeTail {
		a.VCmpE64(0x4A, qtk_sTmp2, rdna4.VReg(vCurSG), qtk_sNFullSG)
		a.SOrB32(qtk_sTmp0, qtk_sTmp0, qtk_sTmp2)
	}
	a.SAndSaveExecB32(qtk_sSaveExec2, qtk_sTmp0)
	a.SCBranchExecZ(lblNoH)
	a.DSAddRtnU32(qtk_vIdx, qtk_vZero, qtk_vOne, qtkLdsCtrl+7*4)
	a.SWaitDSCnt(0)
	a.SMovB32(qtk_sSaveExec3, rdna4.RegExecLo)
	a.VMovB32Lit(qtk_vT0, 1024)
	a.VCmpGtU32(rdna4.VReg(qtk_vT0), qtk_vIdx)
	a.SAndSaveExecB32(qtk_sSaveExec3, rdna4.RegVccLo)
	a.SCBranchExecZ(lblO)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vIdx)
	a.DSStoreB32(qtk_vT0, vCurSG, qtkLdsSurv)
	a.SBranch(lblH)
	a.Label(lblO)
	a.Label(lblH)
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec3)
	a.VMovB32Lit(qtk_vT0, 1024)
	a.VCmpLeU32(rdna4.VReg(qtk_vT0), qtk_vIdx)
	a.SAndSaveExecB32(qtk_sTmp3, rdna4.RegVccLo)
	a.SCBranchExecZ(lblNoH)
	a.DSStoreB32(qtk_vZero, qtk_vOne, qtkLdsCtrl+17*4)
	a.Label(lblNoH)
	a.SMovB32(rdna4.RegExecLo, sExecFull)
}

func (q *qtkBuilder) emitCompactSurvSG(sMinBkt uint32, includeTail bool) {
	a := q.a
	lblSkip := q.uniq("csg_skip")
	lblLoop := q.uniq("csg_loop")
	lblAfter := q.uniq("csg_after")
	lblDone := q.uniq("csg_done")
	lbl2x := q.uniq("csg_2x")
	lblTailChk := q.uniq("csg_tchk")
	lblIter := q.uniq("csg_iter")
	lblIterNext := q.uniq("csg_inext")

	a.SMovB32(qtk_sHasMin, rdna4.SImm(0))
	a.SCmpGtU32(sMinBkt, rdna4.SImm(0))
	a.SCBranchSCC0(lblSkip)
	a.SMovB32(qtk_sHasMin, rdna4.SImm(1))

	a.SCmpEqU32(qtk_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0(lblLoop)
	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qtk_vLid)
	a.SAndSaveExecB32(qtk_sSaveExec, rdna4.RegVccLo)
	a.DSStoreB32(qtk_vZero, qtk_vZero, qtkLdsCtrl+7*4)
	a.DSStoreB32(qtk_vZero, qtk_vZero, qtkLdsCtrl+17*4)
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec)
	a.SWaitDSCnt(0)

	a.Label(lblLoop)
	a.SBarrier()
	a.SMovB32(qtk_sLoopI, rdna4.SImm(0))
	a.SCmpGeU32Lit(qtk_sNValidSG, 512)
	a.SCBranchSCC0(lblTailChk)
	a.SSubCoU32Lit(qtk_sTmp4, qtk_sNValidSG, 512)
	a.Label(lbl2x)
	a.VAddNcU32(qtk_vSG, qtk_sLoopI, qtk_vLid)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vSG)
	a.SClause(1)
	a.GlobalLoadB32(qtk_vVal, qtk_vT0, qtk_sSgRowLo, 0)
	a.GlobalLoadB32(qtk_vT2, qtk_vT0, qtk_sSgRowLo, 1024)
	a.SWaitLoadCnt(0)
	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	q.emitCompactStoreHit(qtk_vSG, qtk_vVal, qtk_sSaveExec, sMinBkt, includeTail)
	a.VAddNcU32Lit(qtk_vSG, 256, qtk_vSG)
	q.emitCompactStoreHit(qtk_vSG, qtk_vT2, qtk_sSaveExec, sMinBkt, includeTail)
	a.SAddCoU32Lit(qtk_sLoopI, qtk_sLoopI, 512)
	a.SCmpLeU32(qtk_sLoopI, qtk_sTmp4)
	a.SCBranchSCC1(lbl2x)

	a.Label(lblTailChk)
	a.SCmpLtU32(qtk_sLoopI, qtk_sNValidSG)
	a.SCBranchSCC0(lblAfter)
	a.Label(lblIter)
	a.VAddNcU32(qtk_vSG, qtk_sLoopI, qtk_vLid)
	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qtk_sNValidSG, qtk_vSG)
	a.SAndSaveExecB32(qtk_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(lblIterNext)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vSG)
	a.GlobalLoadB32(qtk_vVal, qtk_vT0, qtk_sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(qtk_sSaveExec4, rdna4.RegExecLo)
	q.emitCompactStoreHit(qtk_vSG, qtk_vVal, qtk_sSaveExec4, sMinBkt, includeTail)
	a.Label(lblIterNext)
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec)
	a.SAddCoU32Lit(qtk_sLoopI, qtk_sLoopI, 256)
	a.SCmpLtU32(qtk_sLoopI, qtk_sNValidSG)
	a.SCBranchSCC1(lblIter)

	a.Label(lblAfter)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.Label(lblSkip)
	a.DSLoadB32(qtk_vT0, qtk_vZero, qtkLdsCtrl+7*4)
	a.DSLoadB32(qtk_vT1, qtk_vZero, qtkLdsCtrl+17*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(qtk_sNSurv, qtk_vT0)
	a.VReadFirstLaneB32(qtk_sOvFlag, qtk_vT1)
	a.SCmpEqU32(qtk_sHasMin, rdna4.SImm(0))
	a.SCBranchSCC1(lblDone)
	a.SCmpEqU32(qtk_sOvFlag, rdna4.SImm(0))
	a.SCBranchSCC1(lblDone)
	a.Label(lblDone)
	a.SXorB32(qtk_sTmp0, qtk_sHasMin, rdna4.SImm(1))
	a.SCmpLgU32(qtk_sOvFlag, rdna4.SImm(0))
	a.SCSelectB32(qtk_sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(qtk_sOvFlag, qtk_sTmp0, qtk_sTmp1)
	a.SCmpEqU32(qtk_sOvFlag, rdna4.SImm(0))
	a.SCSelectB32(qtk_sNSurv, qtk_sNSurv, qtk_sNValidSG)
}

func (q *qtkBuilder) emitFindThresh(floorCtrlSlot uint32) {
	a := q.a
	a.VMovB32Lit(qtk_vT1, 2040)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(3), qtk_vLid)
	a.VSubNcU32(qtk_vT0, rdna4.VReg(qtk_vT1), qtk_vT0)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vT0)
	a.SClause(1)
	a.DSLoadB128(qtk_vH0, qtk_vT0, qtkLdsHist)
	a.DSLoadB128(qtk_vH4, qtk_vT0, qtkLdsHist+16)
	a.SWaitDSCnt(0)

	a.VAddNcU32(qtk_vT0, rdna4.VReg(qtk_vH0), qtk_vH1)
	a.VAddNcU32(qtk_vT1, rdna4.VReg(qtk_vH2), qtk_vH3)
	a.VAddNcU32(qtk_vT2, rdna4.VReg(qtk_vH4), qtk_vH5)
	a.VAddNcU32(qtk_vT3, rdna4.VReg(qtk_vH6), qtk_vH7)
	a.VAddNcU32(qtk_vT0, rdna4.VReg(qtk_vT0), qtk_vT1)
	a.VAddNcU32(qtk_vT2, rdna4.VReg(qtk_vT2), qtk_vT3)
	a.VAddNcU32(qtk_vCSum, rdna4.VReg(qtk_vT0), qtk_vT2)

	emitWave32PrefixSumU32(a, wave32PrefixArgs{qtk_vInc, qtk_vExcl, qtk_vCSum, qtk_vT0, qtk_sLo16Sum, qtk_sWaveTot, qtk_sHi16Mask})

	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qtk_vLane)
	a.SAndSaveExecB32(qtk_sSaveExec, rdna4.RegVccLo)
	a.VMovB32(qtk_vT0, qtk_sWaveTot)
	a.DSStoreB32(qtk_vSmWOff, qtk_vT0, qtkLdsCtrl+8*4)
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(qtk_vT0+w, qtk_vZero, uint16(qtkLdsCtrl+(8+w)*4))
	}
	a.SWaitDSCnt(0)
	a.SMovB32(qtk_sTmp0, rdna4.SImm(0))
	a.SMovB32(qtk_sTmp1, rdna4.SImm(0))
	for w := range uint32(8) {
		a.VReadFirstLaneB32(qtk_sTmp2, qtk_vT0+w)
		a.SAddCoU32(qtk_sTmp1, qtk_sTmp1, qtk_sTmp2)
		a.SCmpLtU32(rdna4.SImm(w), qtk_sSubID)
		a.SCSelectB32(qtk_sTmp3, qtk_sTmp2, rdna4.SImm(0))
		a.SAddCoU32(qtk_sTmp0, qtk_sTmp0, qtk_sTmp3)
	}
	q.emitFindThreshScanAndFallback(floorCtrlSlot)
}

func (q *qtkBuilder) emitFindThreshScanAndFallback(floorCtrlSlot uint32) {
	a := q.a
	lblNoWin := q.uniq("ft_nowin")
	lblFound := q.uniq("ft_found")
	lblNotShort := q.uniq("ft_nshort")
	lblSkipZero := q.uniq("ft_skz")

	a.VAddNcU32(qtk_vT0, qtk_sTmp0, qtk_vExcl)
	a.VAddNcU32(qtk_vT1, rdna4.VReg(qtk_vT0), qtk_vCSum)
	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	a.VCmpE64(0x49, qtk_sTmp2, rdna4.VReg(qtk_vT0), qtk_sTopKB)
	a.VCmpE64(0x4E, qtk_sTmp3, rdna4.VReg(qtk_vT1), qtk_sTopKB)
	a.SAndB32(qtk_sTmp2, qtk_sTmp2, qtk_sTmp3)
	a.SAndSaveExecB32(qtk_sSaveExec, qtk_sTmp2)
	a.SCBranchExecZ(lblNoWin)

	a.VMovB32(qtk_vCur, rdna4.VReg(qtk_vT0))
	a.VLshlrevB32(qtk_vT2, rdna4.SImm(3), qtk_vLid)
	a.VMovB32Lit(qtk_vT3, 2047)
	a.VSubNcU32(qtk_vT2, rdna4.VReg(qtk_vT3), qtk_vT2)
	regs := [8]uint32{qtk_vH7, qtk_vH6, qtk_vH5, qtk_vH4, qtk_vH3, qtk_vH2, qtk_vH1, qtk_vH0}
	for k := range uint32(8) {
		lblNextK := q.uniq("ft_nk")
		a.VAddNcU32(qtk_vT4, rdna4.VReg(qtk_vCur), regs[k])
		a.VCmpE64(0x4E, qtk_sTmp2, rdna4.VReg(qtk_vT4), qtk_sTopKB)
		a.SAndSaveExecB32(qtk_sSaveExec2, qtk_sTmp2)
		a.SCBranchExecZ(lblNextK)
		a.VSubRevNcU32(qtk_vBkt, rdna4.SImm(k), qtk_vT2)
		if floorCtrlSlot != 0 {
			a.DSStoreB32(qtk_vZero, qtk_vBkt, uint16(qtkLdsCtrl+floorCtrlSlot*4))
		} else {
			a.DSStoreB32(qtk_vZero, qtk_vBkt, qtkLdsCtrl+0*4)
			a.DSStoreB32(qtk_vZero, qtk_vCur, qtkLdsCtrl+1*4)
			a.VSubNcU32(qtk_vT3, qtk_sTopKB, qtk_vCur)
			a.DSStoreB32(qtk_vZero, qtk_vT3, qtkLdsCtrl+3*4)
			a.DSStoreB32(qtk_vZero, regs[k], qtkLdsCtrl+16*4)
		}
		a.SBranch(lblFound)
		a.Label(lblNextK)
		a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec2)
		a.VMovB32(qtk_vCur, rdna4.VReg(qtk_vT4))
	}
	a.Label(lblFound)
	a.Label(lblNoWin)
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec)

	a.SCmpEqU32(qtk_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0(lblSkipZero)
	a.SMovB32(qtk_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qtk_vLid)
	a.SAndSaveExecB32(qtk_sSaveExec, rdna4.RegVccLo)
	a.SCmpLtU32(qtk_sTmp1, qtk_sTopKB)
	a.SCBranchSCC0(lblNotShort)
	if floorCtrlSlot != 0 {
		a.DSStoreB32(qtk_vZero, qtk_vZero, uint16(qtkLdsCtrl+floorCtrlSlot*4))
	} else {
		a.VMovB32(qtk_vT0, qtk_sTmp1)
		a.VSubNcU32(qtk_vT1, qtk_sTopKB, qtk_vT0)
		a.VMovB32(qtk_vT2, qtk_sMaxU32)
		a.DSStoreB32(qtk_vZero, qtk_vZero, qtkLdsCtrl+0*4)
		a.DSStoreB32(qtk_vZero, qtk_vT0, qtkLdsCtrl+1*4)
		a.DSStoreB32(qtk_vZero, qtk_vT1, qtkLdsCtrl+3*4)
		a.DSStoreB32(qtk_vZero, qtk_vT2, qtkLdsCtrl+16*4)
	}
	a.Label(lblNotShort)
	if floorCtrlSlot == 0 {
		a.DSStoreB32(qtk_vZero, qtk_vZero, qtkLdsCtrl+2*4)
		a.DSStoreB32(qtk_vZero, qtk_vZero, qtkLdsCtrl+4*4)
	}
	a.SMovB32(rdna4.RegExecLo, qtk_sSaveExec)
	a.Label(lblSkipZero)
	a.SWaitDSCnt(0)
	a.SBarrier()
	if floorCtrlSlot != 0 {
		q.emitZeroHist()
	}
}

func (q *qtkBuilder) emitBitonicSort() {
	a := q.a
	lblStage := q.uniq("bs_stg")
	lblSub := q.uniq("bs_sub")
	lblNoBar := q.uniq("bs_nb")
	lblDone := q.uniq("bs_done")
	lblNextSub := q.uniq("bs_ns")
	lblNoEndBar := q.uniq("bs_neb")

	a.SMovB32(qtk_sStage, rdna4.SImm(1))
	a.SCmpLtU32(qtk_sStage, qtk_sMaxStageEnd)
	a.SCBranchSCC0(lblDone)

	a.Label(lblStage)
	a.SLshlB32(qtk_sKSize, rdna4.SImm(1), qtk_sStage)
	a.SMovB32(qtk_sSi, rdna4.SImm(0))
	a.Label(lblSub)
	a.SSubCoU32(qtk_sSub, qtk_sStage, qtk_sSi)
	a.SSubCoU32(qtk_sSubM1, qtk_sSub, rdna4.SImm(1))
	a.SLshlB32(qtk_sJDist, rdna4.SImm(1), qtk_sSubM1)

	a.SSubCoU32(qtk_sTmp0, qtk_sJDist, rdna4.SImm(1))
	a.VLshrrevB32(qtk_vLo, qtk_sSubM1, qtk_vLid)
	a.VLshlrevB32(qtk_vLo, qtk_sSub, qtk_vLo)
	a.VAndB32(qtk_vT0, qtk_sTmp0, qtk_vLid)
	a.VOrB32(qtk_vLo, rdna4.VReg(qtk_vLo), qtk_vT0)
	a.VAddNcU32(qtk_vHi, qtk_sJDist, qtk_vLo)

	a.VAndB32(qtk_vT0, qtk_sKSize, qtk_vLo)
	a.VCmpE64(0x4A, qtk_sTmp1, rdna4.VReg(qtk_vT0), rdna4.SImm(0))

	a.VLshlrevB32(qtk_vT2, rdna4.SImm(2), qtk_vLo)
	a.VAddNcU32(qtk_vT2, qtk_sArrOff, qtk_vT2)
	a.VLshlrevB32(qtk_vT3, rdna4.SImm(2), qtk_vHi)
	a.VAddNcU32(qtk_vT3, qtk_sArrOff, qtk_vT3)
	a.SClause(1)
	a.DSLoadB32(qtk_vVLo, qtk_vT2, 0)
	a.DSLoadB32(qtk_vVHi, qtk_vT3, 0)
	a.SWaitDSCnt(0)

	a.VCmpE64(0x4C, qtk_sTmp2, rdna4.VReg(qtk_vVLo), rdna4.VReg(qtk_vVHi))
	a.VCmpE64(0x49, qtk_sTmp3, rdna4.VReg(qtk_vVLo), rdna4.VReg(qtk_vVHi))
	a.SAndB32(qtk_sTmp2, qtk_sTmp2, qtk_sTmp1)
	a.SNotB32(qtk_sTmp1, qtk_sTmp1)
	a.SAndB32(qtk_sTmp3, qtk_sTmp3, qtk_sTmp1)
	a.SOrB32(qtk_sTmp2, qtk_sTmp2, qtk_sTmp3)

	a.VCndMaskB32E64(qtk_vT0, rdna4.VReg(qtk_vVLo), rdna4.VReg(qtk_vVHi), qtk_sTmp2)
	a.VCndMaskB32E64(qtk_vT1, rdna4.VReg(qtk_vVHi), rdna4.VReg(qtk_vVLo), qtk_sTmp2)
	a.DSStoreB32(qtk_vT2, qtk_vT0, 0)
	a.DSStoreB32(qtk_vT3, qtk_vT1, 0)
	a.SWaitDSCnt(0)

	a.SCmpGeU32(qtk_sSub, rdna4.SImm(7))
	a.SCBranchSCC0(lblNoBar)
	a.SBarrier()
	a.Label(lblNoBar)

	a.Label(lblNextSub)
	a.SAddCoU32(qtk_sSi, qtk_sSi, rdna4.SImm(1))
	a.SCmpLtU32(qtk_sSi, qtk_sStage)
	a.SCBranchSCC1(lblSub)

	a.SCmpGeU32(qtk_sStage, rdna4.SImm(6))
	a.SCBranchSCC0(lblNoEndBar)
	a.SBarrier()
	a.Label(lblNoEndBar)

	a.SAddCoU32(qtk_sStage, qtk_sStage, rdna4.SImm(1))
	a.SCmpLtU32(qtk_sStage, qtk_sMaxStageEnd)
	a.SCBranchSCC1(lblStage)

	a.SBarrier()
	a.Label(lblDone)
}

func (q *qtkBuilder) emitLoadSurvSG(lblPrefix string) {
	a := q.a
	lblSurv := q.uniq(lblPrefix + "_surv")
	lblHave := q.uniq(lblPrefix + "_have")
	a.SCmpEqU32(qtk_sOvFlag, rdna4.SImm(0))
	a.SCBranchSCC1(lblSurv)
	a.VMovB32(qtk_vSG, rdna4.VReg(qtk_vSIdx))
	a.SBranch(lblHave)
	a.Label(lblSurv)
	a.VLshlrevB32(qtk_vT0, rdna4.SImm(2), qtk_vSIdx)
	a.DSLoadB32(qtk_vSG, qtk_vT0, qtkLdsSurv)
	a.SWaitDSCnt(0)
	a.Label(lblHave)
}

func (q *qtkBuilder) emitUnroll8Scores(fn func(vBlock, vScoreBkt uint32)) {
	a := q.a
	a.VLshlrevB32(qtk_vBStart, rdna4.SImm(3), qtk_vG)
	a.VCmpE64(0x49, qtk_sTmp4, rdna4.VReg(qtk_vG), qtk_sNFullGroups)
	a.SNotB32(qtk_sTmp5, qtk_sTmp4)
	a.SAndB32(qtk_sTmp5, qtk_sTmp5, rdna4.RegExecLo)
	for wi := range uint32(4) {
		for bp := range uint32(2) {
			bOff := wi*2 + bp
			lblNoTail := q.uniq("u8_nt")
			a.VAddNcU32(qtk_vB, rdna4.SImm(bOff), qtk_vBStart)
			a.VCvtF32F16E64(qtk_vVal, rdna4.VReg(qtk_vW0+wi), bp == 1)
			q.emitScoreToBkt(qtk_vBkt, qtk_vVal)
			a.SCmpEqU32(qtk_sTmp5, rdna4.SImm(0))
			a.SCBranchSCC1(lblNoTail)
			a.VCmpE64(0x49, qtk_sTmp0, rdna4.VReg(qtk_vB), qtk_sNValid)
			a.VCndMaskB32E64(qtk_vBkt, rdna4.SImm(0), rdna4.VReg(qtk_vBkt), qtk_sTmp0)
			a.Label(lblNoTail)
			fn(qtk_vB, qtk_vBkt)
		}
	}
}

// BuildQSATopKSelectV3RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSATopKSelectV3. Grid = (T, 1, 1), localX = 256. Uses QSAScorerPushConst (128 bytes).
func BuildQSATopKSelectV3RawSpec() rdna4.KernelSpec {
	q := &qtkBuilder{a: rdna4.NewAsm()}
	q.emitPrologueAndShortPath()
	q.emitLongSetupAndMax()
	q.emitPass0a()
	q.emitPass0b()
	q.emitPass1()
	q.emitFastEqPass2()
	q.emitFallbackPass2a()
	q.emitFallbackPass2b()
	q.emitPostPass2Expand()

	code, err := q.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSATopKSelectV3RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_topk_select_v3",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   104,
		LDSBytes:    14464,
		MaxWGSize:   256,
		KernargSize: 128,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 4, Kind: 2},
			{Offset: 0x5C, Size: 4, Kind: 2},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 8, Kind: 1},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_topk_select_v3): %v", err))
	}
	return spec
}
