package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	qctLdsHist   uint16 = 0    // 2048 * 4 = 8192 B
	qctLdsCtrl   uint16 = 8192 // 32 * 4 = 128 B
	qctLdsMaxRed uint16 = 8320 // 8 * 4 = 32 B
	qctLdsBytes  uint32 = 8352

	// Hardware IDs & kernarg
	qct_sTI        = 2
	qct_sScLo      = 4
	qct_sSgLo      = 6
	qct_sCandLo    = 8
	qct_sBasePos   = 10
	qct_sT         = 11
	qct_sNTiles    = 12
	qct_sNBlocks   = 13
	qct_sCandCount = 14

	// Computed scalars (all 64-bit pairs strictly EVEN!)
	qct_sSubID        = 16
	qct_sNValid       = 17
	qct_sNGroups      = 18
	qct_sNSuperGroups = 19
	qct_sNValidGroups = 20
	qct_sNValidSG     = 21
	qct_sScRowLo      = 22
	qct_sSgRowLo      = 24
	qct_sCandRowLo    = 26
	qct_sBktScale     = 28
	qct_sThreshBkt    = 29
	qct_sEqLimit      = 30
	qct_sSurvOv       = 31
	qct_sNSurv        = 32
	qct_sLoopI        = 33
	qct_sSaveExec     = 34
	qct_sSaveExec2    = 35
	qct_sSaveExec3    = 36
	qct_sTmp0         = 37
	qct_sTmp1         = 38
	qct_sTmp2         = 39
	qct_sTmp3         = 40
	qct_sPermX4Lo     = 41
	qct_sPermX4Hi     = 42
	qct_sPermX8Lo     = 43
	qct_sPermX8Hi     = 44
	qct_sHi16Mask     = 45
	qct_sLo16Sum      = 46
	qct_sWaveTot      = 47
	qct_sFPinThresh   = 48
	qct_sF510         = 49
	qct_sFTiny        = 50
	qct_sMaxU32       = 51
	qct_sSaveExec4    = 52
	qct_sTotAll       = 53

	// VGPR layout (48 VGPRs)
	qct_vLid       = 0
	qct_vLane      = 1
	qct_vSgInChunk = 2
	qct_vInSG      = 3
	qct_vHistBank  = 4
	qct_vZero      = 5
	qct_vOne       = 6
	qct_vSubID     = 7
	qct_vW0        = 8
	qct_vW1        = 9
	qct_vW2        = 10
	qct_vW3        = 11
	qct_vF0        = 12
	qct_vF1        = 13
	qct_vF2        = 14
	qct_vF3        = 15
	qct_vF4        = 16
	qct_vF5        = 17
	qct_vF6        = 18
	qct_vF7        = 19
	qct_vBkt0      = 20
	qct_vPinCnt    = 28
	qct_vMaxPart   = 29
	qct_vSG        = 30
	qct_vG         = 31
	qct_vBStart    = 32
	qct_vSGVal     = 33
	qct_vGtMask    = 34
	qct_vGtCnt     = 35
	qct_vEqMask    = 36
	qct_vEqCnt     = 37
	qct_vSlotPos   = 38
	qct_vEqTake    = 39
	qct_vTmp0      = 40
	qct_vTmp1      = 41
	qct_vTmp2      = 42
	qct_vTmp3      = 43
	qct_vInc       = 44
	qct_vExcl      = 45
	qct_vOutBase   = 46
	qct_vEqBase    = 47
)

type qctBuilder struct {
	a          *rdna4.Asm
	lblCounter int
}

func (q *qctBuilder) uniq(prefix string) string {
	q.lblCounter++
	return fmt.Sprintf("%s_%d", prefix, q.lblCounter)
}

func (q *qctBuilder) emitRowBase64(sDstLo, sBaseLo, sRowIdx, sRowStride, elemShift uint32) {
	a := q.a
	a.SMulI32(qct_sTmp0, sRowIdx, sRowStride)
	a.SMulHiU32(qct_sTmp1, sRowIdx, sRowStride)
	if elemShift > 0 {
		a.SLshrB32(qct_sTmp2, qct_sTmp0, rdna4.SImm(32-elemShift))
		a.SLshlB32(qct_sTmp1, qct_sTmp1, rdna4.SImm(elemShift))
		a.SOrB32(qct_sTmp1, qct_sTmp1, qct_sTmp2)
		a.SLshlB32(qct_sTmp0, qct_sTmp0, rdna4.SImm(elemShift))
	}
	a.SAddCoU32(sDstLo, sBaseLo, qct_sTmp0)
	a.SAddCoCiU32(sDstLo+1, sBaseLo+1, qct_sTmp1)
}

func (q *qctBuilder) emitUnpackAndScoreToBkt8() {
	a := q.a
	for wi := range uint32(4) {
		a.VCvtF32F16E64(qct_vF0+wi*2, rdna4.VReg(qct_vW0+wi), false)
		a.VCvtF32F16E64(qct_vF0+wi*2+1, rdna4.VReg(qct_vW0+wi), true)
	}
	for k := uint32(0); k < 8; k += 2 {
		a.VDualMaxNumF32(qct_vBkt0+k, rdna4.SImm(0), qct_vF0+k, qct_vBkt0+k+1, rdna4.SImm(0), qct_vF0+k+1)
	}
	for k := uint32(0); k < 8; k += 2 {
		a.VDualMulF32(qct_vBkt0+k, qct_sBktScale, qct_vBkt0+k, qct_vBkt0+k+1, qct_sBktScale, qct_vBkt0+k+1)
	}
	for k := uint32(0); k < 8; k += 2 {
		a.VDualMinNumF32(qct_vBkt0+k, qct_sF510, qct_vBkt0+k, qct_vBkt0+k+1, qct_sF510, qct_vBkt0+k+1)
	}
	for k := range uint32(8) {
		a.VCvtU32F32(qct_vBkt0+k, rdna4.VReg(qct_vBkt0+k))
	}
	a.SMovB32Lit(qct_sTmp0, 511)
	for k := range uint32(8) {
		a.VCmpLeF32(qct_sFPinThresh, qct_vF0+k)
		a.VCndMaskB32E64(qct_vBkt0+k, rdna4.VReg(qct_vBkt0+k), qct_sTmp0, rdna4.RegVccLo)
	}
}

func (q *qctBuilder) emitScoreToBkt1(vDstBkt, vSrcF32 uint32) {
	a := q.a
	a.VMaxNumF32(qct_vTmp0, rdna4.SImm(0), vSrcF32)
	a.VMulF32(qct_vTmp0, qct_sBktScale, qct_vTmp0)
	a.VMed3NumF32(qct_vTmp0, rdna4.VReg(qct_vTmp0), rdna4.SImm(0), qct_sF510)
	a.VCvtU32F32(vDstBkt, rdna4.VReg(qct_vTmp0))
	a.SMovB32Lit(qct_sTmp0, 511)
	a.VCmpLeF32(qct_sFPinThresh, vSrcF32)
	a.VCndMaskB32E64(vDstBkt, rdna4.VReg(vDstBkt), qct_sTmp0, rdna4.RegVccLo)
}

func (q *qctBuilder) emitPrologueAndShortPath() {
	a := q.a
	a.VMovB32(qct_vLid, rdna4.VReg(0))
	a.SMovB32(qct_sTI, rdna4.RegTTmp9)

	a.SLoadB256(qct_sScLo, 0, 0x00)
	a.SLoadB128(qct_sNTiles, 0, 0x20)
	a.SWaitKMCnt(0)

	a.SCmpLtU32(qct_sTI, qct_sNTiles)
	a.SCBranchSCC0("done")

	a.VAndB32(qct_vLane, rdna4.SImm(31), qct_vLid)
	a.VLshrrevB32(qct_vSubID, rdna4.SImm(5), qct_vLid)
	a.VReadFirstLaneB32(qct_sSubID, qct_vSubID)
	a.VLshrrevB32(qct_vSgInChunk, rdna4.SImm(4), qct_vLid)
	a.VAndB32(qct_vInSG, rdna4.SImm(15), qct_vLid)
	a.VAndB32(qct_vHistBank, rdna4.SImm(3), qct_vLid)
	a.VMovB32(qct_vZero, rdna4.SImm(0))
	a.VMovB32(qct_vOne, rdna4.SImm(1))

	a.SMovB32Lit(qct_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(qct_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(qct_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(qct_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(qct_sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(qct_sFPinThresh, math.Float32bits(65000.0))
	a.SMovB32Lit(qct_sF510, math.Float32bits(510.0))
	a.SMovB32Lit(qct_sFTiny, math.Float32bits(1e-30))
	a.SMovB32Lit(qct_sMaxU32, 0xFFFFFFFF)

	a.SAddCoU32(qct_sTmp0, qct_sTI, rdna4.SImm(1))
	a.SLshlB32(qct_sTmp0, qct_sTmp0, rdna4.SImm(6))
	a.SMinU32(qct_sTmp0, qct_sTmp0, qct_sT)
	a.SAddCoU32(qct_sTmp0, qct_sBasePos, qct_sTmp0)
	a.SLshrB32(qct_sTmp0, qct_sTmp0, rdna4.SImm(2))
	a.SMinU32(qct_sNValid, qct_sTmp0, qct_sNBlocks)

	q.emitRowBase64(qct_sCandRowLo, qct_sCandLo, qct_sTI, qct_sCandCount, 2)

	a.SCmpGtU32(qct_sNValid, qct_sCandCount)
	a.SCBranchSCC1("main_path")
	a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	a.Label("short_loop")
	a.VAddNcU32(qct_vTmp0, qct_sLoopI, qct_vLid)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qct_sCandCount, qct_vTmp0)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("short_skip")
	a.VCmpGtU32(qct_sNValid, qct_vTmp0)
	a.VCndMaskB32E64(qct_vTmp1, qct_sMaxU32, rdna4.VReg(qct_vTmp0), rdna4.RegVccLo)
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vTmp0)
	a.GlobalStoreB32NT(qct_vTmp0, qct_vTmp1, qct_sCandRowLo, 0)
	a.Label("short_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SAddCoU32Lit(qct_sLoopI, qct_sLoopI, 256)
	a.SCmpLtU32(qct_sLoopI, qct_sCandCount)
	a.SCBranchSCC1("short_loop")
	a.SBranch("done")
}

func (q *qctBuilder) emitMaxScore() {
	a := q.a
	a.Label("main_path")
	a.SAddCoU32(qct_sNGroups, qct_sNBlocks, rdna4.SImm(7))
	a.SLshrB32(qct_sNGroups, qct_sNGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(qct_sNSuperGroups, qct_sNBlocks, 127)
	a.SLshrB32(qct_sNSuperGroups, qct_sNSuperGroups, rdna4.SImm(7))
	a.SAddCoU32(qct_sNValidGroups, qct_sNValid, rdna4.SImm(7))
	a.SLshrB32(qct_sNValidGroups, qct_sNValidGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(qct_sNValidSG, qct_sNValid, 127)
	a.SLshrB32(qct_sNValidSG, qct_sNValidSG, rdna4.SImm(7))

	q.emitRowBase64(qct_sScRowLo, qct_sScLo, qct_sTI, qct_sNGroups, 4)
	q.emitRowBase64(qct_sSgRowLo, qct_sSgLo, qct_sTI, qct_sNSuperGroups, 2)

	for i := range uint32(4) {
		a.VMovB32(qct_vW0+i, rdna4.SImm(0))
	}
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(4), qct_vLid)
	a.SClause(1)
	a.DSStoreB128(qct_vTmp0, qct_vW0, qctLdsHist)
	a.DSStoreB128(qct_vTmp0, qct_vW0, qctLdsHist+4096)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(32), qct_vLid)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("zero_ctrl_skip")
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vLid)
	a.DSStoreB32(qct_vTmp0, qct_vZero, qctLdsCtrl)
	a.Label("zero_ctrl_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)

	a.VMovB32(qct_vMaxPart, rdna4.SImm(0))
	a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	a.Label("max_loop")
	a.VAddNcU32(qct_vSG, qct_sLoopI, qct_vLid)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qct_sNValidSG, qct_vSG)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("max_skip")
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSG)
	a.GlobalLoadB32(qct_vSGVal, qct_vTmp0, qct_sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VCmpGtF32(qct_sFPinThresh, qct_vSGVal)
	a.VCndMaskB32E64(qct_vTmp0, rdna4.SImm(0), rdna4.VReg(qct_vSGVal), rdna4.RegVccLo)
	a.VMaxNumF32(qct_vMaxPart, rdna4.VReg(qct_vMaxPart), qct_vTmp0)
	a.Label("max_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SAddCoU32Lit(qct_sLoopI, qct_sLoopI, 256)
	a.SCmpLtU32(qct_sLoopI, qct_sNValidSG)
	a.SCBranchSCC1("max_loop")

	emitWave32MaxF32(a, qct_vMaxPart, qct_vTmp0, wave32PermRegs{qct_sPermX4Lo, qct_sPermX4Hi, qct_sPermX8Lo, qct_sPermX8Hi})
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSubID)
	a.DSStoreB32(qct_vTmp0, qct_vMaxPart, qctLdsMaxRed)
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(qct_vF0+w, qct_vZero, qctLdsMaxRed+uint16(w*4))
	}
	a.SWaitDSCnt(0)
	a.VDualMaxNumF32(qct_vF0, rdna4.VReg(qct_vF0), qct_vF1, qct_vF1, rdna4.VReg(qct_vF2), qct_vF3)
	a.VDualMaxNumF32(qct_vF2, rdna4.VReg(qct_vF4), qct_vF5, qct_vF3, rdna4.VReg(qct_vF6), qct_vF7)
	a.VDualMaxNumF32(qct_vF0, rdna4.VReg(qct_vF0), qct_vF1, qct_vF1, rdna4.VReg(qct_vF2), qct_vF3)
	a.VMaxNumF32(qct_vMaxPart, rdna4.VReg(qct_vF0), qct_vF1)

	a.VRcpF32(qct_vTmp0, rdna4.VReg(qct_vMaxPart))
	a.VFmaF32Mod(qct_vTmp1, rdna4.VReg(qct_vMaxPart), rdna4.VReg(qct_vTmp0), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(qct_vTmp0, rdna4.VReg(qct_vTmp1), rdna4.VReg(qct_vTmp0), rdna4.VReg(qct_vTmp0))
	a.VMulF32(qct_vTmp2, qct_sF510, qct_vTmp0)
	a.VFmaF32Mod(qct_vTmp1, rdna4.VReg(qct_vMaxPart), rdna4.VReg(qct_vTmp2), qct_sF510, rdna4.NegSrc0)
	a.VFmaF32(qct_vTmp2, rdna4.VReg(qct_vTmp1), rdna4.VReg(qct_vTmp0), rdna4.VReg(qct_vTmp2))
	a.VCmpLtF32(qct_sFTiny, qct_vMaxPart)
	a.VCndMaskB32E64(qct_vTmp2, rdna4.SImm(0), rdna4.VReg(qct_vTmp2), rdna4.RegVccLo)
	a.VReadFirstLaneB32(qct_sBktScale, qct_vTmp2)
}

func (q *qctBuilder) emitPass1Hist() {
	a := q.a
	a.VMovB32(qct_vPinCnt, rdna4.SImm(0))
	a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	a.Label("p1_loop")
	a.VAddNcU32(qct_vSG, qct_sLoopI, qct_vSgInChunk)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qct_sNValidSG, qct_vSG)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p1_skip")
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSG)
	a.GlobalLoadB32(qct_vSGVal, qct_vTmp0, qct_sSgRowLo, 0)
	a.VLshlrevB32(qct_vG, rdna4.SImm(4), qct_vSG)
	a.VAddNcU32(qct_vG, rdna4.VReg(qct_vG), qct_vInSG)
	a.SWaitLoadCnt(0)
	a.VCmpLtF32(rdna4.SImm(0), qct_vSGVal)
	a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
	a.VCmpGtU32(qct_sNValidGroups, qct_vG)
	a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("p1_skip")

	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(4), qct_vG)
	a.GlobalLoadB128Ex(qct_vW0, qct_vTmp0, qct_sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.VLshlrevB32(qct_vBStart, rdna4.SImm(3), qct_vG)
	a.SWaitLoadCnt(0)

	q.emitUnpackAndScoreToBkt8()

	a.SMovB32Lit(qct_sTmp1, 511)
	for k := range uint32(8) {
		lblBEnd := q.uniq("p1_be")
		lblBPin := q.uniq("p1_bp")
		a.VAddNcU32(qct_vTmp0, rdna4.SImm(k), qct_vBStart)
		a.SMovB32(qct_sSaveExec2, rdna4.RegExecLo)
		a.VCmpGtU32(qct_sNValid, qct_vTmp0)
		a.SAndSaveExecB32(qct_sSaveExec2, rdna4.RegVccLo)
		a.VCmpLtU32(rdna4.SImm(0), qct_vBkt0+k)
		a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblBEnd)
		a.VCmpEqU32(qct_sTmp1, qct_vBkt0+k)
		a.SAndSaveExecB32(qct_sSaveExec3, rdna4.RegVccLo)
		a.SCBranchExecZ(lblBPin)
		a.VAddNcU32(qct_vPinCnt, rdna4.SImm(1), qct_vPinCnt)
		a.Label(lblBPin)
		a.SNotB32(qct_sTmp0, rdna4.RegVccLo)
		a.SAndB32(rdna4.RegExecLo, qct_sSaveExec3, qct_sTmp0)
		a.SCBranchExecZ(lblBEnd)
		a.VLshlrevB32(qct_vTmp1, rdna4.SImm(2), qct_vBkt0+k)
		a.VOrB32(qct_vTmp1, rdna4.VReg(qct_vTmp1), qct_vHistBank)
		a.VLshlrevB32(qct_vTmp1, rdna4.SImm(2), qct_vTmp1)
		a.DSAddU32(qct_vTmp1, qct_vOne, qctLdsHist)
		a.Label(lblBEnd)
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec2)
	}
	a.Label("p1_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SAddCoU32Lit(qct_sLoopI, qct_sLoopI, 16)
	a.SCmpLtU32(qct_sLoopI, qct_sNValidSG)
	a.SCBranchSCC1("p1_loop")

	emitWave32SumU32(a, qct_vPinCnt, qct_vTmp0, wave32PermRegs{qct_sPermX4Lo, qct_sPermX4Hi, qct_sPermX8Lo, qct_sPermX8Hi})
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VCmpLtU32(rdna4.SImm(0), qct_vPinCnt)
	a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("pin_flush_skip")
	a.DSAddU32(qct_vZero, qct_vPinCnt, qctLdsHist+uint16(511*4*4))
	a.Label("pin_flush_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(4), qct_vLid)
	a.SClause(1)
	a.DSLoadB128(qct_vW0, qct_vTmp0, qctLdsHist)
	a.DSLoadB128(qct_vF0, qct_vTmp0, qctLdsHist+uint16(256*16))
	a.SWaitDSCnt(0)
	a.VAddNcU32(qct_vTmp1, rdna4.VReg(qct_vW0), qct_vW1)
	a.VAddNcU32(qct_vTmp2, rdna4.VReg(qct_vW2), qct_vW3)
	a.VAddNcU32(qct_vTmp1, rdna4.VReg(qct_vTmp1), qct_vTmp2)
	a.VAddNcU32(qct_vTmp2, rdna4.VReg(qct_vF0), qct_vF1)
	a.VAddNcU32(qct_vTmp3, rdna4.VReg(qct_vF2), qct_vF3)
	a.VAddNcU32(qct_vTmp2, rdna4.VReg(qct_vTmp2), qct_vTmp3)
	a.SBarrier()
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vLid)
	a.SClause(1)
	a.DSStoreB32(qct_vTmp0, qct_vTmp1, qctLdsHist)
	a.DSStoreB32(qct_vTmp0, qct_vTmp2, qctLdsHist+uint16(256*4))
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (q *qctBuilder) emitFindThreshWaveTotals() {
	a := q.a
	a.SLshlB32(qct_sTmp0, qct_sSubID, rdna4.SImm(6))
	a.VAddNcU32(qct_vTmp0, qct_sTmp0, qct_vLane)
	a.SMovB32Lit(qct_sTmp0, 511)
	a.VSubNcU32(qct_vTmp1, qct_sTmp0, qct_vTmp0)
	a.VSubRevNcU32(qct_vTmp2, rdna4.SImm(32), qct_vTmp1)
	a.VMaxU32(qct_vTmp3, rdna4.SImm(0), qct_vTmp1)
	a.VLshlrevB32(qct_vTmp3, rdna4.SImm(2), qct_vTmp3)
	a.DSLoadB32(qct_vF0, qct_vTmp3, qctLdsHist)
	a.SMovB32Lit(qct_sTmp0, 479)
	a.VSubNcU32(qct_vTmp3, qct_sTmp0, qct_vTmp0)
	a.VLshlrevB32(qct_vTmp3, rdna4.SImm(2), qct_vTmp3)
	a.DSLoadB32(qct_vF1, qct_vTmp3, qctLdsHist)
	a.SWaitDSCnt(0)
	a.VCmpLtU32(rdna4.SImm(0), qct_vTmp1)
	a.VCndMaskB32E64(qct_vF0, rdna4.SImm(0), rdna4.VReg(qct_vF0), rdna4.RegVccLo)
	a.VCmpLtU32(rdna4.SImm(0), qct_vTmp2)
	a.VCndMaskB32E64(qct_vF1, rdna4.SImm(0), rdna4.VReg(qct_vF1), rdna4.RegVccLo)
	a.VAddNcU32(qct_vTmp0, rdna4.VReg(qct_vF0), qct_vF1)
	emitWave32SumU32(a, qct_vTmp0, qct_vTmp1, wave32PermRegs{qct_sPermX4Lo, qct_sPermX4Hi, qct_sPermX8Lo, qct_sPermX8Hi})
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(qct_vTmp1, rdna4.SImm(2), qct_vSubID)
	a.DSStoreB32(qct_vTmp1, qct_vTmp0, qctLdsCtrl+8*4)
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(qct_vF0+w, qct_vZero, qctLdsCtrl+uint16((8+w)*4))
	}
	a.SWaitDSCnt(0)
	a.VMovB32(qct_vTmp0, rdna4.SImm(0))
	a.VMovB32(qct_vTmp1, rdna4.SImm(0))
	a.VMovB32(qct_vTmp2, rdna4.SImm(0))
	for w := range uint32(8) {
		a.VAddNcU32(qct_vTmp1, rdna4.VReg(qct_vTmp1), qct_vF0+w)
		a.SCmpGtU32(qct_sSubID, rdna4.SImm(w))
		a.SCBranchSCC0("skip_pref_" + fmt.Sprint(w))
		a.VAddNcU32(qct_vTmp0, rdna4.VReg(qct_vTmp0), qct_vF0+w)
		a.Label("skip_pref_" + fmt.Sprint(w))
		a.SCmpEqU32(qct_sSubID, rdna4.SImm(w))
		a.SCBranchSCC0("skip_wtot_" + fmt.Sprint(w))
		a.VMovB32(qct_vTmp2, rdna4.VReg(qct_vF0+w))
		a.Label("skip_wtot_" + fmt.Sprint(w))
	}
	a.VReadFirstLaneB32(qct_sTmp0, qct_vTmp0)
	a.VReadFirstLaneB32(qct_sTmp1, qct_vTmp2)
	a.VReadFirstLaneB32(qct_sTotAll, qct_vTmp1)
}

func (q *qctBuilder) emitFindThreshWalk() {
	a := q.a
	a.SCmpLtU32(qct_sTmp0, qct_sCandCount)
	a.SCBranchSCC0("ft_not_win")
	a.SAddCoU32(qct_sTmp3, qct_sTmp0, qct_sTmp1)
	a.SCmpGeU32(qct_sTmp3, qct_sCandCount)
	a.SCBranchSCC0("ft_not_win")
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VMovB32(qct_vTmp0, qct_sTmp0)
	a.SLshlB32(qct_sTmp3, qct_sSubID, rdna4.SImm(6))
	a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	a.Label("ft_walk")
	a.SAddCoU32(qct_sTmp1, qct_sTmp3, qct_sLoopI)
	a.SMovB32Lit(qct_sTmp2, 511)
	a.SSubCoU32(qct_sTmp1, qct_sTmp2, qct_sTmp1)
	a.SCmpGtU32(qct_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0("ft_zero_cnt")
	a.SLshlB32(qct_sTmp2, qct_sTmp1, rdna4.SImm(2))
	a.VMovB32(qct_vTmp1, qct_sTmp2)
	a.DSLoadB32(qct_vTmp2, qct_vTmp1, qctLdsHist)
	a.SWaitDSCnt(0)
	a.SBranch("ft_have_cnt")
	a.Label("ft_zero_cnt")
	a.VMovB32(qct_vTmp2, rdna4.SImm(0))
	a.Label("ft_have_cnt")
	a.VAddNcU32(qct_vTmp3, rdna4.VReg(qct_vTmp0), qct_vTmp2)
	a.VCmpLeU32(qct_sCandCount, qct_vTmp3)
	a.SCBranchVccZ("ft_next")
	a.VMovB32(qct_vTmp1, qct_sTmp1)
	a.DSStoreB32(qct_vZero, qct_vTmp1, qctLdsCtrl+0*4)
	a.DSStoreB32(qct_vZero, qct_vTmp0, qctLdsCtrl+1*4)
	a.VSubNcU32(qct_vTmp2, qct_sCandCount, qct_vTmp0)
	a.DSStoreB32(qct_vZero, qct_vTmp2, qctLdsCtrl+3*4)
	a.SBranch("ft_found")
	a.Label("ft_next")
	a.VMovB32(qct_vTmp0, rdna4.VReg(qct_vTmp3))
	a.SAddCoU32(qct_sLoopI, qct_sLoopI, rdna4.SImm(1))
	a.SCmpLtU32(qct_sLoopI, rdna4.SImm(64))
	a.SCBranchSCC1("ft_walk")
	a.Label("ft_found")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.Label("ft_not_win")

	a.SCmpEqU32(qct_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("ft_after_fb")
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCmpLtU32(qct_sTotAll, qct_sCandCount)
	a.SCBranchSCC0("ft_skip_fb")
	a.DSStoreB32(qct_vZero, qct_vZero, qctLdsCtrl+0*4)
	a.VMovB32(qct_vTmp3, qct_sTotAll)
	a.DSStoreB32(qct_vZero, qct_vTmp3, qctLdsCtrl+1*4)
	a.VSubNcU32(qct_vTmp3, qct_sCandCount, qct_vTmp3)
	a.DSStoreB32(qct_vZero, qct_vTmp3, qctLdsCtrl+3*4)
	a.Label("ft_skip_fb")
	a.DSStoreB32(qct_vZero, qct_vZero, qctLdsCtrl+2*4)
	a.DSStoreB32(qct_vZero, qct_vZero, qctLdsCtrl+4*4)
	a.DSStoreB32(qct_vZero, qct_vZero, qctLdsCtrl+5*4)
	a.DSStoreB32(qct_vZero, qct_vZero, qctLdsCtrl+6*4)
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.Label("ft_after_fb")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(1)
	a.DSLoadB32(qct_vTmp0, qct_vZero, qctLdsCtrl+0*4)
	a.DSLoadB32(qct_vTmp1, qct_vZero, qctLdsCtrl+3*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(qct_sThreshBkt, qct_vTmp0)
	a.VReadFirstLaneB32(qct_sEqLimit, qct_vTmp1)
}

func (q *qctBuilder) emitCompactSG() {
	a := q.a
	a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	a.Label("csg_loop")
	a.VAddNcU32(qct_vSG, qct_sLoopI, qct_vLid)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(qct_sNValidSG, qct_vSG)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_skip")
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSG)
	a.GlobalLoadB32(qct_vSGVal, qct_vTmp0, qct_sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	q.emitScoreToBkt1(qct_vTmp1, qct_vSGVal)
	a.VCmpLeU32(qct_sThreshBkt, qct_vTmp1)
	a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_skip")
	a.DSAddRtnU32(qct_vTmp2, qct_vZero, qct_vOne, qctLdsCtrl+5*4)
	a.SWaitDSCnt(0)
	a.SMovB32Lit(qct_sTmp0, 2048)
	a.VCmpGtU32(qct_sTmp0, qct_vTmp2)
	a.SAndSaveExecB32(qct_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_ov_chk")
	a.VLshlrevB32(qct_vTmp3, rdna4.SImm(2), qct_vTmp2)
	a.DSStoreB32(qct_vTmp3, qct_vSG, qctLdsHist)
	a.Label("csg_ov_chk")
	a.SNotB32(qct_sTmp0, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, qct_sSaveExec2, qct_sTmp0)
	a.SCBranchExecZ("csg_skip")
	a.DSStoreB32(qct_vZero, qct_vOne, qctLdsCtrl+6*4)
	a.Label("csg_skip")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.SAddCoU32Lit(qct_sLoopI, qct_sLoopI, 256)
	a.SCmpLtU32(qct_sLoopI, qct_sNValidSG)
	a.SCBranchSCC1("csg_loop")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(1)
	a.DSLoadB32(qct_vTmp0, qct_vZero, qctLdsCtrl+6*4)
	a.DSLoadB32(qct_vTmp1, qct_vZero, qctLdsCtrl+5*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(qct_sSurvOv, qct_vTmp0)
	a.VReadFirstLaneB32(qct_sNSurv, qct_vTmp1)
	a.SCmpEqU32(qct_sSurvOv, rdna4.SImm(0))
	a.SCSelectB32(qct_sNSurv, qct_sNSurv, qct_sNValidSG)
}

func (q *qctBuilder) emitPass2Eval() {
	a := q.a
	a.VMovB32(qct_vGtMask, rdna4.SImm(0))
	a.VMovB32(qct_vGtCnt, rdna4.SImm(0))
	a.VMovB32(qct_vEqMask, rdna4.SImm(0))
	a.VMovB32(qct_vEqCnt, rdna4.SImm(0))

	a.VAddNcU32(qct_vTmp0, qct_sLoopI, qct_vSgInChunk)
	a.VCmpGtU32(qct_sNSurv, qct_vTmp0)
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_eval_done")

	a.SCmpEqU32(qct_sSurvOv, rdna4.SImm(0))
	a.SCBranchSCC0("p2_sg_ov")
	a.VLshlrevB32(qct_vTmp1, rdna4.SImm(2), qct_vTmp0)
	a.DSLoadB32(qct_vSG, qct_vTmp1, qctLdsHist)
	a.SWaitDSCnt(0)
	a.SBranch("p2_sg_ready")
	a.Label("p2_sg_ov")
	a.VMovB32(qct_vSG, rdna4.VReg(qct_vTmp0))
	a.Label("p2_sg_ready")

	a.VLshlrevB32(qct_vG, rdna4.SImm(4), qct_vSG)
	a.VAddNcU32(qct_vG, rdna4.VReg(qct_vG), qct_vInSG)
	a.VLshlrevB32(qct_vBStart, rdna4.SImm(3), qct_vG)

	a.VCmpGtU32(qct_sNValidGroups, qct_vG)
	a.SAndSaveExecB32(qct_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_eval_done")
	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSG)
	a.GlobalLoadB32(qct_vSGVal, qct_vTmp0, qct_sSgRowLo, 0)
	a.SWaitLoadCnt(0)

	a.VCmpLtF32(rdna4.SImm(0), qct_vSGVal)
	a.SAndSaveExecB32(qct_sSaveExec3, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_zero_sg")

	a.VLshlrevB32(qct_vTmp0, rdna4.SImm(4), qct_vG)
	a.GlobalLoadB128Ex(qct_vW0, qct_vTmp0, qct_sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	q.emitUnpackAndScoreToBkt8()

	for k := range uint32(8) {
		a.VAddNcU32(qct_vTmp0, rdna4.SImm(k), qct_vBStart)
		a.VCmpGtU32(qct_sNValid, qct_vTmp0)
		a.SAndSaveExecB32(qct_sSaveExec4, rdna4.RegVccLo)
		a.VCmpLtU32(qct_sThreshBkt, qct_vBkt0+k)
		a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
		a.VAddNcU32(qct_vGtCnt, rdna4.SImm(1), qct_vGtCnt)
		a.VOrB32Lit(qct_vGtMask, uint32(1<<k), qct_vGtMask)
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec4)
		a.VCmpEqU32(qct_sThreshBkt, qct_vBkt0+k)
		a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
		a.VAddNcU32(qct_vEqCnt, rdna4.SImm(1), qct_vEqCnt)
		a.VOrB32Lit(qct_vEqMask, uint32(1<<k), qct_vEqMask)
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec4)
	}

	a.Label("p2_zero_sg")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec3)
	a.SCmpEqU32(qct_sThreshBkt, rdna4.SImm(0))
	a.SCBranchSCC0("p2_eval_done")
	a.VCmpLtF32(rdna4.SImm(0), qct_vSGVal)
	a.SNotB32(qct_sTmp0, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, qct_sSaveExec3, qct_sTmp0)
	a.SCBranchExecZ("p2_eval_done")
	a.VSubNcU32(qct_vTmp0, qct_sNValid, qct_vBStart)
	a.VMinU32(qct_vEqCnt, rdna4.SImm(8), qct_vTmp0)
	a.VLshlrevB32(qct_vTmp1, rdna4.VReg(qct_vEqCnt), qct_vOne)
	a.VSubRevNcU32(qct_vTmp1, rdna4.SImm(1), qct_vTmp1)
	a.SMovB32Lit(qct_sTmp0, 255)
	a.VCmpGtU32(rdna4.SImm(8), qct_vEqCnt)
	a.VCndMaskB32E64(qct_vEqMask, qct_sTmp0, rdna4.VReg(qct_vTmp1), rdna4.RegVccLo)
	a.Label("p2_eval_done")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
}

func (q *qctBuilder) emitPass2Store() {
	a := q.a
	emitWave32PrefixSumU32(a, wave32PrefixArgs{qct_vInc, qct_vExcl, qct_vEqCnt, qct_vTmp0, qct_sLo16Sum, qct_sWaveTot, qct_sHi16Mask})
	a.VMovB32(qct_vEqBase, rdna4.SImm(0))
	a.SCmpGtU32(qct_sWaveTot, rdna4.SImm(0))
	a.SCBranchSCC0("p2_no_eq_res")
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VMovB32(qct_vTmp0, qct_sWaveTot)
	a.DSAddRtnU32(qct_vEqBase, qct_vZero, qct_vTmp0, qctLdsCtrl+4*4)
	a.SWaitDSCnt(0)
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.Label("p2_no_eq_res")
	a.VReadFirstLaneB32(qct_sTmp0, qct_vEqBase)
	a.VAddNcU32(qct_vTmp0, qct_sTmp0, qct_vExcl)
	a.VSubNcU32(qct_vTmp1, qct_sEqLimit, qct_vTmp0)
	a.VCmpGtU32(qct_sEqLimit, qct_vTmp0)
	a.VCndMaskB32E64(qct_vTmp1, rdna4.SImm(0), rdna4.VReg(qct_vTmp1), rdna4.RegVccLo)
	a.VMinU32(qct_vEqTake, rdna4.VReg(qct_vEqCnt), qct_vTmp1)

	a.VAddNcU32(qct_vTmp2, rdna4.VReg(qct_vGtCnt), qct_vEqTake)
	emitWave32PrefixSumU32(a, wave32PrefixArgs{qct_vInc, qct_vExcl, qct_vTmp2, qct_vTmp0, qct_sLo16Sum, qct_sWaveTot, qct_sHi16Mask})
	a.VMovB32(qct_vOutBase, rdna4.SImm(0))
	a.SCmpGtU32(qct_sWaveTot, rdna4.SImm(0))
	a.SCBranchSCC0("p2_no_out_res")
	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), qct_vLane)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.VMovB32(qct_vTmp0, qct_sWaveTot)
	a.DSAddRtnU32(qct_vOutBase, qct_vZero, qct_vTmp0, qctLdsCtrl+2*4)
	a.SWaitDSCnt(0)
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
	a.Label("p2_no_out_res")
	a.VReadFirstLaneB32(qct_sTmp0, qct_vOutBase)
	a.VAddNcU32(qct_vSlotPos, qct_sTmp0, qct_vExcl)

	a.SMovB32(qct_sSaveExec, rdna4.RegExecLo)
	a.VCmpLtU32(rdna4.SImm(0), qct_vTmp2)
	a.SAndSaveExecB32(qct_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_store_done")

	a.VCmpLtU32(rdna4.SImm(0), qct_vGtCnt)
	a.SAndSaveExecB32(qct_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_gt_done")
	for k := range uint32(8) {
		lblGSkip := q.uniq("p2_gs")
		a.VAndB32Lit(qct_vTmp0, uint32(1<<k), qct_vGtMask)
		a.VCmpNeU32(rdna4.SImm(0), qct_vTmp0)
		a.SAndSaveExecB32(qct_sSaveExec3, rdna4.RegVccLo)
		a.SCBranchExecZ(lblGSkip)
		a.VCmpGtU32(qct_sCandCount, qct_vSlotPos)
		a.SAndSaveExecB32(qct_sSaveExec4, rdna4.RegVccLo)
		a.SCBranchExecZ(lblGSkip + "_st")
		a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSlotPos)
		a.VAddNcU32(qct_vTmp1, rdna4.SImm(k), qct_vBStart)
		a.GlobalStoreB32NT(qct_vTmp0, qct_vTmp1, qct_sCandRowLo, 0)
		a.Label(lblGSkip + "_st")
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec4)
		a.VAddNcU32(qct_vSlotPos, rdna4.SImm(1), qct_vSlotPos)
		a.Label(lblGSkip)
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec3)
	}
	a.Label("p2_gt_done")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec2)

	a.VCmpLtU32(rdna4.SImm(0), qct_vEqTake)
	a.SAndSaveExecB32(qct_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_store_done")
	a.VMovB32(qct_vEqBase, rdna4.SImm(0))
	for k := range uint32(8) {
		lblESkip := q.uniq("p2_es")
		a.VAndB32Lit(qct_vTmp0, uint32(1<<k), qct_vEqMask)
		a.VCmpNeU32(rdna4.SImm(0), qct_vTmp0)
		a.SAndSaveExecB32(qct_sSaveExec3, rdna4.RegVccLo)
		a.VCmpLtU32(rdna4.VReg(qct_vEqBase), qct_vEqTake)
		a.SAndSaveExecB32(qct_sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblESkip)
		a.VCmpGtU32(qct_sCandCount, qct_vSlotPos)
		a.SAndSaveExecB32(qct_sSaveExec4, rdna4.RegVccLo)
		a.SCBranchExecZ(lblESkip + "_st")
		a.VLshlrevB32(qct_vTmp0, rdna4.SImm(2), qct_vSlotPos)
		a.VAddNcU32(qct_vTmp1, rdna4.SImm(k), qct_vBStart)
		a.GlobalStoreB32NT(qct_vTmp0, qct_vTmp1, qct_sCandRowLo, 0)
		a.Label(lblESkip + "_st")
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec4)
		a.VAddNcU32(qct_vSlotPos, rdna4.SImm(1), qct_vSlotPos)
		a.VAddNcU32(qct_vEqBase, rdna4.SImm(1), qct_vEqBase)
		a.Label(lblESkip)
		a.SMovB32(rdna4.RegExecLo, qct_sSaveExec3)
	}
	a.Label("p2_store_done")
	a.SMovB32(rdna4.RegExecLo, qct_sSaveExec)
}

// BuildQSACoarseTopCRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSACoarseTopC (4-bank 512-bin FP16 histogram + SuperGroupMax skipping
// + zero-barrier wave-aggregated compaction).
// Grid = (NTiles, 1, 1), localX = 256. Uses QSACoarseTopCPushConst (48 bytes).
func BuildQSACoarseTopCRawSpec() rdna4.KernelSpec {
	q := &qctBuilder{a: rdna4.NewAsm()}
	q.emitPrologueAndShortPath()
	q.emitMaxScore()
	q.emitPass1Hist()
	q.emitFindThreshWaveTotals()
	q.emitFindThreshWalk()
	q.emitCompactSG()

	q.a.SCmpEqU32(qct_sNSurv, rdna4.SImm(0))
	q.a.SCBranchSCC1("done")
	q.a.SMovB32(qct_sLoopI, rdna4.SImm(0))
	q.a.Label("p2_loop")
	q.emitPass2Eval()
	q.emitPass2Store()
	q.a.SAddCoU32Lit(qct_sLoopI, qct_sLoopI, 16)
	q.a.SCmpLtU32(qct_sLoopI, qct_sNSurv)
	q.a.SCBranchSCC1("p2_loop")

	q.a.Label("done")
	q.a.SEndPgm()

	code, err := q.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSACoarseTopCRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_coarse_top_c",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   64,
		LDSBytes:    qctLdsBytes,
		MaxWGSize:   256,
		KernargSize: 48,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_coarse_top_c): %v", err))
	}
	return spec
}
