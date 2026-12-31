package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

func (b *qv5Builder) emitPreloadB0() {
	a := b.a
	a.VCmpGtU32(qv5_sWidth, qv5_vTokJ)
	a.VCndMaskB32E64(qv5_vJValidMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(qv5_vW0, rdna4.VReg(qv5_vJValidMask), qv5_vTokJ)
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), qv5_vW0)
	a.GlobalLoadB32Ex(qv5_vSlotTmp, qv5_vW0, qv5_sSelTokLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	rp := qv5ResolveArgs{
		vSlot: qv5_vSlotTmp, vVp: qv5_vChCur, vStg: qv5_vSysInfoCur,
		vChOut: qv5_vChCur, vByteOffOut: qv5_vByteOffCur, vSysOut: qv5_vSysInfoCur, tag: "prol",
	}
	b.emitResolveSlotIssueP2S(rp)
	a.SWaitLoadCnt(0)
	b.emitResolveSlotFinish(rp)
	b.emitLoadKV(qv5LoadKVArgs{
		isV: false, vCh: qv5_vChCur, vByteOff: qv5_vByteOffCur, vSys: qv5_vSysInfoCur,
		vKScOut: qv5_vKScN, vVScOut: qv5_vVScN, loadSc: true, tag: "prol_k",
	})
	a.SWaitLoadCnt(0)
	for i := range uint32(16) {
		a.VAndB32(qv5_vPref+i, rdna4.VReg(qv5_vJValidMask), qv5_vPref+i)
	}
	b.emitStoreKV64()
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VAndB32(qv5_vKScN, rdna4.VReg(qv5_vJValidMask), qv5_vKScN)
	a.VAndB32(qv5_vVScN, rdna4.VReg(qv5_vJValidMask), qv5_vVScN)
	a.SClause(1)
	a.DSStoreB32(qv5_vSmKScWr, qv5_vKScN, qv5LdsKV+256)
	a.DSStoreB32(qv5_vSmKScWr, qv5_vVScN, qv5LdsKV+260)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *qv5Builder) emitMainLoop() {
	a := b.a
	a.SMovB32(qv5_sB0, rdna4.SImm(0))
	a.Label("kv_loop")

	b.emitLoopQK()
	b.emitLoopSoftmax()
	b.emitLoopPV()

	a.SCmpEqU32(qv5_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("kv_loop_done")
	a.SWaitLoadCnt(0)
	a.SAddCoU32(qv5_sTmp0, qv5_sBNext, rdna4.SImm(64))
	a.SCmpLeU32(qv5_sTmp0, qv5_sWidth)
	a.SCBranchSCC1("skip_k_mask")
	for i := range uint32(16) {
		a.VAndB32(qv5_vPref+i, rdna4.VReg(qv5_vJValidNMask), qv5_vPref+i)
	}
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VAndB32(qv5_vKScN, rdna4.VReg(qv5_vJValidNMask), qv5_vKScN)
	a.VAndB32(qv5_vVScN, rdna4.VReg(qv5_vJValidNMask), qv5_vVScN)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	a.Label("skip_k_mask")
	b.emitStoreKV64()
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.SClause(1)
	a.DSStoreB32(qv5_vSmKScWr, qv5_vKScN, qv5LdsKV+256)
	a.DSStoreB32(qv5_vSmKScWr, qv5_vVScN, qv5LdsKV+260)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	a.VMovB32(qv5_vChCur, rdna4.VReg(qv5_vChN))
	a.VMovB32(qv5_vByteOffCur, rdna4.VReg(qv5_vByteOffN))
	a.VMovB32(qv5_vJValidMask, rdna4.VReg(qv5_vJValidNMask))
	a.VMovB32(qv5_vSysInfoCur, rdna4.VReg(qv5_vSysInfoN))
	a.SMovB32(qv5_sB0, qv5_sBNext)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SBranch("kv_loop")

	a.Label("kv_loop_done")
	a.SBarrier()
}

func (b *qv5Builder) emitLoopQK() {
	a := b.a
	a.SAddCoU32(qv5_sBNext, qv5_sB0, rdna4.SImm(64))
	a.SCmpLtU32(qv5_sBNext, qv5_sWidth)
	a.SCSelectB32(qv5_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCmpEqU32(qv5_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_slot_pref")
	a.VAddNcU32(qv5_vW0, qv5_sBNext, qv5_vTokJ)
	a.VCmpGtU32(qv5_sWidth, qv5_vW0)
	a.VCndMaskB32E64(qv5_vJValidNMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(qv5_vW0, rdna4.VReg(qv5_vJValidNMask), qv5_vW0)
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), qv5_vW0)
	a.GlobalLoadB32Ex(qv5_vSlotTmp, qv5_vW0, qv5_sSelTokLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	a.Label("skip_slot_pref")

	b.emitLoadKV(qv5LoadKVArgs{
		isV: true, vCh: qv5_vChCur, vByteOff: qv5_vByteOffCur, vSys: qv5_vSysInfoCur, tag: "main_v",
	})

	a.SClause(3)
	for ks := range uint32(4) {
		a.DSLoadB64(qv5_vW0+ks*2, qv5_vSmKVRdQ, uint16(ks*16))
	}
	for e := range uint32(8) {
		a.VMovB32(qv5_vC+e, rdna4.SImm(0))
		a.VMovB32(qv5_vPV1+e, rdna4.SImm(0))
	}
	a.SWaitDSCnt(0)
	a.SClause(3)
	for ks := range uint32(4) {
		a.DSLoadB64(qv5_vW1+ks*2, qv5_vSmKVRdQ, uint16((4+ks)*16))
	}
	a.VWmmaS8(qv5_vC, qv5_vQHi+0*2, qv5_vW0+0*2, qv5_vC)
	a.VWmmaS8(qv5_vPV1, qv5_vQHi+1*2, qv5_vW0+1*2, qv5_vPV1)
	a.VWmmaS8(qv5_vC, qv5_vQHi+2*2, qv5_vW0+2*2, qv5_vC)
	a.VWmmaS8(qv5_vPV1, qv5_vQHi+3*2, qv5_vW0+3*2, qv5_vPV1)
	a.SWaitDSCnt(0)
	a.VWmmaS8(qv5_vC, qv5_vQHi+4*2, qv5_vW1+0*2, qv5_vC)
	a.VWmmaS8(qv5_vPV1, qv5_vQHi+5*2, qv5_vW1+1*2, qv5_vPV1)
	a.VWmmaS8(qv5_vC, qv5_vQHi+6*2, qv5_vW1+2*2, qv5_vC)
	a.VWmmaS8(qv5_vPV1, qv5_vQHi+7*2, qv5_vW1+3*2, qv5_vPV1)
	for e := range uint32(8) {
		a.VAddNcU32(qv5_vC+e, rdna4.VReg(qv5_vC+e), qv5_vPV1+e)
	}

	a.SClause(3)
	for e := range uint32(4) {
		a.DSAddU32(qv5_vSmLogWr, qv5_vC+e, uint16(e*256))
	}
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLo16Mask)
	a.SClause(3)
	for e := uint32(4); e < 8; e++ {
		a.DSAddU32(qv5_vSmLogWr, qv5_vC+e, uint16(e*256))
	}
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *qv5Builder) emitLoopSoftmax() {
	a := b.a
	a.SCmpEqU32(qv5_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_p2s_pref")
	a.SWaitLoadCnt(4)
	b.emitResolveSlotIssueP2S(qv5ResolveArgs{
		vSlot: qv5_vSlotTmp, vVp: qv5_vChN, vStg: qv5_vSysInfoN, tag: "nxt_p2s",
	})
	a.Label("skip_p2s_pref")

	a.SCmpLtU32(qv5_sSubID, rdna4.SImm(6))
	a.SCBranchSCC0("skip_softmax")

	b.emitSoftmaxLoadAndMax()
	b.emitSoftmaxReduceAndQuant()

	a.Label("skip_softmax")
	a.SWaitLoadCnt(0)
	a.SCmpLeU32(qv5_sBNext, qv5_sWidth)
	a.SCBranchSCC1("skip_v_mask")
	for i := range uint32(16) {
		a.VAndB32(qv5_vPref+i, rdna4.VReg(qv5_vJValidMask), qv5_vPref+i)
	}
	a.Label("skip_v_mask")
	b.emitStoreKV64()
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *qv5Builder) emitSoftmaxLoadAndMax() {
	a := b.a
	a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
	a.SLshlB32(qv5_sTmp1, qv5_sTmp0, rdna4.SImm(2))
	a.VMovB32(qv5_vW2+6, qv5_sTmp1)
	a.VAddNcU32(qv5_vW2+7, rdna4.SImm(4), qv5_vW2+6)
	a.SLshlB32(qv5_sTmp2, qv5_sTmp0, rdna4.SImm(8))
	a.VLshlAddU32(qv5_vW3+0, rdna4.VReg(qv5_vLane), rdna4.SImm(2), qv5_sTmp2)
	a.VAddNcU32Lit(qv5_vW3+1, 256, qv5_vW3+0)
	a.SMulI32Lit(qv5_sTmp1, qv5_sTmp0, qv5PStrideB)
	a.VLshrrevB32(qv5_vW3+2, rdna4.SImm(2), qv5_vLane)
	a.VLshlAddU32(qv5_vW3+2, rdna4.VReg(qv5_vW3+2), rdna4.SImm(2), qv5_sTmp1)
	a.VAddNcU32Lit(qv5_vW3+3, qv5PStrideB, qv5_vW3+2)

	a.VMulLoU32Lit(qv5_vW0+6, rdna4.VReg(qv5_vLane), qv5KvStrideB)
	a.SClause(3)
	a.DSLoadB32(qv5_vW2+0, qv5_vW0+6, qv5LdsKV+256)
	a.DSLoadB32(qv5_vW2+1, qv5_vW0+6, qv5LdsKV+260)
	a.DSLoadB32(qv5_vW2+2, qv5_vW0+6, qv5LdsKV+uint16(32*qv5KvStrideB+256))
	a.DSLoadB32(qv5_vW2+3, qv5_vW0+6, qv5LdsKV+uint16(32*qv5KvStrideB+260))
	a.SClause(9)
	a.DSLoadB32(qv5_vW0+0, qv5_vW2+6, qv5LdsSc)
	a.DSLoadB32(qv5_vW0+1, qv5_vW2+6, qv5LdsSc+16*4)
	a.DSLoadB32(qv5_vW0+2, qv5_vW2+6, qv5LdsSc+32*4)
	a.DSLoadB32(qv5_vW1+0, qv5_vW3+0, qv5LdsLog)
	a.DSLoadB32(qv5_vW1+1, qv5_vW3+0, qv5LdsLog+128)
	a.DSLoadB32(qv5_vW0+3, qv5_vW2+7, qv5LdsSc)
	a.DSLoadB32(qv5_vW0+4, qv5_vW2+7, qv5LdsSc+16*4)
	a.DSLoadB32(qv5_vW0+5, qv5_vW2+7, qv5LdsSc+32*4)
	a.DSLoadB32(qv5_vW1+2, qv5_vW3+1, qv5LdsLog)
	a.DSLoadB32(qv5_vW1+3, qv5_vW3+1, qv5LdsLog+128)

	a.VAddNcU32(qv5_vW0+6, qv5_sB0, qv5_vLane)
	a.VCmpGtU32(qv5_sWidth, qv5_vW0+6)
	a.VCndMaskB32E64(qv5_vW2+4, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAddNcU32(qv5_vW0+6, rdna4.SImm(32), qv5_vW0+6)
	a.VCmpGtU32(qv5_sWidth, qv5_vW0+6)
	a.VCndMaskB32E64(qv5_vW2+5, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VMovB32(qv5_vW4+0, rdna4.SImm(0))
	a.SWaitDSCnt(0)

	a.SClause(3)
	a.DSStoreB32(qv5_vW3+0, qv5_vW4+0, qv5LdsLog)
	a.DSStoreB32(qv5_vW3+0, qv5_vW4+0, qv5LdsLog+128)
	a.DSStoreB32(qv5_vW3+1, qv5_vW4+0, qv5LdsLog)
	a.DSStoreB32(qv5_vW3+1, qv5_vW4+0, qv5LdsLog+128)

	a.VCvtF32I32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0))
	a.VCvtF32I32(qv5_vW1+1, rdna4.VReg(qv5_vW1+1))
	a.VCvtF32I32(qv5_vW1+2, rdna4.VReg(qv5_vW1+2))
	a.VCvtF32I32(qv5_vW1+3, rdna4.VReg(qv5_vW1+3))

	a.VDualMulF32(qv5_vW1+4, rdna4.VReg(qv5_vW0+0), qv5_vW2+0, qv5_vW1+5, rdna4.VReg(qv5_vW0+0), qv5_vW2+2)
	a.VDualMulF32(qv5_vW1+6, rdna4.VReg(qv5_vW0+3), qv5_vW2+0, qv5_vW1+7, rdna4.VReg(qv5_vW0+3), qv5_vW2+2)
	a.VDualMulF32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0), qv5_vW1+4, qv5_vW1+1, rdna4.VReg(qv5_vW1+1), qv5_vW1+5)
	a.VDualMulF32(qv5_vW1+2, rdna4.VReg(qv5_vW1+2), qv5_vW1+6, qv5_vW1+3, rdna4.VReg(qv5_vW1+3), qv5_vW1+7)

	a.VCmpNeU32(rdna4.SImm(0), qv5_vW2+4)
	a.VCndMaskB32E64(qv5_vW1+0, qv5_sFNegInf, rdna4.VReg(qv5_vW1+0), rdna4.RegVccLo)
	a.VCndMaskB32E64(qv5_vW1+2, qv5_sFNegInf, rdna4.VReg(qv5_vW1+2), rdna4.RegVccLo)
	a.VCmpNeU32(rdna4.SImm(0), qv5_vW2+5)
	a.VCndMaskB32E64(qv5_vW1+1, qv5_sFNegInf, rdna4.VReg(qv5_vW1+1), rdna4.RegVccLo)
	a.VCndMaskB32E64(qv5_vW1+3, qv5_sFNegInf, rdna4.VReg(qv5_vW1+3), rdna4.RegVccLo)

	a.VDualMaxNumF32(qv5_vPV1+0, rdna4.VReg(qv5_vW1+0), qv5_vW1+1, qv5_vPV1+1, rdna4.VReg(qv5_vW1+2), qv5_vW1+3)
	a.VMaxNumF32DPP(qv5_vPV1+0, qv5_vPV1+0, qv5_vPV1+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vPV1+1, qv5_vPV1+1, qv5_vPV1+1, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vPV1+0, qv5_vPV1+0, qv5_vPV1+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(qv5_vPV1+1, qv5_vPV1+1, qv5_vPV1+1, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(qv5_vW4+0, qv5_vPV1+0, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vW4+1, qv5_vPV1+1, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VDualMaxNumF32(qv5_vPV1+0, rdna4.VReg(qv5_vPV1+0), qv5_vW4+0, qv5_vPV1+1, rdna4.VReg(qv5_vPV1+1), qv5_vW4+1)
	a.VPermLane16B32(qv5_vW4+0, qv5_vPV1+0, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vW4+1, qv5_vPV1+1, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VDualMaxNumF32(qv5_vPV1+0, rdna4.VReg(qv5_vPV1+0), qv5_vW4+0, qv5_vPV1+1, rdna4.VReg(qv5_vPV1+1), qv5_vW4+1)
	a.VPermLaneX16B32(qv5_vW4+0, qv5_vPV1+0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vW4+1, qv5_vPV1+1, rdna4.SImm(0), rdna4.SImm(0))
	a.VDualMaxNumF32(qv5_vPV1+0, rdna4.VReg(qv5_vPV1+0), qv5_vW4+0, qv5_vPV1+1, rdna4.VReg(qv5_vPV1+1), qv5_vW4+1)
	a.VDualMaxNumF32(qv5_vPV1+0, rdna4.VReg(qv5_vW0+1), qv5_vPV1+0, qv5_vPV1+1, rdna4.VReg(qv5_vW0+4), qv5_vPV1+1)
}

func (b *qv5Builder) emitSoftmaxReduceAndQuant() {
	a := b.a
	a.VDualSubF32(qv5_vPV1+2, rdna4.VReg(qv5_vW0+1), qv5_vPV1+0, qv5_vPV1+3, rdna4.VReg(qv5_vW0+4), qv5_vPV1+1)
	a.VDualSubF32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0), qv5_vPV1+0, qv5_vW1+1, rdna4.VReg(qv5_vW1+1), qv5_vPV1+0)
	a.VDualSubF32(qv5_vW1+2, rdna4.VReg(qv5_vW1+2), qv5_vPV1+1, qv5_vW1+3, rdna4.VReg(qv5_vW1+3), qv5_vPV1+1)
	a.VExpF32(qv5_vPV1+2, rdna4.VReg(qv5_vPV1+2))
	a.VExpF32(qv5_vPV1+3, rdna4.VReg(qv5_vPV1+3))
	a.VExpF32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0))
	a.VExpF32(qv5_vW1+1, rdna4.VReg(qv5_vW1+1))
	a.VExpF32(qv5_vW1+2, rdna4.VReg(qv5_vW1+2))
	a.VExpF32(qv5_vW1+3, rdna4.VReg(qv5_vW1+3))
	a.VAndB32(qv5_vW1+0, rdna4.VReg(qv5_vW2+4), qv5_vW1+0)
	a.VAndB32(qv5_vW1+1, rdna4.VReg(qv5_vW2+5), qv5_vW1+1)
	a.VAndB32(qv5_vW1+2, rdna4.VReg(qv5_vW2+4), qv5_vW1+2)
	a.VAndB32(qv5_vW1+3, rdna4.VReg(qv5_vW2+5), qv5_vW1+3)

	a.VDualAddF32(qv5_vPV1+4, rdna4.VReg(qv5_vW1+0), qv5_vW1+1, qv5_vPV1+5, rdna4.VReg(qv5_vW1+2), qv5_vW1+3)
	a.VDualMulF32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0), qv5_vW2+1, qv5_vW1+1, rdna4.VReg(qv5_vW1+1), qv5_vW2+3)
	a.VDualMulF32(qv5_vW1+2, rdna4.VReg(qv5_vW1+2), qv5_vW2+1, qv5_vW1+3, rdna4.VReg(qv5_vW1+3), qv5_vW2+3)
	a.VDualMovB32(qv5_vPV1+6, rdna4.VReg(qv5_vW1+0), qv5_vPV1+7, rdna4.VReg(qv5_vW1+1))
	a.VDualMovB32(qv5_vMA1+0, rdna4.VReg(qv5_vW1+2), qv5_vMA1+1, rdna4.VReg(qv5_vW1+3))

	a.VAddF32DPP(qv5_vPV1+4, qv5_vPV1+4, qv5_vPV1+4, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(qv5_vPV1+5, qv5_vPV1+5, qv5_vPV1+5, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vPV1+6, qv5_vPV1+6, qv5_vPV1+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vPV1+7, qv5_vPV1+7, qv5_vPV1+7, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vMA1+0, qv5_vMA1+0, qv5_vMA1+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(qv5_vMA1+1, qv5_vMA1+1, qv5_vMA1+1, rdna4.DPPQuadPerm(1, 0, 3, 2))

	a.VAddF32DPP(qv5_vPV1+4, qv5_vPV1+4, qv5_vPV1+4, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VAddF32DPP(qv5_vPV1+5, qv5_vPV1+5, qv5_vPV1+5, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(qv5_vPV1+6, qv5_vPV1+6, qv5_vPV1+6, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(qv5_vPV1+7, qv5_vPV1+7, qv5_vPV1+7, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(qv5_vMA1+0, qv5_vMA1+0, qv5_vMA1+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(qv5_vMA1+1, qv5_vMA1+1, qv5_vMA1+1, rdna4.DPPQuadPerm(2, 3, 0, 1))

	a.VPermLane16B32(qv5_vW4+0, qv5_vPV1+4, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vW4+1, qv5_vPV1+5, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vW4+2, qv5_vPV1+6, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vW4+3, qv5_vPV1+7, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vSoftTmp0, qv5_vMA1+0, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VPermLane16B32(qv5_vSoftTmp1, qv5_vMA1+1, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VDualAddF32(qv5_vPV1+4, rdna4.VReg(qv5_vPV1+4), qv5_vW4+0, qv5_vPV1+5, rdna4.VReg(qv5_vPV1+5), qv5_vW4+1)
	a.VDualMaxNumF32(qv5_vPV1+6, rdna4.VReg(qv5_vPV1+6), qv5_vW4+2, qv5_vPV1+7, rdna4.VReg(qv5_vPV1+7), qv5_vW4+3)
	a.VDualMaxNumF32(qv5_vMA1+0, rdna4.VReg(qv5_vMA1+0), qv5_vSoftTmp0, qv5_vMA1+1, rdna4.VReg(qv5_vMA1+1), qv5_vSoftTmp1)

	a.VPermLane16B32(qv5_vW4+0, qv5_vPV1+4, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vW4+1, qv5_vPV1+5, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vW4+2, qv5_vPV1+6, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vW4+3, qv5_vPV1+7, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vSoftTmp0, qv5_vMA1+0, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VPermLane16B32(qv5_vSoftTmp1, qv5_vMA1+1, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VDualAddF32(qv5_vPV1+4, rdna4.VReg(qv5_vPV1+4), qv5_vW4+0, qv5_vPV1+5, rdna4.VReg(qv5_vPV1+5), qv5_vW4+1)
	a.VDualMaxNumF32(qv5_vPV1+6, rdna4.VReg(qv5_vPV1+6), qv5_vW4+2, qv5_vPV1+7, rdna4.VReg(qv5_vPV1+7), qv5_vW4+3)
	a.VDualMaxNumF32(qv5_vMA1+0, rdna4.VReg(qv5_vMA1+0), qv5_vSoftTmp0, qv5_vMA1+1, rdna4.VReg(qv5_vMA1+1), qv5_vSoftTmp1)

	a.VPermLaneX16B32(qv5_vW4+0, qv5_vPV1+4, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vW4+1, qv5_vPV1+5, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vW4+2, qv5_vPV1+6, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vW4+3, qv5_vPV1+7, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vSoftTmp0, qv5_vMA1+0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qv5_vSoftTmp1, qv5_vMA1+1, rdna4.SImm(0), rdna4.SImm(0))
	a.VDualAddF32(qv5_vPV1+4, rdna4.VReg(qv5_vPV1+4), qv5_vW4+0, qv5_vPV1+5, rdna4.VReg(qv5_vPV1+5), qv5_vW4+1)
	a.VDualMaxNumF32(qv5_vPV1+6, rdna4.VReg(qv5_vPV1+6), qv5_vW4+2, qv5_vPV1+7, rdna4.VReg(qv5_vPV1+7), qv5_vW4+3)
	a.VDualMaxNumF32(qv5_vMA1+0, rdna4.VReg(qv5_vMA1+0), qv5_vSoftTmp0, qv5_vMA1+1, rdna4.VReg(qv5_vMA1+1), qv5_vSoftTmp1)

	a.VDualFmacF32(qv5_vPV1+4, rdna4.VReg(qv5_vW0+2), qv5_vPV1+2, qv5_vPV1+5, rdna4.VReg(qv5_vW0+5), qv5_vPV1+3)
	b.emitSoftmaxStoreAndPackP()
}

func (b *qv5Builder) emitSoftmaxStoreAndPackP() {
	a := b.a
	a.VDualMulF32(qv5_vMA1+2, qv5_sFInv255, qv5_vPV1+6, qv5_vMA1+3, qv5_sFInv255, qv5_vPV1+7)
	a.VDualMulF32(qv5_vC+0, qv5_sFInv255, qv5_vMA1+0, qv5_vC+1, qv5_sFInv255, qv5_vMA1+1)

	pvMaxRegs := [4]uint32{qv5_vPV1 + 6, qv5_vPV1 + 7, qv5_vMA1 + 0, qv5_vMA1 + 1}
	for k := range uint32(4) {
		a.VRcpF32(qv5_vC+2+k, rdna4.VReg(pvMaxRegs[k]))
	}
	for k := range uint32(4) {
		a.VFmaF32Mod(qv5_vW4+k, rdna4.VReg(pvMaxRegs[k]), rdna4.VReg(qv5_vC+2+k), rdna4.SFltPos1, rdna4.NegSrc0)
	}
	for k := range uint32(4) {
		a.VFmaF32(qv5_vC+2+k, rdna4.VReg(qv5_vW4+k), rdna4.VReg(qv5_vC+2+k), rdna4.VReg(qv5_vC+2+k))
	}
	a.VDualMulF32(qv5_vC+2, qv5_sF255, qv5_vC+2, qv5_vC+3, qv5_sF255, qv5_vC+3)
	a.VDualMulF32(qv5_vC+4, qv5_sF255, qv5_vC+4, qv5_vC+5, qv5_sF255, qv5_vC+5)
	for k := range uint32(4) {
		a.VCmpLtF32(qv5_sFTiny, pvMaxRegs[k])
		a.VCndMaskB32E64(qv5_vC+2+k, rdna4.SImm(0), rdna4.VReg(qv5_vC+2+k), rdna4.RegVccLo)
	}

	a.SAndSaveExecB32(qv5_sSaveExec, rdna4.SImm(1))
	a.SClause(9)
	a.DSStoreB32(qv5_vW2+6, qv5_vPV1+0, qv5LdsSc+16*4)
	a.DSStoreB32(qv5_vW2+6, qv5_vPV1+4, qv5LdsSc+32*4)
	a.DSStoreB32(qv5_vW2+6, qv5_vPV1+2, qv5LdsSc+48*4)
	a.DSStoreB32(qv5_vW2+6, qv5_vMA1+2, qv5LdsSc+64*4)
	a.DSStoreB32(qv5_vW2+6, qv5_vMA1+3, qv5LdsSc+80*4)
	a.DSStoreB32(qv5_vW2+7, qv5_vPV1+1, qv5LdsSc+16*4)
	a.DSStoreB32(qv5_vW2+7, qv5_vPV1+5, qv5LdsSc+32*4)
	a.DSStoreB32(qv5_vW2+7, qv5_vPV1+3, qv5LdsSc+48*4)
	a.DSStoreB32(qv5_vW2+7, qv5_vC+0, qv5LdsSc+64*4)
	a.DSStoreB32(qv5_vW2+7, qv5_vC+1, qv5LdsSc+80*4)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	a.VDualMulF32(qv5_vW4+0, rdna4.VReg(qv5_vW1+0), qv5_vC+2, qv5_vW4+1, rdna4.VReg(qv5_vW1+1), qv5_vC+3)
	a.VDualMulF32(qv5_vW4+2, rdna4.VReg(qv5_vW1+2), qv5_vC+4, qv5_vW4+3, rdna4.VReg(qv5_vW1+3), qv5_vC+5)
	for k := range uint32(4) {
		a.VRndneF32(qv5_vW4+k, rdna4.VReg(qv5_vW4+k))
	}
	a.VDualMaxNumF32(qv5_vW4+0, rdna4.SImm(0), qv5_vW4+0, qv5_vW4+1, rdna4.SImm(0), qv5_vW4+1)
	a.VDualMaxNumF32(qv5_vW4+2, rdna4.SImm(0), qv5_vW4+2, qv5_vW4+3, rdna4.SImm(0), qv5_vW4+3)
	a.VDualMinNumF32(qv5_vW4+0, qv5_sF255, qv5_vW4+0, qv5_vW4+1, qv5_sF255, qv5_vW4+1)
	a.VDualMinNumF32(qv5_vW4+2, qv5_sF255, qv5_vW4+2, qv5_vW4+3, qv5_sF255, qv5_vW4+3)
	for k := range uint32(4) {
		a.VCvtU32F32(qv5_vW4+k, rdna4.VReg(qv5_vW4+k))
	}
	for k := range uint32(4) {
		a.VAndB32Lit(qv5_vW4+k, 0xFF, qv5_vW4+k)
	}
	for k := range uint32(4) {
		a.VMovB32DPP(qv5_vW1+4+k, qv5_vW4+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for k := range uint32(4) {
		a.VLshlAddU32(qv5_vW4+k, rdna4.VReg(qv5_vW1+4+k), rdna4.SImm(8), rdna4.VReg(qv5_vW4+k))
	}
	for k := range uint32(4) {
		a.VMovB32DPP(qv5_vW1+4+k, qv5_vW4+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
	}
	for k := range uint32(4) {
		a.VLshlAddU32(qv5_vW4+k, rdna4.VReg(qv5_vW1+4+k), rdna4.SImm(16), rdna4.VReg(qv5_vW4+k))
	}
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.SClause(3)
	a.DSStoreB32(qv5_vW3+2, qv5_vW4+0, qv5LdsP)
	a.DSStoreB32(qv5_vW3+2, qv5_vW4+1, qv5LdsP+32)
	a.DSStoreB32(qv5_vW3+3, qv5_vW4+2, qv5LdsP)
	a.DSStoreB32(qv5_vW3+3, qv5_vW4+3, qv5LdsP+32)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
}

func (b *qv5Builder) emitTranspose4x4Quad(base uint32) {
	a := b.a
	for k := range uint32(4) {
		a.VMovB32DPP(qv5_vW4+k, base+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for k := range uint32(4) {
		a.VPermB32(base+k, rdna4.VReg(qv5_vW4+k), rdna4.VReg(base+k), rdna4.VReg(qv5_vSelT1))
	}
	for k := range uint32(4) {
		a.VMovB32DPP(qv5_vW4+k, base+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
	}
	for k := range uint32(4) {
		a.VPermB32(base+k, rdna4.VReg(qv5_vW4+k), rdna4.VReg(base+k), rdna4.VReg(qv5_vSelT2))
	}
}

func (b *qv5Builder) emitLoopPV() {
	a := b.a
	a.SCmpEqU32(qv5_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_k_pref")
	b.emitResolveSlotFinish(qv5ResolveArgs{
		vSlot: qv5_vSlotTmp, vVp: qv5_vChN, vStg: qv5_vSysInfoN,
		vChOut: qv5_vChN, vByteOffOut: qv5_vByteOffN, vSysOut: qv5_vSysInfoN, tag: "nxt",
	})
	b.emitLoadKV(qv5LoadKVArgs{
		isV: false, vCh: qv5_vChN, vByteOff: qv5_vByteOffN, vSys: qv5_vSysInfoN,
		vKScOut: qv5_vKScN, vVScOut: qv5_vVScN, loadSc: true, tag: "nxt_k",
	})
	a.Label("skip_k_pref")

	vHalf1Off := uint16(32 * qv5KvStrideB)
	a.SClause(13)
	a.DSLoadB128(qv5_vW1+0, qv5_vScRdOff, 48*4)
	a.DSLoadB128(qv5_vW1+4, qv5_vScRdOff, 48*4+16)
	a.DSLoadB128(qv5_vW2+0, qv5_vScRdOff, 64*4)
	a.DSLoadB128(qv5_vW2+4, qv5_vScRdOff, 64*4+16)
	a.DSLoadB64(qv5_vW3+0, qv5_vSmPRd, 0)
	a.DSLoadB64(qv5_vW3+2, qv5_vSmPRd, 16)
	a.DSLoadB32(qv5_vW0+0, qv5_vSmVRd, 0)
	a.DSLoadB32(qv5_vW0+1, qv5_vSmVRd, uint16(4*qv5KvStrideB))
	a.DSLoadB32(qv5_vW0+2, qv5_vSmVRd, uint16(16*qv5KvStrideB))
	a.DSLoadB32(qv5_vW0+3, qv5_vSmVRd, uint16(20*qv5KvStrideB))
	a.DSLoadB32(qv5_vW0+4, qv5_vSmVRd, 16)
	a.DSLoadB32(qv5_vW0+5, qv5_vSmVRd, uint16(4*qv5KvStrideB)+16)
	a.DSLoadB32(qv5_vW0+6, qv5_vSmVRd, uint16(16*qv5KvStrideB)+16)
	a.DSLoadB32(qv5_vW0+7, qv5_vSmVRd, uint16(20*qv5KvStrideB)+16)
	a.SWaitDSCnt(0)

	a.SClause(9)
	a.DSLoadB64(qv5_vMA1+0, qv5_vSmPRd, 32)
	a.DSLoadB64(qv5_vMA1+2, qv5_vSmPRd, 48)
	a.DSLoadB32(qv5_vPV1+0, qv5_vSmVRd, vHalf1Off)
	a.DSLoadB32(qv5_vPV1+1, qv5_vSmVRd, vHalf1Off+uint16(4*qv5KvStrideB))
	a.DSLoadB32(qv5_vPV1+2, qv5_vSmVRd, vHalf1Off+uint16(16*qv5KvStrideB))
	a.DSLoadB32(qv5_vPV1+3, qv5_vSmVRd, vHalf1Off+uint16(20*qv5KvStrideB))
	a.DSLoadB32(qv5_vPV1+4, qv5_vSmVRd, vHalf1Off+16)
	a.DSLoadB32(qv5_vPV1+5, qv5_vSmVRd, vHalf1Off+uint16(4*qv5KvStrideB)+16)
	a.DSLoadB32(qv5_vPV1+6, qv5_vSmVRd, vHalf1Off+uint16(16*qv5KvStrideB)+16)
	a.DSLoadB32(qv5_vPV1+7, qv5_vSmVRd, vHalf1Off+uint16(20*qv5KvStrideB)+16)

	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(qv5_vC+e, rdna4.SImm(0), qv5_vC+e+1, rdna4.SImm(0))
	}
	b.emitTranspose4x4Quad(qv5_vW0 + 0)
	a.VWmmaU8S8(qv5_vC, qv5_vW3+0, qv5_vW0+0, qv5_vC)
	a.VWmmaU8S8(qv5_vC, qv5_vW3+2, qv5_vW0+2, qv5_vC)
	b.emitTranspose4x4Quad(qv5_vW0 + 4)
	for e := range uint32(8) {
		a.VCvtF32I32(qv5_vC+e, rdna4.VReg(qv5_vC+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMulF32(qv5_vAcc0+e, rdna4.VReg(qv5_vAcc0+e), qv5_vW1+e, qv5_vAcc0+e+1, rdna4.VReg(qv5_vAcc0+e+1), qv5_vW1+e+1)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(qv5_vAcc0+e, rdna4.VReg(qv5_vC+e), qv5_vW2+e, qv5_vAcc0+e+1, rdna4.VReg(qv5_vC+e+1), qv5_vW2+e+1)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(qv5_vC+e, rdna4.SImm(0), qv5_vC+e+1, rdna4.SImm(0))
	}
	a.VWmmaU8S8(qv5_vC, qv5_vW3+0, qv5_vW0+4, qv5_vC)
	a.VWmmaU8S8(qv5_vC, qv5_vW3+2, qv5_vW0+6, qv5_vC)
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMulF32(qv5_vAcc1+e, rdna4.VReg(qv5_vAcc1+e), qv5_vW1+e, qv5_vAcc1+e+1, rdna4.VReg(qv5_vAcc1+e+1), qv5_vW1+e+1)
	}
	a.SClause(1)
	a.DSLoadB128(qv5_vW1+0, qv5_vScRdOff, 80*4)
	a.DSLoadB128(qv5_vW1+4, qv5_vScRdOff, 80*4+16)
	for e := range uint32(8) {
		a.VCvtF32I32(qv5_vC+e, rdna4.VReg(qv5_vC+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(qv5_vAcc1+e, rdna4.VReg(qv5_vC+e), qv5_vW2+e, qv5_vAcc1+e+1, rdna4.VReg(qv5_vC+e+1), qv5_vW2+e+1)
	}

	a.SWaitDSCnt(0)
	a.SBarrierSignal()

	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(qv5_vC+e, rdna4.SImm(0), qv5_vC+e+1, rdna4.SImm(0))
		a.VDualMovB32(qv5_vW0+e, rdna4.SImm(0), qv5_vW0+e+1, rdna4.SImm(0))
	}
	b.emitTranspose4x4Quad(qv5_vPV1 + 0)
	b.emitTranspose4x4Quad(qv5_vPV1 + 4)
	a.VWmmaU8S8(qv5_vC, qv5_vMA1+0, qv5_vPV1+0, qv5_vC)
	a.VWmmaU8S8(qv5_vW0, qv5_vMA1+0, qv5_vPV1+4, qv5_vW0)
	a.VWmmaU8S8(qv5_vC, qv5_vMA1+2, qv5_vPV1+2, qv5_vC)
	a.VWmmaU8S8(qv5_vW0, qv5_vMA1+2, qv5_vPV1+6, qv5_vW0)
	for e := range uint32(8) {
		a.VCvtF32I32(qv5_vC+e, rdna4.VReg(qv5_vC+e))
		a.VCvtF32I32(qv5_vW0+e, rdna4.VReg(qv5_vW0+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(qv5_vAcc0+e, rdna4.VReg(qv5_vC+e), qv5_vW1+e, qv5_vAcc0+e+1, rdna4.VReg(qv5_vC+e+1), qv5_vW1+e+1)
		a.VDualFmacF32(qv5_vAcc1+e, rdna4.VReg(qv5_vW0+e), qv5_vW1+e, qv5_vAcc1+e+1, rdna4.VReg(qv5_vW0+e+1), qv5_vW1+e+1)
	}
	a.SBarrierWait()
}

func (b *qv5Builder) emitEpilogue() {
	a := b.a
	a.SClause(1)
	a.DSLoadB128(qv5_vW0+0, qv5_vScRdOff, 32*4)
	a.DSLoadB128(qv5_vW0+4, qv5_vScRdOff, 32*4+16)
	a.SWaitDSCnt(0)
	for e := range uint32(8) {
		b.emitExactDiv(exactFDivArgs{qv5_vW1 + e, rdna4.SFltPos1, qv5_vW0 + e, qv5_vW3 + 0, qv5_vW3 + 1, qv5_vW3 + 2})
	}

	a.VAndB32(qv5_vW2+0, rdna4.SImm(15), qv5_vLane)
	a.VLshrrevB32(qv5_vW2+1, rdna4.SImm(4), qv5_vLane)
	a.VLshlrevB32(qv5_vW2+1, rdna4.SImm(3), qv5_vW2+1)
	a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(5))
	a.VAddNcU32(qv5_vW2+0, qv5_sTmp0, qv5_vW2+0)
	a.VLshlrevB32(qv5_vW2+0, rdna4.SImm(2), qv5_vW2+0)
	a.VLshlAddU32(qv5_vW2+2, rdna4.VReg(qv5_vW2+1), rdna4.SImm(10), rdna4.VReg(qv5_vW2+0))

	for g := range uint32(2) {
		accBase := uint32(qv5_vAcc0)
		if g == 1 {
			accBase = qv5_vAcc1
		}
		gOff := uint16(g * 64)
		for e := range uint32(4) {
			a.VMulF32(qv5_vC+e, rdna4.VReg(accBase+e), qv5_vW1+e)
			a.DSStoreB32(qv5_vW2+2, qv5_vC+e, qv5LdsKV+uint16(e*1024)+gOff)
		}
		a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLo16Mask)
		for e := uint32(4); e < 8; e++ {
			a.VMulF32(qv5_vC+e, rdna4.VReg(accBase+e), qv5_vW1+e)
			a.DSStoreB32(qv5_vW2+2, qv5_vC+e, qv5LdsKV+uint16(e*1024)+gOff)
		}
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	if b.isRotated {
		b.emitEpiRHT256Inv()
	}
	b.emitEpiGatedWrite()
	a.Label("epi_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
}

func (b *qv5Builder) emitEpiRHT256Inv() {
	a := b.a
	a.SCmpLtU32(qv5_sSubID, rdna4.SImm(6))
	a.SCBranchSCC0("skip_rht_inv")
	a.SMovB32Lit(qv5_sTmp2, math.Float32bits(float32(1.0/16.0)))

	for hi := range uint32(2) {
		a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
		if hi == 1 {
			a.SAddCoU32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(1))
		}
		a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(10))
		a.VLshlAddU32(qv5_vW3+3, rdna4.VReg(qv5_vLane), rdna4.SImm(2), qv5_sTmp0)

		a.SClause(7)
		for j := range uint32(8) {
			a.DSLoadB32(qv5_vW0+j, qv5_vW3+3, qv5LdsKV+uint16(j*128))
		}
		a.SWaitDSCnt(0)
		for j := range uint32(8) {
			a.SMovB32Lit(qv5_sTmp1, sealSignMask[j])
			a.VMovB32(qv5_vW4+0, qv5_sTmp1)
			a.VLshrrevB32(qv5_vW4+0, rdna4.VReg(qv5_vLane), qv5_vW4+0)
			a.VAndB32(qv5_vW4+0, rdna4.SImm(1), qv5_vW4+0)
			a.VLshlrevB32(qv5_vW4+0, rdna4.SImm(31), qv5_vW4+0)
			a.VXorB32(qv5_vW0+j, rdna4.VReg(qv5_vW4+0), qv5_vW0+j)
		}
		b.emitRHTInterLane()
		b.emitRHTIntraLane()
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMulF32(qv5_vW0+j, qv5_sTmp2, qv5_vW0+j, qv5_vW0+j+1, qv5_sTmp2, qv5_vW0+j+1)
		}
		a.SClause(7)
		for j := range uint32(8) {
			a.DSStoreB32(qv5_vW3+3, qv5_vW0+j, qv5LdsKV+uint16(j*128))
		}
	}
	a.Label("skip_rht_inv")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *qv5Builder) emitRHTInterLane() {
	a := b.a
	for bit := range uint32(5) {
		mask := uint32(1) << bit
		a.VAndB32(qv5_vW4+0, rdna4.SImm(mask), qv5_vLane)
		a.VCmpNeU32(rdna4.SImm(0), qv5_vW4+0)
		a.SMovB32(qv5_sSaveExec2, rdna4.RegVccLo)
		for j := range uint32(8) {
			switch bit {
			case 0:
				a.VMovB32DPP(qv5_vW1+j, qv5_vW0+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
			case 1:
				a.VMovB32DPP(qv5_vW1+j, qv5_vW0+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
			case 2:
				a.VPermLane16B32(qv5_vW1+j, qv5_vW0+j, qv5_sPermX4Lo, qv5_sPermX4Hi)
			case 3:
				a.VPermLane16B32(qv5_vW1+j, qv5_vW0+j, qv5_sPermX8Lo, qv5_sPermX8Hi)
			case 4:
				a.VPermLaneX16B32(qv5_vW1+j, qv5_vW0+j, qv5_sPermX8Hi, qv5_sPermX8Lo)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualAddSubF32(qv5_vW4+0, rdna4.VReg(qv5_vW1+j), qv5_vW0+j, qv5_vW4+1, rdna4.VReg(qv5_vW1+j), qv5_vW0+j)
			a.VDualAddSubF32(qv5_vW4+2, rdna4.VReg(qv5_vW1+j+1), qv5_vW0+j+1, qv5_vW4+3, rdna4.VReg(qv5_vW1+j+1), qv5_vW0+j+1)
			a.VCndMaskB32E64(qv5_vW0+j, rdna4.VReg(qv5_vW4+0), rdna4.VReg(qv5_vW4+1), qv5_sSaveExec2)
			a.VCndMaskB32E64(qv5_vW0+j+1, rdna4.VReg(qv5_vW4+2), rdna4.VReg(qv5_vW4+3), qv5_sSaveExec2)
		}
	}
}

func (b *qv5Builder) emitRHTIntraLane() {
	a := b.a
	for _, step := range []uint32{1, 2, 4} {
		switch step {
		case 1:
			for j := uint32(0); j < 8; j += 2 {
				a.VDualAddSubF32(qv5_vW1+j, rdna4.VReg(qv5_vW0+j), qv5_vW0+j+1, qv5_vW1+j+1, rdna4.VReg(qv5_vW0+j), qv5_vW0+j+1)
			}
		case 2:
			for _, base := range []uint32{0, 4} {
				a.VDualAddF32(qv5_vW1+base+0, rdna4.VReg(qv5_vW0+base+0), qv5_vW0+base+2, qv5_vW1+base+1, rdna4.VReg(qv5_vW0+base+1), qv5_vW0+base+3)
				a.VDualSubF32(qv5_vW1+base+2, rdna4.VReg(qv5_vW0+base+0), qv5_vW0+base+2, qv5_vW1+base+3, rdna4.VReg(qv5_vW0+base+1), qv5_vW0+base+3)
			}
		case 4:
			for j := uint32(0); j < 4; j += 2 {
				a.VDualAddF32(qv5_vW1+j, rdna4.VReg(qv5_vW0+j), qv5_vW0+j+4, qv5_vW1+j+1, rdna4.VReg(qv5_vW0+j+1), qv5_vW0+j+5)
				a.VDualSubF32(qv5_vW1+j+4, rdna4.VReg(qv5_vW0+j), qv5_vW0+j+4, qv5_vW1+j+5, rdna4.VReg(qv5_vW0+j+1), qv5_vW0+j+5)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMovB32(qv5_vW0+j, rdna4.VReg(qv5_vW1+j), qv5_vW0+j+1, rdna4.VReg(qv5_vW1+j+1))
		}
	}
}

func (b *qv5Builder) emitEpiGatedWrite() {
	a := b.a
	a.SMovB32Lit(qv5_sB0, 0xBFB8AA3B)
	a.SMovB32Lit(qv5_sBNext, 0x42C80000)

	a.SMovB32Lit(qv5_sTmp2, 49152)
	a.SMulI32(qv5_sTmp0, qv5_sTok, qv5_sTmp2)
	a.SMulHiU32(qv5_sTmp1, qv5_sTok, qv5_sTmp2)
	a.SAddCoU32(qv5_sPtrLo, qv5_sQFullLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sPtrHi, qv5_sQFullHi, qv5_sTmp1)
	a.SMulI32Lit(qv5_sTmp0, qv5_sKvh, 12*2048)
	a.SAddCoU32Lit(qv5_sTmp0, qv5_sTmp0, 1024)
	a.SAddCoU32(qv5_sPtrLo, qv5_sPtrLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sPtrHi, qv5_sPtrHi, rdna4.SImm(0))

	a.SCmpEqU32(qv5_sPadMode, rdna4.SImm(2))
	a.SCBranchSCC1("outbase_s8")
	a.SCmpEqU32(qv5_sPadMode, rdna4.SImm(1))
	a.SCBranchSCC1("outbase_f16")
	a.SMovB32Lit(qv5_sTmp2, 24576)
	a.SMulI32Lit(qv5_sTmp0, qv5_sKvh, 12288)
	a.SBranch("outbase_calc")
	a.Label("outbase_f16")
	a.SMovB32Lit(qv5_sTmp2, 12288)
	a.SMulI32Lit(qv5_sTmp0, qv5_sKvh, 6144)
	a.SBranch("outbase_calc")
	a.Label("outbase_s8")
	a.SMovB32Lit(qv5_sTmp2, 6144)
	a.SMulI32Lit(qv5_sTmp0, qv5_sKvh, 3072)
	a.Label("outbase_calc")
	a.SMulI32(qv5_sTmp1, qv5_sTok, qv5_sTmp2)
	a.SMulHiU32(qv5_sTmp2, qv5_sTok, qv5_sTmp2)
	a.SAddCoU32(qv5_sSysDirLo, qv5_sOutLo, qv5_sTmp1)
	a.SAddCoCiU32(qv5_sSysDirHi, qv5_sOutHi, qv5_sTmp2)
	a.SAddCoU32(qv5_sSysDirLo, qv5_sSysDirLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sSysDirHi, qv5_sSysDirHi, rdna4.SImm(0))

	for iter := range uint32(2) {
		b.emitEpiGatedIter(iter)
	}
}

func (b *qv5Builder) emitEpiGatedIter(iter uint32) {
	a := b.a
	if iter == 1 {
		a.SCmpLtU32(qv5_sSubID, rdna4.SImm(4))
		a.SCBranchSCC0("epi_done")
	}
	a.SMovB32(qv5_sTmp0, qv5_sSubID)
	if iter == 1 {
		a.SAddCoU32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(8))
	}
	a.SLshlB32(qv5_sTmp1, qv5_sTmp0, rdna4.SImm(11))
	a.VLshlAddU32(qv5_vW3+0, rdna4.VReg(qv5_vLane), rdna4.SImm(5), qv5_sTmp1)
	a.SLshlB32(qv5_sTmp2, qv5_sTmp0, rdna4.SImm(10))
	a.VLshlAddU32(qv5_vW3+1, rdna4.VReg(qv5_vLane), rdna4.SImm(5), qv5_sTmp2)

	a.SClause(1)
	a.GlobalLoadB128Ex(qv5_vW0+0, qv5_vW3+0, qv5_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(qv5_vW0+4, qv5_vW3+0, qv5_sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SClause(1)
	a.DSLoadB128(qv5_vW1+0, qv5_vW3+1, qv5LdsKV)
	a.DSLoadB128(qv5_vW1+4, qv5_vW3+1, qv5LdsKV+16)
	a.SWaitLoadCntDSCnt(0, 0)

	for j := range uint32(8) {
		a.VMulF32(qv5_vW4+0, qv5_sB0, qv5_vW0+j)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VMinNumF32(qv5_vW4+0, qv5_sBNext, qv5_vW4+0)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VExpF32(qv5_vW4+0, rdna4.VReg(qv5_vW4+0))
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VAddF32(qv5_vW4+0, rdna4.SFltPos1, qv5_vW4+0)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		b.emitExactDiv(exactFDivArgs{qv5_vW4 + 0, rdna4.SFltPos1, qv5_vW4 + 0, qv5_vW4 + 1, qv5_vW4 + 2, qv5_vW4 + 3})
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VMulF32(qv5_vW1+j, rdna4.VReg(qv5_vW1+j), qv5_vW4+0)
	}

	tag := fmt.Sprintf("epi%d", iter)
	a.SCmpEqU32(qv5_sPadMode, rdna4.SImm(2))
	a.SCBranchSCC1(tag + "_s8")
	a.SCmpEqU32(qv5_sPadMode, rdna4.SImm(1))
	a.SCBranchSCC1(tag + "_f16")

	a.SClause(1)
	a.GlobalStoreB128NT(qv5_vW3+1, qv5_vW1+0, qv5_sSysDirLo, 0)
	a.GlobalStoreB128NT(qv5_vW3+1, qv5_vW1+4, qv5_sSysDirLo, 16)
	a.SBranch(tag + "_next")

	a.Label(tag + "_f16")
	for wi := range uint32(4) {
		a.VCvtF16F32E64(qv5_vW4+0, rdna4.VReg(qv5_vW1+wi*2+0))
		a.VCvtF16F32E64(qv5_vW4+1, rdna4.VReg(qv5_vW1+wi*2+1))
		a.VPackB32F16(qv5_vW2+wi, rdna4.VReg(qv5_vW4+0), rdna4.VReg(qv5_vW4+1))
	}
	a.SLshlB32(qv5_sTmp1, qv5_sTmp0, rdna4.SImm(9))
	a.VLshlAddU32(qv5_vW3+2, rdna4.VReg(qv5_vLane), rdna4.SImm(4), qv5_sTmp1)
	a.GlobalStoreB128NT(qv5_vW3+2, qv5_vW2+0, qv5_sSysDirLo, 0)
	a.SBranch(tag + "_next")

	b.emitEpiGatedS8(tag)
	a.Label(tag + "_next")
}

func (b *qv5Builder) emitEpiGatedS8(tag string) {
	a := b.a
	a.Label(tag + "_s8")
	for j := range uint32(8) {
		a.VCvtF16F32E64(qv5_vW4+0, rdna4.VReg(qv5_vW1+j))
		a.VCvtF32F16E64(qv5_vW1+j, rdna4.VReg(qv5_vW4+0), false)
	}
	a.VAndB32Lit(qv5_vW2+0, 0x7FFFFFFF, qv5_vW1+0)
	for j := uint32(1); j < 8; j++ {
		a.VAndB32Lit(qv5_vW2+1, 0x7FFFFFFF, qv5_vW1+j)
		a.VMaxNumF32(qv5_vW2+0, rdna4.VReg(qv5_vW2+0), qv5_vW2+1)
	}
	b.emitFastWaveMax(qv5_vW2+0, qv5_vW2+1)
	a.VMulF32(qv5_vW2+1, qv5_sFInv127, qv5_vW2+0)
	b.emitExactDiv(exactFDivArgs{qv5_vW2 + 2, qv5_sF127, qv5_vW2 + 0, qv5_vW4 + 0, qv5_vW4 + 1, qv5_vW4 + 2})
	a.VCmpLtF32(qv5_sFTiny, qv5_vW2+0)
	a.VCndMaskB32E64(qv5_vW2+2, rdna4.SImm(0), rdna4.VReg(qv5_vW2+2), rdna4.RegVccLo)

	a.SAndSaveExecB32(qv5_sSaveExec, rdna4.SImm(1))
	a.SMulI32Lit(qv5_sTmp1, qv5_sTok, 24)
	a.SMulI32Lit(qv5_sTmp2, qv5_sKvh, 12)
	a.SAddCoU32(qv5_sTmp1, qv5_sTmp1, qv5_sTmp2)
	a.SAddCoU32(qv5_sTmp1, qv5_sTmp1, qv5_sTmp0)
	a.SLshlB32(qv5_sTmp1, qv5_sTmp1, rdna4.SImm(2))
	a.VMovB32(qv5_vW4+0, qv5_sTmp1)
	a.GlobalStoreB32(qv5_vW4+0, qv5_vW2+1, qv5_sOutScLo, 0)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	for half := range uint32(2) {
		a.VDualMulF32(qv5_vW4+0, rdna4.VReg(qv5_vW1+half*4+0), qv5_vW2+2, qv5_vW4+1, rdna4.VReg(qv5_vW1+half*4+1), qv5_vW2+2)
		a.VDualMulF32(qv5_vW4+2, rdna4.VReg(qv5_vW1+half*4+2), qv5_vW2+2, qv5_vW4+3, rdna4.VReg(qv5_vW1+half*4+3), qv5_vW2+2)
		for j := range uint32(4) {
			a.VRndneF32(qv5_vW4+j, rdna4.VReg(qv5_vW4+j))
		}
		a.VDualMaxNumF32(qv5_vW4+0, qv5_sFNeg127, qv5_vW4+0, qv5_vW4+1, qv5_sFNeg127, qv5_vW4+1)
		a.VDualMaxNumF32(qv5_vW4+2, qv5_sFNeg127, qv5_vW4+2, qv5_vW4+3, qv5_sFNeg127, qv5_vW4+3)
		a.VDualMinNumF32(qv5_vW4+0, qv5_sF127, qv5_vW4+0, qv5_vW4+1, qv5_sF127, qv5_vW4+1)
		a.VDualMinNumF32(qv5_vW4+2, qv5_sF127, qv5_vW4+2, qv5_vW4+3, qv5_sF127, qv5_vW4+3)
		for j := range uint32(4) {
			a.VCvtI32F32(qv5_vW4+j, rdna4.VReg(qv5_vW4+j))
		}
		for j := range uint32(4) {
			a.VAndB32Lit(qv5_vW4+j, 0xFF, qv5_vW4+j)
		}
		a.VLshlAddU32(qv5_vW4+0, rdna4.VReg(qv5_vW4+1), rdna4.SImm(8), rdna4.VReg(qv5_vW4+0))
		a.VLshlAddU32(qv5_vW4+0, rdna4.VReg(qv5_vW4+2), rdna4.SImm(16), rdna4.VReg(qv5_vW4+0))
		a.VLshlAddU32(qv5_vW2+4+half, rdna4.VReg(qv5_vW4+3), rdna4.SImm(24), rdna4.VReg(qv5_vW4+0))
	}
	a.SLshlB32(qv5_sTmp1, qv5_sTmp0, rdna4.SImm(8))
	a.VLshlAddU32(qv5_vW3+2, rdna4.VReg(qv5_vLane), rdna4.SImm(3), qv5_sTmp1)
	a.GlobalStoreB64(qv5_vW3+2, qv5_vW2+4, qv5_sSysDirLo, 0)
}
