package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	q8w_sWLo, q8w_sWHi       = 4, 5
	q8w_sXLo, q8w_sXHi       = 6, 7
	q8w_sYLo, q8w_sYHi       = 8, 9
	q8w_sTmp0, q8w_sTmp1     = 10, 11
	q8w_sRows, q8w_sCols     = 12, 13
	q8w_sScale, q8w_sAccum   = 14, 15
	q8w_sBatchT              = 16
	q8w_sWgRowBase           = 17
	q8w_sRowMaxInWG          = 18
	q8w_sNb, q8w_sRowBytes   = 19, 20
	q8w_sScaleBytes          = 21
	q8w_sWQsLo, q8w_sWQsHi   = 22, 23
	q8w_sWScLo, q8w_sWScHi   = 24, 25
	q8w_sCurXLo, q8w_sCurXHi = 26, 27
	q8w_sB, q8w_sHasNext     = 28, 29
	q8w_sSaveExec            = 30
	q8w_sTOkMask, q8w_sSubID = 31, 32
	q8w_sRowsBytes           = 33

	q8w_rowStride uint32 = 520
	q8w_ldsXBase  uint16 = 0
	q8w_ldsWBase  uint16 = 8320

	q8w_vPrefQ0, q8w_vPrefQ1 = 8, 12
	q8w_vCurQ0, q8w_vCurQ1   = 16, 20
	q8w_vPingA, q8w_vPingB   = 24, 28
	q8w_vPongA, q8w_vPongB   = 32, 36
	q8w_vPrefD0, q8w_vPrefD1 = 40, 41
	q8w_vCurD0, q8w_vCurD1   = 42, 43
	q8w_vLid                 = 44
	q8w_vQsOff, q8w_vScOff   = 45, 46
	q8w_vMask                = 47
	q8w_vSmWrW, q8w_vSmWrX   = 48, 49
	q8w_vXOff, q8w_vRdOff    = 50, 51
	q8w_vT0, q8w_vT1         = 52, 53
	q8w_vT2, q8w_vT3         = 54, 55
	q8w_vT4, q8w_vT5         = 56, 57
	q8w_vPack4               = 60
)

func emitQ8WMMASetupOffsets(a *rdna4.Asm) {
	a.VLshrrevB32(q8w_vT1, rdna4.SImm(5), q8w_vLid)
	a.VReadFirstLaneB32(q8w_sSubID, q8w_vT1)
	a.VAndB32(q8w_vT0, rdna4.SImm(31), q8w_vLid)

	a.VLshrrevB32(q8w_vT2, rdna4.SImm(3), q8w_vT0)
	a.VAndB32(q8w_vT3, rdna4.SImm(7), q8w_vT0)
	a.VLshlrevB32(q8w_vT4, rdna4.SImm(2), q8w_vT1)
	a.VAddNcU32(q8w_vT4, rdna4.VReg(q8w_vT4), q8w_vT2)

	a.VCmpGeU32(q8w_sRowMaxInWG, q8w_vT4)
	a.VCndMaskB32E64(q8w_vMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VMinU32(q8w_vT1, q8w_sRowMaxInWG, q8w_vT4)
	a.VMulLoU32(q8w_vScOff, rdna4.VReg(q8w_vT1), q8w_sRowBytes)
	a.VLshlrevB32(q8w_vT2, rdna4.SImm(4), q8w_vT3)
	a.VAddNcU32(q8w_vQsOff, rdna4.VReg(q8w_vScOff), q8w_vT2)
	a.VLshrrevB32(q8w_vT1, rdna4.SImm(1), q8w_vT3)
	a.VLshlrevB32(q8w_vT1, rdna4.SImm(1), q8w_vT1)
	a.VAddNcU32(q8w_vScOff, rdna4.VReg(q8w_vScOff), q8w_vT1)

	a.VMadU32U24Lit(q8w_vSmWrW, rdna4.VReg(q8w_vT4), q8w_rowStride, rdna4.VReg(q8w_vT2))
	a.VAddNcU32(q8w_vSmWrW, rdna4.VReg(q8w_vSmWrW), q8w_vT2)

	a.VLshrrevB32(q8w_vT1, rdna4.SImm(3), q8w_vLid)
	a.VAndB32(q8w_vT2, rdna4.SImm(7), q8w_vLid)
	a.VCmpGtU32(q8w_sBatchT, q8w_vT1)
	a.SMovB32(q8w_sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(q8w_vXOff, rdna4.VReg(q8w_vT1), q8w_sCols)
	a.VLshlrevB32(q8w_vT4, rdna4.SImm(4), q8w_vT2)
	a.VAddNcU32(q8w_vXOff, rdna4.VReg(q8w_vXOff), q8w_vT4)
	a.VLshlrevB32(q8w_vXOff, rdna4.SImm(2), q8w_vXOff)

	a.VLshlrevB32(q8w_vT4, rdna4.SImm(5), q8w_vT2)
	a.VMadU32U24Lit(q8w_vSmWrX, rdna4.VReg(q8w_vT1), q8w_rowStride, rdna4.VReg(q8w_vT4))

	a.SNotB32(q8w_sTmp0, q8w_sTOkMask)
	a.SAndSaveExecB32(q8w_sSaveExec, q8w_sTmp0)
	a.SCBranchExecZ("skip_x_zero")
	a.VMovB32(q8w_vPingA+0, rdna4.SImm(0))
	a.VMovB32(q8w_vPingA+1, rdna4.SImm(0))
	a.VMovB32(q8w_vPingA+2, rdna4.SImm(0))
	a.VMovB32(q8w_vPingA+3, rdna4.SImm(0))
	a.SClause(3)
	a.DSStoreB128(q8w_vSmWrX, q8w_vPingA, 0)
	a.DSStoreB128(q8w_vSmWrX, q8w_vPingA, 16)
	a.DSStoreB128(q8w_vSmWrX, q8w_vPingA, 256)
	a.DSStoreB128(q8w_vSmWrX, q8w_vPingA, 272)
	a.Label("skip_x_zero")
	a.SMovB32(rdna4.RegExecLo, q8w_sSaveExec)

	a.VAndB32(q8w_vT3, rdna4.SImm(15), q8w_vT0)
	a.VLshrrevB32(q8w_vT2, rdna4.SImm(4), q8w_vT0)
	a.VLshlrevB32(q8w_vT2, rdna4.SImm(4), q8w_vT2)
	a.SLshlB32(q8w_sTmp0, q8w_sSubID, rdna4.SImm(7))
	a.VAddNcU32(q8w_vT2, q8w_sTmp0, q8w_vT2)
	a.VMadU32U24Lit(q8w_vRdOff, rdna4.VReg(q8w_vT3), q8w_rowStride, rdna4.VReg(q8w_vT2))
}

func emitQ8WMMALoadW256(a *rdna4.Asm, q0, q1, d0, d1 uint32) {
	a.SClause(3)
	a.GlobalLoadB128Ex(q0, q8w_vQsOff, q8w_sWQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q1, q8w_vQsOff, q8w_sWQsLo, 128, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadU16(d0, q8w_vScOff, q8w_sWScLo, 0)
	a.GlobalLoadU16(d1, q8w_vScOff, q8w_sWScLo, 8)
}

func emitQ8WMMADequant128(a *rdna4.Asm, vQ, vD uint32, ldsOff uint16) {
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	a.VAndB32(vD, rdna4.VReg(q8w_vMask), vD)
	for half := range uint32(2) {
		for dw := range uint32(2) {
			w := half*2 + dw
			a.VBfeI32(q8w_vT0, rdna4.VReg(vQ+w), rdna4.SImm(0), rdna4.SImm(8))
			a.VBfeI32(q8w_vT1, rdna4.VReg(vQ+w), rdna4.SImm(8), rdna4.SImm(8))
			a.VBfeI32(q8w_vT2, rdna4.VReg(vQ+w), rdna4.SImm(16), rdna4.SImm(8))
			a.VBfeI32(q8w_vT3, rdna4.VReg(vQ+w), rdna4.SImm(24), rdna4.SImm(8))
			a.VCvtF32I32(q8w_vT0, rdna4.VReg(q8w_vT0))
			a.VCvtF32I32(q8w_vT1, rdna4.VReg(q8w_vT1))
			a.VCvtF32I32(q8w_vT2, rdna4.VReg(q8w_vT2))
			a.VCvtF32I32(q8w_vT3, rdna4.VReg(q8w_vT3))
			a.VMulF32(q8w_vT0, rdna4.VReg(vD), q8w_vT0)
			a.VMulF32(q8w_vT1, rdna4.VReg(vD), q8w_vT1)
			a.VMulF32(q8w_vT2, rdna4.VReg(vD), q8w_vT2)
			a.VMulF32(q8w_vT3, rdna4.VReg(vD), q8w_vT3)
			a.VCvtPkRtzF16F32(q8w_vPack4+dw*2+0, rdna4.VReg(q8w_vT0), q8w_vT1)
			a.VCvtPkRtzF16F32(q8w_vPack4+dw*2+1, rdna4.VReg(q8w_vT2), q8w_vT3)
		}
		a.DSStoreB128(q8w_vSmWrW, q8w_vPack4, ldsOff+uint16(half*16))
	}
}

func emitQ8WMMAKLoop(a *rdna4.Asm) {
	a.Label("k_loop")
	a.SAndSaveExecB32(q8w_sSaveExec, q8w_sTOkMask)
	a.SCBranchExecZ("skip_x_ld0")
	a.SClause(3)
	a.GlobalLoadB128(q8w_vPongA+0, q8w_vXOff, q8w_sCurXLo, 0)
	a.GlobalLoadB128(q8w_vPongA+4, q8w_vXOff, q8w_sCurXLo, 16)
	a.GlobalLoadB128(q8w_vPingA+0, q8w_vXOff, q8w_sCurXLo, 32)
	a.GlobalLoadB128(q8w_vPingA+4, q8w_vXOff, q8w_sCurXLo, 48)
	a.Label("skip_x_ld0")
	a.SMovB32(rdna4.RegExecLo, q8w_sSaveExec)

	a.SAddCoU32(q8w_sB, q8w_sB, rdna4.SImm(8))
	a.SAddCoU32Lit(q8w_sWQsLo, q8w_sWQsLo, 256)
	a.SAddCoCiU32(q8w_sWQsHi, q8w_sWQsHi, rdna4.SImm(0))
	a.SAddCoU32(q8w_sWScLo, q8w_sWScLo, rdna4.SImm(16))
	a.SAddCoCiU32(q8w_sWScHi, q8w_sWScHi, rdna4.SImm(0))
	a.SCmpLtU32(q8w_sB, q8w_sNb)
	a.SCSelectB32(q8w_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("skip_w_pref")
	emitQ8WMMALoadW256(a, q8w_vPrefQ0, q8w_vPrefQ1, q8w_vPrefD0, q8w_vPrefD1)
	a.Label("skip_w_pref")

	emitQ8WMMADequant128(a, q8w_vCurQ0, q8w_vCurD0, q8w_ldsWBase+0)
	emitQ8WMMADequant128(a, q8w_vCurQ1, q8w_vCurD1, q8w_ldsWBase+256)

	a.SAndSaveExecB32(q8w_sSaveExec, q8w_sTOkMask)
	a.SCBranchExecZ("skip_x_st0")
	a.SCmpEqU32(q8w_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("x0_wait0")
	a.SWaitLoadCnt(4)
	a.SBranch("x0_waitd")
	a.Label("x0_wait0")
	a.SWaitLoadCnt(0)
	a.Label("x0_waitd")
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q8w_vPack4+p, rdna4.VReg(q8w_vPongA+p*2), q8w_vPongA+p*2+1)
	}
	a.DSStoreB128(q8w_vSmWrX, q8w_vPack4, 0)
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q8w_vPack4+p, rdna4.VReg(q8w_vPingA+p*2), q8w_vPingA+p*2+1)
	}
	a.DSStoreB128(q8w_vSmWrX, q8w_vPack4, 16)

	a.SClause(3)
	a.GlobalLoadB128(q8w_vPongA+0, q8w_vXOff, q8w_sCurXLo, 512)
	a.GlobalLoadB128(q8w_vPongA+4, q8w_vXOff, q8w_sCurXLo, 528)
	a.GlobalLoadB128(q8w_vPingA+0, q8w_vXOff, q8w_sCurXLo, 544)
	a.GlobalLoadB128(q8w_vPingA+4, q8w_vXOff, q8w_sCurXLo, 560)
	a.SWaitLoadCnt(0)
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q8w_vPack4+p, rdna4.VReg(q8w_vPongA+p*2), q8w_vPongA+p*2+1)
	}
	a.DSStoreB128(q8w_vSmWrX, q8w_vPack4, 256)
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q8w_vPack4+p, rdna4.VReg(q8w_vPingA+p*2), q8w_vPingA+p*2+1)
	}
	a.DSStoreB128(q8w_vSmWrX, q8w_vPack4, 272)
	a.Label("skip_x_st0")
	a.SMovB32(rdna4.RegExecLo, q8w_sSaveExec)

	a.SAddCoU32Lit(q8w_sCurXLo, q8w_sCurXLo, 1024)
	a.SAddCoCiU32(q8w_sCurXHi, q8w_sCurXHi, rdna4.SImm(0))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(3)
	a.DSLoadB128(q8w_vPingA, q8w_vRdOff, q8w_ldsWBase+0)
	a.DSLoadB128(q8w_vPingB, q8w_vRdOff, q8w_ldsXBase+0)
	a.DSLoadB128(q8w_vPongA, q8w_vRdOff, q8w_ldsWBase+32)
	a.DSLoadB128(q8w_vPongB, q8w_vRdOff, q8w_ldsXBase+32)
	a.SWaitDSCnt(2)
	a.VWmmaF16F32(0, q8w_vPingA, q8w_vPingB, 0)
	a.SWaitDSCnt(0)
	a.VWmmaF16F32(0, q8w_vPongA, q8w_vPongB, 0)

	a.SClause(3)
	a.DSLoadB128(q8w_vPingA, q8w_vRdOff, q8w_ldsWBase+64)
	a.DSLoadB128(q8w_vPingB, q8w_vRdOff, q8w_ldsXBase+64)
	a.DSLoadB128(q8w_vPongA, q8w_vRdOff, q8w_ldsWBase+96)
	a.DSLoadB128(q8w_vPongB, q8w_vRdOff, q8w_ldsXBase+96)
	a.SWaitDSCnt(2)
	a.VWmmaF16F32(0, q8w_vPingA, q8w_vPingB, 0)
	a.SWaitDSCnt(0)
	a.SBarrierSignal()
	a.VWmmaF16F32(0, q8w_vPongA, q8w_vPongB, 0)
	a.SBarrierWait()

	a.SCmpEqU32(q8w_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("k_done")
	a.SWaitLoadCnt(0)
	for i := range uint32(4) {
		a.VMovB32(q8w_vCurQ0+i, rdna4.VReg(q8w_vPrefQ0+i))
		a.VMovB32(q8w_vCurQ1+i, rdna4.VReg(q8w_vPrefQ1+i))
	}
	a.VMovB32(q8w_vCurD0, rdna4.VReg(q8w_vPrefD0))
	a.VMovB32(q8w_vCurD1, rdna4.VReg(q8w_vPrefD1))
	a.SBranch("k_loop")
}

func emitQ8WMMAEpilogue(a *rdna4.Asm) {
	a.Label("k_done")
	a.VAndB32(q8w_vT0, rdna4.SImm(31), q8w_vLid)
	a.VLshlrevB32(q8w_vT1, rdna4.SImm(5), q8w_vT0)
	a.SCmpEqU32(q8w_sSubID, rdna4.SImm(0))
	a.SCBranchSCC1("red_wave0")
	a.SSubCoU32(q8w_sTmp0, q8w_sSubID, rdna4.SImm(1))
	a.SLshlB32(q8w_sTmp0, q8w_sTmp0, rdna4.SImm(10))
	a.VAddNcU32(q8w_vT2, q8w_sTmp0, q8w_vT1)
	a.SClause(1)
	a.DSStoreB128(q8w_vT2, 0, 0)
	a.DSStoreB128(q8w_vT2, 4, 16)
	a.Label("red_wave0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(q8w_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")

	a.SClause(5)
	a.DSLoadB128(q8w_vPingA+0, q8w_vT1, 0)
	a.DSLoadB128(q8w_vPingA+4, q8w_vT1, 16)
	a.DSLoadB128(q8w_vPongA+0, q8w_vT1, 1024)
	a.DSLoadB128(q8w_vPongA+4, q8w_vT1, 1040)
	a.DSLoadB128(q8w_vPrefQ0+0, q8w_vT1, 2048)
	a.DSLoadB128(q8w_vPrefQ0+4, q8w_vT1, 2064)
	a.SWaitDSCnt(0)
	for e := range uint32(8) {
		a.VAddF32(e, rdna4.VReg(e), q8w_vPingA+e)
		a.VAddF32(q8w_vPongA+e, rdna4.VReg(q8w_vPongA+e), q8w_vPrefQ0+e)
		a.VAddF32(e, rdna4.VReg(e), q8w_vPongA+e)
		a.VMulF32(e, q8w_sScale, e)
	}

	a.VAndB32(q8w_vT2, rdna4.SImm(15), q8w_vT0)
	a.VLshrrevB32(q8w_vT3, rdna4.SImm(4), q8w_vT0)
	a.VLshlrevB32(q8w_vT3, rdna4.SImm(3), q8w_vT3)
	a.VAddNcU32(q8w_vT3, q8w_sWgRowBase, q8w_vT3)

	a.VCmpGtU32(q8w_sBatchT, q8w_vT2)
	a.SAndSaveExecB32(q8w_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("epilog_done")

	a.VMulLoU32(q8w_vT4, rdna4.VReg(q8w_vT2), q8w_sRowsBytes)
	for e := range uint32(8) {
		a.VAddNcU32(q8w_vT1, rdna4.SImm(e), q8w_vT3)
		a.VCmpGtU32(q8w_sRows, q8w_vT1)
		a.SAndSaveExecB32(q8w_sTOkMask, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))
		a.VLshlrevB32(q8w_vT2, rdna4.SImm(2), q8w_vT1)
		a.VAddNcU32(q8w_vT2, rdna4.VReg(q8w_vT4), q8w_vT2)
		a.SCmpEqU32(q8w_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("y_ow_%d", e))
		a.GlobalLoadB32(q8w_vT0, q8w_vT2, q8w_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(e, rdna4.VReg(e), q8w_vT0)
		a.Label(fmt.Sprintf("y_ow_%d", e))
		a.GlobalStoreB32(q8w_vT2, e, q8w_sYLo, 0)
		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, q8w_sTOkMask)
	}
	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}

// BuildMatVecQ8SoACoopV4WMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q8_0 Row-SoA weights across BatchT in 1..16.
// Requires cols % 256 == 0. Grid = (ceil(Rows/16), 1, 1), localX = 128 (4 waves).
func BuildMatVecQ8SoACoopV4WMMARawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.VMovB32(q8w_vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q8w_sWLo, 0, 0x00)
	a.SLoadB64(q8w_sYLo, 0, 0x10)
	a.SLoadB128(q8w_sRows, 0, 0x28)
	a.SLoadB32(q8w_sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(q8w_sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(q8w_sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(q8w_sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(q8w_sWgRowBase, 2, rdna4.SImm(4))
	a.SCmpGeU32(q8w_sWgRowBase, q8w_sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(q8w_sRowMaxInWG, q8w_sRows, q8w_sWgRowBase)
	a.SSubCoU32(q8w_sRowMaxInWG, q8w_sRowMaxInWG, rdna4.SImm(1))
	a.SLshrB32(q8w_sNb, q8w_sCols, rdna4.SImm(5))
	a.SMulI32Lit(q8w_sRowBytes, q8w_sNb, 34)
	a.SLshlB32(q8w_sScaleBytes, q8w_sNb, rdna4.SImm(1))
	a.SLshlB32(q8w_sRowsBytes, q8w_sRows, rdna4.SImm(2))

	a.SMulI32(q8w_sTmp0, q8w_sWgRowBase, q8w_sRowBytes)
	a.SMulHiU32(q8w_sTmp1, q8w_sWgRowBase, q8w_sRowBytes)
	a.SAddCoU32(q8w_sWScLo, q8w_sWLo, q8w_sTmp0)
	a.SAddCoCiU32(q8w_sWScHi, q8w_sWHi, q8w_sTmp1)
	a.SAddCoU32(q8w_sWQsLo, q8w_sWScLo, q8w_sScaleBytes)
	a.SAddCoCiU32(q8w_sWQsHi, q8w_sWScHi, rdna4.SImm(0))

	emitQ8WMMASetupOffsets(a)
	for r := range uint32(8) {
		a.VMovB32(r, rdna4.SImm(0))
	}
	a.SMovB32(q8w_sCurXLo, q8w_sXLo)
	a.SMovB32(q8w_sCurXHi, q8w_sXHi)
	a.SMovB32(q8w_sB, rdna4.SImm(0))
	emitQ8WMMALoadW256(a, q8w_vCurQ0, q8w_vCurQ1, q8w_vCurD0, q8w_vCurD1)
	a.SWaitLoadCnt(0)

	emitQ8WMMAKLoop(a)
	emitQ8WMMAEpilogue(a)

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ8SoACoopV4WMMARawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "MatVecQ8SoA_CoopV4",
		VGPRCount:   64,
		SGPRCount:   48,
		LDSBytes:    16640,
		KernargSize: 64,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 3},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(MatVecQ8SoA_CoopV4): %v", err))
	}
	return spec
}
