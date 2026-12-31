package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	q6kW_sWLo, q6kW_sWHi       = 4, 5
	q6kW_sXLo, q6kW_sXHi       = 6, 7
	q6kW_sYLo, q6kW_sYHi       = 8, 9
	q6kW_sTmp0, q6kW_sTmp1     = 10, 11
	q6kW_sRows, q6kW_sCols     = 12, 13
	q6kW_sScale, q6kW_sAccum   = 14, 15
	q6kW_sBatchT               = 16
	q6kW_sWgRowBase            = 17
	q6kW_sTileRowBase          = 18
	q6kW_sRowMaxInTile         = 19
	q6kW_sNb, q6kW_sRowBytes   = 20, 21
	q6kW_sCurXLo, q6kW_sCurXHi = 22, 23
	q6kW_sB, q6kW_sHasNext     = 24, 25
	q6kW_sSaveExec             = 26
	q6kW_sTOkMask, q6kW_sSubID = 27, 28
	q6kW_sRowsBytes            = 29
	q6kW_sNeg32, q6kW_sTileIdx = 30, 31
	q6kW_sQLLo, q6kW_sQLHi     = 32, 33
	q6kW_sQHLo, q6kW_sQHHi     = 34, 35
	q6kW_sScLo, q6kW_sScHi     = 36, 37
	q6kW_sDLo, q6kW_sDHi       = 38, 39
	q6kW_sQHPlane              = 40
	q6kW_sScPlane              = 41
	q6kW_sDPlane               = 42
)

const (
	q6kW_rowStride uint32 = 264
	q6kW_ldsXBase  uint16 = 0
	q6kW_ldsWBase  uint16 = 4224

	q6kW_vPingA, q6kW_vPingB   = 8, 12
	q6kW_vPongA, q6kW_vPongB   = 16, 20
	q6kW_vQL, q6kW_vScRaw      = 24, 28
	q6kW_vQH, q6kW_vD          = 32, 34
	q6kW_vRowLocal, q6kW_vSc   = 35, 36
	q6kW_vT0, q6kW_vT1         = 40, 41
	q6kW_vT2, q6kW_vT3         = 42, 43
	q6kW_vT4, q6kW_vT5         = 44, 45
	q6kW_vT6, q6kW_vT7         = 46, 47
	q6kW_vLid                  = 48
	q6kW_vQLOff, q6kW_vQHOff   = 49, 50
	q6kW_vScOff, q6kW_vIsShift = 51, 52
	q6kW_vIsShift16, q6kW_vMsk = 53, 54
	q6kW_vSmWrW, q6kW_vSmWrX   = 55, 56
	q6kW_vXOff, q6kW_vRdOff    = 57, 58
)

func emitQ6KWMMAPrologueOffsets(a *rdna4.Asm) {
	a.VLshrrevB32(q6kW_vT1, rdna4.SImm(5), q6kW_vLid)
	a.VReadLaneB32(q6kW_sSubID, q6kW_vT1, rdna4.SImm(0))
	a.VAndB32(q6kW_vT0, rdna4.SImm(31), q6kW_vLid)

	a.VLshrrevB32(q6kW_vT2, rdna4.SImm(3), q6kW_vT0)
	a.VAndB32(q6kW_vT3, rdna4.SImm(7), q6kW_vT0)
	a.VLshrrevB32(q6kW_vT4, rdna4.SImm(2), q6kW_vT3)
	a.VLshlrevB32(q6kW_vIsShift, rdna4.SImm(3), q6kW_vT4)
	a.VAddNcU32(q6kW_vIsShift16, rdna4.SImm(16), q6kW_vIsShift)
	a.VLshlrevB32(q6kW_vRowLocal, rdna4.SImm(2), q6kW_vT1)
	a.VAddNcU32(q6kW_vRowLocal, rdna4.VReg(q6kW_vRowLocal), q6kW_vT2)

	a.VLshlrevB32(q6kW_vT5, rdna4.SImm(3), q6kW_vT3)
	a.VMadU32U24Lit(q6kW_vSmWrW, rdna4.VReg(q6kW_vRowLocal), q6kW_rowStride, rdna4.VReg(q6kW_vT5))
	a.VAddNcU32Lit(q6kW_vSmWrW, uint32(q6kW_ldsWBase), q6kW_vSmWrW)

	a.VLshrrevB32(q6kW_vT1, rdna4.SImm(3), q6kW_vLid)
	a.VAndB32(q6kW_vT2, rdna4.SImm(7), q6kW_vLid)
	a.VCmpGtU32(q6kW_sBatchT, q6kW_vT1)
	a.SMovB32(q6kW_sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(q6kW_vXOff, rdna4.VReg(q6kW_vT1), q6kW_sCols)
	a.VLshlrevB32(q6kW_vT6, rdna4.SImm(4), q6kW_vT2)
	a.VAddNcU32(q6kW_vXOff, rdna4.VReg(q6kW_vXOff), q6kW_vT6)
	a.VLshlrevB32(q6kW_vXOff, rdna4.SImm(2), q6kW_vXOff)

	a.VLshlrevB32(q6kW_vT6, rdna4.SImm(5), q6kW_vT2)
	a.VMadU32U24Lit(q6kW_vSmWrX, rdna4.VReg(q6kW_vT1), q6kW_rowStride, rdna4.VReg(q6kW_vT6))

	emitQ6KWMMAZeroXPad(a, "skip_x_zero")

	a.VAndB32(q6kW_vT3, rdna4.SImm(15), q6kW_vT0)
	a.VLshrrevB32(q6kW_vT2, rdna4.SImm(4), q6kW_vT0)
	a.VLshlrevB32(q6kW_vT2, rdna4.SImm(4), q6kW_vT2)
	a.SLshlB32(q6kW_sTmp0, q6kW_sSubID, rdna4.SImm(6))
	a.VAddNcU32(q6kW_vT2, q6kW_sTmp0, q6kW_vT2)
	a.VMadU32U24Lit(q6kW_vRdOff, rdna4.VReg(q6kW_vT3), q6kW_rowStride, rdna4.VReg(q6kW_vT2))
}

func emitQ6KWMMAZeroXPad(a *rdna4.Asm, label string) {
	a.SNotB32(q6kW_sTmp0, q6kW_sTOkMask)
	a.SAndSaveExecB32(q6kW_sSaveExec, q6kW_sTmp0)
	a.SCBranchExecZ(label)
	a.VMovB32(q6kW_vPingA+0, rdna4.SImm(0))
	a.VMovB32(q6kW_vPingA+1, rdna4.SImm(0))
	a.VMovB32(q6kW_vPingA+2, rdna4.SImm(0))
	a.VMovB32(q6kW_vPingA+3, rdna4.SImm(0))
	a.SClause(1)
	a.DSStoreB128(q6kW_vSmWrX, q6kW_vPingA, 0)
	a.DSStoreB128(q6kW_vSmWrX, q6kW_vPingA, 16)
	a.Label(label)
	a.SMovB32(rdna4.RegExecLo, q6kW_sSaveExec)
}

func emitQ6KWMMALoadBlock256(a *rdna4.Asm) {
	a.SClause(4)
	a.GlobalLoadB128(q6kW_vQL, q6kW_vQLOff, q6kW_sQLLo, 0)
	a.GlobalLoadB64(q6kW_vQH, q6kW_vQHOff, q6kW_sQHLo, 0)
	a.GlobalLoadB32(q6kW_vScRaw+0, q6kW_vScOff, q6kW_sScLo, 0)
	a.GlobalLoadB32(q6kW_vScRaw+1, q6kW_vScOff, q6kW_sScLo, 8)
	a.GlobalLoadU16(q6kW_vD, q6kW_vIsShift, q6kW_sDLo, 0)
}

func emitQ6KWMMAEvalHalf(a *rdna4.Asm, h uint32) {
	tag := fmt.Sprintf("h%d", h)
	a.SAndSaveExecB32(q6kW_sSaveExec, q6kW_sTOkMask)
	a.SCBranchExecZ(tag + "_sk_xld")
	a.SClause(3)
	a.GlobalLoadB128(q6kW_vPongA+0, q6kW_vXOff, q6kW_sCurXLo, 0)
	a.GlobalLoadB128(q6kW_vPongB+0, q6kW_vXOff, q6kW_sCurXLo, 16)
	a.GlobalLoadB128(q6kW_vPingA+0, q6kW_vXOff, q6kW_sCurXLo, 32)
	a.GlobalLoadB128(q6kW_vPingB+0, q6kW_vXOff, q6kW_sCurXLo, 48)
	a.Label(tag + "_sk_xld")
	a.SMovB32(rdna4.RegExecLo, q6kW_sSaveExec)
	a.SAddCoU32Lit(q6kW_sCurXLo, q6kW_sCurXLo, 512)
	a.SAddCoCiU32(q6kW_sCurXHi, q6kW_sCurXHi, rdna4.SImm(0))

	scR := q6kW_vScRaw + h
	a.VBfeI32(q6kW_vSc+0, rdna4.VReg(scR), rdna4.SImm(0), rdna4.SImm(8))
	a.VBfeI32(q6kW_vSc+1, rdna4.VReg(scR), rdna4.SImm(8), rdna4.SImm(8))
	a.VBfeI32(q6kW_vSc+2, rdna4.VReg(scR), rdna4.SImm(16), rdna4.SImm(8))
	a.VBfeI32(q6kW_vSc+3, rdna4.VReg(scR), rdna4.SImm(24), rdna4.SImm(8))
	for i := range uint32(4) {
		a.VCvtF32I32(q6kW_vSc+i, rdna4.VReg(q6kW_vSc+i))
	}
	a.VDualMulF32(q6kW_vSc+0, rdna4.VReg(q6kW_vD), q6kW_vSc+0, q6kW_vSc+1, rdna4.VReg(q6kW_vD), q6kW_vSc+1)
	a.VDualMulF32(q6kW_vSc+2, rdna4.VReg(q6kW_vD), q6kW_vSc+2, q6kW_vSc+3, rdna4.VReg(q6kW_vD), q6kW_vSc+3)

	ql0R, ql32R, qhR := q6kW_vQL+h*2, q6kW_vQL+h*2+1, q6kW_vQH+h
	for quad := range uint32(4) {
		qlReg := ql0R
		if quad&1 == 1 {
			qlReg = ql32R
		}
		hiNib := quad >= 2
		qhBit := quad * 2
		for k := range uint32(4) {
			sh := k * 8
			if hiNib {
				a.VBfeU32(q6kW_vT4, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
			} else {
				a.VBfeU32(q6kW_vT4, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
			}
			a.VBfeU32(q6kW_vT5, rdna4.VReg(qhR), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
			a.VLshlAddU32(q6kW_vT4, rdna4.VReg(q6kW_vT5), rdna4.SImm(4), rdna4.VReg(q6kW_vT4))
			a.VCvtF32U32(q6kW_vT0+k, rdna4.VReg(q6kW_vT4))
		}
		a.VDualAddF32(q6kW_vT0+0, q6kW_sNeg32, q6kW_vT0+0, q6kW_vT0+1, q6kW_sNeg32, q6kW_vT0+1)
		a.VDualAddF32(q6kW_vT0+2, q6kW_sNeg32, q6kW_vT0+2, q6kW_vT0+3, q6kW_sNeg32, q6kW_vT0+3)
		a.VDualMulF32(q6kW_vT0+0, rdna4.VReg(q6kW_vSc+quad), q6kW_vT0+0, q6kW_vT0+1, rdna4.VReg(q6kW_vSc+quad), q6kW_vT0+1)
		a.VDualMulF32(q6kW_vT0+2, rdna4.VReg(q6kW_vSc+quad), q6kW_vT0+2, q6kW_vT0+3, rdna4.VReg(q6kW_vSc+quad), q6kW_vT0+3)
		a.VCvtPkRtzF16F32(q6kW_vT6, rdna4.VReg(q6kW_vT0), q6kW_vT1)
		a.VCvtPkRtzF16F32(q6kW_vT7, rdna4.VReg(q6kW_vT2), q6kW_vT3)
		a.DSStoreB64(q6kW_vSmWrW, q6kW_vT6, uint16(quad*64))
	}

	if h == 1 {
		a.SAddCoU32(q6kW_sB, q6kW_sB, rdna4.SImm(1))
		a.SAddCoU32Lit(q6kW_sQLLo, q6kW_sQLLo, 128)
		a.SAddCoCiU32(q6kW_sQLHi, q6kW_sQLHi, rdna4.SImm(0))
		a.SAddCoU32Lit(q6kW_sQHLo, q6kW_sQHLo, 64)
		a.SAddCoCiU32(q6kW_sQHHi, q6kW_sQHHi, rdna4.SImm(0))
		a.SAddCoU32Lit(q6kW_sScLo, q6kW_sScLo, 16)
		a.SAddCoCiU32(q6kW_sScHi, q6kW_sScHi, rdna4.SImm(0))
		a.SAddCoU32Lit(q6kW_sDLo, q6kW_sDLo, 2)
		a.SAddCoCiU32(q6kW_sDHi, q6kW_sDHi, rdna4.SImm(0))
		a.SCmpLtU32(q6kW_sB, q6kW_sNb)
		a.SCSelectB32(q6kW_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
		a.SCBranchSCC0("skip_b_pref")
		emitQ6KWMMALoadBlock256(a)
		a.Label("skip_b_pref")
	}

	emitQ6KWMMAStoreXAndRun(a, h, tag)
}

func emitQ6KWMMAStoreXAndRun(a *rdna4.Asm, h uint32, tag string) {
	a.SAndSaveExecB32(q6kW_sSaveExec, q6kW_sTOkMask)
	a.SCBranchExecZ(tag + "_sk_xst")
	if h == 1 {
		a.SCmpEqU32(q6kW_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("h1_xw0")
		a.SWaitLoadCnt(5)
		a.SBranch("h1_xwd")
		a.Label("h1_xw0")
		a.SWaitLoadCnt(0)
		a.Label("h1_xwd")
	} else {
		a.SWaitLoadCnt(0)
	}
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q6kW_vT0+p, rdna4.VReg(q6kW_vPongA+p*2), q6kW_vPongA+p*2+1)
	}
	a.DSStoreB128(q6kW_vSmWrX, q6kW_vT0, 0)
	for p := range uint32(4) {
		a.VCvtPkRtzF16F32(q6kW_vT0+p, rdna4.VReg(q6kW_vPingA+p*2), q6kW_vPingA+p*2+1)
	}
	a.DSStoreB128(q6kW_vSmWrX, q6kW_vT0, 16)
	a.Label(tag + "_sk_xst")
	a.SMovB32(rdna4.RegExecLo, q6kW_sSaveExec)

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(3)
	a.DSLoadB128(q6kW_vPingA, q6kW_vRdOff, q6kW_ldsWBase+0)
	a.DSLoadB128(q6kW_vPingB, q6kW_vRdOff, q6kW_ldsXBase+0)
	a.DSLoadB128(q6kW_vPongA, q6kW_vRdOff, q6kW_ldsWBase+32)
	a.DSLoadB128(q6kW_vPongB, q6kW_vRdOff, q6kW_ldsXBase+32)
	a.SWaitDSCnt(2)
	a.VWmmaF16F32(0, q6kW_vPingA, q6kW_vPingB, 0)
	a.SWaitDSCnt(0)
	a.SBarrierSignal()
	a.VWmmaF16F32(0, q6kW_vPongA, q6kW_vPongB, 0)
	a.SBarrierWait()
}

func emitQ6KWMMAEpilogue(a *rdna4.Asm) {
	a.VAndB32(q6kW_vT0, rdna4.SImm(31), q6kW_vLid)
	a.VLshlrevB32(q6kW_vT1, rdna4.SImm(5), q6kW_vT0)
	a.SCmpEqU32(q6kW_sSubID, rdna4.SImm(0))
	a.SCBranchSCC1("red_wave0")
	a.SSubCoU32(q6kW_sTmp0, q6kW_sSubID, rdna4.SImm(1))
	a.SLshlB32(q6kW_sTmp0, q6kW_sTmp0, rdna4.SImm(10))
	a.VAddNcU32(q6kW_vT2, q6kW_sTmp0, q6kW_vT1)
	a.SClause(1)
	a.DSStoreB128(q6kW_vT2, 0, 0)
	a.DSStoreB128(q6kW_vT2, 4, 16)
	a.Label("red_wave0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(q6kW_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tile_epilog_done")

	a.SClause(5)
	a.DSLoadB128(q6kW_vPingA+0, q6kW_vT1, 0)
	a.DSLoadB128(q6kW_vPingA+4, q6kW_vT1, 16)
	a.DSLoadB128(q6kW_vPongA+0, q6kW_vT1, 1024)
	a.DSLoadB128(q6kW_vPongA+4, q6kW_vT1, 1040)
	a.DSLoadB128(q6kW_vQL+0, q6kW_vT1, 2048)
	a.DSLoadB128(q6kW_vQL+4, q6kW_vT1, 2064)
	a.SWaitDSCnt(0)
	for e := range uint32(8) {
		a.VAddF32(e, rdna4.VReg(e), q6kW_vPingA+e)
		a.VAddF32(q6kW_vPongA+e, rdna4.VReg(q6kW_vPongA+e), q6kW_vQL+e)
		a.VAddF32(e, rdna4.VReg(e), q6kW_vPongA+e)
		a.VMulF32(e, q6kW_sScale, e)
	}

	a.VAndB32(q6kW_vT2, rdna4.SImm(15), q6kW_vT0)
	a.VLshrrevB32(q6kW_vT3, rdna4.SImm(4), q6kW_vT0)
	a.VLshlrevB32(q6kW_vT3, rdna4.SImm(3), q6kW_vT3)
	a.VAddNcU32(q6kW_vT3, q6kW_sTileRowBase, q6kW_vT3)

	a.VCmpGtU32(q6kW_sBatchT, q6kW_vT2)
	a.SAndSaveExecB32(q6kW_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tile_epilog_restore")
	a.VMulLoU32(q6kW_vT4, rdna4.VReg(q6kW_vT2), q6kW_sRowsBytes)
	for e := range uint32(8) {
		a.VAddNcU32(q6kW_vT1, rdna4.SImm(e), q6kW_vT3)
		a.VCmpGtU32(q6kW_sRows, q6kW_vT1)
		a.SAndSaveExecB32(q6kW_sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))
		a.VLshlrevB32(q6kW_vT2, rdna4.SImm(2), q6kW_vT1)
		a.VAddNcU32(q6kW_vT2, rdna4.VReg(q6kW_vT4), q6kW_vT2)
		a.SCmpEqU32(q6kW_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("y_ow_%d", e))
		a.GlobalLoadB32(q6kW_vT0, q6kW_vT2, q6kW_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(e, rdna4.VReg(e), q6kW_vT0)
		a.Label(fmt.Sprintf("y_ow_%d", e))
		a.GlobalStoreB32(q6kW_vT2, e, q6kW_sYLo, 0)
		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, q6kW_sTmp0)
	}
	a.Label("tile_epilog_restore")
	a.SMovB32(rdna4.RegExecLo, q6kW_sSaveExec)
	a.Label("tile_epilog_done")
}

// BuildMatVecQ6KCoopWMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q6_K Row-Local 128-bit SoA weights across
// BatchT in 1..16. Requires cols % 256 == 0. Grid = (ceil(Rows/rowsPerWG), 1, 1), localX = 128.
func BuildMatVecQ6KCoopWMMARawSpec(name string, rowsPerWG uint32) rdna4.KernelSpec {
	if rowsPerWG == 0 || rowsPerWG%16 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopWMMARawSpec: rowsPerWG=%d must be multiple of 16", rowsPerWG))
	}
	numTiles := rowsPerWG / 16
	a := rdna4.NewAsm()
	a.VMovB32(q6kW_vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q6kW_sWLo, 0, 0x00)
	a.SLoadB64(q6kW_sYLo, 0, 0x10)
	a.SLoadB128(q6kW_sRows, 0, 0x28)
	a.SLoadB32(q6kW_sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(q6kW_sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(q6kW_sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(q6kW_sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SMulI32Lit(q6kW_sWgRowBase, 2, rowsPerWG)
	a.SCmpGeU32(q6kW_sWgRowBase, q6kW_sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(q6kW_sNb, q6kW_sCols, rdna4.SImm(8))
	a.SCmpEqU32(q6kW_sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(q6kW_sRowBytes, q6kW_sNb, 210)
	a.SLshlB32(q6kW_sRowsBytes, q6kW_sRows, rdna4.SImm(2))
	a.SMovB32Lit(q6kW_sNeg32, 0xC2000000)

	emitQ6KWMMAPrologueOffsets(a)

	a.SMovB32(q6kW_sTileIdx, rdna4.SImm(0))
	a.SMovB32(q6kW_sTileRowBase, q6kW_sWgRowBase)
	a.Label("tile_loop")
	a.SCmpGeU32(q6kW_sTileRowBase, q6kW_sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(q6kW_sRowMaxInTile, q6kW_sRows, q6kW_sTileRowBase)
	a.SMinU32(q6kW_sRowMaxInTile, q6kW_sRowMaxInTile, rdna4.SImm(16))
	a.SSubCoU32(q6kW_sRowMaxInTile, q6kW_sRowMaxInTile, rdna4.SImm(1))
	a.VCmpGeU32(q6kW_sRowMaxInTile, q6kW_vRowLocal)
	a.VCndMaskB32E64(q6kW_vMsk, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)

	a.SLshlB32(q6kW_sQHPlane, q6kW_sNb, rdna4.SImm(7))
	a.SMulI32Lit(q6kW_sScPlane, q6kW_sNb, 192)
	a.SMulI32Lit(q6kW_sDPlane, q6kW_sNb, 208)

	a.VMinU32(q6kW_vT1, q6kW_sRowMaxInTile, q6kW_vRowLocal)
	a.VMulLoU32(q6kW_vIsShift, rdna4.VReg(q6kW_vT1), q6kW_sRowBytes)
	a.VAndB32(q6kW_vT3, rdna4.SImm(7), q6kW_vLid)
	a.VLshlrevB32(q6kW_vT4, rdna4.SImm(4), q6kW_vT3)
	a.VAddNcU32(q6kW_vQLOff, rdna4.VReg(q6kW_vIsShift), q6kW_vT4)
	a.VLshlrevB32(q6kW_vT4, rdna4.SImm(3), q6kW_vT3)
	a.VAddNcU32(q6kW_vQHOff, rdna4.VReg(q6kW_vIsShift), q6kW_vT4)
	a.VLshrrevB32(q6kW_vT4, rdna4.SImm(2), q6kW_vT3)
	a.VLshlrevB32(q6kW_vT4, rdna4.SImm(2), q6kW_vT4)
	a.VAddNcU32(q6kW_vScOff, rdna4.VReg(q6kW_vIsShift), q6kW_vT4)

	emitQ6KRowPtr(a, q6kRowPtrArgs{
		sWLo: q6kW_sWLo, sWHi: q6kW_sWHi, sRowIdx: q6kW_sTileRowBase, sRowBytes: q6kW_sRowBytes,
		sRowLo: q6kW_sQLLo, sRowHi: q6kW_sQLHi, sTmp0: q6kW_sTmp0, sTmp1: q6kW_sTmp1,
	})
	a.SAddCoU32(q6kW_sQHLo, q6kW_sQLLo, q6kW_sQHPlane)
	a.SAddCoCiU32(q6kW_sQHHi, q6kW_sQLHi, rdna4.SImm(0))
	a.SAddCoU32(q6kW_sScLo, q6kW_sQLLo, q6kW_sScPlane)
	a.SAddCoCiU32(q6kW_sScHi, q6kW_sQLHi, rdna4.SImm(0))
	a.SAddCoU32(q6kW_sDLo, q6kW_sQLLo, q6kW_sDPlane)
	a.SAddCoCiU32(q6kW_sDHi, q6kW_sQLHi, rdna4.SImm(0))

	a.SMovB32(q6kW_sCurXLo, q6kW_sXLo)
	a.SMovB32(q6kW_sCurXHi, q6kW_sXHi)
	a.SMovB32(q6kW_sB, rdna4.SImm(0))
	for r := range uint32(8) {
		a.VMovB32(r, rdna4.SImm(0))
	}
	emitQ6KWMMALoadBlock256(a)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(q6kW_vD, rdna4.VReg(q6kW_vD), false)
	a.VAndB32(q6kW_vD, rdna4.VReg(q6kW_vMsk), q6kW_vD)

	a.Label("b_loop")
	emitQ6KWMMAEvalHalf(a, 0)
	emitQ6KWMMAEvalHalf(a, 1)
	a.SCmpEqU32(q6kW_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("b_done")
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(q6kW_vD, rdna4.VReg(q6kW_vD), false)
	a.VAndB32(q6kW_vD, rdna4.VReg(q6kW_vMsk), q6kW_vD)
	a.SBranch("b_loop")

	a.Label("b_done")
	emitQ6KWMMAEpilogue(a)
	if numTiles > 1 {
		a.SAddCoU32(q6kW_sTileIdx, q6kW_sTileIdx, rdna4.SImm(1))
		a.SCmpLtU32(q6kW_sTileIdx, rdna4.SImm(numTiles))
		a.SCBranchSCC0("all_done")
		a.SBarrier()
		emitQ6KWMMAZeroXPad(a, "skip_x_zero2")
		a.SWaitDSCnt(0)
		a.SAddCoU32(q6kW_sTileRowBase, q6kW_sTileRowBase, rdna4.SImm(16))
		a.SBranch("tile_loop")
	}

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
	return finalizeMatVecQ6KSpec(name, a, 64, 48, 8448, true)
}
