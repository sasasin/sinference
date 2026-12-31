package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	gf16LocalX    uint32 = 256
	gf16SmStrideB uint32 = 80
	gf16LdsA      uint16 = 0
	gf16LdsB      uint16 = 128 * uint16(gf16SmStrideB)
	gf16LdsBytes  uint32 = 256 * gf16SmStrideB

	gf16_sWgX          = 2
	gf16_sWgY          = 3
	gf16_sXLo          = 4
	gf16_sXHi          = 5
	gf16_sWLo          = 6
	gf16_sWHi          = 7
	gf16_sYLo          = 8
	gf16_sYHi          = 9
	gf16_sY2Lo         = 10
	gf16_sY2Hi         = 11
	gf16_sM            = 12
	gf16_sN            = 13
	gf16_sK            = 14
	gf16_sGScale       = 15
	gf16_sFlags        = 16
	gf16_sGridN        = 17
	gf16_sGridM        = 18
	gf16_sTileM        = 19
	gf16_sTileN        = 20
	gf16_sKBytes       = 21
	gf16_sKNextB       = 22
	gf16_sSubID        = 23
	gf16_sSubMBase     = 24
	gf16_sSubNBase     = 25
	gf16_sTmp0         = 26
	gf16_sTmp1         = 27
	gf16_sTmp2         = 28
	gf16_sSaveExec     = 29
	gf16_sSaveExec2    = 30
	gf16_sFQuarter     = 31
	gf16_sFNegLog2E    = 32
	gf16_sYRowBytes    = 33
	gf16_sXPtrLo       = 34
	gf16_sXPtrHi       = 35
	gf16_sWPtrLo       = 36
	gf16_sWPtrHi       = 37
	gf16_sYPtrLo       = 38
	gf16_sYPtrHi       = 39
	gf16_sY2PtrLo      = 40
	gf16_sY2PtrHi      = 41
	gf16_sIsSiLU       = 42
	gf16_sRowScTileOff = 43
	gf16_sEvenMask     = 44

	gf16_vC      = 0
	gf16_vPrefA0 = 64
	gf16_vPrefA1 = 68
	gf16_vPrefB0 = 72
	gf16_vPrefB1 = 76
	gf16_vB0     = 80
	gf16_vB1     = 84
	gf16_vA0     = 88
	gf16_vA1     = 92
	gf16_vB0Nxt  = 96
	gf16_vB1Nxt  = 100
	gf16_vLid    = 104
	gf16_vSmWr   = 105
	gf16_vSmRdA  = 106
	gf16_vSmRdB  = 107
	gf16_vXOff0  = 108
	gf16_vXOff1  = 109
	gf16_vWOff0  = 110
	gf16_vWOff1  = 111
	gf16_vM0Mask = 112
	gf16_vM1Mask = 113
	gf16_vN0Mask = 114
	gf16_vN1Mask = 115
	gf16_vT0     = 116
	gf16_vT1     = 117
	gf16_vT2     = 118
	gf16_vT3     = 119
)

func emitGemmFP16Prologue(a *rdna4.Asm) {
	a.VMovB32(gf16_vLid, rdna4.VReg(0))
	a.SMovB32(gf16_sWgX, rdna4.RegTTmp9)
	a.SMovB32(gf16_sWgY, rdna4.RegTTmp7)
	a.SLoadB128(gf16_sXLo, 0, 0x00)
	a.SLoadB128(gf16_sYLo, 0, 0x10)
	a.SLoadB128(gf16_sM, 0, 0x20)
	a.SLoadB32(gf16_sFlags, 0, 0x30)
	a.SWaitKMCnt(0)
	a.SCmpEqU32(gf16_sM, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(gf16_sN, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(gf16_sK, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SAddCoU32Lit(gf16_sGridN, gf16_sN, 127)
	a.SLshrB32(gf16_sGridN, gf16_sGridN, rdna4.SImm(7))
	a.SAddCoU32Lit(gf16_sGridM, gf16_sM, 127)
	a.SLshrB32(gf16_sGridM, gf16_sGridM, rdna4.SImm(7))
	a.SCmpGeU32(gf16_sWgX, gf16_sGridN)
	a.SCBranchSCC1("early_exit")
	a.SCmpGeU32(gf16_sWgY, gf16_sGridM)
	a.SCBranchSCC1("early_exit")
	a.SAndB32Lit(gf16_sTmp0, gf16_sWgY, 0xFFFFFFF8)
	a.SAddCoU32(gf16_sTmp1, gf16_sTmp0, rdna4.SImm(8))
	a.SCmpGtU32(gf16_sTmp1, gf16_sGridM)
	a.SCBranchSCC1("swiz_tail")
	a.SAndB32(gf16_sTmp2, gf16_sWgY, rdna4.SImm(7))
	a.SMulI32(gf16_sTmp2, gf16_sTmp2, gf16_sGridN)
	a.SAddCoU32(gf16_sTmp2, gf16_sTmp2, gf16_sWgX)
	a.SAndB32(gf16_sTmp1, gf16_sTmp2, rdna4.SImm(7))
	a.SAddCoU32(gf16_sTileM, gf16_sTmp0, gf16_sTmp1)
	a.SLshrB32(gf16_sTileN, gf16_sTmp2, rdna4.SImm(3))
	a.SBranch("swiz_done")
	a.Label("swiz_tail")
	a.SMovB32(gf16_sTileM, gf16_sWgY)
	a.SMovB32(gf16_sTileN, gf16_sWgX)
	a.Label("swiz_done")
	a.SLshlB32(gf16_sTileM, gf16_sTileM, rdna4.SImm(7))
	a.SLshlB32(gf16_sTileN, gf16_sTileN, rdna4.SImm(7))
	a.SLshlB32(gf16_sKBytes, gf16_sK, rdna4.SImm(1))
}

func emitGemmFP16CoordsAndPrologueLoad(a *rdna4.Asm) {
	a.VLshrrevB32(gf16_vT0, rdna4.SImm(5), gf16_vLid)
	a.VReadLaneB32(gf16_sSubID, gf16_vT0, rdna4.SImm(0))
	a.SLshrB32(gf16_sSubMBase, gf16_sSubID, rdna4.SImm(2))
	a.SLshlB32(gf16_sSubMBase, gf16_sSubMBase, rdna4.SImm(6))
	a.SAndB32(gf16_sSubNBase, gf16_sSubID, rdna4.SImm(3))
	a.SLshlB32(gf16_sSubNBase, gf16_sSubNBase, rdna4.SImm(5))
	a.SMulI32(gf16_sTmp0, gf16_sTileM, gf16_sKBytes)
	a.SMulHiU32(gf16_sTmp1, gf16_sTileM, gf16_sKBytes)
	a.SAddCoU32(gf16_sXPtrLo, gf16_sXLo, gf16_sTmp0)
	a.SAddCoCiU32(gf16_sXPtrHi, gf16_sXHi, gf16_sTmp1)
	a.SMulI32(gf16_sTmp0, gf16_sTileN, gf16_sKBytes)
	a.SMulHiU32(gf16_sTmp1, gf16_sTileN, gf16_sKBytes)
	a.SAddCoU32(gf16_sWPtrLo, gf16_sWLo, gf16_sTmp0)
	a.SAddCoCiU32(gf16_sWPtrHi, gf16_sWHi, gf16_sTmp1)
	a.VLshrrevB32(gf16_vT0, rdna4.SImm(2), gf16_vLid)
	a.VAndB32(gf16_vT1, rdna4.SImm(3), gf16_vLid)
	a.VLshlrevB32(gf16_vT1, rdna4.SImm(4), gf16_vT1)
	a.VMadU32U24Lit(gf16_vSmWr, rdna4.VReg(gf16_vT0), gf16SmStrideB, rdna4.VReg(gf16_vT1))
	a.VAddNcU32(gf16_vT2, gf16_sTileM, gf16_vT0)
	a.VCmpGtU32(gf16_sM, gf16_vT2)
	a.VCndMaskB32E64(gf16_vM0Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(gf16_vT2, rdna4.VReg(gf16_vM0Mask), gf16_vT0)
	a.VMulLoU32(gf16_vXOff0, rdna4.VReg(gf16_vT2), gf16_sKBytes)
	a.VAddNcU32(gf16_vXOff0, rdna4.VReg(gf16_vXOff0), gf16_vT1)
	a.VAddNcU32(gf16_vT3, rdna4.SImm(64), gf16_vT0)
	a.VAddNcU32(gf16_vT2, gf16_sTileM, gf16_vT3)
	a.VCmpGtU32(gf16_sM, gf16_vT2)
	a.VCndMaskB32E64(gf16_vM1Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(gf16_vT2, rdna4.VReg(gf16_vM1Mask), gf16_vT3)
	a.VMulLoU32(gf16_vXOff1, rdna4.VReg(gf16_vT2), gf16_sKBytes)
	a.VAddNcU32(gf16_vXOff1, rdna4.VReg(gf16_vXOff1), gf16_vT1)
	a.VAddNcU32(gf16_vT2, gf16_sTileN, gf16_vT0)
	a.VCmpGtU32(gf16_sN, gf16_vT2)
	a.VCndMaskB32E64(gf16_vN0Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(gf16_vT2, rdna4.VReg(gf16_vN0Mask), gf16_vT0)
	a.VMulLoU32(gf16_vWOff0, rdna4.VReg(gf16_vT2), gf16_sKBytes)
	a.VAddNcU32(gf16_vWOff0, rdna4.VReg(gf16_vWOff0), gf16_vT1)
	a.VAddNcU32(gf16_vT2, gf16_sTileN, gf16_vT3)
	a.VCmpGtU32(gf16_sN, gf16_vT2)
	a.VCndMaskB32E64(gf16_vN1Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(gf16_vT2, rdna4.VReg(gf16_vN1Mask), gf16_vT3)
	a.VMulLoU32(gf16_vWOff1, rdna4.VReg(gf16_vT2), gf16_sKBytes)
	a.VAddNcU32(gf16_vWOff1, rdna4.VReg(gf16_vWOff1), gf16_vT1)
	a.SClause(3)
	a.GlobalLoadB128(gf16_vPrefA0, gf16_vXOff0, gf16_sXPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefA1, gf16_vXOff1, gf16_sXPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefB0, gf16_vWOff0, gf16_sWPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefB1, gf16_vWOff1, gf16_sWPtrLo, 0)
	a.VAndB32(gf16_vT0, rdna4.SImm(15), gf16_vLid)
	a.VLshrrevB32(gf16_vT1, rdna4.SImm(4), gf16_vLid)
	a.VAndB32(gf16_vT1, rdna4.SImm(1), gf16_vT1)
	a.VLshlrevB32(gf16_vT1, rdna4.SImm(4), gf16_vT1)
	a.VAddNcU32(gf16_vT2, gf16_sSubMBase, gf16_vT0)
	a.VMadU32U24Lit(gf16_vSmRdA, rdna4.VReg(gf16_vT2), gf16SmStrideB, rdna4.VReg(gf16_vT1))
	a.VAddNcU32(gf16_vT2, gf16_sSubNBase, gf16_vT0)
	a.VMadU32U24Lit(gf16_vSmRdB, rdna4.VReg(gf16_vT2), gf16SmStrideB, rdna4.VReg(gf16_vT1))
	a.VAddNcU32Lit(gf16_vSmRdB, uint32(gf16LdsB), gf16_vSmRdB)
	for r := range uint32(64) {
		a.VMovB32(gf16_vC+r, rdna4.SImm(0))
	}
}

func emitGemmFP16Commit(a *rdna4.Asm) {
	for i := range uint32(4) {
		a.VAndB32(gf16_vPrefA0+i, rdna4.VReg(gf16_vM0Mask), gf16_vPrefA0+i)
		a.VAndB32(gf16_vPrefA1+i, rdna4.VReg(gf16_vM1Mask), gf16_vPrefA1+i)
		a.VAndB32(gf16_vPrefB0+i, rdna4.VReg(gf16_vN0Mask), gf16_vPrefB0+i)
		a.VAndB32(gf16_vPrefB1+i, rdna4.VReg(gf16_vN1Mask), gf16_vPrefB1+i)
	}
	a.SClause(3)
	a.DSStoreB128(gf16_vSmWr, gf16_vPrefA0, gf16LdsA)
	a.DSStoreB128(gf16_vSmWr, gf16_vPrefA1, gf16LdsA+uint16(64*gf16SmStrideB))
	a.DSStoreB128(gf16_vSmWr, gf16_vPrefB0, gf16LdsB)
	a.DSStoreB128(gf16_vSmWr, gf16_vPrefB1, gf16LdsB+uint16(64*gf16SmStrideB))
}

func emitGemmFP16WMMA16(a *rdna4.Asm, doSplitBarrier bool) {
	a.SClause(3)
	a.DSLoadB128(gf16_vB0, gf16_vSmRdB, 0)
	a.DSLoadB128(gf16_vB1, gf16_vSmRdB, uint16(16*gf16SmStrideB))
	a.DSLoadB128(gf16_vA0, gf16_vSmRdA, 0)
	a.DSLoadB128(gf16_vA1, gf16_vSmRdA, uint16(16*gf16SmStrideB))
	a.SWaitDSCnt(1)
	a.VWmmaF16F32(gf16_vC+0, gf16_vA0, gf16_vB0, gf16_vC+0)
	a.VWmmaF16F32(gf16_vC+8, gf16_vA0, gf16_vB1, gf16_vC+8)
	a.DSLoadB128(gf16_vA0, gf16_vSmRdA, uint16(32*gf16SmStrideB))
	a.SWaitDSCnt(1)
	a.VWmmaF16F32(gf16_vC+16, gf16_vA1, gf16_vB0, gf16_vC+16)
	a.VWmmaF16F32(gf16_vC+24, gf16_vA1, gf16_vB1, gf16_vC+24)
	a.SClause(2)
	a.DSLoadB128(gf16_vA1, gf16_vSmRdA, uint16(48*gf16SmStrideB))
	a.DSLoadB128(gf16_vB0Nxt, gf16_vSmRdB, 32)
	a.DSLoadB128(gf16_vB1Nxt, gf16_vSmRdB, uint16(16*gf16SmStrideB)+32)
	a.SWaitDSCnt(3)
	a.VWmmaF16F32(gf16_vC+32, gf16_vA0, gf16_vB0, gf16_vC+32)
	a.VWmmaF16F32(gf16_vC+40, gf16_vA0, gf16_vB1, gf16_vC+40)
	a.DSLoadB128(gf16_vA0, gf16_vSmRdA, 32)
	a.SWaitDSCnt(3)
	a.VWmmaF16F32(gf16_vC+48, gf16_vA1, gf16_vB0, gf16_vC+48)
	a.VWmmaF16F32(gf16_vC+56, gf16_vA1, gf16_vB1, gf16_vC+56)
	a.DSLoadB128(gf16_vA1, gf16_vSmRdA, uint16(16*gf16SmStrideB)+32)
	a.SWaitDSCnt(1)
	a.VWmmaF16F32(gf16_vC+0, gf16_vA0, gf16_vB0Nxt, gf16_vC+0)
	a.VWmmaF16F32(gf16_vC+8, gf16_vA0, gf16_vB1Nxt, gf16_vC+8)
	a.DSLoadB128(gf16_vA0, gf16_vSmRdA, uint16(32*gf16SmStrideB)+32)
	a.SWaitDSCnt(1)
	a.VWmmaF16F32(gf16_vC+16, gf16_vA1, gf16_vB0Nxt, gf16_vC+16)
	a.VWmmaF16F32(gf16_vC+24, gf16_vA1, gf16_vB1Nxt, gf16_vC+24)
	a.DSLoadB128(gf16_vA1, gf16_vSmRdA, uint16(48*gf16SmStrideB)+32)
	a.SWaitDSCnt(1)
	a.VWmmaF16F32(gf16_vC+32, gf16_vA0, gf16_vB0Nxt, gf16_vC+32)
	a.VWmmaF16F32(gf16_vC+40, gf16_vA0, gf16_vB1Nxt, gf16_vC+40)
	a.SWaitDSCnt(0)
	if doSplitBarrier {
		a.SBarrierSignal()
	}
	a.VWmmaF16F32(gf16_vC+48, gf16_vA1, gf16_vB0Nxt, gf16_vC+48)
	a.VWmmaF16F32(gf16_vC+56, gf16_vA1, gf16_vB1Nxt, gf16_vC+56)
	if doSplitBarrier {
		a.SBarrierWait()
	}
}

func emitGemmFP16KLoopAndScale(a *rdna4.Asm) {
	a.SWaitLoadCnt(0)
	emitGemmFP16Commit(a)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SMovB32(gf16_sKNextB, rdna4.SImm(64))
	a.SCmpGeU32(gf16_sKNextB, gf16_sKBytes)
	a.SCBranchSCC1("k_tail")
	a.Label("k_loop")
	a.SAddCoU32(gf16_sXPtrLo, gf16_sXPtrLo, rdna4.SImm(64))
	a.SAddCoCiU32(gf16_sXPtrHi, gf16_sXPtrHi, rdna4.SImm(0))
	a.SAddCoU32(gf16_sWPtrLo, gf16_sWPtrLo, rdna4.SImm(64))
	a.SAddCoCiU32(gf16_sWPtrHi, gf16_sWPtrHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128(gf16_vPrefA0, gf16_vXOff0, gf16_sXPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefA1, gf16_vXOff1, gf16_sXPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefB0, gf16_vWOff0, gf16_sWPtrLo, 0)
	a.GlobalLoadB128(gf16_vPrefB1, gf16_vWOff1, gf16_sWPtrLo, 0)
	emitGemmFP16WMMA16(a, true)
	a.SWaitLoadCnt(0)
	emitGemmFP16Commit(a)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(gf16_sKNextB, gf16_sKNextB, rdna4.SImm(64))
	a.SCmpLtU32(gf16_sKNextB, gf16_sKBytes)
	a.SCBranchSCC1("k_loop")
	a.Label("k_tail")
	emitGemmFP16WMMA16(a, false)
	a.SMovB32Lit(gf16_sFQuarter, 0x3E800000)
	a.SMovB32Lit(gf16_sFNegLog2E, 0xBFB8AA3B)
	a.SAndB32(gf16_sIsSiLU, gf16_sFlags, rdna4.SImm(2))
	a.SCmpEqU32(gf16_sIsSiLU, rdna4.SImm(0))
	a.SCBranchSCC1("epi_scale_only")
	for r := range uint32(64) {
		a.VMulF32(gf16_vC+r, gf16_sGScale, gf16_vC+r)
		a.VMulF32(gf16_vT0, gf16_sFQuarter, gf16_vC+r)
		a.VMulF32(gf16_vT1, gf16_sFNegLog2E, gf16_vT0)
		a.VExpF32(gf16_vT1, rdna4.VReg(gf16_vT1))
		a.VAddF32(gf16_vT1, rdna4.SFltPos1, gf16_vT1)
		a.VRcpF32(gf16_vT2, rdna4.VReg(gf16_vT1))
		a.VFmaF32Mod(gf16_vT3, rdna4.VReg(gf16_vT1), rdna4.VReg(gf16_vT2), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(gf16_vT2, rdna4.VReg(gf16_vT3), rdna4.VReg(gf16_vT2), rdna4.VReg(gf16_vT2))
		a.VMulF32(gf16_vC+r, rdna4.VReg(gf16_vT0), gf16_vT2)
	}
	a.SBranch("epi_scale_done")
	a.Label("epi_scale_only")
	for r := range uint32(64) {
		a.VMulF32(gf16_vC+r, gf16_sGScale, gf16_vC+r)
	}
	a.Label("epi_scale_done")
}

func emitGemmFP16SetYBase(a *rdna4.Asm, rowBytesSGPR uint32) {
	a.SMulI32(gf16_sTmp0, gf16_sTileM, rowBytesSGPR)
	a.SMulHiU32(gf16_sTmp1, gf16_sTileM, rowBytesSGPR)
	a.SAddCoU32(gf16_sYPtrLo, gf16_sYLo, gf16_sTmp0)
	a.SAddCoCiU32(gf16_sYPtrHi, gf16_sYHi, gf16_sTmp1)
}

func emitGemmFP16EpiDispatch(a *rdna4.Asm) {
	a.VAndB32(gf16_vB0+0, rdna4.SImm(15), gf16_vLid)
	a.VLshrrevB32(gf16_vB0+1, rdna4.SImm(4), gf16_vLid)
	a.VAndB32(gf16_vB0+1, rdna4.SImm(1), gf16_vB0+1)
	a.VLshlrevB32(gf16_vB0+1, rdna4.SImm(3), gf16_vB0+1)
	a.SAddCoU32(gf16_sTmp0, gf16_sTileN, gf16_sSubNBase)
	a.VAddNcU32(gf16_vB0+2, gf16_sTmp0, gf16_vB0+0)
	a.VAddNcU32(gf16_vB0+3, rdna4.SImm(16), gf16_vB0+2)
	a.VAddNcU32(gf16_vB1+0, gf16_sSubMBase, gf16_vB0+1)
	a.SSubCoU32(gf16_sRowScTileOff, gf16_sM, gf16_sTileM)
	a.SAndB32(gf16_sTmp0, gf16_sFlags, rdna4.SImm(32))
	a.SCmpLgU32(gf16_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_split48")
	a.SAndB32(gf16_sTmp0, gf16_sFlags, rdna4.SImm(20))
	a.SCmpEqU32(gf16_sTmp0, rdna4.SImm(20))
	a.SCBranchSCC1("mode_rowsc_f16")
	a.SAndB32(gf16_sTmp0, gf16_sFlags, rdna4.SImm(4))
	a.SCmpLgU32(gf16_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_outf16")
	a.SAndB32(gf16_sTmp0, gf16_sFlags, rdna4.SImm(16))
	a.SCmpLgU32(gf16_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_rowsc")
	a.SAndB32(gf16_sTmp0, gf16_sFlags, rdna4.SImm(1))
	a.SCmpLgU32(gf16_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_accum")
}

func emitGemmFP16ModeStd(a *rdna4.Asm, mode int) {
	pfx := [3]string{"m0", "m1", "m3"}[mode]
	shift := uint32(2)
	if mode == 2 {
		shift = 1
	}
	a.SLshlB32(gf16_sYRowBytes, gf16_sN, rdna4.SImm(shift))
	emitGemmFP16SetYBase(a, gf16_sYRowBytes)
	a.VLshlrevB32(gf16_vA0+0, rdna4.SImm(shift), gf16_vB0+2)
	a.VLshlrevB32(gf16_vA0+1, rdna4.SImm(shift), gf16_vB0+3)
	for hn := range uint32(2) {
		a.VCmpGtU32(gf16_sN, gf16_vB0+2+hn)
		a.SAndSaveExecB32(gf16_sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("%s_skip_hn%d", pfx, hn))
		for hm := range uint32(4) {
			cBase := gf16_vC + hm*16 + hn*8
			for e := range uint32(8) {
				a.VAddNcU32(gf16_vT0, rdna4.SImm(hm*16+e), gf16_vB1+0)
				a.VCmpGtU32(gf16_sRowScTileOff, gf16_vT0)
				a.SAndSaveExecB32(gf16_sSaveExec, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("%s_sk_%d_%d_%d", pfx, hn, hm, e))
				a.VMulLoU32(gf16_vT1, rdna4.VReg(gf16_vT0), gf16_sYRowBytes)
				a.VAddNcU32(gf16_vT1, rdna4.VReg(gf16_vT1), gf16_vA0+hn)
				switch mode {
				case 0:
					a.GlobalStoreB32Ex(gf16_vT1, cBase+e, gf16_sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
				case 1:
					a.GlobalLoadB32(gf16_vT2, gf16_vT1, gf16_sYPtrLo, 0)
					a.SWaitLoadCnt(0)
					a.VAddF32(gf16_vT2, rdna4.VReg(gf16_vT2), cBase+e)
					a.GlobalStoreB32(gf16_vT1, gf16_vT2, gf16_sYPtrLo, 0)
				case 2:
					a.VCvtF16F32E64(gf16_vT2, rdna4.VReg(cBase+e))
					a.GlobalStoreB16(gf16_vT1, gf16_vT2, gf16_sYPtrLo, 0)
				}
				a.Label(fmt.Sprintf("%s_sk_%d_%d_%d", pfx, hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("%s_skip_hn%d", pfx, hn))
		a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec2)
	}
	a.SBranch("epi_done")
}

func emitGemmFP16ModeRowSc(a *rdna4.Asm, outF16 bool) {
	if outF16 {
		a.Label("mode_rowsc_f16")
		a.SMovB32Lit(gf16_sEvenMask, 0x55555555)
		a.SLshlB32(gf16_sYRowBytes, gf16_sN, rdna4.SImm(1))
	} else {
		a.Label("mode_rowsc")
		a.SLshlB32(gf16_sYRowBytes, gf16_sN, rdna4.SImm(2))
	}
	emitGemmFP16SetYBase(a, gf16_sYRowBytes)
	a.SLshlB32(gf16_sTmp0, gf16_sTileM, rdna4.SImm(2))
	a.SLshrB32(gf16_sTmp1, gf16_sTileM, rdna4.SImm(30))
	a.SAddCoU32(gf16_sY2PtrLo, gf16_sY2Lo, gf16_sTmp0)
	a.SAddCoCiU32(gf16_sY2PtrHi, gf16_sY2Hi, gf16_sTmp1)
	shift := uint32(2)
	pfx := "m2"
	if outF16 {
		shift = 1
		pfx = "m2f"
	}
	a.VLshlrevB32(gf16_vA0+0, rdna4.SImm(shift), gf16_vB0+2)
	a.VLshlrevB32(gf16_vA0+1, rdna4.SImm(shift), gf16_vB0+3)
	a.VCmpGtU32(gf16_sN, gf16_vB0+2)
	if outF16 {
		a.SAndB32(gf16_sTmp0, rdna4.RegVccLo, gf16_sEvenMask)
	} else {
		a.SMovB32(gf16_sTmp0, rdna4.RegVccLo)
	}
	a.VCmpGtU32(gf16_sN, gf16_vB0+3)
	if outF16 {
		a.SAndB32(gf16_sTmp1, rdna4.RegVccLo, gf16_sEvenMask)
	} else {
		a.SMovB32(gf16_sTmp1, rdna4.RegVccLo)
	}
	for hm := range uint32(4) {
		for e := range uint32(8) {
			a.VAddNcU32(gf16_vT0, rdna4.SImm(hm*16+e), gf16_vB1+0)
			a.VCmpGtU32(gf16_sRowScTileOff, gf16_vT0)
			a.SAndSaveExecB32(gf16_sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("%s_skl_%d_%d", pfx, hm, e))
			a.VLshlrevB32(gf16_vT1, rdna4.SImm(2), gf16_vT0)
			a.GlobalLoadB32(gf16_vPrefA0+e, gf16_vT1, gf16_sY2PtrLo, 0)
			a.Label(fmt.Sprintf("%s_skl_%d_%d", pfx, hm, e))
			a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec)
		}
		a.SWaitLoadCnt(0)
		for e := range uint32(8) {
			emitGemmFP16RowScElem(a, hm, e, outF16, pfx)
		}
	}
	a.SBranch("epi_done")
}

func emitGemmFP16RowScElem(a *rdna4.Asm, hm, e uint32, outF16 bool, pfx string) {
	a.VAddNcU32(gf16_vT0, rdna4.SImm(hm*16+e), gf16_vB1+0)
	a.VCmpGtU32(gf16_sRowScTileOff, gf16_vT0)
	a.SMovB32(gf16_sTmp2, rdna4.RegVccLo)
	a.VMulLoU32(gf16_vT1, rdna4.VReg(gf16_vT0), gf16_sYRowBytes)
	for hn := range uint32(2) {
		colMask := uint32(gf16_sTmp0)
		if hn == 1 {
			colMask = gf16_sTmp1
		}
		if outF16 {
			a.VMulF32(gf16_vT2, rdna4.VReg(gf16_vC+hm*16+hn*8+e), gf16_vPrefA0+e)
			a.VMovB32DPP(gf16_vT3, gf16_vT2, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(gf16_vT2, rdna4.VReg(gf16_vT2))
			a.VCvtF16F32E64(gf16_vT3, rdna4.VReg(gf16_vT3))
			a.VPackB32F16(gf16_vT2, rdna4.VReg(gf16_vT2), rdna4.VReg(gf16_vT3))
		}
		a.SAndB32(gf16_sSaveExec2, gf16_sTmp2, colMask)
		a.SAndSaveExecB32(gf16_sSaveExec, gf16_sSaveExec2)
		a.SCBranchExecZ(fmt.Sprintf("%s_sk%d_%d_%d", pfx, hn, hm, e))
		if !outF16 {
			a.VMulF32(gf16_vT2, rdna4.VReg(gf16_vC+hm*16+hn*8+e), gf16_vPrefA0+e)
		}
		a.VAddNcU32(gf16_vT3, rdna4.VReg(gf16_vT1), gf16_vA0+hn)
		a.GlobalStoreB32Ex(gf16_vT3, gf16_vT2, gf16_sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("%s_sk%d_%d_%d", pfx, hn, hm, e))
		a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec)
	}
}

func emitGemmFP16ModeSplit48(a *rdna4.Asm) {
	a.Label("mode_split48")
	a.SMovB32Lit(gf16_sYRowBytes, 48*4)
	emitGemmFP16SetYBase(a, gf16_sYRowBytes)
	a.SMulI32(gf16_sTmp0, gf16_sTileM, gf16_sYRowBytes)
	a.SMulHiU32(gf16_sTmp1, gf16_sTileM, gf16_sYRowBytes)
	a.SAddCoU32(gf16_sY2PtrLo, gf16_sY2Lo, gf16_sTmp0)
	a.SAddCoCiU32(gf16_sY2PtrHi, gf16_sY2Hi, gf16_sTmp1)
	for hn := range uint32(2) {
		colV := gf16_vB0 + 2 + hn
		a.VCmpGtU32(gf16_sN, colV)
		a.SAndSaveExecB32(gf16_sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("m4_skip_hn%d", hn))
		a.VCmpLeU32(rdna4.SImm(48), colV)
		a.SMovB32(gf16_sTmp0, rdna4.RegVccLo)
		a.SNotB32(gf16_sTmp1, gf16_sTmp0)
		a.VLshlrevB32(gf16_vA0+0, rdna4.SImm(2), colV)
		a.VSubRevNcU32(gf16_vA0+1, rdna4.SImm(48), colV)
		a.VLshlrevB32(gf16_vA0+1, rdna4.SImm(2), gf16_vA0+1)
		for hm := range uint32(4) {
			cBase := gf16_vC + hm*16 + hn*8
			for e := range uint32(8) {
				a.VAddNcU32(gf16_vT0, rdna4.SImm(hm*16+e), gf16_vB1+0)
				a.VCmpGtU32(gf16_sRowScTileOff, gf16_vT0)
				a.SMovB32(gf16_sTmp2, rdna4.RegVccLo)
				a.VMulLoU32(gf16_vT1, rdna4.VReg(gf16_vT0), gf16_sYRowBytes)
				a.SAndB32(gf16_sFQuarter, gf16_sTmp2, gf16_sTmp1)
				a.SAndSaveExecB32(gf16_sSaveExec, gf16_sFQuarter)
				a.SCBranchExecZ(fmt.Sprintf("m4_lo_%d_%d_%d", hn, hm, e))
				a.VAddNcU32(gf16_vT2, rdna4.VReg(gf16_vT1), gf16_vA0+0)
				a.GlobalStoreB32(gf16_vT2, cBase+e, gf16_sYPtrLo, 0)
				a.Label(fmt.Sprintf("m4_lo_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec)
				a.SAndB32(gf16_sFQuarter, gf16_sTmp2, gf16_sTmp0)
				a.SAndSaveExecB32(gf16_sSaveExec, gf16_sFQuarter)
				a.SCBranchExecZ(fmt.Sprintf("m4_hi_%d_%d_%d", hn, hm, e))
				a.VAddNcU32(gf16_vT2, rdna4.VReg(gf16_vT1), gf16_vA0+1)
				a.GlobalStoreB32(gf16_vT2, cBase+e, gf16_sY2PtrLo, 0)
				a.Label(fmt.Sprintf("m4_hi_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("m4_skip_hn%d", hn))
		a.SMovB32(rdna4.RegExecLo, gf16_sSaveExec2)
	}
}

// BuildGemmFP16F16X128x128RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA 128x128x32 GEMM kernel (Y = gScale * X_F16[M,K] @ W_F16[N,K]^T) with all
// 6 PrefillGemmF16XPushConst epilogue modes (F32, Accum, SiLU(0.25*v), OutF16, RowSc, Split48).
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256 (8 Wave32s).
func BuildGemmFP16F16X128x128RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitGemmFP16Prologue(a)
	emitGemmFP16CoordsAndPrologueLoad(a)
	emitGemmFP16KLoopAndScale(a)
	emitGemmFP16EpiDispatch(a)
	emitGemmFP16ModeStd(a, 0)
	a.Label("mode_accum")
	emitGemmFP16ModeStd(a, 1)
	emitGemmFP16ModeRowSc(a, false)
	emitGemmFP16ModeRowSc(a, true)
	a.Label("mode_outf16")
	emitGemmFP16ModeStd(a, 2)
	emitGemmFP16ModeSplit48(a)
	a.Label("epi_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGemmFP16F16X128x128RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "GemmFP16_F16X_128x128", VGPRCount: 120, SGPRCount: 48, LDSBytes: gf16LdsBytes,
		KernargSize: 64, MaxWGSize: gf16LocalX, EnableWGIdY: true, WGPModeZero: true, Code: words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1}, {Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1}, {Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2}, {Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2}, {Offset: 0x2C, Size: 4, Kind: 3},
			{Offset: 0x30, Size: 4, Kind: 2}, {Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2}, {Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GemmFP16_F16X_128x128): %v", err))
	}
	return spec
}
