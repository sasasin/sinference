package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	goLocalX    uint32 = 256
	goStride80  uint16 = 80
	goStride144 uint16 = 144
	goStride272 uint16 = 272
	goStrideQ16 uint16 = 32
	goLdsH0     uint16 = 0
	goLdsM      uint16 = 16384
	goLdsB      uint16 = 25600
	goLdsQ16    uint16 = 25600 + 16*272
	goLdsG      uint16 = 32000
	goLdsBytes  uint32 = uint32(goLdsG) + 256

	go_sWgX        = 2
	go_sChunkC     = 3
	go_sQKVLo      = 4
	go_sQKVHi      = 5
	go_sGLo        = 6
	go_sOutScLo    = 8
	go_sOutS8Lo    = 10
	go_sOutS8Hi    = 11
	go_sULo        = 12
	go_sUHi        = 13
	go_sSHLo       = 14
	go_sSHHi       = 15
	go_sZLo        = 16
	go_sZHi        = 17
	go_sNWLo       = 18
	go_sT          = 20
	go_sSubID      = 21
	go_sWaveR      = 22
	go_sWaveV      = 23
	go_sT0         = 24
	go_sTM1        = 25
	go_sHi         = 26
	go_sH          = 27
	go_sGIdx       = 28
	go_sQHeadLo    = 30
	go_sQHeadHi    = 31
	go_sKHeadLo    = 32
	go_sKHeadHi    = 33
	go_sChunkULo   = 34
	go_sChunkUHi   = 35
	go_sChunkSHLo  = 36
	go_sChunkSHHi  = 37
	go_sPtrLo      = 38
	go_sPtrHi      = 39
	go_sTmp0       = 40
	go_sTmp1       = 41
	go_sSaveExec   = 42
	go_sSaveExec2  = 43
	go_sFLog2E     = 44
	go_sFNegLog2E  = 45
	go_sFPosMax16  = 46
	go_sFNegMax16  = 47
	go_sFNeg1000   = 48
	go_sFInvSqrt   = 49
	go_sFInv128    = 50
	go_sFEps       = 51
	go_sF127       = 52
	go_sFNeg127    = 53
	go_sFInv127    = 54
	go_sFTiny      = 55
	go_sEvenMask   = 56
	go_sOddMask    = 57
	go_sPackMask   = 58
	go_sRowLeadMsk = 59
	go_sStrip      = 60
	go_sPermX4Lo   = 61
	go_sPermX4Hi   = 62
	go_sPermX8Lo   = 63
	go_sPermX8Hi   = 64

	go_vO          = 0
	go_vNW         = 32
	go_vA0         = 36
	go_vB0         = 40
	go_vB1         = 44
	go_vPref0      = 48
	go_vPref1      = 52
	go_vInvSc      = 56
	go_vLid        = 64
	go_vPermMask   = 65
	go_vXor4       = 66
	go_vXor8       = 67
	go_vKfSm80     = 68
	go_vKfTok20480 = 69
	go_vKfOkMask   = 70
	go_vQ16Sm32    = 71
	go_vQ16Tok     = 72
	go_vSuSm272    = 73
	go_vSuGlobOff  = 74
	go_vSmRdQ80    = 75
	go_vSmRdK80    = 76
	go_vSmRdQ16    = 77
	go_vSmRdM      = 78
	go_vSmTrans272 = 79
	go_vRiBase     = 80
	go_vSmMWrBase  = 81
	go_vSmH0Base   = 82
	go_vSmS8Base   = 83
	go_vRnLane     = 84
	go_vJBase      = 85
	go_vDOffB      = 86
	go_vFlushLds   = 87
	go_vT0         = 88
)

func emitGDNOutNormPrologue(a *rdna4.Asm) {
	a.VMovB32(go_vLid, rdna4.VReg(0))
	a.SMovB32(go_sWgX, rdna4.RegTTmp9)
	a.SMovB32(go_sChunkC, rdna4.RegTTmp7)
	a.SLoadB128(go_sQKVLo, 0, 0x00)
	a.SLoadB64(go_sOutScLo, 0, 0x10)
	a.SLoadB64(go_sOutS8Lo, 0, 0x28)
	a.SLoadB64(go_sULo, 0, 0x30)
	a.SLoadB64(go_sSHLo, 0, 0x40)
	a.SLoadB64(go_sZLo, 0, 0x48)
	a.SLoadB64(go_sNWLo, 0, 0x50)
	a.SLoadB32(go_sT, 0, 0x58)
	a.SWaitKMCnt(0)
	a.VLshrrevB32(go_vT0, rdna4.SImm(5), go_vLid)
	a.VReadLaneB32(go_sSubID, go_vT0, rdna4.SImm(0))
	a.SLshrB32(go_sWaveR, go_sSubID, rdna4.SImm(1))
	a.SAndB32(go_sWaveV, go_sSubID, rdna4.SImm(1))
	a.SLshlB32(go_sT0, go_sChunkC, rdna4.SImm(6))
	a.SSubCoU32(go_sTM1, go_sT, rdna4.SImm(1))
	a.SMovB32Lit(go_sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(go_sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(go_sFPosMax16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(go_sFNegMax16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(go_sFNeg1000, math.Float32bits(float32(-1000.0)))
	a.SMovB32Lit(go_sFInvSqrt, math.Float32bits(float32(1.0/math.Sqrt(128.0))))
	a.SMovB32Lit(go_sFInv128, math.Float32bits(float32(1.0/128.0)))
	a.SMovB32Lit(go_sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(go_sF127, 0x42FE0000)
	a.SMovB32Lit(go_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(go_sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(go_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(go_sEvenMask, 0x55555555)
	a.SMovB32Lit(go_sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(go_sPackMask, 0x11111111)
	a.SMovB32Lit(go_sRowLeadMsk, 0x00010001)
	a.SMovB32Lit(go_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(go_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(go_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(go_sPermX8Hi, 0x76543210)
}

func emitGDNOutNormCoords(a *rdna4.Asm) {
	a.VAndB32(go_vT0+0, rdna4.SImm(31), go_vLid)
	a.VXorB32(go_vXor4, rdna4.SImm(4), go_vT0+0)
	a.VLshlrevB32(go_vXor4, rdna4.SImm(2), go_vXor4)
	a.VXorB32(go_vXor8, rdna4.SImm(8), go_vT0+0)
	a.VLshlrevB32(go_vXor8, rdna4.SImm(2), go_vXor8)
	a.VAndB32(go_vRnLane, rdna4.SImm(15), go_vT0+0)
	a.VLshrrevB32(go_vT0+1, rdna4.SImm(4), go_vT0+0)
	a.VLshlrevB32(go_vT0+2, rdna4.SImm(3), go_vT0+1)
	a.VMovB32Lit(go_vT0+3, 0x05040100)
	a.VMovB32Lit(go_vT0+4, 0x03020706)
	a.VCndMaskB32E64(go_vPermMask, rdna4.VReg(go_vT0+3), rdna4.VReg(go_vT0+4), go_sOddMask)
	a.SLshlB32(go_sTmp0, go_sWaveV, rdna4.SImm(6))
	a.VAddNcU32(go_vT0+3, go_sTmp0, go_vRnLane)
	a.VLshlrevB32(go_vDOffB, rdna4.SImm(2), go_vT0+3)
	a.SClause(3)
	for nt := range uint32(4) {
		a.GlobalLoadB32(go_vNW+nt, go_vDOffB, go_sNWLo, int32(nt*64))
	}
	a.SLshlB32(go_sTmp0, go_sWaveR, rdna4.SImm(4))
	a.VAddNcU32(go_vRiBase, go_sTmp0, go_vT0+2)
	a.VAddNcU32(go_vT0+4, go_sTmp0, go_vRnLane)
	a.VLshlrevB32(go_vT0+5, rdna4.SImm(4), go_vT0+1)
	a.VMadU32U24Lit(go_vSmRdQ80, rdna4.VReg(go_vT0+4), uint32(goStride80), rdna4.VReg(go_vT0+5))
	a.VMadU32U24Lit(go_vSmRdQ16, rdna4.VReg(go_vT0+4), uint32(goStrideQ16), rdna4.VReg(go_vT0+5))
	a.VMadU32U24Lit(go_vSmRdM, rdna4.VReg(go_vT0+4), uint32(goStride144), rdna4.VReg(go_vT0+5))
	a.SLshlB32(go_sTmp0, go_sWaveV, rdna4.SImm(5))
	a.VAddNcU32(go_vJBase, go_sTmp0, go_vRnLane)
	a.VMadU32U24Lit(go_vSmRdK80, rdna4.VReg(go_vJBase), uint32(goStride80), rdna4.VReg(go_vT0+5))
	a.VLshrrevB32(go_vT0+4, rdna4.SImm(1), go_vJBase)
	a.VLshlrevB32(go_vT0+4, rdna4.SImm(2), go_vT0+4)
	a.VMadU32U24Lit(go_vSmMWrBase, rdna4.VReg(go_vRiBase), uint32(goStride144), rdna4.VReg(go_vT0+4))
	a.VLshrrevB32(go_vT0+4, rdna4.SImm(1), go_vT0+3)
	a.VLshlrevB32(go_vT0+4, rdna4.SImm(2), go_vT0+4)
	a.VLshlAddU32(go_vSmH0Base, rdna4.VReg(go_vRiBase), rdna4.SImm(8), rdna4.VReg(go_vT0+4))
	a.VLshrrevB32(go_vT0+4, rdna4.SImm(2), go_vT0+3)
	a.VLshlrevB32(go_vT0+4, rdna4.SImm(2), go_vT0+4)
	a.VLshlAddU32(go_vSmS8Base, rdna4.VReg(go_vRiBase), rdna4.SImm(7), rdna4.VReg(go_vT0+4))
	a.VAndB32(go_vT0+4, rdna4.SImm(1), go_vRnLane)
	a.VAddNcU32(go_vT0+4, rdna4.VReg(go_vT0+2), go_vT0+4)
	a.VAndB32(go_vT0+5, rdna4.SImm(14), go_vRnLane)
	a.VLshlrevB32(go_vT0+5, rdna4.SImm(1), go_vT0+5)
	a.VMadU32U24Lit(go_vSmTrans272, rdna4.VReg(go_vT0+4), uint32(goStride272), rdna4.VReg(go_vT0+5))
	a.SLshlB32(go_sTmp0, go_sWaveV, rdna4.SImm(7))
	a.VAddNcU32(go_vSmTrans272, go_sTmp0, go_vSmTrans272)
	a.VLshrrevB32(go_vT0+4, rdna4.SImm(2), go_vLid)
	a.VAndB32(go_vT0+5, rdna4.SImm(3), go_vLid)
	a.VLshlrevB32(go_vT0+6, rdna4.SImm(4), go_vT0+5)
	a.VMadU32U24Lit(go_vKfSm80, rdna4.VReg(go_vT0+4), uint32(goStride80), rdna4.VReg(go_vT0+6))
	a.VLshlrevB32(go_vT0+7, rdna4.SImm(3), go_vT0+5)
	a.VLshlAddU32(go_vQ16Sm32, rdna4.VReg(go_vT0+4), rdna4.SImm(5), rdna4.VReg(go_vT0+7))
	a.VAddNcU32(go_vT0+8, go_sT0, go_vT0+4)
	a.VCmpGtU32(go_sT, go_vT0+8)
	a.VCndMaskB32E64(go_vKfOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(go_vT0+8, rdna4.VReg(go_vKfOkMask), go_vT0+8)
	a.VMulLoU32Lit(go_vT0+8, rdna4.VReg(go_vT0+8), 20480)
	a.VAddNcU32(go_vKfTok20480, rdna4.VReg(go_vT0+8), go_vT0+6)
	a.VAddNcU32(go_vQ16Tok, rdna4.VReg(go_vT0+8), go_vT0+7)
	a.VLshrrevB32(go_vT0+4, rdna4.SImm(4), go_vLid)
	a.VAndB32(go_vT0+5, rdna4.SImm(15), go_vLid)
	a.VLshlrevB32(go_vT0+6, rdna4.SImm(4), go_vT0+5)
	a.VMadU32U24Lit(go_vSuSm272, rdna4.VReg(go_vT0+4), uint32(goStride272), rdna4.VReg(go_vT0+6))
	a.VLshlAddU32(go_vSuGlobOff, rdna4.VReg(go_vT0+4), rdna4.SImm(8), rdna4.VReg(go_vT0+6))
	a.VAndB32(go_vT0+7, rdna4.SImm(7), go_vT0+5)
	a.VLshlrevB32(go_vT0+7, rdna4.SImm(4), go_vT0+7)
	a.VLshlAddU32(go_vFlushLds, rdna4.VReg(go_vT0+4), rdna4.SImm(7), rdna4.VReg(go_vT0+7))
	a.VCmpGtU32(rdna4.SImm(8), go_vT0+5)
	a.VMovB32Lit(go_vT0+8, uint32(goLdsM))
	a.VMovB32Lit(go_vT0+9, uint32(goLdsH0))
	a.VCndMaskB32E64(go_vT0+8, rdna4.VReg(go_vT0+9), rdna4.VReg(go_vT0+8), rdna4.RegVccLo)
	a.VAddNcU32(go_vFlushLds, rdna4.VReg(go_vFlushLds), go_vT0+8)
	a.SWaitLoadCnt(0)
}

func emitGDNOutNormTransposedB4(a *rdna4.Asm, doSplitBar bool) {
	for nt := range uint32(4) {
		curB, nxtB := uint32(go_vB0), uint32(go_vB1)
		if nt&1 == 1 {
			curB, nxtB = go_vB1, go_vB0
		}
		if nt < 3 {
			a.SClause(3)
			gdnEmitLoadTransposedF16Issues(a, nxtB, go_vSmTrans272, goLdsB+uint16((nt+1)*32), goStride272)
		} else if doSplitBar {
			a.SBarrierSignal()
		}
		gdnEmitTransposeF16InReg(a, curB, go_vT0+0, go_vPermMask)
		a.VWmmaF16F32(go_vO+nt*8, go_vA0, curB, go_vO+nt*8)
		if nt < 3 {
			a.SWaitDSCnt(0)
		}
	}
	if doSplitBar {
		a.SBarrierWait()
	}
}

func emitGDNOutNormQKStep(a *rdna4.Asm) {
	a.SLshlB32(go_sH, go_sWgX, rdna4.SImm(1))
	a.SAddCoU32(go_sH, go_sH, go_sHi)
	a.SAndB32(go_sGIdx, go_sH, rdna4.SImm(15))
	a.SLshlB32(go_sTmp0, go_sGIdx, rdna4.SImm(8))
	a.SAddCoU32(go_sQHeadLo, go_sQKVLo, go_sTmp0)
	a.SAddCoCiU32(go_sQHeadHi, go_sQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(go_sKHeadLo, go_sQHeadLo, 4096)
	a.SAddCoCiU32(go_sKHeadHi, go_sQHeadHi, rdna4.SImm(0))
	a.SMulI32Lit(go_sTmp0, go_sChunkC, 48)
	a.SAddCoU32(go_sTmp0, go_sTmp0, go_sH)
	a.SLshlB32(go_sTmp1, go_sTmp0, rdna4.SImm(14))
	a.SLshrB32(go_sSaveExec, go_sTmp0, rdna4.SImm(18))
	a.SAddCoU32(go_sChunkULo, go_sULo, go_sTmp1)
	a.SAddCoCiU32(go_sChunkUHi, go_sUHi, go_sSaveExec)
	a.SLshlB32(go_sTmp1, go_sTmp0, rdna4.SImm(15))
	a.SLshrB32(go_sSaveExec, go_sTmp0, rdna4.SImm(17))
	a.SAddCoU32(go_sChunkSHLo, go_sSHLo, go_sTmp1)
	a.SAddCoCiU32(go_sChunkSHHi, go_sSHHi, go_sSaveExec)
	a.SCmpLtU32(go_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_ld_g")
	a.VAddNcU32(go_vT0+0, go_sT0, go_vLid)
	a.VCmpGtU32(go_sT, go_vT0+0)
	a.VCndMaskB32E64(go_vT0+0, go_sTM1, rdna4.VReg(go_vT0+0), rdna4.RegVccLo)
	a.VMadU32U24Lit(go_vT0+0, rdna4.VReg(go_vT0+0), 48, go_sH)
	a.VLshlrevB32(go_vT0+0, rdna4.SImm(2), go_vT0+0)
	a.GlobalLoadB32(go_vT0+1, go_vT0+0, go_sGLo, 0)
	a.Label("skip_ld_g")
	a.SClause(1)
	a.GlobalLoadB128(go_vPref0, go_vKfTok20480, go_sQHeadLo, 0)
	a.GlobalLoadB128(go_vPref1, go_vKfTok20480, go_sKHeadLo, 0)
	for r := range uint32(16) {
		a.VMovB32(go_vO+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	for i := range uint32(4) {
		a.VAndB32(go_vPref0+i, rdna4.VReg(go_vKfOkMask), go_vPref0+i)
		a.VAndB32(go_vPref1+i, rdna4.VReg(go_vKfOkMask), go_vPref1+i)
	}
	a.SClause(1)
	a.DSStoreB128(go_vKfSm80, go_vPref0, goLdsM)
	a.DSStoreB128(go_vKfSm80, go_vPref1, goLdsB)
	a.SCmpLtU32(go_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_st_g")
	a.VLshlrevB32(go_vT0+0, rdna4.SImm(2), go_vLid)
	a.DSStoreB32(go_vT0+0, go_vT0+1, goLdsG)
	a.Label("skip_st_g")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitGDNOutNormQKLoopAndM(a *rdna4.Asm) {
	emitQK := func() {
		for ks := range uint32(2) {
			off := uint16(ks * 32)
			a.SClause(2)
			a.DSLoadB128(go_vA0, go_vSmRdQ80, goLdsM+off)
			a.DSLoadB128(go_vB0, go_vSmRdK80, goLdsB+off)
			a.DSLoadB128(go_vB1, go_vSmRdK80, goLdsB+16*goStride80+off)
			a.SWaitDSCnt(0)
			if ks == 1 {
				a.SBarrierSignal()
			}
			a.VWmmaF16F32(go_vO+0, go_vA0, go_vB0, go_vO+0)
			a.VWmmaF16F32(go_vO+8, go_vA0, go_vB1, go_vO+8)
		}
		a.SBarrierWait()
	}
	for kh := uint32(1); kh < 4; kh++ {
		off := int32(kh * 64)
		a.SClause(1)
		a.GlobalLoadB128(go_vPref0, go_vKfTok20480, go_sQHeadLo, off)
		a.GlobalLoadB128(go_vPref1, go_vKfTok20480, go_sKHeadLo, off)
		emitQK()
		a.SWaitLoadCnt(0)
		for i := range uint32(4) {
			a.VAndB32(go_vPref0+i, rdna4.VReg(go_vKfOkMask), go_vPref0+i)
			a.VAndB32(go_vPref1+i, rdna4.VReg(go_vKfOkMask), go_vPref1+i)
		}
		a.SClause(1)
		a.DSStoreB128(go_vKfSm80, go_vPref0, goLdsM)
		a.DSStoreB128(go_vKfSm80, go_vPref1, goLdsB)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}
	a.SClause(1)
	a.GlobalLoadB128Ex(go_vPref0, go_vSuGlobOff, go_sChunkSHLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB64(go_vPref1, go_vQ16Tok, go_sQHeadLo, 0)
	emitQK()
	a.VLshlrevB32(go_vT0+0, rdna4.SImm(2), go_vRiBase)
	a.SClause(7)
	for e := range uint32(8) {
		a.DSLoadB32(go_vInvSc+e, go_vT0+0, goLdsG+uint16(e*4))
	}
	a.VLshlrevB32(go_vT0+1, rdna4.SImm(2), go_vJBase)
	a.SClause(1)
	a.DSLoadB32(go_vT0+2, go_vT0+1, goLdsG)
	a.DSLoadB32(go_vT0+3, go_vT0+1, goLdsG+16*4)
	a.SWaitDSCnt(0)
	for nt := range uint32(2) {
		vGj := go_vT0 + 2 + nt
		a.VAddNcU32(go_vT0+4, rdna4.SImm(nt*16), go_vJBase)
		for e := range uint32(8) {
			a.VAddNcU32(go_vT0+5, rdna4.SImm(e), go_vRiBase)
			a.VCmpLeU32(rdna4.VReg(go_vT0+4), go_vT0+5)
			a.SMovB32(go_sSaveExec2, rdna4.RegVccLo)
			a.VSubF32(go_vT0+6, rdna4.VReg(go_vInvSc+e), vGj)
			a.VCndMaskB32E64(go_vT0+6, go_sFNeg1000, rdna4.VReg(go_vT0+6), go_sSaveExec2)
			a.VMulF32(go_vT0+6, go_sFLog2E, go_vT0+6)
			a.VExpF32(go_vT0+6, rdna4.VReg(go_vT0+6))
			a.VMulF32(go_vT0+6, rdna4.VReg(go_vT0+6), go_vO+nt*8+e)
			gdnEmitClampF16(a, go_vT0+6, go_sFNegMax16, go_sFPosMax16)
			a.VCndMaskB32E64(go_vT0+6, rdna4.SImm(0), rdna4.VReg(go_vT0+6), go_sSaveExec2)
			a.VMovB32DPP(go_vT0+7, go_vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(go_vT0+6, rdna4.VReg(go_vT0+6))
			a.VCvtF16F32E64(go_vT0+7, rdna4.VReg(go_vT0+7))
			a.VPackB32F16(go_vT0+8+e, rdna4.VReg(go_vT0+6), rdna4.VReg(go_vT0+7))
		}
		a.SAndSaveExecB32(go_sSaveExec, go_sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(go_vSmMWrBase, go_vT0+8+e, goLdsM+uint16(e)*goStride144+uint16(nt*32))
		}
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
}

func emitGDNOutNormOInterIntra(a *rdna4.Asm) {
	for r := range uint32(32) {
		a.VMovB32(go_vO+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	a.VAndB32(go_vPref1+0, rdna4.VReg(go_vKfOkMask), go_vPref1+0)
	a.VAndB32(go_vPref1+1, rdna4.VReg(go_vKfOkMask), go_vPref1+1)
	a.SClause(1)
	a.DSStoreB128(go_vSuSm272, go_vPref0, goLdsB)
	a.DSStoreB64(go_vQ16Sm32, go_vPref1, goLdsQ16)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SMovB32(go_sPtrLo, go_sChunkSHLo)
	a.SMovB32(go_sPtrHi, go_sChunkSHHi)
	a.SMovB32(go_sStrip, rdna4.SImm(1))
	a.Label("oi_loop")
	a.SAddCoU32Lit(go_sPtrLo, go_sPtrLo, 4096)
	a.SAddCoCiU32(go_sPtrHi, go_sPtrHi, rdna4.SImm(0))
	a.SLshlB32(go_sTmp0, go_sStrip, rdna4.SImm(5))
	a.SAddCoU32(go_sKHeadLo, go_sQHeadLo, go_sTmp0)
	a.SAddCoCiU32(go_sKHeadHi, go_sQHeadHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128Ex(go_vPref0, go_vSuGlobOff, go_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB64(go_vPref1, go_vQ16Tok, go_sKHeadLo, 0)
	a.SClause(4)
	a.DSLoadB128(go_vA0, go_vSmRdQ16, goLdsQ16)
	gdnEmitLoadTransposedF16Issues(a, go_vB0, go_vSmTrans272, goLdsB, goStride272)
	a.SWaitDSCnt(0)
	emitGDNOutNormTransposedB4(a, true)
	a.SWaitLoadCnt(0)
	a.VAndB32(go_vPref1+0, rdna4.VReg(go_vKfOkMask), go_vPref1+0)
	a.VAndB32(go_vPref1+1, rdna4.VReg(go_vKfOkMask), go_vPref1+1)
	a.SClause(1)
	a.DSStoreB128(go_vSuSm272, go_vPref0, goLdsB)
	a.DSStoreB64(go_vQ16Sm32, go_vPref1, goLdsQ16)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(go_sStrip, go_sStrip, rdna4.SImm(1))
	a.SCmpLtU32(go_sStrip, rdna4.SImm(8))
	a.SCBranchSCC1("oi_loop")
	a.GlobalLoadB128Ex(go_vPref0, go_vSuGlobOff, go_sChunkULo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SClause(4)
	a.DSLoadB128(go_vA0, go_vSmRdQ16, goLdsQ16)
	gdnEmitLoadTransposedF16Issues(a, go_vB0, go_vSmTrans272, goLdsB, goStride272)
	a.SWaitDSCnt(0)
	emitGDNOutNormTransposedB4(a, true)
	for e := range uint32(8) {
		a.VMulF32(go_vT0+e, go_sFLog2E, go_vInvSc+e)
		a.VExpF32(go_vT0+e, rdna4.VReg(go_vT0+e))
		for nt := range uint32(4) {
			a.VMulF32(go_vO+nt*8+e, rdna4.VReg(go_vO+nt*8+e), go_vT0+e)
		}
	}
	a.SWaitLoadCnt(0)
	a.DSStoreB128(go_vSuSm272, go_vPref0, goLdsB)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SMovB32(go_sPtrLo, go_sChunkULo)
	a.SMovB32(go_sPtrHi, go_sChunkUHi)
	for strip := range uint32(4) {
		if strip+1 < 4 {
			a.SAddCoU32Lit(go_sPtrLo, go_sPtrLo, 4096)
			a.SAddCoCiU32(go_sPtrHi, go_sPtrHi, rdna4.SImm(0))
			a.GlobalLoadB128Ex(go_vPref0, go_vSuGlobOff, go_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		}
		a.SClause(4)
		a.DSLoadB128(go_vA0, go_vSmRdM, goLdsM+uint16(strip*32))
		gdnEmitLoadTransposedF16Issues(a, go_vB0, go_vSmTrans272, goLdsB, goStride272)
		a.SWaitDSCnt(0)
		emitGDNOutNormTransposedB4(a, true)
		if strip+1 < 4 {
			a.SWaitLoadCnt(0)
			a.DSStoreB128(go_vSuSm272, go_vPref0, goLdsB)
			a.SWaitDSCnt(0)
			a.SBarrier()
		}
	}
}

func emitGDNOutNormRMSAndGate(a *rdna4.Asm) {
	for e := range uint32(8) {
		a.VMovB32(go_vT0+0, rdna4.SImm(0))
		for nt := range uint32(4) {
			vR := go_vO + nt*8 + e
			a.VMulF32(vR, go_sFInvSqrt, vR)
			a.VFmacF32(go_vT0+0, rdna4.VReg(vR), vR)
		}
		a.VAddF32DPP(go_vT0+0, go_vT0+0, go_vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32DPP(go_vT0+0, go_vT0+0, go_vT0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(go_vT0+1, go_vT0+0, go_sPermX4Lo, go_sPermX4Hi)
		a.VAddF32(go_vT0+0, rdna4.VReg(go_vT0+0), go_vT0+1)
		a.VPermLane16B32(go_vT0+1, go_vT0+0, go_sPermX8Lo, go_sPermX8Hi)
		a.VAddF32(go_vT0+0, rdna4.VReg(go_vT0+0), go_vT0+1)
		a.SAndSaveExecB32(go_sSaveExec, go_sRowLeadMsk)
		a.VAddNcU32(go_vT0+2, rdna4.SImm(e), go_vRiBase)
		a.VLshlAddU32(go_vT0+2, rdna4.VReg(go_vT0+2), rdna4.SImm(1), go_sWaveV)
		a.VLshlrevB32(go_vT0+2, rdna4.SImm(2), go_vT0+2)
		a.DSStoreB32(go_vT0+2, go_vT0+0, goLdsB)
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SLshlB32(go_sTmp0, go_sH, rdna4.SImm(9))
	a.SAddCoU32(go_sPtrLo, go_sZLo, go_sTmp0)
	a.SAddCoCiU32(go_sPtrHi, go_sZHi, rdna4.SImm(0))
	emitZLoads := func(vDst, e uint32) {
		a.VAddNcU32(go_vT0+0, rdna4.SImm(e), go_vRiBase)
		a.VAddNcU32(go_vT0+4, go_sT0, go_vT0+0)
		a.VCmpGtU32(go_sT, go_vT0+4)
		a.VCndMaskB32E64(go_vT0+4, rdna4.SImm(0), rdna4.VReg(go_vT0+4), rdna4.RegVccLo)
		a.VMulLoU32Lit(go_vT0+4, rdna4.VReg(go_vT0+4), 24576)
		a.VAddNcU32(go_vT0+4, rdna4.VReg(go_vT0+4), go_vDOffB)
		a.SClause(3)
		for nt := range uint32(4) {
			a.GlobalLoadB32Ex(vDst+nt, go_vT0+4, go_sPtrLo, int32(nt*64), rdna4.THLoadNT, rdna4.ScopeCU)
		}
	}
	emitZLoads(go_vPref0, 0)
	for e := range uint32(8) {
		curZ, nxtZ := uint32(go_vPref0), uint32(go_vPref1)
		if e&1 == 1 {
			curZ, nxtZ = go_vPref1, go_vPref0
		}
		a.VAddNcU32(go_vT0+0, rdna4.SImm(e), go_vRiBase)
		a.VLshlrevB32(go_vT0+1, rdna4.SImm(3), go_vT0+0)
		a.DSLoadB64(go_vT0+2, go_vT0+1, goLdsB)
		if e+1 < 8 {
			emitZLoads(nxtZ, e+1)
		}
		a.SWaitDSCnt(0)
		a.VAddF32(go_vT0+2, rdna4.VReg(go_vT0+2), go_vT0+3)
		a.VFmaF32(go_vT0+2, rdna4.VReg(go_vT0+2), go_sFInv128, go_sFEps)
		a.VSqrtF32(go_vT0+2, rdna4.VReg(go_vT0+2))
		gdnEmitExactDiv(a, exactFDivArgs{go_vT0 + 5, rdna4.SFltPos1, go_vT0 + 2, go_vT0 + 6, go_vT0 + 7, go_vT0 + 8})
		if e+1 < 8 {
			a.SWaitLoadCnt(4)
		} else {
			a.SWaitLoadCnt(0)
		}
		for nt := range uint32(4) {
			vR := go_vO + nt*8 + e
			a.VMulF32(go_vT0+6, go_sFNegLog2E, curZ+nt)
			a.VExpF32(go_vT0+6, rdna4.VReg(go_vT0+6))
			a.VAddF32(go_vT0+6, rdna4.SFltPos1, go_vT0+6)
			a.VRcpF32(go_vT0+6, rdna4.VReg(go_vT0+6))
			a.VMulF32(vR, rdna4.VReg(vR), go_vT0+5)
			a.VMulF32(vR, rdna4.VReg(vR), go_vNW+nt)
			a.VMulF32(vR, rdna4.VReg(vR), go_vT0+6)
			a.VCvtF16F32E64(go_vT0+7, rdna4.VReg(vR))
			a.VCvtF32F16E64(vR, rdna4.VReg(go_vT0+7), false)
		}
	}
}

func emitGDNOutNormDualHeadQuantFlush(a *rdna4.Asm) {
	a.SCmpEqU32(go_sHi, rdna4.SImm(0))
	a.SCBranchSCC0("do_hi1")
	for e := range uint32(8) {
		for nt := range uint32(4) {
			vR := go_vO + nt*8 + e
			a.VMovB32DPP(go_vT0+0, vR, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(go_vT0+1, rdna4.VReg(vR))
			a.VCvtF16F32E64(go_vT0+2, rdna4.VReg(go_vT0+0))
			a.VPackB32F16(go_vPref0+nt, rdna4.VReg(go_vT0+1), rdna4.VReg(go_vT0+2))
		}
		a.SAndSaveExecB32(go_sSaveExec, go_sEvenMask)
		a.SClause(3)
		for nt := range uint32(4) {
			a.DSStoreB32(go_vSmH0Base, go_vPref0+nt, goLdsH0+uint16(e*256+nt*32))
		}
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SMovB32(go_sHi, rdna4.SImm(1))
	a.SBranch("head_loop")
	a.Label("do_hi1")
	a.SBarrier()
	emitGDNOutNormAbsMax(a)
	emitGDNOutNormQuantH0H1Flush(a)
}

func emitGDNOutNormAbsMax(a *rdna4.Asm) {
	for e := range uint32(8) {
		a.SClause(3)
		for nt := range uint32(4) {
			a.DSLoadB32(go_vPref0+nt, go_vSmH0Base, goLdsH0+uint16(e*256+nt*32))
		}
		a.SWaitDSCnt(0)
		a.VMovB32(go_vT0+0, rdna4.SImm(0))
		for nt := range uint32(4) {
			a.VLshrrevB32(go_vT0+1, rdna4.SImm(16), go_vPref0+nt)
			a.VCndMaskB32E64(go_vT0+1, rdna4.VReg(go_vPref0+nt), rdna4.VReg(go_vT0+1), go_sOddMask)
			a.VCvtF32F16E64(go_vT0+1, rdna4.VReg(go_vT0+1), false)
			a.VAndB32Lit(go_vT0+1, 0x7FFFFFFF, go_vT0+1)
			a.VAndB32Lit(go_vT0+2, 0x7FFFFFFF, go_vO+nt*8+e)
			a.VMaxNumF32(go_vT0+1, rdna4.VReg(go_vT0+1), go_vT0+2)
			a.VMaxNumF32(go_vT0+0, rdna4.VReg(go_vT0+0), go_vT0+1)
		}
		a.VMaxNumF32DPP(go_vT0+0, go_vT0+0, go_vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(go_vT0+0, go_vT0+0, go_vT0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(go_vT0+1, go_vT0+0, go_sPermX4Lo, go_sPermX4Hi)
		a.VMaxNumF32(go_vT0+0, rdna4.VReg(go_vT0+0), go_vT0+1)
		a.VPermLane16B32(go_vT0+1, go_vT0+0, go_sPermX8Lo, go_sPermX8Hi)
		a.VMaxNumF32(go_vT0+0, rdna4.VReg(go_vT0+0), go_vT0+1)
		a.SAndSaveExecB32(go_sSaveExec, go_sRowLeadMsk)
		a.VAddNcU32(go_vT0+2, rdna4.SImm(e), go_vRiBase)
		a.VLshlAddU32(go_vT0+2, rdna4.VReg(go_vT0+2), rdna4.SImm(1), go_sWaveV)
		a.VLshlrevB32(go_vT0+2, rdna4.SImm(2), go_vT0+2)
		a.DSStoreB32(go_vT0+2, go_vT0+0, goLdsB)
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitGDNOutNormPack4S8(a *rdna4.Asm, vDst uint32) {
	a.VRndneF32(go_vT0+6, rdna4.VReg(go_vT0+6))
	a.VMaxNumF32(go_vT0+6, go_sFNeg127, go_vT0+6)
	a.VMinNumF32(go_vT0+6, go_sF127, go_vT0+6)
	a.VCvtI32F32(go_vT0+6, rdna4.VReg(go_vT0+6))
	a.VAndB32Lit(go_vT0+6, 0xFF, go_vT0+6)
	a.VMovB32DPP(go_vT0+7, go_vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VLshlAddU32(go_vT0+6, rdna4.VReg(go_vT0+7), rdna4.SImm(8), rdna4.VReg(go_vT0+6))
	a.VMovB32DPP(go_vT0+7, go_vT0+6, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VLshlAddU32(vDst, rdna4.VReg(go_vT0+7), rdna4.SImm(16), rdna4.VReg(go_vT0+6))
}

func emitGDNOutNormQuantH0H1Flush(a *rdna4.Asm) {
	for e := range uint32(8) {
		a.VAddNcU32(go_vT0+0, rdna4.SImm(e), go_vRiBase)
		a.VLshlrevB32(go_vT0+1, rdna4.SImm(3), go_vT0+0)
		a.SClause(4)
		a.DSLoadB64(go_vT0+2, go_vT0+1, goLdsB)
		for nt := range uint32(4) {
			a.DSLoadB32(go_vPref0+nt, go_vSmH0Base, goLdsH0+uint16(e*256+nt*32))
		}
		a.SWaitDSCnt(0)
		a.VMaxNumF32(go_vT0+2, rdna4.VReg(go_vT0+2), go_vT0+3)
		a.VMulF32(go_vT0+3, go_sFInv127, go_vT0+2)
		gdnEmitExactDiv(a, exactFDivArgs{go_vInvSc + e, go_sF127, go_vT0 + 2, go_vT0 + 6, go_vT0 + 7, go_vT0 + 8})
		a.VCmpLtF32(go_sFTiny, go_vT0+2)
		a.VCndMaskB32E64(go_vInvSc+e, rdna4.SImm(0), rdna4.VReg(go_vInvSc+e), rdna4.RegVccLo)
		a.SCmpEqU32(go_sWaveV, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("skip_sc_%d", e))
		a.VAddNcU32(go_vT0+4, go_sT0, go_vT0+0)
		a.VCmpGtU32(go_sT, go_vT0+4)
		a.SAndB32(go_sTmp1, rdna4.RegVccLo, go_sRowLeadMsk)
		a.SAndSaveExecB32(go_sSaveExec, go_sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_sc2_%d", e))
		a.VMadU32U24Lit(go_vT0+5, rdna4.VReg(go_vT0+4), 24, go_sWgX)
		a.VLshlrevB32(go_vT0+5, rdna4.SImm(2), go_vT0+5)
		a.GlobalStoreB32Ex(go_vT0+5, go_vT0+3, go_sOutScLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("skip_sc2_%d", e))
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
		a.Label(fmt.Sprintf("skip_sc_%d", e))
		for nt := range uint32(4) {
			a.VLshrrevB32(go_vT0+6, rdna4.SImm(16), go_vPref0+nt)
			a.VCndMaskB32E64(go_vT0+6, rdna4.VReg(go_vPref0+nt), rdna4.VReg(go_vT0+6), go_sOddMask)
			a.VCvtF32F16E64(go_vT0+6, rdna4.VReg(go_vT0+6), false)
			a.VMulF32(go_vT0+6, rdna4.VReg(go_vT0+6), go_vInvSc+e)
			emitGDNOutNormPack4S8(a, go_vPref1+nt)
		}
		a.SAndSaveExecB32(go_sSaveExec, go_sPackMask)
		a.SClause(3)
		for nt := range uint32(4) {
			a.DSStoreB32(go_vSmS8Base, go_vPref1+nt, goLdsM+uint16(e*128+nt*16))
		}
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	for e := range uint32(8) {
		for nt := range uint32(4) {
			a.VMulF32(go_vT0+6, rdna4.VReg(go_vO+nt*8+e), go_vInvSc+e)
			emitGDNOutNormPack4S8(a, go_vPref0+nt)
		}
		a.SAndSaveExecB32(go_sSaveExec, go_sPackMask)
		a.SClause(3)
		for nt := range uint32(4) {
			a.DSStoreB32(go_vSmS8Base, go_vPref0+nt, goLdsH0+uint16(e*128+nt*16))
		}
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SLshlB32(go_sTmp0, go_sWgX, rdna4.SImm(8))
	a.SAddCoU32(go_sPtrLo, go_sOutS8Lo, go_sTmp0)
	a.SAddCoCiU32(go_sPtrHi, go_sOutS8Hi, rdna4.SImm(0))
	a.VLshrrevB32(go_vT0+0, rdna4.SImm(4), go_vLid)
	a.VAndB32(go_vT0+1, rdna4.SImm(15), go_vLid)
	a.VLshlrevB32(go_vT0+1, rdna4.SImm(4), go_vT0+1)
	a.SClause(3)
	a.DSLoadB128(go_vA0, go_vFlushLds, 0*16*128)
	a.DSLoadB128(go_vB0, go_vFlushLds, 1*16*128)
	a.DSLoadB128(go_vB1, go_vFlushLds, 2*16*128)
	a.DSLoadB128(go_vPref0, go_vFlushLds, 3*16*128)
	a.SWaitDSCnt(0)
	flushRegs := [4]uint32{go_vA0, go_vB0, go_vB1, go_vPref0}
	for rs := range uint32(4) {
		a.VAddNcU32(go_vT0+2, rdna4.SImm(rs*16), go_vT0+0)
		a.VAddNcU32(go_vT0+2, go_sT0, go_vT0+2)
		a.VCmpGtU32(go_sT, go_vT0+2)
		a.SAndSaveExecB32(go_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_fl_%d", rs))
		a.VMulLoU32Lit(go_vT0+3, rdna4.VReg(go_vT0+2), 6144)
		a.VAddNcU32(go_vT0+3, rdna4.VReg(go_vT0+3), go_vT0+1)
		a.GlobalStoreB128Ex(go_vT0+3, flushRegs[rs], go_sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("skip_fl_%d", rs))
		a.SMovB32(rdna4.RegExecLo, go_sSaveExec)
	}
}

// BuildGDNChunkOutNormS8RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 3 of Chunkwise Parallel WY GDN fusing 2 adjacent V-heads + per-256 S8 quantize.
// Grid = (24, NChunks, 1), localX = 256 (8 Wave32s). Uses GDNChunkPushConst (104 B).
func BuildGDNChunkOutNormS8RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitGDNOutNormPrologue(a)
	emitGDNOutNormCoords(a)
	a.SMovB32(go_sHi, rdna4.SImm(0))
	a.Label("head_loop")
	emitGDNOutNormQKStep(a)
	emitGDNOutNormQKLoopAndM(a)
	emitGDNOutNormOInterIntra(a)
	emitGDNOutNormRMSAndGate(a)
	emitGDNOutNormDualHeadQuantFlush(a)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkOutNormS8RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "GDNChunkOutNormS8", VGPRCount: 104, SGPRCount: 72, LDSBytes: goLdsBytes,
		KernargSize: 104, MaxWGSize: goLocalX, EnableWGIdY: true, WGPModeZero: false,
		Code: words, KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkOutNormS8): %v", err))
	}
	return spec
}
