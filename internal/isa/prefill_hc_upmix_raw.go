package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	huLocalX    uint32 = 512
	huSmStrideB uint32 = 128 // 32 u32 = 64 FP16, XOR-swizzled conflict-free!
	huXnStrideB uint32 = 512 // 128 u32 = 256 FP16, exact 64*512 = 32,768 B fits in ldsB!
	huLdsA      uint16 = 0
	huLdsB      uint16 = 128 * uint16(huSmStrideB)        // 16,384
	huLdsMax    uint16 = huLdsB + 256*uint16(huSmStrideB) // 49,152 (also huLdsB + 64*512!)
	huLdsBytes  uint32 = uint32(huLdsMax) + 128*4*4       // 51,200 B <= 65,536 B (2 WGs/WGP!)

	// SGPR layout (all SLoadB128 4-SGPR aligned!)
	hu_sBlk256      = 2
	hu_sWgM         = 3
	hu_sLoLo        = 4
	hu_sLoHi        = 5
	hu_sWUpLo       = 6
	hu_sWUpHi       = 7
	hu_sXNLo        = 8
	hu_sXOutLo      = 10
	hu_sXS8Lo       = 12
	hu_sXScLo       = 14
	hu_sT           = 16
	hu_sSubID       = 18
	hu_sSubM        = 19
	hu_sSubN        = 20
	hu_sTileMBase   = 21
	hu_sDBase       = 22
	hu_sStreamC     = 23
	hu_sKNextB      = 24
	hu_sWBaseLo     = 26
	hu_sWBaseHi     = 27
	hu_sPtrLo       = 28
	hu_sPtrHi       = 29
	hu_sTmp0        = 30
	hu_sTmp1        = 31
	hu_sTmp2        = 32
	hu_sSaveExec    = 33
	hu_sSaveExec2   = 34
	hu_sFQuarter    = 35
	hu_sFNegLog2E   = 36
	hu_sFExpMax     = 37
	hu_sF127        = 38
	hu_sFNeg127     = 39
	hu_sFInv127     = 40
	hu_sFTiny       = 41
	hu_sOddMask     = 42
	hu_sEvenMask    = 43
	hu_sLeaderMask  = 44
	hu_sRowLeadMask = 45
	hu_sWRowStrideB = 46
	hu_sXor96       = 47
	hu_sPermX4Lo    = 48
	hu_sPermX4Hi    = 49
	hu_sPermX8Lo    = 50
	hu_sPermX8Hi    = 51

	// VGPR layout (EXACTLY 192 VGPRs -> 8 waves/SIMD = 32 waves/WGP = 2 WGs/WGP!)
	hu_vAccX0   = 0
	hu_vC0      = 64
	hu_vC1      = 96
	hu_vA0      = 128
	hu_vA1      = 132
	hu_vB0      = 136
	hu_vB1      = 140
	hu_vPrefW   = 144
	hu_vPrefLo0 = 160
	hu_vPrefLo1 = 164
	hu_vXN      = 168
	hu_vLid     = 176
	hu_vSmWrAB  = 177
	hu_vLoOff0  = 178
	hu_vLoOff1  = 179
	hu_vMOk0    = 180
	hu_vMOk1    = 181
	hu_vWOff0   = 182
	hu_vSmRdA0  = 183
	hu_vSmRdB0  = 184
	hu_vSmWrXN  = 185
	hu_vSmRdXN  = 186
	hu_vT0      = 187
	hu_vT1      = 188
	hu_vT2      = 189
	hu_vT3      = 190
)

func emitHCUpMixPrologue(a *rdna4.Asm) {
	a.VMovB32(hu_vLid, rdna4.VReg(0))
	a.SMovB32(hu_sBlk256, rdna4.RegTTmp9)
	a.SMovB32(hu_sWgM, rdna4.RegTTmp7)

	a.SLoadB128(hu_sLoLo, 0, 0x00)
	a.SLoadB128(hu_sXNLo, 0, 0x10)
	a.SLoadB128(hu_sXS8Lo, 0, 0x20)
	a.SLoadB64(hu_sT, 0, 0x30)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(hu_vT0, rdna4.SImm(5), hu_vLid)
	a.VReadLaneB32(hu_sSubID, hu_vT0, rdna4.SImm(0))
	a.SLshrB32(hu_sSubM, hu_sSubID, rdna4.SImm(2))
	a.SAndB32(hu_sSubN, hu_sSubID, rdna4.SImm(3))
	a.SLshlB32(hu_sTileMBase, hu_sWgM, rdna4.SImm(7))
	a.SLshlB32(hu_sDBase, hu_sBlk256, rdna4.SImm(8))

	a.SMovB32Lit(hu_sFQuarter, 0x3E800000)
	a.SMovB32Lit(hu_sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(hu_sFExpMax, 0x42C80000)
	a.SMovB32Lit(hu_sF127, 0x42FE0000)
	a.SMovB32Lit(hu_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(hu_sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(hu_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(hu_sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(hu_sEvenMask, 0x55555555)
	a.SMovB32Lit(hu_sLeaderMask, 0x11111111)
	a.SMovB32Lit(hu_sRowLeadMask, 0x00010001)
	a.SMovB32Lit(hu_sWRowStrideB, 64*640)
	a.SMovB32Lit(hu_sXor96, 96)
	a.SMovB32Lit(hu_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(hu_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(hu_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(hu_sPermX8Hi, 0x76543210)

	for r := range uint32(64) {
		a.VMovB32(hu_vAccX0+r, rdna4.SImm(0))
	}
}

func emitHCUpMixCoords(a *rdna4.Asm) {
	a.VLshrrevB32(hu_vT0, rdna4.SImm(3), hu_vLid)
	a.VAndB32(hu_vT1, rdna4.SImm(7), hu_vLid)
	a.VLshlrevB32(hu_vT1, rdna4.SImm(4), hu_vT1)
	a.VAndB32(hu_vT2, rdna4.SImm(7), hu_vT0)
	a.VLshlrevB32(hu_vT2, rdna4.SImm(4), hu_vT2)
	a.VXorB32(hu_vT2, rdna4.VReg(hu_vT1), hu_vT2)
	a.VLshlAddU32(hu_vSmWrAB, rdna4.VReg(hu_vT0), rdna4.SImm(7), rdna4.VReg(hu_vT2))

	a.VAddNcU32(hu_vT2, hu_sTileMBase, hu_vT0)
	a.VCmpGtU32(hu_sT, hu_vT2)
	a.VCndMaskB32E64(hu_vMOk0, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(hu_vT2, rdna4.VReg(hu_vMOk0), hu_vT2)
	a.VMadU32U24Lit(hu_vLoOff0, rdna4.VReg(hu_vT2), 640, rdna4.VReg(hu_vT1))

	a.VAddNcU32Lit(hu_vT2, 64, hu_vT0)
	a.VAddNcU32(hu_vT2, hu_sTileMBase, hu_vT2)
	a.VCmpGtU32(hu_sT, hu_vT2)
	a.VCndMaskB32E64(hu_vMOk1, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(hu_vT2, rdna4.VReg(hu_vMOk1), hu_vT2)
	a.VMadU32U24Lit(hu_vLoOff1, rdna4.VReg(hu_vT2), 640, rdna4.VReg(hu_vT1))

	a.VMadU32U24Lit(hu_vWOff0, rdna4.VReg(hu_vT0), 640, rdna4.VReg(hu_vT1))

	a.VAndB32(hu_vT0, rdna4.SImm(15), hu_vLid)
	a.VLshrrevB32(hu_vT1, rdna4.SImm(4), hu_vLid)
	a.VAndB32(hu_vT1, rdna4.SImm(1), hu_vT1)
	a.VLshlrevB32(hu_vT2, rdna4.SImm(4), hu_vT1)
	a.VAndB32(hu_vT3, rdna4.SImm(7), hu_vT0)
	a.VLshlrevB32(hu_vT3, rdna4.SImm(4), hu_vT3)
	a.VXorB32(hu_vT2, rdna4.VReg(hu_vT2), hu_vT3)

	a.SLshlB32(hu_sTmp0, hu_sSubM, rdna4.SImm(5))
	a.VAddNcU32(hu_vT3, hu_sTmp0, hu_vT0)
	a.VLshlAddU32(hu_vSmRdA0, rdna4.VReg(hu_vT3), rdna4.SImm(7), rdna4.VReg(hu_vT2))

	a.SLshlB32(hu_sTmp0, hu_sSubN, rdna4.SImm(6))
	a.VAddNcU32(hu_vT3, hu_sTmp0, hu_vT0)
	a.VLshlAddU32(hu_vSmRdB0, rdna4.VReg(hu_vT3), rdna4.SImm(7), rdna4.VReg(hu_vT2))
	a.VAddNcU32Lit(hu_vSmRdB0, uint32(huLdsB), hu_vSmRdB0)

	a.VLshrrevB32(hu_vT2, rdna4.SImm(5), hu_vLid)
	a.VAndB32(hu_vT3, rdna4.SImm(31), hu_vLid)
	a.VLshlrevB32(hu_vT3, rdna4.SImm(4), hu_vT3)
	a.VLshlAddU32(hu_vSmWrXN, rdna4.VReg(hu_vT2), rdna4.SImm(9), rdna4.VReg(hu_vT3))
	a.VAddNcU32Lit(hu_vSmWrXN, uint32(huLdsB), hu_vSmWrXN)

	a.SAndB32(hu_sTmp0, hu_sSubM, rdna4.SImm(1))
	a.SLshlB32(hu_sTmp0, hu_sTmp0, rdna4.SImm(5))
	a.VLshlAddU32(hu_vT1, rdna4.VReg(hu_vT1), rdna4.SImm(3), hu_sTmp0)
	a.SLshlB32(hu_sTmp0, hu_sSubN, rdna4.SImm(6))
	a.VAddNcU32(hu_vT0, hu_sTmp0, hu_vT0)
	a.VLshrrevB32(hu_vT0, rdna4.SImm(1), hu_vT0)
	a.VLshlrevB32(hu_vT0, rdna4.SImm(2), hu_vT0)
	a.VLshlAddU32(hu_vSmRdXN, rdna4.VReg(hu_vT1), rdna4.SImm(9), rdna4.VReg(hu_vT0))
	a.VAddNcU32Lit(hu_vSmRdXN, uint32(huLdsB), hu_vSmRdXN)
}

func emitHCUpMixPrefetch(a *rdna4.Asm, sKOffB uint32) {
	a.SAddCoU32(hu_sPtrLo, hu_sWBaseLo, sKOffB)
	a.SAddCoCiU32(hu_sPtrHi, hu_sWBaseHi, rdna4.SImm(0))
	a.GlobalLoadB128(hu_vPrefW+0, hu_vWOff0, hu_sPtrLo, 0)
	for p := uint32(1); p < 4; p++ {
		a.SAddCoU32(hu_sPtrLo, hu_sPtrLo, hu_sWRowStrideB)
		a.SAddCoCiU32(hu_sPtrHi, hu_sPtrHi, rdna4.SImm(0))
		a.GlobalLoadB128(hu_vPrefW+p*4, hu_vWOff0, hu_sPtrLo, 0)
	}
	a.SAddCoU32(hu_sPtrLo, hu_sLoLo, sKOffB)
	a.SAddCoCiU32(hu_sPtrHi, hu_sLoHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128(hu_vPrefLo0, hu_vLoOff0, hu_sPtrLo, 0)
	a.GlobalLoadB128(hu_vPrefLo1, hu_vLoOff1, hu_sPtrLo, 0)
}

func emitHCUpMixCommit(a *rdna4.Asm) {
	for i := range uint32(4) {
		a.VAndB32(hu_vPrefLo0+i, rdna4.VReg(hu_vMOk0), hu_vPrefLo0+i)
		a.VAndB32(hu_vPrefLo1+i, rdna4.VReg(hu_vMOk1), hu_vPrefLo1+i)
	}
	a.SClause(5)
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefLo0, huLdsA)
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefLo1, huLdsA+uint16(64*huSmStrideB))
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefW+0, huLdsB)
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefW+4, huLdsB+uint16(64*huSmStrideB))
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefW+8, huLdsB+uint16(128*huSmStrideB))
	a.DSStoreB128(hu_vSmWrAB, hu_vPrefW+12, huLdsB+uint16(192*huSmStrideB))
}

func emitHCUpMixWMMA(a *rdna4.Asm, doSplitBarrier bool) {
	for ks := range uint32(4) {
		a.SClause(2)
		a.DSLoadB128(hu_vA0, hu_vSmRdA0, 0)
		a.DSLoadB128(hu_vA1, hu_vSmRdA0, uint16(16*huSmStrideB))
		a.DSLoadB128(hu_vB0, hu_vSmRdB0, 0)
		a.SWaitDSCnt(0)
		for hn := range uint32(4) {
			curB, nxtB := uint32(hu_vB0), uint32(hu_vB1)
			if hn&1 == 1 {
				curB, nxtB = hu_vB1, hu_vB0
			}
			if hn < 3 {
				a.DSLoadB128(nxtB, hu_vSmRdB0, uint16((hn+1)*16*huSmStrideB))
			} else if ks == 3 && doSplitBarrier {
				a.SBarrierSignal()
			}
			a.VWmmaF16F32(hu_vC0+hn*8, hu_vA0, curB, hu_vC0+hn*8)
			a.VWmmaF16F32(hu_vC1+hn*8, hu_vA1, curB, hu_vC1+hn*8)
			if hn < 3 {
				a.SWaitDSCnt(0)
			}
		}
		if ks&1 == 0 {
			a.VXorB32(hu_vSmRdA0, rdna4.SImm(32), hu_vSmRdA0)
			a.VXorB32(hu_vSmRdB0, rdna4.SImm(32), hu_vSmRdB0)
		} else {
			a.VXorB32(hu_vSmRdA0, hu_sXor96, hu_vSmRdA0)
			a.VXorB32(hu_vSmRdB0, hu_sXor96, hu_vSmRdB0)
		}
	}
	if doSplitBarrier {
		a.SBarrierWait()
	}
}

func emitHCUpMixBuildXNOffs(a *rdna4.Asm, vDst, mTileOff uint32) {
	a.VLshrrevB32(hu_vT0, rdna4.SImm(5), hu_vLid)
	a.VAndB32(hu_vT1, rdna4.SImm(31), hu_vLid)
	a.VLshlrevB32(hu_vT1, rdna4.SImm(4), hu_vT1)
	a.SLshlB32(hu_sTmp0, hu_sDBase, rdna4.SImm(1))
	a.VAddNcU32(hu_vT1, hu_sTmp0, hu_vT1)
	for rs := range uint32(4) {
		a.VAddNcU32Lit(hu_vT2, mTileOff+rs*16, hu_vT0)
		a.VAddNcU32(hu_vT2, hu_sTileMBase, hu_vT2)
		a.VCmpGtU32(hu_sT, hu_vT2)
		a.VCndMaskB32E64(hu_vT2, rdna4.SImm(0), rdna4.VReg(hu_vT2), rdna4.RegVccLo)
		a.VMulLoU32Lit(hu_vT2, rdna4.VReg(hu_vT2), 20480)
		a.VAddNcU32(vDst+rs, rdna4.VReg(hu_vT2), hu_vT1)
	}
}

func emitHCUpMixFromLDS(a *rdna4.Asm, vAccBase, vCBase uint32, rdImmBase uint16) {
	for hn := range uint32(4) {
		hnOff := rdImmBase + uint16(hn*32)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSLoadB32(hu_vXN+e, hu_vSmRdXN, hnOff+uint16(e*huXnStrideB))
		}
		a.SWaitDSCnt(0)
		for q := range uint32(2) {
			eBase := q * 4
			for i := range uint32(4) {
				a.VLshrrevB32(hu_vA0+i, rdna4.SImm(16), hu_vXN+eBase+i)
				a.VCndMaskB32E64(hu_vA0+i, rdna4.VReg(hu_vXN+eBase+i), rdna4.VReg(hu_vA0+i), hu_sOddMask)
				a.VMulF32(hu_vA1+i, hu_sFNegLog2E, vCBase+hn*8+eBase+i)
			}
			for i := range uint32(4) {
				a.VCvtF32F16E64(hu_vA0+i, rdna4.VReg(hu_vA0+i), false)
				a.VExpF32(hu_vA1+i, rdna4.VReg(hu_vA1+i))
			}
			for i := range uint32(4) {
				a.VAddF32(hu_vA1+i, rdna4.SFltPos1, hu_vA1+i)
			}
			for i := range uint32(4) {
				a.VRcpF32(hu_vA1+i, rdna4.VReg(hu_vA1+i))
			}
			for i := range uint32(4) {
				a.VFmacF32(vAccBase+hn*8+eBase+i, rdna4.VReg(hu_vA0+i), hu_vA1+i)
			}
		}
	}
}

func emitHCUpMixStreamLoop(a *rdna4.Asm) {
	a.SMovB32(hu_sStreamC, rdna4.SImm(0))
	a.Label("stream_loop")

	for r := range uint32(64) {
		a.VMovB32(hu_vC0+r, rdna4.SImm(0))
	}
	a.SMulI32Lit(hu_sTmp0, hu_sStreamC, 2560)
	a.SAddCoU32(hu_sTmp0, hu_sTmp0, hu_sDBase)
	a.SMovB32Lit(hu_sTmp2, 640)
	a.SMulI32(hu_sTmp1, hu_sTmp0, hu_sTmp2)
	a.SMulHiU32(hu_sTmp2, hu_sTmp0, hu_sTmp2)
	a.SAddCoU32(hu_sWBaseLo, hu_sWUpLo, hu_sTmp1)
	a.SAddCoCiU32(hu_sWBaseHi, hu_sWUpHi, hu_sTmp2)

	a.SMovB32(hu_sKNextB, rdna4.SImm(0))
	emitHCUpMixPrefetch(a, hu_sKNextB)
	a.SWaitLoadCnt(0)
	emitHCUpMixCommit(a)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32Lit(hu_sKNextB, 128)
	a.Label("k_loop")
	emitHCUpMixPrefetch(a, hu_sKNextB)
	emitHCUpMixWMMA(a, true)
	a.SWaitLoadCnt(0)
	emitHCUpMixCommit(a)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32Lit(hu_sKNextB, hu_sKNextB, 128)
	a.SCmpLtU32Lit(hu_sKNextB, 640)
	a.SCBranchSCC1("k_loop")

	emitHCUpMixBuildXNOffs(a, hu_vPrefLo0, 0)
	emitHCUpMixBuildXNOffs(a, hu_vPrefLo1, 64)
	a.SMulI32Lit(hu_sTmp0, hu_sStreamC, 5120)
	a.SAddCoU32(hu_sPtrLo, hu_sXNLo, hu_sTmp0)
	a.SAddCoCiU32(hu_sPtrHi, hu_sXNLo+1, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(hu_vPrefW+0, hu_vPrefLo0+0, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+4, hu_vPrefLo0+1, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+8, hu_vPrefLo0+2, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+12, hu_vPrefLo0+3, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	emitHCUpMixWMMA(a, true)

	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+0, 0)
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+4, uint16(16*huXnStrideB))
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+8, uint16(32*huXnStrideB))
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+12, uint16(48*huXnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(3)
	a.GlobalLoadB128Ex(hu_vPrefW+0, hu_vPrefLo1+0, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+4, hu_vPrefLo1+1, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+8, hu_vPrefLo1+2, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hu_vPrefW+12, hu_vPrefLo1+3, hu_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SCmpLtU32(hu_sSubM, rdna4.SImm(2))
	a.SCBranchSCC0("skip_mix_m0")
	emitHCUpMixFromLDS(a, hu_vAccX0, hu_vC0, 0)
	emitHCUpMixFromLDS(a, hu_vAccX0+32, hu_vC1, uint16(16*huXnStrideB))
	a.Label("skip_mix_m0")
	a.SBarrier()

	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+0, 0)
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+4, uint16(16*huXnStrideB))
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+8, uint16(32*huXnStrideB))
	a.DSStoreB128(hu_vSmWrXN, hu_vPrefW+12, uint16(48*huXnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGeU32(hu_sSubM, rdna4.SImm(2))
	a.SCBranchSCC0("skip_mix_m1")
	emitHCUpMixFromLDS(a, hu_vAccX0, hu_vC0, 0)
	emitHCUpMixFromLDS(a, hu_vAccX0+32, hu_vC1, uint16(16*huXnStrideB))
	a.Label("skip_mix_m1")
	a.SBarrier()

	a.SAddCoU32(hu_sStreamC, hu_sStreamC, rdna4.SImm(1))
	a.SCmpLtU32(hu_sStreamC, rdna4.SImm(4))
	a.SCBranchSCC1("stream_loop")
}

func emitHCUpMixXOutStage(a *rdna4.Asm, ms, vAccBase uint32, outXAsF16 bool) {
	a.SLshlB32(hu_sTmp0, hu_sSubN, rdna4.SImm(7))
	a.VLshlAddU32(hu_vB1+0, rdna4.VReg(hu_vB0+1), rdna4.SImm(1), hu_sTmp0)
	a.VLshlAddU32(hu_vB1+0, rdna4.VReg(hu_vXN+7), rdna4.SImm(9), rdna4.VReg(hu_vB1+0))

	for e := range uint32(8) {
		a.VAddNcU32(hu_vT2, rdna4.SImm(e), hu_vB0+3)
		a.VAddNcU32(hu_vT3, hu_sTileMBase, hu_vT2)
		a.VCmpGtU32(hu_sT, hu_vT3)
		a.SMovB32(hu_sSaveExec2, rdna4.RegVccLo)

		a.VMovB32(hu_vT0, rdna4.SImm(0))
		for hn := range uint32(4) {
			vR := vAccBase + hn*8 + e
			a.VMulF32(vR, hu_sFQuarter, vR)
			a.VAndB32Lit(hu_vT1, 0x7FFFFFFF, vR)
			a.VMaxNumF32(hu_vT0, rdna4.VReg(hu_vT0), hu_vT1)
			if outXAsF16 {
				a.VMovB32DPP(hu_vA0+0, vR, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(hu_vA0+1, rdna4.VReg(vR))
				a.VCvtF16F32E64(hu_vA0+2, rdna4.VReg(hu_vA0+0))
				a.VPackB32F16(hu_vPrefW+hn, rdna4.VReg(hu_vA0+1), rdna4.VReg(hu_vA0+2))
			}
		}

		if outXAsF16 {
			a.SAndSaveExecB32(hu_sSaveExec, hu_sEvenMask)
			a.SClause(3)
			for hn := range uint32(4) {
				a.DSStoreB32(hu_vB1+0, hu_vPrefW+hn, uint16(e*512+hn*32))
			}
			a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
		} else {
			a.SAndSaveExecB32(hu_sSaveExec, hu_sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("skip_xf32_%d_%d", ms, e))
			a.VMulLoU32Lit(hu_vA0+1, rdna4.VReg(hu_vT3), 10240)
			a.VAddNcU32(hu_vA0+1, rdna4.VReg(hu_vA0+1), hu_vB1+3)
			a.SClause(3)
			for hn := range uint32(4) {
				a.GlobalStoreB32NT(hu_vA0+1, vAccBase+hn*8+e, hu_sXOutLo, int32(hn*64))
			}
			a.Label(fmt.Sprintf("skip_xf32_%d_%d", ms, e))
			a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
		}

		a.VMaxNumF32DPP(hu_vT0, hu_vT0, hu_vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(hu_vT0, hu_vT0, hu_vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(hu_vT1, hu_vT0, hu_sPermX4Lo, hu_sPermX4Hi)
		a.VMaxNumF32(hu_vT0, rdna4.VReg(hu_vT0), hu_vT1)
		a.VPermLane16B32(hu_vT1, hu_vT0, hu_sPermX8Lo, hu_sPermX8Hi)
		a.VMaxNumF32(hu_vT0, rdna4.VReg(hu_vT0), hu_vT1)

		a.SAndSaveExecB32(hu_sSaveExec, hu_sRowLeadMask)
		a.VLshlAddU32(hu_vT1, rdna4.VReg(hu_vT2), rdna4.SImm(2), hu_sSubN)
		a.VLshlrevB32(hu_vT1, rdna4.SImm(2), hu_vT1)
		a.DSStoreB32(hu_vT1, hu_vT0, huLdsMax)
		a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitHCUpMixXOutFlushF16(a *rdna4.Asm, ms uint32) {
	a.VLshrrevB32(hu_vA0+0, rdna4.SImm(5), hu_vLid)
	a.VAndB32(hu_vA0+1, rdna4.SImm(31), hu_vLid)
	a.VLshlrevB32(hu_vA0+1, rdna4.SImm(4), hu_vA0+1)
	a.VLshlAddU32(hu_vA0+2, rdna4.VReg(hu_vA0+0), rdna4.SImm(9), rdna4.VReg(hu_vA0+1))
	a.SClause(3)
	a.DSLoadB128(hu_vPrefW+0, hu_vA0+2, 0)
	a.DSLoadB128(hu_vPrefW+4, hu_vA0+2, 16*512)
	a.DSLoadB128(hu_vPrefW+8, hu_vA0+2, 32*512)
	a.DSLoadB128(hu_vPrefW+12, hu_vA0+2, 48*512)
	a.SWaitDSCnt(0)
	a.SLshlB32(hu_sTmp0, hu_sDBase, rdna4.SImm(1))
	a.VAddNcU32(hu_vA0+3, hu_sTmp0, hu_vA0+1)
	for rs := range uint32(4) {
		a.VAddNcU32Lit(hu_vT0, rs*32+ms*16, hu_vA0+0)
		a.VAddNcU32(hu_vT0, hu_sTileMBase, hu_vT0)
		a.VCmpGtU32(hu_sT, hu_vT0)
		a.SAndSaveExecB32(hu_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_xflush_%d_%d", ms, rs))
		a.VMulLoU32Lit(hu_vT1, rdna4.VReg(hu_vT0), 5120)
		a.VAddNcU32(hu_vT1, rdna4.VReg(hu_vT1), hu_vA0+3)
		a.GlobalStoreB128Ex(hu_vT1, hu_vPrefW+rs*4, hu_sXOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("skip_xflush_%d_%d", ms, rs))
		a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
	}
	a.SBarrier()
}

func emitHCUpMixQuantS8(a *rdna4.Asm, ms, vAccBase uint32) {
	a.SLshlB32(hu_sTmp0, hu_sSubN, rdna4.SImm(6))
	a.VAddNcU32(hu_vB1+0, hu_sTmp0, hu_vB0+1)
	a.VLshlAddU32(hu_vB1+0, rdna4.VReg(hu_vXN+7), rdna4.SImm(8), rdna4.VReg(hu_vB1+0))

	for e := range uint32(8) {
		a.VAddNcU32(hu_vT2, rdna4.SImm(e), hu_vB0+3)
		a.VLshlrevB32(hu_vT1, rdna4.SImm(4), hu_vT2)
		a.DSLoadB128(hu_vA1, hu_vT1, huLdsMax)
		a.VAddNcU32(hu_vT3, hu_sTileMBase, hu_vT2)
		a.VCmpGtU32(hu_sT, hu_vT3)
		a.SMovB32(hu_sSaveExec2, rdna4.RegVccLo)
		a.SWaitDSCnt(0)

		a.VMaxNumF32(hu_vA1+0, rdna4.VReg(hu_vA1+0), hu_vA1+1)
		a.VMaxNumF32(hu_vA1+2, rdna4.VReg(hu_vA1+2), hu_vA1+3)
		a.VMaxNumF32(hu_vT0, rdna4.VReg(hu_vA1+0), hu_vA1+2)
		a.VMulF32(hu_vT1, hu_sFInv127, hu_vT0)
		emitExactFDiv32(a, exactFDivArgs{hu_vA1 + 0, hu_sF127, hu_vT0, hu_vA0 + 0, hu_vA0 + 1, hu_vA0 + 2})
		a.VCmpLtF32(hu_sFTiny, hu_vT0)
		a.VCndMaskB32E64(hu_vA1+0, rdna4.SImm(0), rdna4.VReg(hu_vA1+0), rdna4.RegVccLo)

		a.SCmpEqU32(hu_sSubN, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("skip_xsc_%d_%d", ms, e))
		a.SAndB32(hu_sTmp1, hu_sSaveExec2, hu_sRowLeadMask)
		a.SAndSaveExecB32(hu_sSaveExec, hu_sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_xsc2_%d_%d", ms, e))
		a.VMadU32U24Lit(hu_vA0+0, rdna4.VReg(hu_vT3), 10, hu_sBlk256)
		a.VLshlrevB32(hu_vA0+0, rdna4.SImm(2), hu_vA0+0)
		a.GlobalStoreB32(hu_vA0+0, hu_vT1, hu_sXScLo, 0)
		a.Label(fmt.Sprintf("skip_xsc2_%d_%d", ms, e))
		a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
		a.Label(fmt.Sprintf("skip_xsc_%d_%d", ms, e))

		for hn := range uint32(4) {
			vR := vAccBase + hn*8 + e
			a.VMulF32(hu_vA0+0, rdna4.VReg(vR), hu_vA1+0)
			a.VRndneF32(hu_vA0+0, rdna4.VReg(hu_vA0+0))
			a.VMaxNumF32(hu_vA0+0, hu_sFNeg127, hu_vA0+0)
			a.VMinNumF32(hu_vA0+0, hu_sF127, hu_vA0+0)
			a.VCvtI32F32(hu_vA0+0, rdna4.VReg(hu_vA0+0))
			a.VAndB32Lit(hu_vA0+0, 0xFF, hu_vA0+0)
			a.VMovB32DPP(hu_vA0+1, hu_vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VLshlAddU32(hu_vA0+0, rdna4.VReg(hu_vA0+1), rdna4.SImm(8), rdna4.VReg(hu_vA0+0))
			a.VMovB32DPP(hu_vA0+1, hu_vA0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VLshlAddU32(hu_vPrefW+hn, rdna4.VReg(hu_vA0+1), rdna4.SImm(16), rdna4.VReg(hu_vA0+0))
		}
		a.SAndSaveExecB32(hu_sSaveExec, hu_sLeaderMask)
		a.SClause(3)
		for hn := range uint32(4) {
			a.DSStoreB32(hu_vB1+0, hu_vPrefW+hn, uint16(e*256+hn*16))
		}
		a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitHCUpMixS8Flush(a *rdna4.Asm, ms uint32) {
	a.VLshrrevB32(hu_vA0+0, rdna4.SImm(4), hu_vLid)
	a.VAndB32(hu_vA0+1, rdna4.SImm(15), hu_vLid)
	a.VLshlrevB32(hu_vA0+1, rdna4.SImm(4), hu_vA0+1)
	a.VLshlAddU32(hu_vA0+2, rdna4.VReg(hu_vA0+0), rdna4.SImm(8), rdna4.VReg(hu_vA0+1))
	a.SClause(1)
	a.DSLoadB128(hu_vPrefW+0, hu_vA0+2, 0)
	a.DSLoadB128(hu_vPrefW+4, hu_vA0+2, 32*256)
	a.SWaitDSCnt(0)
	a.VAddNcU32(hu_vA0+3, hu_sDBase, hu_vA0+1)
	for rs := range uint32(2) {
		a.VAddNcU32Lit(hu_vT2, rs*32, hu_vA0+0)
		a.VLshrrevB32(hu_vT0, rdna4.SImm(4), hu_vT2)
		a.VAndB32(hu_vT1, rdna4.SImm(15), hu_vT2)
		a.VLshlAddU32(hu_vT0, rdna4.VReg(hu_vT0), rdna4.SImm(5), rdna4.VReg(hu_vT1))
		a.VAddNcU32Lit(hu_vT0, ms*16, hu_vT0)
		a.VAddNcU32(hu_vT0, hu_sTileMBase, hu_vT0)
		a.VCmpGtU32(hu_sT, hu_vT0)
		a.SAndSaveExecB32(hu_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_s8flush_%d_%d", ms, rs))
		a.VMulLoU32Lit(hu_vT1, rdna4.VReg(hu_vT0), 2560)
		a.VAddNcU32(hu_vT1, rdna4.VReg(hu_vT1), hu_vA0+3)
		a.GlobalStoreB128(hu_vT1, hu_vPrefW+rs*4, hu_sXS8Lo, 0)
		a.Label(fmt.Sprintf("skip_s8flush_%d_%d", ms, rs))
		a.SMovB32(rdna4.RegExecLo, hu_sSaveExec)
	}
	if ms == 0 {
		a.SBarrier()
	}
}

func emitHCUpMixEpilogue(a *rdna4.Asm, outXAsF16 bool) {
	a.VAndB32(hu_vB0+0, rdna4.SImm(31), hu_vLid)
	a.VAndB32(hu_vB0+1, rdna4.SImm(15), hu_vB0+0)
	a.VLshrrevB32(hu_vB0+2, rdna4.SImm(4), hu_vB0+0)
	a.VLshlrevB32(hu_vB0+2, rdna4.SImm(3), hu_vB0+2)

	a.SLshlB32(hu_sTmp0, hu_sSubN, rdna4.SImm(6))
	a.SAddCoU32(hu_sTmp0, hu_sDBase, hu_sTmp0)
	a.VAddNcU32(hu_vB1+2, hu_sTmp0, hu_vB0+1)
	if outXAsF16 {
		a.VLshlrevB32(hu_vB1+3, rdna4.SImm(1), hu_vB1+2)
	} else {
		a.VLshlrevB32(hu_vB1+3, rdna4.SImm(2), hu_vB1+2)
	}

	for ms := range uint32(2) {
		vAccBase := hu_vAccX0 + ms*32
		a.SLshlB32(hu_sTmp0, hu_sSubM, rdna4.SImm(5))
		if ms == 1 {
			a.SAddCoU32(hu_sTmp0, hu_sTmp0, rdna4.SImm(16))
		}
		a.VAddNcU32(hu_vB0+3, hu_sTmp0, hu_vB0+2)
		a.SLshlB32(hu_sTmp0, hu_sSubM, rdna4.SImm(4))
		a.VAddNcU32(hu_vXN+7, hu_sTmp0, hu_vB0+2)

		emitHCUpMixXOutStage(a, ms, vAccBase, outXAsF16)
		if outXAsF16 {
			emitHCUpMixXOutFlushF16(a, ms)
		}
		emitHCUpMixQuantS8(a, ms, vAccBase)
		emitHCUpMixS8Flush(a, ms)
	}
}

// BuildFusedHCUpMixQuant256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA kernel fusing hc_up + HCMixUp + per-256-block S8 quantization (F32 or FP16 XOut).
// Grid = (D/256 = 10, ceil(T/128), 1), localX = 512 (16 Wave32s = 4M x 4N).
// Uses FusedHCUpMixQuant256PushConst (56 B -> 64 B).
func BuildFusedHCUpMixQuant256RawSpec(name string, outXAsF16 bool) rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitHCUpMixPrologue(a)
	emitHCUpMixCoords(a)
	emitHCUpMixStreamLoop(a)
	emitHCUpMixEpilogue(a, outXAsF16)
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildFusedHCUpMixQuant256RawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   192,
		SGPRCount:   56,
		LDSBytes:    huLdsBytes,
		KernargSize: 56,
		MaxWGSize:   huLocalX,
		EnableWGIdY: true,
		WGPModeZero: false,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
