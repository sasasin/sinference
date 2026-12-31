package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hdLocalX    uint32 = 512
	hdSmStrideB uint32 = 128 // 32 u32 = 64 FP16, XOR-swizzled conflict-free!
	hdLdsA      uint16 = 0
	hdLdsB      uint16 = 64 * uint16(hdSmStrideB) // 8,192
	hdLdsBytes  uint32 = (64 + 336) * hdSmStrideB // 51,200 B <= 65,536 B (2 WGs/WGP!)

	// SGPR layout (SLoadB128 4-SGPR aligned!)
	hd_sWgM       = 2
	hd_sXLo       = 4
	hd_sXHi       = 5
	hd_sWLo       = 6
	hd_sWHi       = 7
	hd_sYLo       = 8
	hd_sYHi       = 9
	hd_sY2Lo      = 10
	hd_sM         = 12
	hd_sN         = 13
	hd_sK         = 14
	hd_sFlags     = 16
	hd_sSubID     = 20
	hd_sSubM      = 21
	hd_sSubN      = 22
	hd_sIsInjWave = 23
	hd_sTileMBase = 24
	hd_sKBytes    = 25
	hd_sKNextB    = 26
	hd_sWStride64 = 27
	hd_sPtrLo     = 28
	hd_sPtrHi     = 29
	hd_sWPtrLo    = 30
	hd_sWPtrHi    = 31
	hd_sTmp0      = 32
	hd_sTmp1      = 33
	hd_sSaveExec  = 35
	hd_sSaveExec2 = 36
	hd_sFQuarter  = 37
	hd_sFNegLog2E = 38
	hd_sFExpMax   = 39
	hd_sEvenMask  = 40
	hd_sYRowBytes = 41
	hd_sXor64     = 42
	hd_sXor96     = 43

	// VGPR layout (120 VGPRs <= 128 -> 12 waves/SIMD!)
	hd_vC        = 0
	hd_vA0       = 48
	hd_vA1       = 52
	hd_vB0       = 56
	hd_vB1       = 60
	hd_vB2       = 64
	hd_vB3       = 68
	hd_vPrefX    = 72
	hd_vPrefW    = 76
	hd_vPrefW5   = 96
	hd_vLid      = 100
	hd_vSmWr     = 101
	hd_vSmRdA0   = 102
	hd_vSmRdA1   = 103
	hd_vSmRdA2   = 104
	hd_vSmRdA3   = 105
	hd_vSmRdB0   = 106
	hd_vSmRdB1   = 107
	hd_vSmRdB2   = 108
	hd_vSmRdB3   = 109
	hd_vXOff     = 110
	hd_vWOff0    = 111
	hd_vWOff5    = 112
	hd_vMOkMask  = 113
	hd_vW5OkMask = 114
	hd_vT0       = 115
	hd_vT1       = 116
	hd_vT2       = 117
)

func emitHCDownPrologue(a *rdna4.Asm) {
	a.VMovB32(hd_vLid, rdna4.VReg(0))
	a.SMovB32(hd_sWgM, rdna4.RegTTmp9)

	a.SLoadB128(hd_sXLo, 0, 0x00)
	a.SLoadB128(hd_sYLo, 0, 0x10)
	a.SLoadB128(hd_sM, 0, 0x20)
	a.SLoadB32(hd_sFlags, 0, 0x30)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(hd_vT0, rdna4.SImm(5), hd_vLid)
	a.VReadLaneB32(hd_sSubID, hd_vT0, rdna4.SImm(0))
	a.SLshrB32(hd_sSubM, hd_sSubID, rdna4.SImm(2))
	a.SAndB32(hd_sSubN, hd_sSubID, rdna4.SImm(3))

	a.SAndB32(hd_sTmp0, hd_sFlags, rdna4.SImm(8))
	a.SCmpLgU32(hd_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(hd_sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SCmpEqU32(hd_sSubN, rdna4.SImm(3))
	a.SCSelectB32(hd_sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(hd_sIsInjWave, hd_sTmp0, hd_sTmp1)

	a.SLshlB32(hd_sTileMBase, hd_sWgM, rdna4.SImm(6))
	a.SLshlB32(hd_sKBytes, hd_sK, rdna4.SImm(1))
	a.SLshlB32(hd_sWStride64, hd_sKBytes, rdna4.SImm(6))
	a.SMovB32Lit(hd_sFQuarter, 0x3E800000)
	a.SMovB32Lit(hd_sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(hd_sFExpMax, 0x42C80000)
	a.SMovB32Lit(hd_sEvenMask, 0x55555555)
	a.SMovB32Lit(hd_sYRowBytes, 640)
	a.SMovB32Lit(hd_sXor64, 64)
	a.SMovB32Lit(hd_sXor96, 96)

	for r := range uint32(48) {
		a.VMovB32(hd_vC+r, rdna4.SImm(0))
	}
}

func emitHCDownCoords(a *rdna4.Asm) {
	a.VLshrrevB32(hd_vT0, rdna4.SImm(3), hd_vLid)
	a.VAndB32(hd_vT1, rdna4.SImm(7), hd_vLid)
	a.VLshlrevB32(hd_vT1, rdna4.SImm(4), hd_vT1)
	a.VAndB32(hd_vT2, rdna4.SImm(7), hd_vT0)
	a.VLshlrevB32(hd_vT2, rdna4.SImm(4), hd_vT2)
	a.VXorB32(hd_vT2, rdna4.VReg(hd_vT1), hd_vT2)
	a.VLshlAddU32(hd_vSmWr, rdna4.VReg(hd_vT0), rdna4.SImm(7), rdna4.VReg(hd_vT2))

	a.VAddNcU32(hd_vT2, hd_sTileMBase, hd_vT0)
	a.VCmpGtU32(hd_sM, hd_vT2)
	a.VCndMaskB32E64(hd_vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(hd_vT2, rdna4.VReg(hd_vMOkMask), hd_vT2)
	a.VMulLoU32(hd_vXOff, rdna4.VReg(hd_vT2), hd_sKBytes)
	a.VAddNcU32(hd_vXOff, rdna4.VReg(hd_vXOff), hd_vT1)

	a.VMulLoU32(hd_vWOff0, rdna4.VReg(hd_vT0), hd_sKBytes)
	a.VAddNcU32(hd_vWOff0, rdna4.VReg(hd_vWOff0), hd_vT1)

	a.VAddNcU32Lit(hd_vT2, 320, hd_vT0)
	a.VCmpGtU32(hd_sN, hd_vT2)
	a.VCndMaskB32E64(hd_vW5OkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(hd_vT2, rdna4.VReg(hd_vW5OkMask), hd_vT2)
	a.VMulLoU32(hd_vWOff5, rdna4.VReg(hd_vT2), hd_sKBytes)
	a.VAddNcU32(hd_vWOff5, rdna4.VReg(hd_vWOff5), hd_vT1)

	a.VAndB32(hd_vT0, rdna4.SImm(15), hd_vLid)
	a.VLshrrevB32(hd_vT1, rdna4.SImm(4), hd_vLid)
	a.VAndB32(hd_vT1, rdna4.SImm(1), hd_vT1)
	a.VLshlrevB32(hd_vT1, rdna4.SImm(4), hd_vT1)
	a.VAndB32(hd_vT2, rdna4.SImm(7), hd_vT0)
	a.VLshlrevB32(hd_vT2, rdna4.SImm(4), hd_vT2)
	a.VXorB32(hd_vT1, rdna4.VReg(hd_vT1), hd_vT2)

	a.SLshlB32(hd_sTmp0, hd_sSubM, rdna4.SImm(4))
	a.VAddNcU32(hd_vT2, hd_sTmp0, hd_vT0)
	a.VLshlAddU32(hd_vSmRdA0, rdna4.VReg(hd_vT2), rdna4.SImm(7), rdna4.VReg(hd_vT1))
	a.VXorB32(hd_vSmRdA1, rdna4.SImm(32), hd_vSmRdA0)
	a.VXorB32(hd_vSmRdA2, hd_sXor64, hd_vSmRdA0)
	a.VXorB32(hd_vSmRdA3, hd_sXor96, hd_vSmRdA0)

	a.SMulI32Lit(hd_sTmp0, hd_sSubN, 80)
	a.VAddNcU32(hd_vT2, hd_sTmp0, hd_vT0)
	a.VLshlAddU32(hd_vSmRdB0, rdna4.VReg(hd_vT2), rdna4.SImm(7), rdna4.VReg(hd_vT1))
	a.VAddNcU32Lit(hd_vSmRdB0, uint32(hdLdsB), hd_vSmRdB0)
	a.VXorB32(hd_vSmRdB1, rdna4.SImm(32), hd_vSmRdB0)
	a.VXorB32(hd_vSmRdB2, hd_sXor64, hd_vSmRdB0)
	a.VXorB32(hd_vSmRdB3, hd_sXor96, hd_vSmRdB0)
}

func emitHCDownPrefetch(a *rdna4.Asm, sKOffB uint32, tag string) {
	a.SAddCoU32(hd_sPtrLo, hd_sXLo, sKOffB)
	a.SAddCoCiU32(hd_sPtrHi, hd_sXHi, rdna4.SImm(0))
	a.GlobalLoadB128Ex(hd_vPrefX, hd_vXOff, hd_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SAddCoU32(hd_sWPtrLo, hd_sWLo, sKOffB)
	a.SAddCoCiU32(hd_sWPtrHi, hd_sWHi, rdna4.SImm(0))
	a.GlobalLoadB128(hd_vPrefW+0, hd_vWOff0, hd_sWPtrLo, 0)
	for p := uint32(1); p < 5; p++ {
		a.SAddCoU32(hd_sWPtrLo, hd_sWPtrLo, hd_sWStride64)
		a.SAddCoCiU32(hd_sWPtrHi, hd_sWPtrHi, rdna4.SImm(0))
		a.GlobalLoadB128(hd_vPrefW+p*4, hd_vWOff0, hd_sWPtrLo, 0)
	}
	a.SCmpLtU32(hd_sSubID, rdna4.SImm(4))
	a.SCBranchSCC0(tag + "_no_w5")
	a.SAddCoU32(hd_sWPtrLo, hd_sWLo, sKOffB)
	a.SAddCoCiU32(hd_sWPtrHi, hd_sWPtrHi, rdna4.SImm(0))
	a.GlobalLoadB128(hd_vPrefW5, hd_vWOff5, hd_sWPtrLo, 0)
	a.Label(tag + "_no_w5")
}

func emitHCDownCommit(a *rdna4.Asm, tag string) {
	for i := range uint32(4) {
		a.VAndB32(hd_vPrefX+i, rdna4.VReg(hd_vMOkMask), hd_vPrefX+i)
	}
	a.SClause(5)
	a.DSStoreB128(hd_vSmWr, hd_vPrefX, hdLdsA)
	for p := range uint32(5) {
		a.DSStoreB128(hd_vSmWr, hd_vPrefW+p*4, hdLdsB+uint16(p*64*hdSmStrideB))
	}
	a.SCmpLtU32(hd_sSubID, rdna4.SImm(4))
	a.SCBranchSCC0(tag + "_no_w5c")
	for i := range uint32(4) {
		a.VAndB32(hd_vPrefW5+i, rdna4.VReg(hd_vW5OkMask), hd_vPrefW5+i)
	}
	a.DSStoreB128(hd_vSmWr, hd_vPrefW5, hdLdsB+uint16(320*hdSmStrideB))
	a.Label(tag + "_no_w5c")
}

type hcDownWMMAStepArgs struct {
	hn             uint32
	kg             uint32
	rb0            uint32
	rb1            uint32
	doSplitBarrier bool
	kTag           string
}

func emitHCDownWMMAHNStep(a *rdna4.Asm, p hcDownWMMAStepArgs) {
	curB0, curB1 := uint32(hd_vB0), uint32(hd_vB1)
	nxtB0, nxtB1 := uint32(hd_vB2), uint32(hd_vB3)
	if p.hn&1 == 1 {
		curB0, curB1, nxtB0, nxtB1 = hd_vB2, hd_vB3, hd_vB0, hd_vB1
	}
	if p.hn < 4 {
		nxtOff := uint16((p.hn + 1) * 16 * hdSmStrideB)
		a.SClause(1)
		a.DSLoadB128(nxtB0, p.rb0, nxtOff)
		a.DSLoadB128(nxtB1, p.rb1, nxtOff)
	} else {
		a.SCmpEqU32(hd_sIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(p.kTag + "_skip_pref5")
		a.SClause(1)
		a.DSLoadB128(nxtB0, p.rb0, uint16(80*hdSmStrideB))
		a.DSLoadB128(nxtB1, p.rb1, uint16(80*hdSmStrideB))
		a.Label(p.kTag + "_skip_pref5")
		if p.kg == 1 && p.doSplitBarrier {
			a.SCmpEqU32(hd_sIsInjWave, rdna4.SImm(0))
			a.SCBranchSCC0(p.kTag + "_inj_nosig")
			a.SBarrierSignal()
			a.Label(p.kTag + "_inj_nosig")
		}
	}
	a.VWmmaF16F32(hd_vC+p.hn*8, hd_vA0, curB0, hd_vC+p.hn*8)
	a.VWmmaF16F32(hd_vC+p.hn*8, hd_vA1, curB1, hd_vC+p.hn*8)
	if p.hn < 4 {
		a.SWaitDSCnt(0)
	}
}

func emitHCDownWMMA(a *rdna4.Asm, doSplitBarrier bool, tag string) {
	smRdAs := [4]uint32{hd_vSmRdA0, hd_vSmRdA1, hd_vSmRdA2, hd_vSmRdA3}
	smRdBs := [4]uint32{hd_vSmRdB0, hd_vSmRdB1, hd_vSmRdB2, hd_vSmRdB3}
	for kg := range uint32(2) {
		ra0, ra1 := smRdAs[kg*2], smRdAs[kg*2+1]
		rb0, rb1 := smRdBs[kg*2], smRdBs[kg*2+1]
		kTag := fmt.Sprintf("%s_kg%d", tag, kg)
		a.SClause(3)
		a.DSLoadB128(hd_vA0, ra0, 0)
		a.DSLoadB128(hd_vA1, ra1, 0)
		a.DSLoadB128(hd_vB0, rb0, 0)
		a.DSLoadB128(hd_vB1, rb1, 0)
		a.SWaitDSCnt(0)

		for hn := range uint32(5) {
			emitHCDownWMMAHNStep(a, hcDownWMMAStepArgs{
				hn:             hn,
				kg:             kg,
				rb0:            rb0,
				rb1:            rb1,
				doSplitBarrier: doSplitBarrier,
				kTag:           kTag,
			})
		}

		a.SCmpEqU32(hd_sIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(kTag + "_no_inj")
		a.SWaitDSCnt(0)
		if kg == 1 && doSplitBarrier {
			a.SBarrierSignal()
		}
		a.VWmmaF16F32(hd_vC+5*8, hd_vA0, hd_vB2, hd_vC+5*8)
		a.VWmmaF16F32(hd_vC+5*8, hd_vA1, hd_vB3, hd_vC+5*8)
		a.Label(kTag + "_no_inj")
	}
	if doSplitBarrier {
		a.SBarrierWait()
	}
}

func emitHCDownEpilogue(a *rdna4.Asm) {
	a.VAndB32(hd_vB0+0, rdna4.SImm(15), hd_vLid)
	a.VLshrrevB32(hd_vB0+1, rdna4.SImm(4), hd_vLid)
	a.VAndB32(hd_vB0+1, rdna4.SImm(1), hd_vB0+1)
	a.VLshlrevB32(hd_vB0+1, rdna4.SImm(3), hd_vB0+1)
	a.SLshlB32(hd_sTmp0, hd_sSubM, rdna4.SImm(4))
	a.SAddCoU32(hd_sTmp0, hd_sTileMBase, hd_sTmp0)
	a.VAddNcU32(hd_vB0+2, hd_sTmp0, hd_vB0+1)

	a.SMulI32Lit(hd_sTmp0, hd_sSubN, 80)
	a.VAddNcU32(hd_vB0+3, hd_sTmp0, hd_vB0+0)
	a.VLshlrevB32(hd_vB0+3, rdna4.SImm(1), hd_vB0+3)

	for e := range uint32(8) {
		a.VAddNcU32(hd_vA0+3, rdna4.SImm(e), hd_vB0+2)
		a.VCmpGtU32(hd_sM, hd_vA0+3)
		a.SMovB32(hd_sSaveExec2, rdna4.RegVccLo)
		a.VMulLoU32(hd_vA1+2, rdna4.VReg(hd_vA0+3), hd_sYRowBytes)
		a.VAddNcU32(hd_vA1+2, rdna4.VReg(hd_vA1+2), hd_vB0+3)

		for hn := range uint32(5) {
			vSrc := hd_vC + hn*8 + e
			a.VMulF32(hd_vA0+0, hd_sFQuarter, vSrc)
			a.VMulF32(hd_vA0+1, hd_sFNegLog2E, hd_vA0+0)
			a.VExpF32(hd_vA0+1, rdna4.VReg(hd_vA0+1))
			a.VAddF32(hd_vA0+1, rdna4.SFltPos1, hd_vA0+1)
			a.VRcpF32(hd_vA0+1, rdna4.VReg(hd_vA0+1))
			a.VMulF32(hd_vA0+0, rdna4.VReg(hd_vA0+0), hd_vA0+1)
			a.VMovB32DPP(hd_vA0+1, hd_vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(hd_vA1+0, rdna4.VReg(hd_vA0+0))
			a.VCvtF16F32E64(hd_vA1+1, rdna4.VReg(hd_vA0+1))
			a.VPackB32F16(hd_vB2+hn, rdna4.VReg(hd_vA1+0), rdna4.VReg(hd_vA1+1))
		}
		a.SAndB32(hd_sTmp1, hd_sSaveExec2, hd_sEvenMask)
		a.SAndSaveExecB32(hd_sSaveExec, hd_sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))
		a.SClause(4)
		for hn := range uint32(5) {
			a.GlobalStoreB32(hd_vA1+2, hd_vB2+hn, hd_sYLo, int32(hn*32))
		}
		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, hd_sSaveExec)
	}

	a.SCmpEqU32(hd_sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("done_epi")
	a.VCmpGtU32(rdna4.SImm(4), hd_vB0+0)
	a.SAndSaveExecB32(hd_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("done_inj")
	for e := range uint32(8) {
		a.VAddNcU32(hd_vA0+3, rdna4.SImm(e), hd_vB0+2)
		a.VCmpGtU32(hd_sM, hd_vA0+3)
		a.SAndSaveExecB32(hd_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y2_%d", e))
		a.VLshlAddU32(hd_vA1+2, rdna4.VReg(hd_vA0+3), rdna4.SImm(2), rdna4.VReg(hd_vB0+0))
		a.VLshlrevB32(hd_vA1+2, rdna4.SImm(2), hd_vA1+2)
		a.GlobalStoreB32(hd_vA1+2, hd_vC+5*8+e, hd_sY2Lo, 0)
		a.Label(fmt.Sprintf("skip_y2_%d", e))
		a.SMovB32(rdna4.RegExecLo, hd_sSaveExec)
	}
	a.Label("done_inj")
	a.SMovB32(rdna4.RegExecLo, hd_sSaveExec2)

	a.Label("done_epi")
}

// BuildFusedHCDownInjectSingleReadRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA kernel computing hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE single read of XN [T, 10240] FP16.
// Grid = (ceil(T/64), 1, 1), localX = 512 (16 Wave32s = 4M x 4N). Uses PrefillGemmF16XPushConst.
func BuildFusedHCDownInjectSingleReadRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitHCDownPrologue(a)
	emitHCDownCoords(a)

	a.SMovB32(hd_sKNextB, rdna4.SImm(0))
	emitHCDownPrefetch(a, hd_sKNextB, "prol")
	a.SWaitLoadCnt(0)
	emitHCDownCommit(a, "prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32Lit(hd_sKNextB, 128)
	a.SCmpGeU32(hd_sKNextB, hd_sKBytes)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	emitHCDownPrefetch(a, hd_sKNextB, "main")
	emitHCDownWMMA(a, true, "main")
	a.SWaitLoadCnt(0)
	emitHCDownCommit(a, "main")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32Lit(hd_sKNextB, hd_sKNextB, 128)
	a.SCmpLtU32(hd_sKNextB, hd_sKBytes)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	emitHCDownWMMA(a, false, "tail")

	emitHCDownEpilogue(a)
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildFusedHCDownInjectSingleReadRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "FusedHCDownInjectSingleRead",
		VGPRCount:   120,
		SGPRCount:   48,
		LDSBytes:    hdLdsBytes,
		KernargSize: 64,
		MaxWGSize:   hdLocalX,
		WGPModeZero: false,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 3},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(FusedHCDownInjectSingleRead): %v", err))
	}
	return spec
}
