package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hwLocalX   uint32 = 160
	hwLdsBytes uint32 = 20 * 4 // 4 streams x 5 waves = 80 B

	// SGPR layout (SLoadB128 4-aligned, SLoadB64 2-aligned, 64-bit pointers even-aligned!)
	hw_sTIdx       = 2
	hw_sRFullLo    = 4
	hw_sRFullHi    = 5
	hw_sRQ16Lo     = 6
	hw_sRQ16Hi     = 7
	hw_sRQ16ScLo   = 8
	hw_sRQ16ScHi   = 9
	hw_sPrevLo     = 10
	hw_sPrevHi     = 11
	hw_sPrevScLo   = 12
	hw_sPrevScHi   = 13
	hw_sPrevInjLo  = 14
	hw_sPrevInjHi  = 15
	hw_sNormWLo    = 16
	hw_sNormWHi    = 17
	hw_sXNLo       = 18
	hw_sXNHi       = 19
	hw_sESPLo      = 20
	hw_sESPHi      = 21
	hw_sESPScale   = 22
	hw_sT          = 23
	hw_sFlags      = 24
	hw_sSubID      = 25
	hw_sHasPrev    = 26
	hw_sDoNorm     = 27
	hw_sUseQ16In   = 28
	hw_sUseQ16Out  = 29
	hw_sPrevIsQ16  = 30
	hw_sEspOn      = 31
	hw_sRawInj0    = 32
	hw_sXNOutF16   = 36
	hw_sEspAdd     = 37
	hw_sNeedWB     = 38
	hw_sGain       = 39
	hw_sTmp0       = 42
	hw_sTmp1       = 43
	hw_sSaveExec   = 44
	hw_sLeaderMask = 45
	hw_sLane0Mask  = 46
	hw_sEvenMask   = 47
	hw_sFMax15     = 48
	hw_sFMin15     = 49
	hw_sFInv15     = 50
	hw_sFTiny      = 51
	hw_sFInv2560   = 52
	hw_sFEps       = 53
	hw_sFQuarter   = 54
	hw_sFNegLog2E  = 55
	hw_sF2         = 56
	hw_sInvRMS     = 57
	hw_sProj       = 58
	hw_sPrevIsF16  = 59
	hw_sPermX4Lo   = 60
	hw_sPermX4Hi   = 61
	hw_sPermX8Lo   = 62
	hw_sPermX8Hi   = 63

	// VGPR layout (64 VGPRs -> W/SM=16 max occupancy!)
	hw_vH       = 0
	hw_vP       = 16
	hw_vW       = 32
	hw_vLid     = 48
	hw_vOff16_0 = 49
	hw_vOff16_1 = 50
	hw_vOff32_0 = 51
	hw_vOff32_1 = 52
	hw_vScOff0  = 53
	hw_vScOff1  = 54
	hw_vSubOff  = 55
	hw_vT0      = 56
	hw_vT1      = 57
	hw_vT2      = 58
	hw_vT3      = 59
	hw_vT4      = 60
	hw_vT6      = 62
	hw_vT7      = 63
)

func emitHCWAdvPtrLit(a *rdna4.Asm, lo, hi, stride uint32) {
	a.SMovB32Lit(hw_sTmp1, stride)
	a.SMulI32(hw_sTmp0, hw_sTIdx, hw_sTmp1)
	a.SMulHiU32(hw_sTmp1, hw_sTIdx, hw_sTmp1)
	a.SAddCoU32(lo, lo, hw_sTmp0)
	a.SAddCoCiU32(hi, hi, hw_sTmp1)
}

func emitHCWWaveSumToLane0(a *rdna4.Asm, vVal uint32) {
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(hw_vT6, vVal, hw_sPermX4Lo, hw_sPermX4Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), hw_vT6)
	a.VPermLane16B32(hw_vT6, vVal, hw_sPermX8Lo, hw_sPermX8Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), hw_vT6)
	a.VPermLaneX16B32(hw_vT6, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddF32(vVal, rdna4.VReg(vVal), hw_vT6)
}

func emitHCWPrologue(a *rdna4.Asm) {
	bitsFInv15 := math.Float32bits(float32(1.0 / 32767.0))
	bitsFTiny := math.Float32bits(float32(1e-30))
	bitsFInv2560 := math.Float32bits(float32(1.0 / 2560.0))
	bitsFEps := math.Float32bits(float32(1e-6))

	a.VMovB32(hw_vLid, rdna4.VReg(0))
	a.SMovB32(hw_sTIdx, rdna4.RegTTmp9)

	a.SLoadB128(hw_sRFullLo, 0, 0x00)
	a.SLoadB128(hw_sRQ16ScLo, 0, 0x10)
	a.SLoadB128(hw_sPrevScLo, 0, 0x20)
	a.SLoadB128(hw_sNormWLo, 0, 0x30)
	a.SLoadB64(hw_sESPLo, 0, 0x40)
	a.SLoadB64(hw_sESPScale, 0, 0x48)
	a.SLoadB32(hw_sFlags, 0, 0x50)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(hw_sTIdx, hw_sT)
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(hw_vT0, rdna4.SImm(5), hw_vLid)
	a.VReadLaneB32(hw_sSubID, hw_vT0, rdna4.SImm(0))
	a.VLshlrevB32(hw_vSubOff, rdna4.SImm(2), hw_vT0)

	a.SMovB32Lit(hw_sLeaderMask, 0x11111111)
	a.SMovB32(hw_sLane0Mask, rdna4.SImm(1))
	a.SMovB32Lit(hw_sEvenMask, 0x55555555)
	a.SMovB32Lit(hw_sFMax15, 0x46FFFE00)
	a.SMovB32Lit(hw_sFMin15, 0xC6FFFE00)
	a.SMovB32Lit(hw_sFInv15, bitsFInv15)
	a.SMovB32Lit(hw_sFTiny, bitsFTiny)
	a.SMovB32Lit(hw_sFInv2560, bitsFInv2560)
	a.SMovB32Lit(hw_sFEps, bitsFEps)
	a.SMovB32Lit(hw_sFQuarter, 0x3E800000)
	a.SMovB32Lit(hw_sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(hw_sF2, 0x40000000)
	a.SMovB32Lit(hw_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(hw_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(hw_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(hw_sPermX8Hi, 0x76543210)

	a.SAndB32(hw_sHasPrev, hw_sFlags, rdna4.SImm(1))
	a.SAndB32(hw_sDoNorm, hw_sFlags, rdna4.SImm(2))
	a.SAndB32(hw_sUseQ16In, hw_sFlags, rdna4.SImm(4))
	a.SAndB32(hw_sUseQ16Out, hw_sFlags, rdna4.SImm(8))
	a.SAndB32(hw_sPrevIsQ16, hw_sFlags, rdna4.SImm(16))
	a.SAndB32(hw_sXNOutF16, hw_sFlags, rdna4.SImm(64))
	a.SAndB32Lit(hw_sEspAdd, hw_sFlags, 128)
	a.SAndB32Lit(hw_sPrevIsF16, hw_sFlags, 256)

	a.SOrB32(hw_sTmp0, hw_sESPLo, hw_sESPHi)
	a.SCmpLgU32(hw_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(hw_sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(hw_sTmp1, hw_sFlags, rdna4.SImm(32))
	a.SCmpLgU32(hw_sTmp1, rdna4.SImm(0))
	a.SCSelectB32(hw_sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(hw_sEspOn, hw_sTmp0, hw_sTmp1)

	a.SLshrB32(hw_sTmp0, hw_sUseQ16Out, rdna4.SImm(1))
	a.SXorB32(hw_sTmp0, hw_sUseQ16In, hw_sTmp0)
	a.SOrB32(hw_sNeedWB, hw_sHasPrev, hw_sEspOn)
	a.SOrB32(hw_sNeedWB, hw_sNeedWB, hw_sTmp0)

	a.VLshlrevB32(hw_vOff16_0, rdna4.SImm(4), hw_vLid)
	a.VAddNcU32Lit(hw_vOff16_1, 160*16, hw_vOff16_0)
	a.VLshlrevB32(hw_vOff32_0, rdna4.SImm(5), hw_vLid)
	a.VAddNcU32Lit(hw_vOff32_1, 160*32, hw_vOff32_0)
	a.VLshrrevB32(hw_vScOff0, rdna4.SImm(2), hw_vLid)
	a.VLshlrevB32(hw_vScOff0, rdna4.SImm(2), hw_vScOff0)
	a.VAddNcU32Lit(hw_vScOff1, 40*4, hw_vScOff0)

	emitHCWAdvPtrLit(a, hw_sRFullLo, hw_sRFullHi, 4*2560*4)
	emitHCWAdvPtrLit(a, hw_sRQ16Lo, hw_sRQ16Hi, 4*2560*2)
	emitHCWAdvPtrLit(a, hw_sRQ16ScLo, hw_sRQ16ScHi, 4*80*4)
	emitHCWAdvPtrLit(a, hw_sPrevScLo, hw_sPrevScHi, 80*4)

	a.SCmpEqU32(hw_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1("adv_xn_f32")
	emitHCWAdvPtrLit(a, hw_sXNLo, hw_sXNHi, 4*2560*2)
	a.SBranch("adv_xn_done")
	a.Label("adv_xn_f32")
	emitHCWAdvPtrLit(a, hw_sXNLo, hw_sXNHi, 4*2560*4)
	a.Label("adv_xn_done")
}

func emitHCWLoadPrev(a *rdna4.Asm) {
	a.SCmpEqU32(hw_sHasPrev, rdna4.SImm(0))
	a.SCBranchSCC1("skip_prev_load")

	emitHCWAdvPtrLit(a, hw_sPrevInjLo, hw_sPrevInjHi, 16)
	a.SLoadB128(hw_sRawInj0, hw_sPrevInjLo, 0)

	a.SCmpEqU32(hw_sPrevIsQ16, rdna4.SImm(0))
	a.SCBranchSCC1("prev_check_f16")

	emitHCWAdvPtrLit(a, hw_sPrevLo, hw_sPrevHi, 2560*2)
	a.SClause(3)
	a.GlobalLoadB32(hw_vT0, hw_vScOff0, hw_sPrevScLo, 0)
	a.GlobalLoadB32(hw_vT1, hw_vScOff1, hw_sPrevScLo, 0)
	a.GlobalLoadB128Ex(hw_vW+0, hw_vOff16_0, hw_sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hw_vW+4, hw_vOff16_1, hw_sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VBfeI32(hw_vP+wi*2+0, rdna4.VReg(hw_vW+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(hw_vP+wi*2+1, rdna4.VReg(hw_vW+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(hw_vP+wi*2+0, rdna4.VReg(hw_vP+wi*2+0))
		a.VCvtF32I32(hw_vP+wi*2+1, rdna4.VReg(hw_vP+wi*2+1))
		a.VMulF32(hw_vP+wi*2+0, rdna4.VReg(hw_vP+wi*2+0), hw_vT0)
		a.VMulF32(hw_vP+wi*2+1, rdna4.VReg(hw_vP+wi*2+1), hw_vT0)

		a.VBfeI32(hw_vP+8+wi*2+0, rdna4.VReg(hw_vW+4+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(hw_vP+8+wi*2+1, rdna4.VReg(hw_vW+4+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(hw_vP+8+wi*2+0, rdna4.VReg(hw_vP+8+wi*2+0))
		a.VCvtF32I32(hw_vP+8+wi*2+1, rdna4.VReg(hw_vP+8+wi*2+1))
		a.VMulF32(hw_vP+8+wi*2+0, rdna4.VReg(hw_vP+8+wi*2+0), hw_vT1)
		a.VMulF32(hw_vP+8+wi*2+1, rdna4.VReg(hw_vP+8+wi*2+1), hw_vT1)
	}
	a.SBranch("prev_load_done")

	a.Label("prev_check_f16")
	a.SCmpEqU32(hw_sPrevIsF16, rdna4.SImm(0))
	a.SCBranchSCC1("prev_load_f32")

	emitHCWAdvPtrLit(a, hw_sPrevLo, hw_sPrevHi, 2560*2)
	a.SClause(1)
	a.GlobalLoadB128Ex(hw_vW+0, hw_vOff16_0, hw_sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hw_vW+4, hw_vOff16_1, hw_sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(hw_vP+wi*2+0, rdna4.VReg(hw_vW+wi), false)
		a.VCvtF32F16E64(hw_vP+wi*2+1, rdna4.VReg(hw_vW+wi), true)
		a.VCvtF32F16E64(hw_vP+8+wi*2+0, rdna4.VReg(hw_vW+4+wi), false)
		a.VCvtF32F16E64(hw_vP+8+wi*2+1, rdna4.VReg(hw_vW+4+wi), true)
	}
	a.SBranch("prev_load_done")

	a.Label("prev_load_f32")
	emitHCWAdvPtrLit(a, hw_sPrevLo, hw_sPrevHi, 2560*4)
	a.SClause(3)
	a.GlobalLoadB128(hw_vP+0, hw_vOff32_0, hw_sPrevLo, 0)
	a.GlobalLoadB128(hw_vP+4, hw_vOff32_0, hw_sPrevLo, 16)
	a.GlobalLoadB128(hw_vP+8, hw_vOff32_1, hw_sPrevLo, 0)
	a.GlobalLoadB128(hw_vP+12, hw_vOff32_1, hw_sPrevLo, 16)
	a.SWaitLoadCnt(0)

	a.Label("prev_load_done")
	a.SWaitKMCnt(0)
	a.Label("skip_prev_load")
}

func emitHCWStreamLoadRAndPrev(a *rdna4.Asm, c uint32, pfx string) {
	a.SCmpEqU32(hw_sUseQ16In, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "r_f32")

	a.SClause(3)
	a.GlobalLoadB32(hw_vT0, hw_vScOff0, hw_sRQ16ScLo, 0)
	a.GlobalLoadB32(hw_vT1, hw_vScOff1, hw_sRQ16ScLo, 0)
	a.GlobalLoadB128Ex(hw_vW+0, hw_vOff16_0, hw_sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hw_vW+4, hw_vOff16_1, hw_sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VBfeI32(hw_vH+wi*2+0, rdna4.VReg(hw_vW+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(hw_vH+wi*2+1, rdna4.VReg(hw_vW+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(hw_vH+wi*2+0, rdna4.VReg(hw_vH+wi*2+0))
		a.VCvtF32I32(hw_vH+wi*2+1, rdna4.VReg(hw_vH+wi*2+1))
		a.VMulF32(hw_vH+wi*2+0, rdna4.VReg(hw_vH+wi*2+0), hw_vT0)
		a.VMulF32(hw_vH+wi*2+1, rdna4.VReg(hw_vH+wi*2+1), hw_vT0)

		a.VBfeI32(hw_vH+8+wi*2+0, rdna4.VReg(hw_vW+4+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(hw_vH+8+wi*2+1, rdna4.VReg(hw_vW+4+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(hw_vH+8+wi*2+0, rdna4.VReg(hw_vH+8+wi*2+0))
		a.VCvtF32I32(hw_vH+8+wi*2+1, rdna4.VReg(hw_vH+8+wi*2+1))
		a.VMulF32(hw_vH+8+wi*2+0, rdna4.VReg(hw_vH+8+wi*2+0), hw_vT1)
		a.VMulF32(hw_vH+8+wi*2+1, rdna4.VReg(hw_vH+8+wi*2+1), hw_vT1)
	}
	a.SBranch(pfx + "r_loaded")

	a.Label(pfx + "r_f32")
	a.SClause(3)
	a.GlobalLoadB128(hw_vH+0, hw_vOff32_0, hw_sRFullLo, 0)
	a.GlobalLoadB128(hw_vH+4, hw_vOff32_0, hw_sRFullLo, 16)
	a.GlobalLoadB128(hw_vH+8, hw_vOff32_1, hw_sRFullLo, 0)
	a.GlobalLoadB128(hw_vH+12, hw_vOff32_1, hw_sRFullLo, 16)
	a.SWaitLoadCnt(0)

	a.Label(pfx + "r_loaded")
	a.SCmpEqU32(hw_sHasPrev, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "no_prev")
	a.VMovB32(hw_vT0, hw_sRawInj0+c)
	a.VMulF32(hw_vT0, hw_sFQuarter, hw_vT0)
	a.VMulF32(hw_vT0, hw_sFNegLog2E, hw_vT0)
	a.VExpF32(hw_vT0, rdna4.VReg(hw_vT0))
	a.VAddF32(hw_vT0, rdna4.SFltPos1, hw_vT0)
	a.VRcpF32(hw_vT1, rdna4.VReg(hw_vT0))
	a.VFmaF32Mod(hw_vT2, rdna4.VReg(hw_vT0), rdna4.VReg(hw_vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hw_vT1, rdna4.VReg(hw_vT2), rdna4.VReg(hw_vT1), rdna4.VReg(hw_vT1))
	a.VMulF32(hw_vT1, hw_sF2, hw_vT1)
	a.VReadLaneB32(hw_sGain, hw_vT1, rdna4.SImm(0))
	for j := range uint32(16) {
		a.VFmacF32(hw_vH+j, hw_sGain, hw_vP+j)
	}
	a.Label(pfx + "no_prev")
}

func emitHCWStreamESP(a *rdna4.Asm, pfx string) {
	a.SCmpEqU32(hw_sEspOn, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "no_esp")
	a.SClause(3)
	a.GlobalLoadB128(hw_vW+0, hw_vOff32_0, hw_sESPLo, 0)
	a.GlobalLoadB128(hw_vW+4, hw_vOff32_0, hw_sESPLo, 16)
	a.GlobalLoadB128(hw_vW+8, hw_vOff32_1, hw_sESPLo, 0)
	a.GlobalLoadB128(hw_vW+12, hw_vOff32_1, hw_sESPLo, 16)
	a.SWaitLoadCnt(0)
	a.VMulF32(hw_vT0, rdna4.VReg(hw_vH+0), hw_vW+0)
	for j := uint32(1); j < 16; j++ {
		a.VFmacF32(hw_vT0, rdna4.VReg(hw_vH+j), hw_vW+j)
	}
	emitHCWWaveSumToLane0(a, hw_vT0)
	a.SAndSaveExecB32(hw_sSaveExec, hw_sLane0Mask)
	a.DSStoreB32(hw_vSubOff, hw_vT0, 0)
	a.SMovB32(rdna4.RegExecLo, hw_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VMovB32(hw_vT7, rdna4.SImm(0))
	a.SClause(4)
	a.DSLoadB32(hw_vT0, hw_vT7, 0)
	a.DSLoadB32(hw_vT1, hw_vT7, 4)
	a.DSLoadB32(hw_vT2, hw_vT7, 8)
	a.DSLoadB32(hw_vT3, hw_vT7, 12)
	a.DSLoadB32(hw_vT4, hw_vT7, 16)
	a.SWaitDSCnt(0)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT1)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT2)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT3)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT4)
	a.SBarrier()
	a.SMovB32Lit(hw_sTmp0, 0x80000000)
	a.SCmpEqU32(hw_sEspAdd, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "esp_proj")
	a.SXorB32(hw_sProj, hw_sESPScale, hw_sTmp0)
	a.SBranch(pfx + "esp_apply")
	a.Label(pfx + "esp_proj")
	a.VMulF32(hw_vT0, hw_sESPScale, hw_vT0)
	a.VReadLaneB32(hw_sProj, hw_vT0, rdna4.SImm(0))
	a.Label(pfx + "esp_apply")
	a.SXorB32(hw_sProj, hw_sProj, hw_sTmp0)
	for j := range uint32(16) {
		a.VFmacF32(hw_vH+j, hw_sProj, hw_vW+j)
	}
	a.Label(pfx + "no_esp")
}

func emitHCWStreamWriteBack(a *rdna4.Asm, pfx string) {
	a.VMulF32(hw_vT7, rdna4.VReg(hw_vH+0), hw_vH+0)
	for j := uint32(1); j < 16; j++ {
		a.VFmacF32(hw_vT7, rdna4.VReg(hw_vH+j), hw_vH+j)
	}

	a.SCmpEqU32(hw_sNeedWB, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "skip_wb")

	a.SCmpEqU32(hw_sUseQ16Out, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "wb_f32")

	for it := range uint32(2) {
		hBase := hw_vH + it*8
		scOffV := hw_vScOff0 + it
		off16V := hw_vOff16_0 + it
		pkBase := hw_vW + it*4

		a.VAndB32Lit(hw_vT0, 0x7FFFFFFF, hBase+0)
		for j := uint32(1); j < 8; j++ {
			a.VAndB32Lit(hw_vT1, 0x7FFFFFFF, hBase+j)
			a.VMaxNumF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT1)
		}
		a.VMaxNumF32DPP(hw_vT0, hw_vT0, hw_vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(hw_vT0, hw_vT0, hw_vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))

		a.VMulF32(hw_vT1, hw_sFInv15, hw_vT0)
		a.SAndSaveExecB32(hw_sSaveExec, hw_sLeaderMask)
		a.GlobalStoreB32Ex(scOffV, hw_vT1, hw_sRQ16ScLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.SMovB32(rdna4.RegExecLo, hw_sSaveExec)

		a.VRcpF32(hw_vT2, rdna4.VReg(hw_vT0))
		a.VFmaF32Mod(hw_vT3, rdna4.VReg(hw_vT0), rdna4.VReg(hw_vT2), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(hw_vT2, rdna4.VReg(hw_vT3), rdna4.VReg(hw_vT2), rdna4.VReg(hw_vT2))
		a.VMulF32(hw_vT4, hw_sFMax15, hw_vT2)
		a.VFmaF32Mod(hw_vT3, rdna4.VReg(hw_vT0), rdna4.VReg(hw_vT4), hw_sFMax15, rdna4.NegSrc0)
		a.VFmaF32(hw_vT2, rdna4.VReg(hw_vT3), rdna4.VReg(hw_vT2), rdna4.VReg(hw_vT4))
		a.VCmpLtF32(hw_sFTiny, hw_vT0)
		a.VCndMaskB32E64(hw_vT2, rdna4.SImm(0), rdna4.VReg(hw_vT2), rdna4.RegVccLo)

		for wi := range uint32(4) {
			a.VMulF32(hw_vT3, rdna4.VReg(hBase+wi*2+0), hw_vT2)
			a.VRndneF32(hw_vT3, rdna4.VReg(hw_vT3))
			a.VMaxNumF32(hw_vT3, hw_sFMin15, hw_vT3)
			a.VMinNumF32(hw_vT3, hw_sFMax15, hw_vT3)
			a.VCvtI32F32(hw_vT3, rdna4.VReg(hw_vT3))
			a.VAndB32Lit(hw_vT3, 0xFFFF, hw_vT3)

			a.VMulF32(hw_vT4, rdna4.VReg(hBase+wi*2+1), hw_vT2)
			a.VRndneF32(hw_vT4, rdna4.VReg(hw_vT4))
			a.VMaxNumF32(hw_vT4, hw_sFMin15, hw_vT4)
			a.VMinNumF32(hw_vT4, hw_sFMax15, hw_vT4)
			a.VCvtI32F32(hw_vT4, rdna4.VReg(hw_vT4))
			a.VLshlAddU32(pkBase+wi, rdna4.VReg(hw_vT4), rdna4.SImm(16), rdna4.VReg(hw_vT3))
		}
		a.GlobalStoreB128Ex(off16V, pkBase, hw_sRQ16Lo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	}
	a.SBranch(pfx + "skip_wb")

	a.Label(pfx + "wb_f32")
	a.SClause(3)
	a.GlobalStoreB128(hw_vOff32_0, hw_vH+0, hw_sRFullLo, 0)
	a.GlobalStoreB128(hw_vOff32_0, hw_vH+4, hw_sRFullLo, 16)
	a.GlobalStoreB128(hw_vOff32_1, hw_vH+8, hw_sRFullLo, 0)
	a.GlobalStoreB128(hw_vOff32_1, hw_vH+12, hw_sRFullLo, 16)

	a.Label(pfx + "skip_wb")
}

func emitHCWStreamRMSNorm(a *rdna4.Asm, c uint32, pfx string) {
	a.SCmpEqU32(hw_sDoNorm, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "skip_norm")

	a.SClause(3)
	a.GlobalLoadB128(hw_vW+0, hw_vOff32_0, hw_sNormWLo, 0)
	a.GlobalLoadB128(hw_vW+4, hw_vOff32_0, hw_sNormWLo, 16)
	a.GlobalLoadB128(hw_vW+8, hw_vOff32_1, hw_sNormWLo, 0)
	a.GlobalLoadB128(hw_vW+12, hw_vOff32_1, hw_sNormWLo, 16)

	emitHCWWaveSumToLane0(a, hw_vT7)
	a.SAndSaveExecB32(hw_sSaveExec, hw_sLane0Mask)
	a.DSStoreB32(hw_vSubOff, hw_vT7, uint16(c*20))
	a.SMovB32(rdna4.RegExecLo, hw_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VMovB32(hw_vT6, rdna4.SImm(0))
	a.SClause(4)
	a.DSLoadB32(hw_vT0, hw_vT6, uint16(c*20+0))
	a.DSLoadB32(hw_vT1, hw_vT6, uint16(c*20+4))
	a.DSLoadB32(hw_vT2, hw_vT6, uint16(c*20+8))
	a.DSLoadB32(hw_vT3, hw_vT6, uint16(c*20+12))
	a.DSLoadB32(hw_vT4, hw_vT6, uint16(c*20+16))
	a.SWaitDSCnt(0)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT1)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT2)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT3)
	a.VAddF32(hw_vT0, rdna4.VReg(hw_vT0), hw_vT4)
	a.VMulF32(hw_vT0, hw_sFInv2560, hw_vT0)
	a.VAddF32(hw_vT0, hw_sFEps, hw_vT0)
	a.VSqrtF32(hw_vT0, rdna4.VReg(hw_vT0))
	a.VRcpF32(hw_vT1, rdna4.VReg(hw_vT0))
	a.VFmaF32Mod(hw_vT2, rdna4.VReg(hw_vT0), rdna4.VReg(hw_vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hw_vT1, rdna4.VReg(hw_vT2), rdna4.VReg(hw_vT1), rdna4.VReg(hw_vT1))
	a.VReadLaneB32(hw_sInvRMS, hw_vT1, rdna4.SImm(0))

	a.SWaitLoadCnt(0)
	for j := range uint32(16) {
		a.VMulF32(hw_vH+j, hw_sInvRMS, hw_vH+j)
		a.VMulF32(hw_vH+j, rdna4.VReg(hw_vH+j), hw_vW+j)
	}

	a.SCmpEqU32(hw_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "xn_f32")

	for wi := range uint32(8) {
		a.VCvtF16F32E64(hw_vT0, rdna4.VReg(hw_vH+wi*2+0))
		a.VCvtF16F32E64(hw_vT1, rdna4.VReg(hw_vH+wi*2+1))
		a.VPackB32F16(hw_vW+wi, rdna4.VReg(hw_vT0), rdna4.VReg(hw_vT1))
	}
	a.SClause(1)
	a.GlobalStoreB128Ex(hw_vOff16_0, hw_vW+0, hw_sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(hw_vOff16_1, hw_vW+4, hw_sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SBranch(pfx + "skip_norm")

	a.Label(pfx + "xn_f32")
	a.SClause(3)
	a.GlobalStoreB128(hw_vOff32_0, hw_vH+0, hw_sXNLo, 0)
	a.GlobalStoreB128(hw_vOff32_0, hw_vH+4, hw_sXNLo, 16)
	a.GlobalStoreB128(hw_vOff32_1, hw_vH+8, hw_sXNLo, 0)
	a.GlobalStoreB128(hw_vOff32_1, hw_vH+12, hw_sXNLo, 16)

	a.Label(pfx + "skip_norm")
}

func emitHCWStreamAdvance(a *rdna4.Asm, pfx string) {
	a.SAddCoU32Lit(hw_sRFullLo, hw_sRFullLo, 2560*4)
	a.SAddCoCiU32(hw_sRFullHi, hw_sRFullHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hw_sRQ16Lo, hw_sRQ16Lo, 2560*2)
	a.SAddCoCiU32(hw_sRQ16Hi, hw_sRQ16Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(hw_sRQ16ScLo, hw_sRQ16ScLo, 80*4)
	a.SAddCoCiU32(hw_sRQ16ScHi, hw_sRQ16ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hw_sNormWLo, hw_sNormWLo, 2560*4)
	a.SAddCoCiU32(hw_sNormWHi, hw_sNormWHi, rdna4.SImm(0))

	a.SCmpEqU32(hw_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "adv_xn_f32")
	a.SAddCoU32Lit(hw_sXNLo, hw_sXNLo, 2560*2)
	a.SAddCoCiU32(hw_sXNHi, hw_sXNHi, rdna4.SImm(0))
	a.SBranch(pfx + "adv_done")
	a.Label(pfx + "adv_xn_f32")
	a.SAddCoU32Lit(hw_sXNLo, hw_sXNLo, 2560*4)
	a.SAddCoCiU32(hw_sXNHi, hw_sXNHi, rdna4.SImm(0))
	a.Label(pfx + "adv_done")
}

// BuildPrefillHCWriteNormQ16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing HC residual write + in-register ESP steering + per-32-col Q16 compression +
// RMSNorm across all 4 streams (D = 2560).
// Grid = (T, 1, 1), localX = 160 (5 Wave32s; each thread owns 2x8 = 16 elements per stream).
// Uses PrefillHCWriteNormPushConst (84 B -> 88 B aligned).
func BuildPrefillHCWriteNormQ16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitHCWPrologue(a)
	emitHCWLoadPrev(a)

	for c := range uint32(4) {
		pfx := fmt.Sprintf("c%d_", c)
		emitHCWStreamLoadRAndPrev(a, c, pfx)
		emitHCWStreamESP(a, pfx)
		emitHCWStreamWriteBack(a, pfx)
		emitHCWStreamRMSNorm(a, c, pfx)
		if c < 3 {
			emitHCWStreamAdvance(a, pfx)
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildPrefillHCWriteNormQ16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "PrefillHCWriteNormQ16",
		VGPRCount:   64,
		SGPRCount:   64,
		LDSBytes:    hwLdsBytes,
		KernargSize: 88,
		MaxWGSize:   hwLocalX,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 4, Kind: 3},
			{Offset: 0x4C, Size: 4, Kind: 2},
			{Offset: 0x50, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(PrefillHCWriteNormQ16): %v", err))
	}
	return spec
}
