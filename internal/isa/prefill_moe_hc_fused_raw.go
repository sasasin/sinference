package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// MoEWaveReduceHCWriteNormPushConst is the kernarg block for MoEWaveReduceHCWriteNormSpec (128 bytes).
type MoEWaveReduceHCWriteNormPushConst struct {
	SrcAddr       uint64  // 0x00: MoE FP16 outputs [totRows, 2560]
	DstAddr       uint64  // 0x08: ws.PrevOut (ShExp initial F32 or FP16 when Flags&512)
	TokOffAddr    uint64  // 0x10: [UCount, 2] u32: (tok, (start<<5)|cnt)
	RowAddr       uint64  // 0x18: [totTok] u32
	WtAddr        uint64  // 0x20: [totTok] f32
	RFullAddr     uint64  // 0x28: [T, 4, 2560] F32
	RQ16Addr      uint64  // 0x30: [T, 4, 2560] Q16
	RQ16ScaleAddr uint64  // 0x38: [T, 4, 80] F32
	PrevInjAddr   uint64  // 0x40: [T, 4] F32
	NormWAddr     uint64  // 0x48: [4, 2560] F32
	XNOutAddr     uint64  // 0x50: [T, 4, 2560] FP16 or F32
	ESPDirAddr    uint64  // 0x58: [2560] F32 (0 = off)
	ESPScale      float32 // 0x60
	UCount        uint32  // 0x64
	Flags         uint32  // 0x68: bit1=DoNorm, bit2=UseQ16In, bit3=UseQ16Out, bit5=EspOn, bit6=XNOutF16, bit7=EspAdd, bit9=ShExpIsF16
	Pad0          uint32  // 0x6C
	Pad1          uint32  // 0x70
	Pad2          uint32  // 0x74
	Pad3          uint32  // 0x78
	Pad4          uint32  // 0x7C
}

// MoEWaveReduceHCWriteNormSpec returns the compiled KernelSpec for FusedMoEWaveReduceHCWriteNorm.
func MoEWaveReduceHCWriteNormSpec() rdna4.KernelSpec {
	return BuildMoEWaveReduceHCWriteNormRawSpec()
}

const (
	mhLocalX   uint32 = 160
	mhLdsBytes uint32 = 20 * 4 // 4 streams x 5 waves = 80 B
	mhColsD    uint32 = 2560

	// SGPR layout (80 SGPRs; all SLoadB128 4-aligned, all SLoadB64 & 64-bit pairs 2-aligned!)
	mh_sWgX       = 2
	mh_sSrcLo     = 4
	mh_sSrcHi     = 5
	mh_sDstLo     = 6
	mh_sDstHi     = 7
	mh_sTokLo     = 8
	mh_sTokHi     = 9
	mh_sRowLo     = 10
	mh_sRowHi     = 11
	mh_sWtLo      = 12
	mh_sWtHi      = 13
	mh_sRFullLo   = 14
	mh_sRFullHi   = 15
	mh_sRQ16Lo    = 16
	mh_sRQ16Hi    = 17
	mh_sRQ16ScLo  = 18
	mh_sRQ16ScHi  = 19
	mh_sPrevInjLo = 20
	mh_sPrevInjHi = 21
	mh_sNormWLo   = 22
	mh_sNormWHi   = 23
	mh_sXNLo      = 24
	mh_sXNHi      = 25
	mh_sESPLo     = 26
	mh_sESPHi     = 27
	mh_sESPScale  = 28
	mh_sUCount    = 29
	mh_sFlags     = 30
	mh_sRawInj0   = 32
	mh_sTok       = 36
	mh_sPacked    = 37
	mh_sStart     = 38
	mh_sCnt       = 39
	mh_sRemCnt    = 40
	mh_sSubID     = 41
	mh_sDoNorm    = 42
	mh_sUseQ16In  = 43
	mh_sUseQ16Out = 44
	mh_sEspOn     = 45
	mh_sXNOutF16  = 46
	mh_sEspAdd    = 47
	mh_sShExpF16  = 48
	mh_sGain      = 49
	mh_sPtrLo     = 50
	mh_sPtrHi     = 51
	mh_sRowPtrLo  = 52
	mh_sRowPtrHi  = 53
	mh_sWtPtrLo   = 54
	mh_sWtPtrHi   = 55
	mh_sCurRow    = 56
	mh_sCurWt     = 57
	mh_sNxtRow    = 58
	mh_sNxtWt     = 59
	mh_sTmp0      = 60
	mh_sTmp1      = 61
	mh_sSaveExec  = 62
	mh_sLeaderMsk = 63
	mh_sLane0Msk  = 64
	mh_sFMax15    = 65
	mh_sFMin15    = 66
	mh_sFInv15    = 67
	mh_sFTiny     = 68
	mh_sFInv2560  = 69
	mh_sFEps      = 70
	mh_sFQuarter  = 71
	mh_sFNegLog2E = 72
	mh_sF2        = 73
	mh_sInvRMS    = 74 // reused as sColsF16B (5120) in Phase 1!
	mh_sProj      = 75 // reused as sColsF32B (10240) in Phase 1!
	mh_sPermX4Lo  = 76
	mh_sPermX4Hi  = 77
	mh_sPermX8Lo  = 78
	mh_sPermX8Hi  = 79

	// VGPR layout (64 VGPRs -> W/SM=16 MAX occupancy!)
	mh_vH       = 0
	mh_vP       = 16
	mh_vW       = 32
	mh_vLid     = 48
	mh_vOff16_0 = 49
	mh_vOff16_1 = 50
	mh_vOff32_0 = 51
	mh_vOff32_1 = 52
	mh_vScOff0  = 53
	mh_vScOff1  = 54
	mh_vSubOff  = 55
	mh_vT0      = 56
	mh_vT1      = 57
	mh_vT2      = 58
	mh_vT3      = 59
	mh_vT4      = 60
	mh_vT6      = 62
	mh_vT7      = 63
)

func emitMHAdvTokLit(a *rdna4.Asm, lo, hi, stride uint32) {
	a.SMovB32Lit(mh_sTmp1, stride)
	a.SMulI32(mh_sTmp0, mh_sTok, mh_sTmp1)
	a.SMulHiU32(mh_sTmp1, mh_sTok, mh_sTmp1)
	a.SAddCoU32(lo, lo, mh_sTmp0)
	a.SAddCoCiU32(hi, hi, mh_sTmp1)
}

func emitMHWaveSumToLane0(a *rdna4.Asm, vVal uint32) {
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(mh_vT6, vVal, mh_sPermX4Lo, mh_sPermX4Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), mh_vT6)
	a.VPermLane16B32(mh_vT6, vVal, mh_sPermX8Lo, mh_sPermX8Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), mh_vT6)
	a.VPermLaneX16B32(mh_vT6, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddF32(vVal, rdna4.VReg(vVal), mh_vT6)
}

func emitMHPrologue(a *rdna4.Asm) {
	a.VMovB32(mh_vLid, rdna4.VReg(0))
	a.SMovB32(mh_sWgX, rdna4.RegTTmp9)

	a.SLoadB128(mh_sSrcLo, 0, 0x00)
	a.SLoadB128(mh_sTokLo, 0, 0x10)
	a.SLoadB128(mh_sWtLo, 0, 0x20)
	a.SLoadB128(mh_sRQ16Lo, 0, 0x30)
	a.SLoadB128(mh_sPrevInjLo, 0, 0x40)
	a.SLoadB128(mh_sXNLo, 0, 0x50)
	a.SLoadB128(mh_sESPScale, 0, 0x60)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(mh_sWgX, mh_sUCount)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(mh_sTmp0, mh_sWgX, rdna4.SImm(3))
	a.SLshrB32(mh_sTmp1, mh_sWgX, rdna4.SImm(29))
	a.SAddCoU32(mh_sPtrLo, mh_sTokLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sTokHi, mh_sTmp1)
	a.SLoadB64(mh_sTok, mh_sPtrLo, 0)

	a.VLshrrevB32(mh_vT0, rdna4.SImm(5), mh_vLid)
	a.VReadLaneB32(mh_sSubID, mh_vT0, rdna4.SImm(0))
	a.VLshlrevB32(mh_vSubOff, rdna4.SImm(2), mh_vT0)

	a.VLshlrevB32(mh_vOff16_0, rdna4.SImm(4), mh_vLid)
	a.VAddNcU32Lit(mh_vOff16_1, mhLocalX*16, mh_vOff16_0)
	a.VLshlrevB32(mh_vOff32_0, rdna4.SImm(5), mh_vLid)
	a.VAddNcU32Lit(mh_vOff32_1, mhLocalX*32, mh_vOff32_0)
	a.VLshrrevB32(mh_vScOff0, rdna4.SImm(2), mh_vLid)
	a.VLshlrevB32(mh_vScOff0, rdna4.SImm(2), mh_vScOff0)
	a.VAddNcU32Lit(mh_vScOff1, 40*4, mh_vScOff0)

	a.SAndB32(mh_sDoNorm, mh_sFlags, rdna4.SImm(2))
	a.SAndB32(mh_sUseQ16In, mh_sFlags, rdna4.SImm(4))
	a.SAndB32(mh_sUseQ16Out, mh_sFlags, rdna4.SImm(8))
	a.SAndB32(mh_sXNOutF16, mh_sFlags, rdna4.SImm(64))
	a.SAndB32Lit(mh_sEspAdd, mh_sFlags, 128)
	a.SAndB32Lit(mh_sShExpF16, mh_sFlags, 512)

	a.SOrB32(mh_sTmp0, mh_sESPLo, mh_sESPHi)
	a.SCmpLgU32(mh_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(mh_sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(mh_sTmp1, mh_sFlags, rdna4.SImm(32))
	a.SCmpLgU32(mh_sTmp1, rdna4.SImm(0))
	a.SCSelectB32(mh_sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(mh_sEspOn, mh_sTmp0, mh_sTmp1)

	a.SMovB32Lit(mh_sLeaderMsk, 0x11111111)
	a.SMovB32(mh_sLane0Msk, rdna4.SImm(1))
	a.SMovB32Lit(mh_sFMax15, 0x46FFFE00)
	a.SMovB32Lit(mh_sFMin15, 0xC6FFFE00)
	a.SMovB32Lit(mh_sFInv15, math.Float32bits(float32(1.0/32767.0)))
	a.SMovB32Lit(mh_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(mh_sFInv2560, math.Float32bits(float32(1.0/2560.0)))
	a.SMovB32Lit(mh_sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(mh_sFQuarter, 0x3E800000)
	a.SMovB32Lit(mh_sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(mh_sF2, 0x40000000)
	a.SMovB32Lit(mh_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(mh_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(mh_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(mh_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(mh_sInvRMS, mhColsD*2)
	a.SMovB32Lit(mh_sProj, mhColsD*4)

	a.SWaitKMCnt(0)
	a.SLshrB32(mh_sStart, mh_sPacked, rdna4.SImm(5))
	a.SAndB32(mh_sCnt, mh_sPacked, rdna4.SImm(31))

	emitMHAdvTokLit(a, mh_sPrevInjLo, mh_sPrevInjHi, 16)
	a.SLoadB128(mh_sRawInj0, mh_sPrevInjLo, 0)
}

func emitMHPhase1Init(a *rdna4.Asm) {
	a.SCmpEqU32(mh_sShExpF16, rdna4.SImm(0))
	a.SCBranchSCC1("p1_init_f32")

	a.SMulI32(mh_sTmp0, mh_sTok, mh_sInvRMS)
	a.SMulHiU32(mh_sTmp1, mh_sTok, mh_sInvRMS)
	a.SAddCoU32(mh_sPtrLo, mh_sDstLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sDstHi, mh_sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(mh_vW+0, mh_vOff16_0, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vW+4, mh_vOff16_1, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(mh_vP+wi*2+0, rdna4.VReg(mh_vW+wi), false)
		a.VCvtF32F16E64(mh_vP+wi*2+1, rdna4.VReg(mh_vW+wi), true)
		a.VCvtF32F16E64(mh_vP+8+wi*2+0, rdna4.VReg(mh_vW+4+wi), false)
		a.VCvtF32F16E64(mh_vP+8+wi*2+1, rdna4.VReg(mh_vW+4+wi), true)
	}
	a.SBranch("p1_init_done")

	a.Label("p1_init_f32")
	a.SMulI32(mh_sTmp0, mh_sTok, mh_sProj)
	a.SMulHiU32(mh_sTmp1, mh_sTok, mh_sProj)
	a.SAddCoU32(mh_sPtrLo, mh_sDstLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sDstHi, mh_sTmp1)
	a.SClause(3)
	a.GlobalLoadB128Ex(mh_vP+0, mh_vOff32_0, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vP+4, mh_vOff32_0, mh_sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vP+8, mh_vOff32_1, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vP+12, mh_vOff32_1, mh_sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("p1_init_done")
}

func emitMHUnpackFMA16(a *rdna4.Asm, vBuf, sWt uint32) {
	for wi := range uint32(4) {
		a.VCvtF32F16E64(mh_vT0, rdna4.VReg(vBuf+wi), false)
		a.VCvtF32F16E64(mh_vT1, rdna4.VReg(vBuf+wi), true)
		a.VFmacF32(mh_vP+wi*2+0, sWt, mh_vT0)
		a.VFmacF32(mh_vP+wi*2+1, sWt, mh_vT1)
		a.VCvtF32F16E64(mh_vT2, rdna4.VReg(vBuf+4+wi), false)
		a.VCvtF32F16E64(mh_vT3, rdna4.VReg(vBuf+4+wi), true)
		a.VFmacF32(mh_vP+8+wi*2+0, sWt, mh_vT2)
		a.VFmacF32(mh_vP+8+wi*2+1, sWt, mh_vT3)
	}
}

func emitMHPhase1Reduce(a *rdna4.Asm) {
	a.SCmpEqU32(mh_sCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_wait_only")

	a.SLshlB32(mh_sTmp0, mh_sStart, rdna4.SImm(2))
	a.SLshrB32(mh_sTmp1, mh_sStart, rdna4.SImm(30))
	a.SAddCoU32(mh_sRowPtrLo, mh_sRowLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sRowPtrHi, mh_sRowHi, mh_sTmp1)
	a.SAddCoU32(mh_sWtPtrLo, mh_sWtLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sWtPtrHi, mh_sWtHi, mh_sTmp1)

	a.SLoadB32(mh_sCurRow, mh_sRowPtrLo, 0)
	a.SLoadB32(mh_sCurWt, mh_sWtPtrLo, 0)
	a.SWaitKMCnt(0)

	a.SMulI32(mh_sTmp0, mh_sCurRow, mh_sInvRMS)
	a.SMulHiU32(mh_sTmp1, mh_sCurRow, mh_sInvRMS)
	a.SAddCoU32(mh_sPtrLo, mh_sSrcLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sSrcHi, mh_sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(mh_vH+0, mh_vOff16_0, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vH+4, mh_vOff16_1, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SAddCoU32(mh_sRowPtrLo, mh_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sRowPtrHi, mh_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(mh_sWtPtrLo, mh_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sWtPtrHi, mh_sWtPtrHi, rdna4.SImm(0))
	a.SSubCoU32(mh_sRemCnt, mh_sCnt, rdna4.SImm(1))

	a.SCmpEqU32(mh_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf0")

	a.SLoadB32(mh_sNxtRow, mh_sRowPtrLo, 0)
	a.SLoadB32(mh_sNxtWt, mh_sWtPtrLo, 0)
	a.SAddCoU32(mh_sRowPtrLo, mh_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sRowPtrHi, mh_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(mh_sWtPtrLo, mh_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sWtPtrHi, mh_sWtPtrHi, rdna4.SImm(0))

	a.Label("p1_pingpong")
	a.SWaitKMCnt(0)
	a.SMulI32(mh_sTmp0, mh_sNxtRow, mh_sInvRMS)
	a.SMulHiU32(mh_sTmp1, mh_sNxtRow, mh_sInvRMS)
	a.SAddCoU32(mh_sPtrLo, mh_sSrcLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sSrcHi, mh_sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(mh_vH+8, mh_vOff16_0, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vH+12, mh_vOff16_1, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(mh_sRemCnt, mh_sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(mh_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_phA_nopref")
	a.SLoadB32(mh_sCurRow, mh_sRowPtrLo, 0)
	a.SLoadB32(mh_sTmp0, mh_sWtPtrLo, 0)
	a.SAddCoU32(mh_sRowPtrLo, mh_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sRowPtrHi, mh_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(mh_sWtPtrLo, mh_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sWtPtrHi, mh_sWtPtrHi, rdna4.SImm(0))
	a.Label("p1_phA_nopref")

	a.SWaitLoadCnt(2)
	emitMHUnpackFMA16(a, mh_vH+0, mh_sCurWt)

	a.SCmpEqU32(mh_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf1")

	a.SWaitKMCnt(0)
	a.SMovB32(mh_sCurWt, mh_sTmp0)
	a.SMulI32(mh_sTmp0, mh_sCurRow, mh_sInvRMS)
	a.SMulHiU32(mh_sTmp1, mh_sCurRow, mh_sInvRMS)
	a.SAddCoU32(mh_sPtrLo, mh_sSrcLo, mh_sTmp0)
	a.SAddCoCiU32(mh_sPtrHi, mh_sSrcHi, mh_sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(mh_vH+0, mh_vOff16_0, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vH+4, mh_vOff16_1, mh_sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(mh_sRemCnt, mh_sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(mh_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_phB_nopref")
	a.SLoadB32(mh_sNxtRow, mh_sRowPtrLo, 0)
	a.SLoadB32(mh_sTmp0, mh_sWtPtrLo, 0)
	a.SAddCoU32(mh_sRowPtrLo, mh_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sRowPtrHi, mh_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(mh_sWtPtrLo, mh_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(mh_sWtPtrHi, mh_sWtPtrHi, rdna4.SImm(0))
	a.Label("p1_phB_nopref")

	a.SWaitLoadCnt(2)
	emitMHUnpackFMA16(a, mh_vH+8, mh_sNxtWt)

	a.SCmpEqU32(mh_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf0")
	a.SWaitKMCnt(0)
	a.SMovB32(mh_sNxtWt, mh_sTmp0)
	a.SBranch("p1_pingpong")

	a.Label("p1_tail_buf0")
	a.SWaitLoadCnt(0)
	emitMHUnpackFMA16(a, mh_vH+0, mh_sCurWt)
	a.SBranch("p1_done")

	a.Label("p1_tail_buf1")
	a.SWaitLoadCnt(0)
	emitMHUnpackFMA16(a, mh_vH+8, mh_sNxtWt)
	a.SBranch("p1_done")

	a.Label("p1_wait_only")
	a.SWaitLoadCnt(0)
	a.SWaitKMCnt(0)
}

func emitMHPhase2LoadRAndGain(a *rdna4.Asm, c uint32, pfx string) {
	a.SCmpEqU32(mh_sUseQ16In, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "r_f32")
	a.SClause(3)
	a.GlobalLoadB32(mh_vT0, mh_vScOff0, mh_sRQ16ScLo, 0)
	a.GlobalLoadB32(mh_vT1, mh_vScOff1, mh_sRQ16ScLo, 0)
	a.GlobalLoadB128Ex(mh_vW+0, mh_vOff16_0, mh_sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mh_vW+4, mh_vOff16_1, mh_sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VBfeI32(mh_vH+wi*2+0, rdna4.VReg(mh_vW+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(mh_vH+wi*2+1, rdna4.VReg(mh_vW+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(mh_vH+wi*2+0, rdna4.VReg(mh_vH+wi*2+0))
		a.VCvtF32I32(mh_vH+wi*2+1, rdna4.VReg(mh_vH+wi*2+1))
		a.VMulF32(mh_vH+wi*2+0, rdna4.VReg(mh_vH+wi*2+0), mh_vT0)
		a.VMulF32(mh_vH+wi*2+1, rdna4.VReg(mh_vH+wi*2+1), mh_vT0)

		a.VBfeI32(mh_vH+8+wi*2+0, rdna4.VReg(mh_vW+4+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(mh_vH+8+wi*2+1, rdna4.VReg(mh_vW+4+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(mh_vH+8+wi*2+0, rdna4.VReg(mh_vH+8+wi*2+0))
		a.VCvtF32I32(mh_vH+8+wi*2+1, rdna4.VReg(mh_vH+8+wi*2+1))
		a.VMulF32(mh_vH+8+wi*2+0, rdna4.VReg(mh_vH+8+wi*2+0), mh_vT1)
		a.VMulF32(mh_vH+8+wi*2+1, rdna4.VReg(mh_vH+8+wi*2+1), mh_vT1)
	}
	a.SBranch(pfx + "r_loaded")

	a.Label(pfx + "r_f32")
	a.SClause(3)
	a.GlobalLoadB128(mh_vH+0, mh_vOff32_0, mh_sRFullLo, 0)
	a.GlobalLoadB128(mh_vH+4, mh_vOff32_0, mh_sRFullLo, 16)
	a.GlobalLoadB128(mh_vH+8, mh_vOff32_1, mh_sRFullLo, 0)
	a.GlobalLoadB128(mh_vH+12, mh_vOff32_1, mh_sRFullLo, 16)
	a.SWaitLoadCnt(0)

	a.Label(pfx + "r_loaded")
	a.VMovB32(mh_vT0, mh_sRawInj0+c)
	a.VMulF32(mh_vT0, mh_sFQuarter, mh_vT0)
	a.VMulF32(mh_vT0, mh_sFNegLog2E, mh_vT0)
	a.VExpF32(mh_vT0, rdna4.VReg(mh_vT0))
	a.VAddF32(mh_vT0, rdna4.SFltPos1, mh_vT0)
	a.VRcpF32(mh_vT1, rdna4.VReg(mh_vT0))
	a.VFmaF32Mod(mh_vT2, rdna4.VReg(mh_vT0), rdna4.VReg(mh_vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(mh_vT1, rdna4.VReg(mh_vT2), rdna4.VReg(mh_vT1), rdna4.VReg(mh_vT1))
	a.VMulF32(mh_vT1, mh_sF2, mh_vT1)
	a.VReadLaneB32(mh_sGain, mh_vT1, rdna4.SImm(0))
	for j := range uint32(16) {
		a.VFmacF32(mh_vH+j, mh_sGain, mh_vP+j)
	}
}

func emitMHPhase2ESP(a *rdna4.Asm, pfx string) {
	a.SCmpEqU32(mh_sEspOn, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "no_esp")
	a.SClause(3)
	a.GlobalLoadB128(mh_vW+0, mh_vOff32_0, mh_sESPLo, 0)
	a.GlobalLoadB128(mh_vW+4, mh_vOff32_0, mh_sESPLo, 16)
	a.GlobalLoadB128(mh_vW+8, mh_vOff32_1, mh_sESPLo, 0)
	a.GlobalLoadB128(mh_vW+12, mh_vOff32_1, mh_sESPLo, 16)
	a.SWaitLoadCnt(0)
	a.VMulF32(mh_vT0, rdna4.VReg(mh_vH+0), mh_vW+0)
	for j := uint32(1); j < 16; j++ {
		a.VFmacF32(mh_vT0, rdna4.VReg(mh_vH+j), mh_vW+j)
	}
	emitMHWaveSumToLane0(a, mh_vT0)
	a.SAndSaveExecB32(mh_sSaveExec, mh_sLane0Msk)
	a.DSStoreB32(mh_vSubOff, mh_vT0, 0)
	a.SMovB32(rdna4.RegExecLo, mh_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VMovB32(mh_vT7, rdna4.SImm(0))
	a.SClause(4)
	a.DSLoadB32(mh_vT0, mh_vT7, 0)
	a.DSLoadB32(mh_vT1, mh_vT7, 4)
	a.DSLoadB32(mh_vT2, mh_vT7, 8)
	a.DSLoadB32(mh_vT3, mh_vT7, 12)
	a.DSLoadB32(mh_vT4, mh_vT7, 16)
	a.SWaitDSCnt(0)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT1)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT2)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT3)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT4)
	a.SBarrier()
	a.SMovB32Lit(mh_sTmp0, 0x80000000)
	a.SCmpEqU32(mh_sEspAdd, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "esp_proj")
	a.SXorB32(mh_sProj, mh_sESPScale, mh_sTmp0)
	a.SBranch(pfx + "esp_apply")
	a.Label(pfx + "esp_proj")
	a.VMulF32(mh_vT0, mh_sESPScale, mh_vT0)
	a.VReadLaneB32(mh_sProj, mh_vT0, rdna4.SImm(0))
	a.Label(pfx + "esp_apply")
	a.SXorB32(mh_sProj, mh_sProj, mh_sTmp0)
	for j := range uint32(16) {
		a.VFmacF32(mh_vH+j, mh_sProj, mh_vW+j)
	}
	a.Label(pfx + "no_esp")
}

func emitMHPhase2WriteBack(a *rdna4.Asm, pfx string) {
	a.VMulF32(mh_vT7, rdna4.VReg(mh_vH+0), mh_vH+0)
	for j := uint32(1); j < 16; j++ {
		a.VFmacF32(mh_vT7, rdna4.VReg(mh_vH+j), mh_vH+j)
	}

	a.SCmpEqU32(mh_sUseQ16Out, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "wb_f32")

	for it := range uint32(2) {
		hBase := mh_vH + it*8
		scOffV := mh_vScOff0 + it
		off16V := mh_vOff16_0 + it
		pkBase := mh_vW + it*4

		a.VAndB32Lit(mh_vT0, 0x7FFFFFFF, hBase+0)
		for j := uint32(1); j < 8; j++ {
			a.VAndB32Lit(mh_vT1, 0x7FFFFFFF, hBase+j)
			a.VMaxNumF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT1)
		}
		a.VMaxNumF32DPP(mh_vT0, mh_vT0, mh_vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(mh_vT0, mh_vT0, mh_vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))

		a.VMulF32(mh_vT1, mh_sFInv15, mh_vT0)
		a.SAndSaveExecB32(mh_sSaveExec, mh_sLeaderMsk)
		a.GlobalStoreB32Ex(scOffV, mh_vT1, mh_sRQ16ScLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.SMovB32(rdna4.RegExecLo, mh_sSaveExec)

		a.VRcpF32(mh_vT2, rdna4.VReg(mh_vT0))
		a.VFmaF32Mod(mh_vT3, rdna4.VReg(mh_vT0), rdna4.VReg(mh_vT2), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(mh_vT2, rdna4.VReg(mh_vT3), rdna4.VReg(mh_vT2), rdna4.VReg(mh_vT2))
		a.VMulF32(mh_vT4, mh_sFMax15, mh_vT2)
		a.VFmaF32Mod(mh_vT3, rdna4.VReg(mh_vT0), rdna4.VReg(mh_vT4), mh_sFMax15, rdna4.NegSrc0)
		a.VFmaF32(mh_vT2, rdna4.VReg(mh_vT3), rdna4.VReg(mh_vT2), rdna4.VReg(mh_vT4))
		a.VCmpLtF32(mh_sFTiny, mh_vT0)
		a.VCndMaskB32E64(mh_vT2, rdna4.SImm(0), rdna4.VReg(mh_vT2), rdna4.RegVccLo)

		for wi := range uint32(4) {
			a.VMulF32(mh_vT3, rdna4.VReg(hBase+wi*2+0), mh_vT2)
			a.VRndneF32(mh_vT3, rdna4.VReg(mh_vT3))
			a.VMaxNumF32(mh_vT3, mh_sFMin15, mh_vT3)
			a.VMinNumF32(mh_vT3, mh_sFMax15, mh_vT3)
			a.VCvtI32F32(mh_vT3, rdna4.VReg(mh_vT3))
			a.VAndB32Lit(mh_vT3, 0xFFFF, mh_vT3)

			a.VMulF32(mh_vT4, rdna4.VReg(hBase+wi*2+1), mh_vT2)
			a.VRndneF32(mh_vT4, rdna4.VReg(mh_vT4))
			a.VMaxNumF32(mh_vT4, mh_sFMin15, mh_vT4)
			a.VMinNumF32(mh_vT4, mh_sFMax15, mh_vT4)
			a.VCvtI32F32(mh_vT4, rdna4.VReg(mh_vT4))
			a.VLshlAddU32(pkBase+wi, rdna4.VReg(mh_vT4), rdna4.SImm(16), rdna4.VReg(mh_vT3))
		}
		a.GlobalStoreB128Ex(off16V, pkBase, mh_sRQ16Lo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	}
	a.SBranch(pfx + "skip_wb")

	a.Label(pfx + "wb_f32")
	a.SClause(3)
	a.GlobalStoreB128(mh_vOff32_0, mh_vH+0, mh_sRFullLo, 0)
	a.GlobalStoreB128(mh_vOff32_0, mh_vH+4, mh_sRFullLo, 16)
	a.GlobalStoreB128(mh_vOff32_1, mh_vH+8, mh_sRFullLo, 0)
	a.GlobalStoreB128(mh_vOff32_1, mh_vH+12, mh_sRFullLo, 16)

	a.Label(pfx + "skip_wb")
}

func emitMHPhase2RMSNorm(a *rdna4.Asm, c uint32, pfx string) {
	a.SCmpEqU32(mh_sDoNorm, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "skip_norm")

	a.SClause(3)
	a.GlobalLoadB128(mh_vW+0, mh_vOff32_0, mh_sNormWLo, 0)
	a.GlobalLoadB128(mh_vW+4, mh_vOff32_0, mh_sNormWLo, 16)
	a.GlobalLoadB128(mh_vW+8, mh_vOff32_1, mh_sNormWLo, 0)
	a.GlobalLoadB128(mh_vW+12, mh_vOff32_1, mh_sNormWLo, 16)

	emitMHWaveSumToLane0(a, mh_vT7)
	a.SAndSaveExecB32(mh_sSaveExec, mh_sLane0Msk)
	a.DSStoreB32(mh_vSubOff, mh_vT7, uint16(c*20))
	a.SMovB32(rdna4.RegExecLo, mh_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VMovB32(mh_vT6, rdna4.SImm(0))
	a.SClause(4)
	a.DSLoadB32(mh_vT0, mh_vT6, uint16(c*20+0))
	a.DSLoadB32(mh_vT1, mh_vT6, uint16(c*20+4))
	a.DSLoadB32(mh_vT2, mh_vT6, uint16(c*20+8))
	a.DSLoadB32(mh_vT3, mh_vT6, uint16(c*20+12))
	a.DSLoadB32(mh_vT4, mh_vT6, uint16(c*20+16))
	a.SWaitDSCnt(0)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT1)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT2)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT3)
	a.VAddF32(mh_vT0, rdna4.VReg(mh_vT0), mh_vT4)
	a.VMulF32(mh_vT0, mh_sFInv2560, mh_vT0)
	a.VAddF32(mh_vT0, mh_sFEps, mh_vT0)
	a.VSqrtF32(mh_vT0, rdna4.VReg(mh_vT0))
	a.VRcpF32(mh_vT1, rdna4.VReg(mh_vT0))
	a.VFmaF32Mod(mh_vT2, rdna4.VReg(mh_vT0), rdna4.VReg(mh_vT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(mh_vT1, rdna4.VReg(mh_vT2), rdna4.VReg(mh_vT1), rdna4.VReg(mh_vT1))
	a.VReadLaneB32(mh_sInvRMS, mh_vT1, rdna4.SImm(0))

	a.SWaitLoadCnt(0)
	for j := range uint32(16) {
		a.VMulF32(mh_vH+j, mh_sInvRMS, mh_vH+j)
		a.VMulF32(mh_vH+j, rdna4.VReg(mh_vH+j), mh_vW+j)
	}

	a.SCmpEqU32(mh_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "xn_f32")

	for wi := range uint32(8) {
		a.VCvtF16F32E64(mh_vT0, rdna4.VReg(mh_vH+wi*2+0))
		a.VCvtF16F32E64(mh_vT1, rdna4.VReg(mh_vH+wi*2+1))
		a.VPackB32F16(mh_vW+wi, rdna4.VReg(mh_vT0), rdna4.VReg(mh_vT1))
	}
	a.SClause(1)
	a.GlobalStoreB128Ex(mh_vOff16_0, mh_vW+0, mh_sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(mh_vOff16_1, mh_vW+4, mh_sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SBranch(pfx + "skip_norm")

	a.Label(pfx + "xn_f32")
	a.SClause(3)
	a.GlobalStoreB128(mh_vOff32_0, mh_vH+0, mh_sXNLo, 0)
	a.GlobalStoreB128(mh_vOff32_0, mh_vH+4, mh_sXNLo, 16)
	a.GlobalStoreB128(mh_vOff32_1, mh_vH+8, mh_sXNLo, 0)
	a.GlobalStoreB128(mh_vOff32_1, mh_vH+12, mh_sXNLo, 16)

	a.Label(pfx + "skip_norm")
}

func emitMHPhase2Advance(a *rdna4.Asm, pfx string) {
	a.SAddCoU32Lit(mh_sRFullLo, mh_sRFullLo, 2560*4)
	a.SAddCoCiU32(mh_sRFullHi, mh_sRFullHi, rdna4.SImm(0))
	a.SAddCoU32Lit(mh_sRQ16Lo, mh_sRQ16Lo, 2560*2)
	a.SAddCoCiU32(mh_sRQ16Hi, mh_sRQ16Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(mh_sRQ16ScLo, mh_sRQ16ScLo, 80*4)
	a.SAddCoCiU32(mh_sRQ16ScHi, mh_sRQ16ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(mh_sNormWLo, mh_sNormWLo, 2560*4)
	a.SAddCoCiU32(mh_sNormWHi, mh_sNormWHi, rdna4.SImm(0))

	a.SCmpEqU32(mh_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1(pfx + "adv_xn_f32")
	a.SAddCoU32Lit(mh_sXNLo, mh_sXNLo, 2560*2)
	a.SAddCoCiU32(mh_sXNHi, mh_sXNHi, rdna4.SImm(0))
	a.SBranch(pfx + "adv_done")
	a.Label(pfx + "adv_xn_f32")
	a.SAddCoU32Lit(mh_sXNLo, mh_sXNLo, 2560*4)
	a.SAddCoCiU32(mh_sXNHi, mh_sXNHi, rdna4.SImm(0))
	a.Label(pfx + "adv_done")
}

// BuildMoEWaveReduceHCWriteNormRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing Layer l's MoEWaveReduce (both D=2560 halves in registers) directly into Layer l+1's
// HCWriteNormQ16 (residual add + optional ESP + R writeback + 4-stream RMSNorm), eliminating
// DmQ16 write+read, Q16 pack/unpack, half-token WG launch overhead, and one full barrier per layer!
// Grid = (UCount, 1, 1), localX = 160 (5 Wave32s), LDS = 80 B, VGPR = 64 (16 waves/SIMD MAX!).
func BuildMoEWaveReduceHCWriteNormRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitMHPrologue(a)
	emitMHPhase1Init(a)
	emitMHPhase1Reduce(a)

	a.Label("p1_done")
	emitMHAdvTokLit(a, mh_sRFullLo, mh_sRFullHi, 4*2560*4)
	emitMHAdvTokLit(a, mh_sRQ16Lo, mh_sRQ16Hi, 4*2560*2)
	emitMHAdvTokLit(a, mh_sRQ16ScLo, mh_sRQ16ScHi, 4*80*4)
	a.SCmpEqU32(mh_sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1("p2_adv_xn_f32")
	emitMHAdvTokLit(a, mh_sXNLo, mh_sXNHi, 4*2560*2)
	a.SBranch("p2_adv_xn_done")
	a.Label("p2_adv_xn_f32")
	emitMHAdvTokLit(a, mh_sXNLo, mh_sXNHi, 4*2560*4)
	a.Label("p2_adv_xn_done")

	for c := range uint32(4) {
		pfx := fmt.Sprintf("c%d_", c)
		emitMHPhase2LoadRAndGain(a, c, pfx)
		emitMHPhase2ESP(a, pfx)
		emitMHPhase2WriteBack(a, pfx)
		emitMHPhase2RMSNorm(a, c, pfx)
		if c < 3 {
			emitMHPhase2Advance(a, pfx)
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEWaveReduceHCWriteNormRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "MoEWaveReduceHCWriteNorm",
		VGPRCount:   64,
		SGPRCount:   80,
		LDSBytes:    mhLdsBytes,
		KernargSize: 128,
		MaxWGSize:   mhLocalX,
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
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 4, Kind: 3},
			{Offset: 0x64, Size: 4, Kind: 2},
			{Offset: 0x68, Size: 4, Kind: 2},
			{Offset: 0x6C, Size: 4, Kind: 2},
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(MoEWaveReduceHCWriteNorm): %v", err))
	}
	return spec
}
