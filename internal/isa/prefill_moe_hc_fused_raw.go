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

// BuildMoEWaveReduceHCWriteNormRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing Layer l's MoEWaveReduce (both D=2560 halves in registers) directly into Layer l+1's
// HCWriteNormQ16 (residual add + optional ESP + R writeback + 4-stream RMSNorm), eliminating
// DmQ16 write+read, Q16 pack/unpack, half-token WG launch overhead, and one full barrier per layer!
// Grid = (UCount, 1, 1), localX = 160 (5 Wave32s), LDS = 80 B, VGPR = 64 (16 waves/SIMD MAX!).
func BuildMoEWaveReduceHCWriteNormRawSpec() rdna4.KernelSpec {
	const (
		localX   uint32 = 160
		ldsBytes uint32 = 20 * 4 // 4 streams x 5 waves = 80 B
		colsD    uint32 = 2560
	)

	// SGPR layout (80 SGPRs; all SLoadB128 4-aligned, all SLoadB64 & 64-bit pairs 2-aligned!)
	const (
		sWgX                   = 2
		sSrcLo, sSrcHi         = 4, 5   // 0x00
		sDstLo, sDstHi         = 6, 7   // 0x08
		sTokLo, sTokHi         = 8, 9   // 0x10
		sRowLo, sRowHi         = 10, 11 // 0x18
		sWtLo, sWtHi           = 12, 13 // 0x20
		sRFullLo, sRFullHi     = 14, 15 // 0x28
		sRQ16Lo, sRQ16Hi       = 16, 17 // 0x30
		sRQ16ScLo, sRQ16ScHi   = 18, 19 // 0x38
		sPrevInjLo, sPrevInjHi = 20, 21 // 0x40
		sNormWLo, sNormWHi     = 22, 23 // 0x48
		sXNLo, sXNHi           = 24, 25 // 0x50
		sESPLo, sESPHi         = 26, 27 // 0x58
		sESPScale              = 28     // 0x60
		sUCount                = 29     // 0x64
		sFlags                 = 30     // 0x68
		sPad0                  = 31     // 0x6C
		sRawInj0               = 32     // 4-aligned (SLoadB128 32..35!)
		sRawInj1               = 33
		sRawInj2               = 34
		sRawInj3               = 35
		sTok                   = 36 // 2-aligned (SLoadB64 36..37!)
		sPacked                = 37
		sStart                 = 38
		sCnt                   = 39
		sRemCnt                = 40
		sSubID                 = 41
		sDoNorm                = 42
		sUseQ16In              = 43
		sUseQ16Out             = 44
		sEspOn                 = 45
		sXNOutF16              = 46
		sEspAdd                = 47
		sShExpF16              = 48
		sGain                  = 49
		sPtrLo, sPtrHi         = 50, 51
		sRowPtrLo, sRowPtrHi   = 52, 53
		sWtPtrLo, sWtPtrHi     = 54, 55
		sCurRow                = 56
		sCurWt                 = 57
		sNxtRow                = 58
		sNxtWt                 = 59
		sTmp0                  = 60
		sTmp1                  = 61
		sSaveExec              = 62
		sLeaderMask            = 63 // 0x11111111
		sLane0Mask             = 64 // 0x00000001
		sFMax15                = 65
		sFMin15                = 66
		sFInv15                = 67
		sFTiny                 = 68
		sFInv2560              = 69
		sFEps                  = 70
		sFQuarter              = 71
		sFNegLog2E             = 72
		sF2                    = 73
		sInvRMS                = 74 // reused as sColsF16B (5120) in Phase 1!
		sProj                  = 75 // reused as sColsF32B (10240) in Phase 1!
		sPermX4Lo              = 76
		sPermX4Hi              = 77
		sPermX8Lo              = 78
		sPermX8Hi              = 79
	)

	// VGPR layout (64 VGPRs -> W/SM=16 MAX occupancy!)
	const (
		vH       = 0  // Phase 1: ping=0..7 (it0=0..3, it1=4..7), pong=8..15; Phase 2: vH[0..15]
		vP       = 16 // Phase 1: F32 accum 0..15 (it0=0..7, it1=8..15); Phase 2: PrevOut live!
		vW       = 32 // Phase 1: ShExp FP16 load 0..7; Phase 2: ESP/NormW/Q16 pack temp
		vLid     = 48
		vOff16_0 = 49
		vOff16_1 = 50
		vOff32_0 = 51
		vOff32_1 = 52
		vScOff0  = 53
		vScOff1  = 54
		vSubOff  = 55
		vT0      = 56
		vT1      = 57
		vT2      = 58
		vT3      = 59
		vT4      = 60
		vT5      = 61
		vT6      = 62
		vT7      = 63
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)

	// Load 112 B of kernargs (offsets 0x00..0x6F)
	a.SLoadB128(sSrcLo, 0, 0x00)
	a.SLoadB128(sTokLo, 0, 0x10)
	a.SLoadB128(sWtLo, 0, 0x20)
	a.SLoadB128(sRQ16Lo, 0, 0x30)
	a.SLoadB128(sPrevInjLo, 0, 0x40)
	a.SLoadB128(sXNLo, 0, 0x50)
	a.SLoadB128(sESPScale, 0, 0x60)
	a.SWaitKMCnt(0)

	// Early exit if wgIdX >= UCount
	a.SCmpGeU32(sWgX, sUCount)
	a.SCBranchSCC1("early_exit")

	// Load (sTok, sPacked) from TokOffAddr + wgIdX*8
	a.SLshlB32(sTmp0, sWgX, rdna4.SImm(3))
	a.SLshrB32(sTmp1, sWgX, rdna4.SImm(29))
	a.SAddCoU32(sPtrLo, sTokLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sTokHi, sTmp1)
	a.SLoadB64(sTok, sPtrLo, 0)

	// Precompute offsets & decode flags while (sTok, sPacked) load is in flight!
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VLshlrevB32(vSubOff, rdna4.SImm(2), vT0)

	a.VLshlrevB32(vOff16_0, rdna4.SImm(4), vLid)
	a.VAddNcU32Lit(vOff16_1, localX*16, vOff16_0) // +2560 B
	a.VLshlrevB32(vOff32_0, rdna4.SImm(5), vLid)
	a.VAddNcU32Lit(vOff32_1, localX*32, vOff32_0) // +5120 B
	a.VLshrrevB32(vScOff0, rdna4.SImm(2), vLid)
	a.VLshlrevB32(vScOff0, rdna4.SImm(2), vScOff0)
	a.VAddNcU32Lit(vScOff1, 40*4, vScOff0) // +160 B

	a.SAndB32(sDoNorm, sFlags, rdna4.SImm(2))
	a.SAndB32(sUseQ16In, sFlags, rdna4.SImm(4))
	a.SAndB32(sUseQ16Out, sFlags, rdna4.SImm(8))
	a.SAndB32(sXNOutF16, sFlags, rdna4.SImm(64))
	a.SAndB32Lit(sEspAdd, sFlags, 128)
	a.SAndB32Lit(sShExpF16, sFlags, 512)

	// espOn = ((flags & 32) != 0) && (espAddr != 0)
	a.SOrB32(sTmp0, sESPLo, sESPHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sTmp1, sFlags, rdna4.SImm(32))
	a.SCmpLgU32(sTmp1, rdna4.SImm(0))
	a.SCSelectB32(sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sEspOn, sTmp0, sTmp1)

	a.SMovB32Lit(sLeaderMask, 0x11111111)
	a.SMovB32(sLane0Mask, rdna4.SImm(1))
	a.SMovB32Lit(sFMax15, 0x46FFFE00)
	a.SMovB32Lit(sFMin15, 0xC6FFFE00)
	a.SMovB32Lit(sFInv15, math.Float32bits(float32(1.0/32767.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(sFInv2560, math.Float32bits(float32(1.0/2560.0)))
	a.SMovB32Lit(sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(sFQuarter, 0x3E800000)
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(sF2, 0x40000000)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sInvRMS, colsD*2) // sColsF16B = 5120 during Phase 1
	a.SMovB32Lit(sProj, colsD*4)   // sColsF32B = 10240 during Phase 1

	advTokLit := func(lo, hi, stride uint32) {
		a.SMovB32Lit(sTmp1, stride)
		a.SMulI32(sTmp0, sTok, sTmp1)
		a.SMulHiU32(sTmp1, sTok, sTmp1)
		a.SAddCoU32(lo, lo, sTmp0)
		a.SAddCoCiU32(hi, hi, sTmp1)
	}

	a.SWaitKMCnt(0) // sTok, sPacked ready!
	a.SLshrB32(sStart, sPacked, rdna4.SImm(5))
	a.SAndB32(sCnt, sPacked, rdna4.SImm(31))

	// Overlap sRawInj0..3 load (4 F32 for token sTok) with Phase 1 MoEWaveReduce!
	advTokLit(sPrevInjLo, sPrevInjHi, 16)
	a.SLoadB128(sRawInj0, sPrevInjLo, 0)

	// =========================================================================
	// Phase 1: MoEWaveReduce for BOTH halves (it=0, it=1) directly into vP[0..15]!
	// =========================================================================
	a.SCmpEqU32(sShExpF16, rdna4.SImm(0))
	a.SCBranchSCC1("p1_init_f32")

	// Initial ShExp output is packed FP16 (5120 B/tok)
	a.SMulI32(sTmp0, sTok, sInvRMS)
	a.SMulHiU32(sTmp1, sTok, sInvRMS)
	a.SAddCoU32(sPtrLo, sDstLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sDstHi, sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(vW+0, vOff16_0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vW+4, vOff16_1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(vP+wi*2+0, rdna4.VReg(vW+wi), false)
		a.VCvtF32F16E64(vP+wi*2+1, rdna4.VReg(vW+wi), true)
		a.VCvtF32F16E64(vP+8+wi*2+0, rdna4.VReg(vW+4+wi), false)
		a.VCvtF32F16E64(vP+8+wi*2+1, rdna4.VReg(vW+4+wi), true)
	}
	a.SBranch("p1_init_done")

	// Initial ShExp output is F32 (10240 B/tok)
	a.Label("p1_init_f32")
	a.SMulI32(sTmp0, sTok, sProj)
	a.SMulHiU32(sTmp1, sTok, sProj)
	a.SAddCoU32(sPtrLo, sDstLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sDstHi, sTmp1)
	a.SClause(3)
	a.GlobalLoadB128Ex(vP+0, vOff32_0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vP+4, vOff32_0, sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vP+8, vOff32_1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vP+12, vOff32_1, sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("p1_init_done")

	// Guard cnt == 0
	a.SCmpEqU32(sCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_wait_only")

	// Set sRowPtr = RowAddr + start*4, sWtPtr = WtAddr + start*4
	a.SLshlB32(sTmp0, sStart, rdna4.SImm(2))
	a.SLshrB32(sTmp1, sStart, rdna4.SImm(30))
	a.SAddCoU32(sRowPtrLo, sRowLo, sTmp0)
	a.SAddCoCiU32(sRowPtrHi, sRowHi, sTmp1)
	a.SAddCoU32(sWtPtrLo, sWtLo, sTmp0)
	a.SAddCoCiU32(sWtPtrHi, sWtHi, sTmp1)

	// Load k=0 (row, wt)
	a.SLoadB32(sCurRow, sRowPtrLo, 0)
	a.SLoadB32(sCurWt, sWtPtrLo, 0)
	a.SWaitKMCnt(0) // drains sRawInj0..3 + k=0 (row, wt)!

	// Issue k=0 2x GlobalLoadB128Ex into vBuf0 (vH[0..7])
	a.SMulI32(sTmp0, sCurRow, sInvRMS)
	a.SMulHiU32(sTmp1, sCurRow, sInvRMS)
	a.SAddCoU32(sPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sSrcHi, sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(vH+0, vOff16_0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vH+4, vOff16_1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.SSubCoU32(sRemCnt, sCnt, rdna4.SImm(1))

	emitUnpackFMA16 := func(vBuf, sWt uint32) {
		for wi := range uint32(4) {
			a.VCvtF32F16E64(vT0, rdna4.VReg(vBuf+wi), false)
			a.VCvtF32F16E64(vT1, rdna4.VReg(vBuf+wi), true)
			a.VFmacF32(vP+wi*2+0, sWt, vT0)
			a.VFmacF32(vP+wi*2+1, sWt, vT1)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vBuf+4+wi), false)
			a.VCvtF32F16E64(vT3, rdna4.VReg(vBuf+4+wi), true)
			a.VFmacF32(vP+8+wi*2+0, sWt, vT2)
			a.VFmacF32(vP+8+wi*2+1, sWt, vT3)
		}
	}

	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf0")

	// Preload k=1 (sNxtRow, sNxtWt)
	a.SLoadB32(sNxtRow, sRowPtrLo, 0)
	a.SLoadB32(sNxtWt, sWtPtrLo, 0)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))

	// 2-deep ping-pong loop: each step issues 2 GlobalLoadB128Ex -> SWaitLoadCnt(2)!
	a.Label("p1_pingpong")
	// --- Phase A: issue vBuf1 (vH+8..15), drain vBuf0 (and initial F32 PrevOut on iter 0) ---
	a.SWaitKMCnt(0)
	a.SMulI32(sTmp0, sNxtRow, sInvRMS)
	a.SMulHiU32(sTmp1, sNxtRow, sInvRMS)
	a.SAddCoU32(sPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sSrcHi, sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(vH+8, vOff16_0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vH+12, vOff16_1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(sRemCnt, sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_phA_nopref")
	a.SLoadB32(sCurRow, sRowPtrLo, 0)
	a.SLoadB32(sTmp0, sWtPtrLo, 0)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.Label("p1_phA_nopref")

	a.SWaitLoadCnt(2) // CRITICAL: 2 GlobalLoadB128Ex in flight for vBuf1!
	emitUnpackFMA16(vH+0, sCurWt)

	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf1")

	// --- Phase B: issue vBuf0 (vH+0..7), drain vBuf1 ---
	a.SWaitKMCnt(0)
	a.SMovB32(sCurWt, sTmp0)
	a.SMulI32(sTmp0, sCurRow, sInvRMS)
	a.SMulHiU32(sTmp1, sCurRow, sInvRMS)
	a.SAddCoU32(sPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sSrcHi, sTmp1)
	a.SClause(1)
	a.GlobalLoadB128Ex(vH+0, vOff16_0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vH+4, vOff16_1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(sRemCnt, sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_phB_nopref")
	a.SLoadB32(sNxtRow, sRowPtrLo, 0)
	a.SLoadB32(sTmp0, sWtPtrLo, 0)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.Label("p1_phB_nopref")

	a.SWaitLoadCnt(2) // CRITICAL: 2 GlobalLoadB128Ex in flight for vBuf0!
	emitUnpackFMA16(vH+8, sNxtWt)

	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("p1_tail_buf0")
	a.SWaitKMCnt(0)
	a.SMovB32(sNxtWt, sTmp0)
	a.SBranch("p1_pingpong")

	a.Label("p1_tail_buf0")
	a.SWaitLoadCnt(0)
	emitUnpackFMA16(vH+0, sCurWt)
	a.SBranch("p1_done")

	a.Label("p1_tail_buf1")
	a.SWaitLoadCnt(0)
	emitUnpackFMA16(vH+8, sNxtWt)
	a.SBranch("p1_done")

	a.Label("p1_wait_only")
	a.SWaitLoadCnt(0)
	a.SWaitKMCnt(0)

	// =========================================================================
	// Phase 2: HCWriteNormQ16 with exact F32 PrevOut already in vP[0..15]!
	// =========================================================================
	a.Label("p1_done")
	advTokLit(sRFullLo, sRFullHi, 4*2560*4)
	advTokLit(sRQ16Lo, sRQ16Hi, 4*2560*2)
	advTokLit(sRQ16ScLo, sRQ16ScHi, 4*80*4)
	a.SCmpEqU32(sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1("p2_adv_xn_f32")
	advTokLit(sXNLo, sXNHi, 4*2560*2)
	a.SBranch("p2_adv_xn_done")
	a.Label("p2_adv_xn_f32")
	advTokLit(sXNLo, sXNHi, 4*2560*4)
	a.Label("p2_adv_xn_done")

	emitWaveSumToLane0 := func(vVal uint32) {
		a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vT6, vVal, sPermX4Lo, sPermX4Hi)
		a.VAddF32(vVal, rdna4.VReg(vVal), vT6)
		a.VPermLane16B32(vT6, vVal, sPermX8Lo, sPermX8Hi)
		a.VAddF32(vVal, rdna4.VReg(vVal), vT6)
		a.VPermLaneX16B32(vT6, vVal, rdna4.SImm(0), rdna4.SImm(0))
		a.VAddF32(vVal, rdna4.VReg(vVal), vT6)
	}

	for c := range uint32(4) {
		pfx := fmt.Sprintf("c%d_", c)

		// Step 1: Load R[c] into vH[0..15]
		a.SCmpEqU32(sUseQ16In, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "r_f32")
		a.SClause(3)
		a.GlobalLoadB32(vT0, vScOff0, sRQ16ScLo, 0)
		a.GlobalLoadB32(vT1, vScOff1, sRQ16ScLo, 0)
		a.GlobalLoadB128Ex(vW+0, vOff16_0, sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vW+4, vOff16_1, sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SWaitLoadCnt(0)
		for wi := range uint32(4) {
			a.VBfeI32(vH+wi*2+0, rdna4.VReg(vW+wi), rdna4.SImm(0), rdna4.SImm(16))
			a.VBfeI32(vH+wi*2+1, rdna4.VReg(vW+wi), rdna4.SImm(16), rdna4.SImm(16))
			a.VCvtF32I32(vH+wi*2+0, rdna4.VReg(vH+wi*2+0))
			a.VCvtF32I32(vH+wi*2+1, rdna4.VReg(vH+wi*2+1))
			a.VMulF32(vH+wi*2+0, rdna4.VReg(vH+wi*2+0), vT0)
			a.VMulF32(vH+wi*2+1, rdna4.VReg(vH+wi*2+1), vT0)

			a.VBfeI32(vH+8+wi*2+0, rdna4.VReg(vW+4+wi), rdna4.SImm(0), rdna4.SImm(16))
			a.VBfeI32(vH+8+wi*2+1, rdna4.VReg(vW+4+wi), rdna4.SImm(16), rdna4.SImm(16))
			a.VCvtF32I32(vH+8+wi*2+0, rdna4.VReg(vH+8+wi*2+0))
			a.VCvtF32I32(vH+8+wi*2+1, rdna4.VReg(vH+8+wi*2+1))
			a.VMulF32(vH+8+wi*2+0, rdna4.VReg(vH+8+wi*2+0), vT1)
			a.VMulF32(vH+8+wi*2+1, rdna4.VReg(vH+8+wi*2+1), vT1)
		}
		a.SBranch(pfx + "r_loaded")

		a.Label(pfx + "r_f32")
		a.SClause(3)
		a.GlobalLoadB128(vH+0, vOff32_0, sRFullLo, 0)
		a.GlobalLoadB128(vH+4, vOff32_0, sRFullLo, 16)
		a.GlobalLoadB128(vH+8, vOff32_1, sRFullLo, 0)
		a.GlobalLoadB128(vH+12, vOff32_1, sRFullLo, 16)
		a.SWaitLoadCnt(0)

		a.Label(pfx + "r_loaded")

		// Step 1b: gain = 2.0 * sigmoid(0.25 * rawInj[c]); vH += gain * vP
		a.VMovB32(vT0, sRawInj0+c)
		a.VMulF32(vT0, sFQuarter, vT0)
		a.VMulF32(vT0, sFNegLog2E, vT0)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VMulF32(vT1, sF2, vT1)
		a.VReadLaneB32(sGain, vT1, rdna4.SImm(0))
		for j := range uint32(16) {
			a.VFmacF32(vH+j, sGain, vP+j)
		}

		// Step 2: Optional in-register ESP steering
		a.SCmpEqU32(sEspOn, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "no_esp")
		a.SClause(3)
		a.GlobalLoadB128(vW+0, vOff32_0, sESPLo, 0)
		a.GlobalLoadB128(vW+4, vOff32_0, sESPLo, 16)
		a.GlobalLoadB128(vW+8, vOff32_1, sESPLo, 0)
		a.GlobalLoadB128(vW+12, vOff32_1, sESPLo, 16)
		a.SWaitLoadCnt(0)
		a.VMulF32(vT0, rdna4.VReg(vH+0), vW+0)
		for j := uint32(1); j < 16; j++ {
			a.VFmacF32(vT0, rdna4.VReg(vH+j), vW+j)
		}
		emitWaveSumToLane0(vT0)
		a.SAndSaveExecB32(sSaveExec, sLane0Mask)
		a.DSStoreB32(vSubOff, vT0, 0)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()
		a.VMovB32(vT7, rdna4.SImm(0))
		a.SClause(4)
		a.DSLoadB32(vT0, vT7, 0)
		a.DSLoadB32(vT1, vT7, 4)
		a.DSLoadB32(vT2, vT7, 8)
		a.DSLoadB32(vT3, vT7, 12)
		a.DSLoadB32(vT4, vT7, 16)
		a.SWaitDSCnt(0)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT3)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT4)
		a.SBarrier()
		a.SMovB32Lit(sTmp0, 0x80000000)
		a.SCmpEqU32(sEspAdd, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "esp_proj")
		a.SXorB32(sProj, sESPScale, sTmp0)
		a.SBranch(pfx + "esp_apply")
		a.Label(pfx + "esp_proj")
		a.VMulF32(vT0, sESPScale, vT0)
		a.VReadLaneB32(sProj, vT0, rdna4.SImm(0))
		a.Label(pfx + "esp_apply")
		a.SXorB32(sProj, sProj, sTmp0)
		for j := range uint32(16) {
			a.VFmacF32(vH+j, sProj, vW+j)
		}
		a.Label(pfx + "no_esp")

		// Step 3: Accumulate sumSqPart + writeback R (Q16 or F32)
		a.VMulF32(vT7, rdna4.VReg(vH+0), vH+0)
		for j := uint32(1); j < 16; j++ {
			a.VFmacF32(vT7, rdna4.VReg(vH+j), vH+j)
		}

		a.SCmpEqU32(sUseQ16Out, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "wb_f32")

		for it := range uint32(2) {
			hBase := vH + it*8
			scOffV := vScOff0 + it
			off16V := vOff16_0 + it
			pkBase := vW + it*4

			a.VAndB32Lit(vT0, 0x7FFFFFFF, hBase+0)
			for j := uint32(1); j < 8; j++ {
				a.VAndB32Lit(vT1, 0x7FFFFFFF, hBase+j)
				a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			}
			a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))

			a.VMulF32(vT1, sFInv15, vT0)
			a.SAndSaveExecB32(sSaveExec, sLeaderMask)
			a.GlobalStoreB32Ex(scOffV, vT1, sRQ16ScLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			a.VRcpF32(vT2, rdna4.VReg(vT0))
			a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
			a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
			a.VMulF32(vT4, sFMax15, vT2)
			a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT4), sFMax15, rdna4.NegSrc0)
			a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT4))
			a.VCmpLtF32(sFTiny, vT0)
			a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo)

			for wi := range uint32(4) {
				a.VMulF32(vT3, rdna4.VReg(hBase+wi*2+0), vT2)
				a.VRndneF32(vT3, rdna4.VReg(vT3))
				a.VMaxNumF32(vT3, sFMin15, vT3)
				a.VMinNumF32(vT3, sFMax15, vT3)
				a.VCvtI32F32(vT3, rdna4.VReg(vT3))
				a.VAndB32Lit(vT3, 0xFFFF, vT3)

				a.VMulF32(vT4, rdna4.VReg(hBase+wi*2+1), vT2)
				a.VRndneF32(vT4, rdna4.VReg(vT4))
				a.VMaxNumF32(vT4, sFMin15, vT4)
				a.VMinNumF32(vT4, sFMax15, vT4)
				a.VCvtI32F32(vT4, rdna4.VReg(vT4))
				a.VLshlAddU32(pkBase+wi, rdna4.VReg(vT4), rdna4.SImm(16), rdna4.VReg(vT3))
			}
			a.GlobalStoreB128Ex(off16V, pkBase, sRQ16Lo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		}
		a.SBranch(pfx + "skip_wb")

		a.Label(pfx + "wb_f32")
		a.SClause(3)
		a.GlobalStoreB128(vOff32_0, vH+0, sRFullLo, 0)
		a.GlobalStoreB128(vOff32_0, vH+4, sRFullLo, 16)
		a.GlobalStoreB128(vOff32_1, vH+8, sRFullLo, 0)
		a.GlobalStoreB128(vOff32_1, vH+12, sRFullLo, 16)

		a.Label(pfx + "skip_wb")

		// Step 4: Optional RMSNorm -> XNOut (overlap NormW load with 5-wave SBarrier!)
		a.SCmpEqU32(sDoNorm, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "skip_norm")

		a.SClause(3)
		a.GlobalLoadB128(vW+0, vOff32_0, sNormWLo, 0)
		a.GlobalLoadB128(vW+4, vOff32_0, sNormWLo, 16)
		a.GlobalLoadB128(vW+8, vOff32_1, sNormWLo, 0)
		a.GlobalLoadB128(vW+12, vOff32_1, sNormWLo, 16)

		emitWaveSumToLane0(vT7)
		a.SAndSaveExecB32(sSaveExec, sLane0Mask)
		a.DSStoreB32(vSubOff, vT7, uint16(c*20))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.VMovB32(vT6, rdna4.SImm(0))
		a.SClause(4)
		a.DSLoadB32(vT0, vT6, uint16(c*20+0))
		a.DSLoadB32(vT1, vT6, uint16(c*20+4))
		a.DSLoadB32(vT2, vT6, uint16(c*20+8))
		a.DSLoadB32(vT3, vT6, uint16(c*20+12))
		a.DSLoadB32(vT4, vT6, uint16(c*20+16))
		a.SWaitDSCnt(0)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT3)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT4)
		a.VMulF32(vT0, sFInv2560, vT0)
		a.VAddF32(vT0, sFEps, vT0)
		a.VSqrtF32(vT0, rdna4.VReg(vT0))
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VReadLaneB32(sInvRMS, vT1, rdna4.SImm(0))

		a.SWaitLoadCnt(0)
		for j := range uint32(16) {
			a.VMulF32(vH+j, sInvRMS, vH+j)
			a.VMulF32(vH+j, rdna4.VReg(vH+j), vW+j)
		}

		a.SCmpEqU32(sXNOutF16, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "xn_f32")

		for wi := range uint32(8) {
			a.VCvtF16F32E64(vT0, rdna4.VReg(vH+wi*2+0))
			a.VCvtF16F32E64(vT1, rdna4.VReg(vH+wi*2+1))
			a.VPackB32F16(vW+wi, rdna4.VReg(vT0), rdna4.VReg(vT1))
		}
		a.SClause(1)
		a.GlobalStoreB128Ex(vOff16_0, vW+0, sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.GlobalStoreB128Ex(vOff16_1, vW+4, sXNLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.SBranch(pfx + "skip_norm")

		a.Label(pfx + "xn_f32")
		a.SClause(3)
		a.GlobalStoreB128(vOff32_0, vH+0, sXNLo, 0)
		a.GlobalStoreB128(vOff32_0, vH+4, sXNLo, 16)
		a.GlobalStoreB128(vOff32_1, vH+8, sXNLo, 0)
		a.GlobalStoreB128(vOff32_1, vH+12, sXNLo, 16)

		a.Label(pfx + "skip_norm")

		if c < 3 {
			a.SAddCoU32Lit(sRFullLo, sRFullLo, 2560*4)
			a.SAddCoCiU32(sRFullHi, sRFullHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sRQ16Lo, sRQ16Lo, 2560*2)
			a.SAddCoCiU32(sRQ16Hi, sRQ16Hi, rdna4.SImm(0))
			a.SAddCoU32Lit(sRQ16ScLo, sRQ16ScLo, 80*4)
			a.SAddCoCiU32(sRQ16ScHi, sRQ16ScHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sNormWLo, sNormWLo, 2560*4)
			a.SAddCoCiU32(sNormWHi, sNormWHi, rdna4.SImm(0))

			a.SCmpEqU32(sXNOutF16, rdna4.SImm(0))
			a.SCBranchSCC1(pfx + "adv_xn_f32")
			a.SAddCoU32Lit(sXNLo, sXNLo, 2560*2)
			a.SAddCoCiU32(sXNHi, sXNHi, rdna4.SImm(0))
			a.SBranch(pfx + "adv_done")
			a.Label(pfx + "adv_xn_f32")
			a.SAddCoU32Lit(sXNLo, sXNLo, 2560*4)
			a.SAddCoCiU32(sXNHi, sXNHi, rdna4.SImm(0))
			a.Label(pfx + "adv_done")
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
		LDSBytes:    ldsBytes,
		KernargSize: 128,
		MaxWGSize:   localX,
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
