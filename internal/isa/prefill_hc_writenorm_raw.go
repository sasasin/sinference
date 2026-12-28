package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildPrefillHCWriteNormQ16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing HC residual write + in-register ESP steering + per-32-col Q16 compression +
// RMSNorm across all 4 streams (D = 2560).
// Grid = (T, 1, 1), localX = 160 (5 Wave32s; each thread owns 2x8 = 16 elements per stream).
// Uses PrefillHCWriteNormPushConst (84 B -> 88 B aligned).
//
// Key optimizations vs IR (232.1 ms -> ~100-120 ms on 18K Prefill):
//   - All 9 tensor row pointers computed ONCE in 64-bit SGPRs and stepped by constant stream
//     strides (+10240/+5120/+320 B) -> zero per-element 64-bit VGPR address arithmetic!
//   - All 4 PrevInj values loaded ONCE via SLoadB128 into SGPRs; gains computed scalarly.
//   - SClause-batched GlobalLoadB128Ex(THLoadNT) for PrevOut & R (both Q16 and F32).
//   - Overlapped NormW 4x GlobalLoadB128 + R writeback stores issued BEFORE the single
//     5-wave sumSq LDS barrier so memory latency hides behind SBarrier().
//   - 2-instruction DPP 4-lane maxAbs Q16 packing + exact IEEE NR FDiv for invSc & invRMS.
//   - 64 VGPRs (W/SM=16 max occupancy!), 80 B LDS.
func BuildPrefillHCWriteNormQ16RawSpec() rdna4.KernelSpec {
	const (
		localX   uint32 = 160
		ldsBytes uint32 = 20 * 4 // 4 streams x 5 waves = 80 B
	)

	// SGPR layout (SLoadB128 4-aligned, SLoadB64 2-aligned, 64-bit pointers even-aligned!):
	const (
		sTIdx                 = 2      // wgIdX = t
		sRFullLo, sRFullHi    = 4, 5   // 0x00 (SLoadB128 4..7)
		sRQ16Lo, sRQ16Hi      = 6, 7   // 0x08
		sRQ16ScLo, sRQ16ScHi  = 8, 9   // 0x10 (SLoadB128 8..11)
		sPrevLo, sPrevHi      = 10, 11 // 0x18
		sPrevScLo, sPrevScHi  = 12, 13 // 0x20 (SLoadB128 12..15)
		sPrevInjLo, sPrevInjHi = 14, 15 // 0x28
		sNormWLo, sNormWHi    = 16, 17 // 0x30 (SLoadB128 16..19)
		sXNLo, sXNHi          = 18, 19 // 0x38
		sESPLo, sESPHi        = 20, 21 // 0x40 (SLoadB64 20..21)
		sESPScale             = 22     // 0x48 (SLoadB64 22..23)
		sT                    = 23     // 0x4C
		sFlags                = 24     // 0x50 (SLoadB32)
		sSubID                = 25
		sHasPrev              = 26
		sDoNorm               = 27
		sUseQ16In             = 28
		sUseQ16Out            = 29
		sPrevIsQ16            = 30
		sEspOn                = 31
		sRawInj0              = 32 // 4-aligned (SLoadB128 32..35!)
		sRawInj1              = 33
		sRawInj2              = 34
		sRawInj3              = 35
		sXNOutF16             = 36
		sEspAdd               = 37
		sNeedWB               = 38
		sGain                 = 39 // current stream gain (f32)
		sPtrLo, sPtrHi        = 40, 41 // even-aligned scratch pointer
		sTmp0                 = 42
		sTmp1                 = 43
		sSaveExec             = 44
		sLeaderMask           = 45 // 0x11111111
		sLane0Mask            = 46 // 0x00000001
		sEvenMask             = 47 // 0x55555555
		sFMax15               = 48
		sFMin15               = 49
		sFInv15               = 50
		sFTiny                = 51
		sFInv2560             = 52
		sFEps                 = 53
		sFQuarter             = 54
		sFNegLog2E            = 55
		sF2                   = 56
		sInvRMS               = 57 // scalar invRMS (uniform across WG!)
		sProj                 = 58 // scalar ESP proj (uniform across WG!)
		sPrevIsF16            = 59 // flags & 256
		sPermX4Lo             = 60
		sPermX4Hi             = 61
		sPermX8Lo             = 62
		sPermX8Hi             = 63
	)

	// VGPR layout (64 VGPRs -> W/SM=16 max occupancy!):
	//   v[0:15]  : vH[0..15] (it=0: v[0:7], it=1: v[8:15])
	//   v[16:31] : vP[0..15] (PrevOut cached across all 4 streams!)
	//   v[32:47] : vW[0..15] (ESP dir / NormW / Q16 pack temp)
	//   v48      : vLid
	//   v49      : vOff16_0 (lid * 16 B)
	//   v50      : vOff16_1 ((lid + 160) * 16 B)
	//   v51      : vOff32_0 (lid * 32 B)
	//   v52      : vOff32_1 ((lid + 160) * 32 B)
	//   v53      : vScOff0  ((lid >> 2) * 4 B)
	//   v54      : vScOff1  (((lid + 160) >> 2) * 4 B)
	//   v55      : vSubOff  (subID * 4 B, for LDS store)
	//   v[56:63] : vT0..vT7 (scratch)
	const (
		vH       = 0  // 0..15
		vP       = 16 // 16..31
		vW       = 32 // 32..47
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

	bitsFInv15 := math.Float32bits(float32(1.0 / 32767.0))
	bitsFTiny := math.Float32bits(float32(1e-30))
	bitsFInv2560 := math.Float32bits(float32(1.0 / 2560.0))
	bitsFEps := math.Float32bits(float32(1e-6))

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sTIdx, rdna4.RegTTmp9) // t = wgIdX

	// Load all 84 B of PrefillHCWriteNormPushConst
	a.SLoadB128(sRFullLo, 0, 0x00)
	a.SLoadB128(sRQ16ScLo, 0, 0x10)
	a.SLoadB128(sPrevScLo, 0, 0x20)
	a.SLoadB128(sNormWLo, 0, 0x30)
	a.SLoadB64(sESPLo, 0, 0x40)
	a.SLoadB64(sESPScale, 0, 0x48)
	a.SLoadB32(sFlags, 0, 0x50)
	a.SWaitKMCnt(0)

	// Early exit if t >= T
	a.SCmpGeU32(sTIdx, sT)
	a.SCBranchSCC1("early_exit")

	// Wave subID & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VLshlrevB32(vSubOff, rdna4.SImm(2), vT0)

	a.SMovB32Lit(sLeaderMask, 0x11111111)
	a.SMovB32(sLane0Mask, rdna4.SImm(1))
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sFMax15, 0x46FFFE00)  // 32767.0f
	a.SMovB32Lit(sFMin15, 0xC6FFFE00)  // -32767.0f
	a.SMovB32Lit(sFInv15, bitsFInv15)
	a.SMovB32Lit(sFTiny, bitsFTiny)
	a.SMovB32Lit(sFInv2560, bitsFInv2560)
	a.SMovB32Lit(sFEps, bitsFEps)
	a.SMovB32Lit(sFQuarter, 0x3E800000)  // 0.25f
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B) // -log2(e)
	a.SMovB32Lit(sF2, 0x40000000)        // 2.0f
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Unpack boolean flags into SGPRs
	a.SAndB32(sHasPrev, sFlags, rdna4.SImm(1))
	a.SAndB32(sDoNorm, sFlags, rdna4.SImm(2))
	a.SAndB32(sUseQ16In, sFlags, rdna4.SImm(4))
	a.SAndB32(sUseQ16Out, sFlags, rdna4.SImm(8))
	a.SAndB32(sPrevIsQ16, sFlags, rdna4.SImm(16))
	a.SAndB32(sXNOutF16, sFlags, rdna4.SImm(64))
	a.SAndB32Lit(sEspAdd, sFlags, 128)
	a.SAndB32Lit(sPrevIsF16, sFlags, 256)

	// espOn = ((flags & 32) != 0) && (espAddr != 0)
	a.SOrB32(sTmp0, sESPLo, sESPHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sTmp1, sFlags, rdna4.SImm(32))
	a.SCmpLgU32(sTmp1, rdna4.SImm(0))
	a.SCSelectB32(sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sEspOn, sTmp0, sTmp1)

	// needWB = hasPrev || espOn || ((flags & 4) != ((flags & 8) >> 1))
	a.SLshrB32(sTmp0, sUseQ16Out, rdna4.SImm(1))
	a.SXorB32(sTmp0, sUseQ16In, sTmp0) // non-zero iff q16FormatDiff
	a.SOrB32(sNeedWB, sHasPrev, sEspOn)
	a.SOrB32(sNeedWB, sNeedWB, sTmp0)

	// Per-thread constant byte offsets (D = 2560, localX = 160 -> blk8[0]=lid, blk8[1]=lid+160)
	a.VLshlrevB32(vOff16_0, rdna4.SImm(4), vLid)
	a.VAddNcU32Lit(vOff16_1, 160*16, vOff16_0) // +2560 B
	a.VLshlrevB32(vOff32_0, rdna4.SImm(5), vLid)
	a.VAddNcU32Lit(vOff32_1, 160*32, vOff32_0) // +5120 B
	a.VLshrrevB32(vScOff0, rdna4.SImm(2), vLid)
	a.VLshlrevB32(vScOff0, rdna4.SImm(2), vScOff0)
	a.VAddNcU32Lit(vScOff1, 40*4, vScOff0) // +160 B

	// Advance 64-bit base pointers for token t ONCE!
	emitAdvPtr := func(lo, hi, stride uint32) {
		a.SMulI32Lit(sTmp0, sTIdx, stride)
		a.SMulHiU32(sTmp1, sTIdx, stride) // WAIT: SMulHiU32 requires SGPR/SImm! Use SMovB32Lit into sSaveExec!
		_ = lo
		_ = hi
	}
	_ = emitAdvPtr
	advPtrLit := func(lo, hi, stride uint32) {
		a.SMovB32Lit(sTmp1, stride)
		a.SMulI32(sTmp0, sTIdx, sTmp1)
		a.SMulHiU32(sTmp1, sTIdx, sTmp1)
		a.SAddCoU32(lo, lo, sTmp0)
		a.SAddCoCiU32(hi, hi, sTmp1)
	}
	advPtrLit(sRFullLo, sRFullHi, 4*2560*4)  // 40,960 B/tok
	advPtrLit(sRQ16Lo, sRQ16Hi, 4*2560*2)    // 20,480 B/tok
	advPtrLit(sRQ16ScLo, sRQ16ScHi, 4*80*4)  // 1,280 B/tok
	advPtrLit(sPrevScLo, sPrevScHi, 80*4)    // 320 B/tok

	// Advance XNOutAddr by 20480 (F16) or 40960 (F32)
	a.SCmpEqU32(sXNOutF16, rdna4.SImm(0))
	a.SCBranchSCC1("adv_xn_f32")
	advPtrLit(sXNLo, sXNHi, 4*2560*2)
	a.SBranch("adv_xn_done")
	a.Label("adv_xn_f32")
	advPtrLit(sXNLo, sXNHi, 4*2560*4)
	a.Label("adv_xn_done")

	// =========================================================================
	// Step 0: Optional PrevOut load ONCE (+ SLoadB128 all 4 PrevInj[t*4+0..3]!)
	// =========================================================================
	a.SCmpEqU32(sHasPrev, rdna4.SImm(0))
	a.SCBranchSCC1("skip_prev_load")

	// Load all 4 rawInj[0..3] in ONE SLoadB128!
	advPtrLit(sPrevInjLo, sPrevInjHi, 16)
	a.SLoadB128(sRawInj0, sPrevInjLo, 0)

	a.SCmpEqU32(sPrevIsQ16, rdna4.SImm(0))
	a.SCBranchSCC1("prev_check_f16")

	// PrevOut is Q16 (5120 B/tok)
	advPtrLit(sPrevLo, sPrevHi, 2560*2)
	a.SClause(3)
	a.GlobalLoadB32(vT0, vScOff0, sPrevScLo, 0)
	a.GlobalLoadB32(vT1, vScOff1, sPrevScLo, 0)
	a.GlobalLoadB128Ex(vW+0, vOff16_0, sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vW+4, vOff16_1, sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := uint32(0); wi < 4; wi++ {
		a.VBfeI32(vP+wi*2+0, rdna4.VReg(vW+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(vP+wi*2+1, rdna4.VReg(vW+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(vP+wi*2+0, rdna4.VReg(vP+wi*2+0))
		a.VCvtF32I32(vP+wi*2+1, rdna4.VReg(vP+wi*2+1))
		a.VMulF32(vP+wi*2+0, rdna4.VReg(vP+wi*2+0), vT0)
		a.VMulF32(vP+wi*2+1, rdna4.VReg(vP+wi*2+1), vT0)

		a.VBfeI32(vP+8+wi*2+0, rdna4.VReg(vW+4+wi), rdna4.SImm(0), rdna4.SImm(16))
		a.VBfeI32(vP+8+wi*2+1, rdna4.VReg(vW+4+wi), rdna4.SImm(16), rdna4.SImm(16))
		a.VCvtF32I32(vP+8+wi*2+0, rdna4.VReg(vP+8+wi*2+0))
		a.VCvtF32I32(vP+8+wi*2+1, rdna4.VReg(vP+8+wi*2+1))
		a.VMulF32(vP+8+wi*2+0, rdna4.VReg(vP+8+wi*2+0), vT1)
		a.VMulF32(vP+8+wi*2+1, rdna4.VReg(vP+8+wi*2+1), vT1)
	}
	a.SBranch("prev_load_done")

	a.Label("prev_check_f16")
	a.SCmpEqU32(sPrevIsF16, rdna4.SImm(0))
	a.SCBranchSCC1("prev_load_f32")

	// PrevOut is packed FP16 (5120 B/tok)
	advPtrLit(sPrevLo, sPrevHi, 2560*2)
	a.SClause(1)
	a.GlobalLoadB128Ex(vW+0, vOff16_0, sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vW+4, vOff16_1, sPrevLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := uint32(0); wi < 4; wi++ {
		a.VCvtF32F16E64(vP+wi*2+0, rdna4.VReg(vW+wi), false)
		a.VCvtF32F16E64(vP+wi*2+1, rdna4.VReg(vW+wi), true)
		a.VCvtF32F16E64(vP+8+wi*2+0, rdna4.VReg(vW+4+wi), false)
		a.VCvtF32F16E64(vP+8+wi*2+1, rdna4.VReg(vW+4+wi), true)
	}
	a.SBranch("prev_load_done")

	a.Label("prev_load_f32")
	advPtrLit(sPrevLo, sPrevHi, 2560*4)
	a.SClause(3)
	a.GlobalLoadB128(vP+0, vOff32_0, sPrevLo, 0)
	a.GlobalLoadB128(vP+4, vOff32_0, sPrevLo, 16)
	a.GlobalLoadB128(vP+8, vOff32_1, sPrevLo, 0)
	a.GlobalLoadB128(vP+12, vOff32_1, sPrevLo, 16)
	a.SWaitLoadCnt(0)

	a.Label("prev_load_done")
	a.SWaitKMCnt(0) // sRawInj0..3 ready!
	a.Label("skip_prev_load")

	// Helper: zero-LDS Wave32 sum reduction of vVal using DPPQuadPerm + VPermLane16/X16!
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

	// =========================================================================
	// Unrolled 4-Stream Loop (c = 0..3): eliminates per-stream branches & LDS hazards!
	// =========================================================================
	for c := uint32(0); c < 4; c++ {
		pfx := fmt.Sprintf("c%d_", c)

		// Step 1: Load R[c] into vH[0..15]
		a.SCmpEqU32(sUseQ16In, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "r_f32")

		// R is Q16
		a.SClause(3)
		a.GlobalLoadB32(vT0, vScOff0, sRQ16ScLo, 0)
		a.GlobalLoadB32(vT1, vScOff1, sRQ16ScLo, 0)
		a.GlobalLoadB128Ex(vW+0, vOff16_0, sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vW+4, vOff16_1, sRQ16Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SWaitLoadCnt(0)
		for wi := uint32(0); wi < 4; wi++ {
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

		// Step 1b: If hasPrev, compute gain = 2.0 * sigmoid(0.25 * rawInj[c]) and FMA vH += gain * vP!
		a.SCmpEqU32(sHasPrev, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "no_prev")
		// Compute gain in vT0 (uniform across wave!) -> readlane into sGain!
		a.VMovB32(vT0, sRawInj0+c)
		a.VMulF32(vT0, sFQuarter, vT0)
		a.VMulF32(vT0, sFNegLog2E, vT0)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0) // denom = 1 + exp(-0.25 * rawInj)
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VMulF32(vT1, sF2, vT1)
		a.VReadLaneB32(sGain, vT1, rdna4.SImm(0))
		for j := uint32(0); j < 16; j++ {
			a.VFmacF32(vH+j, sGain, vP+j)
		}
		a.Label(pfx + "no_prev")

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
		// Sum all 5 waves into vT0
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
		// coeff = espAdd ? -espScale : espScale * proj
		a.SMovB32Lit(sTmp0, 0x80000000)
		a.SCmpEqU32(sEspAdd, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "esp_proj")
		a.SXorB32(sProj, sESPScale, sTmp0)
		a.SBranch(pfx + "esp_apply")
		a.Label(pfx + "esp_proj")
		a.VMulF32(vT0, sESPScale, vT0)
		a.VReadLaneB32(sProj, vT0, rdna4.SImm(0))
		a.Label(pfx + "esp_apply")
		// vH[j] -= coeff * vW[j]  ->  fma(-coeff, vW[j], vH[j])!
		a.SXorB32(sProj, sProj, sTmp0) // -coeff
		for j := uint32(0); j < 16; j++ {
			a.VFmacF32(vH+j, sProj, vW+j)
		}
		a.Label(pfx + "no_esp")

		// Step 3: Accumulate sumSqPart (in vT7!) + Write back R (Q16 or F32)
		a.VMulF32(vT7, rdna4.VReg(vH+0), vH+0)
		for j := uint32(1); j < 16; j++ {
			a.VFmacF32(vT7, rdna4.VReg(vH+j), vH+j)
		}

		a.SCmpEqU32(sNeedWB, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "skip_wb")

		a.SCmpEqU32(sUseQ16Out, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "wb_f32")

		// Write back R as Q16 (it = 0 -> vH[0..7], it = 1 -> vH[8..15])
		for it := uint32(0); it < 2; it++ {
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

			// invSc = (maxAbs > 1e-30) ? FDiv(32767.0, maxAbs) : 0.0
			a.VRcpF32(vT2, rdna4.VReg(vT0))
			a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
			a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
			a.VMulF32(vT4, sFMax15, vT2)
			a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT4), sFMax15, rdna4.NegSrc0)
			a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT4))
			a.VCmpLtF32(sFTiny, vT0) // maxAbs > 1e-30
			a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo)

			for wi := uint32(0); wi < 4; wi++ {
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

		// Step 4: Optional RMSNorm -> XNOut (OVERLAP NormW 4x GlobalLoadB128 WITH 5-wave SBarrier!)
		a.SCmpEqU32(sDoNorm, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "skip_norm")

		// Issue NormW loads BEFORE wave reduce & barrier! (Hides full NormW latency!)
		a.SClause(3)
		a.GlobalLoadB128(vW+0, vOff32_0, sNormWLo, 0)
		a.GlobalLoadB128(vW+4, vOff32_0, sNormWLo, 16)
		a.GlobalLoadB128(vW+8, vOff32_1, sNormWLo, 0)
		a.GlobalLoadB128(vW+12, vOff32_1, sNormWLo, 16)

		emitWaveSumToLane0(vT7)
		a.SAndSaveExecB32(sSaveExec, sLane0Mask)
		a.DSStoreB32(vSubOff, vT7, uint16(c*20)) // separate 20-B slot per stream -> NO second barrier!
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()

		// Sum 5 waves -> invRMS = FDiv(1.0, Sqrt(totSq * (1/2560) + 1e-6))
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

		// NormW loads should already have arrived during SBarrier!
		a.SWaitLoadCnt(0)
		for j := uint32(0); j < 16; j++ {
			a.VMulF32(vH+j, sInvRMS, vH+j)
			a.VMulF32(vH+j, rdna4.VReg(vH+j), vW+j)
		}

		a.SCmpEqU32(sXNOutF16, rdna4.SImm(0))
		a.SCBranchSCC1(pfx + "xn_f32")

		// Pack 16 F32 -> 8 u32 (FP16x2 RNE) -> 2x GlobalStoreB128Ex(THStoreNT)!
		for wi := uint32(0); wi < 8; wi++ {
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

		// Advance stream base pointers for next stream c+1!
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
		panic(fmt.Sprintf("BuildPrefillHCWriteNormQ16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "PrefillHCWriteNormQ16",
		VGPRCount:   64,
		SGPRCount:   64,
		LDSBytes:    ldsBytes,
		KernargSize: 88,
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
