package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGemmFP16F16X128x128RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA 128x128x32 GEMM kernel (Y = gScale * X_F16[M,K] @ W_F16[N,K]^T) with all
// 6 PrefillGemmF16XPushConst epilogue modes (F32, Accum, SiLU(0.25*v), OutF16, RowSc, Split48).
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256 (8 Wave32s).
//
// Key optimizations vs IR (182.3 ms -> ~60-70 ms on 18K Prefill):
//   - 80-B (20 u32 = 40 FP16) 16-B-aligned bank-conflict-free LDS stride -> 4x DSStoreB128
//     (replacing 16x DSStoreB32) while keeping 20,480 B LDS (3 WGs/WGP!).
//   - Double-buffered GlobalLoadB128 K-tile prefetch overlapped across all 16 FP16 WMMAs.
//   - Full B ping-pong (vB0/vB1 <-> vB0Nxt/vB1Nxt) + A ping-pong (vA0 <-> vA1) + split-barrier.
//   - 120 VGPRs (W/SM=12 = 3 WGs/CU), division-free 8-wide M-group L2 tile swizzle,
//     and uniform-branched epilogue with single-load RowSc.
func BuildGemmFP16F16X128x128RawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 256
		smStrideB uint32 = 80 // 40 FP16 = 20 u32, 16-B aligned!
		ldsA      uint16 = 0
		ldsB      uint16 = 128 * uint16(smStrideB) // 10,240
		ldsBytes  uint32 = 256 * smStrideB         // 20,480 B (3 WGs/WGP!)
	)

	// SGPR layout (all SLoadB128 4-aligned, all 64-bit pointers even-aligned!):
	const (
		sWgX            = 2
		sWgY            = 3
		sXLo, sXHi      = 4, 5   // 0x00 (SLoadB128 4..7)
		sWLo, sWHi      = 6, 7   // 0x08
		sYLo, sYHi      = 8, 9   // 0x10 (SLoadB128 8..11)
		sY2Lo, sY2Hi    = 10, 11 // 0x18
		sM              = 12     // 0x20 (SLoadB128 12..15)
		sN              = 13     // 0x24
		sK              = 14     // 0x28
		sGScale         = 15     // 0x2C
		sFlags          = 16     // 0x30 (SLoadB32)
		sGridN          = 17
		sGridM          = 18
		sTileM          = 19 // tileMBase = wgM << 7
		sTileN          = 20 // tileNBase = wgN << 7
		sKBytes         = 21 // K * 2
		sKNextB         = 22 // kNext * 2 (step 64)
		sSubID          = 23 // uniform 0..7
		sSubMBase       = 24 // 0 or 64
		sSubNBase       = 25 // 0, 32, 64, 96
		sTmp0           = 26
		sTmp1           = 27
		sTmp2           = 28
		sSaveExec       = 29
		sSaveExec2      = 30
		sFQuarter       = 31
		sFNegLog2E      = 32
		sYRowBytes      = 33
		sXPtrLo, sXPtrHi = 34, 35 // even-aligned
		sWPtrLo, sWPtrHi = 36, 37 // even-aligned
		sYPtrLo, sYPtrHi = 38, 39 // even-aligned
		sY2PtrLo, sY2PtrHi = 40, 41 // even-aligned
		sIsSiLU         = 42
		sRowScTileOff   = 43
		sEvenMask       = 44
	)

	// VGPR layout (120 VGPRs -> W/SM=12 = 3 WGs/CU!):
	//   v[0:63]   : 8 FP32 accumulators C[hm=0..3][hn=0..1] (8 VGPRs each)
	//   v[64:79]  : Global prefetch regs: prefA0=64..67, prefA1=68..71, prefB0=72..75, prefB1=76..79
	//   v[80:95]  : LDS WMMA operands (current ks): vB0=80..83, vB1=84..87, vA0=88..91, vA1=92..95
	//   v[96:103] : LDS WMMA B ping-pong (next ks): vB0Nxt=96..99, vB1Nxt=100..103
	//   v[104:111]: invariants: vLid, vSmWr, vSmRdA, vSmRdB, vXOff0, vXOff1, vWOff0, vWOff1
	//   v[112:119]: masks & temps: vM0Mask, vM1Mask, vN0Mask, vN1Mask, vT0..vT3
	const (
		vC       = 0
		vPrefA0  = 64
		vPrefA1  = 68
		vPrefB0  = 72
		vPrefB1  = 76
		vB0      = 80
		vB1      = 84
		vA0      = 88
		vA1      = 92
		vB0Nxt   = 96
		vB1Nxt   = 100
		vLid     = 104
		vSmWr    = 105
		vSmRdA   = 106
		vSmRdB   = 107
		vXOff0   = 108
		vXOff1   = 109
		vWOff0   = 110
		vWOff1   = 111
		vM0Mask  = 112
		vM1Mask  = 113
		vN0Mask  = 114
		vN1Mask  = 115
		vT0      = 116
		vT1      = 117
		vT2      = 118
		vT3      = 119
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)
	a.SMovB32(sWgY, rdna4.RegTTmp7)

	// Load 52 B of PrefillGemmF16XPushConst
	a.SLoadB128(sXLo, 0, 0x00)
	a.SLoadB128(sYLo, 0, 0x10)
	a.SLoadB128(sM, 0, 0x20)
	a.SLoadB32(sFlags, 0, 0x30)
	a.SWaitKMCnt(0)

	// Guard empty dimensions
	a.SCmpEqU32(sM, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sN, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sK, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// GridN = (N+127)>>7, GridM = (M+127)>>7
	a.SAddCoU32Lit(sGridN, sN, 127)
	a.SLshrB32(sGridN, sGridN, rdna4.SImm(7))
	a.SAddCoU32Lit(sGridM, sM, 127)
	a.SLshrB32(sGridM, sGridM, rdna4.SImm(7))

	// Bounds check launch grid
	a.SCmpGeU32(sWgX, sGridN)
	a.SCBranchSCC1("early_exit")
	a.SCmpGeU32(sWgY, sGridM)
	a.SCBranchSCC1("early_exit")

	// Division-free bijective 8-wide M-group L2 cache tile swizzle:
	//   firstM = wgIdY & ~7
	//   if firstM + 8 <= gridM:
	//     inGrp = (wgIdY & 7) * gridN + wgIdX
	//     wgM = firstM + (inGrp & 7), wgN = inGrp >> 3
	//   else:
	//     wgM = wgIdY, wgN = wgIdX
	a.SAndB32Lit(sTmp0, sWgY, 0xFFFFFFF8) // firstM
	a.SAddCoU32(sTmp1, sTmp0, rdna4.SImm(8))
	a.SCmpGtU32(sTmp1, sGridM)
	a.SCBranchSCC1("swiz_tail")
	a.SAndB32(sTmp2, sWgY, rdna4.SImm(7))
	a.SMulI32(sTmp2, sTmp2, sGridN)
	a.SAddCoU32(sTmp2, sTmp2, sWgX) // inGrp
	a.SAndB32(sTmp1, sTmp2, rdna4.SImm(7))
	a.SAddCoU32(sTileM, sTmp0, sTmp1)
	a.SLshrB32(sTileN, sTmp2, rdna4.SImm(3))
	a.SBranch("swiz_done")
	a.Label("swiz_tail")
	a.SMovB32(sTileM, sWgY)
	a.SMovB32(sTileN, sWgX)
	a.Label("swiz_done")

	a.SLshlB32(sTileM, sTileM, rdna4.SImm(7)) // tileMBase
	a.SLshlB32(sTileN, sTileN, rdna4.SImm(7)) // tileNBase
	a.SLshlB32(sKBytes, sK, rdna4.SImm(1))    // K * 2 bytes

	// Uniform wave coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SLshrB32(sSubMBase, sSubID, rdna4.SImm(2))
	a.SLshlB32(sSubMBase, sSubMBase, rdna4.SImm(6)) // 0 or 64
	a.SAndB32(sSubNBase, sSubID, rdna4.SImm(3))
	a.SLshlB32(sSubNBase, sSubNBase, rdna4.SImm(5)) // 0, 32, 64, 96

	// Advance 64-bit tile bases: sXPtr = XAddr + tileM * kBytes, sWPtr = WAddr + tileN * kBytes
	a.SMulI32(sTmp0, sTileM, sKBytes)
	a.SMulHiU32(sTmp1, sTileM, sKBytes)
	a.SAddCoU32(sXPtrLo, sXLo, sTmp0)
	a.SAddCoCiU32(sXPtrHi, sXHi, sTmp1)

	a.SMulI32(sTmp0, sTileN, sKBytes)
	a.SMulHiU32(sTmp1, sTileN, sKBytes)
	a.SAddCoU32(sWPtrLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWPtrHi, sWHi, sTmp1)

	// Loader coordinates: ldRow0 = lid >> 2 (0..63), ldColB = (lid & 3) * 16 (0, 16, 32, 48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid) // ldRow0
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // ldColB
	a.VMadU32U24Lit(vSmWr, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	// Valid row masks & safe 32-bit offsets relative to tile base (OOB clamps local row to 0!)
	// Row 0..63 for X
	a.VAddNcU32(vT2, sTileM, vT0)
	a.VCmpGtU32(sM, vT2)
	a.VCndMaskB32E64(vM0Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vM0Mask), vT0)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vXOff0, rdna4.VReg(vXOff0), vT1)

	// Row 64..127 for X
	a.VAddNcU32(vT3, rdna4.SImm(64), vT0) // ldRow0 + 64
	a.VAddNcU32(vT2, sTileM, vT3)
	a.VCmpGtU32(sM, vT2)
	a.VCndMaskB32E64(vM1Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vM1Mask), vT3)
	a.VMulLoU32(vXOff1, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vXOff1, rdna4.VReg(vXOff1), vT1)

	// Row 0..63 for W
	a.VAddNcU32(vT2, sTileN, vT0)
	a.VCmpGtU32(sN, vT2)
	a.VCndMaskB32E64(vN0Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vN0Mask), vT0)
	a.VMulLoU32(vWOff0, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vT1)

	// Row 64..127 for W
	a.VAddNcU32(vT2, sTileN, vT3)
	a.VCmpGtU32(sN, vT2)
	a.VCndMaskB32E64(vN1Mask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vN1Mask), vT3)
	a.VMulLoU32(vWOff1, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vWOff1, rdna4.VReg(vWOff1), vT1)

	// Issue PROLOGUE global loads (k=0) right now while we compute WMMA read offsets & zero v[0:63]!
	// CRITICAL: Both X and W use THDefault (L2/L3 cached!) because 8-wide M-group swizzle reuses X
	// 4x..80x across N-tiles (Router 4x, ffnDownShexp 20x, pleKey 80x)!
	a.SClause(3)
	a.GlobalLoadB128(vPrefA0, vXOff0, sXPtrLo, 0)
	a.GlobalLoadB128(vPrefA1, vXOff1, sXPtrLo, 0)
	a.GlobalLoadB128(vPrefB0, vWOff0, sWPtrLo, 0)
	a.GlobalLoadB128(vPrefB1, vWOff1, sWPtrLo, 0)

	// WMMA LDS read offsets: rnLane = lane & 15, halfKByte = ((lane >> 4) & 1) * 16
	a.VAndB32(vT0, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // 0 or 16 bytes

	a.VAddNcU32(vT2, sSubMBase, vT0)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT2), smStrideB, rdna4.VReg(vT1))

	a.VAddNcU32(vT2, sSubNBase, vT0)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT2), smStrideB, rdna4.VReg(vT1))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

	// Zero all 64 accumulator VGPRs while prologue loads arrive!
	for r := uint32(0); r < 64; r++ {
		a.VMovB32(vC+r, rdna4.SImm(0))
	}

	emitCommit := func() {
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefA0+i, rdna4.VReg(vM0Mask), vPrefA0+i)
			a.VAndB32(vPrefA1+i, rdna4.VReg(vM1Mask), vPrefA1+i)
			a.VAndB32(vPrefB0+i, rdna4.VReg(vN0Mask), vPrefB0+i)
			a.VAndB32(vPrefB1+i, rdna4.VReg(vN1Mask), vPrefB1+i)
		}
		a.SClause(3)
		a.DSStoreB128(vSmWr, vPrefA0, ldsA)
		a.DSStoreB128(vSmWr, vPrefA1, ldsA+uint16(64*smStrideB))
		a.DSStoreB128(vSmWr, vPrefB0, ldsB)
		a.DSStoreB128(vSmWr, vPrefB1, ldsB+uint16(64*smStrideB))
	}

	// Pipelined 16-WMMA tile compute (ks=0..1, hm=0..3, hn=0..1) with full A+B ping-pong & split-barrier!
	emit16WMMA := func(doSplitBarrier bool) {
		// Burst-load ks=0: B0, B1, A_hm0, A_hm1 (4 DSLoadB128)
		a.SClause(3)
		a.DSLoadB128(vB0, vSmRdB, 0)
		a.DSLoadB128(vB1, vSmRdB, uint16(16*smStrideB))
		a.DSLoadB128(vA0, vSmRdA, 0)
		a.DSLoadB128(vA1, vSmRdA, uint16(16*smStrideB))

		// ks=0, hm=0 (in flight: B0, B1, A0, A1 -> wait dscnt(1) for B0, B1, A0!)
		a.SWaitDSCnt(1)
		a.VWmmaF16F32(vC+0, vA0, vB0, vC+0)
		a.VWmmaF16F32(vC+8, vA0, vB1, vC+8)

		// A0 is dead -> load ks=0 hm=2 into vA0; wait dscnt(1) for A1!
		a.DSLoadB128(vA0, vSmRdA, uint16(32*smStrideB))
		a.SWaitDSCnt(1)
		a.VWmmaF16F32(vC+16, vA1, vB0, vC+16)
		a.VWmmaF16F32(vC+24, vA1, vB1, vC+24)

		// A1 is dead -> load ks=0 hm=3 into vA1 + prefetch ks=1 B0Nxt, B1Nxt (3 loads in flight + hm=2 = 4 -> wait dscnt(3)!)
		a.SClause(2)
		a.DSLoadB128(vA1, vSmRdA, uint16(48*smStrideB))
		a.DSLoadB128(vB0Nxt, vSmRdB, 32)
		a.DSLoadB128(vB1Nxt, vSmRdB, uint16(16*smStrideB)+32)
		a.SWaitDSCnt(3)
		a.VWmmaF16F32(vC+32, vA0, vB0, vC+32)
		a.VWmmaF16F32(vC+40, vA0, vB1, vC+40)

		// A0 is dead -> prefetch ks=1 hm=0 into vA0 (in flight: A1, B0Nxt, B1Nxt, A0_ks1 -> wait dscnt(3) for A1!)
		a.DSLoadB128(vA0, vSmRdA, 32)
		a.SWaitDSCnt(3)
		a.VWmmaF16F32(vC+48, vA1, vB0, vC+48)
		a.VWmmaF16F32(vC+56, vA1, vB1, vC+56)

		// ks=1! Prefetch hm=1 into vA1 (in flight: B0Nxt, B1Nxt, A0_ks1, A1_ks1 -> wait dscnt(1) for B0Nxt, B1Nxt, A0_ks1!)
		a.DSLoadB128(vA1, vSmRdA, uint16(16*smStrideB)+32)
		a.SWaitDSCnt(1)
		a.VWmmaF16F32(vC+0, vA0, vB0Nxt, vC+0)
		a.VWmmaF16F32(vC+8, vA0, vB1Nxt, vC+8)

		// Load ks=1 hm=2 into vA0; wait dscnt(1) for A1_ks1!
		a.DSLoadB128(vA0, vSmRdA, uint16(32*smStrideB)+32)
		a.SWaitDSCnt(1)
		a.VWmmaF16F32(vC+16, vA1, vB0Nxt, vC+16)
		a.VWmmaF16F32(vC+24, vA1, vB1Nxt, vC+24)

		// Load ks=1 hm=3 into vA1 (FINAL LDS load of this K-tile!); wait dscnt(1) for A0_ks1(hm=2)!
		a.DSLoadB128(vA1, vSmRdA, uint16(48*smStrideB)+32)
		a.SWaitDSCnt(1)
		a.VWmmaF16F32(vC+32, vA0, vB0Nxt, vC+32)
		a.VWmmaF16F32(vC+40, vA0, vB1Nxt, vC+40)

		// Wait final A1_ks1(hm=3) -> ALL LDS reads done -> signal split-barrier BEFORE final 2 WMMAs!
		a.SWaitDSCnt(0)
		if doSplitBarrier {
			a.SBarrierSignal()
		}
		a.VWmmaF16F32(vC+48, vA1, vB0Nxt, vC+48)
		a.VWmmaF16F32(vC+56, vA1, vB1Nxt, vC+56)
		if doSplitBarrier {
			a.SBarrierWait()
		}
	}

	// Commit k=0 prologue into LDS
	a.SWaitLoadCnt(0)
	emitCommit()
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Main K-loop (step = 64 bytes = 32 FP16)
	a.SMovB32(sKNextB, rdna4.SImm(64))
	a.SCmpGeU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	a.SAddCoU32(sXPtrLo, sXPtrLo, rdna4.SImm(64))
	a.SAddCoCiU32(sXPtrHi, sXPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWPtrLo, sWPtrLo, rdna4.SImm(64))
	a.SAddCoCiU32(sWPtrHi, sWPtrHi, rdna4.SImm(0))

	// Overlap next K-tile's 4x GlobalLoadB128 (L2/L3 cached!) across ALL 16 WMMAs + split-barrier!
	a.SClause(3)
	a.GlobalLoadB128(vPrefA0, vXOff0, sXPtrLo, 0)
	a.GlobalLoadB128(vPrefA1, vXOff1, sXPtrLo, 0)
	a.GlobalLoadB128(vPrefB0, vWOff0, sWPtrLo, 0)
	a.GlobalLoadB128(vPrefB1, vWOff1, sWPtrLo, 0)

	emit16WMMA(true)

	a.SWaitLoadCnt(0)
	emitCommit()
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sKNextB, sKNextB, rdna4.SImm(64))
	a.SCmpLtU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	emit16WMMA(false)

	// =========================================================================
	// Epilogue: apply gScale + optional SiLU(0.25*v), then dispatch by uniform mode!
	// Scratch VGPRs available: vPrefA0..vB1Nxt (v64..v103)!
	// =========================================================================
	a.SMovB32Lit(sFQuarter, 0x3E800000)  // 0.25f
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B) // -log2(e)
	a.SAndB32(sIsSiLU, sFlags, rdna4.SImm(2))

	// Step E1: scale all 64 accumulators by gScale (and optional SiLU(0.25*v))
	a.SCmpEqU32(sIsSiLU, rdna4.SImm(0))
	a.SCBranchSCC1("epi_scale_only")
	for r := uint32(0); r < 64; r++ {
		a.VMulF32(vC+r, sGScale, vC+r)
		// SiLU(0.25 * val): x = 0.25 * val; y = x * FDiv(1, 1 + exp2(-log2e * x))
		a.VMulF32(vT0, sFQuarter, vC+r)
		a.VMulF32(vT1, sFNegLog2E, vT0)
		a.VExpF32(vT1, rdna4.VReg(vT1))
		a.VAddF32(vT1, rdna4.SFltPos1, vT1) // denom = 1 + exp(-x)
		// 1-step NR reciprocal (matches IR emitFDiv32 to 0 ULP!)
		a.VRcpF32(vT2, rdna4.VReg(vT1))
		a.VFmaF32Mod(vT3, rdna4.VReg(vT1), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
		a.VMulF32(vC+r, rdna4.VReg(vT0), vT2)
	}
	a.SBranch("epi_scale_done")
	a.Label("epi_scale_only")
	for r := uint32(0); r < 64; r++ {
		a.VMulF32(vC+r, sGScale, vC+r)
	}
	a.Label("epi_scale_done")

	// Coordinates for this thread:
	//   vB0+0 = rnLane = lane & 15
	//   vB0+1 = rmBase = ((lane >> 4) & 1) * 8
	//   vB0+2 = gCol0  = tileNBase + subNBase + rnLane
	//   vB0+3 = gCol1  = gCol0 + 16
	//   vB1+0 = rowLocalBase = subMBase + rmBase (0..72 relative to tileMBase!)
	//   vB1+1 = mTileLim = M - tileMBase (rowLocal < mTileLim iff gRow < M!)
	a.VAndB32(vB0+0, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vB0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vB0+1, rdna4.SImm(1), vB0+1)
	a.VLshlrevB32(vB0+1, rdna4.SImm(3), vB0+1) // rmBase (0 or 8)

	a.SAddCoU32(sTmp0, sTileN, sSubNBase)
	a.VAddNcU32(vB0+2, sTmp0, vB0+0)       // gCol0
	a.VAddNcU32(vB0+3, rdna4.SImm(16), vB0+2) // gCol1

	a.VAddNcU32(vB1+0, sSubMBase, vB0+1) // rowLocalBase
	a.SSubCoU32(sRowScTileOff, sM, sTileM) // mTileLim (>0 since tileM < M)

	// Helper: advance sYPtr = YAddr + uint64(tileMBase) * uint64(sYRowBytes)
	emitSetYBase := func(rowBytesSGPR uint32) {
		a.SMulI32(sTmp0, sTileM, rowBytesSGPR)
		a.SMulHiU32(sTmp1, sTileM, rowBytesSGPR)
		a.SAddCoU32(sYPtrLo, sYLo, sTmp0)
		a.SAddCoCiU32(sYPtrHi, sYHi, sTmp1)
	}

	// Branch by output mode (matching IR exact priority: isSplit48 > (rowSc+outF16) > isOutF16 > hasRowSc > isAccum > F32NT)
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(32))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_split48")

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(20))
	a.SCmpEqU32(sTmp0, rdna4.SImm(20))
	a.SCBranchSCC1("mode_rowsc_f16")

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(4))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_outf16")

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(16))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_rowsc")

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(1))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("mode_accum")

	// ---- Mode 0: F32 NT store (default) ----
	a.SLshlB32(sYRowBytes, sN, rdna4.SImm(2))
	emitSetYBase(sYRowBytes)
	a.VLshlrevB32(vA0+0, rdna4.SImm(2), vB0+2) // gCol0 * 4 B
	a.VLshlrevB32(vA0+1, rdna4.SImm(2), vB0+3) // gCol1 * 4 B
	for hn := uint32(0); hn < 2; hn++ {
		colV := vB0 + 2 + hn
		colOffV := vA0 + hn
		a.VCmpGtU32(sN, colV)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("m0_skip_hn%d", hn))
		for hm := uint32(0); hm < 4; hm++ {
			cBase := vC + hm*16 + hn*8
			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0) // rowLocal
				a.VCmpGtU32(sRowScTileOff, vT0)
				a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("m0_sk_%d_%d_%d", hn, hm, e))
				a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), colOffV)
				a.GlobalStoreB32Ex(vT1, cBase+e, sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("m0_sk_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("m0_skip_hn%d", hn))
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}
	a.SBranch("epi_done")

	// ---- Mode 1: F32 Accum (Y += val) ----
	a.Label("mode_accum")
	a.SLshlB32(sYRowBytes, sN, rdna4.SImm(2))
	emitSetYBase(sYRowBytes)
	a.VLshlrevB32(vA0+0, rdna4.SImm(2), vB0+2)
	a.VLshlrevB32(vA0+1, rdna4.SImm(2), vB0+3)
	for hn := uint32(0); hn < 2; hn++ {
		colV := vB0 + 2 + hn
		colOffV := vA0 + hn
		a.VCmpGtU32(sN, colV)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("m1_skip_hn%d", hn))
		for hm := uint32(0); hm < 4; hm++ {
			cBase := vC + hm*16 + hn*8
			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
				a.VCmpGtU32(sRowScTileOff, vT0)
				a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("m1_sk_%d_%d_%d", hn, hm, e))
				a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), colOffV)
				a.GlobalLoadB32(vT2, vT1, sYPtrLo, 0)
				a.SWaitLoadCnt(0)
				a.VAddF32(vT2, rdna4.VReg(vT2), cBase+e)
				a.GlobalStoreB32(vT1, vT2, sYPtrLo, 0)
				a.Label(fmt.Sprintf("m1_sk_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("m1_skip_hn%d", hn))
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}
	a.SBranch("epi_done")

	// ---- Mode 2: RowSc (Y = val * Y2[gRow], NT) — load Y2[gRow] ONCE per (hm, e) for both hn=0,1! ----
	a.Label("mode_rowsc")
	a.SLshlB32(sYRowBytes, sN, rdna4.SImm(2))
	emitSetYBase(sYRowBytes)
	// sY2Ptr = Y2Addr + tileMBase * 4
	a.SLshlB32(sTmp0, sTileM, rdna4.SImm(2))
	a.SLshrB32(sTmp1, sTileM, rdna4.SImm(30))
	a.SAddCoU32(sY2PtrLo, sY2Lo, sTmp0)
	a.SAddCoCiU32(sY2PtrHi, sY2Hi, sTmp1)

	a.VLshlrevB32(vA0+0, rdna4.SImm(2), vB0+2)
	a.VLshlrevB32(vA0+1, rdna4.SImm(2), vB0+3)
	// Precompute col-valid masks in vA1+0, vA1+1 (or SGPRs!)
	a.VCmpGtU32(sN, vB0+2)
	a.SMovB32(sTmp0, rdna4.RegVccLo) // col0Ok
	a.VCmpGtU32(sN, vB0+3)
	a.SMovB32(sTmp1, rdna4.RegVccLo) // col1Ok

	for hm := uint32(0); hm < 4; hm++ {
		// Burst-load all 8 row scales for this hm (rows hm*16 + 0..7)
		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
			a.VCmpGtU32(sRowScTileOff, vT0)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("m2_skl_%d_%d", hm, e))
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT0)
			a.GlobalLoadB32(vPrefA0+e, vT1, sY2PtrLo, 0)
			a.Label(fmt.Sprintf("m2_skl_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SWaitLoadCnt(0)
		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
			a.VCmpGtU32(sRowScTileOff, vT0)
			a.SMovB32(sTmp2, rdna4.RegVccLo) // rowOk
			a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)

			// hn=0
			a.SAndB32(sSaveExec2, sTmp2, sTmp0)
			a.SAndSaveExecB32(sSaveExec, sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("m2_sk0_%d_%d", hm, e))
			a.VMulF32(vT2, rdna4.VReg(vC+hm*16+e), vPrefA0+e)
			a.VAddNcU32(vT3, rdna4.VReg(vT1), vA0+0)
			a.GlobalStoreB32Ex(vT3, vT2, sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.Label(fmt.Sprintf("m2_sk0_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			// hn=1
			a.SAndB32(sSaveExec2, sTmp2, sTmp1)
			a.SAndSaveExecB32(sSaveExec, sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("m2_sk1_%d_%d", hm, e))
			a.VMulF32(vT2, rdna4.VReg(vC+hm*16+8+e), vPrefA0+e)
			a.VAddNcU32(vT3, rdna4.VReg(vT1), vA0+1)
			a.GlobalStoreB32Ex(vT3, vT2, sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.Label(fmt.Sprintf("m2_sk1_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}
	a.SBranch("epi_done")

	// ---- Mode 2b: RowSc + OutF16 (Flags=20: Y_f16 = fp16(val * Y2[gRow]), NT; requires even N) ----
	a.Label("mode_rowsc_f16")
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SLshlB32(sYRowBytes, sN, rdna4.SImm(1)) // N * 2 bytes
	emitSetYBase(sYRowBytes)
	a.SLshlB32(sTmp0, sTileM, rdna4.SImm(2))
	a.SLshrB32(sTmp1, sTileM, rdna4.SImm(30))
	a.SAddCoU32(sY2PtrLo, sY2Lo, sTmp0)
	a.SAddCoCiU32(sY2PtrHi, sY2Hi, sTmp1)

	a.VLshlrevB32(vA0+0, rdna4.SImm(1), vB0+2) // gCol0 * 2 B
	a.VLshlrevB32(vA0+1, rdna4.SImm(1), vB0+3) // gCol1 * 2 B
	a.VCmpGtU32(sN, vB0+2)
	a.SAndB32(sTmp0, rdna4.RegVccLo, sEvenMask) // evenCol0Ok
	a.VCmpGtU32(sN, vB0+3)
	a.SAndB32(sTmp1, rdna4.RegVccLo, sEvenMask) // evenCol1Ok

	for hm := uint32(0); hm < 4; hm++ {
		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
			a.VCmpGtU32(sRowScTileOff, vT0)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("m2f_skl_%d_%d", hm, e))
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT0)
			a.GlobalLoadB32(vPrefA0+e, vT1, sY2PtrLo, 0)
			a.Label(fmt.Sprintf("m2f_skl_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SWaitLoadCnt(0)
		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
			a.VCmpGtU32(sRowScTileOff, vT0)
			a.SMovB32(sTmp2, rdna4.RegVccLo) // rowOk
			a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)

			// Pack & store hn=0 pair
			a.VMulF32(vT2, rdna4.VReg(vC+hm*16+e), vPrefA0+e)
			a.VMovB32DPP(vT3, vT2, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT2, rdna4.VReg(vT2))
			a.VCvtF16F32E64(vT3, rdna4.VReg(vT3))
			a.VPackB32F16(vT2, rdna4.VReg(vT2), rdna4.VReg(vT3))
			a.SAndB32(sSaveExec2, sTmp2, sTmp0)
			a.SAndSaveExecB32(sSaveExec, sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("m2f_sk0_%d_%d", hm, e))
			a.VAddNcU32(vT3, rdna4.VReg(vT1), vA0+0)
			a.GlobalStoreB32Ex(vT3, vT2, sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.Label(fmt.Sprintf("m2f_sk0_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			// Pack & store hn=1 pair
			a.VMulF32(vT2, rdna4.VReg(vC+hm*16+8+e), vPrefA0+e)
			a.VMovB32DPP(vT3, vT2, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT2, rdna4.VReg(vT2))
			a.VCvtF16F32E64(vT3, rdna4.VReg(vT3))
			a.VPackB32F16(vT2, rdna4.VReg(vT2), rdna4.VReg(vT3))
			a.SAndB32(sSaveExec2, sTmp2, sTmp1)
			a.SAndSaveExecB32(sSaveExec, sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("m2f_sk1_%d_%d", hm, e))
			a.VAddNcU32(vT3, rdna4.VReg(vT1), vA0+1)
			a.GlobalStoreB32Ex(vT3, vT2, sYPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.Label(fmt.Sprintf("m2f_sk1_%d_%d", hm, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}
	a.SBranch("epi_done")

	// ---- Mode 3: OutF16 (StoreU16 RNE FP16) ----
	a.Label("mode_outf16")
	a.SLshlB32(sYRowBytes, sN, rdna4.SImm(1)) // N * 2 bytes
	emitSetYBase(sYRowBytes)
	a.VLshlrevB32(vA0+0, rdna4.SImm(1), vB0+2) // gCol0 * 2 B
	a.VLshlrevB32(vA0+1, rdna4.SImm(1), vB0+3) // gCol1 * 2 B
	for hn := uint32(0); hn < 2; hn++ {
		colV := vB0 + 2 + hn
		colOffV := vA0 + hn
		a.VCmpGtU32(sN, colV)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("m3_skip_hn%d", hn))
		for hm := uint32(0); hm < 4; hm++ {
			cBase := vC + hm*16 + hn*8
			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
				a.VCmpGtU32(sRowScTileOff, vT0)
				a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("m3_sk_%d_%d_%d", hn, hm, e))
				a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), colOffV)
				a.VCvtF16F32E64(vT2, rdna4.VReg(cBase+e))
				a.GlobalStoreB16(vT1, vT2, sYPtrLo, 0)
				a.Label(fmt.Sprintf("m3_sk_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("m3_skip_hn%d", hn))
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}
	a.SBranch("epi_done")

	// ---- Mode 4: Split48 (gCol < 48 -> Y[gRow*48 + gCol], gCol >= 48 -> Y2[gRow*48 + (gCol-48)]) ----
	a.Label("mode_split48")
	a.SMovB32Lit(sYRowBytes, 48*4) // 192 bytes/row
	emitSetYBase(sYRowBytes)
	a.SMulI32(sTmp0, sTileM, sYRowBytes)
	a.SMulHiU32(sTmp1, sTileM, sYRowBytes)
	a.SAddCoU32(sY2PtrLo, sY2Lo, sTmp0)
	a.SAddCoCiU32(sY2PtrHi, sY2Hi, sTmp1)

	for hn := uint32(0); hn < 2; hn++ {
		colV := vB0 + 2 + hn
		a.VCmpGtU32(sN, colV)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("m4_skip_hn%d", hn))

		// Split lanes: gCol < 48 vs gCol >= 48 (48 <= colV)
		a.VCmpLeU32(rdna4.SImm(48), colV) // vcc = (gCol >= 48)
		a.SMovB32(sTmp0, rdna4.RegVccLo)  // hiMask
		a.SNotB32(sTmp1, sTmp0)           // loMask

		a.VLshlrevB32(vA0+0, rdna4.SImm(2), colV)
		a.VSubRevNcU32(vA0+1, rdna4.SImm(48), colV)
		a.VLshlrevB32(vA0+1, rdna4.SImm(2), vA0+1)

		for hm := uint32(0); hm < 4; hm++ {
			cBase := vC + hm*16 + hn*8
			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vB1+0)
				a.VCmpGtU32(sRowScTileOff, vT0)
				a.SMovB32(sTmp2, rdna4.RegVccLo)
				a.VMulLoU32(vT1, rdna4.VReg(vT0), sYRowBytes)

				// Low (< 48) -> Y
				a.SAndB32(sFQuarter, sTmp2, sTmp1)
				a.SAndSaveExecB32(sSaveExec, sFQuarter)
				a.SCBranchExecZ(fmt.Sprintf("m4_lo_%d_%d_%d", hn, hm, e))
				a.VAddNcU32(vT2, rdna4.VReg(vT1), vA0+0)
				a.GlobalStoreB32(vT2, cBase+e, sYPtrLo, 0)
				a.Label(fmt.Sprintf("m4_lo_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)

				// High (>= 48) -> Y2
				a.SAndB32(sFQuarter, sTmp2, sTmp0)
				a.SAndSaveExecB32(sSaveExec, sFQuarter)
				a.SCBranchExecZ(fmt.Sprintf("m4_hi_%d_%d_%d", hn, hm, e))
				a.VAddNcU32(vT2, rdna4.VReg(vT1), vA0+1)
				a.GlobalStoreB32(vT2, cBase+e, sY2PtrLo, 0)
				a.Label(fmt.Sprintf("m4_hi_%d_%d_%d", hn, hm, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		a.Label(fmt.Sprintf("m4_skip_hn%d", hn))
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}

	a.Label("epi_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGemmFP16F16X128x128RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "GemmFP16_F16X_128x128",
		VGPRCount:   120,
		SGPRCount:   48,
		LDSBytes:    ldsBytes,
		KernargSize: 64,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: true,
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
		panic(fmt.Sprintf("ValidateKernelSpec(GemmFP16_F16X_128x128): %v", err))
	}
	return spec
}
