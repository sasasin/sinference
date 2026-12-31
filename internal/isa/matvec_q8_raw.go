package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ8SoABatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q8_0 Row-SoA MatVec kernel for fixed batchT (1..8), 100% compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/8), 1, 1), localX = 128 (4 waves, 2 rows/wave).
// Zero LDS, zero barriers, 128-bit coalesced weight loads (512 cols/iter), full software pipelining.
func BuildMatVecQ8SoABatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	if batchT > 8 {
		batchT = 8
	}
	return buildMatVecQ8SoARawCore(fmt.Sprintf("MatVecQ8SoAV2_B%d", batchT), 2, batchT, false)
}

// BuildMatVecQ8SoACoopRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q8_0 Row-SoA batched MatVec kernel for dynamic BatchT in 1..16, 100% compatible with
// MatVecCoopPushConst (64 B) and Grid = (ceil(Rows/16), 1, 1), localX = 128 (4 waves, 4 rows/wave).
// Zero LDS, zero barriers, zero FP16 conversion, 128-bit coalesced software-pipelined loads
// with 4-token batched X bursts and double-buffered X ping-pong (fits <= 96 VGPRs -> W/SM=16!).
func BuildMatVecQ8SoACoopRawSpec(name string) rdna4.KernelSpec {
	return buildMatVecQ8SoARawCore(name, 4, 16, true)
}

func buildMatVecQ8SoARawCore(name string, rowsPerWave, maxT int, dynamicT bool) rdna4.KernelSpec {
	return buildMatVecQ8SoARawCoreTH(name, rowsPerWave, maxT, dynamicT, rdna4.THLoadRTNT, rdna4.THDefault)
}

func buildMatVecQ8SoARawCoreTH(name string, rowsPerWave, maxT int, dynamicT bool, thW, thX uint32) rdna4.KernelSpec {
	useSmemX := dynamicT
	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12 // 4-SGPR aligned for SLoadB128!
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sBatchT          = 16
		sSubID           = 17
		sRow0            = 18
		sRow1            = 19
		sRowEnd          = 20
		sRowBytes        = 21
		sSc0Lo, sSc0Hi   = 22, 23
		sQs0Lo, sQs0Hi   = 24, 25
		sSc1Lo, sSc1Hi   = 26, 27
		sQs1Lo, sQs1Hi   = 28, 29
		sCurXLo, sCurXHi = 30, 31
		sTokXLo, sTokXHi = 32, 33
		sScaleBytes      = 34
		sColsBytes       = 35
		sRowsBytes       = 36
		sNb              = 37
		sFull16          = 38
		sRem             = 39
		sB               = 40
		sHasNext         = 41
		sRowsLast        = 42
		sSaveExec        = 43
		sPIdx            = 44 // uniform pair index 0..(rowsPerWave/2 - 1) for useSmemX
		sTmp2            = 45
	)

	// VGPR layout (all <= 96 VGPRs -> W/SM=16 full hardware occupancy!):
	//   v[0 .. maxT-1]         : vAcc0[0..maxT-1] (row0)
	//   v[maxT .. 2*maxT-1]    : vAcc1[0..maxT-1] (row1)
	//   b = 2*maxT:
	//     b+0  .. b+3          : vPrefQ0[0..3] (128-bit prefetch row0)
	//     b+4  .. b+7          : vPrefQ1[0..3] (128-bit prefetch row1)
	//     b+8, b+9             : vPrefD0, vPrefD1 (u16 scale prefetch)
	//     b+10 .. b+13         : vCurQ0[0..3]
	//     b+14 .. b+17         : vCurQ1[0..3]
	//     b+18, b+19           : vCurD0, vCurD1 (f32 scales)
	//     (useSmemX == false):
	//       b+20 .. b+23       : vR0[0..3]
	//       b+24 .. b+27       : vR1[0..3]
	//       b+28 .. b+43       : vX0[0..15]
	//       b+44 .. b+59       : vX1[0..15] (maxT>1)
	//       invariants (4)     : vLane, vQsOff, vScOff, vXOff
	//     (useSmemX == true, maxT=16, b=32 -> 92 -> 96 VGPRs = W/SM=16!):
	//       b+20 .. b+27       : vW0[0..7] (all 16 row0 weights packed FP16x2; also coop X load t=4..5!)
	//       b+28 .. b+35       : vW1[0..7] (all 16 row1 weights packed FP16x2; also coop X load t=6..7!)
	//       b+36 .. b+43       : vXBufA[0..7] (DS ping-pong bufA; also coop X load t=0..1!)
	//       b+44 .. b+51       : vXBufB[0..7] (DS ping-pong bufB; also coop X load t=2..3!)
	//       b+52 .. b+59       : vLane, vQsOff, vScOff, vXOff, vXGlobOff, vXStoreOff, vDot0, vDot1
	b := uint32(2 * maxT)
	vPrefQ0 := b + 0
	vPrefQ1 := b + 4
	vPrefD0 := b + 8
	vPrefD1 := b + 9
	vCurQ0 := b + 10
	vCurQ1 := b + 14
	vCurD0 := b + 18
	vCurD1 := b + 19
	vR0 := b + 20
	vR1 := b + 24
	vX0 := b + 28
	var vW0, vW1, vXBufA, vXBufB, vX1, vLane, vQsOff, vScOff, vXOff, vXGlobOff, vXStoreOff, vDot0a, vDot0b, vDot1a, vDot1b, vgprCount uint32
	var ldsBytes uint32
	switch {
	case useSmemX:
		vW0 = b + 20    // 52..59
		vW1 = b + 28    // 60..67
		vXBufA = b + 36 // 68..75
		vXBufB = b + 44 // 76..83
		vX0 = vXBufA    // alias for tail_blocks (16 VGPRs v68..v83!)
		vLane = b + 52
		vQsOff = b + 53
		vScOff = b + 54
		vXOff = b + 55                     // global byte offset lane*64 (for tail_blocks)
		vXGlobOff = b + 56                 // lid*16 (coop global load)
		vXStoreOff = b + 57                // lid*8 (coop smemX store)
		vDot0a = b + 58                    // 90 (even, bank 2)
		vDot0b = b + 59                    // 91 (odd,  bank 3)
		vDot1b = b + 60                    // 92 (even, bank 0)
		vDot1a = b + 61                    // 93 (odd,  bank 1)
		vgprCount = ((b + 62 + 7) / 8) * 8 // 94 -> 96 VGPRs = W/SM=16!
		ldsBytes = 8 * 1024                // 8 KB smemX -> 8 WGs/CU = MAX occupancy!

	case maxT == 1:
		vLane = b + 44
		vQsOff = b + 45
		vScOff = b + 46
		vXOff = b + 47
		vDot0a = b + 48                    // 50 (even, bank 2)
		vDot0b = b + 49                    // 51 (odd,  bank 3)
		vDot1b = b + 50                    // 52 (even, bank 0)
		vDot1a = b + 51                    // 53 (odd,  bank 1)
		vgprCount = ((b + 52 + 7) / 8) * 8 // 54 -> 56 VGPRs

	default:
		vX1 = b + 44
		vLane = b + 60
		vQsOff = b + 61
		vScOff = b + 62
		vXOff = b + 63
		vgprCount = ((b + 64 + 7) / 8) * 8

	}

	a := rdna4.NewAsm()

	// 1. Load kernargs & wave coordinates
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.SLoadB128(sWLo, 0, 0x00)   // WAddr, XAddr
	a.SLoadB64(sYLo, 0, 0x10)    // YAddr
	a.SLoadB128(sRows, 0, 0x28)  // Rows, Cols, Scale, Accum
	if dynamicT {
		a.SLoadB32(sBatchT, 0, 0x38)
	}
	a.SWaitKMCnt(0)

	if !dynamicT {
		a.SMovB32(sBatchT, rdna4.SImm(uint32(maxT)))
	}
	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	if useSmemX {
		a.VLshlrevB32(vXGlobOff, rdna4.SImm(4), 0)  // lid * 16
		a.VLshlrevB32(vXStoreOff, rdna4.SImm(3), 0) // lid * 8
	}
	a.VLshrrevB32(vR0, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vR0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), 0)

	wgRows := uint32(4 * rowsPerWave)
	a.SMulI32Lit(sRow0, 2, wgRows)
	if useSmemX {
		// Uniform WG-level early exit only (all 4 waves must participate in SBarrier!)
		a.SCmpGeU32(sRow0, sRows)
		a.SCBranchSCC1("early_exit")
		a.SMulI32Lit(sTmp0, sSubID, uint32(rowsPerWave))
		a.SAddCoU32(sRow0, sRow0, sTmp0)
		a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))
		a.SMovB32(sPIdx, rdna4.SImm(0))
	} else {
		a.SMulI32Lit(sTmp0, sSubID, uint32(rowsPerWave))
		a.SAddCoU32(sRow0, sRow0, sTmp0)
		a.SCmpGeU32(sRow0, sRows)
		a.SCBranchSCC1("early_exit")
		a.SAddCoU32(sRowEnd, sRow0, rdna4.SImm(uint32(rowsPerWave)))
		a.SMinU32(sRowEnd, sRowEnd, sRows)
		a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))
	}

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SAndB32Lit(sFull16, sNb, 0xFFFFFFF0)
	a.SAndB32(sRem, sNb, rdna4.SImm(15))

	a.SMulI32Lit(sRowBytes, sNb, 34)
	a.SLshlB32(sScaleBytes, sNb, rdna4.SImm(1))
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))

	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLane)
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLane)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff)
	a.VLshlrevB32(vXOff, rdna4.SImm(6), vLane)

	emitLoad512 := func(q0, q1, d0, d1 uint32) {
		a.SClause(3)
		a.GlobalLoadB128Ex(q0, vQsOff, sQs0Lo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(q1, vQsOff, sQs1Lo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadU16(d0, vScOff, sSc0Lo, 0)
		a.GlobalLoadU16(d1, vScOff, sSc1Lo, 0)
	}

	// Helper: issue up to 4 GlobalLoadB128s for tokens [tBase .. min(tBase+3, BatchT-1)] at word w into vDst[0..15].
	// Leaves sTokX pointing to tBase + loaded-1.
	emitLoad4Toks := func(vDst uint32, tBase uint32, w uint32, tag string) {
		off := int32(w * 16)
		if tBase == 0 {
			a.SMovB32(sTokXLo, sCurXLo)
			a.SMovB32(sTokXHi, sCurXHi)
		} else {
			a.SMulI32(sTmp0, sColsBytes, rdna4.SImm(tBase))
			a.SAddCoU32(sTokXLo, sCurXLo, sTmp0)
			a.SAddCoCiU32(sTokXHi, sCurXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB128(vDst+0, vXOff, sTokXLo, off)
		for dt := uint32(1); dt < 4; dt++ {
			t := tBase + dt
			if int(t) >= maxT {
				break
			}
			if dynamicT {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("%s_lddone", tag))
			}
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.GlobalLoadB128(vDst+dt*4, vXOff, sTokXLo, off)
		}
		if dynamicT {
			a.Label(fmt.Sprintf("%s_lddone", tag))
		}
	}

	emitDecodeWord := func(w uint32) {
		for k := range uint32(4) {
			a.VBfeI32(vR0+k, rdna4.VReg(vCurQ0+w), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VBfeI32(vR1+k, rdna4.VReg(vCurQ1+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := range uint32(4) {
			a.VCvtF32I32(vR0+k, rdna4.VReg(vR0+k))
			a.VCvtF32I32(vR1+k, rdna4.VReg(vR1+k))
		}
		if dynamicT || maxT == 1 {
			// Skip per-weight scale multiplication: apply vCurD0/vCurD1 ONCE per block!
			if dynamicT {
				// Pack UNSCALED exact int8 weights (-128..+127) into FP16x2 (0.0 weight error, 0 subnormal underflow!)
				a.VCvtPkRtzF16F32(vR0+0, rdna4.VReg(vR0+0), vR0+1)
				a.VCvtPkRtzF16F32(vR0+1, rdna4.VReg(vR0+2), vR0+3)
				a.VCvtPkRtzF16F32(vR1+0, rdna4.VReg(vR1+0), vR1+1)
				a.VCvtPkRtzF16F32(vR1+1, rdna4.VReg(vR1+2), vR1+3)
			}
		} else {
			for k := range uint32(4) {
				a.VMulF32(vR0+k, rdna4.VReg(vCurD0), vR0+k)
				a.VMulF32(vR1+k, rdna4.VReg(vCurD1), vR1+k)
			}
		}
	}

	emitFMA4Toks := func(vSrc uint32, tBase uint32, tag string) {
		for dt := range uint32(4) {
			t := tBase + dt
			if int(t) >= maxT {
				break
			}
			if dynamicT && dt > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("%s_fmadone", tag))
			}
			if dynamicT {
				a.VCvtPkRtzF16F32(vR0+2, rdna4.VReg(vSrc+dt*4+0), vSrc+dt*4+1)
				a.VCvtPkRtzF16F32(vR0+3, rdna4.VReg(vSrc+dt*4+2), vSrc+dt*4+3)
				a.VMovB32(vR1+2, rdna4.SImm(0))
				a.VMovB32(vR1+3, rdna4.SImm(0))
				a.VDot2F32F16(vR1+2, rdna4.VReg(vR0+0), rdna4.VReg(vR0+2), rdna4.VReg(vR1+2))
				a.VDot2F32F16(vR1+2, rdna4.VReg(vR0+1), rdna4.VReg(vR0+3), rdna4.VReg(vR1+2))
				a.VDot2F32F16(vR1+3, rdna4.VReg(vR1+0), rdna4.VReg(vR0+2), rdna4.VReg(vR1+3))
				a.VDot2F32F16(vR1+3, rdna4.VReg(vR1+1), rdna4.VReg(vR0+3), rdna4.VReg(vR1+3))
				if useSmemX {
					a.VDualFmacF32(t*2+0, rdna4.VReg(vCurD0), vR1+2, t*2+1, rdna4.VReg(vCurD1), vR1+3)
				} else {
					a.VFmacF32(t, rdna4.VReg(vCurD0), vR1+2)
					a.VFmacF32(uint32(maxT)+t, rdna4.VReg(vCurD1), vR1+3)
				}
			} else {
				for k := range uint32(4) {
					a.VFmacF32(t, rdna4.VReg(vR0+k), vSrc+dt*4+k)
					a.VFmacF32(uint32(maxT)+t, rdna4.VReg(vR1+k), vSrc+dt*4+k)
				}
			}
		}
		if dynamicT {
			a.Label(fmt.Sprintf("%s_fmadone", tag))
		}
	}

	// =========================================================================
	// 2. Outer 2-Row Pair Loop
	// =========================================================================
	if useSmemX {
		// Helper: compute sSc0/Qs0/Sc1/Qs1 from clamped (rowA, rowB)
		emitSetPairPtrs := func(rowA, rowB uint32) {
			a.SMinU32(sTmp0, rowA, sRowsLast)
			a.SMulI32(sTmp1, sTmp0, sRowBytes)
			a.SMulHiU32(sTmp2, sTmp0, sRowBytes)
			a.SAddCoU32(sSc0Lo, sWLo, sTmp1)
			a.SAddCoCiU32(sSc0Hi, sWHi, sTmp2)
			a.SAddCoU32(sQs0Lo, sSc0Lo, sScaleBytes)
			a.SAddCoCiU32(sQs0Hi, sSc0Hi, rdna4.SImm(0))

			a.SMinU32(sTmp0, rowB, sRowsLast)
			a.SMulI32(sTmp1, sTmp0, sRowBytes)
			a.SMulHiU32(sTmp2, sTmp0, sRowBytes)
			a.SAddCoU32(sSc1Lo, sWLo, sTmp1)
			a.SAddCoCiU32(sSc1Hi, sWHi, sTmp2)
			a.SAddCoU32(sQs1Lo, sSc1Lo, sScaleBytes)
			a.SAddCoCiU32(sQs1Hi, sSc1Hi, rdna4.SImm(0))
		}
		// Prologue: load pair 0's first 512-col tile ONCE before pair_row_loop (pair 1+ prefetched across pairs when sRem==0!)
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		emitSetPairPtrs(sRow0, sRow1)
		a.SCmpEqU32(sFull16, rdna4.SImm(0))
		a.SCBranchSCC1("pair_row_loop")
		emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		a.SWaitLoadCnt(0)

		a.Label("pair_row_loop")
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		a.SMovB32(sCurXLo, sXLo)
		a.SMovB32(sCurXHi, sXHi)
		a.SMovB32(sB, rdna4.SImm(0))
		for t := uint32(0); t < uint32(2*maxT); t++ {
			a.VMovB32(t, rdna4.SImm(0))
		}
		a.SCmpEqU32(sFull16, rdna4.SImm(0))
		a.SCBranchSCC1("tail_blocks")

		// Cooperative 128-thread load of X[tStart..min(sBatchT,tStart+8)-1] -> pack FP16x2 -> smemX (8 KB)!
		emitLoadSmemX8 := func(tStart uint32, tag string) {
			if tStart == 0 {
				a.SMovB32(sTokXLo, sCurXLo)
				a.SMovB32(sTokXHi, sCurXHi)
			} else {
				a.SMulI32(sTmp0, sColsBytes, rdna4.SImm(tStart))
				a.SMulHiU32(sTmp1, sColsBytes, rdna4.SImm(tStart))
				a.SAddCoU32(sTokXLo, sCurXLo, sTmp0)
				a.SAddCoCiU32(sTokXHi, sCurXHi, sTmp1)
			}
			// Reg mapping (32 free VGPRs before decode: vXBufA(8), vXBufB(8), vW0(8), vW1(8)!):
			regFor := func(dt uint32) uint32 {
				switch dt {
				case 0:
					return vXBufA + 0
				case 1:
					return vXBufA + 4
				case 2:
					return vXBufB + 0
				case 3:
					return vXBufB + 4
				case 4:
					return vW0 + 0
				case 5:
					return vW0 + 4
				case 6:
					return vW1 + 0
				default:
					return vW1 + 4
				}
			}
			for dt := range uint32(8) {
				t := tStart + dt
				if dt > 0 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t))
					a.SCBranchSCC1(tag + "_ld_done")
					a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
					a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
				}
				a.GlobalLoadB128(regFor(dt), vXGlobOff, sTokXLo, 0)
			}
			a.Label(tag + "_ld_done")
			a.SWaitLoadCnt(0)
			for dt := range uint32(8) {
				t := tStart + dt
				if dt > 0 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t))
					a.SCBranchSCC1(tag + "_st_done")
				}
				r := regFor(dt)
				a.VCvtPkRtzF16F32(r+0, rdna4.VReg(r+0), r+1)
				a.VCvtPkRtzF16F32(r+1, rdna4.VReg(r+2), r+3)
				a.DSStoreB64(vXStoreOff, r, uint16(dt*1024))
			}
			a.Label(tag + "_st_done")
			a.SWaitDSCnt(0)
			a.SBarrier()
		}

		// Decode all 16 int8 weights of row0 & row1 ONCE into vW0[0..7] & vW1[0..7] (packed FP16x2)!
		// Uses vXBufA[0..3] & vXBufB[0..3] as scratch (free before DSLoadB128!).
		emitDecodeAll16 := func() {
			a.VCvtF32F16E64(vCurD0, rdna4.VReg(vCurD0), false)
			a.VCvtF32F16E64(vCurD1, rdna4.VReg(vCurD1), false)
			for w := range uint32(4) {
				for k := range uint32(4) {
					a.VBfeI32(vXBufA+k, rdna4.VReg(vCurQ0+w), rdna4.SImm(k*8), rdna4.SImm(8))
					a.VBfeI32(vXBufB+k, rdna4.VReg(vCurQ1+w), rdna4.SImm(k*8), rdna4.SImm(8))
				}
				for k := range uint32(4) {
					a.VCvtF32I32(vXBufA+k, rdna4.VReg(vXBufA+k))
					a.VCvtF32I32(vXBufB+k, rdna4.VReg(vXBufB+k))
				}
				a.VCvtPkRtzF16F32(vW0+w*2+0, rdna4.VReg(vXBufA+0), vXBufA+1)
				a.VCvtPkRtzF16F32(vW0+w*2+1, rdna4.VReg(vXBufA+2), vXBufA+3)
				a.VCvtPkRtzF16F32(vW1+w*2+0, rdna4.VReg(vXBufB+0), vXBufB+1)
				a.VCvtPkRtzF16F32(vW1+w*2+1, rdna4.VReg(vXBufB+2), vXBufB+3)
			}
		}

		// Ping-pong 2x DSLoadB128 + 16x VDot2F32F16 + 2x VFmacF32 (scale applied ONCE per token!)
		// Note: vXReadOff = lane * 32 = vXOff >> 1 (computed in vDot0? No, shift vXOff into vXBufA? Compute into vLane? Keep vXOff = lane*32 during blk16 and shift back in tail!)
		emitDotSmemX8 := func(tStart uint32, tag string) {
			// vXOff holds lane * 32 during blk16_loop!
			a.SClause(1)
			a.DSLoadB128(vXBufA+0, vXOff, 0)
			a.DSLoadB128(vXBufA+4, vXOff, 16)
			for dt := range uint32(8) {
				t := tStart + dt
				curBuf, nxtBuf := vXBufA, vXBufB
				if dt&1 == 1 {
					curBuf, nxtBuf = vXBufB, vXBufA
				}
				a.SWaitDSCnt(0)
				if dt+1 < 8 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t+1))
					a.SCBranchSCC1(fmt.Sprintf("%s_nopre_%d", tag, dt))
					offNxt := uint16((dt + 1) * 1024)
					a.SClause(1)
					a.DSLoadB128(nxtBuf+0, vXOff, offNxt+0)
					a.DSLoadB128(nxtBuf+4, vXOff, offNxt+16)
					a.Label(fmt.Sprintf("%s_nopre_%d", tag, dt))
				}
				a.VDualMovB32(vDot0a, rdna4.SImm(0), vDot0b, rdna4.SImm(0))
				a.VDualMovB32(vDot1a, rdna4.SImm(0), vDot1b, rdna4.SImm(0))
				for j := range uint32(4) {
					a.VDualDot2AccF32F16(vDot0a, rdna4.VReg(vW0+j*2+0), curBuf+j*2+0, vDot0b, rdna4.VReg(vW0+j*2+1), curBuf+j*2+1)
					a.VDualDot2AccF32F16(vDot1a, rdna4.VReg(vW1+j*2+0), curBuf+j*2+0, vDot1b, rdna4.VReg(vW1+j*2+1), curBuf+j*2+1)
				}
				a.VDualAddF32(vDot0a, rdna4.VReg(vDot0a), vDot0b, vDot1a, rdna4.VReg(vDot1a), vDot1b)
				a.VDualFmacF32(t*2+0, rdna4.VReg(vCurD0), vDot0a, t*2+1, rdna4.VReg(vCurD1), vDot1a)
				if dt+1 < 8 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t+1))
					a.SCBranchSCC1(tag + "_dot_done")
				}
			}
			a.Label(tag + "_dot_done")
		}

		// Temporarily set vXOff = lane * 32 (FP16 byte offset in smemX); restored to lane * 64 before tail_blocks!
		a.VLshlrevB32(vXOff, rdna4.SImm(5), vLane)

		a.Label("blk16_loop")
		for i := range uint32(4) {
			a.VMovB32(vCurQ0+i, rdna4.VReg(vPrefQ0+i))
			a.VMovB32(vCurQ1+i, rdna4.VReg(vPrefQ1+i))
		}
		a.VMovB32(vCurD0, rdna4.VReg(vPrefD0))
		a.VMovB32(vCurD1, rdna4.VReg(vPrefD1))

		// Advance weight pointers; sHasNext: 1=next tile same pair, 2=next row-pair b=0 (when sRem==0!), 0=none
		a.SAddCoU32(sB, sB, rdna4.SImm(16))
		a.SAddCoU32Lit(sQs0Lo, sQs0Lo, 512)
		a.SAddCoCiU32(sQs0Hi, sQs0Hi, rdna4.SImm(0))
		a.SAddCoU32Lit(sQs1Lo, sQs1Lo, 512)
		a.SAddCoCiU32(sQs1Hi, sQs1Hi, rdna4.SImm(0))
		a.SAddCoU32(sSc0Lo, sSc0Lo, rdna4.SImm(32))
		a.SAddCoCiU32(sSc0Hi, sSc0Hi, rdna4.SImm(0))
		a.SAddCoU32(sSc1Lo, sSc1Lo, rdna4.SImm(32))
		a.SAddCoCiU32(sSc1Hi, sSc1Hi, rdna4.SImm(0))
		a.SCmpLtU32(sB, sFull16)
		a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
		if rowsPerWave > 2 {
			a.SCmpEqU32(sHasNext, rdna4.SImm(1))
			a.SCBranchSCC1("q8_hasnext_done")
			a.SCmpEqU32(sRem, rdna4.SImm(0))
			a.SCBranchSCC0("q8_hasnext_done")
			a.SAddCoU32(sTmp2, sPIdx, rdna4.SImm(1))
			a.SCmpLtU32(sTmp2, rdna4.SImm(uint32(rowsPerWave/2)))
			a.SCBranchSCC0("q8_hasnext_done")
			// Point sSc/Qs to next row-pair (sRow0+2, sRow0+3) for ZERO cold-start stall on pair 1!
			a.SAddCoU32(sRowEnd, sRow0, rdna4.SImm(2))
			a.SAddCoU32(sSaveExec, sRow0, rdna4.SImm(3))
			emitSetPairPtrs(sRowEnd, sSaveExec)
			a.SMovB32(sHasNext, rdna4.SImm(2))
			a.Label("q8_hasnext_done")
		}

		// 1. Stage X[0..min(BatchT,8)-1] in LDS
		emitLoadSmemX8(0, "q8x0")

		// 2. If BatchT <= 8, issue GDDR6 emitLoad512 RIGHT NOW (overlaps ALL decodes + ALL BatchT dots + SBarrier!)
		a.SCmpGtU32(sBatchT, rdna4.SImm(8))
		a.SCBranchSCC1("q8_skip_pref_top")
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("q8_skip_pref_top")
		emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		a.Label("q8_skip_pref_top")

		// 3. Decode ALL 16 int8 weights of row0 & row1 ONCE, then dot tokens 0..7!
		emitDecodeAll16()
		emitDotSmemX8(0, "q8d0")

		// 4. Optional second pass for BatchT in 9..16 (note: vW0/vW1 preserved ONLY if emitLoadSmemX8 doesn't clobber them!
		//    So for t=8..15 load 4 tokens at a time into vXBufA/B without touching vW0/vW1!)
		a.SCmpLeU32(sBatchT, rdna4.SImm(8))
		a.SCBranchSCC1("q8_smemx_done")
		a.SBarrier()
		// Load t=8..11 into vXBufA/B, pack & store to smemX[0..3], then t=12..15 into vXBufA/B, store to smemX[4..7]!
		a.SMulI32(sTmp0, sColsBytes, rdna4.SImm(8))
		a.SMulHiU32(sTmp1, sColsBytes, rdna4.SImm(8))
		a.SAddCoU32(sTokXLo, sCurXLo, sTmp0)
		a.SAddCoCiU32(sTokXHi, sCurXHi, sTmp1)
		for chunk := range uint32(2) {
			tBase := 8 + chunk*4
			if chunk > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(tBase))
				a.SCBranchSCC1("q8_hi_ld_all_done")
			}
			for dt := range uint32(4) {
				t := tBase + dt
				if chunk != 0 || dt != 0 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t))
					a.SCBranchSCC1(fmt.Sprintf("q8_hi_ld_%d", chunk))
					a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
					a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
				}
				reg := vXBufA + dt*4
				a.GlobalLoadB128(reg, vXGlobOff, sTokXLo, 0)
			}
			a.Label(fmt.Sprintf("q8_hi_ld_%d", chunk))
			a.SWaitLoadCnt(0)
			for dt := range uint32(4) {
				t := tBase + dt
				if dt > 0 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t))
					a.SCBranchSCC1(fmt.Sprintf("q8_hi_st_%d", chunk))
				}
				reg := vXBufA + dt*4
				a.VCvtPkRtzF16F32(reg+0, rdna4.VReg(reg+0), reg+1)
				a.VCvtPkRtzF16F32(reg+1, rdna4.VReg(reg+2), reg+3)
				a.DSStoreB64(vXStoreOff, reg, uint16((chunk*4+dt)*1024))
			}
			a.Label(fmt.Sprintf("q8_hi_st_%d", chunk))
		}
		a.Label("q8_hi_ld_all_done")
		a.SWaitDSCnt(0)
		a.SBarrier()
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("q8_skip_pref_hi")
		emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		a.Label("q8_skip_pref_hi")
		emitDotSmemX8(8, "q8d8")
		a.Label("q8_smemx_done")

		a.SBarrier()
		a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
		a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("q8_restore_xoff")
		a.SWaitLoadCnt(0)
		a.SCmpEqU32(sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("blk16_loop")
		a.SBranch("reduce_store")

		a.Label("q8_restore_xoff")
		a.VLshlrevB32(vXOff, rdna4.SImm(6), vLane)
	} else {
		a.Label("pair_row_loop")
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		a.SMinU32(sTmp0, sRow1, sRowsLast)

		a.SMulI32(sTmp1, sRow0, sRowBytes)
		a.SMulHiU32(sHasNext, sRow0, sRowBytes)
		a.SAddCoU32(sSc0Lo, sWLo, sTmp1)
		a.SAddCoCiU32(sSc0Hi, sWHi, sHasNext)
		a.SAddCoU32(sQs0Lo, sSc0Lo, sScaleBytes)
		a.SAddCoCiU32(sQs0Hi, sSc0Hi, rdna4.SImm(0))

		a.SMulI32(sTmp1, sTmp0, sRowBytes)
		a.SMulHiU32(sHasNext, sTmp0, sRowBytes)
		a.SAddCoU32(sSc1Lo, sWLo, sTmp1)
		a.SAddCoCiU32(sSc1Hi, sWHi, sHasNext)
		a.SAddCoU32(sQs1Lo, sSc1Lo, sScaleBytes)
		a.SAddCoCiU32(sQs1Hi, sSc1Hi, rdna4.SImm(0))

		a.SMovB32(sCurXLo, sXLo)
		a.SMovB32(sCurXHi, sXHi)
		a.SMovB32(sB, rdna4.SImm(0))
		for t := uint32(0); t < uint32(2*maxT); t++ {
			a.VMovB32(t, rdna4.SImm(0))
		}

		a.SCmpEqU32(sFull16, rdna4.SImm(0))
		a.SCBranchSCC1("tail_blocks")

		// Prologue: load first 512-col tile into vPref
		emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		a.SWaitLoadCnt(0)

		// =========================================================================
		// 3. Software-Pipelined 16-Block (512-Col) Main Loop
		// =========================================================================
		a.Label("blk16_loop")
		for i := range uint32(4) {
			a.VMovB32(vCurQ0+i, rdna4.VReg(vPrefQ0+i))
			a.VMovB32(vCurQ1+i, rdna4.VReg(vPrefQ1+i))
		}
		a.VMovB32(vCurD0, rdna4.VReg(vPrefD0))
		a.VMovB32(vCurD1, rdna4.VReg(vPrefD1))

		// Advance weight pointers
		a.SAddCoU32(sB, sB, rdna4.SImm(16))
		a.SAddCoU32Lit(sQs0Lo, sQs0Lo, 512)
		a.SAddCoCiU32(sQs0Hi, sQs0Hi, rdna4.SImm(0))
		a.SAddCoU32Lit(sQs1Lo, sQs1Lo, 512)
		a.SAddCoCiU32(sQs1Hi, sQs1Hi, rdna4.SImm(0))
		a.SAddCoU32(sSc0Lo, sSc0Lo, rdna4.SImm(32))
		a.SAddCoCiU32(sSc0Hi, sSc0Hi, rdna4.SImm(0))
		a.SAddCoU32(sSc1Lo, sSc1Lo, rdna4.SImm(32))
		a.SAddCoCiU32(sSc1Hi, sSc1Hi, rdna4.SImm(0))
		a.SCmpLtU32(sB, sFull16)
		a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

		if maxT == 1 {
			a.SClause(3)
			a.GlobalLoadB128Ex(vX0+0, vXOff, sCurXLo, 0, thX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vX0+4, vXOff, sCurXLo, 16, thX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vX0+8, vXOff, sCurXLo, 32, thX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vX0+12, vXOff, sCurXLo, 48, thX, rdna4.ScopeCU)

			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("t1_skip_pref")
			emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
			a.Label("t1_skip_pref")

			a.VCvtF32F16E64(vCurD0, rdna4.VReg(vCurD0), false)
			a.VCvtF32F16E64(vCurD1, rdna4.VReg(vCurD1), false)

			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("t1_wait0")
			a.SWaitLoadCnt(4)
			a.SBranch("t1_wait_done")
			a.Label("t1_wait0")
			a.SWaitLoadCnt(0)
			a.Label("t1_wait_done")

			for w := range uint32(4) {
				emitDecodeWord(w)
				if w == 0 {
					a.VDualMulF32(vDot0a, rdna4.VReg(vR0+0), vX0+w*4+0, vDot0b, rdna4.VReg(vR0+1), vX0+w*4+1)
					a.VDualMulF32(vDot1a, rdna4.VReg(vR1+0), vX0+w*4+0, vDot1b, rdna4.VReg(vR1+1), vX0+w*4+1)
				} else {
					a.VDualFmacF32(vDot0a, rdna4.VReg(vR0+0), vX0+w*4+0, vDot0b, rdna4.VReg(vR0+1), vX0+w*4+1)
					a.VDualFmacF32(vDot1a, rdna4.VReg(vR1+0), vX0+w*4+0, vDot1b, rdna4.VReg(vR1+1), vX0+w*4+1)
				}
				a.VDualFmacF32(vDot0a, rdna4.VReg(vR0+2), vX0+w*4+2, vDot0b, rdna4.VReg(vR0+3), vX0+w*4+3)
				a.VDualFmacF32(vDot1a, rdna4.VReg(vR1+2), vX0+w*4+2, vDot1b, rdna4.VReg(vR1+3), vX0+w*4+3)
			}
			a.VDualAddF32(vDot0a, rdna4.VReg(vDot0a), vDot0b, vDot1a, rdna4.VReg(vDot1a), vDot1b)
			a.VDualFmacF32(0, rdna4.VReg(vCurD0), vDot0a, 1, rdna4.VReg(vCurD1), vDot1a)
		} else {
			a.VCvtF32F16E64(vCurD0, rdna4.VReg(vCurD0), false)
			a.VCvtF32F16E64(vCurD1, rdna4.VReg(vCurD1), false)

			emitLoad4Toks(vX0, 0, 0, "m_w0_g0")
			emitLoad4Toks(vX1, 0, 1, "m_w1_g0")
			emitDecodeWord(0)
			a.SWaitLoadCnt(0)
			emitFMA4Toks(vX0, 0, "m_w0_g0")

			emitLoad4Toks(vX0, 0, 2, "m_w2_g0")
			emitDecodeWord(1)
			emitFMA4Toks(vX1, 0, "m_w1_g0")

			a.SWaitLoadCnt(0)
			emitLoad4Toks(vX1, 0, 3, "m_w3_g0")
			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("bat_skip_pref")
			emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
			a.Label("bat_skip_pref")

			emitDecodeWord(2)
			emitFMA4Toks(vX0, 0, "m_w2_g0")

			emitDecodeWord(3)
			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("bat_wait0")
			a.SWaitLoadCnt(4)
			a.SBranch("bat_wait_done")
			a.Label("bat_wait0")
			a.SWaitLoadCnt(0)
			a.Label("bat_wait_done")
			emitFMA4Toks(vX1, 0, "m_w3_g0")

			if maxT > 4 {
				for w := range uint32(4) {
					emitDecodeWord(w)
					for tBase := uint32(4); tBase < uint32(maxT); tBase += 4 {
						emitLoad4Toks(vX0, tBase, w, fmt.Sprintf("f_w%d_g%d", w, tBase))
						a.SWaitLoadCnt(0)
						emitFMA4Toks(vX0, tBase, fmt.Sprintf("f_w%d_g%d", w, tBase))
					}
				}
			}
		}

		// Advance sCurX += 2048 B & loop if sHasNext != 0
		a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
		a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("tail_blocks")
		a.SWaitLoadCnt(0)
		a.SBranch("blk16_loop")
	}

	// =========================================================================
	// 4. Tail Blocks (sRem = nb & 15 != 0)
	// =========================================================================
	a.Label("tail_blocks")
	a.SCmpEqU32(sRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")

	a.SLshlB32(sTmp0, sRem, rdna4.SImm(1))
	a.VCmpGtU32(sTmp0, vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	emitLoad512(vCurQ0, vCurQ1, vCurD0, vCurD1)
	if maxT == 1 {
		a.SClause(3)
		a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 48)
	}
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(vCurD0, rdna4.VReg(vCurD0), false)
	a.VCvtF32F16E64(vCurD1, rdna4.VReg(vCurD1), false)
	if maxT == 1 {
		for w := range uint32(4) {
			emitDecodeWord(w)
			if w == 0 {
				a.VDualMulF32(vDot0a, rdna4.VReg(vR0+0), vX0+w*4+0, vDot0b, rdna4.VReg(vR0+1), vX0+w*4+1)
				a.VDualMulF32(vDot1a, rdna4.VReg(vR1+0), vX0+w*4+0, vDot1b, rdna4.VReg(vR1+1), vX0+w*4+1)
			} else {
				a.VDualFmacF32(vDot0a, rdna4.VReg(vR0+0), vX0+w*4+0, vDot0b, rdna4.VReg(vR0+1), vX0+w*4+1)
				a.VDualFmacF32(vDot1a, rdna4.VReg(vR1+0), vX0+w*4+0, vDot1b, rdna4.VReg(vR1+1), vX0+w*4+1)
			}
			a.VDualFmacF32(vDot0a, rdna4.VReg(vR0+2), vX0+w*4+2, vDot0b, rdna4.VReg(vR0+3), vX0+w*4+3)
			a.VDualFmacF32(vDot1a, rdna4.VReg(vR1+2), vX0+w*4+2, vDot1b, rdna4.VReg(vR1+3), vX0+w*4+3)
		}
		a.VDualAddF32(vDot0a, rdna4.VReg(vDot0a), vDot0b, vDot1a, rdna4.VReg(vDot1a), vDot1b)
		a.VDualFmacF32(0, rdna4.VReg(vCurD0), vDot0a, 1, rdna4.VReg(vCurD1), vDot1a)
	} else {
		for w := range uint32(4) {
			emitDecodeWord(w)
			for tBase := uint32(0); tBase < uint32(maxT); tBase += 4 {
				if dynamicT && tBase > 0 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(tBase))
					a.SCBranchSCC1(fmt.Sprintf("tail_w%d_done", w))
				}
				emitLoad4Toks(vX0, tBase, w, fmt.Sprintf("tail_w%d_g%d", w, tBase))
				a.SWaitLoadCnt(0)
				emitFMA4Toks(vX0, tBase, fmt.Sprintf("tail_w%d_g%d", w, tBase))
			}
			if dynamicT {
				a.Label(fmt.Sprintf("tail_w%d_done", w))
			}
		}
	}
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// =========================================================================
	// 5. Wave32 Reduction & Y Store
	// =========================================================================
	a.Label("reduce_store")
	emitStoreRow := func(rowSReg, accBase, accStride uint32, tag string) {
		a.SLshlB32(sTmp0, rowSReg, rdna4.SImm(2))
		for t := uint32(0); t < uint32(maxT); t++ {
			if dynamicT && t > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("%s_done", tag))
			}
			vReg := accBase + t*accStride
			rdna4.EmitWave32ReduceSumF32(a, vReg, vR0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMulF32(vReg, sScale, vReg)
			a.VMovB32(vR0, sTmp0)
			a.SCmpEqU32(sAccum, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("%s_ow_%d", tag, t))
			a.GlobalLoadB32(vR1, vR0, sYLo, 0)
			a.SWaitLoadCnt(0)
			a.VAddF32(vReg, rdna4.VReg(vReg), vR1)
			a.Label(fmt.Sprintf("%s_ow_%d", tag, t))
			a.GlobalStoreB32(vR0, vReg, sYLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			if t+1 < uint32(maxT) {
				a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
			}
		}
		if dynamicT {
			a.Label(fmt.Sprintf("%s_done", tag))
		}
	}

	if useSmemX {
		a.SCmpLtU32(sRow0, sRows)
		a.SCBranchSCC0("skip_r1_store")
		emitStoreRow(sRow0, 0, 2, "r0")
		a.SCmpLtU32(sRow1, sRows)
		a.SCBranchSCC0("skip_r1_store")
		emitStoreRow(sRow1, 1, 2, "r1")
	} else {
		emitStoreRow(sRow0, 0, 1, "r0")
		a.SCmpLtU32(sRow1, sRows)
		a.SCBranchSCC0("skip_r1_store")
		emitStoreRow(sRow1, uint32(maxT), 1, "r1")
	}
	a.Label("skip_r1_store")

	if rowsPerWave > 2 {
		a.SAddCoU32(sRow0, sRow0, rdna4.SImm(2))
		if useSmemX {
			a.SAddCoU32(sPIdx, sPIdx, rdna4.SImm(1))
			a.SCmpLtU32(sPIdx, rdna4.SImm(uint32(rowsPerWave/2)))
			a.SCBranchSCC0("q8_pairs_done")
			// If sRem != 0 (no cross-pair prefetch happened), set pointers & load b=0 for the new pair!
			a.SCmpEqU32(sRem, rdna4.SImm(0))
			a.SCBranchSCC1("pair_row_loop")
			a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
			a.SMinU32(sTmp0, sRow0, sRowsLast)
			a.SMulI32(sTmp1, sTmp0, sRowBytes)
			a.SMulHiU32(sTmp2, sTmp0, sRowBytes)
			a.SAddCoU32(sSc0Lo, sWLo, sTmp1)
			a.SAddCoCiU32(sSc0Hi, sWHi, sTmp2)
			a.SAddCoU32(sQs0Lo, sSc0Lo, sScaleBytes)
			a.SAddCoCiU32(sQs0Hi, sSc0Hi, rdna4.SImm(0))
			a.SMinU32(sTmp0, sRow1, sRowsLast)
			a.SMulI32(sTmp1, sTmp0, sRowBytes)
			a.SMulHiU32(sTmp2, sTmp0, sRowBytes)
			a.SAddCoU32(sSc1Lo, sWLo, sTmp1)
			a.SAddCoCiU32(sSc1Hi, sWHi, sTmp2)
			a.SAddCoU32(sQs1Lo, sSc1Lo, sScaleBytes)
			a.SAddCoCiU32(sQs1Hi, sSc1Hi, rdna4.SImm(0))
			a.SCmpEqU32(sFull16, rdna4.SImm(0))
			a.SCBranchSCC1("pair_row_loop")
			emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
			a.SWaitLoadCnt(0)
			a.SBranch("pair_row_loop")
			a.Label("q8_pairs_done")
		} else {
			a.SCmpLtU32(sRow0, sRowEnd)
			a.SCBranchSCC1("pair_row_loop")
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ8SoARaw(%s): %v", name, err))
	}

	fields := []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1}, // WAddr
		{Offset: 0x08, Size: 8, Kind: 1}, // XAddr
		{Offset: 0x10, Size: 8, Kind: 1}, // YAddr
		{Offset: 0x18, Size: 8, Kind: 1}, // LutAddr
		{Offset: 0x20, Size: 8, Kind: 1}, // Lut2Addr
		{Offset: 0x28, Size: 4, Kind: 2}, // Rows
		{Offset: 0x2C, Size: 4, Kind: 2}, // Cols
		{Offset: 0x30, Size: 4, Kind: 3}, // Scale
		{Offset: 0x34, Size: 4, Kind: 2}, // Accum
	}
	kSize := uint32(56)
	if dynamicT {
		fields = append(fields,
			rdna4.KernargField{Offset: 0x38, Size: 4, Kind: 2}, // BatchT
			rdna4.KernargField{Offset: 0x3C, Size: 4, Kind: 2}, // Pad
		)
		kSize = 64
	}

	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCount,
		SGPRCount:     48,
		LDSBytes:      ldsBytes,
		KernargSize:   kSize,
		MaxWGSize:     128,
		WGPModeZero:   true,
		Code:          words,
		KernargFields: fields,
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
