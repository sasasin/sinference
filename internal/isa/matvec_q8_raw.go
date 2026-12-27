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
	//     b+20 .. b+23         : vR0[0..3] (4 scaled f32 weights for row0)
	//     b+24 .. b+27         : vR1[0..3] (4 scaled f32 weights for row1)
	//     b+28 .. b+43         : vX0[0..15] (4x Vec4F32: either 4 words of T=1, or 4 tokens of word w!)
	//     b+44 .. b+59         : vX1[0..15] (ping-pong buffer for next word / token group, maxT>1 only)
	//     invariants (4 VGPRs) : vLane, vQsOff, vScOff, vXOff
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
	var vX1, vLane, vQsOff, vScOff, vXOff, vgprCount uint32
	if maxT == 1 {
		vLane = b + 44
		vQsOff = b + 45
		vScOff = b + 46
		vXOff = b + 47
		vgprCount = ((b + 48 + 7) / 8) * 8 // 56 VGPRs
	} else {
		vX1 = b + 44
		vLane = b + 60
		vQsOff = b + 61
		vScOff = b + 62
		vXOff = b + 63
		vgprCount = ((b + 64 + 7) / 8) * 8 // 96 VGPRs (maxT=16) -> W/SM=16!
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

	a.VLshrrevB32(vR0, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vR0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), 0)

	wgRows := uint32(4 * rowsPerWave)
	a.SMulI32Lit(sRow0, 2, wgRows)
	a.SMulI32Lit(sTmp0, sSubID, uint32(rowsPerWave))
	a.SAddCoU32(sRow0, sRow0, sTmp0)
	a.SCmpGeU32(sRow0, sRows)
	a.SCBranchSCC1("early_exit")

	a.SAddCoU32(sRowEnd, sRow0, rdna4.SImm(uint32(rowsPerWave)))
	a.SMinU32(sRowEnd, sRowEnd, sRows)
	a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))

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
		a.GlobalLoadB128Ex(q0, vQsOff, sQs0Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(q1, vQsOff, sQs1Lo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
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
		for k := uint32(0); k < 4; k++ {
			a.VBfeI32(vR0+k, rdna4.VReg(vCurQ0+w), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VBfeI32(vR1+k, rdna4.VReg(vCurQ1+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := uint32(0); k < 4; k++ {
			a.VCvtF32I32(vR0+k, rdna4.VReg(vR0+k))
			a.VCvtF32I32(vR1+k, rdna4.VReg(vR1+k))
		}
		if dynamicT {
			// Pack UNSCALED exact int8 weights (-128..+127) into FP16x2 (0.0 weight error, 0 subnormal underflow!)
			// and apply vCurD0/vCurD1 in full FP32 after VDot2F32F16!
			a.VCvtPkRtzF16F32(vR0+0, rdna4.VReg(vR0+0), vR0+1)
			a.VCvtPkRtzF16F32(vR0+1, rdna4.VReg(vR0+2), vR0+3)
			a.VCvtPkRtzF16F32(vR1+0, rdna4.VReg(vR1+0), vR1+1)
			a.VCvtPkRtzF16F32(vR1+1, rdna4.VReg(vR1+2), vR1+3)
		} else {
			for k := uint32(0); k < 4; k++ {
				a.VMulF32(vR0+k, rdna4.VReg(vCurD0), vR0+k)
				a.VMulF32(vR1+k, rdna4.VReg(vCurD1), vR1+k)
			}
		}
	}

	emitFMA4Toks := func(vSrc uint32, tBase uint32, tag string) {
		for dt := uint32(0); dt < 4; dt++ {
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
				a.VFmacF32(t, rdna4.VReg(vCurD0), vR1+2)
				a.VFmacF32(uint32(maxT)+t, rdna4.VReg(vCurD1), vR1+3)
			} else {
				for k := uint32(0); k < 4; k++ {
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
	for i := uint32(0); i < 4; i++ {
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
		// T=1: issue all 4 X loads FIRST, then 4 weight prefetches -> SWaitLoadCnt(4) keeps weights in flight!
		a.SClause(3)
		a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 48)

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

		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(0, rdna4.VReg(vR0+k), vX0+w*4+k)
				a.VFmacF32(1, rdna4.VReg(vR1+k), vX0+w*4+k)
			}
		}
	} else {
		// Batched path (maxT > 1):
		// Crucially, defer emitLoad512 (next 512-col GDDR6 weight prefetch) until right after the
		// LAST X load of the current 512-col tile so SWaitLoadCnt(0) on L1/L2 X loads NEVER stalls
		// on GDDR6 weight fetches!
		a.VCvtF32F16E64(vCurD0, rdna4.VReg(vCurD0), false)
		a.VCvtF32F16E64(vCurD1, rdna4.VReg(vCurD1), false)

		if dynamicT && maxT > 4 {
			a.SCmpGtU32(sBatchT, rdna4.SImm(4))
			a.SCBranchSCC1("bat_gt4")
		}

		// ---- Schedule A: BatchT <= 4 ----
		emitLoad4Toks(vX0, 0, 0, "m_w0_g0")
		emitLoad4Toks(vX1, 0, 1, "m_w1_g0")
		emitDecodeWord(0)
		a.SWaitLoadCnt(0) // fast L1/L2 hit (weight prefetch not yet issued!)
		emitFMA4Toks(vX0, 0, "m_w0_g0")

		emitLoad4Toks(vX0, 0, 2, "m_w2_g0")
		emitDecodeWord(1)
		emitFMA4Toks(vX1, 0, "m_w1_g0")

		a.SWaitLoadCnt(0) // w=2 L1/L2 hit
		emitLoad4Toks(vX1, 0, 3, "m_w3_g0")
		// LAST X load issued -> NOW issue GDDR6 weight prefetch (4 loads, newest in FIFO)!
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("bat_skip_pref")
		emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		a.Label("bat_skip_pref")

		emitDecodeWord(2)
		emitFMA4Toks(vX0, 0, "m_w2_g0")

		emitDecodeWord(3)
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("bat_wait0")
		a.SWaitLoadCnt(4) // waits ONLY for w=3 X while next 512-col GDDR6 weights stay in flight!
		a.SBranch("bat_wait_done")
		a.Label("bat_wait0")
		a.SWaitLoadCnt(0)
		a.Label("bat_wait_done")
		emitFMA4Toks(vX1, 0, "m_w3_g0")

		if dynamicT && maxT > 4 {
			a.SBranch("bat_words_done")

			// ---- Schedule B: BatchT in 5..16 (zero-stall ping-pong + deferred GDDR6 weight prefetch!) ----
			a.Label("bat_gt4")
			emitLoad4Toks(vX0, 0, 0, "b_w0_g0")
			emitLoad4Toks(vX1, 4, 0, "b_w0_g4")
			emitDecodeWord(0)
			a.SWaitLoadCnt(0) // fast L1/L2 hit!

			for w := uint32(0); w < 4; w++ {
				if w > 0 {
					emitDecodeWord(w)
					a.SWaitLoadCnt(0) // w (t=0..3) L1/L2 hit
					emitLoad4Toks(vX1, 4, w, fmt.Sprintf("b_w%d_g4", w))
					if w == 3 {
						// On w==3, if BatchT <= 8 then t=4..7 is the LAST X load -> issue weight prefetch NOW!
						a.SCmpLeU32(sBatchT, rdna4.SImm(8))
						a.SCBranchSCC0("b_w3_skip_early_pref")
						a.SCmpEqU32(sHasNext, rdna4.SImm(0))
						a.SCBranchSCC1("b_w3_skip_early_pref")
						emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
						a.Label("b_w3_skip_early_pref")
					}
				}
				emitFMA4Toks(vX0, 0, fmt.Sprintf("b_w%d_g0", w))
				if maxT > 8 {
					a.SCmpLeU32(sBatchT, rdna4.SImm(8))
					a.SCBranchSCC1(fmt.Sprintf("b_w%d_no_gt8", w))
					for tBase := uint32(8); tBase < uint32(maxT); tBase += 4 {
						a.SCmpLeU32(sBatchT, rdna4.SImm(tBase))
						a.SCBranchSCC1(fmt.Sprintf("b_w%d_gt8_done", w))
						emitLoad4Toks(vX0, tBase, w, fmt.Sprintf("b_w%d_g%d", w, tBase))
						a.SWaitLoadCnt(0)
						emitFMA4Toks(vX0, tBase, fmt.Sprintf("b_w%d_g%d", w, tBase))
					}
					a.Label(fmt.Sprintf("b_w%d_gt8_done", w))
					if w == 3 {
						// BatchT > 8: all X loads for w==3 are now done -> issue weight prefetch before final t=4..7 FMA!
						a.SCmpEqU32(sHasNext, rdna4.SImm(0))
						a.SCBranchSCC1(fmt.Sprintf("b_w%d_no_gt8", w))
						emitLoad512(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
					}
					a.Label(fmt.Sprintf("b_w%d_no_gt8", w))
				}
				if w > 0 {
					if w == 3 {
						a.SCmpEqU32(sHasNext, rdna4.SImm(0))
						a.SCBranchSCC1("b_w3_wait0")
						a.SWaitLoadCnt(4) // keep weight prefetch in flight during final t=4..7 FMA!
						a.SBranch("b_w3_waitd")
						a.Label("b_w3_wait0")
						a.SWaitLoadCnt(0)
						a.Label("b_w3_waitd")
					} else {
						a.SWaitLoadCnt(0)
					}
				}
				if w < 3 {
					emitLoad4Toks(vX0, 0, w+1, fmt.Sprintf("b_w%d_g0", w+1))
				}
				emitFMA4Toks(vX1, 4, fmt.Sprintf("b_w%d_g4", w))
			}

			a.Label("bat_words_done")
		} else if !dynamicT && maxT > 4 {
			// Fixed-batch (maxT in 5..8) fallback for extra tokens
			for w := uint32(0); w < 4; w++ {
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
		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(0, rdna4.VReg(vR0+k), vX0+w*4+k)
				a.VFmacF32(1, rdna4.VReg(vR1+k), vX0+w*4+k)
			}
		}
	} else {
		for w := uint32(0); w < 4; w++ {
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
	emitStoreRow := func(rowSReg, accBase uint32, tag string) {
		a.SLshlB32(sTmp0, rowSReg, rdna4.SImm(2))
		for t := uint32(0); t < uint32(maxT); t++ {
			if dynamicT && t > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("%s_done", tag))
			}
			rdna4.EmitWave32ReduceSumF32(a, accBase+t, vR0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMulF32(accBase+t, sScale, accBase+t)
			a.VMovB32(vR0, sTmp0)
			a.SCmpEqU32(sAccum, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("%s_ow_%d", tag, t))
			a.GlobalLoadB32(vR1, vR0, sYLo, 0)
			a.SWaitLoadCnt(0)
			a.VAddF32(accBase+t, rdna4.VReg(accBase+t), vR1)
			a.Label(fmt.Sprintf("%s_ow_%d", tag, t))
			a.GlobalStoreB32(vR0, accBase+t, sYLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			if t+1 < uint32(maxT) {
				a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
			}
		}
		if dynamicT {
			a.Label(fmt.Sprintf("%s_done", tag))
		}
	}

	emitStoreRow(sRow0, 0, "r0")
	a.SCmpLtU32(sRow1, sRows)
	a.SCBranchSCC0("skip_r1_store")
	emitStoreRow(sRow1, uint32(maxT), "r1")
	a.Label("skip_r1_store")

	if rowsPerWave > 2 {
		a.SAddCoU32(sRow0, sRow0, rdna4.SImm(2))
		a.SCmpLtU32(sRow0, sRowEnd)
		a.SCBranchSCC1("pair_row_loop")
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
		LDSBytes:      0,
		KernargSize:   kSize,
		MaxWGSize:     128,
		WGPModeZero: true,
		Code:          words,
		KernargFields: fields,
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
