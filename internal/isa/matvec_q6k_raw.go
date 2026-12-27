package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ6KBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K MatVec kernel for fixed batchT (1..8), 100% compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/4), 1, 1), localX = 128 (4 waves, 1 row/wave).
// Uses 128-bit coalesced weight loads (420 B = 26x B128 + 1x B32 per 2-block pair)
// software-pipelined over per-wave LDS staging with zero workgroup barriers.
func BuildMatVecQ6KBatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	return buildMatVecQ6KRawCore(fmt.Sprintf("MatVecQ6K_B%d", batchT), 4, 1, batchT, false)
}

// BuildMatVecQ6KCoopV2RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K batched MatVec kernel for dynamic BatchT in 1..16, 100% compatible with
// MatVecCoopPushConst (64 B) and Grid = (ceil(Rows/(numWaves*rowsPerWave)), 1, 1), localX = numWaves*32.
// Replaces uncoalesced 16-bit FP16-WMMA loading with 128-bit coalesced software-pipelined
// Q6_K loads + full-precision F32 FMA (at <=16 tokens Q6_K is 100% GDDR6 bandwidth-bound).
func BuildMatVecQ6KCoopV2RawSpec(numWaves uint32, rowsPerWave uint32) rdna4.KernelSpec {
	return buildMatVecQ6KRawCore(fmt.Sprintf("MatVecQ6K_CoopV2_%dW_%dR", numWaves, rowsPerWave), int(numWaves), int(rowsPerWave), 16, true)
}

func buildMatVecQ6KRawCore(name string, numWaves, rowsPerWave, maxT int, dynamicT bool) rdna4.KernelSpec {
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
		sRow             = 18
		sRowEnd          = 19
		sRowLo, sRowHi   = 20, 21
		sCurXLo, sCurXHi = 22, 23
		sTokXLo, sTokXHi = 24, 25
		sRowBytes        = 26
		sNPairs          = 27
		sColsBytes       = 28
		sP               = 29
		sSubBase         = 30
		sNeg32           = 31
		sRowsBytes       = 32
		sHasNext         = 33
		sRowSkipBytes    = 34 // (numWaves - 1) * sRowBytes for contiguous wave row striding
		sPrefPending     = 35 // 1 once Pair420 prefetch has been issued in current pair_loop
	)

	// VGPR layout (all <= 96 VGPRs -> W/SM=16 full occupancy!):
	//   v[0 .. maxT-1]     : vAcc[0..maxT-1]
	//   b = maxT:
	//     b+0  .. b+3      : vPref[0..3] (global 128-bit weight prefetch)
	//     b+4  .. b+19     : vX0[0..15]  (4 x Vec4F32 for token t)
	//     b+20 .. b+35     : vQ[0..15]   (decoded Q6_K floats; also holds 3x B64 raw LDS loads before decode)
	//     b+36 .. b+39     : vSc[0..3]   (d*sc0, d*sc2, d*sc4, d*sc6)
	//     b+40 .. b+47     : invariants  (vLdOff, vSmWr, vQl0Rd, vQhRd, vScRd, vDRd, vAlignSh, vXOff)
	//     b+48 .. b+55     : temps       (vQl0W, vQl32W, vQhW, vD, vS0, vS1, vS2, vS3)
	//     b+56 .. b+71     : vX1[0..15]  (ping-pong 4 x Vec4F32 for token t+1 when maxT > 1; total <= 88 VGPRs!)
	b := uint32(maxT)
	vPref := b + 0
	vX0 := b + 4
	vQ := b + 20
	vSc := b + 36
	vLdOff := b + 40
	vSmWr := b + 41
	vQl0Rd := b + 42
	vQhRd := b + 43
	vScRd := b + 44
	vDRd := b + 45
	vAlignSh := b + 46
	vXOff := b + 47
	vQl0W := b + 48
	vQl32W := b + 49
	vQhW := b + 50
	vD := b + 51
	vS0 := b + 52
	vS1 := b + 53
	vS2 := b + 54
	vS3 := b + 55
	vX1 := b + 56

	totalV := b + 56
	if maxT > 1 {
		totalV = b + 72
	}
	vgprCount := ((totalV + 7) / 8) * 8
	ldsBytes := uint32(numWaves) * 432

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

	// Extract wave subID (uniform across Wave32!) into sSubID, lane into vS0
	a.VLshrrevB32(vS1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS1, rdna4.SImm(0))
	a.VAndB32(vS0, rdna4.SImm(31), 0) // vS0 = lane (0..31)

	// sRow = wgIdX * (numWaves * rowsPerWave) + sSubID (interleaved across waves -> contiguous GDDR6 rows!)
	wgRows := uint32(numWaves * rowsPerWave)
	a.SMulI32Lit(sRowEnd, 2, wgRows)
	a.SAddCoU32(sRow, sRowEnd, sSubID)
	a.SCmpGeU32(sRow, sRows)
	a.SCBranchSCC1("early_exit")

	a.SAddCoU32(sRowEnd, sRowEnd, rdna4.SImm(wgRows))
	a.SMinU32(sRowEnd, sRowEnd, sRows)

	a.SLshrB32(sNPairs, sCols, rdna4.SImm(9))
	a.SCmpEqU32(sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sTmp0, sCols, rdna4.SImm(8))
	a.SMulI32Lit(sRowBytes, sTmp0, 210)
	if rowsPerWave > 1 && numWaves > 1 {
		a.SMulI32Lit(sRowSkipBytes, sRowBytes, uint32(numWaves-1))
	}
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SMovB32Lit(sNeg32, 0xC2000000) // -32.0f

	// sRowLo/Hi = WAddr + uint64(sRow) * uint64(sRowBytes)
	a.SMulI32(sTmp0, sRow, sRowBytes)
	a.SMulHiU32(sTmp1, sRow, sRowBytes)
	a.SAddCoU32(sRowLo, sWLo, sTmp0)
	a.SAddCoCiU32(sRowHi, sWHi, sTmp1)

	// sSubBase = sSubID * 432
	a.SMulI32Lit(sSubBase, sSubID, 432)

	// 2. Precompute per-lane invariant byte offsets (from vS0 = lane):
	a.VLshlrevB32(vLdOff, rdna4.SImm(4), vS0)
	a.VAddNcU32(vSmWr, sSubBase, vLdOff)

	// bLane(vS1) = lane>>4, half(vQl0W) = (lane>>3)&1, g4(vQl32W) = lane&7, is(vQhW) = g4>>2
	a.VLshrrevB32(vS1, rdna4.SImm(4), vS0)
	a.VLshrrevB32(vQl0W, rdna4.SImm(3), vS0)
	a.VAndB32(vQl0W, rdna4.SImm(1), vQl0W)
	a.VAndB32(vQl32W, rdna4.SImm(7), vS0)
	a.VLshrrevB32(vQhW, rdna4.SImm(2), vQl32W)

	a.VLshlrevB32(vAlignSh, rdna4.SImm(4), vS1)
	a.VMulLoU32Lit(vD, rdna4.VReg(vS1), 210) // bByte = bLane * 210

	// vQl0Rd = sSubBase + ((bByte + half*64 + g4*4) & ~3)
	a.VLshlrevB32(vS2, rdna4.SImm(6), vQl0W)
	a.VLshlrevB32(vS3, rdna4.SImm(2), vQl32W)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vS3)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vD)
	a.VAndB32Lit(vS2, 0xFFFFFFFC, vS2)
	a.VAddNcU32(vQl0Rd, sSubBase, vS2)

	// vQhRd = sSubBase + ((bByte + 128 + half*32 + g4*4) & ~3)
	a.VLshlrevB32(vS2, rdna4.SImm(5), vQl0W)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vS3)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vD)
	a.VAddNcU32Lit(vS2, 128, vS2)
	a.VAndB32Lit(vS2, 0xFFFFFFFC, vS2)
	a.VAddNcU32(vQhRd, sSubBase, vS2)

	// vScRd = sSubBase + bByte + 192 + half*8 + is
	a.VLshlrevB32(vS2, rdna4.SImm(3), vQl0W)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vQhW)
	a.VAddNcU32(vS2, rdna4.VReg(vS2), vD)
	a.VAddNcU32Lit(vS2, 192, vS2)
	a.VAddNcU32(vScRd, sSubBase, vS2)

	// vDRd = sSubBase + bByte + 208
	a.VAddNcU32Lit(vDRd, 208, vD)
	a.VAddNcU32(vDRd, sSubBase, vDRd)

	// vXOff = bLane*1024 + half*512 + g4*16
	a.VLshlrevB32(vXOff, rdna4.SImm(10), vS1)
	a.VLshlrevB32(vS2, rdna4.SImm(9), vQl0W)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vS2)
	a.VLshlrevB32(vS2, rdna4.SImm(4), vQl32W)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vS2)

	emitLoadPair420 := func() {
		a.SMovB32Lit(rdna4.RegExecLo, 0x03FFFFFF)
		a.GlobalLoadB128Ex(vPref, vLdOff, sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SMovB32Lit(rdna4.RegExecLo, 0x04000000)
		a.GlobalLoadB32Ex(vPref, vLdOff, sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	emitStorePair420 := func() {
		a.SMovB32Lit(rdna4.RegExecLo, 0x03FFFFFF)
		a.DSStoreB128(vSmWr, vPref, 0)
		a.SMovB32Lit(rdna4.RegExecLo, 0x04000000)
		a.DSStoreB32(vSmWr, vPref, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	// =========================================================================
	// 3. Outer Row Loop (prologue p=0 issued ONCE before row_loop; row r+1 p=0 prefetched at end of row r!)
	// =========================================================================
	emitLoadPair420()
	a.SWaitLoadCnt(0)
	emitStorePair420()
	a.SWaitDSCnt(0)

	a.Label("row_loop")
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sP, rdna4.SImm(0))
	for t := uint32(0); t < uint32(maxT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	// =========================================================================
	// 4. Inner Software-Pipelined Pair Loop (p = 0 .. sNPairs-1)
	// =========================================================================
	a.Label("pair_loop")
	// 4a. Issue X[0] (and X[1] into vX1 when BatchT > 1!) FIRST (oldest in FIFO -> hit L0/L1!)
	a.SClause(3)
	a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 128)
	a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 256)
	a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 384)
	if maxT > 1 {
		a.SMovB32(sTokXLo, sCurXLo)
		a.SMovB32(sTokXHi, sCurXHi)
		if dynamicT {
			a.SCmpLeU32(sBatchT, rdna4.SImm(1))
			a.SCBranchSCC1("skip_x1_pre")
		}
		a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
		a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(vX1+0, vXOff, sTokXLo, 0)
		a.GlobalLoadB128(vX1+4, vXOff, sTokXLo, 128)
		a.GlobalLoadB128(vX1+8, vXOff, sTokXLo, 256)
		a.GlobalLoadB128(vX1+12, vXOff, sTokXLo, 384)
		if dynamicT {
			a.Label("skip_x1_pre")
		}
	}

	// 4b. Advance sP & sRowLo/Hi; decide sHasNext (1=next pair same row, 2=next row p=0, 0=none).
	//     Crucially, for BatchT >= 3 we DEFER issuing emitLoadPair420() until right after the last X[t]
	//     load is issued, so SWaitLoadCnt(0) on X[t] NEVER stalls on GDDR6 weight prefetch!
	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sRowLo, sRowLo, 420)
	a.SAddCoCiU32(sRowHi, sRowHi, rdna4.SImm(0))
	a.SCmpLtU32(sP, sNPairs)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if rowsPerWave > 1 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("has_next_done")
		a.SAddCoU32(sTmp0, sRow, rdna4.SImm(uint32(numWaves)))
		a.SCmpLtU32(sTmp0, sRowEnd)
		a.SCBranchSCC0("has_next_done")
		if numWaves > 1 {
			a.SAddCoU32(sRowLo, sRowLo, sRowSkipBytes)
			a.SAddCoCiU32(sRowHi, sRowHi, rdna4.SImm(0))
		}
		a.SMovB32(sHasNext, rdna4.SImm(2)) // 2 = next interleaved row's p=0!
		a.Label("has_next_done")
	}

	// If BatchT <= 2 (so no further X loads will follow), issue Pair420 prefetch RIGHT NOW!
	a.SMovB32(sPrefPending, rdna4.SImm(0))
	if maxT <= 2 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_pref_early")
		emitLoadPair420()
		a.SMovB32(sPrefPending, rdna4.SImm(1))
		a.Label("skip_pref_early")
	} else {
		if dynamicT {
			a.SCmpLeU32(sBatchT, rdna4.SImm(2))
			a.SCBranchSCC0("skip_pref_early")
		} else {
			a.SBranch("skip_pref_early")
		}
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_pref_early")
		emitLoadPair420()
		a.SMovB32(sPrefPending, rdna4.SImm(1))
		a.Label("skip_pref_early")
	}

	// 4c. Read all pair p Q6_K operands from per-wave LDS in one burst (uses vQ[0:5] temporarily)
	a.SClause(7)
	a.DSLoadB64(vQ+0, vQl0Rd, 0)
	a.DSLoadB64(vQ+2, vQl0Rd, 32)
	a.DSLoadB64(vQ+4, vQhRd, 0)
	a.DSLoadI8(vSc+0, vScRd, 0)
	a.DSLoadI8(vSc+1, vScRd, 2)
	a.DSLoadI8(vSc+2, vScRd, 4)
	a.DSLoadI8(vSc+3, vScRd, 6)
	a.DSLoadU16(vD, vDRd, 0)
	a.SWaitDSCnt(0)

	// Align 32-bit packed ql0, ql32, qh words (shift=0 for even block, 16 for odd block)
	a.VAlignBitB32(vQl0W, rdna4.VReg(vQ+1), rdna4.VReg(vQ+0), rdna4.VReg(vAlignSh))
	a.VAlignBitB32(vQl32W, rdna4.VReg(vQ+3), rdna4.VReg(vQ+2), rdna4.VReg(vAlignSh))
	a.VAlignBitB32(vQhW, rdna4.VReg(vQ+5), rdna4.VReg(vQ+4), rdna4.VReg(vAlignSh))

	// Convert d & scales: vSc[i] = d * float(sc_i)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	for i := uint32(0); i < 4; i++ {
		a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
	}
	for i := uint32(0); i < 4; i++ {
		a.VMulF32(vSc+i, rdna4.VReg(vD), vSc+i)
	}

	// Decode all 16 Q6_K weights into vQ[0..15] (exact integers -32..31!).
	// For dynamicT (CoopFP16V2), pack exact integer weights into 8 FP16x2 VGPRs vQ[0..7] (ZERO weight loss!)
	// and use native VDot2F32F16 (cuts dot FMAs in HALF while freeing vQ[8..15] for X packing scratch!).
	for k := uint32(0); k < 4; k++ {
		sh := k * 8
		a.VBfeU32(vS0, rdna4.VReg(vQl0W), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(vS1, rdna4.VReg(vQl32W), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(vS2, rdna4.VReg(vQhW), rdna4.SImm(sh), rdna4.SImm(8))

		a.VAndB32(vS3, rdna4.SImm(15), vS0)
		a.VAndB32(vD, rdna4.SImm(3), vS2)
		a.VLshlAddU32(vS3, rdna4.VReg(vD), rdna4.SImm(4), rdna4.VReg(vS3))
		a.VCvtF32U32(vQ+0+k, rdna4.VReg(vS3))
		a.VAddF32(vQ+0+k, sNeg32, vQ+0+k)

		a.VAndB32(vS3, rdna4.SImm(15), vS1)
		a.VBfeU32(vD, rdna4.VReg(vS2), rdna4.SImm(2), rdna4.SImm(2))
		a.VLshlAddU32(vS3, rdna4.VReg(vD), rdna4.SImm(4), rdna4.VReg(vS3))
		a.VCvtF32U32(vQ+4+k, rdna4.VReg(vS3))
		a.VAddF32(vQ+4+k, sNeg32, vQ+4+k)

		a.VLshrrevB32(vS3, rdna4.SImm(4), vS0)
		a.VBfeU32(vD, rdna4.VReg(vS2), rdna4.SImm(4), rdna4.SImm(2))
		a.VLshlAddU32(vS3, rdna4.VReg(vD), rdna4.SImm(4), rdna4.VReg(vS3))
		a.VCvtF32U32(vQ+8+k, rdna4.VReg(vS3))
		a.VAddF32(vQ+8+k, sNeg32, vQ+8+k)

		a.VLshrrevB32(vS3, rdna4.SImm(4), vS1)
		a.VLshrrevB32(vD, rdna4.SImm(6), vS2)
		a.VLshlAddU32(vS3, rdna4.VReg(vD), rdna4.SImm(4), rdna4.VReg(vS3))
		a.VCvtF32U32(vQ+12+k, rdna4.VReg(vS3))
		a.VAddF32(vQ+12+k, sNeg32, vQ+12+k)
	}
	if dynamicT {
		for p := uint32(0); p < 8; p++ {
			a.VCvtPkRtzF16F32(vQ+p, rdna4.VReg(vQ+p*2+0), vQ+p*2+1)
		}
	}

	// Wait ONLY for X[0] (& X[1] if preloaded), keeping Pair420 in flight if already issued!
	a.SCmpEqU32(sPrefPending, rdna4.SImm(0))
	a.SCBranchSCC1("wait_x0_last")
	a.SWaitLoadCnt(2)
	a.SBranch("wait_x0_done")
	a.Label("wait_x0_last")
	a.SWaitLoadCnt(0)
	a.Label("wait_x0_done")

	emitDotToken := func(t uint32, vXSrc uint32) {
		if dynamicT {
			// Pack 16 F32 X values into vQ[8..15] (free!) & compute 4 quadrants via 8x VDot2F32F16!
			for p := uint32(0); p < 8; p++ {
				a.VCvtPkRtzF16F32(vQ+8+p, rdna4.VReg(vXSrc+p*2+0), vXSrc+p*2+1)
			}
			a.VMovB32(vS0, rdna4.SImm(0))
			a.VMovB32(vS1, rdna4.SImm(0))
			a.VMovB32(vS2, rdna4.SImm(0))
			a.VMovB32(vS3, rdna4.SImm(0))
			a.VDot2F32F16(vS0, rdna4.VReg(vQ+0), rdna4.VReg(vQ+8), rdna4.VReg(vS0))
			a.VDot2F32F16(vS1, rdna4.VReg(vQ+2), rdna4.VReg(vQ+10), rdna4.VReg(vS1))
			a.VDot2F32F16(vS2, rdna4.VReg(vQ+4), rdna4.VReg(vQ+12), rdna4.VReg(vS2))
			a.VDot2F32F16(vS3, rdna4.VReg(vQ+6), rdna4.VReg(vQ+14), rdna4.VReg(vS3))
			a.VDot2F32F16(vS0, rdna4.VReg(vQ+1), rdna4.VReg(vQ+9), rdna4.VReg(vS0))
			a.VDot2F32F16(vS1, rdna4.VReg(vQ+3), rdna4.VReg(vQ+11), rdna4.VReg(vS1))
			a.VDot2F32F16(vS2, rdna4.VReg(vQ+5), rdna4.VReg(vQ+13), rdna4.VReg(vS2))
			a.VDot2F32F16(vS3, rdna4.VReg(vQ+7), rdna4.VReg(vQ+15), rdna4.VReg(vS3))
			a.VFmacF32(t, rdna4.VReg(vSc+0), vS0)
			a.VFmacF32(t, rdna4.VReg(vSc+1), vS1)
			a.VFmacF32(t, rdna4.VReg(vSc+2), vS2)
			a.VFmacF32(t, rdna4.VReg(vSc+3), vS3)
			return
		}
		a.VMulF32(vS0, rdna4.VReg(vQ+0), vXSrc+0)
		a.VMulF32(vS1, rdna4.VReg(vQ+4), vXSrc+4)
		a.VMulF32(vS2, rdna4.VReg(vQ+8), vXSrc+8)
		a.VMulF32(vS3, rdna4.VReg(vQ+12), vXSrc+12)
		for k := uint32(1); k < 4; k++ {
			a.VFmacF32(vS0, rdna4.VReg(vQ+0+k), vXSrc+0+k)
			a.VFmacF32(vS1, rdna4.VReg(vQ+4+k), vXSrc+4+k)
			a.VFmacF32(vS2, rdna4.VReg(vQ+8+k), vXSrc+8+k)
			a.VFmacF32(vS3, rdna4.VReg(vQ+12+k), vXSrc+12+k)
		}
		a.VFmacF32(t, rdna4.VReg(vSc+0), vS0)
		a.VFmacF32(t, rdna4.VReg(vSc+1), vS1)
		a.VFmacF32(t, rdna4.VReg(vSc+2), vS2)
		a.VFmacF32(t, rdna4.VReg(vSc+3), vS3)
	}

	// Token 0 dot product (always executed; vX0 ready; vX1 already holds token 1 if BatchT >= 2!)
	emitDotToken(0, vX0)

	// Tokens 1 .. maxT-1: ping-pong X loads BEFORE Pair420; issue Pair420 RIGHT AFTER the last X[BatchT-1]
	// load so SWaitLoadCnt(2) waits ONLY for X while Pair420 overlaps the last 2 tokens!
	if maxT > 1 {
		if dynamicT {
			a.SCmpLeU32(sBatchT, rdna4.SImm(1))
			a.SCBranchSCC1("toks_done")
		}
		for t := uint32(1); t < uint32(maxT); t++ {
			curX, nxtX := vX1, vX0
			if t&1 == 0 {
				curX, nxtX = vX0, vX1
			}
			// Wait for curX (for t>=2; t==1 already arrived before token 0).
			// If Pair420 was already issued right after the last X, use SWaitLoadCnt(2) to keep it in flight!
			if t >= 2 {
				a.SCmpEqU32(sPrefPending, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("wt_x0_%d", t))
				a.SWaitLoadCnt(2)
				a.SBranch(fmt.Sprintf("wt_xd_%d", t))
				a.Label(fmt.Sprintf("wt_x0_%d", t))
				a.SWaitLoadCnt(0)
				a.Label(fmt.Sprintf("wt_xd_%d", t))
			}
			// Issue X[t+1] into nxtX (now free because token t-1 already consumed nxtX!)
			if int(t+1) < maxT {
				if dynamicT {
					a.SCmpLeU32(sBatchT, rdna4.SImm(t+1))
					a.SCBranchSCC1(fmt.Sprintf("skip_xpre_%d", t))
				}
				a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
				a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
				a.SClause(3)
				a.GlobalLoadB128(nxtX+0, vXOff, sTokXLo, 0)
				a.GlobalLoadB128(nxtX+4, vXOff, sTokXLo, 128)
				a.GlobalLoadB128(nxtX+8, vXOff, sTokXLo, 256)
				a.GlobalLoadB128(nxtX+12, vXOff, sTokXLo, 384)
				// If t+1 is the LAST token (t+2 == sBatchT) and sHasNext != 0, issue Pair420 NOW!
				if dynamicT {
					a.SCmpEqU32(sBatchT, rdna4.SImm(t+2))
					a.SCBranchSCC0(fmt.Sprintf("skip_xpre_%d", t))
				} else if int(t+2) != maxT {
					a.SBranch(fmt.Sprintf("skip_xpre_%d", t))
				}
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("skip_xpre_%d", t))
				emitLoadPair420()
				a.SMovB32(sPrefPending, rdna4.SImm(1))
				a.Label(fmt.Sprintf("skip_xpre_%d", t))
			}
			emitDotToken(t, curX)
			if dynamicT && int(t+1) < maxT {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t+1))
				a.SCBranchSCC1("toks_done")
			}
		}
		if dynamicT {
			a.Label("toks_done")
		}
	}

	// Commit prefetched pair (if sHasNext == 1: same row; if sHasNext == 2: next row's p=0!)
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitStorePair420()
	a.SWaitDSCnt(0)
	a.SCmpEqU32(sHasNext, rdna4.SImm(1))
	a.SCBranchSCC0("pair_done")
	a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	// =========================================================================
	// 5. Wave32 Reduction & Y Store for current sRow
	// =========================================================================
	a.SLshlB32(sTmp0, sRow, rdna4.SImm(2)) // yOff = sRow * 4
	for t := uint32(0); t < uint32(maxT); t++ {
		if dynamicT && t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_toks_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, t, vS0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1)) // lane 0 only
		a.VMulF32(t, sScale, t)
		a.VMovB32(vS0, sTmp0) // vS0 = byte offset in Y
		a.SCmpEqU32(sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", t))
		a.GlobalLoadB32(vS1, vS0, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(t, rdna4.VReg(t), vS1)
		a.Label(fmt.Sprintf("st_ow_%d", t))
		a.GlobalStoreB32(vS0, t, sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < uint32(maxT) {
			a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
		}
	}
	if dynamicT {
		a.Label("epilog_toks_done")
	}

	if rowsPerWave > 1 {
		a.SAddCoU32(sRow, sRow, rdna4.SImm(uint32(numWaves)))
		a.SCmpLtU32(sRow, sRowEnd)
		a.SCBranchSCC1("row_loop")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ6KRaw(%s): %v", name, err))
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
		MaxWGSize:     uint32(numWaves * 32),
		WGPModeZero: true,
		Code:          words,
		KernargFields: fields,
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
