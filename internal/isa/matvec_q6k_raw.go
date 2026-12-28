package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ6KBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K Block-Local 128-bit SoA MatVec kernel for fixed batchT (1..8), compatible with
// MatVecPushConst (56 B) and Grid = (ceil(Rows/4), 1, 1), localX = 128 (4 waves, 1 row/wave).
// 1.000x GDDR6 cache-line efficiency, single 64-bit ptr/row, default L0/L1 cache, zero LDS, zero SLoad.
func BuildMatVecQ6KBatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	return buildMatVecQ6K1RRawCore(fmt.Sprintf("MatVecQ6K_B%d", batchT), batchT)
}

// BuildMatVecQ6KT1FastSpec emits a high-bandwidth T=1 exact-FP32 Q6_K Block-Local 128-bit SoA
// MatVec kernel processing 2 SIMULTANEOUS rows per wave per pass (rowsPerWave = 4 -> 16R/WG,
// rowsPerWave = 8 -> 32R/WG), zero weight LDS, zero SLoad, default L0/L1 cache, VGPR=64, SGPR=40.
func BuildMatVecQ6KT1FastSpec(rowsPerWave int) rdna4.KernelSpec {
	if rowsPerWave < 2 || rowsPerWave%2 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KT1FastSpec: rowsPerWave=%d must be even >= 2", rowsPerWave))
	}
	return buildMatVecQ6K2RT1RawCore(fmt.Sprintf("MatVecQ6K_T1_%dR", 4*rowsPerWave), rowsPerWave)
}

// BuildMatVecQ6KCoopV2RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K Block-Local 128-bit SoA batched MatVec kernel for dynamic BatchT in 1..8, compatible with
// MatVecCoopPushConst (64 B) and Grid = (ceil(Rows/(numWaves*rowsPerWave)), 1, 1), localX = numWaves*32.
// Processes 2 SIMULTANEOUS rows per wave with 8 KB shared packed-FP16 X, zero SLoad, default L0/L1 cache,
// VGPR=96, SGPR=48.
func BuildMatVecQ6KCoopV2RawSpec(numWaves uint32, rowsPerWave uint32) rdna4.KernelSpec {
	if numWaves != 4 || rowsPerWave < 2 || rowsPerWave%2 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopV2RawSpec: numWaves=%d rowsPerWave=%d unsupported", numWaves, rowsPerWave))
	}
	return buildMatVecQ6K2RCoopRawCore(fmt.Sprintf("MatVecQ6K_CoopV2_%dW_%dR", numWaves, rowsPerWave), int(rowsPerWave))
}

func emitQ6KRowPtr(a *rdna4.Asm, sWLo, sWHi, sRowIdx, sRowBytes, sRowLo, sRowHi, sTmp0, sTmp1 uint32) {
	a.SMulI32(sTmp0, sRowIdx, sRowBytes)
	a.SMulHiU32(sTmp1, sRowIdx, sRowBytes)
	a.SAddCoU32(sRowLo, sWLo, sTmp0)
	a.SAddCoCiU32(sRowHi, sWHi, sTmp1)
}

// emitQ6KLaneOffsets computes Block-Local 210-B pair offsets from vLane (0..31)
// using the unit-stride-X (bLane, half, g4) lane order matching main:
//
//	bLane = lane>>4 (0..1), half = (lane>>3)&1 (0..1), g4 = lane&7 (0..7), is = (lane>>2)&1
//	vOffD      = bLane * 210                       (0 or 210; imm +208 reads D)
//	vOffQL     = vOffD + (g4 << 4) + (half << 3)   (0..120, 210..330; imm +0 reads QL)
//	vOffQH     = vOffD + (g4 << 3) + (half << 2)   (0..60, 210..270; imm +128 reads QH)
//	vOffSc     = vOffD + (half << 3)               (0, 8, 210, 218; imm +192 reads Sc)
//	vIsShift   = is << 3                           (0 or 8)
//	vIsShift16 = vIsShift + 16                     (16 or 24)
//	vXOff      = bLane*1024 + half*512 + g4*16     (unit-stride 128B/8-lane! >>1 for smemX FP16)
func emitQ6KLaneOffsets(a *rdna4.Asm, vLane, vOffQL, vOffQH, vOffSc, vOffD, vIsShift, vIsShift16, vXOff, vT0, vT1, vT2, sTmp0 uint32, fp16X bool) {
	a.SMovB32Lit(sTmp0, 210)
	a.VLshrrevB32(vT0, rdna4.SImm(4), vLane) // bLane (0..1)
	a.VMulLoU32(vOffD, rdna4.VReg(vT0), sTmp0)

	a.VLshrrevB32(vT1, rdna4.SImm(3), vLane)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)   // half (0..1)
	a.VAndB32(vT2, rdna4.SImm(7), vLane) // g4 (0..7)

	// vOffSc = vOffD + (half << 3)
	a.VLshlrevB32(vOffSc, rdna4.SImm(3), vT1)
	a.VAddNcU32(vOffSc, rdna4.VReg(vOffD), vOffSc)

	// vOffQL = vOffSc + (g4 << 4)
	a.VLshlrevB32(vOffQL, rdna4.SImm(4), vT2)
	a.VAddNcU32(vOffQL, rdna4.VReg(vOffSc), vOffQL)

	// vOffQH = vOffD + (half << 2) + (g4 << 3)
	a.VLshlrevB32(vOffQH, rdna4.SImm(2), vT1)
	a.VAddNcU32(vOffQH, rdna4.VReg(vOffD), vOffQH)
	a.VLshlrevB32(vIsShift, rdna4.SImm(3), vT2)
	a.VAddNcU32(vOffQH, rdna4.VReg(vOffQH), vIsShift)

	// vIsShift = ((lane >> 2) & 1) << 3, vIsShift16 = vIsShift + 16
	a.VLshrrevB32(vIsShift, rdna4.SImm(2), vLane)
	a.VAndB32(vIsShift, rdna4.SImm(1), vIsShift)
	a.VLshlrevB32(vIsShift, rdna4.SImm(3), vIsShift)
	a.VAddNcU32(vIsShift16, rdna4.SImm(16), vIsShift)

	// vXOff = bLane*1024 + half*512 + g4*16
	a.VLshlrevB32(vXOff, rdna4.SImm(10), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(9), vT1)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT2)
	if fp16X {
		a.VLshrrevB32(vXOff, rdna4.SImm(1), vXOff)
	}
}

func emitDecodeQ6KScalesVec(a *rdna4.Asm, vScRawLo, vScRawHi, vD, vIsShift, vIsShift16, vSc uint32) {
	a.VBfeI32(vSc+0, rdna4.VReg(vScRawLo), rdna4.VReg(vIsShift), rdna4.SImm(8))
	a.VBfeI32(vSc+1, rdna4.VReg(vScRawLo), rdna4.VReg(vIsShift16), rdna4.SImm(8))
	a.VBfeI32(vSc+2, rdna4.VReg(vScRawHi), rdna4.VReg(vIsShift), rdna4.SImm(8))
	a.VBfeI32(vSc+3, rdna4.VReg(vScRawHi), rdna4.VReg(vIsShift16), rdna4.SImm(8))
	for i := uint32(0); i < 4; i++ {
		a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
	}
	for i := uint32(0); i < 4; i++ {
		a.VMulF32(vSc+i, rdna4.VReg(vD), vSc+i)
	}
}

// =========================================================================
// Mode A: 1 row/wave, fixed batchT (1..8), zero LDS, zero SLoad, SGPR=40
// =========================================================================
func buildMatVecQ6K1RRawCore(name string, maxT int) rdna4.KernelSpec {
	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sSubID           = 16
		sRow             = 17
		sRowLo, sRowHi   = 18, 19
		sCurXLo, sCurXHi = 20, 21
		sTokXLo, sTokXHi = 22, 23
		sNPairs          = 24
		sNB              = 25
		sColsBytes       = 26
		sRowsBytes       = 27
		sP               = 28
		sNeg32           = 29
		sHasNext         = 30
		sPrefPending     = 31
		sRowBytes        = 32
	)

	b := uint32((maxT + 3) &^ 3)
	vPrefQL := b + 0 // 2-aligned
	vPrefSc := b + 2 // 2-aligned
	vPrefQH := b + 4
	vPrefD := b + 5
	vCurQl0 := b + 6
	vCurQl32 := b + 7
	vCurSc := b + 8 // 2-aligned
	vCurQh := b + 10
	vCurD := b + 11
	vX0 := b + 12 // 4-aligned
	vQ := b + 28
	vSc := b + 44
	vOffQL := b + 48
	vOffQH := b + 49
	vOffSc := b + 50
	vOffD := b + 51
	vIsShift := b + 52
	vIsShift16 := b + 53
	vXOff := b + 54
	vS0 := b + 55
	vS1 := b + 56
	vS2 := b + 57
	vS3 := b + 58
	vD := b + 59
	vX1 := b + 60 // 4-aligned

	totalV := b + 60
	if maxT > 1 {
		totalV = b + 76
	}
	vgprCount := ((totalV + 7) / 8) * 8

	a := rdna4.NewAsm()
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(sWLo, 0, 0x00)
	a.SLoadB64(sYLo, 0, 0x10)
	a.SLoadB128(sRows, 0, 0x28)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vS1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS1, rdna4.SImm(0))
	a.VAndB32(vS0, rdna4.SImm(31), 0)

	a.SMulI32Lit(sRow, 2, 4)
	a.SAddCoU32(sRow, sRow, sSubID)
	a.SCmpGeU32(sRow, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNPairs, sCols, rdna4.SImm(9))
	a.SCmpEqU32(sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(sNB, sCols, rdna4.SImm(8))
	a.SMulI32Lit(sRowBytes, sNB, 210)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SMovB32Lit(sNeg32, 0xC2000000)

	emitQ6KRowPtr(a, sWLo, sWHi, sRow, sRowBytes, sRowLo, sRowHi, sTmp0, sTmp1)
	emitQ6KLaneOffsets(a, vS0, vOffQL, vOffQH, vOffSc, vOffD, vIsShift, vIsShift16, vXOff, vS1, vS2, vS3, sTmp0, false)

	// Default L0/L1-cached loads (NO THLoadNT): boundary cache line stays hot across blocks!
	emitLoadPair := func() {
		a.SClause(3)
		a.GlobalLoadB64(vPrefQL, vOffQL, sRowLo, 0)
		a.GlobalLoadB32(vPrefQH, vOffQH, sRowLo, 128)
		a.GlobalLoadB64(vPrefSc, vOffSc, sRowLo, 192)
		a.GlobalLoadU16(vPrefD, vOffD, sRowLo, 208)
	}
	emitCommitPair := func() {
		a.VMovB32(vCurQl0, rdna4.VReg(vPrefQL+0))
		a.VMovB32(vCurQl32, rdna4.VReg(vPrefQL+1))
		a.VMovB32(vCurQh, rdna4.VReg(vPrefQH))
		a.VMovB32(vCurSc+0, rdna4.VReg(vPrefSc+0))
		a.VMovB32(vCurSc+1, rdna4.VReg(vPrefSc+1))
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vPrefD), false)
	}

	emitLoadPair()
	a.SWaitLoadCnt(0)
	emitCommitPair()

	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sP, rdna4.SImm(0))
	for t := uint32(0); t < uint32(maxT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	a.Label("pair_loop")
	a.SClause(3)
	a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 128)
	a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 256)
	a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 384)
	if maxT > 1 {
		a.SAddCoU32(sTokXLo, sCurXLo, sColsBytes)
		a.SAddCoCiU32(sTokXHi, sCurXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(vX1+0, vXOff, sTokXLo, 0)
		a.GlobalLoadB128(vX1+4, vXOff, sTokXLo, 128)
		a.GlobalLoadB128(vX1+8, vXOff, sTokXLo, 256)
		a.GlobalLoadB128(vX1+12, vXOff, sTokXLo, 384)
	}

	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sRowLo, sRowLo, 420)
	a.SAddCoCiU32(sRowHi, sRowHi, rdna4.SImm(0))
	a.SCmpLtU32(sP, sNPairs)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SMovB32(sPrefPending, rdna4.SImm(0))
	if maxT <= 2 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_pref_early")
		emitLoadPair()
		a.SMovB32(sPrefPending, rdna4.SImm(1))
		a.Label("skip_pref_early")
	}

	emitDecodeQ6KScalesVec(a, vCurSc+0, vCurSc+1, vCurD, vIsShift, vIsShift16, vSc)
	for k := uint32(0); k < 4; k++ {
		sh := k * 8
		a.VBfeU32(vS0, rdna4.VReg(vCurQl0), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(vS1, rdna4.VReg(vCurQl32), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(vS2, rdna4.VReg(vCurQh), rdna4.SImm(sh), rdna4.SImm(8))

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

	a.SCmpEqU32(sPrefPending, rdna4.SImm(0))
	a.SCBranchSCC1("wait_x0_last")
	a.SWaitLoadCnt(4)
	a.SBranch("wait_x0_done")
	a.Label("wait_x0_last")
	a.SWaitLoadCnt(0)
	a.Label("wait_x0_done")

	emitDotToken := func(t uint32, vXSrc uint32) {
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

	emitDotToken(0, vX0)
	for t := uint32(1); t < uint32(maxT); t++ {
		curX, nxtX := vX1, vX0
		if t&1 == 0 {
			curX, nxtX = vX0, vX1
		}
		if t >= 2 {
			a.SCmpEqU32(sPrefPending, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("wt_x0_%d", t))
			a.SWaitLoadCnt(4)
			a.SBranch(fmt.Sprintf("wt_xd_%d", t))
			a.Label(fmt.Sprintf("wt_x0_%d", t))
			a.SWaitLoadCnt(0)
			a.Label(fmt.Sprintf("wt_xd_%d", t))
		}
		if int(t+1) < maxT {
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.SClause(3)
			a.GlobalLoadB128(nxtX+0, vXOff, sTokXLo, 0)
			a.GlobalLoadB128(nxtX+4, vXOff, sTokXLo, 128)
			a.GlobalLoadB128(nxtX+8, vXOff, sTokXLo, 256)
			a.GlobalLoadB128(nxtX+12, vXOff, sTokXLo, 384)
			if int(t+2) == maxT {
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("skip_xpre_%d", t))
				emitLoadPair()
				a.SMovB32(sPrefPending, rdna4.SImm(1))
				a.Label(fmt.Sprintf("skip_xpre_%d", t))
			}
		}
		emitDotToken(t, curX)
	}

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitCommitPair()
	a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
	for t := uint32(0); t < uint32(maxT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, vS0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(t, sScale, t)
		a.VMovB32(vS0, sTmp0)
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

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	return finalizeMatVecQ6KSpec(name, a, vgprCount, 40, 0, false)
}

// =========================================================================
// Mode B: 2 SIMULTANEOUS rows/wave, T=1 exact FP32, single ptr/row,
//         default L0/L1 cache, zero LDS, zero SLoad, VGPR=64, SGPR=40
// =========================================================================
func buildMatVecQ6K2RT1RawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	numRowPairs := uint32(rowsPerWave / 2)
	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sSubID           = 16
		sRow0            = 17
		sRow1            = 18
		sRowsLast        = 19
		sRow0Lo, sRow0Hi = 20, 21
		sRow1Lo, sRow1Hi = 22, 23
		sCurXLo, sCurXHi = 24, 25
		sNPairs          = 26
		sNB              = 27
		sP               = 28
		sPairIdx         = 29
		sNeg32           = 30
		sHasNext         = 31
		sRowBytes        = 32
		sR0Clamped       = 33
		sR1Clamped       = 34
		sNextRow0        = 35
	)

	// 61 -> 64 VGPRs (16 waves/SIMD max occupancy!)
	const (
		vAcc0      = 0
		vAcc1      = 1
		vPrefQL0   = 2 // 2..3 (2-aligned)
		vPrefSc0   = 4 // 4..5 (2-aligned)
		vPrefQL1   = 6 // 6..7 (2-aligned)
		vPrefSc1   = 8 // 8..9 (2-aligned)
		vPrefQH0   = 10
		vPrefQH1   = 11
		vPrefD0    = 12
		vPrefD1    = 13
		vCurQl0_0  = 14
		vCurQl32_0 = 15
		vCurSc0    = 16 // 16..17
		vCurQl0_1  = 18
		vCurQl32_1 = 19
		vCurSc1    = 20 // 20..21
		vCurQh_0   = 22
		vCurQh_1   = 23
		vCurD0     = 24
		vCurD1     = 25
		vOffQL     = 26
		vOffQH     = 27
		vOffSc     = 28
		vOffD      = 29
		vIsShift   = 30
		vIsShift16 = 31
		vX0        = 32 // 32..47 (4-aligned)
		vXOff      = 48
		vSc        = 49 // 49..52
		vS0        = 53
		vS1        = 54
		vS2        = 55
		vS3        = 56
		vT0        = 57
		vT1        = 58
		vT2        = 59
		vT3        = 60
	)

	a := rdna4.NewAsm()
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(sWLo, 0, 0x00)
	a.SLoadB64(sYLo, 0, 0x10)
	a.SLoadB128(sRows, 0, 0x28)
	a.SWaitKMCnt(0)

	a.SLshrB32(sNPairs, sCols, rdna4.SImm(9))
	a.SCmpEqU32(sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(sNB, sCols, rdna4.SImm(8))
	a.SMulI32Lit(sRowBytes, sNB, 210)
	a.SMovB32Lit(sNeg32, 0xC2000000)

	a.VLshrrevB32(vS1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS1, rdna4.SImm(0))
	a.VAndB32(vS0, rdna4.SImm(31), 0)

	wgRows := uint32(4 * rowsPerWave)
	a.SMulI32Lit(sRow0, 2, wgRows)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
	a.SAddCoU32(sRow0, sRow0, sTmp0)
	a.SCmpGeU32(sRow0, sRows)
	a.SCBranchSCC1("early_exit")
	a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
	a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))
	a.SMovB32(sPairIdx, rdna4.SImm(0))

	a.SMinU32(sR0Clamped, sRow0, sRowsLast)
	a.SMinU32(sR1Clamped, sRow1, sRowsLast)
	emitQ6KRowPtr(a, sWLo, sWHi, sR0Clamped, sRowBytes, sRow0Lo, sRow0Hi, sTmp0, sTmp1)
	emitQ6KRowPtr(a, sWLo, sWHi, sR1Clamped, sRowBytes, sRow1Lo, sRow1Hi, sTmp0, sTmp1)

	emitQ6KLaneOffsets(a, vS0, vOffQL, vOffQH, vOffSc, vOffD, vIsShift, vIsShift16, vXOff, vS1, vS2, vS3, sTmp0, false)

	// Default L0/L1-cached loads (NO THLoadNT): boundary cache line stays hot across blocks!
	emitLoadPair2R := func() {
		a.SClause(3)
		a.GlobalLoadB64(vPrefQL0, vOffQL, sRow0Lo, 0)
		a.GlobalLoadB32(vPrefQH0, vOffQH, sRow0Lo, 128)
		a.GlobalLoadB64(vPrefSc0, vOffSc, sRow0Lo, 192)
		a.GlobalLoadU16(vPrefD0, vOffD, sRow0Lo, 208)
		a.SClause(3)
		a.GlobalLoadB64(vPrefQL1, vOffQL, sRow1Lo, 0)
		a.GlobalLoadB32(vPrefQH1, vOffQH, sRow1Lo, 128)
		a.GlobalLoadB64(vPrefSc1, vOffSc, sRow1Lo, 192)
		a.GlobalLoadU16(vPrefD1, vOffD, sRow1Lo, 208)
	}
	emitCommitPair2R := func() {
		a.VMovB32(vCurQl0_0, rdna4.VReg(vPrefQL0+0))
		a.VMovB32(vCurQl32_0, rdna4.VReg(vPrefQL0+1))
		a.VMovB32(vCurQh_0, rdna4.VReg(vPrefQH0))
		a.VMovB32(vCurSc0+0, rdna4.VReg(vPrefSc0+0))
		a.VMovB32(vCurSc0+1, rdna4.VReg(vPrefSc0+1))
		a.VCvtF32F16E64(vCurD0, rdna4.VReg(vPrefD0), false)

		a.VMovB32(vCurQl0_1, rdna4.VReg(vPrefQL1+0))
		a.VMovB32(vCurQl32_1, rdna4.VReg(vPrefQL1+1))
		a.VMovB32(vCurQh_1, rdna4.VReg(vPrefQH1))
		a.VMovB32(vCurSc1+0, rdna4.VReg(vPrefSc1+0))
		a.VMovB32(vCurSc1+1, rdna4.VReg(vPrefSc1+1))
		a.VCvtF32F16E64(vCurD1, rdna4.VReg(vPrefD1), false)
	}

	emitDecodeDotRow := func(vAcc, vQl0, vQl32, vQh uint32) {
		for quad := uint32(0); quad < 4; quad++ {
			qlReg := vQl0
			if quad&1 == 1 {
				qlReg = vQl32
			}
			hiNib := quad >= 2
			qhBit := quad * 2
			for k := uint32(0); k < 4; k++ {
				sh := k * 8
				if hiNib {
					a.VBfeU32(vT0, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
				} else {
					a.VBfeU32(vT0, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
				}
				a.VBfeU32(vT1, rdna4.VReg(vQh), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
				a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(4), rdna4.VReg(vT0))
				a.VCvtF32U32(vS0+k, rdna4.VReg(vT0))
				a.VAddF32(vS0+k, sNeg32, vS0+k)
			}
			a.VMulF32(vT2, rdna4.VReg(vS0), vX0+quad*4+0)
			a.VFmacF32(vT2, rdna4.VReg(vS1), vX0+quad*4+1)
			a.VFmacF32(vT2, rdna4.VReg(vS2), vX0+quad*4+2)
			a.VFmacF32(vT2, rdna4.VReg(vS3), vX0+quad*4+3)
			a.VFmacF32(vAcc, rdna4.VReg(vSc+quad), vT2)
		}
	}

	emitLoadPair2R()
	a.SWaitLoadCnt(0)
	emitCommitPair2R()

	a.Label("row_loop")
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sP, rdna4.SImm(0))
	a.VMovB32(vAcc0, rdna4.SImm(0))
	a.VMovB32(vAcc1, rdna4.SImm(0))

	a.Label("pair_loop")
	a.SClause(3)
	a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 128)
	a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 256)
	a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 384)

	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sRow0Lo, sRow0Lo, 420)
	a.SAddCoCiU32(sRow0Hi, sRow0Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(sRow1Lo, sRow1Lo, 420)
	a.SAddCoCiU32(sRow1Hi, sRow1Hi, rdna4.SImm(0))
	a.SCmpLtU32(sP, sNPairs)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if numRowPairs > 1 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("hn_done")
		a.SAddCoU32(sTmp0, sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(sTmp0, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("hn_done")
		a.SAddCoU32(sNextRow0, sRow0, rdna4.SImm(8))
		a.SCmpLtU32(sNextRow0, sRows)
		a.SCBranchSCC0("hn_done")
		a.SMinU32(sR0Clamped, sNextRow0, sRowsLast)
		a.SAddCoU32(sR1Clamped, sNextRow0, rdna4.SImm(1))
		a.SMinU32(sR1Clamped, sR1Clamped, sRowsLast)
		emitQ6KRowPtr(a, sWLo, sWHi, sR0Clamped, sRowBytes, sRow0Lo, sRow0Hi, sTmp0, sTmp1)
		emitQ6KRowPtr(a, sWLo, sWHi, sR1Clamped, sRowBytes, sRow1Lo, sRow1Hi, sTmp0, sTmp1)
		a.SMovB32(sHasNext, rdna4.SImm(2))
		a.Label("hn_done")
	}

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_pref")
	emitLoadPair2R()
	a.Label("skip_pref")

	emitDecodeQ6KScalesVec(a, vCurSc0+0, vCurSc0+1, vCurD0, vIsShift, vIsShift16, vSc)
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("wt_x0")
	a.SWaitLoadCnt(8)
	a.SBranch("wt_xd")
	a.Label("wt_x0")
	a.SWaitLoadCnt(0)
	a.Label("wt_xd")

	emitDecodeDotRow(vAcc0, vCurQl0_0, vCurQl32_0, vCurQh_0)
	emitDecodeQ6KScalesVec(a, vCurSc1+0, vCurSc1+1, vCurD1, vIsShift, vIsShift16, vSc)
	emitDecodeDotRow(vAcc1, vCurQl0_1, vCurQl32_1, vCurQh_1)

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitCommitPair2R()
	a.SCmpEqU32(sHasNext, rdna4.SImm(1))
	a.SCBranchSCC0("pair_done")
	a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	emitStoreRow := func(idx int, vAcc, sRow uint32) {
		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1(fmt.Sprintf("skip_st_%d", idx))
		rdna4.EmitWave32ReduceSumF32(a, vAcc, vS0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(vAcc, sScale, vAcc)
		a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
		a.VMovB32(vS0, sTmp0)
		a.SCmpEqU32(sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", idx))
		a.GlobalLoadB32(vS1, vS0, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(vAcc, rdna4.VReg(vAcc), vS1)
		a.Label(fmt.Sprintf("st_ow_%d", idx))
		a.GlobalStoreB32(vS0, vAcc, sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("skip_st_%d", idx))
	}
	emitStoreRow(0, vAcc0, sRow0)
	emitStoreRow(1, vAcc1, sRow1)

	if numRowPairs > 1 {
		a.SAddCoU32(sRow0, sRow0, rdna4.SImm(8))
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		a.SAddCoU32(sPairIdx, sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(sPairIdx, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("all_done")
		a.SCmpLtU32(sRow0, sRows)
		a.SCBranchSCC1("row_loop")
	}

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	return finalizeMatVecQ6KSpec(name, a, 64, 40, 0, false)
}

// =========================================================================
// Mode C: 2 SIMULTANEOUS rows/wave, dynamic BatchT in 1..8, 8 KB smemX,
//         single ptr/row, default L0/L1 cache, zero SLoad, VGPR=96, SGPR=48
// =========================================================================
func buildMatVecQ6K2RCoopRawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	numRowPairs := uint32(rowsPerWave / 2)
	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sBatchT          = 16
		sSubID           = 17
		sRow0            = 18
		sRow1            = 19
		sRow0Lo, sRow0Hi = 20, 21
		sRow1Lo, sRow1Hi = 22, 23
		sCurXLo, sCurXHi = 24, 25
		sTokXLo, sTokXHi = 26, 27
		sNPairs          = 28
		sNB              = 29
		sColsBytes       = 30
		sRowsBytes       = 31
		sP               = 32
		sPairIdx         = 33
		sNeg32           = 34
		sHasNext         = 35
		sRowBytes        = 36
		sRowsLast        = 37
		sR0Clamped       = 38
		sR1Clamped       = 39
		sNextRow0        = 40
	)

	// 95 -> 96 VGPRs (16 waves/SIMD max occupancy!)
	const (
		vAcc0      = 0  // 0..7
		vAcc1      = 8  // 8..15
		vPrefQL0   = 16 // 16..17 (2-aligned)
		vPrefSc0   = 18 // 18..19 (2-aligned)
		vPrefQL1   = 20 // 20..21 (2-aligned)
		vPrefSc1   = 22 // 22..23 (2-aligned)
		vPrefQH0   = 24
		vPrefQH1   = 25
		vPrefD0    = 26
		vPrefD1    = 27
		vCurQl0_0  = 28
		vCurQl32_0 = 29
		vCurSc0    = 30 // 30..31
		vCurQl0_1  = 32
		vCurQl32_1 = 33
		vCurSc1    = 34 // 34..35
		vCurQh_0   = 36
		vCurQh_1   = 37
		vCurD0     = 38
		vCurD1     = 39
		vW0        = 40 // 40..47
		vW1        = 48 // 48..55
		vXBufA     = 56 // 56..63
		vXBufB     = 64 // 64..71
		vOffQL     = 72
		vOffQH     = 73
		vOffSc     = 74
		vOffD      = 75
		vIsShift   = 76
		vIsShift16 = 77
		vXGlobOff  = 78
		vXStoreOff = 79
		vXOff      = 80
		vSc0       = 81 // 81..84
		vSc1       = 85 // 85..88
		vS0        = 89
		vS1        = 90
		vS2        = 91
		vS3        = 92
		vT0        = 93
		vT1        = 94
	)
	const ldsXBase uint16 = 0

	a := rdna4.NewAsm()
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(sWLo, 0, 0x00)
	a.SLoadB64(sYLo, 0, 0x10)
	a.SLoadB128(sRows, 0, 0x28)
	a.SLoadB32(sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(sNPairs, sCols, rdna4.SImm(9))
	a.SCmpEqU32(sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	wgRows := uint32(4 * rowsPerWave)
	a.SMulI32Lit(sRow0, 2, wgRows)
	a.SCmpGeU32(sRow0, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNB, sCols, rdna4.SImm(8))
	a.SMulI32Lit(sRowBytes, sNB, 210)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))
	a.SMovB32Lit(sNeg32, 0xC2000000)

	a.VLshlrevB32(vXGlobOff, rdna4.SImm(4), 0)
	a.VLshlrevB32(vXStoreOff, rdna4.SImm(3), 0)
	a.VLshrrevB32(vS1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS1, rdna4.SImm(0))
	a.VAndB32(vS0, rdna4.SImm(31), 0)

	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
	a.SAddCoU32(sRow0, sRow0, sTmp0)
	a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
	a.SMovB32(sPairIdx, rdna4.SImm(0))

	a.SMinU32(sR0Clamped, sRow0, sRowsLast)
	a.SMinU32(sR1Clamped, sRow1, sRowsLast)
	emitQ6KRowPtr(a, sWLo, sWHi, sR0Clamped, sRowBytes, sRow0Lo, sRow0Hi, sTmp0, sTmp1)
	emitQ6KRowPtr(a, sWLo, sWHi, sR1Clamped, sRowBytes, sRow1Lo, sRow1Hi, sTmp0, sTmp1)

	emitQ6KLaneOffsets(a, vS0, vOffQL, vOffQH, vOffSc, vOffD, vIsShift, vIsShift16, vXOff, vS1, vS2, vS3, sTmp0, true)

	// Default L0/L1-cached loads (NO THLoadNT): boundary cache line stays hot across blocks!
	emitLoadPair2R := func() {
		a.SClause(3)
		a.GlobalLoadB64(vPrefQL0, vOffQL, sRow0Lo, 0)
		a.GlobalLoadB32(vPrefQH0, vOffQH, sRow0Lo, 128)
		a.GlobalLoadB64(vPrefSc0, vOffSc, sRow0Lo, 192)
		a.GlobalLoadU16(vPrefD0, vOffD, sRow0Lo, 208)
		a.SClause(3)
		a.GlobalLoadB64(vPrefQL1, vOffQL, sRow1Lo, 0)
		a.GlobalLoadB32(vPrefQH1, vOffQH, sRow1Lo, 128)
		a.GlobalLoadB64(vPrefSc1, vOffSc, sRow1Lo, 192)
		a.GlobalLoadU16(vPrefD1, vOffD, sRow1Lo, 208)
	}
	emitCommitPair2R := func() {
		a.VMovB32(vCurQl0_0, rdna4.VReg(vPrefQL0+0))
		a.VMovB32(vCurQl32_0, rdna4.VReg(vPrefQL0+1))
		a.VMovB32(vCurQh_0, rdna4.VReg(vPrefQH0))
		a.VMovB32(vCurSc0+0, rdna4.VReg(vPrefSc0+0))
		a.VMovB32(vCurSc0+1, rdna4.VReg(vPrefSc0+1))
		a.VCvtF32F16E64(vCurD0, rdna4.VReg(vPrefD0), false)

		a.VMovB32(vCurQl0_1, rdna4.VReg(vPrefQL1+0))
		a.VMovB32(vCurQl32_1, rdna4.VReg(vPrefQL1+1))
		a.VMovB32(vCurQh_1, rdna4.VReg(vPrefQH1))
		a.VMovB32(vCurSc1+0, rdna4.VReg(vPrefSc1+0))
		a.VMovB32(vCurSc1+1, rdna4.VReg(vPrefSc1+1))
		a.VCvtF32F16E64(vCurD1, rdna4.VReg(vPrefD1), false)
	}

	emitDecodeToFP16x2 := func(vWDst, vQl0, vQl32, vQh uint32) {
		for quad := uint32(0); quad < 4; quad++ {
			qlReg := vQl0
			if quad&1 == 1 {
				qlReg = vQl32
			}
			hiNib := quad >= 2
			qhBit := quad * 2
			for k := uint32(0); k < 4; k++ {
				sh := k * 8
				if hiNib {
					a.VBfeU32(vT0, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
				} else {
					a.VBfeU32(vT0, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
				}
				a.VBfeU32(vT1, rdna4.VReg(vQh), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
				a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(4), rdna4.VReg(vT0))
				a.VCvtF32U32(vS0+k, rdna4.VReg(vT0))
				a.VAddF32(vS0+k, sNeg32, vS0+k)
			}
			a.VCvtPkRtzF16F32(vWDst+quad*2+0, rdna4.VReg(vS0), vS1)
			a.VCvtPkRtzF16F32(vWDst+quad*2+1, rdna4.VReg(vS2), vS3)
		}
	}

	tokReg := func(dt uint32) uint32 {
		switch dt {
		case 0:
			return vW0 + 0
		case 1:
			return vW0 + 4
		case 2:
			return vW1 + 0
		case 3:
			return vW1 + 4
		case 4:
			return vXBufA + 0
		case 5:
			return vXBufA + 4
		case 6:
			return vXBufB + 0
		default:
			return vXBufB + 4
		}
	}

	emitLoadPair2R()
	a.SWaitLoadCnt(0)
	emitCommitPair2R()

	a.Label("row_loop")
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sP, rdna4.SImm(0))
	for t := uint32(0); t < 8; t++ {
		a.VMovB32(vAcc0+t, rdna4.SImm(0))
		a.VMovB32(vAcc1+t, rdna4.SImm(0))
	}

	a.Label("pair_loop")
	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sRow0Lo, sRow0Lo, 420)
	a.SAddCoCiU32(sRow0Hi, sRow0Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(sRow1Lo, sRow1Lo, 420)
	a.SAddCoCiU32(sRow1Hi, sRow1Hi, rdna4.SImm(0))
	a.SCmpLtU32(sP, sNPairs)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if numRowPairs > 1 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("hn_done")
		a.SAddCoU32(sTmp0, sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(sTmp0, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("hn_done")
		a.SAddCoU32(sNextRow0, sRow0, rdna4.SImm(8))
		a.SMinU32(sR0Clamped, sNextRow0, sRowsLast)
		a.SAddCoU32(sR1Clamped, sNextRow0, rdna4.SImm(1))
		a.SMinU32(sR1Clamped, sR1Clamped, sRowsLast)
		emitQ6KRowPtr(a, sWLo, sWHi, sR0Clamped, sRowBytes, sRow0Lo, sRow0Hi, sTmp0, sTmp1)
		emitQ6KRowPtr(a, sWLo, sWHi, sR1Clamped, sRowBytes, sRow1Lo, sRow1Hi, sTmp0, sTmp1)
		a.SMovB32(sHasNext, rdna4.SImm(2))
		a.Label("hn_done")
	}

	a.SMovB32(sTokXLo, sCurXLo)
	a.SMovB32(sTokXHi, sCurXHi)
	for dt := uint32(0); dt < 8; dt++ {
		if dt > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("sx_ld_done")
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB128(tokReg(dt), vXGlobOff, sTokXLo, 0)
	}
	a.Label("sx_ld_done")
	a.SWaitLoadCnt(0)
	for dt := uint32(0); dt < 8; dt++ {
		if dt > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("sx_st_done")
		}
		r := tokReg(dt)
		a.VCvtPkRtzF16F32(r+0, rdna4.VReg(r+0), r+1)
		a.VCvtPkRtzF16F32(r+1, rdna4.VReg(r+2), r+3)
		a.DSStoreB64(vXStoreOff, r, ldsXBase+uint16(dt*1024))
	}
	a.Label("sx_st_done")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_pref")
	emitLoadPair2R()
	a.Label("skip_pref")

	emitDecodeQ6KScalesVec(a, vCurSc0+0, vCurSc0+1, vCurD0, vIsShift, vIsShift16, vSc0)
	emitDecodeToFP16x2(vW0, vCurQl0_0, vCurQl32_0, vCurQh_0)
	emitDecodeQ6KScalesVec(a, vCurSc1+0, vCurSc1+1, vCurD1, vIsShift, vIsShift16, vSc1)
	emitDecodeToFP16x2(vW1, vCurQl0_1, vCurQl32_1, vCurQh_1)

	a.SClause(3)
	a.DSLoadB64(vXBufA+0, vXOff, ldsXBase+0)
	a.DSLoadB64(vXBufA+2, vXOff, ldsXBase+64)
	a.DSLoadB64(vXBufA+4, vXOff, ldsXBase+128)
	a.DSLoadB64(vXBufA+6, vXOff, ldsXBase+192)
	for dt := uint32(0); dt < 8; dt++ {
		curBuf, nxtBuf := uint32(vXBufA), uint32(vXBufB)
		if dt&1 == 1 {
			curBuf, nxtBuf = vXBufB, vXBufA
		}
		a.SWaitDSCnt(0)
		if dt+1 < 8 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(dt+1))
			a.SCBranchSCC1(fmt.Sprintf("nopre_%d", dt))
			offNxt := ldsXBase + uint16((dt+1)*1024)
			a.SClause(3)
			a.DSLoadB64(nxtBuf+0, vXOff, offNxt+0)
			a.DSLoadB64(nxtBuf+2, vXOff, offNxt+64)
			a.DSLoadB64(nxtBuf+4, vXOff, offNxt+128)
			a.DSLoadB64(nxtBuf+6, vXOff, offNxt+192)
			a.Label(fmt.Sprintf("nopre_%d", dt))
		}
		a.VMovB32(vS0, rdna4.SImm(0))
		a.VMovB32(vS1, rdna4.SImm(0))
		a.VMovB32(vS2, rdna4.SImm(0))
		a.VMovB32(vS3, rdna4.SImm(0))
		a.VDot2F32F16(vS0, rdna4.VReg(vW0+0), rdna4.VReg(curBuf+0), rdna4.VReg(vS0))
		a.VDot2F32F16(vS1, rdna4.VReg(vW0+2), rdna4.VReg(curBuf+2), rdna4.VReg(vS1))
		a.VDot2F32F16(vS2, rdna4.VReg(vW0+4), rdna4.VReg(curBuf+4), rdna4.VReg(vS2))
		a.VDot2F32F16(vS3, rdna4.VReg(vW0+6), rdna4.VReg(curBuf+6), rdna4.VReg(vS3))
		a.VDot2F32F16(vS0, rdna4.VReg(vW0+1), rdna4.VReg(curBuf+1), rdna4.VReg(vS0))
		a.VDot2F32F16(vS1, rdna4.VReg(vW0+3), rdna4.VReg(curBuf+3), rdna4.VReg(vS1))
		a.VDot2F32F16(vS2, rdna4.VReg(vW0+5), rdna4.VReg(curBuf+5), rdna4.VReg(vS2))
		a.VDot2F32F16(vS3, rdna4.VReg(vW0+7), rdna4.VReg(curBuf+7), rdna4.VReg(vS3))
		a.VFmacF32(vAcc0+dt, rdna4.VReg(vSc0+0), vS0)
		a.VFmacF32(vAcc0+dt, rdna4.VReg(vSc0+1), vS1)
		a.VFmacF32(vAcc0+dt, rdna4.VReg(vSc0+2), vS2)
		a.VFmacF32(vAcc0+dt, rdna4.VReg(vSc0+3), vS3)

		a.VMovB32(vS0, rdna4.SImm(0))
		a.VMovB32(vS1, rdna4.SImm(0))
		a.VMovB32(vS2, rdna4.SImm(0))
		a.VMovB32(vS3, rdna4.SImm(0))
		a.VDot2F32F16(vS0, rdna4.VReg(vW1+0), rdna4.VReg(curBuf+0), rdna4.VReg(vS0))
		a.VDot2F32F16(vS1, rdna4.VReg(vW1+2), rdna4.VReg(curBuf+2), rdna4.VReg(vS1))
		a.VDot2F32F16(vS2, rdna4.VReg(vW1+4), rdna4.VReg(curBuf+4), rdna4.VReg(vS2))
		a.VDot2F32F16(vS3, rdna4.VReg(vW1+6), rdna4.VReg(curBuf+6), rdna4.VReg(vS3))
		a.VDot2F32F16(vS0, rdna4.VReg(vW1+1), rdna4.VReg(curBuf+1), rdna4.VReg(vS0))
		a.VDot2F32F16(vS1, rdna4.VReg(vW1+3), rdna4.VReg(curBuf+3), rdna4.VReg(vS1))
		a.VDot2F32F16(vS2, rdna4.VReg(vW1+5), rdna4.VReg(curBuf+5), rdna4.VReg(vS2))
		a.VDot2F32F16(vS3, rdna4.VReg(vW1+7), rdna4.VReg(curBuf+7), rdna4.VReg(vS3))
		a.VFmacF32(vAcc1+dt, rdna4.VReg(vSc1+0), vS0)
		a.VFmacF32(vAcc1+dt, rdna4.VReg(vSc1+1), vS1)
		a.VFmacF32(vAcc1+dt, rdna4.VReg(vSc1+2), vS2)
		a.VFmacF32(vAcc1+dt, rdna4.VReg(vSc1+3), vS3)

		if dt+1 < 8 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(dt+1))
			a.SCBranchSCC1("dot_done")
		}
	}
	a.Label("dot_done")
	a.SBarrier()

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitCommitPair2R()
	a.SCmpEqU32(sHasNext, rdna4.SImm(1))
	a.SCBranchSCC0("pair_done")
	a.SAddCoU32Lit(sCurXLo, sCurXLo, 2048)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	emitStoreRowBatch := func(idx int, vAccBase, sRow uint32) {
		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1(fmt.Sprintf("ep_skip_%d", idx))
		a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
		for t := uint32(0); t < 8; t++ {
			if t > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("ep_done_%d", idx))
			}
			rdna4.EmitWave32ReduceSumF32(a, vAccBase+t, vS0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMulF32(vAccBase+t, sScale, vAccBase+t)
			a.VMovB32(vS0, sTmp0)
			a.SCmpEqU32(sAccum, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("ep_ow_%d_%d", idx, t))
			a.GlobalLoadB32(vS1, vS0, sYLo, 0)
			a.SWaitLoadCnt(0)
			a.VAddF32(vAccBase+t, rdna4.VReg(vAccBase+t), vS1)
			a.Label(fmt.Sprintf("ep_ow_%d_%d", idx, t))
			a.GlobalStoreB32(vS0, vAccBase+t, sYLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			if t+1 < 8 {
				a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
			}
		}
		a.Label(fmt.Sprintf("ep_done_%d", idx))
		a.Label(fmt.Sprintf("ep_skip_%d", idx))
	}
	emitStoreRowBatch(0, vAcc0, sRow0)
	emitStoreRowBatch(1, vAcc1, sRow1)

	if numRowPairs > 1 {
		a.SAddCoU32(sRow0, sRow0, rdna4.SImm(8))
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		a.SAddCoU32(sPairIdx, sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(sPairIdx, rdna4.SImm(numRowPairs))
		a.SCBranchSCC1("row_loop")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	return finalizeMatVecQ6KSpec(name, a, 96, 48, 8*1024, true)
}

func finalizeMatVecQ6KSpec(name string, a *rdna4.Asm, vgprCount, sgprCount, ldsBytes uint32, dynamicT bool) rdna4.KernelSpec {
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ6KRaw(%s): %v", name, err))
	}

	fields := []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1},
		{Offset: 0x08, Size: 8, Kind: 1},
		{Offset: 0x10, Size: 8, Kind: 1},
		{Offset: 0x18, Size: 8, Kind: 1},
		{Offset: 0x20, Size: 8, Kind: 1},
		{Offset: 0x28, Size: 4, Kind: 2},
		{Offset: 0x2C, Size: 4, Kind: 2},
		{Offset: 0x30, Size: 4, Kind: 3},
		{Offset: 0x34, Size: 4, Kind: 2},
	}
	kSize := uint32(56)
	if dynamicT {
		fields = append(fields,
			rdna4.KernargField{Offset: 0x38, Size: 4, Kind: 2},
			rdna4.KernargField{Offset: 0x3C, Size: 4, Kind: 2},
		)
		kSize = 64
	}

	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCount,
		SGPRCount:     sgprCount,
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
