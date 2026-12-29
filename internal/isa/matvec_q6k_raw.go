package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ6KBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K Row-SoA MatVec kernel for fixed batchT (1..8), compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/4), 1, 1), localX = 128 (4 waves, 1 row/wave).
// 1.000x GDDR6 cache-line efficiency, THLoadNT on QL/QH, L0-hot pre-swizzled 1-VGPR Sc & D,
// zero LDS, zero SLoad.
func BuildMatVecQ6KBatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	return buildMatVecQ6K1RRawCore(fmt.Sprintf("MatVecQ6K_B%d", batchT), batchT)
}

// BuildMatVecQ6KT1FastSpec emits a high-bandwidth T=1 exact-FP32 Q6_K Row-SoA
// MatVec kernel processing 2 SIMULTANEOUS rows per wave per pass (rowsPerWave = 2 -> 8R/WG,
// 4 -> 16R/WG, 8 -> 32R/WG), THLoadNT on QL/QH, L0-hot pre-swizzled 1-VGPR Sc & D,
// VOPD dual-issue decode/dot, zero weight LDS, zero SLoad, VGPR=64, SGPR=56.
func BuildMatVecQ6KT1FastSpec(rowsPerWave int) rdna4.KernelSpec {
	if rowsPerWave < 2 || rowsPerWave%2 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KT1FastSpec: rowsPerWave=%d must be even >= 2", rowsPerWave))
	}
	return buildMatVecQ6K2RT1RawCore(fmt.Sprintf("MatVecQ6K_T1_%dR", 4*rowsPerWave), rowsPerWave)
}

// BuildMatVecQ6KCoopV2RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q6_K Row-SoA batched MatVec kernel for dynamic BatchT in 1..8, compatible with
// MatVecCoopPushConst (64 B) and Grid = (ceil(Rows/(numWaves*rowsPerWave)), 1, 1), localX = numWaves*32.
// Processes 2 SIMULTANEOUS rows per wave with 8 KB shared packed-FP16 X, THLoadNT on QL/QH,
// L0-hot pre-swizzled 1-VGPR Sc & D, interleaved VOPD scale-FMAs, zero SLoad, VGPR=96, SGPR=64.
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

func emitQ6KRowPlanePtrs(a *rdna4.Asm, sWLo, sWHi, sRowIdx, sRowBytes, sQHPlane, sScPlane, sDPlane,
	sQLLo, sQLHi, sQHLo, sQHHi, sScLo, sScHi, sDLo, sDHi, sTmp0, sTmp1 uint32) {
	emitQ6KRowPtr(a, sWLo, sWHi, sRowIdx, sRowBytes, sQLLo, sQLHi, sTmp0, sTmp1)
	a.SAddCoU32(sQHLo, sQLLo, sQHPlane)
	a.SAddCoCiU32(sQHHi, sQLHi, rdna4.SImm(0))
	a.SAddCoU32(sScLo, sQLLo, sScPlane)
	a.SAddCoCiU32(sScHi, sQLHi, rdna4.SImm(0))
	a.SAddCoU32(sDLo, sQLLo, sDPlane)
	a.SAddCoCiU32(sDHi, sQLHi, rdna4.SImm(0))
}

// emitQ6KLaneOffsets computes Row-SoA 2-block pair offsets from vLane (0..31):
//
//	bLane = lane>>4 (0..1), half = (lane>>3)&1 (0..1), g4 = lane&7 (0..7), is = (lane>>2)&1
//	vOffQL = bLane*128 + g4*16 + half*8    (256 B contiguous across 32 lanes)
//	vOffQH = bLane*64  + g4*8  + half*4    (128 B contiguous across 32 lanes)
//	vOffSc = bLane*16  + half*8 + is*4     (32 B contiguous across 32 lanes -> 1x B32 load!)
//	vOffD  = bLane*2                       (4 B contiguous across 32 lanes)
//	vXOff  = bLane*1024 + half*512 + g4*16 (unit-stride 128B/8-lane! >>1 for smemX FP16)
func emitQ6KLaneOffsets(a *rdna4.Asm, vLane, vOffQL, vOffQH, vOffSc, vOffD, vXOff, vT0, vT1, vT2 uint32, fp16X bool) {
	a.VLshrrevB32(vT0, rdna4.SImm(4), vLane) // bLane (0..1)
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLane)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)   // half (0..1)
	a.VAndB32(vT2, rdna4.SImm(7), vLane) // g4 (0..7)

	// vOffD = bLane * 2
	a.VLshlrevB32(vOffD, rdna4.SImm(1), vT0)

	// vOffSc = bLane*16 + half*8 + is*4
	a.VLshrrevB32(vOffSc, rdna4.SImm(2), vLane)
	a.VAndB32(vOffSc, rdna4.SImm(1), vOffSc)
	a.VLshlrevB32(vOffSc, rdna4.SImm(2), vOffSc) // is*4
	a.VLshlrevB32(vOffQL, rdna4.SImm(3), vT1)    // half*8
	a.VAddNcU32(vOffSc, rdna4.VReg(vOffSc), vOffQL)
	a.VLshlrevB32(vOffQH, rdna4.SImm(4), vT0) // bLane*16
	a.VAddNcU32(vOffSc, rdna4.VReg(vOffSc), vOffQH)

	// vOffQL = bLane*128 + g4*16 + half*8 (vOffQL currently holds half*8)
	a.VLshlrevB32(vOffQH, rdna4.SImm(7), vT0) // bLane*128
	a.VAddNcU32(vOffQL, rdna4.VReg(vOffQL), vOffQH)
	a.VLshlrevB32(vOffQH, rdna4.SImm(4), vT2) // g4*16
	a.VAddNcU32(vOffQL, rdna4.VReg(vOffQL), vOffQH)

	// vOffQH = bLane*64 + g4*8 + half*4
	a.VLshlrevB32(vOffQH, rdna4.SImm(6), vT0) // bLane*64
	a.VLshlrevB32(vXOff, rdna4.SImm(3), vT2)  // g4*8
	a.VAddNcU32(vOffQH, rdna4.VReg(vOffQH), vXOff)
	a.VLshlrevB32(vXOff, rdna4.SImm(2), vT1) // half*4
	a.VAddNcU32(vOffQH, rdna4.VReg(vOffQH), vXOff)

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

// emitDecodeQ6KScales1Reg decodes 4 pre-swizzled signed int8 scales from a single VGPR
// and multiplies by vD using VOPD VDualMulF32 (vSc must be even-aligned!).
func emitDecodeQ6KScales1Reg(a *rdna4.Asm, vScRaw, vD, vSc uint32) {
	a.VBfeI32(vSc+0, rdna4.VReg(vScRaw), rdna4.SImm(0), rdna4.SImm(8))
	a.VBfeI32(vSc+1, rdna4.VReg(vScRaw), rdna4.SImm(8), rdna4.SImm(8))
	a.VBfeI32(vSc+2, rdna4.VReg(vScRaw), rdna4.SImm(16), rdna4.SImm(8))
	a.VBfeI32(vSc+3, rdna4.VReg(vScRaw), rdna4.SImm(24), rdna4.SImm(8))
	for i := uint32(0); i < 4; i++ {
		a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
	}
	a.VDualMulF32(vSc+0, rdna4.VReg(vD), vSc+0, vSc+1, rdna4.VReg(vD), vSc+1)
	a.VDualMulF32(vSc+2, rdna4.VReg(vD), vSc+2, vSc+3, rdna4.VReg(vD), vSc+3)
}

// =========================================================================
// Mode A: 1 row/wave, fixed batchT (1..8), Row-SoA, zero LDS, SGPR=48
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
		sQLLo, sQLHi     = 18, 19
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
		sQHLo, sQHHi     = 34, 35
		sScLo, sScHi     = 36, 37
		sDLo, sDHi       = 38, 39
		sQHPlane         = 40
		sScPlane         = 41
		sDPlane          = 42
	)

	b := uint32((maxT + 3) &^ 3)
	vPrefQL := b + 0 // 2-aligned
	vPrefQH := b + 2
	vPrefSc := b + 3
	vPrefD := b + 4
	vCurQl0 := b + 5
	vCurQl32 := b + 6
	vCurQh := b + 7
	vCurSc := b + 8
	vCurD := b + 9
	vX0 := b + 12 // 4-aligned
	vQ := b + 28
	vSc := b + 44 // 4-aligned (even!)
	vOffQL := b + 48
	vOffQH := b + 49
	vOffSc := b + 50
	vOffD := b + 51
	vXOff := b + 52
	vS0 := b + 54 // even-aligned for VOPD
	vS1 := b + 55
	vS2 := b + 56
	vS3 := b + 57
	vD := b + 58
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
	a.SLshlB32(sQHPlane, sNB, rdna4.SImm(7))
	a.SMulI32Lit(sScPlane, sNB, 192)
	a.SMulI32Lit(sDPlane, sNB, 208)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SMovB32Lit(sNeg32, 0xC2000000)

	emitQ6KRowPlanePtrs(a, sWLo, sWHi, sRow, sRowBytes, sQHPlane, sScPlane, sDPlane,
		sQLLo, sQLHi, sQHLo, sQHHi, sScLo, sScHi, sDLo, sDHi, sTmp0, sTmp1)
	emitQ6KLaneOffsets(a, vS0, vOffQL, vOffQH, vOffSc, vOffD, vXOff, vS1, vS2, vS3, false)

	emitLoadPair := func() {
		a.SClause(3)
		a.GlobalLoadB64Ex(vPrefQL, vOffQL, sQLLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefQH, vOffQH, sQHLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB32(vPrefSc, vOffSc, sScLo, 0)
		a.GlobalLoadU16(vPrefD, vOffD, sDLo, 0)
	}
	emitCommitPair := func() {
		a.VMovB32(vCurQl0, rdna4.VReg(vPrefQL+0))
		a.VMovB32(vCurQl32, rdna4.VReg(vPrefQL+1))
		a.VMovB32(vCurQh, rdna4.VReg(vPrefQH))
		a.VMovB32(vCurSc, rdna4.VReg(vPrefSc))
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
	a.SAddCoU32Lit(sQLLo, sQLLo, 256)
	a.SAddCoCiU32(sQLHi, sQLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sQHLo, sQHLo, 128)
	a.SAddCoCiU32(sQHHi, sQHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sScLo, sScLo, 32)
	a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sDLo, sDLo, 4)
	a.SAddCoCiU32(sDHi, sDHi, rdna4.SImm(0))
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

	emitDecodeQ6KScales1Reg(a, vCurSc, vCurD, vSc)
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

	return finalizeMatVecQ6KSpec(name, a, vgprCount, 48, 0, false)
}

// =========================================================================
// Mode B: 2 SIMULTANEOUS rows/wave, T=1 exact FP32, Row-SoA, THLoadNT QL/QH,
//         1-VGPR pre-swizzled Sc, VOPD dual-issue, zero LDS, VGPR=64, SGPR=56
// =========================================================================
func buildMatVecQ6K2RT1RawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	return buildMatVecQ6K2RT1RawCoreTH(name, rowsPerWave, rdna4.THLoadRTNT, rdna4.THDefault)
}

func buildMatVecQ6K2RT1RawCoreTH(name string, rowsPerWave int, thW, thX uint32) rdna4.KernelSpec {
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
		sR0QLLo, sR0QLHi = 20, 21
		sR1QLLo, sR1QLHi = 22, 23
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
		sR0QHLo, sR0QHHi = 36, 37
		sR1QHLo, sR1QHHi = 38, 39
		sR0ScLo, sR0ScHi = 40, 41
		sR1ScLo, sR1ScHi = 42, 43
		sR0DLo, sR0DHi   = 44, 45
		sR1DLo, sR1DHi   = 46, 47
		sQHPlane         = 48
		sScPlane         = 49
		sDPlane          = 50
	)

	// 57 -> 64 VGPRs (16 waves/SIMD max occupancy!)
	const (
		vAcc0      = 0
		vAcc1      = 1
		vPrefQL0   = 2 // 2..3 (2-aligned)
		vPrefQL1   = 4 // 4..5 (2-aligned)
		vPrefQH0   = 6
		vPrefQH1   = 7
		vPrefSc0   = 8
		vPrefSc1   = 9
		vPrefD0    = 10
		vPrefD1    = 11
		vCurQl0_0  = 12
		vCurQl32_0 = 13
		vCurQl0_1  = 14
		vCurQl32_1 = 15
		vCurQh_0   = 16
		vCurQh_1   = 17
		vCurSc0    = 18
		vCurSc1    = 19
		vCurD0     = 20
		vCurD1     = 21
		vOffQL     = 22
		vOffQH     = 23
		vOffSc     = 24
		vOffD      = 25
		vX0        = 28 // 28..43 (4-aligned)
		vSc        = 44 // 44..47 (even-aligned for VOPD)
		vS0        = 48 // 48..51 (even-aligned for VOPD)
		vT0        = 52
		vT1        = 53
		vT2        = 54 // even (VOPD pair with vT3)
		vT3        = 55 // odd
		vXOff      = 56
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
	a.SLshlB32(sQHPlane, sNB, rdna4.SImm(7))
	a.SMulI32Lit(sScPlane, sNB, 192)
	a.SMulI32Lit(sDPlane, sNB, 208)
	a.SMovB32Lit(sNeg32, 0xC2000000)

	a.VLshrrevB32(vS0+1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS0+1, rdna4.SImm(0))
	a.VAndB32(vS0+0, rdna4.SImm(31), 0)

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
	emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR0Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
		sR0QLLo, sR0QLHi, sR0QHLo, sR0QHHi, sR0ScLo, sR0ScHi, sR0DLo, sR0DHi, sTmp0, sTmp1)
	emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR1Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
		sR1QLLo, sR1QLHi, sR1QHLo, sR1QHHi, sR1ScLo, sR1ScHi, sR1DLo, sR1DHi, sTmp0, sTmp1)

	emitQ6KLaneOffsets(a, vS0+0, vOffQL, vOffQH, vOffSc, vOffD, vXOff, vS0+1, vS0+2, vS0+3, false)

	emitLoadPair2R := func() {
		a.SClause(3)
		a.GlobalLoadB64Ex(vPrefQL0, vOffQL, sR0QLLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefQH0, vOffQH, sR0QHLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefSc0, vOffSc, sR0ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16Ex(vPrefD0, vOffD, sR0DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.SClause(3)
		a.GlobalLoadB64Ex(vPrefQL1, vOffQL, sR1QLLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefQH1, vOffQH, sR1QHLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefSc1, vOffSc, sR1ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16Ex(vPrefD1, vOffD, sR1DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	}
	emitCommitPair2R := func() {
		a.VMovB32(vCurQl0_0, rdna4.VReg(vPrefQL0+0))
		a.VMovB32(vCurQl32_0, rdna4.VReg(vPrefQL0+1))
		a.VMovB32(vCurQh_0, rdna4.VReg(vPrefQH0))
		a.VMovB32(vCurSc0, rdna4.VReg(vPrefSc0))
		a.VCvtF32F16E64(vCurD0, rdna4.VReg(vPrefD0), false)

		a.VMovB32(vCurQl0_1, rdna4.VReg(vPrefQL1+0))
		a.VMovB32(vCurQl32_1, rdna4.VReg(vPrefQL1+1))
		a.VMovB32(vCurQh_1, rdna4.VReg(vPrefQH1))
		a.VMovB32(vCurSc1, rdna4.VReg(vPrefSc1))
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
			}
			a.VDualAddF32(vS0+0, sNeg32, vS0+0, vS0+1, sNeg32, vS0+1)
			a.VDualAddF32(vS0+2, sNeg32, vS0+2, vS0+3, sNeg32, vS0+3)
			a.VDualMulF32(vT2, rdna4.VReg(vS0+0), vX0+quad*4+0, vT3, rdna4.VReg(vS0+1), vX0+quad*4+1)
			a.VDualFmacF32(vT2, rdna4.VReg(vS0+2), vX0+quad*4+2, vT3, rdna4.VReg(vS0+3), vX0+quad*4+3)
			a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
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
	a.VDualMovB32(vAcc0, rdna4.SImm(0), vAcc1, rdna4.SImm(0))

	a.Label("pair_loop")
	a.SClause(3)
	a.GlobalLoadB128Ex(vX0+0, vXOff, sCurXLo, 0, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vX0+4, vXOff, sCurXLo, 128, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vX0+8, vXOff, sCurXLo, 256, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vX0+12, vXOff, sCurXLo, 384, thX, rdna4.ScopeCU)

	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sR0QLLo, sR0QLLo, 256)
	a.SAddCoCiU32(sR0QLHi, sR0QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0QHLo, sR0QHLo, 128)
	a.SAddCoCiU32(sR0QHHi, sR0QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0ScLo, sR0ScLo, 32)
	a.SAddCoCiU32(sR0ScHi, sR0ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0DLo, sR0DLo, 4)
	a.SAddCoCiU32(sR0DHi, sR0DHi, rdna4.SImm(0))

	a.SAddCoU32Lit(sR1QLLo, sR1QLLo, 256)
	a.SAddCoCiU32(sR1QLHi, sR1QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1QHLo, sR1QHLo, 128)
	a.SAddCoCiU32(sR1QHHi, sR1QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1ScLo, sR1ScLo, 32)
	a.SAddCoCiU32(sR1ScHi, sR1ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1DLo, sR1DLo, 4)
	a.SAddCoCiU32(sR1DHi, sR1DHi, rdna4.SImm(0))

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
		emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR0Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
			sR0QLLo, sR0QLHi, sR0QHLo, sR0QHHi, sR0ScLo, sR0ScHi, sR0DLo, sR0DHi, sTmp0, sTmp1)
		emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR1Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
			sR1QLLo, sR1QLHi, sR1QHLo, sR1QHHi, sR1ScLo, sR1ScHi, sR1DLo, sR1DHi, sTmp0, sTmp1)
		a.SMovB32(sHasNext, rdna4.SImm(2))
		a.Label("hn_done")
	}

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_pref")
	emitLoadPair2R()
	a.Label("skip_pref")

	emitDecodeQ6KScales1Reg(a, vCurSc0, vCurD0, vSc)
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("wt_x0")
	a.SWaitLoadCnt(8)
	a.SBranch("wt_xd")
	a.Label("wt_x0")
	a.SWaitLoadCnt(0)
	a.Label("wt_xd")

	emitDecodeDotRow(vAcc0, vCurQl0_0, vCurQl32_0, vCurQh_0)
	emitDecodeQ6KScales1Reg(a, vCurSc1, vCurD1, vSc)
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
		a.GlobalLoadB32(vS0+1, vS0, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(vAcc, rdna4.VReg(vAcc), vS0+1)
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

	return finalizeMatVecQ6KSpec(name, a, 64, 56, 0, false)
}

// =========================================================================
// Mode C: 2 SIMULTANEOUS rows/wave, dynamic BatchT in 1..8, 8 KB smemX,
//         Row-SoA, THLoadNT QL/QH, 1-VGPR pre-swizzled Sc, interleaved VOPD
//         scale-FMAs, zero SLoad, VGPR=96, SGPR=64
// =========================================================================
func buildMatVecQ6K2RCoopRawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	return buildMatVecQ6K2RCoopRawCoreTH(name, rowsPerWave, rdna4.THLoadRTNT, rdna4.THDefault)
}

func buildMatVecQ6K2RCoopRawCoreTH(name string, rowsPerWave int, thW, thX uint32) rdna4.KernelSpec {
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
		sR0QLLo, sR0QLHi = 20, 21
		sR1QLLo, sR1QLHi = 22, 23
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
		sR0QHLo, sR0QHHi = 42, 43
		sR1QHLo, sR1QHHi = 44, 45
		sR0ScLo, sR0ScHi = 46, 47
		sR1ScLo, sR1ScHi = 48, 49
		sR0DLo, sR0DHi   = 50, 51
		sR1DLo, sR1DHi   = 52, 53
		sQHPlane         = 54
		sScPlane         = 55
		sDPlane          = 56
	)

	// 96 VGPRs EXACT (16 waves/SIMD max occupancy!)
	// vAcc interleaved at dt*2+0 (row0, even) / dt*2+1 (row1, odd) for VDualFmacF32!
	// vSc0 (76..79, bank 0..3) vs vSc1 (82..85, bank 2,3,0,1) -> diff banks for all q=0..3!
	// vS0  (86..89, bank 2,3,0,1) vs vR1S (92..95, bank 0..3) -> diff banks for all q=0..3!
	const (
		vAcc       = 0  // 0..15: dt*2+0 (row0), dt*2+1 (row1)
		vPrefQL0   = 16 // 16..17 (2-aligned)
		vPrefQL1   = 18 // 18..19 (2-aligned)
		vPrefQH0   = 20
		vPrefQH1   = 21
		vPrefSc0   = 22
		vPrefSc1   = 23
		vPrefD0    = 24
		vPrefD1    = 25
		vCurQl0_0  = 26
		vCurQl32_0 = 27
		vCurQl0_1  = 28
		vCurQl32_1 = 29
		vCurQh_0   = 30
		vCurQh_1   = 31
		vCurSc0    = 32
		vCurSc1    = 33
		vCurD0     = 34
		vCurD1     = 35
		vW0        = 36 // 36..43 (4-aligned)
		vW1        = 44 // 44..51 (4-aligned)
		vXBufA     = 52 // 52..59 (4-aligned)
		vXBufB     = 60 // 60..67 (4-aligned)
		vOffQL     = 68
		vOffQH     = 69
		vOffSc     = 70
		vOffD      = 71
		vXGlobOff  = 72
		vXStoreOff = 73
		vXOff      = 74
		vSc0       = 76 // 76..79 (even, %4 = 0,1,2,3)
		vSc1       = 82 // 82..85 (even, %4 = 2,3,0,1)
		vS0        = 86 // 86..89 (even, %4 = 2,3,0,1)
		vT0        = 90
		vT1        = 91
		vR1S       = 92 // 92..95 (even, %4 = 0,1,2,3)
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
	a.SLshlB32(sQHPlane, sNB, rdna4.SImm(7))
	a.SMulI32Lit(sScPlane, sNB, 192)
	a.SMulI32Lit(sDPlane, sNB, 208)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SSubCoU32(sRowsLast, sRows, rdna4.SImm(1))
	a.SMovB32Lit(sNeg32, 0xC2000000)

	a.VLshlrevB32(vXGlobOff, rdna4.SImm(4), 0)
	a.VLshlrevB32(vXStoreOff, rdna4.SImm(3), 0)
	a.VLshrrevB32(vS0+1, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vS0+1, rdna4.SImm(0))
	a.VAndB32(vS0+0, rdna4.SImm(31), 0)

	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
	a.SAddCoU32(sRow0, sRow0, sTmp0)
	a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
	a.SMovB32(sPairIdx, rdna4.SImm(0))

	a.SMinU32(sR0Clamped, sRow0, sRowsLast)
	a.SMinU32(sR1Clamped, sRow1, sRowsLast)
	emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR0Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
		sR0QLLo, sR0QLHi, sR0QHLo, sR0QHHi, sR0ScLo, sR0ScHi, sR0DLo, sR0DHi, sTmp0, sTmp1)
	emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR1Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
		sR1QLLo, sR1QLHi, sR1QHLo, sR1QHHi, sR1ScLo, sR1ScHi, sR1DLo, sR1DHi, sTmp0, sTmp1)

	emitQ6KLaneOffsets(a, vS0+0, vOffQL, vOffQH, vOffSc, vOffD, vXOff, vS0+1, vS0+2, vS0+3, true)

	emitLoadPair2R := func() {
		a.SClause(3)
		a.GlobalLoadB64Ex(vPrefQL0, vOffQL, sR0QLLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefQH0, vOffQH, sR0QHLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefSc0, vOffSc, sR0ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16Ex(vPrefD0, vOffD, sR0DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.SClause(3)
		a.GlobalLoadB64Ex(vPrefQL1, vOffQL, sR1QLLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefQH1, vOffQH, sR1QHLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefSc1, vOffSc, sR1ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16Ex(vPrefD1, vOffD, sR1DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	}
	emitCommitPair2R := func() {
		a.VMovB32(vCurQl0_0, rdna4.VReg(vPrefQL0+0))
		a.VMovB32(vCurQl32_0, rdna4.VReg(vPrefQL0+1))
		a.VMovB32(vCurQh_0, rdna4.VReg(vPrefQH0))
		a.VMovB32(vCurSc0, rdna4.VReg(vPrefSc0))
		a.VCvtF32F16E64(vCurD0, rdna4.VReg(vPrefD0), false)

		a.VMovB32(vCurQl0_1, rdna4.VReg(vPrefQL1+0))
		a.VMovB32(vCurQl32_1, rdna4.VReg(vPrefQL1+1))
		a.VMovB32(vCurQh_1, rdna4.VReg(vPrefQH1))
		a.VMovB32(vCurSc1, rdna4.VReg(vPrefSc1))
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
			}
			a.VDualAddF32(vS0+0, sNeg32, vS0+0, vS0+1, sNeg32, vS0+1)
			a.VDualAddF32(vS0+2, sNeg32, vS0+2, vS0+3, sNeg32, vS0+3)
			a.VCvtPkRtzF16F32(vWDst+quad*2+0, rdna4.VReg(vS0+0), vS0+1)
			a.VCvtPkRtzF16F32(vWDst+quad*2+1, rdna4.VReg(vS0+2), vS0+3)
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
		a.VDualMovB32(vAcc+t*2+0, rdna4.SImm(0), vAcc+t*2+1, rdna4.SImm(0))
	}

	a.Label("pair_loop")
	a.SAddCoU32(sP, sP, rdna4.SImm(1))
	a.SAddCoU32Lit(sR0QLLo, sR0QLLo, 256)
	a.SAddCoCiU32(sR0QLHi, sR0QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0QHLo, sR0QHLo, 128)
	a.SAddCoCiU32(sR0QHHi, sR0QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0ScLo, sR0ScLo, 32)
	a.SAddCoCiU32(sR0ScHi, sR0ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR0DLo, sR0DLo, 4)
	a.SAddCoCiU32(sR0DHi, sR0DHi, rdna4.SImm(0))

	a.SAddCoU32Lit(sR1QLLo, sR1QLLo, 256)
	a.SAddCoCiU32(sR1QLHi, sR1QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1QHLo, sR1QHLo, 128)
	a.SAddCoCiU32(sR1QHHi, sR1QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1ScLo, sR1ScLo, 32)
	a.SAddCoCiU32(sR1ScHi, sR1ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sR1DLo, sR1DLo, 4)
	a.SAddCoCiU32(sR1DHi, sR1DHi, rdna4.SImm(0))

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
		emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR0Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
			sR0QLLo, sR0QLHi, sR0QHLo, sR0QHHi, sR0ScLo, sR0ScHi, sR0DLo, sR0DHi, sTmp0, sTmp1)
		emitQ6KRowPlanePtrs(a, sWLo, sWHi, sR1Clamped, sRowBytes, sQHPlane, sScPlane, sDPlane,
			sR1QLLo, sR1QLHi, sR1QHLo, sR1QHHi, sR1ScLo, sR1ScHi, sR1DLo, sR1DHi, sTmp0, sTmp1)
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

	emitDecodeQ6KScales1Reg(a, vCurSc0, vCurD0, vSc0)
	emitDecodeToFP16x2(vW0, vCurQl0_0, vCurQl32_0, vCurQh_0)
	emitDecodeQ6KScales1Reg(a, vCurSc1, vCurD1, vSc1)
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
		a.VDualMovB32(vS0+0, rdna4.SImm(0), vS0+1, rdna4.SImm(0))
		a.VDualMovB32(vS0+2, rdna4.SImm(0), vS0+3, rdna4.SImm(0))
		a.VDualDot2AccF32F16(vS0+0, rdna4.VReg(vW0+0), curBuf+0, vS0+1, rdna4.VReg(vW0+2), curBuf+2)
		a.VDualDot2AccF32F16(vS0+2, rdna4.VReg(vW0+4), curBuf+4, vS0+3, rdna4.VReg(vW0+6), curBuf+6)
		a.VDualDot2AccF32F16(vS0+0, rdna4.VReg(vW0+1), curBuf+1, vS0+1, rdna4.VReg(vW0+3), curBuf+3)
		a.VDualDot2AccF32F16(vS0+2, rdna4.VReg(vW0+5), curBuf+5, vS0+3, rdna4.VReg(vW0+7), curBuf+7)

		a.VDualMovB32(vR1S+0, rdna4.SImm(0), vR1S+1, rdna4.SImm(0))
		a.VDualMovB32(vR1S+2, rdna4.SImm(0), vR1S+3, rdna4.SImm(0))
		a.VDualDot2AccF32F16(vR1S+0, rdna4.VReg(vW1+0), curBuf+0, vR1S+1, rdna4.VReg(vW1+2), curBuf+2)
		a.VDualDot2AccF32F16(vR1S+2, rdna4.VReg(vW1+4), curBuf+4, vR1S+3, rdna4.VReg(vW1+6), curBuf+6)
		a.VDualDot2AccF32F16(vR1S+0, rdna4.VReg(vW1+1), curBuf+1, vR1S+1, rdna4.VReg(vW1+3), curBuf+3)
		a.VDualDot2AccF32F16(vR1S+2, rdna4.VReg(vW1+5), curBuf+5, vR1S+3, rdna4.VReg(vW1+7), curBuf+7)

		for q := uint32(0); q < 4; q++ {
			a.VDualFmacF32(vAcc+dt*2+0, rdna4.VReg(vSc0+q), vS0+q, vAcc+dt*2+1, rdna4.VReg(vSc1+q), vR1S+q)
		}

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

	emitStoreRowBatch := func(idx uint32, sRow uint32) {
		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1(fmt.Sprintf("ep_skip_%d", idx))
		a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
		for t := uint32(0); t < 8; t++ {
			if t > 0 {
				a.SCmpLeU32(sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("ep_done_%d", idx))
			}
			vReg := vAcc + t*2 + idx
			rdna4.EmitWave32ReduceSumF32(a, vReg, vS0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMulF32(vReg, sScale, vReg)
			a.VMovB32(vS0, sTmp0)
			a.SCmpEqU32(sAccum, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("ep_ow_%d_%d", idx, t))
			a.GlobalLoadB32(vS0+1, vS0, sYLo, 0)
			a.SWaitLoadCnt(0)
			a.VAddF32(vReg, rdna4.VReg(vReg), vS0+1)
			a.Label(fmt.Sprintf("ep_ow_%d_%d", idx, t))
			a.GlobalStoreB32(vS0, vReg, sYLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			if t+1 < 8 {
				a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
			}
		}
		a.Label(fmt.Sprintf("ep_done_%d", idx))
		a.Label(fmt.Sprintf("ep_skip_%d", idx))
	}
	emitStoreRowBatch(0, sRow0)
	emitStoreRowBatch(1, sRow1)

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

	return finalizeMatVecQ6KSpec(name, a, 96, 64, 8*1024, true)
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
