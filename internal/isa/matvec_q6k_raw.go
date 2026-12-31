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

type q6kRowPtrArgs struct {
	sWLo, sWHi     uint32
	sRowIdx        uint32
	sRowBytes      uint32
	sRowLo, sRowHi uint32
	sTmp0, sTmp1   uint32
}

func emitQ6KRowPtr(a *rdna4.Asm, p q6kRowPtrArgs) {
	a.SMulI32(p.sTmp0, p.sRowIdx, p.sRowBytes)
	a.SMulHiU32(p.sTmp1, p.sRowIdx, p.sRowBytes)
	a.SAddCoU32(p.sRowLo, p.sWLo, p.sTmp0)
	a.SAddCoCiU32(p.sRowHi, p.sWHi, p.sTmp1)
}

type q6kRowPlaneArgs struct {
	sWLo, sWHi   uint32
	sRowIdx      uint32
	sRowBytes    uint32
	sQHPlane     uint32
	sScPlane     uint32
	sDPlane      uint32
	sQLLo, sQLHi uint32
	sQHLo, sQHHi uint32
	sScLo, sScHi uint32
	sDLo, sDHi   uint32
	sTmp0, sTmp1 uint32
}

func emitQ6KRowPlanePtrs(a *rdna4.Asm, p q6kRowPlaneArgs) {
	emitQ6KRowPtr(a, q6kRowPtrArgs{
		sWLo: p.sWLo, sWHi: p.sWHi, sRowIdx: p.sRowIdx, sRowBytes: p.sRowBytes,
		sRowLo: p.sQLLo, sRowHi: p.sQLHi, sTmp0: p.sTmp0, sTmp1: p.sTmp1,
	})
	a.SAddCoU32(p.sQHLo, p.sQLLo, p.sQHPlane)
	a.SAddCoCiU32(p.sQHHi, p.sQLHi, rdna4.SImm(0))
	a.SAddCoU32(p.sScLo, p.sQLLo, p.sScPlane)
	a.SAddCoCiU32(p.sScHi, p.sQLHi, rdna4.SImm(0))
	a.SAddCoU32(p.sDLo, p.sQLLo, p.sDPlane)
	a.SAddCoCiU32(p.sDHi, p.sQLHi, rdna4.SImm(0))
}

type q6kLaneOffArgs struct {
	vLane                  uint32
	vOffQL, vOffQH, vOffSc uint32
	vOffD, vXOff           uint32
	vT0, vT1, vT2          uint32
	fp16X                  bool
}

// emitQ6KLaneOffsets computes Row-SoA 2-block pair offsets from vLane (0..31).
func emitQ6KLaneOffsets(a *rdna4.Asm, p q6kLaneOffArgs) {
	a.VLshrrevB32(p.vT0, rdna4.SImm(4), p.vLane) // bLane (0..1)
	a.VLshrrevB32(p.vT1, rdna4.SImm(3), p.vLane)
	a.VAndB32(p.vT1, rdna4.SImm(1), p.vT1)   // half (0..1)
	a.VAndB32(p.vT2, rdna4.SImm(7), p.vLane) // g4 (0..7)

	a.VLshlrevB32(p.vOffD, rdna4.SImm(1), p.vT0)

	a.VLshrrevB32(p.vOffSc, rdna4.SImm(2), p.vLane)
	a.VAndB32(p.vOffSc, rdna4.SImm(1), p.vOffSc)
	a.VLshlrevB32(p.vOffSc, rdna4.SImm(2), p.vOffSc)
	a.VLshlrevB32(p.vOffQL, rdna4.SImm(3), p.vT1)
	a.VAddNcU32(p.vOffSc, rdna4.VReg(p.vOffSc), p.vOffQL)
	a.VLshlrevB32(p.vOffQH, rdna4.SImm(4), p.vT0)
	a.VAddNcU32(p.vOffSc, rdna4.VReg(p.vOffSc), p.vOffQH)

	a.VLshlrevB32(p.vOffQH, rdna4.SImm(7), p.vT0)
	a.VAddNcU32(p.vOffQL, rdna4.VReg(p.vOffQL), p.vOffQH)
	a.VLshlrevB32(p.vOffQH, rdna4.SImm(4), p.vT2)
	a.VAddNcU32(p.vOffQL, rdna4.VReg(p.vOffQL), p.vOffQH)

	a.VLshlrevB32(p.vOffQH, rdna4.SImm(6), p.vT0)
	a.VLshlrevB32(p.vXOff, rdna4.SImm(3), p.vT2)
	a.VAddNcU32(p.vOffQH, rdna4.VReg(p.vOffQH), p.vXOff)
	a.VLshlrevB32(p.vXOff, rdna4.SImm(2), p.vT1)
	a.VAddNcU32(p.vOffQH, rdna4.VReg(p.vOffQH), p.vXOff)

	a.VLshlrevB32(p.vXOff, rdna4.SImm(10), p.vT0)
	a.VLshlrevB32(p.vT1, rdna4.SImm(9), p.vT1)
	a.VAddNcU32(p.vXOff, rdna4.VReg(p.vXOff), p.vT1)
	a.VLshlrevB32(p.vT2, rdna4.SImm(4), p.vT2)
	a.VAddNcU32(p.vXOff, rdna4.VReg(p.vXOff), p.vT2)
	if p.fp16X {
		a.VLshrrevB32(p.vXOff, rdna4.SImm(1), p.vXOff)
	}
}

// emitDecodeQ6KScales1Reg decodes 4 pre-swizzled signed int8 scales from a single VGPR
// and multiplies by vD using VOPD VDualMulF32 (vSc must be even-aligned!).
func emitDecodeQ6KScales1Reg(a *rdna4.Asm, vScRaw, vD, vSc uint32) {
	a.VBfeI32(vSc+0, rdna4.VReg(vScRaw), rdna4.SImm(0), rdna4.SImm(8))
	a.VBfeI32(vSc+1, rdna4.VReg(vScRaw), rdna4.SImm(8), rdna4.SImm(8))
	a.VBfeI32(vSc+2, rdna4.VReg(vScRaw), rdna4.SImm(16), rdna4.SImm(8))
	a.VBfeI32(vSc+3, rdna4.VReg(vScRaw), rdna4.SImm(24), rdna4.SImm(8))
	for i := range uint32(4) {
		a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
	}
	a.VDualMulF32(vSc+0, rdna4.VReg(vD), vSc+0, vSc+1, rdna4.VReg(vD), vSc+1)
	a.VDualMulF32(vSc+2, rdna4.VReg(vD), vSc+2, vSc+3, rdna4.VReg(vD), vSc+3)
}

const (
	q6k1R_sWLo, q6k1R_sWHi       = 4, 5
	q6k1R_sXLo, q6k1R_sXHi       = 6, 7
	q6k1R_sYLo, q6k1R_sYHi       = 8, 9
	q6k1R_sTmp0, q6k1R_sTmp1     = 10, 11
	q6k1R_sRows, q6k1R_sCols     = 12, 13
	q6k1R_sScale, q6k1R_sAccum   = 14, 15
	q6k1R_sSubID, q6k1R_sRow     = 16, 17
	q6k1R_sQLLo, q6k1R_sQLHi     = 18, 19
	q6k1R_sCurXLo, q6k1R_sCurXHi = 20, 21
	q6k1R_sTokXLo, q6k1R_sTokXHi = 22, 23
	q6k1R_sNPairs, q6k1R_sNB     = 24, 25
	q6k1R_sColsBytes             = 26
	q6k1R_sRowsBytes             = 27
	q6k1R_sP, q6k1R_sNeg32       = 28, 29
	q6k1R_sHasNext               = 30
	q6k1R_sPrefPending           = 31
	q6k1R_sRowBytes              = 32
	q6k1R_sQHLo, q6k1R_sQHHi     = 34, 35
	q6k1R_sScLo, q6k1R_sScHi     = 36, 37
	q6k1R_sDLo, q6k1R_sDHi       = 38, 39
	q6k1R_sQHPlane               = 40
	q6k1R_sScPlane               = 41
	q6k1R_sDPlane                = 42
)

type q6k1RBuilder struct {
	a         *rdna4.Asm
	maxT      int
	vgprCount uint32

	vPrefQL, vPrefQH, vPrefSc, vPrefD    uint32
	vCurQl0, vCurQl32, vCurQh, vCurSc    uint32
	vCurD, vX0, vX1, vQ, vSc             uint32
	vOffQL, vOffQH, vOffSc, vOffD, vXOff uint32
	vS0, vS1, vS2, vS3, vD               uint32
}

func (b *q6k1RBuilder) init(maxT int) {
	base := uint32((maxT + 3) &^ 3)
	b.a = rdna4.NewAsm()
	b.maxT = maxT
	b.vPrefQL = base + 0
	b.vPrefQH = base + 2
	b.vPrefSc = base + 3
	b.vPrefD = base + 4
	b.vCurQl0 = base + 5
	b.vCurQl32 = base + 6
	b.vCurQh = base + 7
	b.vCurSc = base + 8
	b.vCurD = base + 9
	b.vX0 = base + 12
	b.vQ = base + 28
	b.vSc = base + 44
	b.vOffQL = base + 48
	b.vOffQH = base + 49
	b.vOffSc = base + 50
	b.vOffD = base + 51
	b.vXOff = base + 52
	b.vS0 = base + 54
	b.vS1 = base + 55
	b.vS2 = base + 56
	b.vS3 = base + 57
	b.vD = base + 58
	b.vX1 = base + 60
	totalV := base + 60
	if maxT > 1 {
		totalV = base + 76
	}
	b.vgprCount = ((totalV + 7) / 8) * 8
}

func (b *q6k1RBuilder) emitLoadPair() {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB64Ex(b.vPrefQL, b.vOffQL, q6k1R_sQLLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(b.vPrefQH, b.vOffQH, q6k1R_sQHLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB32(b.vPrefSc, b.vOffSc, q6k1R_sScLo, 0)
	a.GlobalLoadU16(b.vPrefD, b.vOffD, q6k1R_sDLo, 0)
}

func (b *q6k1RBuilder) emitCommitPair() {
	a := b.a
	a.VMovB32(b.vCurQl0, rdna4.VReg(b.vPrefQL+0))
	a.VMovB32(b.vCurQl32, rdna4.VReg(b.vPrefQL+1))
	a.VMovB32(b.vCurQh, rdna4.VReg(b.vPrefQH))
	a.VMovB32(b.vCurSc, rdna4.VReg(b.vPrefSc))
	a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vPrefD), false)
}

func (b *q6k1RBuilder) emitDecode() {
	a := b.a
	emitDecodeQ6KScales1Reg(a, b.vCurSc, b.vCurD, b.vSc)
	for k := range uint32(4) {
		sh := k * 8
		a.VBfeU32(b.vS0, rdna4.VReg(b.vCurQl0), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(b.vS1, rdna4.VReg(b.vCurQl32), rdna4.SImm(sh), rdna4.SImm(8))
		a.VBfeU32(b.vS2, rdna4.VReg(b.vCurQh), rdna4.SImm(sh), rdna4.SImm(8))

		a.VAndB32(b.vS3, rdna4.SImm(15), b.vS0)
		a.VAndB32(b.vD, rdna4.SImm(3), b.vS2)
		a.VLshlAddU32(b.vS3, rdna4.VReg(b.vD), rdna4.SImm(4), rdna4.VReg(b.vS3))
		a.VCvtF32U32(b.vQ+0+k, rdna4.VReg(b.vS3))
		a.VAddF32(b.vQ+0+k, q6k1R_sNeg32, b.vQ+0+k)

		a.VAndB32(b.vS3, rdna4.SImm(15), b.vS1)
		a.VBfeU32(b.vD, rdna4.VReg(b.vS2), rdna4.SImm(2), rdna4.SImm(2))
		a.VLshlAddU32(b.vS3, rdna4.VReg(b.vD), rdna4.SImm(4), rdna4.VReg(b.vS3))
		a.VCvtF32U32(b.vQ+4+k, rdna4.VReg(b.vS3))
		a.VAddF32(b.vQ+4+k, q6k1R_sNeg32, b.vQ+4+k)

		a.VLshrrevB32(b.vS3, rdna4.SImm(4), b.vS0)
		a.VBfeU32(b.vD, rdna4.VReg(b.vS2), rdna4.SImm(4), rdna4.SImm(2))
		a.VLshlAddU32(b.vS3, rdna4.VReg(b.vD), rdna4.SImm(4), rdna4.VReg(b.vS3))
		a.VCvtF32U32(b.vQ+8+k, rdna4.VReg(b.vS3))
		a.VAddF32(b.vQ+8+k, q6k1R_sNeg32, b.vQ+8+k)

		a.VLshrrevB32(b.vS3, rdna4.SImm(4), b.vS1)
		a.VLshrrevB32(b.vD, rdna4.SImm(6), b.vS2)
		a.VLshlAddU32(b.vS3, rdna4.VReg(b.vD), rdna4.SImm(4), rdna4.VReg(b.vS3))
		a.VCvtF32U32(b.vQ+12+k, rdna4.VReg(b.vS3))
		a.VAddF32(b.vQ+12+k, q6k1R_sNeg32, b.vQ+12+k)
	}
}

func (b *q6k1RBuilder) emitDotToken(t, vXSrc uint32) {
	a := b.a
	a.VMulF32(b.vS0, rdna4.VReg(b.vQ+0), vXSrc+0)
	a.VMulF32(b.vS1, rdna4.VReg(b.vQ+4), vXSrc+4)
	a.VMulF32(b.vS2, rdna4.VReg(b.vQ+8), vXSrc+8)
	a.VMulF32(b.vS3, rdna4.VReg(b.vQ+12), vXSrc+12)
	for k := uint32(1); k < 4; k++ {
		a.VFmacF32(b.vS0, rdna4.VReg(b.vQ+0+k), vXSrc+0+k)
		a.VFmacF32(b.vS1, rdna4.VReg(b.vQ+4+k), vXSrc+4+k)
		a.VFmacF32(b.vS2, rdna4.VReg(b.vQ+8+k), vXSrc+8+k)
		a.VFmacF32(b.vS3, rdna4.VReg(b.vQ+12+k), vXSrc+12+k)
	}
	a.VFmacF32(t, rdna4.VReg(b.vSc+0), b.vS0)
	a.VFmacF32(t, rdna4.VReg(b.vSc+1), b.vS1)
	a.VFmacF32(t, rdna4.VReg(b.vSc+2), b.vS2)
	a.VFmacF32(t, rdna4.VReg(b.vSc+3), b.vS3)
}

func (b *q6k1RBuilder) emitPairLoop() {
	a := b.a
	a.Label("pair_loop")
	a.SClause(3)
	a.GlobalLoadB128(b.vX0+0, b.vXOff, q6k1R_sCurXLo, 0)
	a.GlobalLoadB128(b.vX0+4, b.vXOff, q6k1R_sCurXLo, 128)
	a.GlobalLoadB128(b.vX0+8, b.vXOff, q6k1R_sCurXLo, 256)
	a.GlobalLoadB128(b.vX0+12, b.vXOff, q6k1R_sCurXLo, 384)
	if b.maxT > 1 {
		a.SAddCoU32(q6k1R_sTokXLo, q6k1R_sCurXLo, q6k1R_sColsBytes)
		a.SAddCoCiU32(q6k1R_sTokXHi, q6k1R_sCurXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(b.vX1+0, b.vXOff, q6k1R_sTokXLo, 0)
		a.GlobalLoadB128(b.vX1+4, b.vXOff, q6k1R_sTokXLo, 128)
		a.GlobalLoadB128(b.vX1+8, b.vXOff, q6k1R_sTokXLo, 256)
		a.GlobalLoadB128(b.vX1+12, b.vXOff, q6k1R_sTokXLo, 384)
	}
	a.SAddCoU32(q6k1R_sP, q6k1R_sP, rdna4.SImm(1))
	a.SAddCoU32Lit(q6k1R_sQLLo, q6k1R_sQLLo, 256)
	a.SAddCoCiU32(q6k1R_sQLHi, q6k1R_sQLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6k1R_sQHLo, q6k1R_sQHLo, 128)
	a.SAddCoCiU32(q6k1R_sQHHi, q6k1R_sQHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6k1R_sScLo, q6k1R_sScLo, 32)
	a.SAddCoCiU32(q6k1R_sScHi, q6k1R_sScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6k1R_sDLo, q6k1R_sDLo, 4)
	a.SAddCoCiU32(q6k1R_sDHi, q6k1R_sDHi, rdna4.SImm(0))
	a.SCmpLtU32(q6k1R_sP, q6k1R_sNPairs)
	a.SCSelectB32(q6k1R_sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SMovB32(q6k1R_sPrefPending, rdna4.SImm(0))
	if b.maxT <= 2 {
		a.SCmpEqU32(q6k1R_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_pref_early")
		b.emitLoadPair()
		a.SMovB32(q6k1R_sPrefPending, rdna4.SImm(1))
		a.Label("skip_pref_early")
	}

	b.emitDecode()
	a.SCmpEqU32(q6k1R_sPrefPending, rdna4.SImm(0))
	a.SCBranchSCC1("wait_x0_last")
	a.SWaitLoadCnt(4)
	a.SBranch("wait_x0_done")
	a.Label("wait_x0_last")
	a.SWaitLoadCnt(0)
	a.Label("wait_x0_done")

	b.emitDotToken(0, b.vX0)
	for t := uint32(1); t < uint32(b.maxT); t++ {
		curX, nxtX := b.vX1, b.vX0
		if t&1 == 0 {
			curX, nxtX = b.vX0, b.vX1
		}
		if t >= 2 {
			a.SCmpEqU32(q6k1R_sPrefPending, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("wt_x0_%d", t))
			a.SWaitLoadCnt(4)
			a.SBranch(fmt.Sprintf("wt_xd_%d", t))
			a.Label(fmt.Sprintf("wt_x0_%d", t))
			a.SWaitLoadCnt(0)
			a.Label(fmt.Sprintf("wt_xd_%d", t))
		}
		if int(t+1) < b.maxT {
			a.SAddCoU32(q6k1R_sTokXLo, q6k1R_sTokXLo, q6k1R_sColsBytes)
			a.SAddCoCiU32(q6k1R_sTokXHi, q6k1R_sTokXHi, rdna4.SImm(0))
			a.SClause(3)
			a.GlobalLoadB128(nxtX+0, b.vXOff, q6k1R_sTokXLo, 0)
			a.GlobalLoadB128(nxtX+4, b.vXOff, q6k1R_sTokXLo, 128)
			a.GlobalLoadB128(nxtX+8, b.vXOff, q6k1R_sTokXLo, 256)
			a.GlobalLoadB128(nxtX+12, b.vXOff, q6k1R_sTokXLo, 384)
			if int(t+2) == b.maxT {
				a.SCmpEqU32(q6k1R_sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("skip_xpre_%d", t))
				b.emitLoadPair()
				a.SMovB32(q6k1R_sPrefPending, rdna4.SImm(1))
				a.Label(fmt.Sprintf("skip_xpre_%d", t))
			}
		}
		b.emitDotToken(t, curX)
	}

	a.SCmpEqU32(q6k1R_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	b.emitCommitPair()
	a.SAddCoU32Lit(q6k1R_sCurXLo, q6k1R_sCurXLo, 2048)
	a.SAddCoCiU32(q6k1R_sCurXHi, q6k1R_sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")
}

func buildMatVecQ6K1RRawCore(name string, maxT int) rdna4.KernelSpec {
	var b q6k1RBuilder
	b.init(maxT)
	a := b.a
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q6k1R_sWLo, 0, 0x00)
	a.SLoadB64(q6k1R_sYLo, 0, 0x10)
	a.SLoadB128(q6k1R_sRows, 0, 0x28)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(b.vS1, rdna4.SImm(5), 0)
	a.VReadLaneB32(q6k1R_sSubID, b.vS1, rdna4.SImm(0))
	a.VAndB32(b.vS0, rdna4.SImm(31), 0)

	a.SMulI32Lit(q6k1R_sRow, 2, 4)
	a.SAddCoU32(q6k1R_sRow, q6k1R_sRow, q6k1R_sSubID)
	a.SCmpGeU32(q6k1R_sRow, q6k1R_sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(q6k1R_sNPairs, q6k1R_sCols, rdna4.SImm(9))
	a.SCmpEqU32(q6k1R_sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(q6k1R_sNB, q6k1R_sCols, rdna4.SImm(8))
	a.SMulI32Lit(q6k1R_sRowBytes, q6k1R_sNB, 210)
	a.SLshlB32(q6k1R_sQHPlane, q6k1R_sNB, rdna4.SImm(7))
	a.SMulI32Lit(q6k1R_sScPlane, q6k1R_sNB, 192)
	a.SMulI32Lit(q6k1R_sDPlane, q6k1R_sNB, 208)
	a.SLshlB32(q6k1R_sColsBytes, q6k1R_sCols, rdna4.SImm(2))
	a.SLshlB32(q6k1R_sRowsBytes, q6k1R_sRows, rdna4.SImm(2))
	a.SMovB32Lit(q6k1R_sNeg32, 0xC2000000)

	emitQ6KRowPlanePtrs(a, q6kRowPlaneArgs{
		sWLo: q6k1R_sWLo, sWHi: q6k1R_sWHi, sRowIdx: q6k1R_sRow, sRowBytes: q6k1R_sRowBytes,
		sQHPlane: q6k1R_sQHPlane, sScPlane: q6k1R_sScPlane, sDPlane: q6k1R_sDPlane,
		sQLLo: q6k1R_sQLLo, sQLHi: q6k1R_sQLHi, sQHLo: q6k1R_sQHLo, sQHHi: q6k1R_sQHHi,
		sScLo: q6k1R_sScLo, sScHi: q6k1R_sScHi, sDLo: q6k1R_sDLo, sDHi: q6k1R_sDHi,
		sTmp0: q6k1R_sTmp0, sTmp1: q6k1R_sTmp1,
	})
	emitQ6KLaneOffsets(a, q6kLaneOffArgs{
		vLane: b.vS0, vOffQL: b.vOffQL, vOffQH: b.vOffQH, vOffSc: b.vOffSc,
		vOffD: b.vOffD, vXOff: b.vXOff, vT0: b.vS1, vT1: b.vS2, vT2: b.vS3,
	})

	b.emitLoadPair()
	a.SWaitLoadCnt(0)
	b.emitCommitPair()

	a.SMovB32(q6k1R_sCurXLo, q6k1R_sXLo)
	a.SMovB32(q6k1R_sCurXHi, q6k1R_sXHi)
	a.SMovB32(q6k1R_sP, rdna4.SImm(0))
	for t := range uint32(maxT) {
		a.VMovB32(t, rdna4.SImm(0))
	}

	b.emitPairLoop()

	a.SLshlB32(q6k1R_sTmp0, q6k1R_sRow, rdna4.SImm(2))
	for t := range uint32(maxT) {
		rdna4.EmitWave32ReduceSumF32(a, t, b.vS0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(t, q6k1R_sScale, t)
		a.VMovB32(b.vS0, q6k1R_sTmp0)
		a.SCmpEqU32(q6k1R_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", t))
		a.GlobalLoadB32(b.vS1, b.vS0, q6k1R_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(t, rdna4.VReg(t), b.vS1)
		a.Label(fmt.Sprintf("st_ow_%d", t))
		a.GlobalStoreB32(b.vS0, t, q6k1R_sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < uint32(maxT) {
			a.SAddCoU32(q6k1R_sTmp0, q6k1R_sTmp0, q6k1R_sRowsBytes)
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
	return finalizeMatVecQ6KSpec(name, a, b.vgprCount, 48, 0, false)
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
