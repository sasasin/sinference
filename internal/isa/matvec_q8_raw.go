package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ8SoABatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Q8_0 Row-SoA MatVec kernel for fixed batchT (1..8), 100% compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/8), 1, 1), localX = 128 (4 waves, 2 rows/wave).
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
func BuildMatVecQ8SoACoopRawSpec(name string) rdna4.KernelSpec {
	return buildMatVecQ8SoARawCore(name, 4, 16, true)
}

func buildMatVecQ8SoARawCore(name string, rowsPerWave, maxT int, dynamicT bool) rdna4.KernelSpec {
	return buildMatVecQ8SoARawCoreTH(name, rowsPerWave, maxT, dynamicT, rdna4.THLoadRTNT, rdna4.THDefault)
}

const (
	q8r_sWLo, q8r_sWHi       = 4, 5
	q8r_sXLo, q8r_sXHi       = 6, 7
	q8r_sYLo, q8r_sYHi       = 8, 9
	q8r_sTmp0, q8r_sTmp1     = 10, 11
	q8r_sRows, q8r_sCols     = 12, 13
	q8r_sScale, q8r_sAccum   = 14, 15
	q8r_sBatchT, q8r_sSubID  = 16, 17
	q8r_sRow0, q8r_sRow1     = 18, 19
	q8r_sRowEnd, q8r_sRowB   = 20, 21
	q8r_sSc0Lo, q8r_sSc0Hi   = 22, 23
	q8r_sQs0Lo, q8r_sQs0Hi   = 24, 25
	q8r_sSc1Lo, q8r_sSc1Hi   = 26, 27
	q8r_sQs1Lo, q8r_sQs1Hi   = 28, 29
	q8r_sCurXLo, q8r_sCurXHi = 30, 31
	q8r_sTokXLo, q8r_sTokXHi = 32, 33
	q8r_sScaleBytes          = 34
	q8r_sColsBytes           = 35
	q8r_sRowsBytes           = 36
	q8r_sNb, q8r_sFull16     = 37, 38
	q8r_sRem, q8r_sB         = 39, 40
	q8r_sHasNext             = 41
	q8r_sRowsLast            = 42
	q8r_sSaveExec, q8r_sPIdx = 43, 44
	q8r_sTmp2                = 45
)

type matVecQ8SoABuilder struct {
	a           *rdna4.Asm
	rowsPerWave int
	maxT        int
	dynamicT    bool
	useSmemX    bool
	thW, thX    uint32
	vgprCount   uint32
	ldsBytes    uint32

	vPrefQ0, vPrefQ1, vPrefD0, vPrefD1 uint32
	vCurQ0, vCurQ1, vCurD0, vCurD1     uint32
	vR0, vR1, vX0, vX1                 uint32
	vW0, vW1, vXBufA, vXBufB           uint32
	vLane, vQsOff, vScOff, vXOff       uint32
	vXGlobOff, vXStoreOff              uint32
	vDot0a, vDot0b, vDot1a, vDot1b     uint32
}

func (b *matVecQ8SoABuilder) init(rowsPerWave, maxT int, dynamicT bool, thW, thX uint32) {
	b.a = rdna4.NewAsm()
	b.rowsPerWave = rowsPerWave
	b.maxT = maxT
	b.dynamicT = dynamicT
	b.useSmemX = dynamicT
	b.thW = thW
	b.thX = thX

	base := uint32(2 * maxT)
	b.vPrefQ0, b.vPrefQ1 = base+0, base+4
	b.vPrefD0, b.vPrefD1 = base+8, base+9
	b.vCurQ0, b.vCurQ1 = base+10, base+14
	b.vCurD0, b.vCurD1 = base+18, base+19
	b.vR0, b.vR1, b.vX0 = base+20, base+24, base+28

	switch {
	case b.useSmemX:
		b.vW0, b.vW1 = base+20, base+28
		b.vXBufA, b.vXBufB = base+36, base+44
		b.vX0 = b.vXBufA
		b.vLane, b.vQsOff, b.vScOff, b.vXOff = base+52, base+53, base+54, base+55
		b.vXGlobOff, b.vXStoreOff = base+56, base+57
		b.vDot0a, b.vDot0b, b.vDot1b, b.vDot1a = base+58, base+59, base+60, base+61
		b.vgprCount = ((base + 62 + 7) / 8) * 8
		b.ldsBytes = 8 * 1024
	case maxT == 1:
		b.vLane, b.vQsOff, b.vScOff, b.vXOff = base+44, base+45, base+46, base+47
		b.vDot0a, b.vDot0b, b.vDot1b, b.vDot1a = base+48, base+49, base+50, base+51
		b.vgprCount = ((base + 52 + 7) / 8) * 8
	default:
		b.vX1 = base + 44
		b.vLane, b.vQsOff, b.vScOff, b.vXOff = base+60, base+61, base+62, base+63
		b.vgprCount = ((base + 64 + 7) / 8) * 8
	}
}

func (b *matVecQ8SoABuilder) emitLoad512(q0, q1, d0, d1 uint32) {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB128Ex(q0, b.vQsOff, q8r_sQs0Lo, 0, b.thW, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q1, b.vQsOff, q8r_sQs1Lo, 0, b.thW, rdna4.ScopeCU)
	a.GlobalLoadU16(d0, b.vScOff, q8r_sSc0Lo, 0)
	a.GlobalLoadU16(d1, b.vScOff, q8r_sSc1Lo, 0)
}

func (b *matVecQ8SoABuilder) emitLoad4Toks(vDst, tBase, w uint32, tag string) {
	a := b.a
	off := int32(w * 16)
	if tBase == 0 {
		a.SMovB32(q8r_sTokXLo, q8r_sCurXLo)
		a.SMovB32(q8r_sTokXHi, q8r_sCurXHi)
	} else {
		a.SMulI32(q8r_sTmp0, q8r_sColsBytes, rdna4.SImm(tBase))
		a.SAddCoU32(q8r_sTokXLo, q8r_sCurXLo, q8r_sTmp0)
		a.SAddCoCiU32(q8r_sTokXHi, q8r_sCurXHi, rdna4.SImm(0))
	}
	a.GlobalLoadB128(vDst+0, b.vXOff, q8r_sTokXLo, off)
	for dt := uint32(1); dt < 4; dt++ {
		t := tBase + dt
		if int(t) >= b.maxT {
			break
		}
		if b.dynamicT {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("%s_lddone", tag))
		}
		a.SAddCoU32(q8r_sTokXLo, q8r_sTokXLo, q8r_sColsBytes)
		a.SAddCoCiU32(q8r_sTokXHi, q8r_sTokXHi, rdna4.SImm(0))
		a.GlobalLoadB128(vDst+dt*4, b.vXOff, q8r_sTokXLo, off)
	}
	if b.dynamicT {
		a.Label(fmt.Sprintf("%s_lddone", tag))
	}
}

func (b *matVecQ8SoABuilder) emitDecodeWord(w uint32) {
	a := b.a
	for k := range uint32(4) {
		a.VBfeI32(b.vR0+k, rdna4.VReg(b.vCurQ0+w), rdna4.SImm(k*8), rdna4.SImm(8))
		a.VBfeI32(b.vR1+k, rdna4.VReg(b.vCurQ1+w), rdna4.SImm(k*8), rdna4.SImm(8))
	}
	for k := range uint32(4) {
		a.VCvtF32I32(b.vR0+k, rdna4.VReg(b.vR0+k))
		a.VCvtF32I32(b.vR1+k, rdna4.VReg(b.vR1+k))
	}
	if b.dynamicT || b.maxT == 1 {
		if b.dynamicT {
			a.VCvtPkRtzF16F32(b.vR0+0, rdna4.VReg(b.vR0+0), b.vR0+1)
			a.VCvtPkRtzF16F32(b.vR0+1, rdna4.VReg(b.vR0+2), b.vR0+3)
			a.VCvtPkRtzF16F32(b.vR1+0, rdna4.VReg(b.vR1+0), b.vR1+1)
			a.VCvtPkRtzF16F32(b.vR1+1, rdna4.VReg(b.vR1+2), b.vR1+3)
		}
		return
	}
	for k := range uint32(4) {
		a.VMulF32(b.vR0+k, rdna4.VReg(b.vCurD0), b.vR0+k)
		a.VMulF32(b.vR1+k, rdna4.VReg(b.vCurD1), b.vR1+k)
	}
}

func (b *matVecQ8SoABuilder) emitFMA4Toks(vSrc, tBase uint32, tag string) {
	a := b.a
	for dt := range uint32(4) {
		t := tBase + dt
		if int(t) >= b.maxT {
			break
		}
		if b.dynamicT && dt > 0 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("%s_fmadone", tag))
		}
		if b.dynamicT {
			a.VCvtPkRtzF16F32(b.vR0+2, rdna4.VReg(vSrc+dt*4+0), vSrc+dt*4+1)
			a.VCvtPkRtzF16F32(b.vR0+3, rdna4.VReg(vSrc+dt*4+2), vSrc+dt*4+3)
			a.VMovB32(b.vR1+2, rdna4.SImm(0))
			a.VMovB32(b.vR1+3, rdna4.SImm(0))
			a.VDot2F32F16(b.vR1+2, rdna4.VReg(b.vR0+0), rdna4.VReg(b.vR0+2), rdna4.VReg(b.vR1+2))
			a.VDot2F32F16(b.vR1+2, rdna4.VReg(b.vR0+1), rdna4.VReg(b.vR0+3), rdna4.VReg(b.vR1+2))
			a.VDot2F32F16(b.vR1+3, rdna4.VReg(b.vR1+0), rdna4.VReg(b.vR0+2), rdna4.VReg(b.vR1+3))
			a.VDot2F32F16(b.vR1+3, rdna4.VReg(b.vR1+1), rdna4.VReg(b.vR0+3), rdna4.VReg(b.vR1+3))
			if b.useSmemX {
				a.VDualFmacF32(t*2+0, rdna4.VReg(b.vCurD0), b.vR1+2, t*2+1, rdna4.VReg(b.vCurD1), b.vR1+3)
			} else {
				a.VFmacF32(t, rdna4.VReg(b.vCurD0), b.vR1+2)
				a.VFmacF32(uint32(b.maxT)+t, rdna4.VReg(b.vCurD1), b.vR1+3)
			}
		} else {
			for k := range uint32(4) {
				a.VFmacF32(t, rdna4.VReg(b.vR0+k), vSrc+dt*4+k)
				a.VFmacF32(uint32(b.maxT)+t, rdna4.VReg(b.vR1+k), vSrc+dt*4+k)
			}
		}
	}
	if b.dynamicT {
		a.Label(fmt.Sprintf("%s_fmadone", tag))
	}
}

func (b *matVecQ8SoABuilder) emitSetPairPtrs(rowA, rowB uint32) {
	a := b.a
	a.SMinU32(q8r_sTmp0, rowA, q8r_sRowsLast)
	a.SMulI32(q8r_sTmp1, q8r_sTmp0, q8r_sRowB)
	a.SMulHiU32(q8r_sTmp2, q8r_sTmp0, q8r_sRowB)
	a.SAddCoU32(q8r_sSc0Lo, q8r_sWLo, q8r_sTmp1)
	a.SAddCoCiU32(q8r_sSc0Hi, q8r_sWHi, q8r_sTmp2)
	a.SAddCoU32(q8r_sQs0Lo, q8r_sSc0Lo, q8r_sScaleBytes)
	a.SAddCoCiU32(q8r_sQs0Hi, q8r_sSc0Hi, rdna4.SImm(0))

	a.SMinU32(q8r_sTmp0, rowB, q8r_sRowsLast)
	a.SMulI32(q8r_sTmp1, q8r_sTmp0, q8r_sRowB)
	a.SMulHiU32(q8r_sTmp2, q8r_sTmp0, q8r_sRowB)
	a.SAddCoU32(q8r_sSc1Lo, q8r_sWLo, q8r_sTmp1)
	a.SAddCoCiU32(q8r_sSc1Hi, q8r_sWHi, q8r_sTmp2)
	a.SAddCoU32(q8r_sQs1Lo, q8r_sSc1Lo, q8r_sScaleBytes)
	a.SAddCoCiU32(q8r_sQs1Hi, q8r_sSc1Hi, rdna4.SImm(0))
}

func (b *matVecQ8SoABuilder) emitSmemX8StageAndDot() {
	a := b.a
	regFor := func(dt uint32) uint32 {
		regs := [8]uint32{b.vXBufA, b.vXBufA + 4, b.vXBufB, b.vXBufB + 4, b.vW0, b.vW0 + 4, b.vW1, b.vW1 + 4}
		return regs[dt]
	}
	a.SMovB32(q8r_sTokXLo, q8r_sCurXLo)
	a.SMovB32(q8r_sTokXHi, q8r_sCurXHi)
	for dt := range uint32(8) {
		if dt > 0 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("q8x0_ld_done")
			a.SAddCoU32(q8r_sTokXLo, q8r_sTokXLo, q8r_sColsBytes)
			a.SAddCoCiU32(q8r_sTokXHi, q8r_sTokXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB128(regFor(dt), b.vXGlobOff, q8r_sTokXLo, 0)
	}
	a.Label("q8x0_ld_done")
	a.SWaitLoadCnt(0)
	for dt := range uint32(8) {
		if dt > 0 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("q8x0_st_done")
		}
		r := regFor(dt)
		a.VCvtPkRtzF16F32(r+0, rdna4.VReg(r+0), r+1)
		a.VCvtPkRtzF16F32(r+1, rdna4.VReg(r+2), r+3)
		a.DSStoreB64(b.vXStoreOff, r, uint16(dt*1024))
	}
	a.Label("q8x0_st_done")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *matVecQ8SoABuilder) emitDotSmemX8(tStart uint32, tag string) {
	a := b.a
	a.SClause(1)
	a.DSLoadB128(b.vXBufA+0, b.vXOff, 0)
	a.DSLoadB128(b.vXBufA+4, b.vXOff, 16)
	for dt := range uint32(8) {
		t := tStart + dt
		curBuf, nxtBuf := b.vXBufA, b.vXBufB
		if dt&1 == 1 {
			curBuf, nxtBuf = b.vXBufB, b.vXBufA
		}
		a.SWaitDSCnt(0)
		if dt+1 < 8 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t+1))
			a.SCBranchSCC1(fmt.Sprintf("%s_nopre_%d", tag, dt))
			offNxt := uint16((dt + 1) * 1024)
			a.SClause(1)
			a.DSLoadB128(nxtBuf+0, b.vXOff, offNxt+0)
			a.DSLoadB128(nxtBuf+4, b.vXOff, offNxt+16)
			a.Label(fmt.Sprintf("%s_nopre_%d", tag, dt))
		}
		a.VDualMovB32(b.vDot0a, rdna4.SImm(0), b.vDot0b, rdna4.SImm(0))
		a.VDualMovB32(b.vDot1a, rdna4.SImm(0), b.vDot1b, rdna4.SImm(0))
		for j := range uint32(4) {
			a.VDualDot2AccF32F16(b.vDot0a, rdna4.VReg(b.vW0+j*2+0), curBuf+j*2+0, b.vDot0b, rdna4.VReg(b.vW0+j*2+1), curBuf+j*2+1)
			a.VDualDot2AccF32F16(b.vDot1a, rdna4.VReg(b.vW1+j*2+0), curBuf+j*2+0, b.vDot1b, rdna4.VReg(b.vW1+j*2+1), curBuf+j*2+1)
		}
		a.VDualAddF32(b.vDot0a, rdna4.VReg(b.vDot0a), b.vDot0b, b.vDot1a, rdna4.VReg(b.vDot1a), b.vDot1b)
		a.VDualFmacF32(t*2+0, rdna4.VReg(b.vCurD0), b.vDot0a, t*2+1, rdna4.VReg(b.vCurD1), b.vDot1a)
		if dt+1 < 8 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t+1))
			a.SCBranchSCC1(tag + "_dot_done")
		}
	}
	a.Label(tag + "_dot_done")
}

func (b *matVecQ8SoABuilder) emitSmemXHiPass() {
	a := b.a
	a.SBarrier()
	a.SMulI32(q8r_sTmp0, q8r_sColsBytes, rdna4.SImm(8))
	a.SMulHiU32(q8r_sTmp1, q8r_sColsBytes, rdna4.SImm(8))
	a.SAddCoU32(q8r_sTokXLo, q8r_sCurXLo, q8r_sTmp0)
	a.SAddCoCiU32(q8r_sTokXHi, q8r_sCurXHi, q8r_sTmp1)
	for chunk := range uint32(2) {
		tBase := 8 + chunk*4
		if chunk > 0 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(tBase))
			a.SCBranchSCC1("q8_hi_ld_all_done")
		}
		for dt := range uint32(4) {
			t := tBase + dt
			if chunk != 0 || dt != 0 {
				a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("q8_hi_ld_%d", chunk))
				a.SAddCoU32(q8r_sTokXLo, q8r_sTokXLo, q8r_sColsBytes)
				a.SAddCoCiU32(q8r_sTokXHi, q8r_sTokXHi, rdna4.SImm(0))
			}
			a.GlobalLoadB128(b.vXBufA+dt*4, b.vXGlobOff, q8r_sTokXLo, 0)
		}
		a.Label(fmt.Sprintf("q8_hi_ld_%d", chunk))
		a.SWaitLoadCnt(0)
		for dt := range uint32(4) {
			t := tBase + dt
			if dt > 0 {
				a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t))
				a.SCBranchSCC1(fmt.Sprintf("q8_hi_st_%d", chunk))
			}
			reg := b.vXBufA + dt*4
			a.VCvtPkRtzF16F32(reg+0, rdna4.VReg(reg+0), reg+1)
			a.VCvtPkRtzF16F32(reg+1, rdna4.VReg(reg+2), reg+3)
			a.DSStoreB64(b.vXStoreOff, reg, uint16((chunk*4+dt)*1024))
		}
		a.Label(fmt.Sprintf("q8_hi_st_%d", chunk))
	}
	a.Label("q8_hi_ld_all_done")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("q8_skip_pref_hi")
	b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
	a.Label("q8_skip_pref_hi")
	b.emitDotSmemX8(8, "q8d8")
}

func (b *matVecQ8SoABuilder) emitPairLoopSmemX() {
	a := b.a
	a.SAddCoU32(q8r_sRow1, q8r_sRow0, rdna4.SImm(1))
	b.emitSetPairPtrs(q8r_sRow0, q8r_sRow1)
	a.SCmpEqU32(q8r_sFull16, rdna4.SImm(0))
	a.SCBranchSCC1("pair_row_loop")
	b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
	a.SWaitLoadCnt(0)

	a.Label("pair_row_loop")
	a.SAddCoU32(q8r_sRow1, q8r_sRow0, rdna4.SImm(1))
	a.SMovB32(q8r_sCurXLo, q8r_sXLo)
	a.SMovB32(q8r_sCurXHi, q8r_sXHi)
	a.SMovB32(q8r_sB, rdna4.SImm(0))
	for t := range uint32(2 * b.maxT) {
		a.VMovB32(t, rdna4.SImm(0))
	}
	a.SCmpEqU32(q8r_sFull16, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")
	a.VLshlrevB32(b.vXOff, rdna4.SImm(5), b.vLane)

	a.Label("blk16_loop")
	for i := range uint32(4) {
		a.VMovB32(b.vCurQ0+i, rdna4.VReg(b.vPrefQ0+i))
		a.VMovB32(b.vCurQ1+i, rdna4.VReg(b.vPrefQ1+i))
	}
	a.VMovB32(b.vCurD0, rdna4.VReg(b.vPrefD0))
	a.VMovB32(b.vCurD1, rdna4.VReg(b.vPrefD1))
	b.emitAdvanceWPtrsSmemX()
	b.emitSmemX8StageAndDot()

	a.SCmpGtU32(q8r_sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("q8_skip_pref_top")
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("q8_skip_pref_top")
	b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
	a.Label("q8_skip_pref_top")

	a.VCvtF32F16E64(b.vCurD0, rdna4.VReg(b.vCurD0), false)
	a.VCvtF32F16E64(b.vCurD1, rdna4.VReg(b.vCurD1), false)
	for w := range uint32(4) {
		for k := range uint32(4) {
			a.VBfeI32(b.vXBufA+k, rdna4.VReg(b.vCurQ0+w), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VBfeI32(b.vXBufB+k, rdna4.VReg(b.vCurQ1+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := range uint32(4) {
			a.VCvtF32I32(b.vXBufA+k, rdna4.VReg(b.vXBufA+k))
			a.VCvtF32I32(b.vXBufB+k, rdna4.VReg(b.vXBufB+k))
		}
		a.VCvtPkRtzF16F32(b.vW0+w*2+0, rdna4.VReg(b.vXBufA+0), b.vXBufA+1)
		a.VCvtPkRtzF16F32(b.vW0+w*2+1, rdna4.VReg(b.vXBufA+2), b.vXBufA+3)
		a.VCvtPkRtzF16F32(b.vW1+w*2+0, rdna4.VReg(b.vXBufB+0), b.vXBufB+1)
		a.VCvtPkRtzF16F32(b.vW1+w*2+1, rdna4.VReg(b.vXBufB+2), b.vXBufB+3)
	}
	b.emitDotSmemX8(0, "q8d0")

	a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("q8_smemx_done")
	b.emitSmemXHiPass()
	a.Label("q8_smemx_done")

	a.SBarrier()
	a.SAddCoU32Lit(q8r_sCurXLo, q8r_sCurXLo, 2048)
	a.SAddCoCiU32(q8r_sCurXHi, q8r_sCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("q8_restore_xoff")
	a.SWaitLoadCnt(0)
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(1))
	a.SCBranchSCC1("blk16_loop")
	a.SBranch("reduce_store")
	a.Label("q8_restore_xoff")
	a.VLshlrevB32(b.vXOff, rdna4.SImm(6), b.vLane)
}

func (b *matVecQ8SoABuilder) emitAdvanceWPtrsSmemX() {
	a := b.a
	a.SAddCoU32(q8r_sB, q8r_sB, rdna4.SImm(16))
	a.SAddCoU32Lit(q8r_sQs0Lo, q8r_sQs0Lo, 512)
	a.SAddCoCiU32(q8r_sQs0Hi, q8r_sQs0Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(q8r_sQs1Lo, q8r_sQs1Lo, 512)
	a.SAddCoCiU32(q8r_sQs1Hi, q8r_sQs1Hi, rdna4.SImm(0))
	a.SAddCoU32(q8r_sSc0Lo, q8r_sSc0Lo, rdna4.SImm(32))
	a.SAddCoCiU32(q8r_sSc0Hi, q8r_sSc0Hi, rdna4.SImm(0))
	a.SAddCoU32(q8r_sSc1Lo, q8r_sSc1Lo, rdna4.SImm(32))
	a.SAddCoCiU32(q8r_sSc1Hi, q8r_sSc1Hi, rdna4.SImm(0))
	a.SCmpLtU32(q8r_sB, q8r_sFull16)
	a.SCSelectB32(q8r_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if b.rowsPerWave > 2 {
		a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("q8_hasnext_done")
		a.SCmpEqU32(q8r_sRem, rdna4.SImm(0))
		a.SCBranchSCC0("q8_hasnext_done")
		a.SAddCoU32(q8r_sTmp2, q8r_sPIdx, rdna4.SImm(1))
		a.SCmpLtU32(q8r_sTmp2, rdna4.SImm(uint32(b.rowsPerWave/2)))
		a.SCBranchSCC0("q8_hasnext_done")
		a.SAddCoU32(q8r_sRowEnd, q8r_sRow0, rdna4.SImm(2))
		a.SAddCoU32(q8r_sSaveExec, q8r_sRow0, rdna4.SImm(3))
		b.emitSetPairPtrs(q8r_sRowEnd, q8r_sSaveExec)
		a.SMovB32(q8r_sHasNext, rdna4.SImm(2))
		a.Label("q8_hasnext_done")
	}
}

func (b *matVecQ8SoABuilder) emitPairLoopNoSmemX() {
	a := b.a
	a.Label("pair_row_loop")
	a.SAddCoU32(q8r_sRow1, q8r_sRow0, rdna4.SImm(1))
	a.SMinU32(q8r_sTmp0, q8r_sRow1, q8r_sRowsLast)
	a.SMulI32(q8r_sTmp1, q8r_sRow0, q8r_sRowB)
	a.SMulHiU32(q8r_sHasNext, q8r_sRow0, q8r_sRowB)
	a.SAddCoU32(q8r_sSc0Lo, q8r_sWLo, q8r_sTmp1)
	a.SAddCoCiU32(q8r_sSc0Hi, q8r_sWHi, q8r_sHasNext)
	a.SAddCoU32(q8r_sQs0Lo, q8r_sSc0Lo, q8r_sScaleBytes)
	a.SAddCoCiU32(q8r_sQs0Hi, q8r_sSc0Hi, rdna4.SImm(0))
	a.SMulI32(q8r_sTmp1, q8r_sTmp0, q8r_sRowB)
	a.SMulHiU32(q8r_sHasNext, q8r_sTmp0, q8r_sRowB)
	a.SAddCoU32(q8r_sSc1Lo, q8r_sWLo, q8r_sTmp1)
	a.SAddCoCiU32(q8r_sSc1Hi, q8r_sWHi, q8r_sHasNext)
	a.SAddCoU32(q8r_sQs1Lo, q8r_sSc1Lo, q8r_sScaleBytes)
	a.SAddCoCiU32(q8r_sQs1Hi, q8r_sSc1Hi, rdna4.SImm(0))

	a.SMovB32(q8r_sCurXLo, q8r_sXLo)
	a.SMovB32(q8r_sCurXHi, q8r_sXHi)
	a.SMovB32(q8r_sB, rdna4.SImm(0))
	for t := range uint32(2 * b.maxT) {
		a.VMovB32(t, rdna4.SImm(0))
	}
	a.SCmpEqU32(q8r_sFull16, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")
	b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
	a.SWaitLoadCnt(0)

	a.Label("blk16_loop")
	for i := range uint32(4) {
		a.VMovB32(b.vCurQ0+i, rdna4.VReg(b.vPrefQ0+i))
		a.VMovB32(b.vCurQ1+i, rdna4.VReg(b.vPrefQ1+i))
	}
	a.VMovB32(b.vCurD0, rdna4.VReg(b.vPrefD0))
	a.VMovB32(b.vCurD1, rdna4.VReg(b.vPrefD1))
	a.SAddCoU32(q8r_sB, q8r_sB, rdna4.SImm(16))
	a.SAddCoU32Lit(q8r_sQs0Lo, q8r_sQs0Lo, 512)
	a.SAddCoCiU32(q8r_sQs0Hi, q8r_sQs0Hi, rdna4.SImm(0))
	a.SAddCoU32Lit(q8r_sQs1Lo, q8r_sQs1Lo, 512)
	a.SAddCoCiU32(q8r_sQs1Hi, q8r_sQs1Hi, rdna4.SImm(0))
	a.SAddCoU32(q8r_sSc0Lo, q8r_sSc0Lo, rdna4.SImm(32))
	a.SAddCoCiU32(q8r_sSc0Hi, q8r_sSc0Hi, rdna4.SImm(0))
	a.SAddCoU32(q8r_sSc1Lo, q8r_sSc1Lo, rdna4.SImm(32))
	a.SAddCoCiU32(q8r_sSc1Hi, q8r_sSc1Hi, rdna4.SImm(0))
	a.SCmpLtU32(q8r_sB, q8r_sFull16)
	a.SCSelectB32(q8r_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	b.emitBlk16NoSmemXBody()
	a.SAddCoU32Lit(q8r_sCurXLo, q8r_sCurXLo, 2048)
	a.SAddCoCiU32(q8r_sCurXHi, q8r_sCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")
	a.SWaitLoadCnt(0)
	a.SBranch("blk16_loop")
}

func (b *matVecQ8SoABuilder) emitBlk16NoSmemXBody() {
	a := b.a
	if b.maxT == 1 {
		a.SClause(3)
		a.GlobalLoadB128Ex(b.vX0+0, b.vXOff, q8r_sCurXLo, 0, b.thX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(b.vX0+4, b.vXOff, q8r_sCurXLo, 16, b.thX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(b.vX0+8, b.vXOff, q8r_sCurXLo, 32, b.thX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(b.vX0+12, b.vXOff, q8r_sCurXLo, 48, b.thX, rdna4.ScopeCU)
		a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("t1_skip_pref")
		b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
		a.Label("t1_skip_pref")
		a.VCvtF32F16E64(b.vCurD0, rdna4.VReg(b.vCurD0), false)
		a.VCvtF32F16E64(b.vCurD1, rdna4.VReg(b.vCurD1), false)
		a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("t1_wait0")
		a.SWaitLoadCnt(4)
		a.SBranch("t1_wait_done")
		a.Label("t1_wait0")
		a.SWaitLoadCnt(0)
		a.Label("t1_wait_done")
		b.emitDotT1()
		return
	}
	a.VCvtF32F16E64(b.vCurD0, rdna4.VReg(b.vCurD0), false)
	a.VCvtF32F16E64(b.vCurD1, rdna4.VReg(b.vCurD1), false)
	b.emitLoad4Toks(b.vX0, 0, 0, "m_w0_g0")
	b.emitLoad4Toks(b.vX1, 0, 1, "m_w1_g0")
	b.emitDecodeWord(0)
	a.SWaitLoadCnt(0)
	b.emitFMA4Toks(b.vX0, 0, "m_w0_g0")
	b.emitLoad4Toks(b.vX0, 0, 2, "m_w2_g0")
	b.emitDecodeWord(1)
	b.emitFMA4Toks(b.vX1, 0, "m_w1_g0")
	a.SWaitLoadCnt(0)
	b.emitLoad4Toks(b.vX1, 0, 3, "m_w3_g0")
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("bat_skip_pref")
	b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
	a.Label("bat_skip_pref")
	b.emitDecodeWord(2)
	b.emitFMA4Toks(b.vX0, 0, "m_w2_g0")
	b.emitDecodeWord(3)
	a.SCmpEqU32(q8r_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("bat_wait0")
	a.SWaitLoadCnt(4)
	a.SBranch("bat_wait_done")
	a.Label("bat_wait0")
	a.SWaitLoadCnt(0)
	a.Label("bat_wait_done")
	b.emitFMA4Toks(b.vX1, 0, "m_w3_g0")
	if b.maxT > 4 {
		for w := range uint32(4) {
			b.emitDecodeWord(w)
			for tBase := uint32(4); tBase < uint32(b.maxT); tBase += 4 {
				b.emitLoad4Toks(b.vX0, tBase, w, fmt.Sprintf("f_w%d_g%d", w, tBase))
				a.SWaitLoadCnt(0)
				b.emitFMA4Toks(b.vX0, tBase, fmt.Sprintf("f_w%d_g%d", w, tBase))
			}
		}
	}
}

func (b *matVecQ8SoABuilder) emitDotT1() {
	a := b.a
	for w := range uint32(4) {
		b.emitDecodeWord(w)
		if w == 0 {
			a.VDualMulF32(b.vDot0a, rdna4.VReg(b.vR0+0), b.vX0+w*4+0, b.vDot0b, rdna4.VReg(b.vR0+1), b.vX0+w*4+1)
			a.VDualMulF32(b.vDot1a, rdna4.VReg(b.vR1+0), b.vX0+w*4+0, b.vDot1b, rdna4.VReg(b.vR1+1), b.vX0+w*4+1)
		} else {
			a.VDualFmacF32(b.vDot0a, rdna4.VReg(b.vR0+0), b.vX0+w*4+0, b.vDot0b, rdna4.VReg(b.vR0+1), b.vX0+w*4+1)
			a.VDualFmacF32(b.vDot1a, rdna4.VReg(b.vR1+0), b.vX0+w*4+0, b.vDot1b, rdna4.VReg(b.vR1+1), b.vX0+w*4+1)
		}
		a.VDualFmacF32(b.vDot0a, rdna4.VReg(b.vR0+2), b.vX0+w*4+2, b.vDot0b, rdna4.VReg(b.vR0+3), b.vX0+w*4+3)
		a.VDualFmacF32(b.vDot1a, rdna4.VReg(b.vR1+2), b.vX0+w*4+2, b.vDot1b, rdna4.VReg(b.vR1+3), b.vX0+w*4+3)
	}
	a.VDualAddF32(b.vDot0a, rdna4.VReg(b.vDot0a), b.vDot0b, b.vDot1a, rdna4.VReg(b.vDot1a), b.vDot1b)
	a.VDualFmacF32(0, rdna4.VReg(b.vCurD0), b.vDot0a, 1, rdna4.VReg(b.vCurD1), b.vDot1a)
}

func (b *matVecQ8SoABuilder) emitTailAndStore() {
	a := b.a
	a.Label("tail_blocks")
	a.SCmpEqU32(q8r_sRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")
	a.SLshlB32(q8r_sTmp0, q8r_sRem, rdna4.SImm(1))
	a.VCmpGtU32(q8r_sTmp0, b.vLane)
	a.SAndSaveExecB32(q8r_sSaveExec, rdna4.RegVccLo)
	b.emitLoad512(b.vCurQ0, b.vCurQ1, b.vCurD0, b.vCurD1)
	if b.maxT == 1 {
		a.SClause(3)
		a.GlobalLoadB128(b.vX0+0, b.vXOff, q8r_sCurXLo, 0)
		a.GlobalLoadB128(b.vX0+4, b.vXOff, q8r_sCurXLo, 16)
		a.GlobalLoadB128(b.vX0+8, b.vXOff, q8r_sCurXLo, 32)
		a.GlobalLoadB128(b.vX0+12, b.vXOff, q8r_sCurXLo, 48)
	}
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(b.vCurD0, rdna4.VReg(b.vCurD0), false)
	a.VCvtF32F16E64(b.vCurD1, rdna4.VReg(b.vCurD1), false)
	if b.maxT == 1 {
		b.emitDotT1()
	} else {
		for w := range uint32(4) {
			b.emitDecodeWord(w)
			for tBase := uint32(0); tBase < uint32(b.maxT); tBase += 4 {
				if b.dynamicT && tBase > 0 {
					a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(tBase))
					a.SCBranchSCC1(fmt.Sprintf("tail_w%d_done", w))
				}
				b.emitLoad4Toks(b.vX0, tBase, w, fmt.Sprintf("tail_w%d_g%d", w, tBase))
				a.SWaitLoadCnt(0)
				b.emitFMA4Toks(b.vX0, tBase, fmt.Sprintf("tail_w%d_g%d", w, tBase))
			}
			if b.dynamicT {
				a.Label(fmt.Sprintf("tail_w%d_done", w))
			}
		}
	}
	a.SMovB32(rdna4.RegExecLo, q8r_sSaveExec)

	b.emitStoreAndNextPair()
}

func (b *matVecQ8SoABuilder) emitStoreRow(rowSReg, accBase, accStride uint32, tag string) {
	a := b.a
	a.SLshlB32(q8r_sTmp0, rowSReg, rdna4.SImm(2))
	for t := range uint32(b.maxT) {
		if b.dynamicT && t > 0 {
			a.SCmpLeU32(q8r_sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("%s_done", tag))
		}
		vReg := accBase + t*accStride
		rdna4.EmitWave32ReduceSumF32(a, vReg, b.vR0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(vReg, q8r_sScale, vReg)
		a.VMovB32(b.vR0, q8r_sTmp0)
		a.SCmpEqU32(q8r_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("%s_ow_%d", tag, t))
		a.GlobalLoadB32(b.vR1, b.vR0, q8r_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(vReg, rdna4.VReg(vReg), b.vR1)
		a.Label(fmt.Sprintf("%s_ow_%d", tag, t))
		a.GlobalStoreB32(b.vR0, vReg, q8r_sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < uint32(b.maxT) {
			a.SAddCoU32(q8r_sTmp0, q8r_sTmp0, q8r_sRowsBytes)
		}
	}
	if b.dynamicT {
		a.Label(fmt.Sprintf("%s_done", tag))
	}
}

func (b *matVecQ8SoABuilder) emitStoreAndNextPair() {
	a := b.a
	a.Label("reduce_store")
	if b.useSmemX {
		a.SCmpLtU32(q8r_sRow0, q8r_sRows)
		a.SCBranchSCC0("skip_r1_store")
		b.emitStoreRow(q8r_sRow0, 0, 2, "r0")
		a.SCmpLtU32(q8r_sRow1, q8r_sRows)
		a.SCBranchSCC0("skip_r1_store")
		b.emitStoreRow(q8r_sRow1, 1, 2, "r1")
	} else {
		b.emitStoreRow(q8r_sRow0, 0, 1, "r0")
		a.SCmpLtU32(q8r_sRow1, q8r_sRows)
		a.SCBranchSCC0("skip_r1_store")
		b.emitStoreRow(q8r_sRow1, uint32(b.maxT), 1, "r1")
	}
	a.Label("skip_r1_store")

	if b.rowsPerWave > 2 {
		a.SAddCoU32(q8r_sRow0, q8r_sRow0, rdna4.SImm(2))
		if b.useSmemX {
			a.SAddCoU32(q8r_sPIdx, q8r_sPIdx, rdna4.SImm(1))
			a.SCmpLtU32(q8r_sPIdx, rdna4.SImm(uint32(b.rowsPerWave/2)))
			a.SCBranchSCC0("q8_pairs_done")
			a.SCmpEqU32(q8r_sRem, rdna4.SImm(0))
			a.SCBranchSCC1("pair_row_loop")
			a.SAddCoU32(q8r_sRow1, q8r_sRow0, rdna4.SImm(1))
			b.emitSetPairPtrs(q8r_sRow0, q8r_sRow1)
			a.SCmpEqU32(q8r_sFull16, rdna4.SImm(0))
			a.SCBranchSCC1("pair_row_loop")
			b.emitLoad512(b.vPrefQ0, b.vPrefQ1, b.vPrefD0, b.vPrefD1)
			a.SWaitLoadCnt(0)
			a.SBranch("pair_row_loop")
			a.Label("q8_pairs_done")
		} else {
			a.SCmpLtU32(q8r_sRow0, q8r_sRowEnd)
			a.SCBranchSCC1("pair_row_loop")
		}
	}
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}

func buildMatVecQ8SoARawCoreTH(name string, rowsPerWave, maxT int, dynamicT bool, thW, thX uint32) rdna4.KernelSpec {
	var b matVecQ8SoABuilder
	b.init(rowsPerWave, maxT, dynamicT, thW, thX)
	a := b.a
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q8r_sWLo, 0, 0x00)
	a.SLoadB64(q8r_sYLo, 0, 0x10)
	a.SLoadB128(q8r_sRows, 0, 0x28)
	if dynamicT {
		a.SLoadB32(q8r_sBatchT, 0, 0x38)
	}
	a.SWaitKMCnt(0)

	if !dynamicT {
		a.SMovB32(q8r_sBatchT, rdna4.SImm(uint32(maxT)))
	}
	a.SCmpEqU32(q8r_sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(q8r_sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	if b.useSmemX {
		a.VLshlrevB32(b.vXGlobOff, rdna4.SImm(4), 0)
		a.VLshlrevB32(b.vXStoreOff, rdna4.SImm(3), 0)
	}
	a.VLshrrevB32(b.vR0, rdna4.SImm(5), 0)
	a.VReadLaneB32(q8r_sSubID, b.vR0, rdna4.SImm(0))
	a.VAndB32(b.vLane, rdna4.SImm(31), 0)

	a.SMulI32Lit(q8r_sRow0, 2, uint32(4*rowsPerWave))
	if b.useSmemX {
		a.SCmpGeU32(q8r_sRow0, q8r_sRows)
		a.SCBranchSCC1("early_exit")
		a.SMulI32Lit(q8r_sTmp0, q8r_sSubID, uint32(rowsPerWave))
		a.SAddCoU32(q8r_sRow0, q8r_sRow0, q8r_sTmp0)
		a.SSubCoU32(q8r_sRowsLast, q8r_sRows, rdna4.SImm(1))
		a.SMovB32(q8r_sPIdx, rdna4.SImm(0))
	} else {
		a.SMulI32Lit(q8r_sTmp0, q8r_sSubID, uint32(rowsPerWave))
		a.SAddCoU32(q8r_sRow0, q8r_sRow0, q8r_sTmp0)
		a.SCmpGeU32(q8r_sRow0, q8r_sRows)
		a.SCBranchSCC1("early_exit")
		a.SAddCoU32(q8r_sRowEnd, q8r_sRow0, rdna4.SImm(uint32(rowsPerWave)))
		a.SMinU32(q8r_sRowEnd, q8r_sRowEnd, q8r_sRows)
		a.SSubCoU32(q8r_sRowsLast, q8r_sRows, rdna4.SImm(1))
	}

	a.SLshrB32(q8r_sNb, q8r_sCols, rdna4.SImm(5))
	a.SCmpEqU32(q8r_sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SAndB32Lit(q8r_sFull16, q8r_sNb, 0xFFFFFFF0)
	a.SAndB32(q8r_sRem, q8r_sNb, rdna4.SImm(15))
	a.SMulI32Lit(q8r_sRowB, q8r_sNb, 34)
	a.SLshlB32(q8r_sScaleBytes, q8r_sNb, rdna4.SImm(1))
	a.SLshlB32(q8r_sColsBytes, q8r_sCols, rdna4.SImm(2))
	a.SLshlB32(q8r_sRowsBytes, q8r_sRows, rdna4.SImm(2))
	a.VLshlrevB32(b.vQsOff, rdna4.SImm(4), b.vLane)
	a.VLshrrevB32(b.vScOff, rdna4.SImm(1), b.vLane)
	a.VLshlrevB32(b.vScOff, rdna4.SImm(1), b.vScOff)
	a.VLshlrevB32(b.vXOff, rdna4.SImm(6), b.vLane)

	if b.useSmemX {
		b.emitPairLoopSmemX()
	} else {
		b.emitPairLoopNoSmemX()
	}
	b.emitTailAndStore()
	return finalizeMatVecQ6KSpec(name, a, b.vgprCount, 48, b.ldsBytes, dynamicT)
}
