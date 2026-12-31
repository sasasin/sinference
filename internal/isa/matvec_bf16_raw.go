package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	bf16_sWLo, bf16_sWHi       = 0, 1
	bf16_sXLo, bf16_sXHi       = 2, 3
	bf16_sYLo, bf16_sYHi       = 4, 5
	bf16_sRows, bf16_sCols     = 10, 11
	bf16_sScale, bf16_sAccum   = 12, 13
	bf16_sTmp0, bf16_sTmp1     = 14, 15
	bf16_sSubID, bf16_sRow     = 16, 17
	bf16_sRowLo, bf16_sRowHi   = 18, 19
	bf16_sCurXLo, bf16_sCurXHi = 20, 21
	bf16_sTokXLo, bf16_sTokXHi = 22, 23
	bf16_sRowBytes             = 24
	bf16_sColsBytes            = 25
	bf16_sRowsBytes            = 26
	bf16_sFull256, bf16_sRem   = 27, 28
	bf16_sCol, bf16_sHasNext   = 29, 30
	bf16_sSaveExec, bf16_sWg   = 31, 32
)

type bf16MatVecBuilder struct {
	a         *rdna4.Asm
	batchT    int
	vgprCount uint32
	vPrefW    uint32
	vCurW     uint32
	vWF       uint32
	vX0, vX1  uint32
	vLane     uint32
	vWOff     uint32
	vXOff     uint32
	vTmp0     uint32
	vTmp1     uint32
}

func (b *bf16MatVecBuilder) init(batchT int) {
	base := uint32(batchT)
	b.a = rdna4.NewAsm()
	b.batchT = batchT
	b.vPrefW = base + 0
	b.vCurW = base + 4
	b.vWF = base + 8
	b.vX0 = base + 16
	if batchT == 1 {
		b.vLane = base + 24
		b.vWOff = base + 25
		b.vXOff = base + 26
		b.vTmp0 = base + 27
		b.vTmp1 = base + 28
		b.vgprCount = ((base + 29 + 7) / 8) * 8
	} else {
		b.vX1 = base + 24
		b.vLane = base + 32
		b.vWOff = base + 33
		b.vXOff = base + 34
		b.vTmp0 = base + 35
		b.vTmp1 = base + 36
		b.vgprCount = ((base + 37 + 7) / 8) * 8
	}
}

func (b *bf16MatVecBuilder) emitMainLoop() {
	a := b.a
	a.SCmpEqU32(bf16_sFull256, rdna4.SImm(0))
	a.SCBranchSCC1("tail_cols")
	a.GlobalLoadB128Ex(b.vPrefW, b.vWOff, bf16_sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)

	a.Label("col256_loop")
	for i := range uint32(4) {
		a.VMovB32(b.vCurW+i, rdna4.VReg(b.vPrefW+i))
	}
	a.SAddCoU32Lit(bf16_sCol, bf16_sCol, 256)
	a.SAddCoU32Lit(bf16_sRowLo, bf16_sRowLo, 512)
	a.SAddCoCiU32(bf16_sRowHi, bf16_sRowHi, rdna4.SImm(0))
	a.SCmpLtU32(bf16_sCol, bf16_sFull256)
	a.SCSelectB32(bf16_sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SClause(1)
	a.GlobalLoadB128(b.vX0+0, b.vXOff, bf16_sCurXLo, 0)
	a.GlobalLoadB128(b.vX0+4, b.vXOff, bf16_sCurXLo, 16)
	if b.batchT > 1 {
		a.SAddCoU32(bf16_sTokXLo, bf16_sCurXLo, bf16_sColsBytes)
		a.SAddCoCiU32(bf16_sTokXHi, bf16_sCurXHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128(b.vX1+0, b.vXOff, bf16_sTokXLo, 0)
		a.GlobalLoadB128(b.vX1+4, b.vXOff, bf16_sTokXLo, 16)
	}
	if b.batchT <= 2 {
		a.SCmpEqU32(bf16_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_w_early")
		a.GlobalLoadB128Ex(b.vPrefW, b.vWOff, bf16_sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label("skip_w_early")
	}

	for i := range uint32(4) {
		a.VLshlrevB32(b.vWF+i*2+0, rdna4.SImm(16), b.vCurW+i)
		a.VAndB32Lit(b.vWF+i*2+1, 0xFFFF0000, b.vCurW+i)
	}
	if b.batchT <= 2 {
		a.SCmpEqU32(bf16_sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("wt_x0_0")
		a.SWaitLoadCnt(1)
		a.SBranch("wt_x0_d")
		a.Label("wt_x0_0")
		a.SWaitLoadCnt(0)
		a.Label("wt_x0_d")
	} else {
		a.SWaitLoadCnt(0)
	}
	for k := range uint32(8) {
		a.VFmacF32(0, rdna4.VReg(b.vWF+k), b.vX0+k)
	}
	b.emitTokensTail()

	a.SAddCoU32Lit(bf16_sCurXLo, bf16_sCurXLo, 1024)
	a.SAddCoCiU32(bf16_sCurXHi, bf16_sCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(bf16_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("tail_cols")
	a.SWaitLoadCnt(0)
	a.SBranch("col256_loop")
}

func (b *bf16MatVecBuilder) emitTokensTail() {
	a := b.a
	for t := uint32(1); t < uint32(b.batchT); t++ {
		curX, nxtX := b.vX1, b.vX0
		if t&1 == 0 {
			curX, nxtX = b.vX0, b.vX1
		}
		if t >= 2 {
			if int(t) == b.batchT-1 {
				a.SCmpEqU32(bf16_sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("wt_xt0_%d", t))
				a.SWaitLoadCnt(1)
				a.SBranch(fmt.Sprintf("wt_xtd_%d", t))
				a.Label(fmt.Sprintf("wt_xt0_%d", t))
				a.SWaitLoadCnt(0)
				a.Label(fmt.Sprintf("wt_xtd_%d", t))
			} else {
				a.SWaitLoadCnt(0)
			}
		}
		if int(t+1) < b.batchT {
			a.SAddCoU32(bf16_sTokXLo, bf16_sTokXLo, bf16_sColsBytes)
			a.SAddCoCiU32(bf16_sTokXHi, bf16_sTokXHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128(nxtX+0, b.vXOff, bf16_sTokXLo, 0)
			a.GlobalLoadB128(nxtX+4, b.vXOff, bf16_sTokXLo, 16)
			if int(t+1) == b.batchT-1 {
				a.SCmpEqU32(bf16_sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("sk_wpref_%d", t))
				a.GlobalLoadB128Ex(b.vPrefW, b.vWOff, bf16_sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("sk_wpref_%d", t))
			}
		}
		for k := range uint32(8) {
			a.VFmacF32(t, rdna4.VReg(b.vWF+k), curX+k)
		}
	}
}

func (b *bf16MatVecBuilder) emitTailAndStore() {
	a := b.a
	a.Label("tail_cols")
	a.SCmpEqU32(bf16_sRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")
	a.VMovB32(b.vTmp0, rdna4.VReg(b.vLane))
	a.Label("tail_loop")
	a.VCmpGtU32(bf16_sRem, b.vTmp0)
	a.SAndSaveExecB32(bf16_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tail_done")
	a.VLshlrevB32(b.vTmp1, rdna4.SImm(1), b.vTmp0)
	a.GlobalLoadU16(b.vCurW, b.vTmp1, bf16_sRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(b.vWF, rdna4.SImm(16), b.vCurW)
	a.VLshlrevB32(b.vTmp1, rdna4.SImm(2), b.vTmp0)
	a.SMovB32(bf16_sTokXLo, bf16_sCurXLo)
	a.SMovB32(bf16_sTokXHi, bf16_sCurXHi)
	for t := range uint32(b.batchT) {
		if t > 0 {
			a.SAddCoU32(bf16_sTokXLo, bf16_sTokXLo, bf16_sColsBytes)
			a.SAddCoCiU32(bf16_sTokXHi, bf16_sTokXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB32(b.vX0, b.vTmp1, bf16_sTokXLo, 0)
		a.SWaitLoadCnt(0)
		a.VFmacF32(t, rdna4.VReg(b.vWF), b.vX0)
	}
	a.SMovB32(rdna4.RegExecLo, bf16_sSaveExec)
	a.VAddNcU32(b.vTmp0, rdna4.SImm(32), b.vTmp0)
	a.SBranch("tail_loop")
	a.Label("tail_done")
	a.SMovB32(rdna4.RegExecLo, bf16_sSaveExec)

	a.Label("reduce_store")
	a.SLshlB32(bf16_sTmp0, bf16_sRow, rdna4.SImm(2))
	for t := range uint32(b.batchT) {
		rdna4.EmitWave32ReduceSumF32(a, t, b.vTmp0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(t, bf16_sScale, t)
		a.VMovB32(b.vTmp0, bf16_sTmp0)
		a.SCmpEqU32(bf16_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", t))
		a.GlobalLoadB32(b.vTmp1, b.vTmp0, bf16_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(t, rdna4.VReg(t), b.vTmp1)
		a.Label(fmt.Sprintf("st_ow_%d", t))
		a.GlobalStoreB32(b.vTmp0, t, bf16_sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < uint32(b.batchT) {
			a.SAddCoU32(bf16_sTmp0, bf16_sTmp0, bf16_sRowsBytes)
		}
	}
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}

// BuildMatVecBF16BatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// BF16 batched MatVec kernel for fixed batchT (1..8), 100% compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/4), 1, 1), localX = 128 (4 waves, 1 row/wave).
func BuildMatVecBF16BatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	name := fmt.Sprintf("MatVecBF16_B%d", batchT)
	var b bf16MatVecBuilder
	b.init(batchT)
	a := b.a
	a.SMovB32(bf16_sWg, rdna4.RegTTmp9)
	a.VLshrrevB32(b.vTmp0, rdna4.SImm(5), 0)
	a.VReadLaneB32(bf16_sSubID, b.vTmp0, rdna4.SImm(0))
	a.VAndB32(b.vLane, rdna4.SImm(31), 0)

	a.SLshlB32(bf16_sRow, bf16_sWg, rdna4.SImm(2))
	a.SAddCoU32(bf16_sRow, bf16_sRow, bf16_sSubID)
	a.SCmpGeU32(bf16_sRow, bf16_sRows)
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(bf16_sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(bf16_sRowBytes, bf16_sCols, rdna4.SImm(1))
	a.SLshlB32(bf16_sColsBytes, bf16_sCols, rdna4.SImm(2))
	a.SLshlB32(bf16_sRowsBytes, bf16_sRows, rdna4.SImm(2))
	a.SAndB32Lit(bf16_sFull256, bf16_sCols, 0xFFFFFF00)
	a.SAndB32Lit(bf16_sRem, bf16_sCols, 0xFF)

	a.SMulI32(bf16_sTmp0, bf16_sRow, bf16_sRowBytes)
	a.SMulHiU32(bf16_sTmp1, bf16_sRow, bf16_sRowBytes)
	a.SAddCoU32(bf16_sRowLo, bf16_sWLo, bf16_sTmp0)
	a.SAddCoCiU32(bf16_sRowHi, bf16_sWHi, bf16_sTmp1)

	a.SMovB32(bf16_sCurXLo, bf16_sXLo)
	a.SMovB32(bf16_sCurXHi, bf16_sXHi)
	a.SMovB32(bf16_sCol, rdna4.SImm(0))
	a.VLshlrevB32(b.vWOff, rdna4.SImm(4), b.vLane)
	a.VLshlrevB32(b.vXOff, rdna4.SImm(5), b.vLane)
	for t := range uint32(batchT) {
		a.VMovB32(t, rdna4.SImm(0))
	}

	b.emitMainLoop()
	b.emitTailAndStore()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecBF16BatchRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:           name,
		VGPRCount:      b.vgprCount,
		SGPRCount:      40,
		LDSBytes:       0,
		KernargSize:    56,
		MaxWGSize:      128,
		WGPModeZero:    true,
		DirectUserSGPR: 14,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 3},
			{Offset: 0x34, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
