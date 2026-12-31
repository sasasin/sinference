package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hcdSWLo       = 0
	hcdSWHi       = 1
	hcdSXLo       = 2
	hcdSXHi       = 3
	hcdSYLo       = 4
	hcdSRows      = 6
	hcdSCols      = 7
	hcdSNb        = 12
	hcdSFull64    = 13
	hcdSRem       = 14
	hcdSRowBytes  = 15
	hcdSScLo      = 16
	hcdSScHi      = 17
	hcdSQsLo      = 18
	hcdSQsHi      = 19
	hcdSCurXLo    = 20
	hcdSCurXHi    = 21
	hcdSTokXLo    = 22
	hcdSTokXHi    = 23
	hcdSColsBytes = 24
	hcdSB         = 25
	hcdSHasNext   = 26
	hcdSSubID     = 27
	hcdSTmp0      = 28
	hcdSTmp1      = 29
	hcdSSaveExec  = 30
	hcdSQuarter   = 31
	hcdSNegLog2E  = 32
	hcdSWg        = 33
)

type hcDownSiLURawBuilder struct {
	a         *rdna4.Asm
	batchT    int
	vPrefQ    uint32
	vPrefD    uint32
	vCurQ     uint32
	vCurD     uint32
	vR        uint32
	vX0       uint32
	vX1       uint32
	vLid      uint32
	vQsOff    uint32
	vScOff    uint32
	vXOff     uint32
	vTmp0     uint32
	vTmp1     uint32
	vgprCount uint32
}

func newHCDownSiLURawBuilder(batchT int) *hcDownSiLURawBuilder {
	b := uint32(batchT)
	r := &hcDownSiLURawBuilder{
		a:      rdna4.NewAsm(),
		batchT: batchT,
		vPrefQ: b + 0,
		vPrefD: b + 4,
		vCurQ:  b + 5,
		vCurD:  b + 9,
		vR:     b + 10,
		vX0:    b + 14,
	}
	if batchT == 1 {
		r.vLid = b + 30
		r.vQsOff = b + 31
		r.vScOff = b + 32
		r.vXOff = b + 33
		r.vTmp0 = b + 34
		r.vTmp1 = b + 35
		r.vgprCount = ((b + 36 + 7) / 8) * 8
	} else {
		r.vX1 = b + 30
		r.vLid = b + 46
		r.vQsOff = b + 47
		r.vScOff = b + 48
		r.vXOff = b + 49
		r.vTmp0 = b + 50
		r.vTmp1 = b + 51
		r.vgprCount = ((b + 52 + 7) / 8) * 8
	}
	return r
}

// BuildDecodeHCDownSiLURawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Y[t, r] = SiLU(0.25 * (W_q8_soa[r] . X[t])), Grid = (Rows, 1, 1), localX = 128.
// Uses 128-bit coalesced Q8_0 SoA weight loads (2048 cols/iter = 5 iters for cols=10240),
// software-pipelined weight prefetching, and zero-stall X double-buffering across tokens.
func BuildDecodeHCDownSiLURawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	name := fmt.Sprintf("decode_hc_down_silu_t%d", batchT)
	ldsBytes := max(uint32(batchT*16), 16)

	b := newHCDownSiLURawBuilder(batchT)
	b.emitPrologue()
	b.emitMainLoop()
	b.emitTailBlocks()
	b.emitReduceStore()

	b.a.Label("epilog_done")
	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCDownSiLURawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:           name,
		VGPRCount:      b.vgprCount,
		SGPRCount:      48,
		LDSBytes:       ldsBytes,
		KernargSize:    32,
		MaxWGSize:      128,
		WGPModeZero:    true,
		DirectUserSGPR: 8,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *hcDownSiLURawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(b.vLid, rdna4.VReg(0))
	a.SMovB32(hcdSWg, rdna4.RegTTmp9)

	a.SCmpGeU32(hcdSWg, hcdSRows)
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(b.vTmp0, rdna4.SImm(5), b.vLid)
	a.VReadLaneB32(hcdSSubID, b.vTmp0, rdna4.SImm(0))

	a.SLshrB32(hcdSNb, hcdSCols, rdna4.SImm(5))
	a.SCmpEqU32(hcdSNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SAndB32Lit(hcdSFull64, hcdSNb, 0xFFFFFFC0)
	a.SAndB32(hcdSRem, hcdSNb, rdna4.SImm(63))

	a.SMulI32Lit(hcdSRowBytes, hcdSNb, 34)
	a.SLshlB32(hcdSColsBytes, hcdSCols, rdna4.SImm(2))

	a.SMulI32(hcdSTmp0, hcdSWg, hcdSRowBytes)
	a.SMulHiU32(hcdSTmp1, hcdSWg, hcdSRowBytes)
	a.SAddCoU32(hcdSScLo, hcdSWLo, hcdSTmp0)
	a.SAddCoCiU32(hcdSScHi, hcdSWHi, hcdSTmp1)
	a.SLshlB32(hcdSTmp0, hcdSNb, rdna4.SImm(1))
	a.SAddCoU32(hcdSQsLo, hcdSScLo, hcdSTmp0)
	a.SAddCoCiU32(hcdSQsHi, hcdSScHi, rdna4.SImm(0))

	a.SMovB32(hcdSCurXLo, hcdSXLo)
	a.SMovB32(hcdSCurXHi, hcdSXHi)
	a.SMovB32(hcdSB, rdna4.SImm(0))

	a.VLshlrevB32(b.vQsOff, rdna4.SImm(4), b.vLid)
	a.VLshrrevB32(b.vScOff, rdna4.SImm(1), b.vLid)
	a.VLshlrevB32(b.vScOff, rdna4.SImm(1), b.vScOff)
	a.VLshlrevB32(b.vXOff, rdna4.SImm(6), b.vLid)

	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}
}

func (b *hcDownSiLURawBuilder) emitLoad2048(q, d uint32) {
	a := b.a
	a.SClause(1)
	a.GlobalLoadB128Ex(q, b.vQsOff, hcdSQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadU16(d, b.vScOff, hcdSScLo, 0)
}

func (b *hcDownSiLURawBuilder) emitDecodeWord(w uint32) {
	a := b.a
	for k := range uint32(4) {
		a.VBfeI32(b.vR+k, rdna4.VReg(b.vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
	}
	for k := range uint32(4) {
		a.VCvtF32I32(b.vR+k, rdna4.VReg(b.vR+k))
	}
	for k := range uint32(4) {
		a.VMulF32(b.vR+k, rdna4.VReg(b.vCurD), b.vR+k)
	}
}

func (b *hcDownSiLURawBuilder) emitLoadToks(vDst, tBase, w uint32) {
	a := b.a
	off := int32(w * 16)
	if tBase == 0 {
		a.SMovB32(hcdSTokXLo, hcdSCurXLo)
		a.SMovB32(hcdSTokXHi, hcdSCurXHi)
	} else {
		a.SMulI32(hcdSTmp0, hcdSColsBytes, rdna4.SImm(tBase))
		a.SAddCoU32(hcdSTokXLo, hcdSCurXLo, hcdSTmp0)
		a.SAddCoCiU32(hcdSTokXHi, hcdSCurXHi, rdna4.SImm(0))
	}
	a.GlobalLoadB128(vDst+0, b.vXOff, hcdSTokXLo, off)
	for dt := uint32(1); dt < 4; dt++ {
		t := tBase + dt
		if int(t) >= b.batchT {
			break
		}
		a.SAddCoU32(hcdSTokXLo, hcdSTokXLo, hcdSColsBytes)
		a.SAddCoCiU32(hcdSTokXHi, hcdSTokXHi, rdna4.SImm(0))
		a.GlobalLoadB128(vDst+dt*4, b.vXOff, hcdSTokXLo, off)
	}
}

func (b *hcDownSiLURawBuilder) emitFMAToks(vSrc, tBase uint32) {
	a := b.a
	for dt := range uint32(4) {
		t := tBase + dt
		if int(t) >= b.batchT {
			break
		}
		for k := range uint32(4) {
			a.VFmacF32(t, rdna4.VReg(b.vR+k), vSrc+dt*4+k)
		}
	}
}

func (b *hcDownSiLURawBuilder) emitMainLoop() {
	a := b.a
	a.SCmpEqU32(hcdSFull64, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")

	b.emitLoad2048(b.vPrefQ, b.vPrefD)
	a.SWaitLoadCnt(0)

	a.Label("blk64_loop")
	for i := range uint32(4) {
		a.VMovB32(b.vCurQ+i, rdna4.VReg(b.vPrefQ+i))
	}
	a.VMovB32(b.vCurD, rdna4.VReg(b.vPrefD))

	a.SAddCoU32(hcdSB, hcdSB, rdna4.SImm(64))
	a.SAddCoU32Lit(hcdSQsLo, hcdSQsLo, 2048)
	a.SAddCoCiU32(hcdSQsHi, hcdSQsHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hcdSScLo, hcdSScLo, 128)
	a.SAddCoCiU32(hcdSScHi, hcdSScHi, rdna4.SImm(0))
	a.SCmpLtU32(hcdSB, hcdSFull64)
	a.SCSelectB32(hcdSHasNext, rdna4.SImm(1), rdna4.SImm(0))

	if b.batchT == 1 {
		b.emitMainLoopT1()
	} else {
		b.emitMainLoopBatched()
	}

	a.SAddCoU32Lit(hcdSCurXLo, hcdSCurXLo, 8192)
	a.SAddCoCiU32(hcdSCurXHi, hcdSCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(hcdSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")
	a.SWaitLoadCnt(0)
	a.SBranch("blk64_loop")
}

func (b *hcDownSiLURawBuilder) emitMainLoopT1() {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB128(b.vX0+0, b.vXOff, hcdSCurXLo, 0)
	a.GlobalLoadB128(b.vX0+4, b.vXOff, hcdSCurXLo, 16)
	a.GlobalLoadB128(b.vX0+8, b.vXOff, hcdSCurXLo, 32)
	a.GlobalLoadB128(b.vX0+12, b.vXOff, hcdSCurXLo, 48)

	a.SCmpEqU32(hcdSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("t1_skip_pref")
	b.emitLoad2048(b.vPrefQ, b.vPrefD)
	a.Label("t1_skip_pref")

	a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vCurD), false)
	a.SCmpEqU32(hcdSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("t1_wait0")
	a.SWaitLoadCnt(2)
	a.SBranch("t1_wait_done")
	a.Label("t1_wait0")
	a.SWaitLoadCnt(0)
	a.Label("t1_wait_done")

	for w := range uint32(4) {
		b.emitDecodeWord(w)
		for k := range uint32(4) {
			a.VFmacF32(0, rdna4.VReg(b.vR+k), b.vX0+w*4+k)
		}
	}
}

func (b *hcDownSiLURawBuilder) emitMainLoopBatched() {
	a := b.a
	a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vCurD), false)
	for tBase := uint32(0); tBase < uint32(b.batchT); tBase += 4 {
		isLast := int(tBase+4) >= b.batchT
		b.emitLoadToks(b.vX0, tBase, 0)
		b.emitLoadToks(b.vX1, tBase, 1)
		b.emitDecodeWord(0)
		a.SWaitLoadCnt(0)
		b.emitFMAToks(b.vX0, tBase)

		b.emitLoadToks(b.vX0, tBase, 2)
		b.emitDecodeWord(1)
		b.emitFMAToks(b.vX1, tBase)

		a.SWaitLoadCnt(0)
		b.emitLoadToks(b.vX1, tBase, 3)
		if isLast {
			a.SCmpEqU32(hcdSHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("bat_skip_pref")
			b.emitLoad2048(b.vPrefQ, b.vPrefD)
			a.Label("bat_skip_pref")
		}

		b.emitDecodeWord(2)
		b.emitFMAToks(b.vX0, tBase)

		b.emitDecodeWord(3)
		if isLast {
			a.SCmpEqU32(hcdSHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("bat_wait0")
			a.SWaitLoadCnt(2)
			a.SBranch("bat_wait_done")
			a.Label("bat_wait0")
			a.SWaitLoadCnt(0)
			a.Label("bat_wait_done")
		} else {
			a.SWaitLoadCnt(0)
		}
		b.emitFMAToks(b.vX1, tBase)
	}
}

func (b *hcDownSiLURawBuilder) emitTailBlocks() {
	a := b.a
	a.Label("tail_blocks")
	a.SCmpEqU32(hcdSRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")

	a.SLshlB32(hcdSTmp0, hcdSRem, rdna4.SImm(1))
	a.VCmpGtU32(hcdSTmp0, b.vLid)
	a.SAndSaveExecB32(hcdSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tail_restore")
	b.emitLoad2048(b.vCurQ, b.vCurD)
	if b.batchT == 1 {
		a.SClause(3)
		a.GlobalLoadB128(b.vX0+0, b.vXOff, hcdSCurXLo, 0)
		a.GlobalLoadB128(b.vX0+4, b.vXOff, hcdSCurXLo, 16)
		a.GlobalLoadB128(b.vX0+8, b.vXOff, hcdSCurXLo, 32)
		a.GlobalLoadB128(b.vX0+12, b.vXOff, hcdSCurXLo, 48)
		a.SWaitLoadCnt(0)
		a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vCurD), false)
		for w := range uint32(4) {
			b.emitDecodeWord(w)
			for k := range uint32(4) {
				a.VFmacF32(0, rdna4.VReg(b.vR+k), b.vX0+w*4+k)
			}
		}
	} else {
		a.SWaitLoadCnt(0)
		a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vCurD), false)
		for w := range uint32(4) {
			b.emitDecodeWord(w)
			for tBase := uint32(0); tBase < uint32(b.batchT); tBase += 4 {
				b.emitLoadToks(b.vX0, tBase, w)
				a.SWaitLoadCnt(0)
				b.emitFMAToks(b.vX0, tBase)
			}
		}
	}
	a.Label("tail_restore")
	a.SMovB32(rdna4.RegExecLo, hcdSSaveExec)
}

func (b *hcDownSiLURawBuilder) emitReduceStore() {
	a := b.a
	a.Label("reduce_store")
	for t := uint32(0); t < uint32(b.batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, b.vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hcdSTmp0, hcdSSubID, rdna4.SImm(2))
	a.VMovB32(b.vTmp0, hcdSTmp0)
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.DSStoreB32(b.vTmp0, t, uint16(t*16))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(hcdSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(b.vTmp0, rdna4.SImm(0))
	a.SMovB32Lit(hcdSQuarter, 0x3E800000)
	a.SMovB32Lit(hcdSNegLog2E, 0xBFB8AA3B)
	a.SLshlB32(hcdSTmp0, hcdSWg, rdna4.SImm(2))
	a.SLshlB32(hcdSTmp1, hcdSRows, rdna4.SImm(2))
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.DSLoadB128(b.vR, b.vTmp0, uint16(t*16))
		a.SWaitDSCnt(0)
		a.VAddF32(b.vR+0, rdna4.VReg(b.vR+0), b.vR+1)
		a.VAddF32(b.vR+2, rdna4.VReg(b.vR+2), b.vR+3)
		a.VAddF32(b.vR+0, rdna4.VReg(b.vR+0), b.vR+2)
		a.VMulF32(b.vR+0, hcdSQuarter, b.vR+0)
		a.VMulF32(b.vTmp1, hcdSNegLog2E, b.vR+0)
		a.VExpF32(b.vTmp1, rdna4.VReg(b.vTmp1))
		a.VAddF32(b.vTmp1, rdna4.SFltPos1, b.vTmp1)
		a.VRcpF32(b.vTmp1, rdna4.VReg(b.vTmp1))
		a.VMulF32(b.vR+0, rdna4.VReg(b.vR+0), b.vTmp1)
		a.VMovB32(b.vTmp1, hcdSTmp0)
		a.GlobalStoreB32(b.vTmp1, b.vR+0, hcdSYLo, 0)
		if int(t+1) < b.batchT {
			a.SAddCoU32(hcdSTmp0, hcdSTmp0, hcdSTmp1)
		}
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
}
