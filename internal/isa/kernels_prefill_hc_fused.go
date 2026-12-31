package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// FusedHCUpMixQuant256PushConst is the kernarg block for FusedHCUpMixQuant256* kernels (56 bytes -> 64 aligned).
type FusedHCUpMixQuant256PushConst struct {
	LoAddr     uint64 // [T, 320] fp16
	WUpAddr    uint64 // [10240, 320] fp16 (row-major: 4 streams x 2560 dims x 320)
	XNF16Addr  uint64 // [T, 10240] fp16
	XOutAddr   uint64 // [T, 2560] f32 (or fp16 when using FusedHCUpMixQuant256F16XSpec)
	XS8Addr    uint64 // [T, 2560] s8 (packed u32)
	XScaleAddr uint64 // [T, 10] f32 (per-256-block scale)
	T          uint32
	Pad0       uint32
}

// FusedHCDownInjectSingleReadSpec computes hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE pass reading XN [T, 10240] FP16 ONCE. Tile = 48 x 336 x 32, localX = 384 (12 Wave32s).
// Grid = (ceil(T/48), 1, 1). Uses PrefillGemmF16XPushConst (Flags&8 enables Y2Addr hc_inject write).
func FusedHCDownInjectSingleReadSpec() rdna4.KernelSpec {
	return BuildFusedHCDownInjectSingleReadRawSpec()
}

type hcDownInjectIRBuilder struct {
	kb      *KB
	c15     ir.Val
	c18     ir.Val
	c32     ir.Val
	c48     ir.Val
	c80     ir.Val
	c96     ir.Val
	c160    ir.Val
	c192    ir.Val
	c288    ir.Val
	c320    ir.Val
	cV4Zero ir.Val

	smemA   ir.SharedArray
	smemB   ir.SharedArray
	vPX     ir.LocalVar
	vPW3    ir.LocalVar
	vC      [6]ir.LocalVar
	xAddr   ir.Val
	wAddr   ir.Val
	yAddr   ir.Val
	y2Addr  ir.Val
	M, N, K ir.Val
	lane    ir.Val

	tileMBase  ir.Val
	subMInWG   ir.Val
	subNInWG   ir.Val
	subMBase   ir.Val
	isInjWave  ir.Val
	isALd      ir.Val
	mOkA, w3Ok ir.Val
	mRowBaseV4 ir.Val
	smABase    ir.Val
	wRow0V4    ir.Val
	wRow1V4    ir.Val
	wRow2V4    ir.Val
	wRow3V4    ir.Val
	smB0Base   ir.Val
	smB1Base   ir.Val
	smB2Base   ir.Val
	smB3Base   ir.Val
	offA       [2]ir.Val
	offB       [6][2]ir.Val
}

func (b *hcDownInjectIRBuilder) storeV4U32(smem ir.SharedArray, smBase, uv4, ok ir.Val) {
	vSel := b.kb.Select(ok, uv4, b.cV4Zero)
	for wi := range uint32(4) {
		b.kb.StoreShared(smem, b.kb.IAdd(smBase, b.kb.U32(wi)), b.kb.Extract(vSel, wi))
	}
}

func (b *hcDownInjectIRBuilder) storeV4U32NoMask(smem ir.SharedArray, smBase, uv4 ir.Val) {
	for wi := range uint32(4) {
		b.kb.StoreShared(smem, b.kb.IAdd(smBase, b.kb.U32(wi)), b.kb.Extract(uv4, wi))
	}
}

func (b *hcDownInjectIRBuilder) emitWMMA() {
	kb := b.kb
	for ks := range uint32(2) {
		a0 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemA, b.offA[ks], b.c18, ir.WMMARowMajor)
		for hn := range 5 {
			mb := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, b.offB[hn][ks], b.c18, ir.WMMAColMajor)
			kb.StoreLocal(b.vC[hn], kb.WMMAMulAdd(a0, mb, kb.LoadLocal(b.vC[hn])))
		}
		kb.If(b.isInjWave, func() {
			mb := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, b.offB[5][ks], b.c18, ir.WMMAColMajor)
			kb.StoreLocal(b.vC[5], kb.WMMAMulAdd(a0, mb, kb.LoadLocal(b.vC[5])))
		})
	}
}

func (b *hcDownInjectIRBuilder) init() {
	const localX = 384
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("FusedHCDownInjectSingleRead", localX, pcTypes, pcOffs)
	b.kb = kb
	b.c15 = kb.U32(15)
	b.c18 = kb.U32(18)
	b.c32 = kb.C32
	b.c48 = kb.U32(48)
	b.c80 = kb.U32(80)
	b.c96 = kb.U32(96)
	b.c160 = kb.U32(160)
	b.c192 = kb.U32(192)
	b.c288 = kb.U32(288)
	b.c320 = kb.U32(320)
	b.cV4Zero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	b.smemA = kb.DeclareSharedU32(48 * 18)
	b.smemB = kb.DeclareSharedU32(336 * 18)
	b.vPX = kb.DeclareLocal(ir.TVec4U32, b.cV4Zero)
	b.vPW3 = kb.DeclareLocal(ir.TVec4U32, b.cV4Zero)
	for hn := range 6 {
		b.vC[hn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
	}
	b.xAddr = kb.ArgU64(0)
	b.wAddr = kb.ArgU64(1)
	b.yAddr = kb.ArgU64(2)
	b.y2Addr = kb.ArgU64(3)
	b.M = kb.ArgU32(4)
	b.N = kb.ArgU32(5)
	b.K = kb.ArgU32(6)
	flags := kb.ArgU32(8)

	wgM := kb.WGIdX()
	lid := kb.LocalIdx()
	b.lane = kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	b.tileMBase = kb.IMul(wgM, b.c48)
	b.subMInWG = kb.Shl(subM, kb.C4)
	b.subNInWG = kb.IMul(subN, b.c80)
	b.subMBase = kb.IAdd(b.tileMBase, b.subMInWG)
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
	b.isInjWave = kb.LogAnd(kb.IEq(subN, kb.C3), hasInj)

	kDiv8 := kb.Shr(b.K, kb.C3)
	ldRow := kb.Shr(lid, kb.C2)
	ldColV4 := kb.BitAnd(lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	b.isALd = kb.ULt(ldRow, b.c48)
	mGlobA := kb.IAdd(b.tileMBase, ldRow)
	b.mOkA = kb.LogAnd(b.isALd, kb.ULt(mGlobA, b.M))
	b.mRowBaseV4 = kb.IAdd(kb.IMul(kb.Select(b.mOkA, mGlobA, kb.C0), kDiv8), ldColV4)
	b.smABase = kb.IAdd(kb.IMul(ldRow, b.c18), ldColU32)

	b.wRow0V4 = kb.IAdd(kb.IMul(ldRow, kDiv8), ldColV4)
	b.wRow1V4 = kb.IAdd(kb.IMul(kb.IAdd(ldRow, b.c96), kDiv8), ldColV4)
	b.wRow2V4 = kb.IAdd(kb.IMul(kb.IAdd(ldRow, b.c192), kDiv8), ldColV4)
	rW3 := kb.IAdd(ldRow, b.c288)
	b.w3Ok = kb.LogAnd(b.isALd, kb.ULt(rW3, b.N))
	b.wRow3V4 = kb.IAdd(kb.IMul(kb.Select(b.w3Ok, rW3, kb.C0), kDiv8), ldColV4)

	b.smB0Base = kb.IAdd(kb.IMul(ldRow, b.c18), ldColU32)
	b.smB1Base = kb.IAdd(b.smB0Base, kb.U32(96*18))
	b.smB2Base = kb.IAdd(b.smB0Base, kb.U32(192*18))
	b.smB3Base = kb.IAdd(b.smB0Base, kb.U32(288*18))

	mOff := kb.IMul(b.subMInWG, b.c18)
	for ks := range uint32(2) {
		b.offA[ks] = kb.IAdd(mOff, kb.U32(ks*8))
	}
	for hn := range uint32(5) {
		nOff := kb.IMul(kb.IAdd(b.subNInWG, kb.U32(hn*16)), b.c18)
		for ks := range uint32(2) {
			b.offB[hn][ks] = kb.IAdd(nOff, kb.U32(ks*8))
		}
	}
	for ks := range uint32(2) {
		b.offB[5][ks] = kb.IAdd(kb.IMul(b.c320, b.c18), kb.U32(ks*8))
	}
}

func (b *hcDownInjectIRBuilder) emitLoopAndEpilogue() {
	kb := b.kb
	kb.If(b.isALd, func() {
		b.storeV4U32(b.smemA, b.smABase, kb.LoadVec4U32NT(b.xAddr, b.mRowBaseV4), b.mOkA)
	})
	b.storeV4U32NoMask(b.smemB, b.smB0Base, kb.LoadVec4U32(b.wAddr, b.wRow0V4))
	b.storeV4U32NoMask(b.smemB, b.smB1Base, kb.LoadVec4U32(b.wAddr, b.wRow1V4))
	b.storeV4U32NoMask(b.smemB, b.smB2Base, kb.LoadVec4U32(b.wAddr, b.wRow2V4))
	kb.If(b.isALd, func() {
		b.storeV4U32(b.smemB, b.smB3Base, kb.LoadVec4U32(b.wAddr, b.wRow3V4), b.w3Ok)
	})
	kb.WorkgroupBarrier()

	kb.ForU32(b.c32, b.K, b.c32, func(kNext ir.Val) {
		kV8 := kb.Shr(kNext, kb.C3)
		pW0 := kb.LoadVec4U32(b.wAddr, kb.IAdd(b.wRow0V4, kV8))
		pW1 := kb.LoadVec4U32(b.wAddr, kb.IAdd(b.wRow1V4, kV8))
		pW2 := kb.LoadVec4U32(b.wAddr, kb.IAdd(b.wRow2V4, kV8))
		kb.If(b.isALd, func() {
			kb.StoreLocal(b.vPX, kb.LoadVec4U32NT(b.xAddr, kb.IAdd(b.mRowBaseV4, kV8)))
			kb.StoreLocal(b.vPW3, kb.LoadVec4U32(b.wAddr, kb.IAdd(b.wRow3V4, kV8)))
		})
		b.emitWMMA()
		kb.WorkgroupBarrier()
		b.storeV4U32NoMask(b.smemB, b.smB0Base, pW0)
		b.storeV4U32NoMask(b.smemB, b.smB1Base, pW1)
		b.storeV4U32NoMask(b.smemB, b.smB2Base, pW2)
		kb.If(b.isALd, func() {
			b.storeV4U32(b.smemA, b.smABase, kb.LoadLocal(b.vPX), b.mOkA)
			b.storeV4U32(b.smemB, b.smB3Base, kb.LoadLocal(b.vPW3), b.w3Ok)
		})
		kb.WorkgroupBarrier()
	})
	b.emitWMMA()

	rnLane := kb.BitAnd(b.lane, b.c15)
	rmBase := kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	mBaseHM := kb.IAdd(b.subMBase, rmBase)
	for hn := range uint32(5) {
		mat := kb.LoadLocal(b.vC[hn])
		colGlob := kb.IAdd(b.subNInWG, kb.IAdd(kb.U32(hn*16), rnLane))
		colPair := kb.Shr(colGlob, kb.C1)
		for eIdx := range uint32(8) {
			v := kb.SiLU(kb.FMul(kb.WMMAExtract(mat, eIdx), kb.CFQuarter))
			v1 := kb.SubgroupShuffleXor(v, kb.C1)
			pk := kb.PackHalf2x16(v, v1)
			mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
			kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, b.M)), func() {
				kb.StoreU32(b.yAddr, kb.IAdd(kb.IMul(mGlob, b.c160), colPair), pk)
			})
		}
	}
	kb.If(b.isInjWave, func() {
		mat := kb.LoadLocal(b.vC[5])
		kb.If(kb.ULt(rnLane, kb.C4), func() {
			for eIdx := range uint32(8) {
				mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
				kb.If(kb.ULt(mGlob, b.M), func() {
					kb.StoreF32(b.y2Addr, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), kb.WMMAExtract(mat, eIdx))
				})
			}
		})
	})
}

func fusedHCDownInjectSingleReadIRSpec() rdna4.KernelSpec {
	var b hcDownInjectIRBuilder
	b.init()
	b.emitLoopAndEpilogue()
	return b.kb.Build()
}

type hcDownSmallTEpiArgs struct {
	kb                *KB
	smemRed           ir.SharedArray
	yAddr, y2Addr     ir.Val
	M, tileMBase      ir.Val
	tileNBase         ir.Val
	hasInj, rnLane    ir.Val
	rmBase, isEvenCol ir.Val
	c160, c256        ir.Val
	c320, c512        ir.Val
	c768              ir.Val
}

func emitHCDownSmallTEpilogue(a hcDownSmallTEpiArgs) {
	kb := a.kb
	isDownTile := kb.ULt(a.tileNBase, a.c320)
	mBaseHM := kb.IAdd(a.tileMBase, a.rmBase)
	kb.IfElse(isDownTile, func() {
		colGlob := kb.IAdd(a.tileNBase, a.rnLane)
		colPair := kb.Shr(colGlob, kb.C1)
		for eIdx := range uint32(8) {
			rInTile := kb.IAdd(a.rmBase, kb.U32(eIdx))
			cell := kb.IAdd(kb.Shl(rInTile, kb.C4), a.rnLane)
			s01 := kb.FAdd(kb.LoadShared(a.smemRed, cell), kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c256)))
			s23 := kb.FAdd(kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c512)), kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c768)))
			v := kb.SiLU(kb.FMul(kb.FAdd(s01, s23), kb.CFQuarter))
			v1 := kb.SubgroupShuffleXor(v, kb.C1)
			pk := kb.PackHalf2x16(v, v1)
			mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
			kb.If(kb.LogAnd(a.isEvenCol, kb.ULt(mGlob, a.M)), func() {
				kb.StoreU32(a.yAddr, kb.IAdd(kb.IMul(mGlob, a.c160), colPair), pk)
			})
		}
	}, func() {
		kb.If(kb.LogAnd(a.hasInj, kb.ULt(a.rnLane, kb.C4)), func() {
			for eIdx := range uint32(8) {
				rInTile := kb.IAdd(a.rmBase, kb.U32(eIdx))
				cell := kb.IAdd(kb.Shl(rInTile, kb.C4), a.rnLane)
				s01 := kb.FAdd(kb.LoadShared(a.smemRed, cell), kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c256)))
				s23 := kb.FAdd(kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c512)), kb.LoadShared(a.smemRed, kb.IAdd(cell, a.c768)))
				sum := kb.FAdd(s01, s23)
				mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
				kb.If(kb.ULt(mGlob, a.M), func() {
					kb.StoreF32(a.y2Addr, kb.IAdd(kb.Shl(mGlob, kb.C2), a.rnLane), sum)
				})
			}
		})
	})
}

// FusedHCDownInjectSmallTSpec is the small-T specialization (T <= 1024) of FusedHCDownInjectSingleReadSpec.
// Grid = (ceil(M/16), 21, 1) when Flags&8 != 0, else (ceil(M/16), 20, 1); localX = 128.
func FusedHCDownInjectSmallTSpec() rdna4.KernelSpec {
	const localX = 128
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("FusedHCDownInjectSmallT", localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c128 := kb.U32(128)
	c160 := kb.U32(160)
	c256 := kb.U32(256)
	c288 := kb.U32(288)
	c320 := kb.U32(320)
	c512 := kb.U32(512)
	c768 := kb.U32(768)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	smemA := kb.DeclareSharedU32(4 * 16 * 18)
	smemB := kb.DeclareSharedU32(4 * 16 * 18)
	smemRed := kb.DeclareSharedF32(4 * 256)
	vC := kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))

	xAddr := kb.ArgU64(0)
	wAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	y2Addr := kb.ArgU64(3)
	M := kb.ArgU32(4)
	N := kb.ArgU32(5)
	K := kb.ArgU32(6)
	flags := kb.ArgU32(8)

	wgM := kb.WGIdX()
	wgN := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	tileMBase := kb.Shl(wgM, kb.C4)
	tileNBase := kb.Shl(wgN, kb.C4)
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)

	kDiv8 := kb.Shr(K, kb.C3)
	ldRow0 := kb.Shr(lane, kb.C2)
	ldRow1 := kb.IAdd(ldRow0, kb.C8)
	ldColV4 := kb.BitAnd(lane, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	mGlob0 := kb.IAdd(tileMBase, ldRow0)
	mGlob1 := kb.IAdd(tileMBase, ldRow1)
	mOk0 := kb.ULt(mGlob0, M)
	mOk1 := kb.ULt(mGlob1, M)
	nGlob0 := kb.IAdd(tileNBase, ldRow0)
	nGlob1 := kb.IAdd(tileNBase, ldRow1)
	nOk0 := kb.ULt(nGlob0, N)
	nOk1 := kb.ULt(nGlob1, N)

	aBase0 := kb.IAdd(kb.IMul(kb.Select(mOk0, mGlob0, kb.C0), kDiv8), ldColV4)
	aBase1 := kb.IAdd(kb.IMul(kb.Select(mOk1, mGlob1, kb.C0), kDiv8), ldColV4)
	bBase0 := kb.IAdd(kb.IMul(kb.Select(nOk0, nGlob0, kb.C0), kDiv8), ldColV4)
	bBase1 := kb.IAdd(kb.IMul(kb.Select(nOk1, nGlob1, kb.C0), kDiv8), ldColV4)
	waveLDSBase := kb.IMul(subID, c288)
	smA0 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow0, c18), ldColU32))
	smA1 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow1, c18), ldColU32))
	var offAB [2]ir.Val
	for ks := range uint32(2) {
		offAB[ks] = kb.IAdd(waveLDSBase, kb.U32(ks*8))
	}
	storeV4U32 := func(smem ir.SharedArray, smBase, uv4, ok ir.Val) {
		vSel := kb.Select(ok, uv4, cV4Zero)
		for wi := range uint32(4) {
			kb.StoreShared(smem, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(vSel, wi))
		}
	}
	kStart := kb.Shl(subID, kb.C5)
	kb.ForU32(kStart, K, c128, func(k ir.Val) {
		kV8 := kb.Shr(k, kb.C3)
		a0 := kb.LoadVec4U32(xAddr, kb.IAdd(aBase0, kV8))
		a1 := kb.LoadVec4U32(xAddr, kb.IAdd(aBase1, kV8))
		b0 := kb.LoadVec4U32(wAddr, kb.IAdd(bBase0, kV8))
		b1 := kb.LoadVec4U32(wAddr, kb.IAdd(bBase1, kV8))
		storeV4U32(smemA, smA0, a0, mOk0)
		storeV4U32(smemA, smA1, a1, mOk1)
		storeV4U32(smemB, smA0, b0, nOk0)
		storeV4U32(smemB, smA1, b1, nOk1)
		kb.SubgroupBarrier()
		for ks := range uint32(2) {
			ma := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemA, offAB[ks], c18, ir.WMMARowMajor)
			mb := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, offAB[ks], c18, ir.WMMAColMajor)
			kb.StoreLocal(vC, kb.WMMAMulAdd(ma, mb, kb.LoadLocal(vC)))
		}
		kb.SubgroupBarrier()
	})
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	redBase := kb.Shl(subID, kb.C8)
	mat := kb.LoadLocal(vC)
	for eIdx := range uint32(8) {
		rInTile := kb.IAdd(rmBase, kb.U32(eIdx))
		idx := kb.IAdd(redBase, kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane))
		kb.StoreShared(smemRed, idx, kb.WMMAExtract(mat, eIdx))
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(subID, kb.C0), func() {
		emitHCDownSmallTEpilogue(hcDownSmallTEpiArgs{
			kb: kb, smemRed: smemRed, yAddr: yAddr, y2Addr: y2Addr,
			M: M, tileMBase: tileMBase, tileNBase: tileNBase,
			hasInj: hasInj, rnLane: rnLane, rmBase: rmBase, isEvenCol: isEvenCol,
			c160: c160, c256: c256, c320: c320, c512: c512, c768: c768,
		})
	})
	return kb.Build()
}

// FusedHCUpMixQuant256F16XSpec is the FP16-X output variant + per-256-block S8 quantization.
// Grid = (D/256 = 10, ceil(T/32), 1), localX = 256.
func FusedHCUpMixQuant256F16XSpec() rdna4.KernelSpec {
	return BuildFusedHCUpMixQuant256RawSpec("FusedHCUpMixQuant256F16X", true)
}

type hcUpMixIRBuilder struct {
	kb         *KB
	outXAsF16  bool
	c10, c15   ir.Val
	c18, c32   ir.Val
	c40, c130  ir.Val
	c320, c640 ir.Val
	c1280      ir.Val
	c2560      ir.Val
	cV4Zero    ir.Val

	smemA, smemB ir.SharedArray
	smemMax      ir.SharedArray
	accX         [4][8]ir.LocalVar
	vC           [4]ir.LocalVar
	vPrefLo      ir.LocalVar

	loAddr, wUpAddr  ir.Val
	xnAddr, xOutAddr ir.Val
	xS8Addr, xScAddr ir.Val
	T                ir.Val
	blk256, wgM      ir.Val
	lid, lane        ir.Val
	subID, subM      ir.Val
	subN             ir.Val
	dBase, dBaseV8   ir.Val
	tileMBase        ir.Val
	subMInWG         ir.Val
	subNInWG         ir.Val
	isALoader, mOkA  ir.Val
	loRowBaseV4      ir.Val
	smABase          ir.Val
	smB0Base         ir.Val
	smBStride        ir.Val
	wRowStride       ir.Val
	xnLdRow0         ir.Val
	xnLdColV4        ir.Val
	xnLdColU32       ir.Val
	offA             [2]ir.Val
	offB             [4][2]ir.Val
	rnLane, rmBase   ir.Val
	isOddCol         ir.Val
}

func (b *hcUpMixIRBuilder) init(name string, outXAsF16 bool) {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.outXAsF16 = outXAsF16
	b.c10 = kb.U32(10)
	b.c15 = kb.U32(15)
	b.c18 = kb.U32(18)
	b.c32 = kb.C32
	b.c40 = kb.U32(40)
	b.c130 = kb.U32(130)
	b.c320 = kb.U32(320)
	b.c640 = kb.U32(640)
	b.c1280 = kb.U32(1280)
	b.c2560 = kb.U32(2560)
	b.cV4Zero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	b.smemA = kb.DeclareSharedU32(32 * 18)
	b.smemB = kb.DeclareSharedU32(256 * 18)
	b.smemMax = kb.DeclareSharedF32(32 * 4)
	for hn := range 4 {
		for e := range 8 {
			b.accX[hn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	for hn := range 4 {
		b.vC[hn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
	}
	b.vPrefLo = kb.DeclareLocal(ir.TVec4U32, b.cV4Zero)

	b.loAddr = kb.ArgU64(0)
	b.wUpAddr = kb.ArgU64(1)
	b.xnAddr = kb.ArgU64(2)
	b.xOutAddr = kb.ArgU64(3)
	b.xS8Addr = kb.ArgU64(4)
	b.xScAddr = kb.ArgU64(5)
	b.T = kb.ArgU32(6)

	b.blk256 = kb.WGIdX()
	b.wgM = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.subM = kb.Shr(b.subID, kb.C2)
	b.subN = kb.BitAnd(b.subID, kb.C3)

	b.dBase = kb.Shl(b.blk256, kb.C8)
	b.dBaseV8 = kb.Shl(b.blk256, kb.C5)
	b.tileMBase = kb.Shl(b.wgM, kb.C5)
	b.subMInWG = kb.Shl(b.subM, kb.C4)
	b.subNInWG = kb.Shl(b.subN, kb.C6)

	ldRow := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	b.isALoader = kb.ULt(b.lid, kb.U32(128))
	mGlobA := kb.IAdd(b.tileMBase, ldRow)
	b.mOkA = kb.ULt(mGlobA, b.T)
	b.loRowBaseV4 = kb.IAdd(kb.IMul(kb.Select(b.mOkA, mGlobA, kb.C0), b.c40), ldColV4)
	b.smABase = kb.IAdd(kb.IMul(ldRow, b.c18), ldColU32)
	b.smB0Base = kb.IAdd(kb.IMul(ldRow, b.c18), ldColU32)
	b.smBStride = kb.U32(64 * 18)
	b.wRowStride = kb.U32(64 * 40)
	b.xnLdRow0 = kb.Shr(b.lid, kb.C5)
	b.xnLdColV4 = kb.BitAnd(b.lid, kb.U32(31))
	b.xnLdColU32 = kb.Shl(b.xnLdColV4, kb.C2)

	for ks := range uint32(2) {
		b.offA[ks] = kb.IAdd(kb.IMul(b.subMInWG, b.c18), kb.U32(ks*8))
	}
	for hn := range uint32(4) {
		nOff := kb.IMul(kb.IAdd(b.subNInWG, kb.U32(hn*16)), b.c18)
		for ks := range uint32(2) {
			b.offB[hn][ks] = kb.IAdd(nOff, kb.U32(ks*8))
		}
	}
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.isOddCol = kb.INe(kb.BitAnd(b.lane, kb.C1), kb.C0)
}

func (b *hcUpMixIRBuilder) emitWMMA() {
	kb := b.kb
	var a [2]ir.Val
	for ks := range uint32(2) {
		a[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemA, b.offA[ks], b.c18, ir.WMMARowMajor)
	}
	for hn := range uint32(4) {
		cur := kb.LoadLocal(b.vC[hn])
		for ks := range uint32(2) {
			mb := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, b.offB[hn][ks], b.c18, ir.WMMAColMajor)
			cur = kb.WMMAMulAdd(a[ks], mb, cur)
		}
		kb.StoreLocal(b.vC[hn], cur)
	}
}

func (b *hcUpMixIRBuilder) storeV4Shared(smem ir.SharedArray, base, v4 ir.Val) {
	for wi := range uint32(4) {
		b.kb.StoreShared(smem, b.kb.IAdd(base, b.kb.U32(wi)), b.kb.Extract(v4, wi))
	}
}

func (b *hcUpMixIRBuilder) emitStreamIter(c ir.Val) {
	kb := b.kb
	ldRow := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	for hn := range 4 {
		kb.StoreLocal(b.vC[hn], kb.WMMAZero(ir.TMatC_F32))
	}
	c2560Off := kb.IMul(c, b.c2560)
	wRow0 := kb.IAdd(kb.IMul(kb.IAdd(kb.IAdd(c2560Off, b.dBase), ldRow), b.c40), ldColV4)
	kb.If(b.isALoader, func() {
		b.storeV4Shared(b.smemA, b.smABase, kb.Select(b.mOkA, kb.LoadVec4U32(b.loAddr, b.loRowBaseV4), b.cV4Zero))
	})
	for s := range uint32(4) {
		wv := kb.LoadVec4U32(b.wUpAddr, kb.IAdd(wRow0, kb.IMul(kb.U32(s), b.wRowStride)))
		b.storeV4Shared(b.smemB, kb.IAdd(b.smB0Base, kb.IMul(kb.U32(s), b.smBStride)), wv)
	}
	kb.WorkgroupBarrier()
	kb.ForU32(b.c32, b.c320, b.c32, func(kNext ir.Val) {
		b.emitStreamKStep(kNext, wRow0)
	})
	b.emitWMMA()
	kb.WorkgroupBarrier()
	b.emitStreamAccumXN(c)
	kb.WorkgroupBarrier()
}

func (b *hcUpMixIRBuilder) emitStreamKStep(kNext, wRow0 ir.Val) {
	kb := b.kb
	kV8 := kb.Shr(kNext, kb.C3)
	kb.If(b.isALoader, func() {
		kb.StoreLocal(b.vPrefLo, kb.Select(b.mOkA, kb.LoadVec4U32(b.loAddr, kb.IAdd(b.loRowBaseV4, kV8)), b.cV4Zero))
	})
	wK0 := kb.IAdd(wRow0, kV8)
	var pW [4]ir.Val
	for s := range uint32(4) {
		pW[s] = kb.LoadVec4U32(b.wUpAddr, kb.IAdd(wK0, kb.IMul(kb.U32(s), b.wRowStride)))
	}
	b.emitWMMA()
	kb.WorkgroupBarrier()
	kb.If(b.isALoader, func() {
		b.storeV4Shared(b.smemA, b.smABase, kb.LoadLocal(b.vPrefLo))
	})
	for s := range uint32(4) {
		b.storeV4Shared(b.smemB, kb.IAdd(b.smB0Base, kb.IMul(kb.U32(s), b.smBStride)), pW[s])
	}
	kb.WorkgroupBarrier()
}

func (b *hcUpMixIRBuilder) emitStreamAccumXN(c ir.Val) {
	kb := b.kb
	xnColBaseV8 := kb.IAdd(kb.IMul(c, b.c320), kb.IAdd(b.dBaseV8, b.xnLdColV4))
	for rs := range uint32(4) {
		rLoc := kb.IAdd(b.xnLdRow0, kb.U32(rs*8))
		mGlob := kb.IAdd(b.tileMBase, rLoc)
		mSafe := kb.Select(kb.ULt(mGlob, b.T), mGlob, kb.C0)
		xv := kb.LoadVec4U32NT(b.xnAddr, kb.IAdd(kb.IMul(mSafe, b.c1280), xnColBaseV8))
		b.storeV4Shared(b.smemB, kb.IAdd(kb.IMul(rLoc, b.c130), b.xnLdColU32), xv)
	}
	kb.WorkgroupBarrier()
	for hn := range uint32(4) {
		mat := kb.LoadLocal(b.vC[hn])
		col256 := kb.IAdd(b.subNInWG, kb.IAdd(kb.U32(hn*16), b.rnLane))
		colPair := kb.Shr(col256, kb.C1)
		for eIdx := range uint32(8) {
			r32 := kb.IAdd(b.subMInWG, kb.IAdd(b.rmBase, kb.U32(eIdx)))
			pkU32 := kb.LoadShared(b.smemB, kb.IAdd(kb.IMul(r32, b.c130), colPair))
			xnF := kb.Select(b.isOddCol, kb.UnpackFP16High(pkU32), kb.UnpackFP16Low(pkU32))
			upF := kb.Sigmoid(kb.WMMAExtract(mat, eIdx))
			kb.StoreLocal(b.accX[hn][eIdx], kb.FMA(xnF, upF, kb.LoadLocal(b.accX[hn][eIdx])))
		}
	}
}

func (b *hcUpMixIRBuilder) emitStreamLoop() {
	b.kb.ForU32(b.kb.C0, b.kb.C4, b.kb.C1, b.emitStreamIter)
}

func (b *hcUpMixIRBuilder) emitEpilogue() {
	kb := b.kb
	isRowLeader := kb.IEq(b.rnLane, kb.C0)
	isEvenCol := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	isPackLeader := kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0)
	isSubN0 := kb.IEq(b.subN, kb.C0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cfTiny := kb.F32(1e-30)
	cFF := kb.U32(0xFF)
	c24 := kb.U32(24)

	for eIdx := range uint32(8) {
		rIn32 := kb.IAdd(b.subMInWG, kb.IAdd(b.rmBase, kb.U32(eIdx)))
		mGlob := kb.IAdd(b.tileMBase, rIn32)
		mOk := kb.ULt(mGlob, b.T)
		maxLocal := kb.CF0
		for hn := range uint32(4) {
			v := kb.FMul(kb.LoadLocal(b.accX[hn][eIdx]), kb.CFQuarter)
			kb.StoreLocal(b.accX[hn][eIdx], v)
			maxLocal = kb.FMax(maxLocal, kb.FAbs(v))
			colD := kb.IAdd(b.dBase, kb.IAdd(b.subNInWG, kb.IAdd(kb.U32(hn*16), b.rnLane)))
			if b.outXAsF16 {
				v1 := kb.SubgroupShuffleXor(v, kb.C1)
				pk := kb.PackHalf2x16(v, v1)
				kb.If(kb.LogAnd(mOk, isEvenCol), func() {
					kb.StoreU32(b.xOutAddr, kb.IAdd(kb.IMul(mGlob, b.c1280), kb.Shr(colD, kb.C1)), pk)
				})
			} else {
				kb.If(mOk, func() {
					kb.StoreF32(b.xOutAddr, kb.IAdd(kb.IMul(mGlob, b.c2560), colD), v)
				})
			}
		}
		for _, off := range []uint32{8, 4, 2, 1} {
			maxLocal = kb.FMax(maxLocal, kb.SubgroupShuffleXor(maxLocal, kb.U32(off)))
		}
		kb.If(isRowLeader, func() {
			kb.StoreShared(b.smemMax, kb.IAdd(kb.Shl(rIn32, kb.C2), b.subN), maxLocal)
		})
	}
	kb.WorkgroupBarrier()
	for eIdx := range uint32(8) {
		rIn32 := kb.IAdd(b.subMInWG, kb.IAdd(b.rmBase, kb.U32(eIdx)))
		mGlob := kb.IAdd(b.tileMBase, rIn32)
		mBase := kb.Shl(rIn32, kb.C2)
		m01 := kb.FMax(kb.LoadShared(b.smemMax, mBase), kb.LoadShared(b.smemMax, kb.IAdd(mBase, kb.C1)))
		m23 := kb.FMax(kb.LoadShared(b.smemMax, kb.IAdd(mBase, kb.C2)), kb.LoadShared(b.smemMax, kb.IAdd(mBase, kb.C3)))
		maxAbs := kb.FMax(m01, m23)
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		mOk := kb.ULt(mGlob, b.T)
		kb.If(kb.LogAnd(mOk, kb.LogAnd(isSubN0, isRowLeader)), func() {
			kb.StoreF32(b.xScAddr, kb.IAdd(kb.IMul(mGlob, b.c10), b.blk256), sc)
		})
		for hn := range uint32(4) {
			v := kb.LoadLocal(b.accX[hn][eIdx])
			q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(v, invSc), cfNeg127, cf127)), cFF)
			pk := kb.BitOr(
				kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
				kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
			)
			colD := kb.IAdd(b.dBase, kb.IAdd(b.subNInWG, kb.IAdd(kb.U32(hn*16), b.rnLane)))
			kb.If(kb.LogAnd(mOk, isPackLeader), func() {
				kb.StoreU32(b.xS8Addr, kb.IAdd(kb.IMul(mGlob, b.c640), kb.Shr(colD, kb.C2)), pk)
			})
		}
	}
}

func fusedHCUpMixQuant256Spec(name string, outXAsF16 bool) rdna4.KernelSpec {
	var b hcUpMixIRBuilder
	b.init(name, outXAsF16)
	b.emitStreamLoop()
	b.emitEpilogue()
	return b.kb.Build()
}
