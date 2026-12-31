package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GDNChunkPushConst is the kernarg block for Chunkwise Parallel WY GDN kernels (104 bytes -> 112 aligned).
type GDNChunkPushConst struct {
	QKVAddr       uint64 // [T, 10240] f32/fp16
	AlphaAddr     uint64 // [T, 48] f32 (Prep overwrites in-place with chunk cumsum G[t, h])
	BetaAddr      uint64 // [T, 48] f32 (OutNormS8 reuses as OutSc [T, 24] f32)
	DtBiasAddr    uint64 // [48] f32
	SSMAAddr      uint64 // [48] f32
	WAddr         uint64 // [48, NChunks, 64, 128] fp16 (OutNormF16/S8 reuses as Out)
	UAddr         uint64 // [48, NChunks, 64, 128] fp16
	StateAddr     uint64 // [48, 128, 128] f32
	StateHistAddr uint64 // [48, NChunks, 128, 128] fp16
	ZOutAddr      uint64 // [T, 48, 128] f32
	NormWAddr     uint64 // [128] f32
	T             uint32
	NChunks       uint32
	Pad0          uint32
	Pad1          uint32
}

// GDNChunkPrepSpec executes Stage 1 of Chunkwise Parallel WY GDN (C=64) for F32 QKV.
// Grid = (48, NChunks, 1), localX = 256.
func GDNChunkPrepSpec() rdna4.KernelSpec {
	return gdnChunkPrepSpec("GDNChunkPrep", false)
}

// GDNChunkPrepF16Spec executes Stage 1 of Chunkwise Parallel WY GDN (C=64) for FP16 QKV.
// Grid = (48, NChunks, 1), localX = 256.
func GDNChunkPrepF16Spec() rdna4.KernelSpec {
	return BuildGDNChunkPrepF16RawSpec()
}

type gdnChunkPrepBuilder struct {
	kb         *KB
	qkvIsF16   bool
	c15, c16   ir.Val
	c34, c48   ir.Val
	c64, c66   ir.Val
	c256, c512 ir.Val
	c1024      ir.Val
	c1280      ir.Val
	c2560      ir.Val
	cV4Zero    ir.Val

	smemKV  ir.SharedArray
	smemT   ir.SharedArray
	smemC   ir.SharedArray
	smemG   ir.SharedArray
	smemBet ir.SharedArray
	sumVar  ir.LocalVar

	h, c, lid, lane ir.Val
	subID           ir.Val
	waveR, waveC    ir.Val
	qkvAddr         ir.Val
	alphaAddr       ir.Val
	betaAddr        ir.Val
	dtBiasAddr      ir.Val
	ssmAAddr        ir.Val
	wAddr, uAddr    ir.Val
	T               ir.Val

	t0, gIdx  ir.Val
	cf20      ir.Val
	cfNeg1000 ir.Val
	cfNeg1    ir.Val

	row8, colU32    ir.Val
	row16, colV8    ir.Val
	colU32_8        ir.Val
	rnLane, rmBase  ir.Val
	isEvenCol       ir.Val
	brOff, brKVBase ir.Val
	subCBase        ir.Val
}

func (b *gdnChunkPrepBuilder) init(name string, qkvIsF16 bool) {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.qkvIsF16 = qkvIsF16

	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c34 = kb.U32(34)
	b.c48 = kb.U32(48)
	b.c64 = kb.U32(64)
	b.c66 = kb.U32(66)
	b.c256 = kb.U32(256)
	b.c512 = kb.U32(512)
	b.c1024 = kb.U32(1024)
	b.c1280 = kb.U32(1280)
	b.c2560 = kb.U32(2560)
	b.cV4Zero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	b.smemKV = kb.DeclareSharedU32(64 * 66)
	b.smemT = kb.DeclareSharedU32(64 * 34)
	b.smemC = kb.DeclareSharedF32(4 * 256)
	b.smemG = kb.DeclareSharedF32(64)
	b.smemBet = kb.DeclareSharedF32(64)
	b.sumVar = kb.DeclareLocal(ir.TF32, kb.CF0)

	b.h = kb.WGIdX()
	b.c = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.waveR = kb.Shr(b.subID, kb.C1)
	b.waveC = kb.BitAnd(b.subID, kb.C1)

	b.qkvAddr = kb.ArgU64(0)
	b.alphaAddr = kb.ArgU64(1)
	b.betaAddr = kb.ArgU64(2)
	b.dtBiasAddr = kb.ArgU64(3)
	b.ssmAAddr = kb.ArgU64(4)
	b.wAddr = kb.ArgU64(5)
	b.uAddr = kb.ArgU64(6)
	b.T = kb.ArgU32(11)

	b.t0 = kb.Shl(b.c, kb.C6)
	b.gIdx = kb.BitAnd(b.h, b.c15)
	b.cf20 = kb.F32(20.0)
	b.cfNeg1000 = kb.F32(-1000.0)
	b.cfNeg1 = kb.F32(-1.0)
}

func (b *gdnChunkPrepBuilder) emitCumsumAndLoadK() {
	kb := b.kb
	dtBias := kb.LoadF32(b.dtBiasAddr, b.h)
	ssmA := kb.LoadF32(b.ssmAAddr, b.h)
	kb.If(kb.ULt(b.lid, b.c64), func() {
		ti := kb.IAdd(b.t0, b.lid)
		ok := kb.ULt(ti, b.T)
		tiSafe := kb.Select(ok, ti, kb.C0)
		abIdx := kb.IAdd(kb.IMul(tiSafe, b.c48), b.h)
		aRaw := kb.FAdd(kb.LoadF32(b.alphaAddr, abIdx), dtBias)
		sp := kb.Select(kb.FGt(aRaw, b.cf20), aRaw, kb.Log(kb.FAdd(kb.CF1, kb.Exp(aRaw))))
		gv := kb.Select(ok, kb.FMul(ssmA, sp), kb.CF0)
		bv := kb.Select(ok, kb.Sigmoid(kb.LoadF32(b.betaAddr, abIdx)), kb.CF0)
		kb.StoreShared(b.smemBet, b.lid, bv)
		kb.StoreShared(b.smemG, b.lid, kb.SubgroupInclusiveAddF32(gv))
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(b.lid, b.c64), func() {
		gVal := kb.LoadShared(b.smemG, b.lid)
		w0Tot := kb.LoadShared(b.smemG, kb.U32(31))
		gFinal := kb.Select(kb.UGe(b.lid, kb.C32), kb.FAdd(gVal, w0Tot), gVal)
		kb.StoreShared(b.smemG, b.lid, gFinal)
		ti := kb.IAdd(b.t0, b.lid)
		kb.If(kb.ULt(ti, b.T), func() {
			kb.StoreF32(b.alphaAddr, kb.IAdd(kb.IMul(ti, b.c48), b.h), gFinal)
		})
	})

	b.row8 = kb.Shr(b.lid, kb.C5)
	b.colU32 = kb.Shl(b.lane, kb.C1)
	b.row16 = kb.Shr(b.lid, kb.C4)
	b.colV8 = kb.BitAnd(b.lid, b.c15)
	b.colU32_8 = kb.Shl(b.colV8, kb.C2)
	if b.qkvIsF16 {
		kHeadF16Off := kb.IAdd(b.c256, kb.Shl(b.gIdx, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(b.row16, kb.U32(rStep))
			ti := kb.IAdd(b.t0, ri)
			ok := kb.ULt(ti, b.T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			kv := kb.Select(ok, kb.LoadVec4U32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c1280), kb.IAdd(kHeadF16Off, b.colV8))), b.cV4Zero)
			smBase := kb.IAdd(kb.IMul(ri, b.c66), b.colU32_8)
			for wi := range uint32(4) {
				kb.StoreShared(b.smemKV, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}
	} else {
		kHeadV4Off := kb.IAdd(b.c512, kb.Shl(b.gIdx, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(b.row8, kb.U32(rStep))
			ti := kb.IAdd(b.t0, ri)
			ok := kb.ULt(ti, b.T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			kv := kb.LoadVec4F32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c2560), kb.IAdd(kHeadV4Off, b.lane)))
			smBase := kb.IAdd(kb.IMul(ri, b.c66), b.colU32)
			p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 0)), kb.ClampF16(kb.Extract(kv, 1))), kb.C0)
			p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 2)), kb.ClampF16(kb.Extract(kv, 3))), kb.C0)
			kb.StoreShared(b.smemKV, smBase, p0)
			kb.StoreShared(b.smemKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()
}

func (b *gdnChunkPrepBuilder) storeMatCToT(mat ir.Val, dstR, dstC uint32, neg bool) {
	kb := b.kb
	colPair := kb.IAdd(kb.U32(dstC*8), kb.Shr(b.rnLane, kb.C1))
	rBase := kb.IAdd(kb.U32(dstR*16), b.rmBase)
	for e := range uint32(8) {
		v := kb.WMMAExtract(mat, e)
		if neg {
			v = kb.FMul(v, b.cfNeg1)
		}
		v = kb.ClampF16(v)
		v1 := kb.SubgroupShuffleXor(v, kb.C1)
		pk := kb.PackHalf2x16(v, v1)
		kb.If(b.isEvenCol, func() {
			rr := kb.IAdd(rBase, kb.U32(e))
			kb.StoreShared(b.smemT, kb.IAdd(kb.IMul(rr, b.c34), colPair), pk)
		})
	}
}

func (b *gdnChunkPrepBuilder) emitTrilAndDiagInv() {
	kb := b.kb
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.isEvenCol = kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)

	b.brOff = kb.Shl(b.waveR, kb.C4)
	b.brKVBase = kb.IMul(b.brOff, b.c66)
	kb.ForU32(b.waveC, kb.IAdd(b.waveR, kb.C1), kb.C2, func(bc ir.Val) {
		bcOff := kb.Shl(bc, kb.C4)
		bcKVBase := kb.IMul(bcOff, b.c66)
		acc := kb.WMMAZero(ir.TMatC_F32)
		for ks := range uint32(8) {
			ksOff := kb.U32(ks * 8)
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemKV, kb.IAdd(b.brKVBase, ksOff), b.c66, ir.WMMARowMajor)
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(bcKVBase, ksOff), b.c66, ir.WMMAColMajor)
			acc = kb.WMMAMulAdd(mA, mB, acc)
		}
		j := kb.IAdd(bcOff, b.rnLane)
		gj := kb.LoadShared(b.smemG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := range uint32(8) {
			i := kb.IAdd(b.brOff, kb.IAdd(b.rmBase, kb.U32(e)))
			dot := kb.WMMAExtract(acc, e)
			gi := kb.LoadShared(b.smemG, i)
			bi := kb.LoadShared(b.smemBet, i)
			keep := kb.UGt(i, j)
			diff := kb.Select(keep, kb.FSub(gi, gj), b.cfNeg1000)
			val := kb.Select(keep, kb.ClampF16(kb.FMul(kb.FMul(bi, kb.Exp(diff)), dot)), kb.CF0)
			val1 := kb.SubgroupShuffleXor(val, kb.C1)
			pk := kb.PackHalf2x16(val, val1)
			kb.If(b.isEvenCol, func() {
				kb.StoreShared(b.smemT, kb.IAdd(kb.IMul(i, b.c34), jPair), pk)
			})
		}
	})
	zColPair := b.lane
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(b.row8, kb.U32(rStep))
		kb.If(kb.UGt(kb.Shr(zColPair, kb.C3), kb.Shr(ri, kb.C4)), func() {
			kb.StoreShared(b.smemT, kb.IAdd(kb.IMul(ri, b.c34), zColPair), kb.C0)
		})
	}
	kb.WorkgroupBarrier()

	b.subCBase = kb.IMul(kb.BitAnd(b.subID, kb.C3), b.c256)
	kb.If(kb.ULt(b.subID, kb.C4), func() {
		b.emitDiagInvWave()
	})
	kb.WorkgroupBarrier()
}

func (b *gdnChunkPrepBuilder) emitDiagInvWave() {
	kb := b.kb
	bOff := kb.Shl(b.subID, kb.C4)
	for e := range uint32(8) {
		flat := kb.IAdd(b.lane, kb.U32(e*32))
		rr := kb.Shr(flat, kb.C4)
		cc := kb.BitAnd(flat, b.c15)
		kb.StoreShared(b.smemC, kb.IAdd(b.subCBase, flat), kb.Select(kb.IEq(rr, cc), kb.CF1, kb.CF0))
	}
	kb.If(kb.ULt(b.lane, b.c16), func() {
		b.emitDiagInvForwardSub(bOff)
	})
	bColPair := kb.Shr(bOff, kb.C1)
	for e := range uint32(4) {
		flatPair := kb.IAdd(b.lane, kb.U32(e*32))
		rr := kb.Shr(flatPair, kb.C3)
		cp := kb.BitAnd(flatPair, kb.C7)
		cIdx := kb.IAdd(b.subCBase, kb.Shl(flatPair, kb.C1))
		v0 := kb.ClampF16(kb.LoadShared(b.smemC, cIdx))
		v1 := kb.ClampF16(kb.LoadShared(b.smemC, kb.IAdd(cIdx, kb.C1)))
		kb.StoreShared(b.smemT, kb.IAdd(kb.IMul(kb.IAdd(bOff, rr), b.c34), kb.IAdd(bColPair, cp)), kb.PackHalf2x16(v0, v1))
	}
}

func (b *gdnChunkPrepBuilder) emitDiagInvForwardSub(bOff ir.Val) {
	kb := b.kb
	j := b.lane
	kb.ForU32(kb.C1, b.c16, kb.C1, func(ci ir.Val) {
		kb.If(kb.ULt(j, ci), func() {
			kb.StoreLocal(b.sumVar, kb.CF0)
			iGlob := kb.IAdd(bOff, ci)
			aRowBase := kb.IMul(iGlob, b.c34)
			kb.ForU32(j, ci, kb.C1, func(m ir.Val) {
				mGlob := kb.IAdd(bOff, m)
				pkA := kb.LoadShared(b.smemT, kb.IAdd(aRowBase, kb.Shr(mGlob, kb.C1)))
				aVal := kb.Select(kb.INe(kb.BitAnd(mGlob, kb.C1), kb.C0), kb.UnpackFP16High(pkA), kb.UnpackFP16Low(pkA))
				tVal := kb.LoadShared(b.smemC, kb.IAdd(b.subCBase, kb.IAdd(kb.Shl(m, kb.C4), j)))
				kb.StoreLocal(b.sumVar, kb.FMA(aVal, tVal, kb.LoadLocal(b.sumVar)))
			})
			kb.StoreShared(b.smemC, kb.IAdd(b.subCBase, kb.IAdd(kb.Shl(ci, kb.C4), j)), kb.FMul(kb.LoadLocal(b.sumVar), b.cfNeg1))
		})
	})
}

func (b *gdnChunkPrepBuilder) loadTA(br, bc uint32) ir.Val {
	return b.kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemT, b.kb.U32(br*16*34+bc*8), b.c34, ir.WMMARowMajor)
}

func (b *gdnChunkPrepBuilder) loadTB(br, bc uint32) ir.Val {
	return b.kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemT, b.kb.U32(br*16*34+bc*8), b.c34, ir.WMMARowMajor)
}

func (b *gdnChunkPrepBuilder) copyCToTBottomLeft(neg bool) {
	kb := b.kb
	kb.If(kb.ULt(b.subID, kb.C4), func() {
		blR := kb.IAdd(kb.C2, kb.Shr(b.subID, kb.C1))
		blC := kb.BitAnd(b.subID, kb.C1)
		blROff := kb.Shl(blR, kb.C4)
		blCPair := kb.Shl(blC, kb.C3)
		for e := range uint32(4) {
			flatPair := kb.IAdd(b.lane, kb.U32(e*32))
			rr := kb.IAdd(blROff, kb.Shr(flatPair, kb.C3))
			cp := kb.IAdd(blCPair, kb.BitAnd(flatPair, kb.C7))
			cIdx := kb.IAdd(b.subCBase, kb.Shl(flatPair, kb.C1))
			var v0, v1 ir.Val
			if neg {
				v0 = kb.ClampF16(kb.FMul(kb.LoadShared(b.smemC, cIdx), b.cfNeg1))
				v1 = kb.ClampF16(kb.FMul(kb.LoadShared(b.smemC, kb.IAdd(cIdx, kb.C1)), b.cfNeg1))
			} else {
				v0 = kb.ClampF16(kb.LoadShared(b.smemC, cIdx))
				v1 = kb.ClampF16(kb.LoadShared(b.smemC, kb.IAdd(cIdx, kb.C1)))
			}
			kb.StoreShared(b.smemT, kb.IAdd(kb.IMul(rr, b.c34), cp), kb.PackHalf2x16(v0, v1))
		}
	})
}

func (b *gdnChunkPrepBuilder) emitBlockInvert() {
	kb := b.kb
	kb.If(kb.IEq(b.subID, kb.C0), func() {
		r := kb.WMMAMulAdd(b.loadTA(1, 0), b.loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		b.storeMatCToT(r, 1, 0, false)
		kb.SubgroupBarrier()
		res := kb.WMMAMulAdd(b.loadTA(1, 1), b.loadTB(1, 0), kb.WMMAZero(ir.TMatC_F32))
		b.storeMatCToT(res, 1, 0, true)
	})
	kb.If(kb.IEq(b.subID, kb.C1), func() {
		r := kb.WMMAMulAdd(b.loadTA(3, 2), b.loadTB(2, 2), kb.WMMAZero(ir.TMatC_F32))
		b.storeMatCToT(r, 3, 2, false)
		kb.SubgroupBarrier()
		res := kb.WMMAMulAdd(b.loadTA(3, 3), b.loadTB(3, 2), kb.WMMAZero(ir.TMatC_F32))
		b.storeMatCToT(res, 3, 2, true)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(b.subID, kb.C0), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(2, 0), b.loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(b.loadTA(2, 1), b.loadTB(1, 0), r0)
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C1), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(2, 1), b.loadTB(1, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C2), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(3, 0), b.loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(b.loadTA(3, 1), b.loadTB(1, 0), r0)
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C3), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(3, 1), b.loadTB(1, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r0, ir.WMMARowMajor)
	})
	kb.WorkgroupBarrier()
	b.copyCToTBottomLeft(false)
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(b.subID, kb.C0), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(2, 2), b.loadTB(2, 0), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C1), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(2, 2), b.loadTB(2, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C2), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(3, 2), b.loadTB(2, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(b.loadTA(3, 3), b.loadTB(3, 0), r0)
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(b.subID, kb.C3), func() {
		r0 := kb.WMMAMulAdd(b.loadTA(3, 2), b.loadTB(2, 1), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(b.loadTA(3, 3), b.loadTB(3, 1), r0)
		kb.WMMAStoreShared(b.smemC, b.subCBase, b.c16, r1, ir.WMMARowMajor)
	})
	kb.WorkgroupBarrier()
	b.copyCToTBottomLeft(true)
}

func (b *gdnChunkPrepBuilder) emitScaleAndStoreWU() {
	kb := b.kb
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(b.row8, kb.U32(rStep))
		sc := kb.FMul(kb.LoadShared(b.smemBet, ri), kb.Exp(kb.LoadShared(b.smemG, ri)))
		smBase := kb.IAdd(kb.IMul(ri, b.c66), b.colU32)
		for wi := range uint32(2) {
			idx := kb.IAdd(smBase, kb.U32(wi))
			pk := kb.LoadShared(b.smemKV, idx)
			k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), sc))
			k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), sc))
			kb.StoreShared(b.smemKV, idx, kb.PackHalf2x16(k0, k1))
		}
	}
	kb.WorkgroupBarrier()

	chunkU32Base := kb.Shl(kb.IAdd(kb.IMul(b.c, b.c48), b.h), kb.U32(12))
	nbStart := kb.Shl(b.waveC, kb.C2)
	colPair16 := kb.Shr(b.rnLane, kb.C1)
	emitTMatMulStoreDirect := func(dstAddr ir.Val) {
		tRowOff := kb.IMul(b.brOff, b.c34)
		var mA [4]ir.Val
		for kbBlk := range uint32(4) {
			mA[kbBlk] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemT, kb.IAdd(tRowOff, kb.U32(kbBlk*8)), b.c34, ir.WMMARowMajor)
		}
		for nLoc := range uint32(4) {
			nb := kb.IAdd(nbStart, kb.U32(nLoc))
			nb8 := kb.Shl(nb, kb.C3)
			acc := kb.WMMAZero(ir.TMatC_F32)
			for kbBlk := range uint32(4) {
				mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(kb.U32(kbBlk*16*66), nb8), b.c66, ir.WMMARowMajor)
				acc = kb.WMMAMulAdd(mA[kbBlk], mB, acc)
			}
			dstCol := kb.IAdd(nb8, colPair16)
			for e := range uint32(8) {
				v0 := kb.ClampF16(kb.WMMAExtract(acc, e))
				v1 := kb.SubgroupShuffleXor(v0, kb.C1)
				pk := kb.PackHalf2x16(v0, v1)
				kb.If(b.isEvenCol, func() {
					rr := kb.IAdd(b.brOff, kb.IAdd(b.rmBase, kb.U32(e)))
					kb.StoreU32NT(dstAddr, kb.IAdd(chunkU32Base, kb.IAdd(kb.Shl(rr, kb.C6), dstCol)), pk)
				})
			}
		}
	}
	emitTMatMulStoreDirect(b.wAddr)
	kb.WorkgroupBarrier()

	if b.qkvIsF16 {
		vHeadF16Off := kb.IAdd(b.c512, kb.Shl(b.h, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(b.row16, kb.U32(rStep))
			ti := kb.IAdd(b.t0, ri)
			ok := kb.ULt(ti, b.T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			vv := kb.LoadVec4U32NT(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c1280), kb.IAdd(vHeadF16Off, b.colV8)))
			bi := kb.Select(ok, kb.LoadShared(b.smemBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, b.c66), b.colU32_8)
			for wi := range uint32(4) {
				pk := kb.Extract(vv, wi)
				e0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), bi))
				e1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), bi))
				kb.StoreShared(b.smemKV, kb.IAdd(smBase, kb.U32(wi)), kb.PackHalf2x16(e0, e1))
			}
		}
	} else {
		vHeadV4Off := kb.IAdd(b.c1024, kb.Shl(b.h, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(b.row8, kb.U32(rStep))
			ti := kb.IAdd(b.t0, ri)
			ok := kb.ULt(ti, b.T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			vv := kb.LoadVec4F32NT(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c2560), kb.IAdd(vHeadV4Off, b.lane)))
			bi := kb.Select(ok, kb.LoadShared(b.smemBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, b.c66), b.colU32)
			p0 := kb.PackHalf2x16(kb.ClampF16(kb.FMul(kb.Extract(vv, 0), bi)), kb.ClampF16(kb.FMul(kb.Extract(vv, 1), bi)))
			p1 := kb.PackHalf2x16(kb.ClampF16(kb.FMul(kb.Extract(vv, 2), bi)), kb.ClampF16(kb.FMul(kb.Extract(vv, 3), bi)))
			kb.StoreShared(b.smemKV, smBase, p0)
			kb.StoreShared(b.smemKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()
	emitTMatMulStoreDirect(b.uAddr)
}

func gdnChunkPrepSpec(name string, qkvIsF16 bool) rdna4.KernelSpec {
	var b gdnChunkPrepBuilder
	b.init(name, qkvIsF16)
	b.emitCumsumAndLoadK()
	b.emitTrilAndDiagInv()
	b.emitBlockInvert()
	b.emitScaleAndStoreWU()
	return b.kb.Build()
}
