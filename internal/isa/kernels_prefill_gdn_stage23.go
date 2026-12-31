package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GDNChunkStateSpec executes Stage 2 (sequential state recurrence) of Chunkwise Parallel WY GDN.
// Grid = (48, 4, 1), localX = 128. Uses GDNChunkPushConst.
func GDNChunkStateSpec() rdna4.KernelSpec {
	return gdnChunkStateSpec("GDNChunkState", false)
}

// GDNChunkStateF16Spec is the FP16-QKVOut specialized Stage 2 kernel.
// Grid = (48, 4, 1), localX = 128. Uses GDNChunkPushConst.
func GDNChunkStateF16Spec() rdna4.KernelSpec {
	return BuildGDNChunkStateF16RawSpec()
}

type gdnChunkStateBuilder struct {
	kb         *KB
	forceF16   bool
	c15, c16   ir.Val
	c18, c48   ir.Val
	c64, c256  ir.Val
	c512       ir.Val
	c1280      ir.Val
	c2560      ir.Val
	c16384     ir.Val
	smemS      ir.SharedArray
	smemWK     ir.SharedArray
	smemU      ir.SharedArray
	smemG      ir.SharedArray
	regS       [4][8]ir.LocalVar
	h, vBlk    ir.Val
	lid, lane  ir.Val
	subID      ir.Val
	subK, subN ir.Val
	qkvAddr    ir.Val
	gAddr      ir.Val
	wAddr      ir.Val
	uAddr      ir.Val
	stateAddr  ir.Val
	sHistAddr  ir.Val
	T, nChunks ir.Val
	qkvIsF16   ir.Val
	gIdx       ir.Val
	vCol0      ir.Val
	rnLane     ir.Val
	rmBase     ir.Val
	isEvenCol  ir.Val
	isOddCol   ir.Val
	sBase      ir.Val
	sColPair   ir.Val
	sColGlob   ir.Val
	uRow0      ir.Val
	uColV4     ir.Val
	uColU32    ir.Val
	kRow0      ir.Val
	kColV4     ir.Val
	kColU32    ir.Val
	vBlkV4Off  ir.Val
	kHeadV4Off ir.Val
	kHeadF16O  ir.Val
	mRowBase   ir.Val
}

func (b *gdnChunkStateBuilder) init(name string, forceF16QKV bool) {
	const localX = 128
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.forceF16 = forceF16QKV
	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c18 = kb.U32(18)
	b.c48 = kb.U32(48)
	b.c64 = kb.U32(64)
	b.c256 = kb.U32(256)
	b.c512 = kb.U32(512)
	b.c1280 = kb.U32(1280)
	b.c2560 = kb.U32(2560)
	b.c16384 = kb.U32(16384)
	b.smemS = kb.DeclareSharedU32(128 * 18)
	b.smemWK = kb.DeclareSharedU32(64 * 18)
	b.smemU = kb.DeclareSharedU32(64 * 18)
	b.smemG = kb.DeclareSharedF32(128)
	for ks := range 4 {
		for e := range 8 {
			b.regS[ks][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	b.h = kb.WGIdX()
	b.vBlk = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.subK = kb.Shr(b.subID, kb.C1)
	b.subN = kb.BitAnd(b.subID, kb.C1)
	b.qkvAddr = kb.ArgU64(0)
	b.gAddr = kb.ArgU64(1)
	b.wAddr = kb.ArgU64(5)
	b.uAddr = kb.ArgU64(6)
	b.stateAddr = kb.ArgU64(7)
	b.sHistAddr = kb.ArgU64(8)
	b.T = kb.ArgU32(11)
	b.nChunks = kb.ArgU32(12)
	b.qkvIsF16 = kb.INe(kb.BitAnd(kb.ArgU32(13), kb.C2), kb.C0)
	b.gIdx = kb.BitAnd(b.h, b.c15)
	b.vCol0 = kb.Shl(b.vBlk, kb.C5)
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.isEvenCol = kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	b.isOddCol = kb.INe(kb.BitAnd(b.lane, kb.C1), kb.C0)
}

func (b *gdnChunkStateBuilder) emitLoadStateAndCoords() {
	kb := b.kb
	b.sBase = kb.IMul(b.h, b.c16384)
	sColLoc := kb.IAdd(kb.Shl(b.subN, kb.C4), b.rnLane)
	b.sColPair = kb.Shr(sColLoc, kb.C1)
	b.sColGlob = kb.IAdd(b.vCol0, sColLoc)
	for ks := range uint32(4) {
		kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(b.subK, kb.C4), b.rmBase))
		for e := range uint32(8) {
			ki := kb.IAdd(kBase, kb.U32(e))
			kb.StoreLocal(b.regS[ks][e], kb.LoadF32(b.stateAddr, kb.IAdd(b.sBase, kb.IAdd(kb.Shl(ki, kb.C7), b.sColGlob))))
		}
	}
	b.uRow0 = kb.Shr(b.lid, kb.C2)
	b.uColV4 = kb.BitAnd(b.lid, kb.C3)
	b.uColU32 = kb.Shl(b.uColV4, kb.C2)
	b.kRow0 = kb.Shr(b.lid, kb.C3)
	b.kColV4 = kb.BitAnd(b.lid, kb.C7)
	b.kColU32 = kb.Shl(b.kColV4, kb.C1)
	b.vBlkV4Off = kb.Shl(b.vBlk, kb.C2)
	b.kHeadV4Off = kb.IAdd(b.c512, kb.Shl(b.gIdx, kb.C5))
	b.kHeadF16O = kb.IAdd(b.c256, kb.Shl(b.gIdx, kb.C4))
	b.mRowBase = kb.Shl(b.subID, kb.C4)
}

func (b *gdnChunkStateBuilder) emitStageAndWS(t0, chunkV4Off, sHistV4Off ir.Val) (ir.Val, ir.Val) {
	kb := b.kb
	for ks := range uint32(4) {
		kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(b.subK, kb.C4), b.rmBase))
		for e := range uint32(8) {
			c0 := kb.ClampF16(kb.LoadLocal(b.regS[ks][e]))
			c1 := kb.SubgroupShuffleXor(c0, kb.C1)
			pk := kb.PackHalf2x16(c0, c1)
			kb.If(b.isEvenCol, func() {
				ki := kb.IAdd(kBase, kb.U32(e))
				kb.StoreShared(b.smemS, kb.IAdd(kb.IMul(ki, b.c18), b.sColPair), pk)
			})
		}
	}
	kb.If(kb.ULt(b.lid, b.c64), func() {
		ti := kb.IAdd(t0, b.lid)
		tiSafe := kb.Select(kb.ULt(ti, b.T), ti, kb.ISub(b.T, kb.C1))
		kb.StoreShared(b.smemG, b.lid, kb.LoadF32(b.gAddr, kb.IAdd(kb.IMul(tiSafe, b.c48), b.h)))
	})
	for rStep := uint32(0); rStep < 64; rStep += 32 {
		ri := kb.IAdd(b.uRow0, kb.U32(rStep))
		utV4 := kb.LoadVec4U32(b.uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(b.vBlkV4Off, b.uColV4))))
		smB := kb.IAdd(kb.IMul(ri, b.c18), b.uColU32)
		for wi := range uint32(4) {
			kb.StoreShared(b.smemU, kb.IAdd(smB, kb.U32(wi)), kb.Extract(utV4, wi))
		}
	}
	kb.WorkgroupBarrier()
	for rStep := uint32(0); rStep < 128; rStep += 32 {
		ki := kb.IAdd(b.uRow0, kb.U32(rStep))
		smB := kb.IAdd(kb.IMul(ki, b.c18), b.uColU32)
		v4 := kb.ConstructVec4U32(
			kb.LoadShared(b.smemS, smB),
			kb.LoadShared(b.smemS, kb.IAdd(smB, kb.C1)),
			kb.LoadShared(b.smemS, kb.IAdd(smB, kb.C2)),
			kb.LoadShared(b.smemS, kb.IAdd(smB, kb.C3)),
		)
		kb.StoreVec4U32NT(b.sHistAddr, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(ki, kb.C4), kb.IAdd(b.vBlkV4Off, b.uColV4))), v4)
	}
	loadWStrip := func(ks uint32) [2]ir.Val {
		kV4Off := kb.U32(ks * 4)
		var wv [2]ir.Val
		for rIdx := range uint32(2) {
			ri := kb.IAdd(b.uRow0, kb.U32(rIdx*32))
			wv[rIdx] = kb.LoadVec4U32(b.wAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(kV4Off, b.uColV4))))
		}
		return wv
	}
	commitWStrip := func(wv [2]ir.Val) {
		for rIdx := range uint32(2) {
			ri := kb.IAdd(b.uRow0, kb.U32(rIdx*32))
			smB := kb.IAdd(kb.IMul(ri, b.c18), b.uColU32)
			for wi := range uint32(4) {
				kb.StoreShared(b.smemWK, kb.IAdd(smB, kb.U32(wi)), kb.Extract(wv[rIdx], wi))
			}
		}
	}
	commitWStrip(loadWStrip(0))
	kb.WorkgroupBarrier()
	ws0 := kb.WMMAZero(ir.TMatC_F32)
	ws1 := kb.WMMAZero(ir.TMatC_F32)
	for ks := range uint32(4) {
		var nextW [2]ir.Val
		if ks+1 < 4 {
			nextW = loadWStrip(ks + 1)
		}
		for kk := range uint32(2) {
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemWK, kb.IAdd(kb.IMul(b.mRowBase, b.c18), kb.U32(kk*8)), b.c18, ir.WMMARowMajor)
			sOff := (ks*32 + kk*16) * 18
			mB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemS, kb.U32(sOff), b.c18, ir.WMMARowMajor)
			mB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemS, kb.U32(sOff+8), b.c18, ir.WMMARowMajor)
			ws0 = kb.WMMAMulAdd(mA, mB0, ws0)
			ws1 = kb.WMMAMulAdd(mA, mB1, ws1)
		}
		if ks+1 < 4 {
			kb.WorkgroupBarrier()
			commitWStrip(nextW)
			kb.WorkgroupBarrier()
		}
	}
	return ws0, ws1
}

func (b *gdnChunkStateBuilder) emitUpdateStateF16(t0, decEnd, kRowOffU32, uColOffU32 ir.Val) {
	kb := b.kb
	loadKF16Strip := func(ks uint32) [2]ir.Val {
		kF16Off := kb.IAdd(b.kHeadF16O, kb.U32(ks*4))
		var kv [2]ir.Val
		for rIdx := range uint32(2) {
			ri := kb.IAdd(b.uRow0, kb.U32(rIdx*32))
			ti := kb.IAdd(t0, ri)
			tiSafe := kb.Select(kb.ULt(ti, b.T), ti, kb.C0)
			kv[rIdx] = kb.LoadVec4U32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c1280), kb.IAdd(kF16Off, b.uColV4)))
		}
		return kv
	}
	commitKF16Strip := func(kv [2]ir.Val) {
		for rIdx := range uint32(2) {
			ri := kb.IAdd(b.uRow0, kb.U32(rIdx*32))
			kDec := kb.LoadShared(b.smemG, kb.IAdd(ri, b.c64))
			smB := kb.IAdd(kb.IMul(ri, b.c18), b.uColU32)
			for wi := range uint32(4) {
				pk := kb.Extract(kv[rIdx], wi)
				k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), kDec))
				k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), kDec))
				kb.StoreShared(b.smemWK, kb.IAdd(smB, kb.U32(wi)), kb.PackHalf2x16(k0, k1))
			}
		}
	}
	commitKF16Strip(loadKF16Strip(0))
	kb.WorkgroupBarrier()
	for ks := range uint32(4) {
		var nextK [2]ir.Val
		if ks+1 < 4 {
			nextK = loadKF16Strip(ks + 1)
		}
		dS := kb.WMMAZero(ir.TMatC_F32)
		for ts := range uint32(4) {
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemWK, kb.IAdd(kb.U32(ts*16*18), kRowOffU32), b.c18, ir.WMMAColMajor)
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemU, kb.IAdd(kb.U32(ts*16*18), uColOffU32), b.c18, ir.WMMARowMajor)
			dS = kb.WMMAMulAdd(mA, mB, dS)
		}
		for e := range uint32(8) {
			dv := kb.WMMAExtract(dS, e)
			kb.StoreLocal(b.regS[ks][e], kb.FMA(kb.LoadLocal(b.regS[ks][e]), decEnd, dv))
		}
		kb.WorkgroupBarrier()
		if ks+1 < 4 {
			commitKF16Strip(nextK)
			kb.WorkgroupBarrier()
		}
	}
}

func (b *gdnChunkStateBuilder) emitUpdateStateGeneric(t0, decEnd, kRowOffU32, uColOffU32 ir.Val) {
	kb := b.kb
	for ks := range uint32(4) {
		kV4Off := kb.IAdd(b.kHeadV4Off, kb.U32(ks*8))
		kF16Off := kb.IAdd(b.kHeadF16O, kb.U32(ks*4))
		kb.IfElse(b.qkvIsF16, func() {
			for rStep := uint32(0); rStep < 64; rStep += 32 {
				ri := kb.IAdd(b.uRow0, kb.U32(rStep))
				ti := kb.IAdd(t0, ri)
				tiSafe := kb.Select(kb.ULt(ti, b.T), ti, kb.C0)
				kv := kb.LoadVec4U32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c1280), kb.IAdd(kF16Off, b.uColV4)))
				kDec := kb.LoadShared(b.smemG, kb.IAdd(ri, b.c64))
				smB := kb.IAdd(kb.IMul(ri, b.c18), b.uColU32)
				for wi := range uint32(4) {
					pk := kb.Extract(kv, wi)
					k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), kDec))
					k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), kDec))
					kb.StoreShared(b.smemWK, kb.IAdd(smB, kb.U32(wi)), kb.PackHalf2x16(k0, k1))
				}
			}
		}, func() {
			for rStep := uint32(0); rStep < 64; rStep += 16 {
				ri := kb.IAdd(b.kRow0, kb.U32(rStep))
				ti := kb.IAdd(t0, ri)
				tiSafe := kb.Select(kb.ULt(ti, b.T), ti, kb.C0)
				kv := kb.LoadVec4F32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c2560), kb.IAdd(kV4Off, b.kColV4)))
				kDec := kb.LoadShared(b.smemG, kb.IAdd(ri, b.c64))
				k0 := kb.ClampF16(kb.FMul(kb.Extract(kv, 0), kDec))
				k1 := kb.ClampF16(kb.FMul(kb.Extract(kv, 1), kDec))
				k2 := kb.ClampF16(kb.FMul(kb.Extract(kv, 2), kDec))
				k3 := kb.ClampF16(kb.FMul(kb.Extract(kv, 3), kDec))
				smB := kb.IAdd(kb.IMul(ri, b.c18), b.kColU32)
				kb.StoreShared(b.smemWK, smB, kb.PackHalf2x16(k0, k1))
				kb.StoreShared(b.smemWK, kb.IAdd(smB, kb.C1), kb.PackHalf2x16(k2, k3))
			}
		})
		kb.WorkgroupBarrier()
		dS := kb.WMMAZero(ir.TMatC_F32)
		for ts := range uint32(4) {
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemWK, kb.IAdd(kb.U32(ts*16*18), kRowOffU32), b.c18, ir.WMMAColMajor)
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemU, kb.IAdd(kb.U32(ts*16*18), uColOffU32), b.c18, ir.WMMARowMajor)
			dS = kb.WMMAMulAdd(mA, mB, dS)
		}
		for e := range uint32(8) {
			dv := kb.WMMAExtract(dS, e)
			kb.StoreLocal(b.regS[ks][e], kb.FMA(kb.LoadLocal(b.regS[ks][e]), decEnd, dv))
		}
		kb.WorkgroupBarrier()
	}
}

func (b *gdnChunkStateBuilder) emitChunkBody(c ir.Val) {
	kb := b.kb
	t0 := kb.Shl(c, kb.C6)
	hcIdx := kb.IAdd(kb.IMul(c, b.c48), b.h)
	chunkV4Off := kb.Shl(hcIdx, kb.U32(10))
	sHistV4Off := kb.Shl(hcIdx, kb.U32(11))

	ws0, ws1 := b.emitStageAndWS(t0, chunkV4Off, sHistV4Off)

	gEnd := kb.LoadShared(b.smemG, kb.U32(63))
	decEnd := kb.Exp(gEnd)
	wsTiles := [2]ir.Val{ws0, ws1}
	for nt := range uint32(2) {
		colPair := kb.IAdd(kb.U32(nt*8), kb.Shr(b.rnLane, kb.C1))
		for e := range uint32(8) {
			ri := kb.IAdd(b.mRowBase, kb.IAdd(b.rmBase, kb.U32(e)))
			uIdx := kb.IAdd(kb.IMul(ri, b.c18), colPair)
			pkOld := kb.LoadShared(b.smemU, uIdx)
			uOld := kb.Select(b.isOddCol, kb.UnpackFP16High(pkOld), kb.UnpackFP16Low(pkOld))
			ok := kb.ULt(kb.IAdd(t0, ri), b.T)
			uNew := kb.Select(ok, kb.ClampF16(kb.FSub(uOld, kb.WMMAExtract(wsTiles[nt], e))), kb.CF0)
			uNew1 := kb.SubgroupShuffleXor(uNew, kb.C1)
			pk := kb.PackHalf2x16(uNew, uNew1)
			kb.If(b.isEvenCol, func() {
				kb.StoreShared(b.smemU, uIdx, pk)
			})
		}
	}
	kb.If(kb.ULt(b.lid, b.c64), func() {
		ti := kb.IAdd(t0, b.lid)
		ok := kb.ULt(ti, b.T)
		kDec := kb.Select(ok, kb.Exp(kb.FSub(gEnd, kb.LoadShared(b.smemG, b.lid))), kb.CF0)
		kb.StoreShared(b.smemG, kb.IAdd(b.lid, b.c64), kDec)
	})
	kb.WorkgroupBarrier()
	for rStep := uint32(0); rStep < 64; rStep += 32 {
		ri := kb.IAdd(b.uRow0, kb.U32(rStep))
		smB := kb.IAdd(kb.IMul(ri, b.c18), b.uColU32)
		v4 := kb.ConstructVec4U32(
			kb.LoadShared(b.smemU, smB),
			kb.LoadShared(b.smemU, kb.IAdd(smB, kb.C1)),
			kb.LoadShared(b.smemU, kb.IAdd(smB, kb.C2)),
			kb.LoadShared(b.smemU, kb.IAdd(smB, kb.C3)),
		)
		kb.StoreVec4U32NT(b.uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(b.vBlkV4Off, b.uColV4))), v4)
	}

	kRowOffU32 := kb.Shl(b.subK, kb.C3)
	uColOffU32 := kb.Shl(b.subN, kb.C3)
	if b.forceF16 {
		b.emitUpdateStateF16(t0, decEnd, kRowOffU32, uColOffU32)
	} else {
		b.emitUpdateStateGeneric(t0, decEnd, kRowOffU32, uColOffU32)
	}
}

func gdnChunkStateSpec(name string, forceF16QKV bool) rdna4.KernelSpec {
	var b gdnChunkStateBuilder
	b.init(name, forceF16QKV)
	b.emitLoadStateAndCoords()
	kb := b.kb
	kb.ForU32(kb.C0, b.nChunks, kb.C1, func(c ir.Val) {
		b.emitChunkBody(c)
	})
	for ks := range uint32(4) {
		kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(b.subK, kb.C4), b.rmBase))
		for e := range uint32(8) {
			ki := kb.IAdd(kBase, kb.U32(e))
			kb.StoreF32(b.stateAddr, kb.IAdd(b.sBase, kb.IAdd(kb.Shl(ki, kb.C7), b.sColGlob)), kb.LoadLocal(b.regS[ks][e]))
		}
	}
	_ = b.c16
	return kb.Build()
}

// GDNChunkOutNormSpec executes Stage 3 + fused GDNOutNorm. Grid = (48, NChunks, 1), localX = 256.
func GDNChunkOutNormSpec() rdna4.KernelSpec {
	return gdnChunkOutNormSpec("GDNChunkOutNorm", false)
}

// GDNChunkOutNormF16Spec is the FP16-QKVOut + F32-Z + FP16-Out specialized Stage 3 kernel.
func GDNChunkOutNormF16Spec() rdna4.KernelSpec {
	return gdnChunkOutNormSpec("GDNChunkOutNormF16", true)
}

type gdnChunkOutNormBuilder struct {
	kb           *KB
	forceF16Path bool
	c15, c16     ir.Val
	c18, c34     ir.Val
	c48, c64     ir.Val
	c66, c128    ir.Val
	c256, c512   ir.Val
	c1280, c2560 ir.Val
	c3072, c6144 ir.Val
	cV4Zero      ir.Val

	smemQ, smemM ir.SharedArray
	smemB, smemG ir.SharedArray
	smemRed      ir.SharedArray
	smemNW       ir.SharedArray
	vZ           ir.LocalVar

	h, c, lid, lane ir.Val
	subID           ir.Val
	waveR, waveV    ir.Val
	qkvAddr, gAddr  ir.Val
	outF16Addr      ir.Val
	uAddr           ir.Val
	sHistAddr       ir.Val
	zOutAddr        ir.Val
	normWAddr       ir.Val
	T               ir.Val
	outIsF16        ir.Val
	qkvIsF16        ir.Val
	zIsF16          ir.Val

	t0, gIdx     ir.Val
	cfInvSqrt128 ir.Val
	cfInv128     ir.Val
	cfEps        ir.Val
	cfNeg1000    ir.Val
	rnLane       ir.Val
	rmBase       ir.Val
	isEvenCol    ir.Val
	isOddCol     ir.Val
	qHeadV4Off   ir.Val
	kHeadV4Off   ir.Val
	qHeadF16Off  ir.Val
	kHeadF16Off  ir.Val
	chunkV4Off   ir.Val
	sHistV4Off   ir.Val
	suRow        ir.Val
	suColV4      ir.Val
	suColU32     ir.Val
	qWaveRowBase ir.Val
	suSmBase     ir.Val
	vHalfU32     ir.Val
	vHalfD       ir.Val
}

func (b *gdnChunkOutNormBuilder) init(name string, forceF16Path bool) {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.forceF16Path = forceF16Path
	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c18 = kb.U32(18)
	b.c34 = kb.U32(34)
	b.c48 = kb.U32(48)
	b.c64 = kb.U32(64)
	b.c66 = kb.U32(66)
	b.c128 = kb.U32(128)
	b.c256 = kb.U32(256)
	b.c512 = kb.U32(512)
	b.c1280 = kb.U32(1280)
	b.c2560 = kb.U32(2560)
	b.c3072 = kb.U32(3072)
	b.c6144 = kb.U32(6144)
	b.cV4Zero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	b.smemQ = kb.DeclareSharedU32(64 * 66)
	b.smemM = kb.DeclareSharedU32(64 * 34)
	b.smemB = kb.DeclareSharedU32(64 * 18)
	b.smemG = kb.DeclareSharedF32(64)
	b.smemRed = kb.DeclareSharedF32(64 * 2)
	b.smemNW = kb.DeclareSharedF32(128)
	b.vZ = kb.DeclareLocal(ir.TF32, kb.CF0)

	b.h = kb.WGIdX()
	b.c = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.waveR = kb.Shr(b.subID, kb.C1)
	b.waveV = kb.BitAnd(b.subID, kb.C1)

	b.qkvAddr = kb.ArgU64(0)
	b.gAddr = kb.ArgU64(1)
	b.outF16Addr = kb.ArgU64(5)
	b.uAddr = kb.ArgU64(6)
	b.sHistAddr = kb.ArgU64(8)
	b.zOutAddr = kb.ArgU64(9)
	b.normWAddr = kb.ArgU64(10)
	b.T = kb.ArgU32(11)
	pad0 := kb.ArgU32(13)
	b.outIsF16 = kb.INe(kb.BitAnd(pad0, kb.C1), kb.C0)
	b.qkvIsF16 = kb.INe(kb.BitAnd(pad0, kb.C2), kb.C0)
	b.zIsF16 = kb.INe(kb.BitAnd(pad0, kb.C4), kb.C0)

	b.t0 = kb.Shl(b.c, kb.C6)
	b.gIdx = kb.BitAnd(b.h, b.c15)
	b.cfInvSqrt128 = kb.F32(float32(1.0 / math.Sqrt(128.0)))
	b.cfInv128 = kb.F32(1.0 / 128.0)
	b.cfEps = kb.F32(1e-6)
	b.cfNeg1000 = kb.F32(-1000.0)

	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.isEvenCol = kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	b.isOddCol = kb.INe(kb.BitAnd(b.lane, kb.C1), kb.C0)

	b.qHeadV4Off = kb.Shl(b.gIdx, kb.C5)
	b.kHeadV4Off = kb.IAdd(b.c512, b.qHeadV4Off)
	b.qHeadF16Off = kb.Shl(b.gIdx, kb.C4)
	b.kHeadF16Off = kb.IAdd(b.c256, b.qHeadF16Off)
	hcIdx := kb.IAdd(kb.IMul(b.c, b.c48), b.h)
	b.chunkV4Off = kb.Shl(hcIdx, kb.U32(10))
	b.sHistV4Off = kb.Shl(hcIdx, kb.U32(11))
}

func (b *gdnChunkOutNormBuilder) emitLoadGNWQ() {
	kb := b.kb
	kb.If(kb.ULt(b.lid, b.c64), func() {
		ti := kb.IAdd(b.t0, b.lid)
		tiSafe := kb.Select(kb.ULt(ti, b.T), ti, kb.ISub(b.T, kb.C1))
		kb.StoreShared(b.smemG, b.lid, kb.LoadF32(b.gAddr, kb.IAdd(kb.IMul(tiSafe, b.c48), b.h)))
	})
	kb.If(kb.ULt(b.lid, b.c128), func() {
		kb.StoreShared(b.smemNW, b.lid, kb.LoadF32(b.normWAddr, b.lid))
	})
	b.suRow = kb.Shr(b.lid, kb.C4)
	b.suColV4 = kb.BitAnd(b.lid, b.c15)
	b.suColU32 = kb.Shl(b.suColV4, kb.C2)
	qRow0 := kb.Shr(b.lid, kb.C5)
	qColU32 := kb.Shl(b.lane, kb.C1)
	loadQF16 := func() {
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(b.suRow, kb.U32(rStep))
			ti := kb.IAdd(b.t0, ri)
			ok := kb.ULt(ti, b.T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			qv := kb.Select(ok, kb.LoadVec4U32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c1280), kb.IAdd(b.qHeadF16Off, b.suColV4))), b.cV4Zero)
			smB := kb.IAdd(kb.IMul(ri, b.c66), b.suColU32)
			for wi := range uint32(4) {
				kb.StoreShared(b.smemQ, kb.IAdd(smB, kb.U32(wi)), kb.Extract(qv, wi))
			}
		}
	}
	if b.forceF16Path {
		loadQF16()
	} else {
		kb.IfElse(b.qkvIsF16, loadQF16, func() {
			for rStep := uint32(0); rStep < 64; rStep += 8 {
				ri := kb.IAdd(qRow0, kb.U32(rStep))
				ti := kb.IAdd(b.t0, ri)
				ok := kb.ULt(ti, b.T)
				tiSafe := kb.Select(ok, ti, kb.C0)
				qv := kb.LoadVec4F32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c2560), kb.IAdd(b.qHeadV4Off, b.lane)))
				smB := kb.IAdd(kb.IMul(ri, b.c66), qColU32)
				p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(qv, 0)), kb.ClampF16(kb.Extract(qv, 1))), kb.C0)
				p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(qv, 2)), kb.ClampF16(kb.Extract(qv, 3))), kb.C0)
				kb.StoreShared(b.smemQ, smB, p0)
				kb.StoreShared(b.smemQ, kb.IAdd(smB, kb.C1), p1)
			}
		})
	}
	kb.WorkgroupBarrier()
}

func (b *gdnChunkOutNormBuilder) emitMIntraStore(qkTiles [2]ir.Val) {
	kb := b.kb
	for nt := range uint32(2) {
		j := kb.IAdd(kb.Shl(b.waveV, kb.C5), kb.IAdd(kb.U32(nt*16), b.rnLane))
		gj := kb.LoadShared(b.smemG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := range uint32(8) {
			i := kb.IAdd(kb.Shl(b.waveR, kb.C4), kb.IAdd(b.rmBase, kb.U32(e)))
			gi := kb.LoadShared(b.smemG, i)
			keep := kb.UGe(i, j)
			diff := kb.Select(keep, kb.FSub(gi, gj), b.cfNeg1000)
			val := kb.Select(keep, kb.ClampF16(kb.FMul(kb.Exp(diff), kb.WMMAExtract(qkTiles[nt], e))), kb.CF0)
			val1 := kb.SubgroupShuffleXor(val, kb.C1)
			pk := kb.PackHalf2x16(val, val1)
			kb.If(b.isEvenCol, func() {
				kb.StoreShared(b.smemM, kb.IAdd(kb.IMul(i, b.c34), jPair), pk)
			})
		}
	}
}

func (b *gdnChunkOutNormBuilder) emitMIntraF16(kfRowBase, kfSmBase, kfOk ir.Val, wmmaKH func(uint32)) {
	kb := b.kb
	storeKV4 := func(kv ir.Val) {
		for wi := range uint32(4) {
			kb.StoreShared(b.smemB, kb.IAdd(kfSmBase, kb.U32(wi)), kb.Extract(kv, wi))
		}
	}
	storeKV4(kb.Select(kfOk, kb.LoadVec4U32(b.qkvAddr, kfRowBase), b.cV4Zero))
	kb.WorkgroupBarrier()
	for kh := range uint32(4) {
		var nextK ir.Val
		if kh+1 < 4 {
			nextK = kb.Select(kfOk, kb.LoadVec4U32(b.qkvAddr, kb.IAdd(kfRowBase, kb.U32((kh+1)*4))), b.cV4Zero)
		}
		wmmaKH(kh)
		kb.WorkgroupBarrier()
		if kh+1 < 4 {
			storeKV4(nextK)
			kb.WorkgroupBarrier()
		}
	}
}

type mIntraGenericArgs struct {
	kRow0, kColV4, kColU32    ir.Val
	kfRowBase, kfSmBase, kfOk ir.Val
	wmmaKH                    func(uint32)
}

func (b *gdnChunkOutNormBuilder) emitMIntraGeneric(a mIntraGenericArgs) {
	kb := b.kb
	for kh := range uint32(4) {
		kV4Off := kb.IAdd(b.kHeadV4Off, kb.U32(kh*8))
		kb.IfElse(b.qkvIsF16, func() {
			kv := kb.Select(a.kfOk, kb.LoadVec4U32(b.qkvAddr, kb.IAdd(a.kfRowBase, kb.U32(kh*4))), b.cV4Zero)
			for wi := range uint32(4) {
				kb.StoreShared(b.smemB, kb.IAdd(a.kfSmBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}, func() {
			for rStep := uint32(0); rStep < 64; rStep += 32 {
				ri := kb.IAdd(a.kRow0, kb.U32(rStep))
				ti := kb.IAdd(b.t0, ri)
				ok := kb.ULt(ti, b.T)
				tiSafe := kb.Select(ok, ti, kb.C0)
				kv := kb.LoadVec4F32(b.qkvAddr, kb.IAdd(kb.IMul(tiSafe, b.c2560), kb.IAdd(kV4Off, a.kColV4)))
				smB := kb.IAdd(kb.IMul(ri, b.c18), a.kColU32)
				p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 0)), kb.ClampF16(kb.Extract(kv, 1))), kb.C0)
				p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 2)), kb.ClampF16(kb.Extract(kv, 3))), kb.C0)
				kb.StoreShared(b.smemB, smB, p0)
				kb.StoreShared(b.smemB, kb.IAdd(smB, kb.C1), p1)
			}
		})
		kb.WorkgroupBarrier()
		a.wmmaKH(kh)
		kb.WorkgroupBarrier()
	}
}

func (b *gdnChunkOutNormBuilder) emitMIntra() {
	kb := b.kb
	kRow0 := kb.Shr(b.lid, kb.C3)
	kColV4 := kb.BitAnd(b.lid, kb.C7)
	kColU32 := kb.Shl(kColV4, kb.C1)
	kfRow := kb.Shr(b.lid, kb.C2)
	kfColV4 := kb.BitAnd(b.lid, kb.C3)
	kfColU32 := kb.Shl(kfColV4, kb.C2)
	kfSmBase := kb.IAdd(kb.IMul(kfRow, b.c18), kfColU32)
	kfTi := kb.IAdd(b.t0, kfRow)
	kfOk := kb.ULt(kfTi, b.T)
	kfRowBase := kb.IAdd(kb.IMul(kb.Select(kfOk, kfTi, kb.C0), b.c1280), kb.IAdd(b.kHeadF16Off, kfColV4))
	b.qWaveRowBase = kb.IMul(kb.Shl(b.waveR, kb.C4), b.c66)
	qk0 := kb.WMMAZero(ir.TMatC_F32)
	qk1 := kb.WMMAZero(ir.TMatC_F32)
	wmmaKH := func(kh uint32) {
		for ks := range uint32(2) {
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemQ, kb.IAdd(b.qWaveRowBase, kb.U32(kh*16+ks*8)), b.c66, ir.WMMARowMajor)
			mB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, kb.IAdd(kb.IMul(kb.Shl(b.waveV, kb.C5), b.c18), kb.U32(ks*8)), b.c18, ir.WMMAColMajor)
			mB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(b.waveV, kb.C5), b.c16), b.c18), kb.U32(ks*8)), b.c18, ir.WMMAColMajor)
			qk0 = kb.WMMAMulAdd(mA, mB0, qk0)
			qk1 = kb.WMMAMulAdd(mA, mB1, qk1)
		}
	}
	if b.forceF16Path {
		b.emitMIntraF16(kfRowBase, kfSmBase, kfOk, wmmaKH)
	} else {
		b.emitMIntraGeneric(mIntraGenericArgs{
			kRow0: kRow0, kColV4: kColV4, kColU32: kColU32,
			kfRowBase: kfRowBase, kfSmBase: kfSmBase, kfOk: kfOk,
			wmmaKH: wmmaKH,
		})
	}
	b.emitMIntraStore([2]ir.Val{qk0, qk1})
	kb.WorkgroupBarrier()
}

func (b *gdnChunkOutNormBuilder) emitOInterAndIntra() ([4][8]ir.Val, [4]ir.Val) {
	kb := b.kb
	b.suSmBase = kb.IAdd(kb.IMul(b.suRow, b.c66), b.suColU32)
	b.vHalfU32 = kb.Shl(b.waveV, kb.C5)
	b.vHalfD = kb.Shl(b.waveV, kb.C6)
	oi := [4]ir.Val{
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
	}
	storeStripB := func(v4 ir.Val) {
		for wi := range uint32(4) {
			kb.StoreShared(b.smemB, kb.IAdd(b.suSmBase, kb.U32(wi)), kb.Extract(v4, wi))
		}
	}
	storeStripB(kb.LoadVec4U32(b.sHistAddr, kb.IAdd(b.sHistV4Off, kb.IAdd(kb.Shl(b.suRow, kb.C4), b.suColV4))))
	kb.WorkgroupBarrier()
	for strip := range uint32(8) {
		var nextS ir.Val
		if strip+1 < 8 {
			kRowN := kb.IAdd(kb.U32((strip+1)*16), b.suRow)
			nextS = kb.LoadVec4U32(b.sHistAddr, kb.IAdd(b.sHistV4Off, kb.IAdd(kb.Shl(kRowN, kb.C4), b.suColV4)))
		}
		mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemQ, kb.IAdd(b.qWaveRowBase, kb.U32(strip*8)), b.c66, ir.WMMARowMajor)
		for nt := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, kb.IAdd(b.vHalfU32, kb.U32(nt*8)), b.c66, ir.WMMARowMajor)
			oi[nt] = kb.WMMAMulAdd(mA, mB, oi[nt])
		}
		kb.WorkgroupBarrier()
		if strip+1 < 8 {
			storeStripB(nextS)
			kb.WorkgroupBarrier()
		}
	}
	uPref0 := kb.LoadVec4U32(b.uAddr, kb.IAdd(b.chunkV4Off, kb.IAdd(kb.Shl(b.suRow, kb.C4), b.suColV4)))
	var expG [8]ir.Val
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(b.waveR, kb.C4), kb.IAdd(b.rmBase, kb.U32(e)))
		expG[e] = kb.Exp(kb.LoadShared(b.smemG, ri))
	}
	var oReg [4][8]ir.Val
	for nt := range uint32(4) {
		for e := range uint32(8) {
			oReg[nt][e] = kb.FMul(kb.WMMAExtract(oi[nt], e), expG[e])
		}
	}
	oa := [4]ir.Val{
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
	}
	mWaveRowBase := kb.IMul(kb.Shl(b.waveR, kb.C4), b.c34)
	storeStripB(uPref0)
	kb.WorkgroupBarrier()
	for strip := range uint32(4) {
		var nextU ir.Val
		if strip+1 < 4 {
			uRowN := kb.IAdd(kb.U32((strip+1)*16), b.suRow)
			nextU = kb.LoadVec4U32(b.uAddr, kb.IAdd(b.chunkV4Off, kb.IAdd(kb.Shl(uRowN, kb.C4), b.suColV4)))
		}
		mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemM, kb.IAdd(mWaveRowBase, kb.U32(strip*8)), b.c34, ir.WMMARowMajor)
		for nt := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemB, kb.IAdd(b.vHalfU32, kb.U32(nt*8)), b.c66, ir.WMMARowMajor)
			oa[nt] = kb.WMMAMulAdd(mA, mB, oa[nt])
		}
		if strip+1 < 4 {
			kb.WorkgroupBarrier()
			storeStripB(nextU)
			kb.WorkgroupBarrier()
		}
	}
	return oReg, oa
}

func (b *gdnChunkOutNormBuilder) emitNormAndStore(oReg [4][8]ir.Val, oa [4]ir.Val) {
	kb := b.kb
	isRowLeader := kb.IEq(b.rnLane, kb.C0)
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(b.waveR, kb.C4), kb.IAdd(b.rmBase, kb.U32(e)))
		sq4 := kb.CF0
		for nt := range uint32(4) {
			v := kb.FMul(kb.FAdd(oReg[nt][e], kb.WMMAExtract(oa[nt], e)), b.cfInvSqrt128)
			oReg[nt][e] = v
			sq4 = kb.FMA(v, v, sq4)
		}
		for _, off := range []uint32{8, 4, 2, 1} {
			sq4 = kb.FAdd(sq4, kb.SubgroupShuffleXor(sq4, kb.U32(off)))
		}
		kb.If(isRowLeader, func() {
			kb.StoreShared(b.smemRed, kb.IAdd(kb.Shl(ri, kb.C1), b.waveV), sq4)
		})
	}
	kb.WorkgroupBarrier()

	hOff128 := kb.Shl(b.h, kb.C7)
	hOff64 := kb.Shl(b.h, kb.C6)
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(b.waveR, kb.C4), kb.IAdd(b.rmBase, kb.U32(e)))
		ti := kb.IAdd(b.t0, ri)
		tOk := kb.ULt(ti, b.T)
		redBase := kb.Shl(ri, kb.C1)
		totSq := kb.FAdd(kb.LoadShared(b.smemRed, redBase), kb.LoadShared(b.smemRed, kb.IAdd(redBase, kb.C1)))
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, b.cfInv128), b.cfEps)))
		zRowBase := kb.IAdd(kb.IMul(kb.Select(tOk, ti, kb.C0), b.c6144), hOff128)
		f16RowBase := kb.IAdd(kb.IMul(kb.Select(tOk, ti, kb.C0), b.c3072), hOff64)
		for nt := range uint32(4) {
			b.emitNormStoreElem(oReg[nt][e], invRMS, zRowBase, f16RowBase, tOk, nt)
		}
	}
}

func (b *gdnChunkOutNormBuilder) emitNormStoreElem(val, invRMS, zRowBase, f16RowBase, tOk ir.Val, nt uint32) {
	kb := b.kb
	d := kb.IAdd(b.vHalfD, kb.IAdd(kb.U32(nt*16), b.rnLane))
	zIdx := kb.IAdd(zRowBase, d)
	var zf ir.Val
	if b.forceF16Path {
		zf = kb.LoadF32(b.zOutAddr, zIdx)
	} else {
		kb.IfElse(b.zIsF16, func() {
			pkZ := kb.LoadU32(b.zOutAddr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)))
			kb.StoreLocal(b.vZ, kb.Select(b.isOddCol, kb.UnpackFP16High(pkZ), kb.UnpackFP16Low(pkZ)))
		}, func() {
			kb.StoreLocal(b.vZ, kb.LoadF32(b.zOutAddr, zIdx))
		})
		zf = kb.LoadLocal(b.vZ)
	}
	nw := kb.LoadShared(b.smemNW, d)
	outVal := kb.FMul(kb.FMul(kb.FMul(val, invRMS), nw), kb.Sigmoid(zf))
	if b.forceF16Path {
		outVal1 := kb.SubgroupShuffleXor(outVal, kb.C1)
		pk := kb.PackHalf2x16(outVal, outVal1)
		kb.If(kb.LogAnd(tOk, b.isEvenCol), func() {
			kb.StoreU32(b.outF16Addr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
		})
	} else {
		kb.IfElse(b.outIsF16, func() {
			outVal1 := kb.SubgroupShuffleXor(outVal, kb.C1)
			pk := kb.PackHalf2x16(outVal, outVal1)
			kb.If(kb.LogAnd(tOk, b.isEvenCol), func() {
				kb.StoreU32(b.outF16Addr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
			})
		}, func() {
			kb.If(tOk, func() {
				kb.StoreF32(b.zOutAddr, zIdx, outVal)
			})
		})
	}
}

func gdnChunkOutNormSpec(name string, forceF16Path bool) rdna4.KernelSpec {
	var b gdnChunkOutNormBuilder
	b.init(name, forceF16Path)
	b.emitLoadGNWQ()
	b.emitMIntra()
	oReg, oa := b.emitOInterAndIntra()
	b.emitNormAndStore(oReg, oa)
	return b.kb.Build()
}

// PrefillGDNConvL2Spec fuses causal depthwise Conv1D (k=4) + SiLU + Q/K L2Norm (16 tokens/WG).
// Grid = (80, ceil(T/16), 1), localX = 128. Uses PrefillGDNConvPushConst.
func PrefillGDNConvL2Spec() rdna4.KernelSpec {
	kb := NewKB("PrefillGDNConvL2", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})
	smemRed := kb.DeclareSharedF32(8)

	vT0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vT1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vT2 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vCur := kb.DeclareLocal(ir.TF32, kb.CF0)

	wgX := kb.WGIdX()
	tBase := kb.Shl(kb.WGIdY(), kb.C4)
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wgX, kb.C7), lid)
	chPair := kb.Shr(ch, kb.C1)
	isEvenCh := kb.IEq(kb.BitAnd(ch, kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	T := kb.ArgU32(4)
	pad := kb.ArgU32(5)
	inIsF16 := kb.INe(kb.BitAnd(pad, kb.C1), kb.C0)
	outIsF16 := kb.INe(kb.BitAnd(pad, kb.C2), kb.C0)

	c5120 := kb.U32(5120)
	c10240 := kb.U32(10240)
	cfEps := kb.F32(1e-6)

	kb.If(kb.ULt(tBase, T), func() {
		inAddr := kb.ArgU64(0)
		outAddr := kb.ArgU64(1)
		histAddr := kb.ArgU64(2)
		wAddr := kb.ArgU64(3)

		loadIn := func(tok ir.Val, dstVar ir.LocalVar) {
			kb.IfElse(inIsF16, func() {
				pk := kb.LoadU32(inAddr, kb.IAdd(kb.IMul(tok, c5120), chPair))
				kb.StoreLocal(dstVar, kb.Select(isOddCh, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk)))
			}, func() {
				kb.StoreLocal(dstVar, kb.LoadF32(inAddr, kb.IAdd(kb.IMul(tok, c10240), ch)))
			})
		}
		storeOut := func(tok, val ir.Val) {
			kb.IfElse(outIsF16, func() {
				v1 := kb.SubgroupShuffleXor(val, kb.C1)
				pk := kb.PackHalf2x16(val, v1)
				kb.If(isEvenCh, func() {
					kb.StoreU32(outAddr, kb.IAdd(kb.IMul(tok, c5120), chPair), pk)
				})
			}, func() {
				kb.StoreF32(outAddr, kb.IAdd(kb.IMul(tok, c10240), ch), val)
			})
		}

		wv := kb.LoadVec4F32(wAddr, ch)
		w0 := kb.Extract(wv, 0)
		w1 := kb.Extract(wv, 1)
		w2 := kb.Extract(wv, 2)
		w3 := kb.Extract(wv, 3)

		kb.IfElse(kb.IEq(tBase, kb.C0), func() {
			kb.StoreLocal(vT0, kb.LoadF32(histAddr, ch))
			kb.StoreLocal(vT1, kb.LoadF32(histAddr, kb.IAdd(c10240, ch)))
			kb.StoreLocal(vT2, kb.LoadF32(histAddr, kb.IAdd(kb.U32(20480), ch)))
		}, func() {
			b0 := kb.ISub(tBase, kb.C3)
			loadIn(b0, vT0)
			loadIn(kb.IAdd(b0, kb.C1), vT1)
			loadIn(kb.IAdd(b0, kb.C2), vT2)
		})

		rem := kb.ISub(T, tBase)
		nTok := kb.Select(kb.ULt(rem, kb.C16), rem, kb.C16)
		needL2 := kb.ULt(wgX, kb.C32)

		kb.ForU32(kb.C0, nTok, kb.C1, func(dt ir.Val) {
			t := kb.IAdd(tBase, dt)
			t0 := kb.LoadLocal(vT0)
			t1 := kb.LoadLocal(vT1)
			t2 := kb.LoadLocal(vT2)
			loadIn(t, vCur)
			t3 := kb.LoadLocal(vCur)
			kb.StoreLocal(vT0, t1)
			kb.StoreLocal(vT1, t2)
			kb.StoreLocal(vT2, t3)

			acc := kb.FMA(w3, t3, kb.FMA(w2, t2, kb.FMA(w1, t1, kb.FMul(w0, t0))))
			val := kb.SiLU(acc)
			kb.IfElse(needL2, func() {
				subSq := kb.SubgroupFAdd(kb.FMul(val, val))
				redOff := kb.Shl(kb.BitAnd(dt, kb.C1), kb.C2)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, kb.IAdd(redOff, subID), subSq) })
				kb.WorkgroupBarrier()
				totSq := kb.FAdd(
					kb.FAdd(kb.LoadShared(smemRed, redOff), kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C1))),
					kb.FAdd(kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C2)), kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C3))),
				)
				invL2 := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(totSq, cfEps)))
				storeOut(t, kb.FMul(val, invL2))
			}, func() {
				storeOut(t, val)
			})
		})
	})
	return kb.Build()
}

// PrefillGDNConvL2F16Spec is the FP16-in/FP16-out 64-tok/WG Conv1D+SiLU+L2Norm kernel.
// Grid = (80, ceil(T/64), 1), localX = 128. Uses PrefillGDNConvPushConst.
func PrefillGDNConvL2F16Spec() rdna4.KernelSpec {
	return BuildPrefillGDNConvL2F16RawSpec()
}

// GDNChunkOutNormS8Spec fuses 2 adjacent V-heads of Stage 3 GDNChunkOutNormF16 + QuantizePerBlock256FP16ToS8.
// Grid = (24, NChunks, 1), localX = 256. Uses GDNChunkPushConst (WAddr=OutS8, BetaAddr=OutSc).
func GDNChunkOutNormS8Spec() rdna4.KernelSpec {
	return BuildGDNChunkOutNormS8RawSpec()
}
