package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

type gemmFP16TileCtx struct {
	b                   *ir.Builder
	smemA, smemB        ir.SharedArray
	xAddr, wAddr, yAddr ir.Val
	M, N, K, gScale     ir.Val
	flags               ir.Val
	tileMBase           ir.Val
	tileNBase           ir.Val
	subMInWG            ir.Val
	subNInWG            ir.Val
	lid, lane           ir.Val
	vC                  [8]ir.LocalVar
}

func newGemmFP16TileCtx(b *ir.Builder) gemmFP16TileCtx {
	smemA := b.DeclareShared(ir.TU32, 128*20)
	smemB := b.DeclareShared(ir.TU32, 128*20)
	xAddr := b.ArgU64(0)
	wAddr := b.ArgU64(8)
	yAddr := b.ArgU64(16)
	M := b.ArgU32(40)
	N := b.ArgU32(44)
	K := b.ArgU32(48)
	gScale := b.ArgF32(52)
	flags := b.ArgU32(56)
	tileMBase, tileNBase, subMInWG, subNInWG, lid, lane := gemmFP16SwizzleCoords(b, M, N)
	var vC [8]ir.LocalVar
	for i := range 8 {
		vC[i] = b.DeclareLocal(ir.TMatC_F32, b.WMMAZero(ir.TMatC_F32))
	}
	return gemmFP16TileCtx{
		b: b, smemA: smemA, smemB: smemB,
		xAddr: xAddr, wAddr: wAddr, yAddr: yAddr,
		M: M, N: N, K: K, gScale: gScale, flags: flags,
		tileMBase: tileMBase, tileNBase: tileNBase,
		subMInWG: subMInWG, subNInWG: subNInWG,
		lid: lid, lane: lane, vC: vC,
	}
}

func gemmFP16SwizzleCoords(b *ir.Builder, M, N ir.Val) (ir.Val, ir.Val, ir.Val, ir.Val, ir.Val, ir.Val) {
	gridN := b.Shr(b.IAdd(N, b.ConstU32(127)), b.ConstU32(7))
	gridM := b.Shr(b.IAdd(M, b.ConstU32(127)), b.ConstU32(7))
	pid := b.IAdd(b.IMul(b.WGIdY(), gridN), b.WGIdX())
	numInGrp := b.Shl(gridN, b.ConstU32(3))
	grpID := b.UDiv(pid, numInGrp)
	firstM := b.Shl(grpID, b.ConstU32(3))
	remM := b.ISub(gridM, firstM)
	grpSizeM := b.Select(b.ULt(remM, b.ConstU32(8)), remM, b.ConstU32(8))
	inGrp := b.ISub(pid, b.IMul(grpID, numInGrp))
	wgM := b.IAdd(firstM, b.UMod(inGrp, grpSizeM))
	wgN := b.UDiv(inGrp, grpSizeM)
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	subM := b.Shr(subID, b.ConstU32(2))
	subN := b.BitAnd(subID, b.ConstU32(3))
	subMInWG := b.Shl(subM, b.ConstU32(6))
	subNInWG := b.Shl(subN, b.ConstU32(5))
	return b.Shl(wgM, b.ConstU32(7)), b.Shl(wgN, b.ConstU32(7)),
		subMInWG, subNInWG, lid, lane
}

func (c *gemmFP16TileCtx) emitWMMAStep(s40 ir.Val) {
	b := c.b
	for ks := range uint32(2) {
		kElemOff := b.ConstU32(ks * 16)
		var mB [2]ir.Val
		for hn := range uint32(2) {
			bRow := b.IAdd(c.subNInWG, b.ConstU32(hn*16))
			mB[hn] = b.WMMALoadShared(ir.TMatB_F16, c.smemB, b.IAdd(b.IMul(bRow, s40), kElemOff), s40, ir.WMMAColMajor)
		}
		for hm := range uint32(4) {
			aRow := b.IAdd(c.subMInWG, b.ConstU32(hm*16))
			mA := b.WMMALoadShared(ir.TMatA_F16, c.smemA, b.IAdd(b.IMul(aRow, s40), kElemOff), s40, ir.WMMARowMajor)
			for hn := range uint32(2) {
				ci := hm*2 + hn
				b.StoreLocal(c.vC[ci], b.WMMAMulAdd(mA, mB[hn], b.LoadLocal(c.vC[ci])))
			}
		}
	}
}

func (c *gemmFP16TileCtx) emitEpilogue(y2Addr ir.Val, withF16XFlags bool) {
	b := c.b
	rnLane := b.BitAnd(c.lane, b.ConstU32(15))
	rmBase := b.Shl(b.Shr(c.lane, b.ConstU32(4)), b.ConstU32(3))
	isAccum := b.INe(b.BitAnd(c.flags, b.ConstU32(1)), b.ConstU32(0))
	isSiLU := b.INe(b.BitAnd(c.flags, b.ConstU32(2)), b.ConstU32(0))
	isOutF16 := b.INe(b.BitAnd(c.flags, b.ConstU32(4)), b.ConstU32(0))
	var hasRowSc, isSplit48, c48 ir.Val
	if withF16XFlags {
		hasRowSc = b.INe(b.BitAnd(c.flags, b.ConstU32(16)), b.ConstU32(0))
		isSplit48 = b.INe(b.BitAnd(c.flags, b.ConstU32(32)), b.ConstU32(0))
		c48 = b.ConstU32(48)
	}
	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			gCol := b.IAdd(c.tileNBase, b.IAdd(c.subNInWG, b.IAdd(b.ConstU32(hn*16), rnLane)))
			mat := b.LoadLocal(c.vC[ci])
			epi := gemmFP16ColArgs{
				mat: mat, hm: hm, gCol: gCol, rmBase: rmBase,
				isAccum: isAccum, isSiLU: isSiLU, isOutF16: isOutF16,
				withF16X: withF16XFlags, y2Addr: y2Addr,
				hasRowSc: hasRowSc, isSplit48: isSplit48, c48: c48,
			}
			b.If(b.ULt(gCol, c.N), func() {
				c.emitEpilogueCol(epi)
			})
		}
	}
}

type gemmFP16ColArgs struct {
	mat       ir.Val
	hm        uint32
	gCol      ir.Val
	rmBase    ir.Val
	isAccum   ir.Val
	isSiLU    ir.Val
	isOutF16  ir.Val
	withF16X  bool
	y2Addr    ir.Val
	hasRowSc  ir.Val
	isSplit48 ir.Val
	c48       ir.Val
}

func (c *gemmFP16TileCtx) emitEpilogueCol(a gemmFP16ColArgs) {
	b := c.b
	var isHi48, nHi ir.Val
	if a.withF16X {
		isHi48 = b.UGe(a.gCol, a.c48)
		nHi = b.ISub(a.gCol, a.c48)
	}
	for e := range uint32(8) {
		gRow := b.IAdd(c.tileMBase, b.IAdd(c.subMInWG, b.IAdd(b.ConstU32(a.hm*16+e), a.rmBase)))
		b.If(b.ULt(gRow, c.M), func() {
			val := b.FMul(b.WMMAExtract(a.mat, e), c.gScale)
			val = b.Select(a.isSiLU, b.SiLU(b.FMul(val, b.ConstF32(0.25))), val)
			if !a.withF16X {
				yIdx := b.IAdd(b.IMul(gRow, c.N), a.gCol)
				c.storeYStd(yIdx, val, a.isOutF16, a.isAccum)
				return
			}
			b.IfElse(a.isSplit48, func() {
				b.IfElse(isHi48, func() {
					b.StoreF32(a.y2Addr, b.IAdd(b.IMul(gRow, a.c48), nHi), val)
				}, func() {
					b.StoreF32(c.yAddr, b.IAdd(b.IMul(gRow, a.c48), a.gCol), val)
				})
			}, func() {
				yIdx := b.IAdd(b.IMul(gRow, c.N), a.gCol)
				b.IfElse(a.isOutF16, func() {
					b.StoreU16(c.yAddr, yIdx, b.PackHalf2x16(val, b.ConstF32(0)))
				}, func() {
					b.IfElse(a.hasRowSc, func() {
						b.StoreF32(c.yAddr, yIdx, b.FMul(val, b.LoadF32(a.y2Addr, gRow)), ir.MemNT)
					}, func() {
						b.IfElse(a.isAccum, func() {
							b.StoreF32(c.yAddr, yIdx, b.FAdd(b.LoadF32(c.yAddr, yIdx), val))
						}, func() {
							b.StoreF32(c.yAddr, yIdx, val, ir.MemNT)
						})
					})
				})
			})
		})
	}
}

func (c *gemmFP16TileCtx) storeYStd(yIdx, val, isOutF16, isAccum ir.Val) {
	b := c.b
	b.IfElse(isOutF16, func() {
		b.StoreU16(c.yAddr, yIdx, b.PackHalf2x16(val, b.ConstF32(0)))
	}, func() {
		b.IfElse(isAccum, func() {
			b.StoreF32(c.yAddr, yIdx, b.FAdd(b.LoadF32(c.yAddr, yIdx), val))
		}, func() {
			b.StoreF32(c.yAddr, yIdx, val, ir.MemNT)
		})
	})
}

// GemmFP16Coop128x128Spec (F32 X x FP16/F32 W -> F32 Y, 128x128x32 WMMA FP16).
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256.
func GemmFP16Coop128x128Spec(wIsF32 bool) rdna4.KernelSpec {
	name := "GemmFP16_128x128"
	if wIsF32 {
		name = "GemmFP16_128x128_F32W"
	}
	b := ir.NewBuilder(name, 256, 64)
	c := newGemmFP16TileCtx(b)
	ldColPair := b.BitAnd(c.lid, b.ConstU32(15))
	ldRowBase := b.Shr(c.lid, b.ConstU32(4))
	lo := b.ConstF32(-65000.0)
	hi := b.ConstF32(65000.0)
	s40 := b.ConstU32(40)

	b.ForU32(b.ConstU32(0), c.K, b.ConstU32(32), func(kBase ir.Val) {
		kCol0 := b.IAdd(kBase, b.Shl(ldColPair, b.ConstU32(1)))
		kInBounds := b.ULt(kCol0, c.K)
		for ri := range uint32(8) {
			lr := b.IAdd(ldRowBase, b.ConstU32(ri*16))
			smIdx := b.IAdd(b.IMul(lr, b.ConstU32(20)), ldColPair)
			mg := b.IAdd(c.tileMBase, lr)
			xPack := b.DeclareLocal(ir.TU32, b.ConstU32(0))
			b.If(b.LogAnd(b.ULt(mg, c.M), kInBounds), func() {
				idx0 := b.IAdd(b.IMul(mg, c.K), kCol0)
				f0 := b.FClamp(b.LoadF32(c.xAddr, idx0), lo, hi)
				f1 := b.FClamp(b.LoadF32(c.xAddr, b.IAdd(idx0, b.ConstU32(1))), lo, hi)
				b.StoreLocal(xPack, b.PackHalf2x16(f0, f1))
			})
			b.StoreShared(c.smemA, smIdx, b.LoadLocal(xPack))
			ng := b.IAdd(c.tileNBase, lr)
			wPack := b.DeclareLocal(ir.TU32, b.ConstU32(0))
			b.If(b.LogAnd(b.ULt(ng, c.N), kInBounds), func() {
				if wIsF32 {
					idx0 := b.IAdd(b.IMul(ng, c.K), kCol0)
					f0 := b.FClamp(b.LoadF32(c.wAddr, idx0), lo, hi)
					f1 := b.FClamp(b.LoadF32(c.wAddr, b.IAdd(idx0, b.ConstU32(1))), lo, hi)
					b.StoreLocal(wPack, b.PackHalf2x16(f0, f1))
				} else {
					pairIdx := b.IAdd(b.IMul(ng, b.Shr(c.K, b.ConstU32(1))), b.Shr(kCol0, b.ConstU32(1)))
					b.StoreLocal(wPack, b.LoadU32(c.wAddr, pairIdx))
				}
			})
			b.StoreShared(c.smemB, smIdx, b.LoadLocal(wPack))
		}
		b.WorkgroupBarrier()
		c.emitWMMAStep(s40)
		b.WorkgroupBarrier()
	})
	c.emitEpilogue(0, false)
	return mustCompile(b)
}

// GemmFP16F16XF32OutSpec (FP16 X x FP16 W -> F32 Y, PrefillGemmF16XPushConst).
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256.
func GemmFP16F16XF32OutSpec() rdna4.KernelSpec {
	return BuildGemmFP16F16X128x128RawSpec()
}

func gemmFP16F16XF32OutIRSpec() rdna4.KernelSpec {
	b := ir.NewBuilder("GemmFP16_F16X_128x128", 256, 64)
	smemA := b.DeclareShared(ir.TU32, 128*20)
	smemB := b.DeclareShared(ir.TU32, 128*20)
	xAddr := b.ArgU64(0)
	wAddr := b.ArgU64(8)
	yAddr := b.ArgU64(16)
	y2Addr := b.ArgU64(24)
	M := b.ArgU32(32)
	N := b.ArgU32(36)
	K := b.ArgU32(40)
	gScale := b.ArgF32(44)
	flags := b.ArgU32(48)
	tileMBase, tileNBase, subMInWG, subNInWG, lid, lane := gemmFP16SwizzleCoords(b, M, N)
	var vC [8]ir.LocalVar
	for i := range 8 {
		vC[i] = b.DeclareLocal(ir.TMatC_F32, b.WMMAZero(ir.TMatC_F32))
	}
	c := gemmFP16TileCtx{
		b: b, smemA: smemA, smemB: smemB,
		xAddr: xAddr, wAddr: wAddr, yAddr: yAddr,
		M: M, N: N, K: K, gScale: gScale, flags: flags,
		tileMBase: tileMBase, tileNBase: tileNBase,
		subMInWG: subMInWG, subNInWG: subNInWG,
		lid: lid, lane: lane, vC: vC,
	}
	ldRow0 := b.Shr(lid, b.ConstU32(2))
	ldColV4 := b.BitAnd(lid, b.ConstU32(3))
	ldColU32 := b.Shl(ldColV4, b.ConstU32(2))
	kV8 := b.Shr(K, b.ConstU32(3))
	s40 := b.ConstU32(40)
	storeV4 := func(arr ir.SharedArray, u32Off, v4 ir.Val) {
		for wi := range uint32(4) {
			b.StoreShared(arr, b.IAdd(u32Off, b.ConstU32(wi)), b.Extract(v4, wi))
		}
	}
	b.ForU32(b.ConstU32(0), K, b.ConstU32(32), func(kBase ir.Val) {
		kOffV8 := b.IAdd(b.Shr(kBase, b.ConstU32(3)), ldColV4)
		for r := range uint32(2) {
			lr := ldRow0
			if r == 1 {
				lr = b.IAdd(ldRow0, b.ConstU32(64))
			}
			smOff := b.IAdd(b.IMul(lr, b.ConstU32(20)), ldColU32)
			mg := b.IAdd(tileMBase, lr)
			ng := b.IAdd(tileNBase, lr)
			xv := b.DeclareLocal(ir.TVec4U32, b.ConstructVec4U32(b.ConstU32(0), b.ConstU32(0), b.ConstU32(0), b.ConstU32(0)))
			wv := b.DeclareLocal(ir.TVec4U32, b.ConstructVec4U32(b.ConstU32(0), b.ConstU32(0), b.ConstU32(0), b.ConstU32(0)))
			b.If(b.ULt(mg, M), func() { b.StoreLocal(xv, b.LoadVec4U32(xAddr, b.IAdd(b.IMul(mg, kV8), kOffV8))) })
			b.If(b.ULt(ng, N), func() { b.StoreLocal(wv, b.LoadVec4U32(wAddr, b.IAdd(b.IMul(ng, kV8), kOffV8))) })
			storeV4(smemA, smOff, b.LoadLocal(xv))
			storeV4(smemB, smOff, b.LoadLocal(wv))
		}
		b.WorkgroupBarrier()
		c.emitWMMAStep(s40)
		b.WorkgroupBarrier()
	})
	c.emitEpilogue(y2Addr, true)
	return mustCompile(b)
}
