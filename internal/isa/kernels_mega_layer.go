package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MegaLayerPushConst is the 24-byte kernarg block for Resident Megakernel dispatches.
type MegaLayerPushConst struct {
	DescAddr uint64 // off 0
	BarAddr  uint64 // off 8
	NumWGs   uint32 // off 16
	Flags    uint32 // off 20
}

// Bit flags in MegaGDNDesc.LayerFlags / MegaQSAHCDesc.LayerFlags / MegaLayerPushConst.Flags.
const (
	MegaFlagHasPrev    uint32 = 1 << 0
	MegaFlagCopyR      uint32 = 1 << 1
	MegaFlagCommitMode uint32 = 1 << 2
	MegaFlagAddCPUMiss uint32 = 1 << 3
	MegaFlagWriteHostX uint32 = 1 << 4
	MegaFlagWithInj    uint32 = 1 << 5
)

// MegaGDNDesc is the 368-byte (46 x u64) GPU-resident descriptor for GDN layers.
type MegaGDNDesc struct {
	RAddr            uint64
	RHostAddr        uint64
	XNAddr           uint64
	LoAddr           uint64
	XAddr            uint64
	XHostAddr        uint64
	PrevOutAddr      uint64
	PrevInjAddr      uint64
	CPUMissAddr      uint64
	QKVInAddr        uint64
	QKVOutAddr       uint64
	ZAddr            uint64
	AlphaAddr        uint64
	BetaAddr         uint64
	GDNOutAddr       uint64
	RouterAddr       uint64
	ShGateDotAddr    uint64
	ShHidAddr        uint64
	ESPFlagAddr      uint64
	HCAttnNorm       uint64
	HCAttnDown       uint64
	HCAttnUp         uint64
	HCAttnInj        uint64
	AttnQKV          uint64
	AttnGate         uint64
	SSMAlpha         uint64
	SSMBeta          uint64
	SSMConv1D        uint64
	SSMDtBias        uint64
	SSMA             uint64
	SSMNorm          uint64
	SSMOut           uint64
	GDNHistAddr      uint64
	GDNStateAddr     uint64
	GDNWorkStateAddr uint64
	GDNLogAddr       uint64
	HCFFNNorm        uint64
	HCFFNDown        uint64
	HCFFNUp          uint64
	HCFFNInj         uint64
	FFNGateInp       uint64
	FFNGateInpShexp  uint64
	FFNGateShexp     uint64
	FFNUpShexp       uint64
	ESPDirAddr       uint64
	ESPScaleBits     uint32
	LayerFlags       uint32
}

// MegaQSAHCDesc is the 176-byte (22 x u64) descriptor for MegaQSAHCSpec.
type MegaQSAHCDesc struct {
	RAddr           uint64
	XNAddr          uint64
	LoAddr          uint64
	XAddr           uint64
	XHostAddr       uint64
	PrevOutAddr     uint64
	PrevInjAddr     uint64
	CPUMissAddr     uint64
	ESPFlagAddr     uint64
	ESPDirAddr      uint64
	HCNorm          uint64
	HCDown          uint64
	HCUp            uint64
	HCInj           uint64
	RouterAddr      uint64
	ShGateDotAddr   uint64
	ShHidAddr       uint64
	FFNGateInp      uint64
	FFNGateInpShexp uint64
	FFNGateShexp    uint64
	FFNUpShexp      uint64
	ESPScaleBits    uint32
	LayerFlags      uint32
}

// GlobalBarrierState manages a lock-free sense-reversing device-wide barrier across NumWGs resident workgroups.
// barBuf[0]: arrival counter; barBuf[1]: monotonically increasing generation counter.
type GlobalBarrierState struct {
	KB        *KB
	BarAddr   ir.Val
	NumWGs    ir.Val
	LIdx      ir.Val
	GenShared ir.SharedArray
}

func DeclareGlobalBarrier(kb *KB) *GlobalBarrierState {
	return &GlobalBarrierState{
		KB:        kb,
		GenShared: kb.DeclareSharedU32(1),
	}
}

func (g *GlobalBarrierState) Init(barAddr, numWGs, lIdx ir.Val) {
	kb := g.KB
	g.BarAddr = barAddr
	g.NumWGs = numWGs
	g.LIdx = lIdx
	kb.If(kb.IEq(lIdx, kb.C0), func() {
		initGen := kb.LoadU32(barAddr, kb.C1, ir.MemDeviceScope)
		kb.StoreShared(g.GenShared, kb.C0, initGen)
	})
	kb.WorkgroupBarrier()
}

func (g *GlobalBarrierState) Sync() {
	kb := g.KB
	kb.MemoryBarrier()
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(g.LIdx, kb.C0), func() {
		curGen := kb.LoadShared(g.GenShared, kb.C0)
		nextGen := kb.IAdd(curGen, kb.C1)
		kb.StoreShared(g.GenShared, kb.C0, nextGen)

		old := kb.AtomicAddGlobalU32(g.BarAddr, kb.C0, kb.C1, ir.MemDeviceScope)
		lastIdx := kb.ISub(g.NumWGs, kb.C1)

		kb.IfElse(kb.IEq(old, lastIdx), func() {
			_ = kb.AtomicExchangeGlobalU32(g.BarAddr, kb.C0, kb.C0, ir.MemDeviceScope)
			_ = kb.AtomicExchangeGlobalU32(g.BarAddr, kb.C1, nextGen, ir.MemDeviceScope)
		}, func() {
			kb.While(func() ir.Val {
				seen := kb.LoadU32(g.BarAddr, kb.C1, ir.MemDeviceScope)
				return kb.INe(seen, nextGen)
			}, func() {
				kb.ForU32(kb.C0, kb.C16, kb.C1, func(_ ir.Val) {})
			})
		})
	})

	kb.WorkgroupBarrier()
	kb.MemoryBarrier()
}

type megaThreadCtx struct {
	kb      *KB
	batchT  int
	wg      ir.Val
	lid     ir.Val
	subID   ir.Val
	lane    ir.Val
	smemF32 ir.SharedArray
	smemV4  ir.SharedArray
}

type megaHCWriteNormArgs struct {
	rAddr, xnAddr, nwAddr    ir.Val
	prevOutAddr, prevInjAddr ir.Val
	espDirAddr, espFlagAddr  ir.Val
	espScale, hasPrev        ir.Val
}

func emitMegaHCWriteNorm(ctx megaThreadCtx, a megaHCWriteNormArgs) {
	kb := ctx.kb
	cStreams := kb.U32(uint32(4 * ctx.batchT))
	kb.If(kb.ULt(ctx.wg, cStreams), func() {
		tok := kb.Shr(ctx.wg, kb.C2)
		c := kb.BitAnd(ctx.wg, kb.C3)

		cD := kb.U32(2560)
		c128 := kb.U32(128)
		cHCD := kb.U32(10240)
		cf2 := kb.F32(2.0)
		cfD := kb.F32(2560.0)
		cfEps := kb.F32(1e-6)

		nwOff := kb.IMul(c, cD)
		tokROff := kb.IAdd(kb.IMul(tok, cHCD), nwOff)
		tokPOff := kb.IMul(tok, cD)
		tokInjIdx := kb.IAdd(kb.Shl(tok, kb.C2), c)

		wgSum := func(val ir.Val) ir.Val {
			s := kb.SubgroupFAdd(val)
			kb.If(kb.IEq(ctx.lane, kb.C0), func() { kb.StoreShared(ctx.smemF32, ctx.subID, s) })
			kb.WorkgroupBarrier()
			tot := kb.FAdd(
				kb.FAdd(kb.LoadShared(ctx.smemF32, kb.C0), kb.LoadShared(ctx.smemF32, kb.C1)),
				kb.FAdd(kb.LoadShared(ctx.smemF32, kb.C2), kb.LoadShared(ctx.smemF32, kb.C3)),
			)
			kb.WorkgroupBarrier()
			return tot
		}

		kb.If(kb.INe(a.hasPrev, kb.C0), func() {
			inj := kb.LoadF32(a.prevInjAddr, tokInjIdx, ir.MemDeviceScope)
			sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
			kb.ForU32(ctx.lid, cD, c128, func(d ir.Val) {
				idx := kb.IAdd(tokROff, d)
				rv := kb.LoadF32(a.rAddr, idx, ir.MemDeviceScope)
				pv := kb.LoadF32(a.prevOutAddr, kb.IAdd(tokPOff, d), ir.MemDeviceScope)
				kb.StoreF32(a.rAddr, idx, kb.FMA(pv, sc, rv), ir.MemDeviceScope)
			})
		})

		kb.If(kb.INe(kb.F32ToU32Bits(a.espScale), kb.C0), func() {
			espFlag := kb.LoadU32(a.espFlagAddr, kb.C0)
			kb.If(kb.INe(espFlag, kb.C0), func() {
				partDot := kb.ForU32Accum(ctx.lid, cD, c128, kb.CF0, func(d, acc ir.Val) ir.Val {
					return kb.FMA(kb.LoadF32(a.rAddr, kb.IAdd(tokROff, d), ir.MemDeviceScope), kb.LoadF32(a.espDirAddr, d), acc)
				})
				dot := wgSum(partDot)
				coeff := kb.Select(kb.IEq(espFlag, kb.C2), kb.FSub(kb.CF0, a.espScale), kb.FMul(a.espScale, dot))
				kb.ForU32(ctx.lid, cD, c128, func(d ir.Val) {
					idx := kb.IAdd(tokROff, d)
					rv := kb.LoadF32(a.rAddr, idx, ir.MemDeviceScope)
					vv := kb.LoadF32(a.espDirAddr, d)
					kb.StoreF32(a.rAddr, idx, kb.FSub(rv, kb.FMul(coeff, vv)), ir.MemDeviceScope)
				})
			})
		})

		partSq := kb.ForU32Accum(ctx.lid, cD, c128, kb.CF0, func(d, acc ir.Val) ir.Val {
			rv := kb.LoadF32(a.rAddr, kb.IAdd(tokROff, d), ir.MemDeviceScope)
			return kb.FMA(rv, rv, acc)
		})
		sumSq := wgSum(partSq)
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cfD), cfEps)))
		kb.ForU32(ctx.lid, cD, c128, func(d ir.Val) {
			idx := kb.IAdd(tokROff, d)
			rv := kb.LoadF32(a.rAddr, idx, ir.MemDeviceScope)
			wv := kb.LoadF32(a.nwAddr, kb.IAdd(nwOff, d))
			kb.StoreF32(a.xnAddr, idx, kb.FMul(kb.FMul(rv, wv), rs), ir.MemDeviceScope)
		})
	})
}

type megaQ8SmallRowsArgs struct {
	wAddr, xAddr, yAddr ir.Val
	rows, cols          uint32
	postSiLUDiv4        bool
}

func emitMegaQ8SmallRows(ctx megaThreadCtx, a megaQ8SmallRowsArgs) {
	kb := ctx.kb
	rowsPerWG := 2
	if ctx.batchT >= 2 && a.rows%4 == 0 {
		rowsPerWG = 4
	}
	activeWGs := a.rows / uint32(rowsPerWG)
	cActiveWGs := kb.U32(activeWGs)
	c24 := kb.U32(24)
	nb := kb.U32(a.cols / 32)
	colsV4 := kb.U32(a.cols / 4)
	rowBytes := kb.U64(uint64(a.cols/32) * 34)
	scaleBytes := kb.U64(uint64(a.cols/32) * 2)

	bStart := kb.Shr(ctx.lid, kb.C3)
	wInBlk := kb.BitAnd(ctx.lid, kb.C7)

	kb.If(kb.ULt(ctx.wg, cActiveWGs), func() {
		scBases := make([]ir.Val, rowsPerWG)
		qsBases := make([]ir.Val, rowsPerWG)
		rowIDs := make([]ir.Val, rowsPerWG)
		for r := range rowsPerWG {
			row := ctx.wg
			if r > 0 {
				row = kb.IAdd(ctx.wg, kb.U32(uint32(r)*activeWGs))
			}
			rowIDs[r] = row
			rb := kb.IAddU64(a.wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scBases[r] = rb
			qsBases[r] = kb.IAddU64(rb, scaleBytes)
		}

		initAccs := make([]ir.Val, rowsPerWG*ctx.batchT)
		for i := range initAccs {
			initAccs[i] = kb.CF0
		}
		partials := kb.ForU32AccumN(bStart, nb, kb.C16, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			x0, x1, x2, x3 := loadMegaQ8X(ctx, a.xAddr, idx, colsV4)
			out := make([]ir.Val, rowsPerWG*ctx.batchT)
			for r := range rowsPerWG {
				d := kb.UnpackFP16Low(kb.LoadU16(scBases[r], b))
				qWord := kb.LoadU32(qsBases[r], idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))
				for t := range ctx.batchT {
					bs := kb.FMul(q0, x0[t])
					bs = kb.FMA(q1, x1[t], bs)
					bs = kb.FMA(q2, x2[t], bs)
					bs = kb.FMA(q3, x3[t], bs)
					out[r*ctx.batchT+t] = kb.FMA(d, bs, accs[r*ctx.batchT+t])
				}
			}
			return out
		})
		emitMegaQ8ReduceRows(ctx, a, rowsPerWG, rowIDs, partials)
	})
}

func loadMegaQ8X(ctx megaThreadCtx, xAddr, idx, colsV4 ir.Val) (x0, x1, x2, x3 []ir.Val) {
	kb := ctx.kb
	x0 = make([]ir.Val, ctx.batchT)
	x1 = make([]ir.Val, ctx.batchT)
	x2 = make([]ir.Val, ctx.batchT)
	x3 = make([]ir.Val, ctx.batchT)
	for t := range ctx.batchT {
		xIdx := idx
		if t > 0 {
			xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), colsV4))
		}
		xv := kb.LoadVec4F32(xAddr, xIdx, ir.MemDeviceScope)
		x0[t], x1[t], x2[t], x3[t] = kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
	}
	return x0, x1, x2, x3
}

func emitMegaQ8ReduceRows(ctx megaThreadCtx, a megaQ8SmallRowsArgs, rowsPerWG int, rowIDs, partials []ir.Val) {
	kb := ctx.kb
	for r := range rowsPerWG {
		for t := range ctx.batchT {
			subS := kb.SubgroupFAdd(partials[r*ctx.batchT+t])
			kb.If(kb.IEq(ctx.lane, kb.C0), func() {
				kb.StoreShared(ctx.smemF32, kb.IAdd(kb.U32(uint32(t*4)), ctx.subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(ctx.lid, kb.C0), func() {
			for t := range ctx.batchT {
				base := uint32(t * 4)
				tot := kb.FAdd(
					kb.FAdd(kb.LoadShared(ctx.smemF32, kb.U32(base)), kb.LoadShared(ctx.smemF32, kb.U32(base+1))),
					kb.FAdd(kb.LoadShared(ctx.smemF32, kb.U32(base+2)), kb.LoadShared(ctx.smemF32, kb.U32(base+3))),
				)
				if a.postSiLUDiv4 {
					tot = kb.SiLU(kb.FMul(tot, kb.CFQuarter))
				}
				yIdx := rowIDs[r]
				if t > 0 {
					yIdx = kb.IAdd(yIdx, kb.U32(uint32(t)*a.rows))
				}
				kb.StoreF32(a.yAddr, yIdx, tot, ir.MemDeviceScope)
			}
		})
		kb.WorkgroupBarrier()
	}
}

type megaBF16MatVecArgs struct {
	wAddr, xAddr, yAddr ir.Val
	rows, cols          uint32
	wgStart, wgCount    ir.Val
}

func emitMegaBF16MatVecRow(ctx megaThreadCtx, a megaBF16MatVecArgs, row, colsV4, rowBytes, c128 ir.Val) {
	kb := ctx.kb
	rowBase := kb.IAddU64(a.wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
	initAccs := make([]ir.Val, ctx.batchT)
	for t := range ctx.batchT {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumN(ctx.lid, colsV4, c128, initAccs, func(v4Idx ir.Val, accs []ir.Val) []ir.Val {
		wIdx := kb.Shl(v4Idx, kb.C1)
		w01 := kb.LoadU32(rowBase, wIdx)
		w23 := kb.LoadU32(rowBase, kb.IAdd(wIdx, kb.C1))
		f0 := kb.UnpackBF16Low(w01)
		f1 := kb.UnpackBF16High(w01)
		f2 := kb.UnpackBF16Low(w23)
		f3 := kb.UnpackBF16High(w23)
		out := make([]ir.Val, ctx.batchT)
		for t := range ctx.batchT {
			xIdx := v4Idx
			if t > 0 {
				xIdx = kb.IAdd(v4Idx, kb.IMul(kb.U32(uint32(t)), colsV4))
			}
			xv := kb.LoadVec4F32(a.xAddr, xIdx, ir.MemDeviceScope)
			acc := kb.FMA(f0, kb.Extract(xv, 0), accs[t])
			acc = kb.FMA(f1, kb.Extract(xv, 1), acc)
			acc = kb.FMA(f2, kb.Extract(xv, 2), acc)
			out[t] = kb.FMA(f3, kb.Extract(xv, 3), acc)
		}
		return out
	})
	for t := range ctx.batchT {
		subS := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(ctx.lane, kb.C0), func() {
			kb.StoreShared(ctx.smemF32, kb.IAdd(kb.U32(uint32(t*4)), ctx.subID), subS)
		})
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(ctx.lid, kb.C0), func() {
		for t := range ctx.batchT {
			base := uint32(t * 4)
			tot := kb.FAdd(
				kb.FAdd(kb.LoadShared(ctx.smemF32, kb.U32(base)), kb.LoadShared(ctx.smemF32, kb.U32(base+1))),
				kb.FAdd(kb.LoadShared(ctx.smemF32, kb.U32(base+2)), kb.LoadShared(ctx.smemF32, kb.U32(base+3))),
			)
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*a.rows))
			}
			kb.StoreF32(a.yAddr, yIdx, tot, ir.MemDeviceScope)
		}
	})
	kb.WorkgroupBarrier()
}

func emitMegaBF16MatVec(ctx megaThreadCtx, a megaBF16MatVecArgs) {
	kb := ctx.kb
	cRows := kb.U32(a.rows)
	colsV4 := kb.U32(a.cols / 4)
	rowBytes := kb.U64(uint64(a.cols) * 2)
	c128 := kb.U32(128)

	relWG := kb.ISub(ctx.wg, a.wgStart)
	kb.If(kb.LogAnd(kb.UGe(ctx.wg, a.wgStart), kb.ULt(relWG, a.wgCount)), func() {
		kb.ForU32(relWG, cRows, a.wgCount, func(row ir.Val) {
			emitMegaBF16MatVecRow(ctx, a, row, colsV4, rowBytes, c128)
		})
	})
}

type megaHCUpMixArgs struct {
	wUpAddr, loAddr, xnAddr ir.Val
	xAddr, xHostAddr        ir.Val
	writeHostX              bool
	numWGs                  ir.Val
	vMix                    []ir.LocalVar
}

type megaHCUpMixCtx struct {
	megaThreadCtx
	a                    megaHCUpMixArgs
	cD, c24, nb, colsV4  ir.Val
	rowBytes, scaleBytes ir.Val
	bLane, wInBlk        ir.Val
}

func (m megaHCUpMixCtx) emitComponent(c, d ir.Val) {
	kb := m.kb
	row := kb.IAdd(kb.IMul(c, m.cD), d)
	rb := kb.IAddU64(m.a.wUpAddr, kb.IMulU64(kb.U32ToU64(row), m.rowBytes))
	qsB := kb.IAddU64(rb, m.scaleBytes)
	initAccs := make([]ir.Val, m.batchT)
	for t := range m.batchT {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumN(m.bLane, m.nb, kb.C4, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
		sc := kb.UnpackFP16Low(kb.LoadU16(rb, b))
		idx := kb.IAdd(kb.Shl(b, kb.C3), m.wInBlk)
		qWord := kb.LoadU32(qsB, idx)
		q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
		q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
		q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
		q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, m.c24, kb.C8))
		out := make([]ir.Val, m.batchT)
		for t := range m.batchT {
			xIdx := idx
			if t > 0 {
				xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), m.colsV4))
			}
			xv := kb.LoadShared(m.smemV4, xIdx)
			bs := kb.FMul(q0, kb.Extract(xv, 0))
			bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
			bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
			bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
			out[t] = kb.FMA(sc, bs, accs[t])
		}
		return out
	})
	for t := range m.batchT {
		upVal := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(m.lane, kb.C0), func() {
			xnIdx := kb.IAdd(kb.U32(uint32(t)*10240), row)
			xnVal := kb.LoadF32(m.a.xnAddr, xnIdx, ir.MemDeviceScope)
			kb.StoreLocal(m.a.vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), kb.LoadLocal(m.a.vMix[t])))
		})
	}
}

func emitMegaHCUpMixLDS(ctx megaThreadCtx, a megaHCUpMixArgs) {
	kb := ctx.kb
	const D = 2560
	const K = 320
	cD := kb.U32(D)
	c24 := kb.U32(24)
	c128 := kb.U32(128)
	nb := kb.U32(K / 32)
	colsV4 := kb.U32(K / 4)
	totalLoV4 := kb.U32(uint32(ctx.batchT * (K / 4)))
	rowBytes := kb.U64(uint64(K/32) * 34)
	scaleBytes := kb.U64(uint64(K/32) * 2)

	kb.ForU32(ctx.lid, totalLoV4, c128, func(i ir.Val) {
		kb.StoreShared(ctx.smemV4, i, kb.LoadVec4F32(a.loAddr, i, ir.MemDeviceScope))
	})
	kb.WorkgroupBarrier()

	bLane := kb.Shr(ctx.lane, kb.C3)
	wInBlk := kb.BitAnd(ctx.lane, kb.C7)
	m := megaHCUpMixCtx{
		megaThreadCtx: ctx,
		a:             a,
		cD:            cD,
		c24:           c24,
		nb:            nb,
		colsV4:        colsV4,
		rowBytes:      rowBytes,
		scaleBytes:    scaleBytes,
		bLane:         bLane,
		wInBlk:        wInBlk,
	}

	startD := kb.IAdd(kb.Shl(ctx.wg, kb.C2), ctx.subID)
	stride := kb.Shl(a.numWGs, kb.C2)

	kb.ForU32(startD, m.cD, stride, func(d ir.Val) {
		for t := range ctx.batchT {
			kb.StoreLocal(a.vMix[t], kb.CF0)
		}
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(c ir.Val) {
			m.emitComponent(c, d)
		})
		kb.If(kb.IEq(ctx.lane, kb.C0), func() {
			for t := range ctx.batchT {
				xIdx := d
				if t > 0 {
					xIdx = kb.IAdd(d, kb.U32(uint32(t)*D))
				}
				res := kb.FMul(kb.LoadLocal(a.vMix[t]), kb.CFQuarter)
				kb.StoreF32(a.xAddr, xIdx, res, ir.MemDeviceScope)
				if a.writeHostX {
					kb.StoreF32(a.xHostAddr, xIdx, res, ir.MemSystemScope)
				}
			}
		})
	})
}

type megaRouterSharedArgs struct {
	xAddr, wRouterAddr, routerOutAddr ir.Val
	wShDotAddr, shDotOutAddr          ir.Val
	wShGateAddr, wShUpAddr            ir.Val
	shHidOutAddr                      ir.Val
	vShAcc                            []ir.LocalVar
}

type megaRouterSharedBuilder struct {
	ctx          megaThreadCtx
	a            megaRouterSharedArgs
	c10, c24     ir.Val
	c63, c128    ir.Val
	c192, colsV4 ir.Val
	tileV4Total  ir.Val
	rowBytesF32  ir.Val
	rowBytesQ8   ir.Val
	scaleBytesQ8 ir.Val
}

func (b *megaRouterSharedBuilder) loadTileX(tileBaseV4 ir.Val) {
	kb := b.ctx.kb
	kb.ForU32(b.ctx.lid, b.tileV4Total, b.c128, func(idx ir.Val) {
		t := kb.Shr(idx, kb.C6)
		j := kb.BitAnd(idx, b.c63)
		gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, b.colsV4), tileBaseV4), j)
		kb.StoreShared(b.ctx.smemV4, idx, kb.LoadVec4F32(b.a.xAddr, gIdx, ir.MemDeviceScope))
	})
	kb.WorkgroupBarrier()
}

func (b *megaRouterSharedBuilder) emitRouterHalf(wRow, tileBaseV4, isShWave ir.Val, half uint32, curAccs []ir.Val) {
	ctx := b.ctx
	kb := ctx.kb
	locV4 := ctx.lane
	if half == 1 {
		locV4 = kb.IAdd(ctx.lane, kb.C32)
	}
	wv := kb.LoadVec4F32(wRow, kb.IAdd(tileBaseV4, locV4))
	f0, f1, f2, f3 := kb.Extract(wv, 0), kb.Extract(wv, 1), kb.Extract(wv, 2), kb.Extract(wv, 3)

	for t := range ctx.batchT {
		sIdx := locV4
		if t > 0 {
			sIdx = kb.IAdd(locV4, kb.U32(uint32(t*64)))
		}
		xv := kb.LoadShared(ctx.smemV4, sIdx)
		acc := kb.FMA(f0, kb.Extract(xv, 0), curAccs[t])
		acc = kb.FMA(f1, kb.Extract(xv, 1), acc)
		acc = kb.FMA(f2, kb.Extract(xv, 2), acc)
		curAccs[t] = kb.FMA(f3, kb.Extract(xv, 3), acc)
	}
	kb.If(isShWave, func() {
		wsh := kb.LoadVec4F32(b.a.wShDotAddr, kb.IAdd(tileBaseV4, locV4))
		s0, s1, s2, s3 := kb.Extract(wsh, 0), kb.Extract(wsh, 1), kb.Extract(wsh, 2), kb.Extract(wsh, 3)
		for t := range ctx.batchT {
			sIdx := locV4
			if t > 0 {
				sIdx = kb.IAdd(locV4, kb.U32(uint32(t*64)))
			}
			xv := kb.LoadShared(ctx.smemV4, sIdx)
			acc := kb.FMA(s0, kb.Extract(xv, 0), kb.LoadLocal(b.a.vShAcc[t]))
			acc = kb.FMA(s1, kb.Extract(xv, 1), acc)
			acc = kb.FMA(s2, kb.Extract(xv, 2), acc)
			kb.StoreLocal(b.a.vShAcc[t], kb.FMA(s3, kb.Extract(xv, 3), acc))
		}
	})
}

func (b *megaRouterSharedBuilder) emitRouterPart() {
	ctx := b.ctx
	kb := ctx.kb
	row := kb.IAdd(kb.Shl(ctx.wg, kb.C2), ctx.subID)
	wRow := kb.IAddU64(b.a.wRouterAddr, kb.IMulU64(kb.U32ToU64(row), b.rowBytesF32))
	isShWave := kb.IEq(row, kb.C0)

	for t := range ctx.batchT {
		kb.StoreLocal(b.a.vShAcc[t], kb.CF0)
	}
	initAccs := make([]ir.Val, ctx.batchT)
	for t := range ctx.batchT {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumN(kb.C0, b.c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
		tileBaseV4 := kb.Shl(tile, kb.C6)
		b.loadTileX(tileBaseV4)

		curAccs := make([]ir.Val, ctx.batchT)
		copy(curAccs, accs)
		for half := range uint32(2) {
			b.emitRouterHalf(wRow, tileBaseV4, isShWave, half, curAccs)
		}
		kb.WorkgroupBarrier()
		return curAccs
	})

	for t := range ctx.batchT {
		sum := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(ctx.lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*512))
			}
			kb.StoreF32(b.a.routerOutAddr, yIdx, sum)
		})
	}
	kb.If(isShWave, func() {
		for t := range ctx.batchT {
			sum := kb.SubgroupFAdd(kb.LoadLocal(b.a.vShAcc[t]))
			kb.If(kb.IEq(ctx.lane, kb.C0), func() {
				kb.StoreF32(b.a.shDotOutAddr, kb.U32(uint32(t)), sum)
			})
		}
	})
}

type megaQ8PairPtrs struct {
	gSc, gQs, uSc, uQs ir.Val
}

func (b *megaRouterSharedBuilder) makeQ8Pair(row ir.Val) megaQ8PairPtrs {
	kb := b.ctx.kb
	rOff := kb.IMulU64(kb.U32ToU64(row), b.rowBytesQ8)
	gB := kb.IAddU64(b.a.wShGateAddr, rOff)
	uB := kb.IAddU64(b.a.wShUpAddr, rOff)
	return megaQ8PairPtrs{gB, kb.IAddU64(gB, b.scaleBytesQ8), uB, kb.IAddU64(uB, b.scaleBytesQ8)}
}

func (b *megaRouterSharedBuilder) stepSharedRow(p megaQ8PairPtrs, blk, gIdx ir.Val, xs [4][]ir.Val, gIn, uIn []ir.Val) ([]ir.Val, []ir.Val) {
	kb := b.ctx.kb
	dg := kb.UnpackFP16Low(kb.LoadU16(p.gSc, blk))
	du := kb.UnpackFP16Low(kb.LoadU16(p.uSc, blk))
	gw := kb.LoadU32(p.gQs, gIdx)
	uw := kb.LoadU32(p.uQs, gIdx)
	gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
	gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
	gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
	gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, b.c24, kb.C8))
	uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
	uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
	uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
	uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, b.c24, kb.C8))

	gOut := make([]ir.Val, b.ctx.batchT)
	uOut := make([]ir.Val, b.ctx.batchT)
	for t := range b.ctx.batchT {
		gs := kb.FMul(gq0, xs[0][t])
		gs = kb.FMA(gq1, xs[1][t], gs)
		gs = kb.FMA(gq2, xs[2][t], gs)
		gs = kb.FMA(gq3, xs[3][t], gs)
		gOut[t] = kb.FMA(dg, gs, gIn[t])

		us := kb.FMul(uq0, xs[0][t])
		us = kb.FMA(uq1, xs[1][t], us)
		us = kb.FMA(uq2, xs[2][t], us)
		us = kb.FMA(uq3, xs[3][t], us)
		uOut[t] = kb.FMA(du, us, uIn[t])
	}
	return gOut, uOut
}

func (b *megaRouterSharedBuilder) emitWriteSharedRow(row ir.Val, gParts, uParts []ir.Val) {
	ctx := b.ctx
	kb := ctx.kb
	for t := range ctx.batchT {
		gSum := kb.SubgroupFAdd(gParts[t])
		uSum := kb.SubgroupFAdd(uParts[t])
		kb.If(kb.IEq(ctx.lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*640))
			}
			kb.StoreF32(b.a.shHidOutAddr, yIdx, kb.FMul(kb.SiLU(gSum), uSum), ir.MemDeviceScope)
		})
	}
}

type megaSharedTileArgs struct {
	tileBaseV4, tileBaseB ir.Val
	bLane, wInBlk, hasR2  ir.Val
	p0, p1, p2            megaQ8PairPtrs
}

func (b *megaRouterSharedBuilder) emitSharedStep(st megaSharedTileArgs, bStep uint32, cur []ir.Val) {
	ctx := b.ctx
	kb := ctx.kb
	bt := ctx.batchT
	locB := st.bLane
	if bStep == 1 {
		locB = kb.IAdd(st.bLane, kb.C4)
	}
	blk := kb.IAdd(st.tileBaseB, locB)
	locIdx := kb.IAdd(kb.Shl(locB, kb.C3), st.wInBlk)
	gIdx := kb.IAdd(st.tileBaseV4, locIdx)
	var xs [4][]ir.Val
	for k := range 4 {
		xs[k] = make([]ir.Val, bt)
	}
	for t := range bt {
		sIdx := locIdx
		if t > 0 {
			sIdx = kb.IAdd(locIdx, kb.U32(uint32(t*64)))
		}
		xv := kb.LoadShared(ctx.smemV4, sIdx)
		xs[0][t], xs[1][t], xs[2][t], xs[3][t] = kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
	}
	g0, u0 := b.stepSharedRow(st.p0, blk, gIdx, xs, cur[0:bt], cur[bt:2*bt])
	copy(cur[0:bt], g0)
	copy(cur[bt:2*bt], u0)
	g1, u1 := b.stepSharedRow(st.p1, blk, gIdx, xs, cur[2*bt:3*bt], cur[3*bt:4*bt])
	copy(cur[2*bt:3*bt], g1)
	copy(cur[3*bt:4*bt], u1)
	kb.If(st.hasR2, func() {
		gIn2 := make([]ir.Val, bt)
		uIn2 := make([]ir.Val, bt)
		for t := range bt {
			gIn2[t] = kb.LoadLocal(b.a.vShAcc[t])
			uIn2[t] = kb.LoadLocal(b.a.vShAcc[bt+t])
		}
		g2, u2 := b.stepSharedRow(st.p2, blk, gIdx, xs, gIn2, uIn2)
		for t := range bt {
			kb.StoreLocal(b.a.vShAcc[t], g2[t])
			kb.StoreLocal(b.a.vShAcc[bt+t], u2[t])
		}
	})
}

func (b *megaRouterSharedBuilder) emitSharedPart() {
	ctx := b.ctx
	kb := ctx.kb
	kb.If(kb.ULt(ctx.wg, b.c192), func() {
		relWG := kb.ISub(ctx.wg, b.c128)
		wgRowBase := kb.IMul(relWG, b.c10)
		r0 := kb.IAdd(wgRowBase, ctx.subID)
		r1 := kb.IAdd(r0, kb.C4)
		r2 := kb.IAdd(r0, kb.C8)
		hasR2 := kb.ULt(ctx.subID, kb.C2)

		p0 := b.makeQ8Pair(r0)
		p1 := b.makeQ8Pair(r1)
		safeR2 := kb.Select(hasR2, r2, r0)
		p2 := b.makeQ8Pair(safeR2)

		bLane := kb.Shr(ctx.lane, kb.C3)
		wInBlk := kb.BitAnd(ctx.lane, kb.C7)
		bt := ctx.batchT

		for i := range 2 * bt {
			kb.StoreLocal(b.a.vShAcc[i], kb.CF0)
		}
		initAccs := make([]ir.Val, 4*bt)
		for i := range initAccs {
			initAccs[i] = kb.CF0
		}
		partials := kb.ForU32AccumN(kb.C0, b.c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
			tileBaseV4 := kb.Shl(tile, kb.C6)
			tileBaseB := kb.Shl(tile, kb.C3)
			b.loadTileX(tileBaseV4)

			cur := make([]ir.Val, 4*bt)
			copy(cur, accs)
			st := megaSharedTileArgs{
				tileBaseV4: tileBaseV4, tileBaseB: tileBaseB,
				bLane: bLane, wInBlk: wInBlk, hasR2: hasR2,
				p0: p0, p1: p1, p2: p2,
			}
			for bStep := range uint32(2) {
				b.emitSharedStep(st, bStep, cur)
			}
			kb.WorkgroupBarrier()
			return cur
		})

		b.emitWriteSharedRow(r0, partials[0:bt], partials[bt:2*bt])
		b.emitWriteSharedRow(r1, partials[2*bt:3*bt], partials[3*bt:4*bt])
		kb.If(hasR2, func() {
			g2 := make([]ir.Val, bt)
			u2 := make([]ir.Val, bt)
			for t := range bt {
				g2[t] = kb.LoadLocal(b.a.vShAcc[t])
				u2[t] = kb.LoadLocal(b.a.vShAcc[bt+t])
			}
			b.emitWriteSharedRow(r2, g2, u2)
		})
	})
}

func emitMegaRouterAndSharedTiled(ctx megaThreadCtx, a megaRouterSharedArgs) {
	kb := ctx.kb
	const D = 2560
	b := megaRouterSharedBuilder{
		ctx:          ctx,
		a:            a,
		c10:          kb.U32(10),
		c24:          kb.U32(24),
		c63:          kb.U32(63),
		c128:         kb.U32(128),
		c192:         kb.U32(192),
		colsV4:       kb.U32(D / 4),
		tileV4Total:  kb.U32(uint32(ctx.batchT * 64)),
		rowBytesF32:  kb.U64(uint64(D) * 4),
		rowBytesQ8:   kb.U64(uint64(D/32) * 34),
		scaleBytesQ8: kb.U64(uint64(D/32) * 2),
	}
	kb.IfElse(kb.ULt(ctx.wg, b.c128), func() {
		b.emitRouterPart()
	}, func() {
		b.emitSharedPart()
	})
}

// MegaQSAHCSpec fuses HC_attn Read (or HC_FFN + Router + SharedGate+Up+SwiGLU) for QSA layers & output_hc
// into ONE resident dispatch. Grid = (NumWGs, 1, 1), localX = 128.
func MegaQSAHCSpec(batchT int, withRouterShared bool) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	suffix := "HC"
	if withRouterShared {
		suffix = "FFNPrep"
	}
	kb := NewKB(fmt.Sprintf("MegaQSA_%s_B%d", suffix, batchT), localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 20})

	gbar := DeclareGlobalBarrier(kb)
	smemRed := kb.DeclareSharedF32(16)
	smemV4 := kb.DeclareSharedVec4F32(uint32(batchT * 80))

	vMix := make([]ir.LocalVar, batchT)
	for t := range batchT {
		vMix[t] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	var vShAcc []ir.LocalVar
	if withRouterShared {
		vShAcc = make([]ir.LocalVar, 2*batchT)
		for i := range vShAcc {
			vShAcc[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	descAddr := kb.ArgU64(0)
	barAddr := kb.ArgU64(1)
	numWGs := kb.ArgU32(2)
	extraFlags := kb.ArgU32(3)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	gbar.Init(barAddr, numWGs, lid)

	ldU64 := func(idx uint32) ir.Val { return kb.LoadU64(descAddr, kb.U32(idx)) }
	flags := kb.BitOr(kb.LoadU32(descAddr, kb.U32(43)), extraFlags)
	hasFlag := func(mask uint32) ir.Val {
		return kb.INe(kb.BitAnd(flags, kb.U32(mask)), kb.C0)
	}

	cTotalR := kb.U32(uint32(batchT * 10240))
	cTotalD := kb.U32(uint32(batchT * 2560))
	gThr := kb.IAdd(kb.Shl(wg, kb.C7), lid)
	gStride := kb.Shl(numWGs, kb.C7)

	if !withRouterShared {
		kb.If(hasFlag(MegaFlagCopyR), func() {
			src := ldU64(4)
			dst := ldU64(0)
			kb.ForU32(gThr, cTotalR, gStride, func(i ir.Val) {
				kb.StoreF32(dst, i, kb.LoadF32(src, i), ir.MemDeviceScope)
			})
			gbar.Sync()
		})
		kb.If(hasFlag(MegaFlagAddCPUMiss), func() {
			missAddr := ldU64(7)
			prevAddr := ldU64(5)
			kb.ForU32(gThr, cTotalD, gStride, func(i ir.Val) {
				kb.StoreF32(prevAddr, i, kb.FAdd(kb.LoadF32(prevAddr, i, ir.MemDeviceScope), kb.LoadF32(missAddr, i, ir.MemSystemScope)), ir.MemDeviceScope)
			})
			gbar.Sync()
		})
	}

	ctx := megaThreadCtx{kb: kb, batchT: batchT, wg: wg, lid: lid, subID: subID, lane: lane, smemF32: smemRed, smemV4: smemV4}
	espScale := kb.U32BitsToF32(kb.LoadU32(descAddr, kb.U32(42)))
	emitMegaHCWriteNorm(ctx, megaHCWriteNormArgs{
		rAddr: ldU64(0), xnAddr: ldU64(1), nwAddr: ldU64(10),
		prevOutAddr: ldU64(5), prevInjAddr: ldU64(6),
		espDirAddr: ldU64(9), espFlagAddr: ldU64(8),
		espScale: espScale, hasPrev: kb.BitAnd(flags, kb.C1),
	})
	gbar.Sync()

	downWGs := kb.U32(160)
	if batchT >= 2 {
		downWGs = kb.U32(80)
	}
	emitMegaQ8SmallRows(ctx, megaQ8SmallRowsArgs{wAddr: ldU64(11), xAddr: ldU64(1), yAddr: ldU64(2), rows: 320, cols: 10240, postSiLUDiv4: true})
	kb.If(hasFlag(MegaFlagWithInj), func() {
		emitMegaBF16MatVec(ctx, megaBF16MatVecArgs{wAddr: ldU64(13), xAddr: ldU64(1), yAddr: ldU64(6), rows: 4, cols: 10240, wgStart: downWGs, wgCount: kb.C4})
	})
	gbar.Sync()

	emitMegaHCUpMixLDS(ctx, megaHCUpMixArgs{
		wUpAddr: ldU64(12), loAddr: ldU64(2), xnAddr: ldU64(1),
		xAddr: ldU64(3), xHostAddr: ldU64(4), writeHostX: withRouterShared,
		numWGs: numWGs, vMix: vMix,
	})
	if withRouterShared {
		gbar.Sync()
		emitMegaRouterAndSharedTiled(ctx, megaRouterSharedArgs{
			xAddr: ldU64(3), wRouterAddr: ldU64(17), routerOutAddr: ldU64(14),
			wShDotAddr: ldU64(18), shDotOutAddr: ldU64(15),
			wShGateAddr: ldU64(19), wShUpAddr: ldU64(20),
			shHidOutAddr: ldU64(16), vShAcc: vShAcc,
		})
		kb.MemoryBarrier()
	}
	return kb.Build()
}
