package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// BatchUniqueExpertDownV2Spec computes MoE Down projection for deduplicated VRAM-hit experts (up to 4 tokens/expert).
// Supports IQ4_NL, Q2_0, Q5_0, Q8_0. Grid = (ceil(Rows/16), NumUnique or Indirect, 1), localX = 128.
func BatchUniqueExpertDownV2Spec(downType gguf.TensorType) rdna4.KernelSpec {
	if downType == gguf.TypeIQ4_NL {
		return BuildMoEUniqDownV2IQ4NLRawSpec()
	}
	if downType == gguf.TypeQ2_0 {
		return BuildMoEUniqDownV2Q20RawSpec()
	}
	if downType == gguf.TypeQ5_0 {
		return BuildMoEUniqDownV2Q50RawSpec()
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MoE_UniqDownV2_%d", downType), localX, moeV2ArgTypes, moeV2ArgOffs)
	b := newMoEUniqDownV2Builder(kb, downType)
	b.emit()
	return kb.Build()
}

type moeUniqDownV2Builder struct {
	kb                   *KB
	downType             gguf.TensorType
	waveWords            uint32
	smemW, smemLut       ir.SharedArray
	vUniq                ir.LocalVar
	vAcc                 [4]ir.LocalVar
	wgX, uIdx, lid, lane ir.Val
	subID, numUnique     ir.Val
}

func newMoEUniqDownV2Builder(kb *KB, downType gguf.TensorType) *moeUniqDownV2Builder {
	var waveWords uint32 = 184
	switch downType {
	case gguf.TypeQ5_0:
		waveWords = 224
	case gguf.TypeQ8_0:
		waveWords = 344
	}
	smemW := kb.DeclareSharedU32(4 * waveWords)
	var smemLut ir.SharedArray
	switch downType {
	case gguf.TypeIQ4_NL:
		smemLut = kb.DeclareSharedF32(16)
	case gguf.TypeQ2_0:
		smemLut = kb.DeclareSharedU32(16)
	}
	vUniq := kb.DeclareLocal(ir.TU32, kb.C0)
	var vAcc [4]ir.LocalVar
	for k := range 4 {
		vAcc[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.ArgU32(6)
	kb.StoreLocal(vUniq, numUniqPC)
	kb.If(kb.IEq(numUniqPC, kb.U32(0xFFFFFFFF)), func() {
		kb.StoreLocal(vUniq, kb.LoadU32(kb.ArgU64(1), kb.C1))
	})
	return &moeUniqDownV2Builder{
		kb: kb, downType: downType, waveWords: waveWords,
		smemW: smemW, smemLut: smemLut, vUniq: vUniq, vAcc: vAcc,
		wgX: wgX, uIdx: uIdx, lid: lid, lane: lane, subID: subID,
		numUnique: kb.LoadLocal(vUniq),
	}
}

type moeUniqDownCtx struct {
	b                                 *moeUniqDownV2Builder
	rows, cols, outAddr, dAddr, count ir.Val
	hidSlot, xAddrs                   [4]ir.Val
	subBase, rowWaveBase              ir.Val
}

func (b *moeUniqDownV2Builder) emit() {
	kb := b.kb
	kb.If(kb.ULt(b.uIdx, b.numUnique), func() {
		b.initLUT()
		c := b.initCtx()
		switch b.downType {
		case gguf.TypeIQ4_NL:
			c.emitIQ4NL()
		case gguf.TypeQ2_0:
			c.emitQ2_0()
		case gguf.TypeQ5_0:
			c.emitQ5_0()
		case gguf.TypeQ8_0:
			c.emitQ8_0()
		}
	})
}

func (b *moeUniqDownV2Builder) initLUT() {
	kb := b.kb
	switch b.downType {
	case gguf.TypeIQ4_NL:
		lutAddr := kb.ArgU64(4)
		kb.If(kb.ULt(b.lid, kb.C16), func() {
			kb.StoreShared(b.smemLut, b.lid, kb.LoadS8AsF32(lutAddr, b.lid))
		})
		kb.WorkgroupBarrier()
	case gguf.TypeQ2_0:
		kb.If(kb.ULt(b.lid, kb.C16), func() {
			cBC00 := kb.U32(0xBC00)
			c3C00 := kb.U32(0x3C00)
			c4000 := kb.U32(0x4000)
			q2f16 := func(q ir.Val) ir.Val {
				v01 := kb.Select(kb.IEq(q, kb.C0), cBC00, kb.C0)
				v23 := kb.Select(kb.IEq(q, kb.C2), c3C00, c4000)
				return kb.Select(kb.ULt(q, kb.C2), v01, v23)
			}
			lo := q2f16(kb.BitAnd(b.lid, kb.C3))
			hi := q2f16(kb.Shr(b.lid, kb.C2))
			kb.StoreShared(b.smemLut, b.lid, kb.BitOr(lo, kb.Shl(hi, kb.C16)))
		})
		kb.WorkgroupBarrier()
	}
}

func (b *moeUniqDownV2Builder) initCtx() *moeUniqDownCtx {
	kb := b.kb
	rows := kb.ArgU32(7)
	cols := kb.ArgU32(8)
	planAddr := kb.ArgU64(0)
	hidBaseAddr := kb.ArgU64(2)
	outAddr := kb.ArgU64(3)

	pBase64 := kb.Shl(b.uIdx, kb.C3)
	pBase32 := kb.Shl(b.uIdx, kb.C4)
	dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
	count := kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(6)))
	var hidSlot, xAddrs [4]ir.Val
	for k := range uint32(4) {
		hidSlot[k] = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(12+k)))
		xAddrs[k] = kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(hidSlot[k], cols)), kb.U64(4)))
	}
	return &moeUniqDownCtx{
		b: b, rows: rows, cols: cols, outAddr: outAddr, dAddr: dAddr, count: count,
		hidSlot: hidSlot, xAddrs: xAddrs,
		subBase:     kb.IMul(b.subID, kb.U32(b.waveWords)),
		rowWaveBase: kb.IAdd(kb.Shl(b.wgX, kb.C4), kb.Shl(b.subID, kb.C2)),
	}
}

func (c *moeUniqDownCtx) smemU16(byteOff ir.Val) ir.Val {
	kb := c.b.kb
	w := kb.LoadShared(c.b.smemW, kb.IAdd(c.subBase, kb.Shr(byteOff, kb.C2)))
	return kb.BitFieldUExtract(w, kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3), kb.C16)
}

func (c *moeUniqDownCtx) smemU32Unaligned2(byteOff ir.Val) ir.Val {
	kb := c.b.kb
	wIdx := kb.IAdd(c.subBase, kb.Shr(byteOff, kb.C2))
	w0 := kb.LoadShared(c.b.smemW, wIdx)
	w1 := kb.LoadShared(c.b.smemW, kb.IAdd(wIdx, kb.C1))
	isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
	return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
}

func (c *moeUniqDownCtx) addAcc(t uint32, delta ir.Val) {
	kb := c.b.kb
	kb.StoreLocal(c.b.vAcc[t], kb.FAdd(kb.LoadLocal(c.b.vAcc[t]), delta))
}

func (c *moeUniqDownCtx) emitHalfReduceStore(row, isHalfLeader ir.Val) {
	kb := c.b.kb
	for k := range uint32(4) {
		emitOne := func() {
			av := kb.LoadLocal(c.b.vAcc[k])
			s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
			kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, c.rows)), func() {
				kb.StoreF32(c.outAddr, kb.IAdd(kb.IMul(c.hidSlot[k], c.rows), row), s)
			})
		}
		if k == 0 {
			emitOne()
		} else {
			kb.If(kb.UGt(c.count, kb.U32(k)), emitOne)
		}
	}
}

func (c *moeUniqDownCtx) emitIQ4NL() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c0F := kb.U32(0x0F)
	nb := kb.Shr(c.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c18)
	pairWords := kb.Shr(rowBytesU32, kb.C1)
	nChunks := kb.Shl(nb, kb.C2)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
	pair0Addr := kb.IAddU64(c.dAddr, kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32)))
	pair1Addr := kb.IAddU64(pair0Addr, kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1)))
	remV4 := kb.ISub(kb.Shr(pairWords, kb.C2), kb.C32)
	vLast0 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))
	vLast1 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))

	p0V4 := kb.LoadVec4U32NT(pair0Addr, b.lane)
	kb.If(kb.ULt(b.lane, remV4), func() {
		kb.StoreLocal(vLast0, kb.LoadVec4U32NT(pair0Addr, kb.IAdd(b.lane, kb.C32)))
	})
	storeV4Burst := func(v0 ir.Val, vLast ir.LocalVar) {
		b0 := kb.IAdd(c.subBase, kb.Shl(b.lane, kb.C2))
		for wi := range uint32(4) {
			kb.StoreShared(b.smemW, kb.IAdd(b0, kb.U32(wi)), kb.Extract(v0, wi))
		}
		kb.If(kb.ULt(b.lane, remV4), func() {
			vl := kb.LoadLocal(vLast)
			b1 := kb.IAdd(c.subBase, kb.Shl(kb.IAdd(b.lane, kb.C32), kb.C2))
			for wi := range uint32(4) {
				kb.StoreShared(b.smemW, kb.IAdd(b1, kb.U32(wi)), kb.Extract(vl, wi))
			}
		})
		kb.SubgroupBarrier()
	}
	evalPair := func(pairIdx uint32, doPrefetch bool) {
		for k := range 4 {
			kb.StoreLocal(b.vAcc[k], kb.CF0)
		}
		var p1V4 ir.Val
		if doPrefetch {
			p1V4 = kb.LoadVec4U32NT(pair1Addr, b.lane)
			kb.If(kb.ULt(b.lane, remV4), func() {
				kb.StoreLocal(vLast1, kb.LoadVec4U32NT(pair1Addr, kb.IAdd(b.lane, kb.C32)))
			})
		}
		kb.ForU32(lane16, nChunks, kb.C16, func(ck ir.Val) {
			blk := kb.Shr(ck, kb.C2)
			q4 := kb.BitAnd(ck, kb.C3)
			bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c18))
			d := kb.UnpackFP16Low(c.smemU16(bOff))
			qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
			var vLo, vHi [4]ir.Val
			for k := range uint32(4) {
				qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
				vLo[k] = kb.LoadShared(b.smemLut, kb.BitAnd(qb, c0F))
				vHi[k] = kb.LoadShared(b.smemLut, kb.Shr(qb, kb.C4))
			}
			xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C3), q4)
			for t := range uint32(4) {
				doOne := func() {
					xvLo := kb.LoadVec4F32(c.xAddrs[t], xBaseV4)
					xvHi := kb.LoadVec4F32(c.xAddrs[t], kb.IAdd(xBaseV4, kb.C4))
					bs := kb.FMul(vLo[0], kb.Extract(xvLo, 0))
					bs = kb.FMA(vHi[0], kb.Extract(xvHi, 0), bs)
					bs = kb.FMA(vLo[1], kb.Extract(xvLo, 1), bs)
					bs = kb.FMA(vHi[1], kb.Extract(xvHi, 1), bs)
					bs = kb.FMA(vLo[2], kb.Extract(xvLo, 2), bs)
					bs = kb.FMA(vHi[2], kb.Extract(xvHi, 2), bs)
					bs = kb.FMA(vLo[3], kb.Extract(xvLo, 3), bs)
					bs = kb.FMA(vHi[3], kb.Extract(xvHi, 3), bs)
					c.addAcc(t, kb.FMul(d, bs))
				}
				if t == 0 {
					doOne()
				} else {
					kb.If(kb.UGt(c.count, kb.U32(t)), doOne)
				}
			}
		})
		c.emitHalfReduceStore(kb.IAdd(c.rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf)), isHalfLeader)
		if doPrefetch {
			storeV4Burst(p1V4, vLast1)
		}
	}
	storeV4Burst(p0V4, vLast0)
	evalPair(0, true)
	evalPair(1, false)
}

func (c *moeUniqDownCtx) emitQ2_0() {
	b := c.b
	kb := b.kb
	c18 := kb.U32(18)
	c0F := kb.U32(0x0F)
	nb := kb.Shr(c.cols, kb.C6)
	rowBytesU32 := kb.IMul(nb, c18)
	nChunks := kb.Shl(nb, kb.C2)
	rQuad := kb.Shr(b.lane, kb.C3)
	lane8 := kb.BitAnd(b.lane, kb.C7)
	isQuadLeader := kb.IEq(lane8, kb.C0)
	rQuadByteOff := kb.IMul(rQuad, rowBytesU32)
	quadAddr := kb.IAddU64(c.dAddr, kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32)))
	remQ4 := kb.ISub(kb.Shr(rowBytesU32, kb.C2), kb.C32)

	qv0 := kb.LoadVec4U32NT(quadAddr, b.lane)
	qb0 := kb.IAdd(c.subBase, kb.Shl(b.lane, kb.C2))
	for wi := range uint32(4) {
		kb.StoreShared(b.smemW, kb.IAdd(qb0, kb.U32(wi)), kb.Extract(qv0, wi))
	}
	kb.If(kb.ULt(b.lane, remQ4), func() {
		qv1 := kb.LoadVec4U32NT(quadAddr, kb.IAdd(b.lane, kb.C32))
		qb1 := kb.IAdd(c.subBase, kb.Shl(kb.IAdd(b.lane, kb.C32), kb.C2))
		for wi := range uint32(4) {
			kb.StoreShared(b.smemW, kb.IAdd(qb1, kb.U32(wi)), kb.Extract(qv1, wi))
		}
	})
	kb.SubgroupBarrier()

	for k := range 4 {
		kb.StoreLocal(b.vAcc[k], kb.CF0)
	}
	kb.ForU32(lane8, nChunks, kb.C8, func(ck ir.Val) {
		blk := kb.Shr(ck, kb.C2)
		q4 := kb.BitAnd(ck, kb.C3)
		bOff := kb.IAdd(rQuadByteOff, kb.IMul(blk, c18))
		d := kb.UnpackFP16Low(c.smemU16(bOff))
		qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
		var wVals [16]ir.Val
		for k := range uint32(8) {
			p2 := kb.LoadShared(b.smemLut, kb.BitAnd(kb.Shr(qsW, kb.U32(k*4)), c0F))
			wVals[k*2+0] = kb.UnpackFP16Low(p2)
			wVals[k*2+1] = kb.UnpackFP16High(p2)
		}
		xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C4), kb.Shl(q4, kb.C2))
		for t := range uint32(4) {
			doOne := func() {
				bs := kb.CF0
				for k := range uint32(4) {
					xv := kb.LoadVec4F32(c.xAddrs[t], kb.IAdd(xBaseV4, kb.U32(k)))
					bs = kb.FMA(wVals[k*4+0], kb.Extract(xv, 0), bs)
					bs = kb.FMA(wVals[k*4+1], kb.Extract(xv, 1), bs)
					bs = kb.FMA(wVals[k*4+2], kb.Extract(xv, 2), bs)
					bs = kb.FMA(wVals[k*4+3], kb.Extract(xv, 3), bs)
				}
				c.addAcc(t, kb.FMul(d, bs))
			}
			if t == 0 {
				doOne()
			} else {
				kb.If(kb.UGt(c.count, kb.U32(t)), doOne)
			}
		}
	})
	row := kb.IAdd(c.rowWaveBase, rQuad)
	for k := range uint32(4) {
		emitOne := func() {
			av := kb.LoadLocal(b.vAcc[k])
			s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
			kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, c.rows)), func() {
				kb.StoreF32(c.outAddr, kb.IAdd(kb.IMul(c.hidSlot[k], c.rows), row), s)
			})
		}
		if k == 0 {
			emitOne()
		} else {
			kb.If(kb.UGt(c.count, kb.U32(k)), emitOne)
		}
	}
}

func (c *moeUniqDownCtx) emitQ5_0() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c22 := kb.U32(22)
	c0F := kb.U32(0x0F)
	cf16 := kb.F32(16.0)
	nb := kb.Shr(c.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c22)
	pairWords := kb.Shr(rowBytesU32, kb.C1)
	nChunks := kb.Shl(nb, kb.C2)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

	kb.ForU32(kb.C0, kb.C2, kb.C1, func(pairIdx ir.Val) {
		rowPairBase := kb.IAdd(c.rowWaveBase, kb.Shl(pairIdx, kb.C1))
		pairAddr := kb.IAddU64(c.dAddr, kb.IMulU64(kb.U32ToU64(rowPairBase), kb.U32ToU64(rowBytesU32)))
		kb.ForU32(b.lane, pairWords, kb.C32, func(wi ir.Val) {
			kb.StoreShared(b.smemW, kb.IAdd(c.subBase, wi), kb.LoadU32(pairAddr, wi))
		})
		kb.SubgroupBarrier()
		for k := range 4 {
			kb.StoreLocal(b.vAcc[k], kb.CF0)
		}
		kb.ForU32(lane16, nChunks, kb.C16, func(ck ir.Val) {
			blk := kb.Shr(ck, kb.C2)
			q4 := kb.BitAnd(ck, kb.C3)
			bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c22))
			d := kb.UnpackFP16Low(c.smemU16(bOff))
			qh := c.smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
			qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
			jBase := kb.Shl(q4, kb.C2)
			var wLo, wHi [4]ir.Val
			for k := range uint32(4) {
				qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
				jk := kb.IAdd(jBase, kb.U32(k))
				xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
				xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
				wLo[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
				wHi[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
			}
			xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C3), q4)
			for t := range uint32(4) {
				doOne := func() {
					xvLo := kb.LoadVec4F32(c.xAddrs[t], xBaseV4)
					xvHi := kb.LoadVec4F32(c.xAddrs[t], kb.IAdd(xBaseV4, kb.C4))
					bs := kb.FMul(wLo[0], kb.Extract(xvLo, 0))
					bs = kb.FMA(wHi[0], kb.Extract(xvHi, 0), bs)
					bs = kb.FMA(wLo[1], kb.Extract(xvLo, 1), bs)
					bs = kb.FMA(wHi[1], kb.Extract(xvHi, 1), bs)
					bs = kb.FMA(wLo[2], kb.Extract(xvLo, 2), bs)
					bs = kb.FMA(wHi[2], kb.Extract(xvHi, 2), bs)
					bs = kb.FMA(wLo[3], kb.Extract(xvLo, 3), bs)
					bs = kb.FMA(wHi[3], kb.Extract(xvHi, 3), bs)
					c.addAcc(t, kb.FMul(d, bs))
				}
				if t == 0 {
					doOne()
				} else {
					kb.If(kb.UGt(c.count, kb.U32(t)), doOne)
				}
			}
		})
		c.emitHalfReduceStore(kb.IAdd(rowPairBase, rHalf), isHalfLeader)
	})
}

func (c *moeUniqDownCtx) emitQ8_0() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c34 := kb.U32(34)
	nb := kb.Shr(c.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c34)
	pairWords := kb.Shr(rowBytesU32, kb.C1)
	nChunks := kb.Shl(nb, kb.C3)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

	kb.ForU32(kb.C0, kb.C2, kb.C1, func(pairIdx ir.Val) {
		rowPairBase := kb.IAdd(c.rowWaveBase, kb.Shl(pairIdx, kb.C1))
		pairAddr := kb.IAddU64(c.dAddr, kb.IMulU64(kb.U32ToU64(rowPairBase), kb.U32ToU64(rowBytesU32)))
		kb.ForU32(b.lane, pairWords, kb.C32, func(wi ir.Val) {
			kb.StoreShared(b.smemW, kb.IAdd(c.subBase, wi), kb.LoadU32(pairAddr, wi))
		})
		kb.SubgroupBarrier()
		for k := range 4 {
			kb.StoreLocal(b.vAcc[k], kb.CF0)
		}
		kb.ForU32(lane16, nChunks, kb.C16, func(ck ir.Val) {
			blk := kb.Shr(ck, kb.C3)
			q8 := kb.BitAnd(ck, kb.C7)
			bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c34))
			d := kb.UnpackFP16Low(c.smemU16(bOff))
			qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2))))
			var wVals [4]ir.Val
			for k := range uint32(4) {
				wVals[k] = kb.S32ToF32(kb.BitFieldSExtract(qsW, kb.U32(k*8), kb.C8))
			}
			xIdx := kb.IAdd(kb.Shl(blk, kb.C3), q8)
			for t := range uint32(4) {
				doOne := func() {
					xv := kb.LoadVec4F32(c.xAddrs[t], xIdx)
					bs := kb.FMul(wVals[0], kb.Extract(xv, 0))
					bs = kb.FMA(wVals[1], kb.Extract(xv, 1), bs)
					bs = kb.FMA(wVals[2], kb.Extract(xv, 2), bs)
					bs = kb.FMA(wVals[3], kb.Extract(xv, 3), bs)
					c.addAcc(t, kb.FMul(d, bs))
				}
				if t == 0 {
					doOne()
				} else {
					kb.If(kb.UGt(c.count, kb.U32(t)), doOne)
				}
			}
		})
		c.emitHalfReduceStore(kb.IAdd(rowPairBase, rHalf), isHalfLeader)
	})
}
