package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// BatchMultiExpertDownAccumV2Spec computes weighted Down+Accum across per-hit (T=1 & MTP) MoE experts.
// Supports Q2_0, IQ4_NL, Q5_0, Q8_0. Grid = (ceil(Rows/16), T, 1), localX = 128.
func BatchMultiExpertDownAccumV2Spec(downType gguf.TensorType) rdna4.KernelSpec {
	if downType == gguf.TypeQ2_0 {
		return BuildMoEMultiDownV2Q20RawSpec()
	}
	if downType == gguf.TypeIQ4_NL {
		return BuildMoEMultiDownV2IQ4NLRawSpec()
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MoE_MultiDownAccumV2_%d", downType), localX, moeV2ArgTypes, moeV2ArgOffs)
	b := newMoEMultiDownV2Builder(kb, downType)
	b.emit()
	return kb.Build()
}

type moeMultiDownV2Builder struct {
	kb                            *KB
	downType                      gguf.TensorType
	waveWords                     uint32
	smemW, smemLut                ir.SharedArray
	vTot0, vTot1, vLast0, vLast1  ir.LocalVar
	wgX, tokIdx, lid, lane, subID ir.Val
	batchT, rows, cols            ir.Val
}

func newMoEMultiDownV2Builder(kb *KB, downType gguf.TensorType) *moeMultiDownV2Builder {
	var waveWords uint32 = 184
	switch downType {
	case gguf.TypeQ5_0:
		waveWords = 224
	case gguf.TypeQ8_0:
		waveWords = 344
	}
	smemW := kb.DeclareSharedU32(4 * waveWords)
	var smemLut ir.SharedArray
	if downType == gguf.TypeIQ4_NL {
		smemLut = kb.DeclareSharedF32(16)
	}
	vTot0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vTot1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vLast0 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))
	vLast1 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))
	wgX := kb.WGIdX()
	tokIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	batchT := kb.ArgU32(6)
	rows := kb.ArgU32(7)
	cols := kb.ArgU32(8)
	if downType == gguf.TypeIQ4_NL {
		lutAddr := kb.ArgU64(4)
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutAddr, lid))
		})
		kb.WorkgroupBarrier()
	}
	return &moeMultiDownV2Builder{
		kb: kb, downType: downType, waveWords: waveWords,
		smemW: smemW, smemLut: smemLut,
		vTot0: vTot0, vTot1: vTot1, vLast0: vLast0, vLast1: vLast1,
		wgX: wgX, tokIdx: tokIdx, lid: lid, lane: lane, subID: subID,
		batchT: batchT, rows: rows, cols: cols,
	}
}

type moeMultiDownCtx struct {
	b                                        *moeMultiDownV2Builder
	rowWaveBase, planAddr, hidBaseAddr       ir.Val
	outAddr, subBase, startHit, endHit, shSc ir.Val
}

func (b *moeMultiDownV2Builder) emit() {
	kb := b.kb
	kb.If(kb.ULt(b.tokIdx, b.batchT), func() {
		rowWaveBase := kb.IAdd(kb.Shl(b.wgX, kb.C4), kb.Shl(b.subID, kb.C2))
		planAddr := kb.ArgU64(0)
		rangesAddr := kb.ArgU64(1)
		hidBaseAddr := kb.ArgU64(2)
		outAddr := kb.ArgU64(3)
		subBase := kb.IMul(b.subID, kb.U32(b.waveWords))
		rBase := kb.Shl(b.tokIdx, kb.C2)
		c := &moeMultiDownCtx{
			b: b, rowWaveBase: rowWaveBase, planAddr: planAddr, hidBaseAddr: hidBaseAddr,
			outAddr: outAddr, subBase: subBase,
			startHit: kb.LoadU32(rangesAddr, rBase),
			endHit:   kb.LoadU32(rangesAddr, kb.IAdd(rBase, kb.C1)),
			shSc:     kb.LoadF32(rangesAddr, kb.IAdd(rBase, kb.C2)),
		}
		switch b.downType {
		case gguf.TypeQ2_0:
			c.emitQ2_0()
		case gguf.TypeIQ4_NL:
			c.emitIQ4NL()
		case gguf.TypeQ5_0:
			c.emitQ5_0()
		case gguf.TypeQ8_0:
			c.emitQ8_0()
		}
	})
}

func (c *moeMultiDownCtx) smemU16(byteOff ir.Val) ir.Val {
	kb := c.b.kb
	w := kb.LoadShared(c.b.smemW, kb.IAdd(c.subBase, kb.Shr(byteOff, kb.C2)))
	return kb.BitFieldUExtract(w, kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3), kb.C16)
}

func (c *moeMultiDownCtx) smemU32Unaligned2(byteOff ir.Val) ir.Val {
	kb := c.b.kb
	wIdx := kb.IAdd(c.subBase, kb.Shr(byteOff, kb.C2))
	w0 := kb.LoadShared(c.b.smemW, wIdx)
	w1 := kb.LoadShared(c.b.smemW, kb.IAdd(wIdx, kb.C1))
	isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
	return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
}

func (c *moeMultiDownCtx) addTot(lv ir.LocalVar, delta ir.Val) {
	c.b.kb.StoreLocal(lv, c.b.kb.FAdd(c.b.kb.LoadLocal(lv), delta))
}

func (c *moeMultiDownCtx) emitPairStore(rHalf, isHalfLeader ir.Val) {
	b := c.b
	kb := b.kb
	for pairIdx := range uint32(2) {
		lv := b.vTot0
		if pairIdx == 1 {
			lv = b.vTot1
		}
		av := kb.LoadLocal(lv)
		s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
		s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
		s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
		s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
		row := kb.IAdd(c.rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf))
		kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, b.rows)), func() {
			outIdx := kb.IAdd(kb.IMul(b.tokIdx, b.rows), row)
			prev := kb.LoadF32(c.outAddr, outIdx)
			kb.StoreF32(c.outAddr, outIdx, kb.FMA(c.shSc, prev, s))
		})
	}
}

func (c *moeMultiDownCtx) emitQ2_0() {
	b := c.b
	kb := b.kb
	c18 := kb.U32(18)
	nb := kb.Shr(b.cols, kb.C6)
	rowBytesU32 := kb.IMul(nb, c18)
	quadWords := rowBytesU32
	nChunks := kb.Shl(nb, kb.C2)
	rQuad := kb.Shr(b.lane, kb.C3)
	lane8 := kb.BitAnd(b.lane, kb.C7)
	isQuadLeader := kb.IEq(lane8, kb.C0)
	rQuadByteOff := kb.IMul(rQuad, rowBytesU32)
	rowOff64 := kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32))

	kb.ForU32(c.startHit, c.endHit, kb.C1, func(h ir.Val) {
		pBase64 := kb.Shl(h, kb.C2)
		dAddr := kb.LoadU64(c.planAddr, kb.IAdd(pBase64, kb.C2))
		wF32 := kb.LoadF32(c.planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
		xAddr := kb.IAddU64(c.hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, b.cols)), kb.U64(4)))
		wBase := kb.IAddU64(dAddr, rowOff64)
		for wi := range uint32(5) {
			idx := kb.IAdd(b.lane, kb.U32(wi*32))
			kb.StoreShared(b.smemW, kb.IAdd(c.subBase, idx), kb.LoadU32(wBase, idx))
		}
		idxTail := kb.IAdd(b.lane, kb.U32(160))
		kb.If(kb.ULt(idxTail, quadWords), func() {
			kb.StoreShared(b.smemW, kb.IAdd(c.subBase, idxTail), kb.LoadU32(wBase, idxTail))
		})
		kb.SubgroupBarrier()
		dot := kb.ForU32Accum(lane8, nChunks, kb.C8, kb.CF0, func(ck, acc ir.Val) ir.Val {
			blk := kb.Shr(ck, kb.C2)
			q4 := kb.BitAnd(ck, kb.C3)
			bOff := kb.IAdd(rQuadByteOff, kb.IMul(blk, c18))
			d := kb.UnpackFP16Low(c.smemU16(bOff))
			qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
			xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C4), kb.Shl(q4, kb.C2))
			bs := kb.CF0
			for k := range uint32(4) {
				qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
				xv := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(k)))
				q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
				q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
				q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
				q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
				bs = kb.FMA(q0, kb.Extract(xv, 0), bs)
				bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
			}
			return kb.FMA(d, bs, acc)
		})
		c.addTot(b.vTot0, kb.FMul(wF32, dot))
	})
	av := kb.LoadLocal(b.vTot0)
	s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
	s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
	s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
	row := kb.IAdd(c.rowWaveBase, rQuad)
	kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, b.rows)), func() {
		outIdx := kb.IAdd(kb.IMul(b.tokIdx, b.rows), row)
		kb.StoreF32(c.outAddr, outIdx, kb.FMA(c.shSc, kb.LoadF32(c.outAddr, outIdx), s))
	})
}

func (c *moeMultiDownCtx) emitIQ4NL() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c0F := kb.U32(0x0F)
	nb := kb.Shr(b.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c18)
	nChunks := kb.Shl(nb, kb.C2)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
	rowOff64 := kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32))
	pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))
	remV4 := kb.ISub(kb.Shr(kb.Shr(rowBytesU32, kb.C1), kb.C2), kb.C32)

	kb.ForU32(c.startHit, c.endHit, kb.C1, func(h ir.Val) {
		pBase64 := kb.Shl(h, kb.C2)
		dAddr := kb.LoadU64(c.planAddr, kb.IAdd(pBase64, kb.C2))
		wF32 := kb.LoadF32(c.planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
		xAddr := kb.IAddU64(c.hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, b.cols)), kb.U64(4)))
		pair0Addr := kb.IAddU64(dAddr, rowOff64)
		pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)

		p0V4 := kb.LoadVec4U32NT(pair0Addr, b.lane)
		kb.If(kb.ULt(b.lane, remV4), func() {
			kb.StoreLocal(b.vLast0, kb.LoadVec4U32NT(pair0Addr, kb.IAdd(b.lane, kb.C32)))
		})
		storeV4 := func(v0 ir.Val, vL ir.LocalVar) {
			b0 := kb.IAdd(c.subBase, kb.Shl(b.lane, kb.C2))
			for wi := range uint32(4) {
				kb.StoreShared(b.smemW, kb.IAdd(b0, kb.U32(wi)), kb.Extract(v0, wi))
			}
			kb.If(kb.ULt(b.lane, remV4), func() {
				vl := kb.LoadLocal(vL)
				b1 := kb.IAdd(c.subBase, kb.Shl(kb.IAdd(b.lane, kb.C32), kb.C2))
				for wi := range uint32(4) {
					kb.StoreShared(b.smemW, kb.IAdd(b1, kb.U32(wi)), kb.Extract(vl, wi))
				}
			})
			kb.SubgroupBarrier()
		}
		storeV4(p0V4, b.vLast0)
		p1V4 := kb.LoadVec4U32NT(pair1Addr, b.lane)
		kb.If(kb.ULt(b.lane, remV4), func() {
			kb.StoreLocal(b.vLast1, kb.LoadVec4U32NT(pair1Addr, kb.IAdd(b.lane, kb.C32)))
		})
		evalHalf := func() ir.Val {
			return kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(ck, acc ir.Val) ir.Val {
				blk := kb.Shr(ck, kb.C2)
				q4 := kb.BitAnd(ck, kb.C3)
				bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c18))
				d := kb.UnpackFP16Low(c.smemU16(bOff))
				qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
				xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C3), q4)
				xvLo := kb.LoadVec4F32(xAddr, xBaseV4)
				xvHi := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C4))
				bs := kb.CF0
				for k := range uint32(4) {
					qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
					v0 := kb.LoadShared(b.smemLut, kb.BitAnd(qb, c0F))
					v1 := kb.LoadShared(b.smemLut, kb.Shr(qb, kb.C4))
					bs = kb.FMA(v0, kb.Extract(xvLo, k), bs)
					bs = kb.FMA(v1, kb.Extract(xvHi, k), bs)
				}
				return kb.FMA(d, bs, acc)
			})
		}
		c.addTot(b.vTot0, kb.FMul(wF32, evalHalf()))
		storeV4(p1V4, b.vLast1)
		c.addTot(b.vTot1, kb.FMul(wF32, evalHalf()))
	})
	c.emitPairStore(rHalf, isHalfLeader)
}

func (c *moeMultiDownCtx) emitQ5_0() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c22 := kb.U32(22)
	c0F := kb.U32(0x0F)
	cf16 := kb.F32(16.0)
	nb := kb.Shr(b.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c22)
	pairWords := kb.Shr(rowBytesU32, kb.C1)
	nChunks := kb.Shl(nb, kb.C2)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
	rowOff64 := kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32))
	pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

	kb.ForU32(c.startHit, c.endHit, kb.C1, func(h ir.Val) {
		pBase64 := kb.Shl(h, kb.C2)
		dAddr := kb.LoadU64(c.planAddr, kb.IAdd(pBase64, kb.C2))
		wF32 := kb.LoadF32(c.planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
		xAddr := kb.IAddU64(c.hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, b.cols)), kb.U64(4)))
		for pairIdx := range uint32(2) {
			pAddr := kb.IAddU64(dAddr, rowOff64)
			lv := b.vTot0
			if pairIdx == 1 {
				pAddr = kb.IAddU64(pAddr, pair2Off64)
				lv = b.vTot1
			}
			kb.ForU32(b.lane, pairWords, kb.C32, func(wi ir.Val) {
				kb.StoreShared(b.smemW, kb.IAdd(c.subBase, wi), kb.LoadU32(pAddr, wi))
			})
			kb.SubgroupBarrier()
			res := kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(ck, acc ir.Val) ir.Val {
				blk := kb.Shr(ck, kb.C2)
				q4 := kb.BitAnd(ck, kb.C3)
				bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c22))
				d := kb.UnpackFP16Low(c.smemU16(bOff))
				qh := c.smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
				qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
				jBase := kb.Shl(q4, kb.C2)
				xBaseV4 := kb.IAdd(kb.Shl(blk, kb.C3), q4)
				xvLo := kb.LoadVec4F32(xAddr, xBaseV4)
				xvHi := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C4))
				bs := kb.CF0
				for k := range uint32(4) {
					qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
					jk := kb.IAdd(jBase, kb.U32(k))
					xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
					xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
					w0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
					w1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					bs = kb.FMA(w0, kb.Extract(xvLo, k), bs)
					bs = kb.FMA(w1, kb.Extract(xvHi, k), bs)
				}
				return kb.FMA(d, bs, acc)
			})
			c.addTot(lv, kb.FMul(wF32, res))
		}
	})
	c.emitPairStore(rHalf, isHalfLeader)
}

func (c *moeMultiDownCtx) emitQ8_0() {
	b := c.b
	kb := b.kb
	c15 := kb.U32(15)
	c34 := kb.U32(34)
	nb := kb.Shr(b.cols, kb.C5)
	rowBytesU32 := kb.IMul(nb, c34)
	pairWords := kb.Shr(rowBytesU32, kb.C1)
	nChunks := kb.Shl(nb, kb.C3)
	rHalf := kb.Shr(b.lane, kb.C4)
	lane16 := kb.BitAnd(b.lane, c15)
	isHalfLeader := kb.IEq(lane16, kb.C0)
	rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
	rowOff64 := kb.IMulU64(kb.U32ToU64(c.rowWaveBase), kb.U32ToU64(rowBytesU32))
	pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

	kb.ForU32(c.startHit, c.endHit, kb.C1, func(h ir.Val) {
		pBase64 := kb.Shl(h, kb.C2)
		dAddr := kb.LoadU64(c.planAddr, kb.IAdd(pBase64, kb.C2))
		wF32 := kb.LoadF32(c.planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
		xAddr := kb.IAddU64(c.hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, b.cols)), kb.U64(4)))
		pair0Addr := kb.IAddU64(dAddr, rowOff64)
		pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)
		for pairIdx := range uint32(2) {
			pAddr := pair0Addr
			lv := b.vTot0
			if pairIdx == 1 {
				pAddr = pair1Addr
				lv = b.vTot1
			}
			kb.ForU32(b.lane, pairWords, kb.C32, func(idx ir.Val) {
				kb.StoreShared(b.smemW, kb.IAdd(c.subBase, idx), kb.LoadU32(pAddr, idx))
			})
			kb.SubgroupBarrier()
			res := kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(ck, acc ir.Val) ir.Val {
				blk := kb.Shr(ck, kb.C3)
				q8 := kb.BitAnd(ck, kb.C7)
				bOff := kb.IAdd(rHalfByteOff, kb.IMul(blk, c34))
				d := kb.UnpackFP16Low(c.smemU16(bOff))
				qsW := c.smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2))))
				xv := kb.LoadVec4F32(xAddr, kb.IAdd(kb.Shl(blk, kb.C3), q8))
				bs := kb.CF0
				for k := range uint32(4) {
					bs = kb.FMA(kb.S32ToF32(kb.BitFieldSExtract(qsW, kb.U32(k*8), kb.C8)), kb.Extract(xv, k), bs)
				}
				return kb.FMA(d, bs, acc)
			})
			c.addTot(lv, kb.FMul(wF32, res))
		}
	})
	c.emitPairStore(rHalf, isHalfLeader)
}
