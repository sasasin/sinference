package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// BatchHitPlanEntry is a 32-byte GPU-readable descriptor for one VRAM-hit MoE expert in a batched verify window.
type BatchHitPlanEntry struct {
	BDAGate  uint64
	BDAUp    uint64
	BDADown  uint64
	Weight   float32
	TokenIdx uint32
}

// BatchTokenRange holds the [StartHit, EndHit) slice in the flat BatchHitPlanEntry array + SharedScale for one token t.
type BatchTokenRange struct {
	StartHit    uint32
	EndHit      uint32
	SharedScale float32
	Pad         uint32
}

// UniqueExpertPlanEntry is a 64-byte descriptor grouping up to 4 tokens in a batch that share the same VRAM-resident MoE expert.
type UniqueExpertPlanEntry struct {
	BDAGate uint64    // off 0
	BDAUp   uint64    // off 8
	BDADown uint64    // off 16
	Count   uint32    // off 24 (1..4)
	Pad     uint32    // off 28
	TokIdx  [4]uint32 // off 32
	HidSlot [4]uint32 // off 48
}

// HitReduceEntry is an 8-byte descriptor mapping one token's expert hit to its HidSlot in scExpDownTmp and router Weight.
type HitReduceEntry struct {
	HidSlot uint32
	Weight  float32
}

// BatchMultiExpertPushConst is the 64-byte kernarg block for BatchUnique/MultiExpert GateUpSwiGLU & Down kernels.
type BatchMultiExpertPushConst struct {
	PlanAddr   uint64 // off 0
	RangesAddr uint64 // off 8
	XAddr      uint64 // off 16
	OutAddr    uint64 // off 24
	LutAddr    uint64 // off 32
	Lut2Addr   uint64 // off 40
	TotalHits  uint32 // off 48 (0xFFFFFFFF -> read from RangesAddr[0 or 1])
	Rows       uint32 // off 52
	Cols       uint32 // off 56
	Pad        uint32 // off 60
}

var (
	moeV2ArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	moeV2ArgOffs = []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
)

// BatchUniqueExpertGateUpSwiGLUV2Spec fuses Gate + Up + SwiGLU across deduplicated VRAM-hit experts (up to 4 tokens/expert).
// Grid = (ceil(Rows/4), NumUnique or Indirect, 1), localX = 128.
func BatchUniqueExpertGateUpSwiGLUV2Spec(gateType gguf.TensorType) rdna4.KernelSpec {
	return batchGateUpV2Core(gateType, true)
}

// BatchMultiExpertGateUpSwiGLUV2Spec fuses Gate + Up + SwiGLU across per-hit (T=1 & MTP) MoE experts.
// Grid = (ceil(Rows/4), TotalHits or Indirect, 1), localX = 128.
func BatchMultiExpertGateUpSwiGLUV2Spec(gateType gguf.TensorType) rdna4.KernelSpec {
	return batchGateUpV2Core(gateType, false)
}

func batchGateUpV2Core(gateType gguf.TensorType, uniqueMode bool) rdna4.KernelSpec {
	if gateType == gguf.TypeIQ2_S {
		return BuildMoEGateUpV2IQ2SRawSpec(uniqueMode)
	}
	if gateType == gguf.TypeIQ2_XXS {
		return BuildMoEGateUpV2IQ2XXSRawSpec(uniqueMode)
	}
	const localX = 128
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	kb := NewKB(fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gateType), localX, moeV2ArgTypes, moeV2ArgOffs)
	b := newMoEGateUpV2Builder(kb, gateType, uniqueMode, maxK)
	b.emit()
	return kb.Build()
}

type moeGateUpV2Builder struct {
	kb                                      *KB
	gateType                                gguf.TensorType
	uniqueMode                              bool
	maxK                                    int
	halfWords                               uint32
	smemW, smemSign, smemSign16, smemLutF32 ir.SharedArray
	vUniq                                   ir.LocalVar
	vG, vU                                  [4]ir.LocalVar
	wgX, uIdx, lid, lane, subID, numUnique  ir.Val
}

func moeGateUpHalfWords(gateType gguf.TensorType) uint32 {
	switch gateType {
	case gguf.TypeQ2_0:
		return 720
	case gguf.TypeIQ2_XXS:
		return 660
	case gguf.TypeIQ4_NL:
		return 720
	case gguf.TypeQ8_0:
		return 1360
	default:
		return 820
	}
}

func newMoEGateUpV2Builder(kb *KB, gateType gguf.TensorType, uniqueMode bool, maxK int) *moeGateUpV2Builder {
	halfWords := moeGateUpHalfWords(gateType)
	smemW := kb.DeclareSharedU32(2 * halfWords)
	var smemSign, smemSign16, smemLutF32 ir.SharedArray
	switch gateType {
	case gguf.TypeIQ2_S:
		smemSign16 = kb.DeclareSharedVec2U32(16)
	case gguf.TypeIQ2_XXS:
		smemSign = kb.DeclareSharedVec4U32(128)
	case gguf.TypeIQ4_NL:
		smemLutF32 = kb.DeclareSharedF32(16)
	}
	vUniq := kb.DeclareLocal(ir.TU32, kb.C0)
	var vG, vU [4]ir.LocalVar
	for k := 0; k < maxK; k++ {
		vG[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
		vU[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.ArgU32(6)
	kb.StoreLocal(vUniq, numUniqPC)
	kb.If(kb.IEq(numUniqPC, kb.U32(0xFFFFFFFF)), func() {
		cntIdx := kb.C0
		if uniqueMode {
			cntIdx = kb.C1
		}
		kb.StoreLocal(vUniq, kb.LoadU32(kb.ArgU64(1), cntIdx))
	})
	return &moeGateUpV2Builder{
		kb: kb, gateType: gateType, uniqueMode: uniqueMode, maxK: maxK, halfWords: halfWords,
		smemW: smemW, smemSign: smemSign, smemSign16: smemSign16, smemLutF32: smemLutF32,
		vUniq: vUniq, vG: vG, vU: vU,
		wgX: wgX, uIdx: uIdx, lid: lid, lane: lane, subID: subID, numUnique: kb.LoadLocal(vUniq),
	}
}

type moeGateUpCtx struct {
	b                                      *moeGateUpV2Builder
	rows, cols, outAddr, lutAddr           ir.Val
	count                                  ir.Val
	xTokAddrs, hidSlot                     [4]ir.Val
	cHalfW, c128, totalV4, wgRow0, remRows ir.Val
	rowWords, gV4Addr, uV4Addr             ir.Val
	subBaseG, subBaseU                     ir.Val
}

func (b *moeGateUpV2Builder) emit() {
	kb := b.kb
	kb.If(kb.ULt(b.uIdx, b.numUnique), func() {
		c := b.initCtx()
		c.preloadWeights()
		c.subBaseG = kb.IMul(b.subID, c.rowWords)
		c.subBaseU = kb.IAdd(c.cHalfW, c.subBaseG)
		row := kb.IAdd(c.wgRow0, b.subID)
		kb.If(kb.ULt(row, c.rows), func() {
			for k := 0; k < b.maxK; k++ {
				kb.StoreLocal(b.vG[k], kb.CF0)
				kb.StoreLocal(b.vU[k], kb.CF0)
			}
			c.emitBody()
			c.emitStore(row)
		})
	})
}

func (b *moeGateUpV2Builder) initCtx() *moeGateUpCtx {
	kb := b.kb
	rows := kb.ArgU32(7)
	cols := kb.ArgU32(8)
	planAddr := kb.ArgU64(0)
	xBaseAddr := kb.ArgU64(2)
	outAddr := kb.ArgU64(3)
	lutAddr := kb.ArgU64(4)
	lut2Addr := kb.ArgU64(5)

	var gBaseAddr, uBaseAddr, count ir.Val
	var xTokAddrs, hidSlot [4]ir.Val
	if b.uniqueMode {
		pBase64 := kb.Shl(b.uIdx, kb.C3)
		pBase32 := kb.Shl(b.uIdx, kb.C4)
		gBaseAddr = kb.LoadU64(planAddr, pBase64)
		uBaseAddr = kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C1))
		count = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(6)))
		for k := range uint32(4) {
			tok := kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(8+k)))
			hidSlot[k] = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(12+k)))
			xTokAddrs[k] = kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U64(4)))
		}
	} else {
		pBase64 := kb.Shl(b.uIdx, kb.C2)
		gBaseAddr = kb.LoadU64(planAddr, pBase64)
		uBaseAddr = kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C1))
		tok := kb.LoadU32(planAddr, kb.IAdd(kb.Shl(b.uIdx, kb.C3), kb.C7))
		hidSlot[0] = b.uIdx
		xTokAddrs[0] = kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U64(4)))
	}

	cHalfW := kb.U32(b.halfWords)
	c128 := kb.U32(128)
	wgRow0 := kb.Shl(b.wgX, kb.C2)
	remR := kb.ISub(rows, wgRow0)
	remRows := kb.Select(kb.UGt(remR, kb.C4), kb.C4, remR)
	rowWords := moeGateUpRowWords(kb, b.gateType, cols)
	rowBytes := kb.IMulU64(kb.U32ToU64(rowWords), kb.U64(4))
	totalV4 := kb.Shr(kb.IMul(remRows, rowWords), kb.C2)
	wgByteOff := kb.IMulU64(kb.U32ToU64(wgRow0), rowBytes)
	gV4Addr := kb.IAddU64(gBaseAddr, wgByteOff)
	uV4Addr := kb.IAddU64(uBaseAddr, wgByteOff)
	b.initLUT(lutAddr, lut2Addr)
	return &moeGateUpCtx{
		b: b, rows: rows, cols: cols, outAddr: outAddr, lutAddr: lutAddr,
		count: count, xTokAddrs: xTokAddrs, hidSlot: hidSlot,
		cHalfW: cHalfW, c128: c128, totalV4: totalV4,
		wgRow0: wgRow0, remRows: remRows, rowWords: rowWords,
		gV4Addr: gV4Addr, uV4Addr: uV4Addr,
	}
}

func moeGateUpRowWords(kb *KB, gateType gguf.TensorType, cols ir.Val) ir.Val {
	c9 := kb.U32(9)
	switch gateType {
	case gguf.TypeQ2_0:
		return kb.IMul(kb.Shr(cols, c9), kb.U32(36))
	case gguf.TypeIQ2_XXS:
		return kb.IMul(kb.Shr(cols, c9), kb.U32(33))
	case gguf.TypeIQ4_NL:
		return kb.IMul(kb.Shr(cols, kb.C6), c9)
	case gguf.TypeQ8_0:
		return kb.IMul(kb.Shr(cols, kb.C6), kb.U32(17))
	default:
		return kb.IMul(kb.Shr(cols, c9), kb.U32(41))
	}
}

func (b *moeGateUpV2Builder) initLUT(lutAddr, lut2Addr ir.Val) {
	kb := b.kb
	switch b.gateType {
	case gguf.TypeIQ2_S:
		kb.If(kb.ULt(b.lid, kb.C16), func() {
			w0 := kb.BitOr(kb.Shl(kb.BitAnd(b.lid, kb.C1), kb.U32(15)), kb.Shl(kb.BitAnd(b.lid, kb.C2), kb.U32(30)))
			w1 := kb.BitOr(kb.Shl(kb.BitAnd(b.lid, kb.C4), kb.U32(13)), kb.Shl(kb.BitAnd(b.lid, kb.C8), kb.U32(28)))
			kb.StoreShared(b.smemSign16, b.lid, kb.ConstructVec2U32(w0, w1))
		})
	case gguf.TypeIQ2_XXS:
		kb.StoreShared(b.smemSign, b.lid, kb.LoadVec4U32(lut2Addr, b.lid))
	case gguf.TypeIQ4_NL:
		kb.If(kb.ULt(b.lid, kb.C16), func() {
			kb.StoreShared(b.smemLutF32, b.lid, kb.LoadS8AsF32(lutAddr, b.lid))
		})
		kb.WorkgroupBarrier()
	}
}

func (c *moeGateUpCtx) storeV4ToSmem(base, vIdx, v4 ir.Val) {
	kb := c.b.kb
	wBase := kb.IAdd(base, kb.Shl(vIdx, kb.C2))
	kb.StoreShared(c.b.smemW, wBase, kb.Extract(v4, 0))
	kb.StoreShared(c.b.smemW, kb.IAdd(wBase, kb.C1), kb.Extract(v4, 1))
	kb.StoreShared(c.b.smemW, kb.IAdd(wBase, kb.C2), kb.Extract(v4, 2))
	kb.StoreShared(c.b.smemW, kb.IAdd(wBase, kb.C3), kb.Extract(v4, 3))
}

func (c *moeGateUpCtx) preloadWeights() {
	b := c.b
	if b.gateType == gguf.TypeQ8_0 || b.gateType == gguf.TypeIQ4_NL {
		return
	}
	kb := b.kb
	iv1 := kb.IAdd(b.lid, c.c128)
	ok0 := kb.ULt(b.lid, c.totalV4)
	ok1 := kb.ULt(iv1, c.totalV4)
	s0 := kb.Select(ok0, b.lid, kb.C0)
	s1 := kb.Select(ok1, iv1, kb.C0)
	g0 := kb.LoadVec4U32NT(c.gV4Addr, s0)
	u0 := kb.LoadVec4U32NT(c.uV4Addr, s0)
	g1 := kb.LoadVec4U32NT(c.gV4Addr, s1)
	u1 := kb.LoadVec4U32NT(c.uV4Addr, s1)
	kb.If(ok0, func() {
		c.storeV4ToSmem(kb.C0, b.lid, g0)
		c.storeV4ToSmem(c.cHalfW, b.lid, u0)
	})
	kb.If(ok1, func() {
		c.storeV4ToSmem(kb.C0, iv1, g1)
		c.storeV4ToSmem(c.cHalfW, iv1, u1)
	})
	kb.WorkgroupBarrier()
}

func (c *moeGateUpCtx) smemU8At(base, byteOff ir.Val) ir.Val {
	kb := c.b.kb
	w := kb.LoadShared(c.b.smemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
	return kb.BitFieldUExtract(w, kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3), kb.C8)
}

func (c *moeGateUpCtx) smemU16At(base, byteOff ir.Val) ir.Val {
	kb := c.b.kb
	w := kb.LoadShared(c.b.smemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
	return kb.BitFieldUExtract(w, kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3), kb.C16)
}

func (c *moeGateUpCtx) smemU32Unaligned2At(base, byteOff ir.Val) ir.Val {
	kb := c.b.kb
	wIdx := kb.IAdd(base, kb.Shr(byteOff, kb.C2))
	w0 := kb.LoadShared(c.b.smemW, wIdx)
	w1 := kb.LoadShared(c.b.smemW, kb.IAdd(wIdx, kb.C1))
	isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
	return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
}

func (c *moeGateUpCtx) addVar(lv ir.LocalVar, delta ir.Val) {
	c.b.kb.StoreLocal(lv, c.b.kb.FAdd(c.b.kb.LoadLocal(lv), delta))
}

func (c *moeGateUpCtx) emitBody() {
	switch c.b.gateType {
	case gguf.TypeQ2_0:
		c.emitQ2_0()
	case gguf.TypeIQ4_NL:
		c.emitIQ4NL()
	case gguf.TypeQ8_0:
		c.emitQ8_0()
	default:
		c.emitIQ2Pair()
	}
}

func (c *moeGateUpCtx) emitQ2_0() {
	b := c.b
	kb := b.kb
	c18 := kb.U32(18)
	c36 := kb.U32(36)
	nb := kb.Shr(c.cols, kb.C6)
	nChunks8 := kb.Shr(nb, kb.C3)
	bLocal := kb.Shr(b.lane, kb.C2)
	q4 := kb.BitAnd(b.lane, kb.C3)
	bOff := kb.IMul(bLocal, c18)
	qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))

	kb.ForU32(kb.C0, nChunks8, kb.C1, func(cIdx ir.Val) {
		cOffW := kb.IMul(cIdx, c36)
		gC := kb.IAdd(c.subBaseG, cOffW)
		uC := kb.IAdd(c.subBaseU, cOffW)
		dG := kb.UnpackFP16Low(c.smemU16At(gC, bOff))
		dU := kb.UnpackFP16Low(c.smemU16At(uC, bOff))
		qsG := c.smemU32Unaligned2At(gC, qsOff)
		qsU := c.smemU32Unaligned2At(uC, qsOff)
		var wG, wU [16]ir.Val
		for k := range uint32(4) {
			sh := kb.U32(k * 8)
			qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
			qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
			wG[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbG, kb.C3)), kb.CF1)
			wG[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C2), kb.C3)), kb.CF1)
			wG[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C4), kb.C3)), kb.CF1)
			wG[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C6), kb.C3)), kb.CF1)
			wU[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbU, kb.C3)), kb.CF1)
			wU[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C2), kb.C3)), kb.CF1)
			wU[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C4), kb.C3)), kb.CF1)
			wU[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C6), kb.C3)), kb.CF1)
		}
		bGlob := kb.IAdd(kb.Shl(cIdx, kb.C3), bLocal)
		xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C4), kb.Shl(q4, kb.C2))
		for t := uint32(0); t < uint32(b.maxK); t++ {
			dotOne := func() {
				bsG, bsU := kb.CF0, kb.CF0
				for k := range uint32(4) {
					xv := kb.LoadVec4F32(c.xTokAddrs[t], kb.IAdd(xBaseV4, kb.U32(k)))
					x0, x1, x2, x3 := kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
					bsG = kb.FMA(wG[k*4+0], x0, bsG)
					bsG = kb.FMA(wG[k*4+1], x1, bsG)
					bsG = kb.FMA(wG[k*4+2], x2, bsG)
					bsG = kb.FMA(wG[k*4+3], x3, bsG)
					bsU = kb.FMA(wU[k*4+0], x0, bsU)
					bsU = kb.FMA(wU[k*4+1], x1, bsU)
					bsU = kb.FMA(wU[k*4+2], x2, bsU)
					bsU = kb.FMA(wU[k*4+3], x3, bsU)
				}
				c.addVar(b.vG[t], kb.FMul(dG, bsG))
				c.addVar(b.vU[t], kb.FMul(dU, bsU))
			}
			if t == 0 {
				dotOne()
			} else {
				kb.If(kb.UGt(c.count, kb.U32(t)), dotOne)
			}
		}
	})
}

func (c *moeGateUpCtx) emitIQ4NL() {
	b := c.b
	kb := b.kb
	c18 := kb.U32(18)
	c0F := kb.U32(0x0F)
	nbHalf := kb.Shr(c.cols, kb.C6)
	halfRowW := kb.Shr(c.rowWords, kb.C1)
	halfRowV4 := kb.Shr(halfRowW, kb.C2)
	rowV4 := kb.Shr(c.rowWords, kb.C2)
	nChunksHalf := kb.Shl(nbHalf, kb.C2)
	subBaseGH := kb.IMul(b.subID, halfRowW)
	subBaseUH := kb.IAdd(c.cHalfW, subBaseGH)
	laneRow := kb.Shr(b.lid, kb.C5)
	laneInRow := kb.BitAnd(b.lid, kb.U32(31))

	kb.ForU32(kb.C0, kb.C2, kb.C1, func(pass ir.Val) {
		passV4Off := kb.IMul(pass, halfRowV4)
		src0 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, laneInRow))
		dst0 := kb.IAdd(kb.IMul(laneRow, halfRowV4), laneInRow)
		c.storeV4ToSmem(kb.C0, dst0, kb.LoadVec4U32NT(c.gV4Addr, src0))
		c.storeV4ToSmem(c.cHalfW, dst0, kb.LoadVec4U32NT(c.uV4Addr, src0))
		j1 := kb.IAdd(laneInRow, kb.C32)
		kb.If(kb.ULt(j1, halfRowV4), func() {
			src1 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, j1))
			dst1 := kb.IAdd(kb.IMul(laneRow, halfRowV4), j1)
			c.storeV4ToSmem(kb.C0, dst1, kb.LoadVec4U32NT(c.gV4Addr, src1))
			c.storeV4ToSmem(c.cHalfW, dst1, kb.LoadVec4U32NT(c.uV4Addr, src1))
		})
		kb.SubgroupBarrier()

		bPassOff := kb.IMul(pass, nbHalf)
		kb.ForU32(b.lane, nChunksHalf, kb.C32, func(ck ir.Val) {
			blk := kb.Shr(ck, kb.C2)
			q4 := kb.BitAnd(ck, kb.C3)
			bOff := kb.IMul(blk, c18)
			qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))
			dG := kb.UnpackFP16Low(c.smemU16At(subBaseGH, bOff))
			dU := kb.UnpackFP16Low(c.smemU16At(subBaseUH, bOff))
			qsG := c.smemU32Unaligned2At(subBaseGH, qsOff)
			qsU := c.smemU32Unaligned2At(subBaseUH, qsOff)
			bGlob := kb.IAdd(bPassOff, blk)
			xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C3), q4)
			var gLo, gHi, uLo, uHi [4]ir.Val
			for k := range uint32(4) {
				sh := kb.U32(k * 8)
				qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
				qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
				gLo[k] = kb.LoadShared(b.smemLutF32, kb.BitAnd(qbG, c0F))
				gHi[k] = kb.LoadShared(b.smemLutF32, kb.Shr(qbG, kb.C4))
				uLo[k] = kb.LoadShared(b.smemLutF32, kb.BitAnd(qbU, c0F))
				uHi[k] = kb.LoadShared(b.smemLutF32, kb.Shr(qbU, kb.C4))
			}
			c.emitIQ4NLTokens(xBaseV4, dG, dU, iq4nlNibVals{gLo, gHi, uLo, uHi})
		})
		kb.SubgroupBarrier()
	})
}

type iq4nlNibVals struct {
	gLo, gHi, uLo, uHi [4]ir.Val
}

func (c *moeGateUpCtx) emitIQ4NLTokens(xBaseV4, dG, dU ir.Val, w iq4nlNibVals) {
	b := c.b
	kb := b.kb
	for t := uint32(0); t < uint32(b.maxK); t++ {
		dotOne := func() {
			xvLo := kb.LoadVec4F32(c.xTokAddrs[t], xBaseV4)
			xvHi := kb.LoadVec4F32(c.xTokAddrs[t], kb.IAdd(xBaseV4, kb.C4))
			bsG, bsU := kb.CF0, kb.CF0
			for k := range uint32(4) {
				xLo, xHi := kb.Extract(xvLo, k), kb.Extract(xvHi, k)
				bsG = kb.FMA(w.gLo[k], xLo, bsG)
				bsG = kb.FMA(w.gHi[k], xHi, bsG)
				bsU = kb.FMA(w.uLo[k], xLo, bsU)
				bsU = kb.FMA(w.uHi[k], xHi, bsU)
			}
			c.addVar(b.vG[t], kb.FMul(dG, bsG))
			c.addVar(b.vU[t], kb.FMul(dU, bsU))
		}
		if t == 0 {
			dotOne()
		} else {
			kb.If(kb.UGt(c.count, kb.U32(t)), dotOne)
		}
	}
}

func (c *moeGateUpCtx) emitQ8_0() {
	b := c.b
	kb := b.kb
	c34 := kb.U32(34)
	nbHalf := kb.Shr(c.cols, kb.C6)
	halfRowW := kb.Shr(c.rowWords, kb.C1)
	halfRowV4 := kb.Shr(halfRowW, kb.C2)
	rowV4 := kb.Shr(c.rowWords, kb.C2)
	nChunksHalf := kb.Shl(nbHalf, kb.C3)
	subBaseGH := kb.IMul(b.subID, halfRowW)
	subBaseUH := kb.IAdd(c.cHalfW, subBaseGH)
	laneRow := kb.Shr(b.lid, kb.C5)
	laneInRow := kb.BitAnd(b.lid, kb.U32(31))

	kb.ForU32(kb.C0, kb.C2, kb.C1, func(pass ir.Val) {
		passV4Off := kb.IMul(pass, halfRowV4)
		kb.ForU32(laneInRow, halfRowV4, kb.C32, func(jv ir.Val) {
			kb.If(kb.ULt(laneRow, c.remRows), func() {
				srcV4 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, jv))
				dstV4 := kb.IAdd(kb.IMul(laneRow, halfRowV4), jv)
				c.storeV4ToSmem(kb.C0, dstV4, kb.LoadVec4U32NT(c.gV4Addr, srcV4))
				c.storeV4ToSmem(c.cHalfW, dstV4, kb.LoadVec4U32NT(c.uV4Addr, srcV4))
			})
		})
		kb.SubgroupBarrier()

		bPassOff := kb.IMul(pass, nbHalf)
		kb.ForU32(b.lane, nChunksHalf, kb.C32, func(ck ir.Val) {
			blk := kb.Shr(ck, kb.C3)
			q8 := kb.BitAnd(ck, kb.C7)
			bOff := kb.IMul(blk, c34)
			qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2)))
			dG := kb.UnpackFP16Low(c.smemU16At(subBaseGH, bOff))
			dU := kb.UnpackFP16Low(c.smemU16At(subBaseUH, bOff))
			qsG := c.smemU32Unaligned2At(subBaseGH, qsOff)
			qsU := c.smemU32Unaligned2At(subBaseUH, qsOff)
			bGlob := kb.IAdd(bPassOff, blk)
			xIdx := kb.IAdd(kb.Shl(bGlob, kb.C3), q8)
			var wG, wU [4]ir.Val
			for k := range uint32(4) {
				sh := kb.U32(k * 8)
				wG[k] = kb.S32ToF32(kb.BitFieldSExtract(qsG, sh, kb.C8))
				wU[k] = kb.S32ToF32(kb.BitFieldSExtract(qsU, sh, kb.C8))
			}
			c.emitQ8Tokens(xIdx, dG, dU, wG, wU)
		})
		kb.SubgroupBarrier()
	})
}

func (c *moeGateUpCtx) emitQ8Tokens(xIdx, dG, dU ir.Val, wG, wU [4]ir.Val) {
	b := c.b
	kb := b.kb
	for t := uint32(0); t < uint32(b.maxK); t++ {
		dotOne := func() {
			xv := kb.LoadVec4F32(c.xTokAddrs[t], xIdx)
			bsG, bsU := kb.CF0, kb.CF0
			for k := range uint32(4) {
				xk := kb.Extract(xv, k)
				bsG = kb.FMA(wG[k], xk, bsG)
				bsU = kb.FMA(wU[k], xk, bsU)
			}
			c.addVar(b.vG[t], kb.FMul(dG, bsG))
			c.addVar(b.vU[t], kb.FMul(dU, bsU))
		}
		if t == 0 {
			dotOne()
		} else {
			kb.If(kb.UGt(c.count, kb.U32(t)), dotOne)
		}
	}
}

func (c *moeGateUpCtx) emitIQ2Pair() {
	b := c.b
	kb := b.kb
	nb := kb.Shr(c.cols, kb.C8)
	nPairs := kb.Shr(nb, kb.C1)
	ib32 := kb.Shr(b.lane, kb.C2)
	l := kb.BitAnd(b.lane, kb.C3)
	xLaneV4 := kb.Shl(b.lane, kb.C1)

	var pairWords, blkBytes uint32
	if b.gateType == gguf.TypeIQ2_XXS {
		pairWords, blkBytes = 33, 66
	} else {
		pairWords, blkBytes = 41, 82
	}
	cPairW := kb.U32(pairWords)
	cBlkB := kb.U32(blkBytes)
	c64 := kb.U32(64)

	var sQsW, sQsB, sQhW, sQhB [2]ir.Val
	var sQhShift, sIsHiHalf, sC0F, sC300, c20 ir.Val
	if b.gateType == gguf.TypeIQ2_S {
		sC0F = kb.U32(0x0F)
		sC300 = kb.U32(0x300)
		c20 = kb.U32(20)
		sIsHiHalf = kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
		sQhShift = kb.ISub(kb.C8, kb.Shl(l, kb.C1))
		for bi, bo := range [2]uint32{0, 82} {
			qsOff := kb.IAdd(kb.U32(bo+2), b.lane)
			sQsW[bi] = kb.Shr(qsOff, kb.C2)
			sQsB[bi] = kb.Shl(kb.BitAnd(qsOff, kb.C3), kb.C3)
			qhOff := kb.IAdd(kb.U32(bo+66), ib32)
			sQhW[bi] = kb.Shr(qhOff, kb.C2)
			sQhB[bi] = kb.Shl(kb.BitAnd(qhOff, kb.C3), kb.C3)
		}
	}

	decodeMeta := func(smemBase, bOff ir.Val, bi int) (ir.Val, ir.Val, ir.Val) {
		if b.gateType == gguf.TypeIQ2_XXS {
			d := kb.UnpackFP16Low(c.smemU16At(smemBase, bOff))
			subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
			gIdx := c.smemU8At(smemBase, kb.IAdd(subOff, l))
			aux1 := c.smemU32Unaligned2At(smemBase, kb.IAdd(subOff, kb.C4))
			db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, kb.U32(28))))), kb.CFQuarter)
			sIdx := kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.U32(127))
			return db, gIdx, sIdx
		}
		var d ir.Val
		if bi == 0 {
			d = kb.UnpackFP16Low(kb.LoadShared(b.smemW, smemBase))
		} else {
			d = kb.UnpackFP16High(kb.LoadShared(b.smemW, kb.IAdd(smemBase, c20)))
		}
		qsIdx := kb.IAdd(smemBase, sQsW[bi])
		qsB := kb.BitFieldUExtract(kb.LoadShared(b.smemW, qsIdx), sQsB[bi], kb.C8)
		sIdx := kb.BitFieldUExtract(kb.LoadShared(b.smemW, kb.IAdd(qsIdx, kb.C8)), sQsB[bi], kb.C8)
		qhIdx := kb.IAdd(smemBase, sQhW[bi])
		qhB := kb.BitFieldUExtract(kb.LoadShared(b.smemW, qhIdx), sQhB[bi], kb.C8)
		scB := kb.BitFieldUExtract(kb.LoadShared(b.smemW, kb.IAdd(qhIdx, kb.C2)), sQhB[bi], kb.C8)
		scNib := kb.Select(sIsHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, sC0F))
		db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
		return db, kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, sQhShift), sC300)), sIdx
	}

	evalPairBlock := func(gBase, uBase, bOff, xIdx ir.Val, bi int) {
		dbG, gIdxG, sIdxG := decodeMeta(gBase, bOff, bi)
		dbU, gIdxU, sIdxU := decodeMeta(uBase, bOff, bi)
		g4G := kb.LoadVec4U32(c.lutAddr, gIdxG)
		g4U := kb.LoadVec4U32(c.lutAddr, gIdxU)
		xv0_0 := kb.LoadVec4F32(c.xTokAddrs[0], xIdx)
		xv1_0 := kb.LoadVec4F32(c.xTokAddrs[0], kb.IAdd(xIdx, kb.C1))
		wG, wU := c.unpackIQ2Weights(g4G, g4U, sIdxG, sIdxU, sC0F)
		c.dotIQ2Pair(0, iq2PairDotArgs{dbG, dbU, wG, wU, xv0_0, xv1_0})
		for t := uint32(1); t < uint32(b.maxK); t++ {
			kb.If(kb.UGt(c.count, kb.U32(t)), func() {
				xv0 := kb.LoadVec4F32(c.xTokAddrs[t], xIdx)
				xv1 := kb.LoadVec4F32(c.xTokAddrs[t], kb.IAdd(xIdx, kb.C1))
				c.dotIQ2Pair(t, iq2PairDotArgs{dbG, dbU, wG, wU, xv0, xv1})
			})
		}
	}

	kb.ForU32(kb.C0, nPairs, kb.C1, func(p ir.Val) {
		pOffW := kb.IMul(p, cPairW)
		gP := kb.IAdd(c.subBaseG, pOffW)
		uP := kb.IAdd(c.subBaseU, pOffW)
		b0 := kb.Shl(p, kb.C1)
		x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
		x1Idx := kb.IAdd(x0Idx, c64)
		evalPairBlock(gP, uP, kb.C0, x0Idx, 0)
		evalPairBlock(gP, uP, cBlkB, x1Idx, 1)
	})
}

func (c *moeGateUpCtx) unpackIQ2Weights(g4G, g4U, sIdxG, sIdxU, sC0F ir.Val) (wG, wU [8]ir.Val) {
	b := c.b
	kb := b.kb
	var smG, smU [4]ir.Val
	if b.gateType == gguf.TypeIQ2_S {
		loG := kb.LoadShared(b.smemSign16, kb.BitAnd(sIdxG, sC0F))
		hiG := kb.LoadShared(b.smemSign16, kb.Shr(sIdxG, kb.C4))
		loU := kb.LoadShared(b.smemSign16, kb.BitAnd(sIdxU, sC0F))
		hiU := kb.LoadShared(b.smemSign16, kb.Shr(sIdxU, kb.C4))
		smG = [4]ir.Val{kb.Extract(loG, 0), kb.Extract(loG, 1), kb.Extract(hiG, 0), kb.Extract(hiG, 1)}
		smU = [4]ir.Val{kb.Extract(loU, 0), kb.Extract(loU, 1), kb.Extract(hiU, 0), kb.Extract(hiU, 1)}
	} else {
		sm4G := kb.LoadShared(b.smemSign, sIdxG)
		sm4U := kb.LoadShared(b.smemSign, sIdxU)
		for wi := range uint32(4) {
			smG[wi] = kb.Extract(sm4G, wi)
			smU[wi] = kb.Extract(sm4U, wi)
		}
	}
	for wi := range uint32(4) {
		pg := kb.BitXor(kb.Extract(g4G, wi), smG[wi])
		wG[wi*2+0] = kb.UnpackFP16Low(pg)
		wG[wi*2+1] = kb.UnpackFP16High(pg)
		pu := kb.BitXor(kb.Extract(g4U, wi), smU[wi])
		wU[wi*2+0] = kb.UnpackFP16Low(pu)
		wU[wi*2+1] = kb.UnpackFP16High(pu)
	}
	return wG, wU
}

type iq2PairDotArgs struct {
	dbG, dbU ir.Val
	wG, wU   [8]ir.Val
	xv0, xv1 ir.Val
}

func (c *moeGateUpCtx) dotIQ2Pair(t uint32, a iq2PairDotArgs) {
	kb := c.b.kb
	x0, x1, x2, x3 := kb.Extract(a.xv0, 0), kb.Extract(a.xv0, 1), kb.Extract(a.xv0, 2), kb.Extract(a.xv0, 3)
	x4, x5, x6, x7 := kb.Extract(a.xv1, 0), kb.Extract(a.xv1, 1), kb.Extract(a.xv1, 2), kb.Extract(a.xv1, 3)
	sG := kb.FMul(a.wG[0], x0)
	sG = kb.FMA(a.wG[1], x1, sG)
	sG = kb.FMA(a.wG[2], x2, sG)
	sG = kb.FMA(a.wG[3], x3, sG)
	sG = kb.FMA(a.wG[4], x4, sG)
	sG = kb.FMA(a.wG[5], x5, sG)
	sG = kb.FMA(a.wG[6], x6, sG)
	sG = kb.FMA(a.wG[7], x7, sG)
	sU := kb.FMul(a.wU[0], x0)
	sU = kb.FMA(a.wU[1], x1, sU)
	sU = kb.FMA(a.wU[2], x2, sU)
	sU = kb.FMA(a.wU[3], x3, sU)
	sU = kb.FMA(a.wU[4], x4, sU)
	sU = kb.FMA(a.wU[5], x5, sU)
	sU = kb.FMA(a.wU[6], x6, sU)
	sU = kb.FMA(a.wU[7], x7, sU)
	c.addVar(c.b.vG[t], kb.FMul(a.dbG, sG))
	c.addVar(c.b.vU[t], kb.FMul(a.dbU, sU))
}

func (c *moeGateUpCtx) emitStore(row ir.Val) {
	b := c.b
	kb := b.kb
	for k := uint32(0); k < uint32(b.maxK); k++ {
		emitOne := func() {
			gSum := kb.SubgroupFAdd(kb.LoadLocal(b.vG[k]))
			uSum := kb.SubgroupFAdd(kb.LoadLocal(b.vU[k]))
			kb.If(kb.IEq(b.lane, kb.C0), func() {
				outIdx := kb.IAdd(kb.IMul(c.hidSlot[k], c.rows), row)
				kb.StoreF32(c.outAddr, outIdx, kb.FMul(kb.SiLU(gSum), uSum))
			})
		}
		if k == 0 {
			emitOne()
		} else {
			kb.If(kb.UGt(c.count, kb.U32(k)), emitOne)
		}
	}
}
