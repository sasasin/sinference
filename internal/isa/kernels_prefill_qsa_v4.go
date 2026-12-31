package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSABlockScorerS8CoopV4Spec computes 64x128 FP16 QSA Indexer Block Scores using 396-TOPS S8 WMMA,
// with factored kSc, integer SMax(c, 0), FP16 GroupMax (StoreVec4U32NT) and F32 SuperGroupMax (StoreF32NT).
// PushConst: QSAScorerPushConst (PooledKAddr = S8+scale [NBlocks, 36 u32]; SuperGroupMaxAddr required).
// Grid = (ceil(NBlocks/128), ceil(T/64), 1), local_size_x = 256.
func QSABlockScorerS8CoopV4Spec() rdna4.KernelSpec {
	return BuildQSAScorerS8RawSpec(QSAScorerModeFine)
}

type qsaScorerS8IRCtx struct {
	kb                      *KB
	indirect, coarse        bool
	smemK, smemQ            ir.SharedArray
	smemSc, smemCand        ir.SharedArray
	vNextQ0, vNextQ1        ir.LocalVar
	vNextQSc                ir.LocalVar
	accSc                   [2][2][8]ir.LocalVar
	wgB, wgT, lid, lane     ir.Val
	subM, subN              ir.Val
	basePos, T, nBlocks     ir.Val
	candCount, tileBase     ir.Val
	c9, c15, c33, c34, c36  ir.Val
	c64, c66, c127, c128    ir.Val
	c132, cS0               ir.Val
	t0, b0, cV4UZero        ir.Val
	cfClampHi               ir.Val
	qAddr, kAddr            ir.Val
	scV4Buf, gmV4Buf, sgBuf ir.Val
	candBuf                 ir.Val
	qOkQ, qRowBaseV4        ir.Val
	smQBase0, smQBase1      ir.Val
	qOkSc, qScRowBase       ir.Val
	subMInWG, subNInWG      ir.Val
	rnLane, rmBase          ir.Val
	qRowOff, kRowOff        [2]ir.Val
}

func (c *qsaScorerS8IRCtx) loadInputs(nQRows, qCount ir.Val) {
	kb := c.kb
	kRow0 := kb.Shr(c.lid, kb.C3)
	kColV4 := kb.BitAnd(c.lid, kb.C7)
	kColU32 := kb.Shl(kColV4, kb.C2)
	for rStep := uint32(0); rStep < 128; rStep += 32 {
		rLoc := kb.IAdd(kRow0, kb.U32(rStep))
		bGlob := kb.IAdd(c.b0, rLoc)
		if c.indirect {
			bGlob = kb.LoadShared(c.smemCand, rLoc)
		}
		bOk := kb.ULt(bGlob, c.nBlocks)
		bSafe := kb.Select(bOk, bGlob, kb.C0)
		kv := kb.Select(bOk, kb.LoadVec4U32(c.kAddr, kb.IAdd(kb.IMul(bSafe, c.c9), kColV4)), c.cV4UZero)
		smBase := kb.IAdd(kb.IMul(rLoc, c.c34), kColU32)
		for wi := range uint32(4) {
			kb.StoreShared(c.smemK, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
		}
	}
	kb.If(kb.ULt(c.lid, c.c128), func() {
		bGlob := kb.IAdd(c.b0, c.lid)
		if c.indirect {
			bGlob = kb.LoadShared(c.smemCand, c.lid)
		}
		bOk := kb.ULt(bGlob, c.nBlocks)
		bSafe := kb.Select(bOk, bGlob, kb.C0)
		ksc := kb.Select(bOk, kb.LoadF32(c.kAddr, kb.IAdd(kb.IMul(bSafe, c.c36), kb.C32)), kb.CF0)
		kb.StoreShared(c.smemSc, c.lid, ksc)
	})

	qRow := kb.Shr(c.lid, kb.C2)
	qCol4 := kb.BitAnd(c.lid, kb.C3)
	qGlobQ := kb.IAdd(nQRows, qRow)
	c.qOkQ = kb.ULt(qGlobQ, qCount)
	qSafeQ := kb.Select(c.qOkQ, qGlobQ, kb.C0)
	c.qRowBaseV4 = kb.IAdd(kb.IMul(qSafeQ, c.c33), qCol4)
	c.smQBase0 = kb.IAdd(kb.IMul(qRow, c.c34), kb.Shl(qCol4, kb.C2))
	c.smQBase1 = kb.IAdd(c.smQBase0, kb.C16)

	qGlobSc := kb.IAdd(nQRows, c.lid)
	c.qOkSc = kb.LogAnd(kb.ULt(c.lid, c.c64), kb.ULt(qGlobSc, qCount))
	qSafeSc := kb.Select(c.qOkSc, qGlobSc, kb.C0)
	c.qScRowBase = kb.IAdd(kb.IMul(qSafeSc, c.c132), c.c128)
	qv0 := kb.Select(c.qOkQ, kb.LoadVec4U32(c.qAddr, c.qRowBaseV4), c.cV4UZero)
	qv1 := kb.Select(c.qOkQ, kb.LoadVec4U32(c.qAddr, kb.IAdd(c.qRowBaseV4, kb.C4)), c.cV4UZero)
	for wi := range uint32(4) {
		kb.StoreShared(c.smemQ, kb.IAdd(c.smQBase0, kb.U32(wi)), kb.Extract(qv0, wi))
		kb.StoreShared(c.smemQ, kb.IAdd(c.smQBase1, kb.U32(wi)), kb.Extract(qv1, wi))
	}
	kb.If(kb.ULt(c.lid, c.c64), func() {
		kb.StoreShared(c.smemSc, kb.IAdd(c.c128, c.lid), kb.Select(c.qOkSc, kb.LoadF32(c.qAddr, c.qScRowBase), kb.CF0))
	})
	kb.WorkgroupBarrier()
}

func (c *qsaScorerS8IRCtx) emitHeadIter(h ir.Val) {
	kb := c.kb
	hNext := kb.IAdd(h, kb.C1)
	hasNextH := kb.ULt(hNext, kb.C4)
	kb.If(hasNextH, func() {
		qBaseNext := kb.IAdd(c.qRowBaseV4, kb.Shl(hNext, kb.C3))
		kb.StoreLocal(c.vNextQ0, kb.Select(c.qOkQ, kb.LoadVec4U32(c.qAddr, qBaseNext), c.cV4UZero))
		kb.StoreLocal(c.vNextQ1, kb.Select(c.qOkQ, kb.LoadVec4U32(c.qAddr, kb.IAdd(qBaseNext, kb.C4)), c.cV4UZero))
		kb.If(kb.ULt(c.lid, c.c64), func() {
			kb.StoreLocal(c.vNextQSc, kb.Select(c.qOkSc, kb.LoadF32(c.qAddr, kb.IAdd(c.qScRowBase, hNext)), kb.CF0))
		})
	})
	curC := c.emitHeadWMMA()
	c.accumHeadS8(curC)
	kb.If(hasNextH, func() {
		kb.WorkgroupBarrier()
		nq0, nq1 := kb.LoadLocal(c.vNextQ0), kb.LoadLocal(c.vNextQ1)
		for wi := range uint32(4) {
			kb.StoreShared(c.smemQ, kb.IAdd(c.smQBase0, kb.U32(wi)), kb.Extract(nq0, wi))
			kb.StoreShared(c.smemQ, kb.IAdd(c.smQBase1, kb.U32(wi)), kb.Extract(nq1, wi))
		}
		kb.If(kb.ULt(c.lid, c.c64), func() {
			kb.StoreShared(c.smemSc, kb.IAdd(c.c128, c.lid), kb.LoadLocal(c.vNextQSc))
		})
		kb.WorkgroupBarrier()
	})
}

func (c *qsaScorerS8IRCtx) emitHeadWMMA() [2][2]ir.Val {
	kb := c.kb
	var curC [2][2]ir.Val
	for tm := range 2 {
		for tn := range 2 {
			curC[tm][tn] = kb.WMMAZero(ir.TMatC_S32)
		}
	}
	for ks := range uint32(8) {
		ksOff := kb.U32(ks * 4)
		var mA, mB [2]ir.Val
		for tm := range 2 {
			mA[tm] = kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, c.smemQ, kb.IAdd(c.qRowOff[tm], ksOff), c.c34, ir.WMMARowMajor)
		}
		for tn := range 2 {
			mB[tn] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, c.smemK, kb.IAdd(c.kRowOff[tn], ksOff), c.c34, ir.WMMAColMajor)
		}
		for tm := range 2 {
			for tn := range 2 {
				curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
			}
		}
	}
	return curC
}

func (c *qsaScorerS8IRCtx) accumHeadS8(curC [2][2]ir.Val) {
	kb := c.kb
	for tm := range uint32(2) {
		tLocBase := kb.IAdd(c.subMInWG, kb.U32(tm*16))
		for e := range uint32(8) {
			tLoc := kb.IAdd(tLocBase, kb.IAdd(c.rmBase, kb.U32(e)))
			qScE := kb.LoadShared(c.smemSc, kb.IAdd(c.c128, tLoc))
			for tn := range uint32(2) {
				posS32 := kb.SMax(kb.WMMAExtract(curC[tm][tn], e), c.cS0)
				prev := kb.LoadLocal(c.accSc[tm][tn][e])
				kb.StoreLocal(c.accSc[tm][tn][e], kb.FMA(kb.S32ToF32(posS32), qScE, prev))
			}
		}
	}
}

func (c *qsaScorerS8IRCtx) emitHeadLoop() {
	kb := c.kb
	c.subMInWG = kb.Shl(c.subM, kb.C5)
	c.subNInWG = kb.Shl(c.subN, kb.C5)
	c.rnLane = kb.BitAnd(c.lane, c.c15)
	c.rmBase = kb.Shl(kb.Shr(c.lane, kb.C4), kb.C3)
	for tm := range uint32(2) {
		c.qRowOff[tm] = kb.IMul(kb.IAdd(c.subMInWG, kb.U32(tm*16)), c.c34)
	}
	for tn := range uint32(2) {
		c.kRowOff[tn] = kb.IMul(kb.IAdd(c.subNInWG, kb.U32(tn*16)), c.c34)
	}
	kb.ForU32(kb.C0, kb.C4, kb.C1, c.emitHeadIter)
}

func (c *qsaScorerS8IRCtx) emitFineEpilogue(nItems ir.Val) {
	kb := c.kb
	kb.WorkgroupBarrier()
	var kScReg, bGlobArr, bOkArr, bPairArr [2]ir.Val
	for tn := range uint32(2) {
		bLoc := kb.IAdd(c.subNInWG, kb.IAdd(kb.U32(tn*16), c.rnLane))
		kScReg[tn] = kb.LoadShared(c.smemSc, bLoc)
		if c.indirect {
			bGlobArr[tn] = kb.LoadShared(c.smemCand, bLoc)
		} else {
			bGlobArr[tn] = kb.IAdd(c.b0, bLoc)
		}
		bOkArr[tn] = kb.ULt(bGlobArr[tn], c.nBlocks)
		bPairArr[tn] = kb.Shr(bLoc, kb.C1)
	}
	isEvenLane := kb.IEq(kb.BitAnd(c.lane, kb.C1), kb.C0)
	for tm := range uint32(2) {
		tLocBase := kb.IAdd(c.subMInWG, kb.U32(tm*16))
		for e := range uint32(8) {
			tLoc := kb.IAdd(tLocBase, kb.IAdd(c.rmBase, kb.U32(e)))
			tGlob := kb.IAdd(c.t0, tLoc)
			nValidB := kb.Shr(kb.IAdd(kb.IAdd(c.basePos, tGlob), kb.C1), kb.C2)
			tRowK := kb.IMul(tLoc, c.c66)
			for tn := range uint32(2) {
				sc := kb.FMul(kb.LoadLocal(c.accSc[tm][tn][e]), kScReg[tn])
				causalOk := kb.LogAnd(bOkArr[tn], kb.ULt(bGlobArr[tn], nValidB))
				clampedSc := kb.Select(causalOk, kb.FClamp(sc, kb.CF0, c.cfClampHi), kb.CF0)
				partner := kb.SubgroupShuffleXor(clampedSc, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(c.smemK, kb.IAdd(tRowK, bPairArr[tn]), kb.PackHalf2x16(clampedSc, partner))
				})
			}
		}
	}
	kb.WorkgroupBarrier()
	nGroups := kb.Shr(kb.IAdd(nItems, kb.C7), kb.C3)
	nSuperGroups := kb.Shr(kb.IAdd(nItems, c.c127), kb.C7)
	nGMV4Stride := kb.Shl(nSuperGroups, kb.C1)
	stR := kb.Shr(c.lid, kb.C4)
	stC16 := kb.BitAnd(c.lid, c.c15)
	stCU32 := kb.Shl(stC16, kb.C2)
	gGlob := kb.IAdd(kb.Shl(c.wgB, kb.C4), stC16)
	gOk := kb.ULt(gGlob, nGroups)
	isGMV4Leader := kb.IEq(kb.BitAnd(stC16, kb.C7), kb.C0)
	gmHalfIdx := kb.Shr(stC16, kb.C3)
	wgBGMV4 := kb.Shl(c.wgB, kb.C1)
	unpackMax := func(u ir.Val) ir.Val { return kb.FMax(kb.UnpackFP16Low(u), kb.UnpackFP16High(u)) }
	kb.ForU32(kb.C0, kb.C4, kb.C1, func(pass ir.Val) {
		tLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
		tGlob := kb.IAdd(c.t0, tLoc)
		sBase := kb.IAdd(kb.IMul(tLoc, c.c66), stCU32)
		w0, w1, w2, w3 := kb.LoadShared(c.smemK, sBase), kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C1)), kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C2)), kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C3))
		gmVal := kb.FMax(kb.FMax(unpackMax(w0), unpackMax(w1)), kb.FMax(unpackMax(w2), unpackMax(w3)))
		sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C2))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C4))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C8))
		gmPair := kb.PackHalf2x16(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
		g1, g2, g3 := kb.SubgroupShuffleXor(gmPair, kb.C2), kb.SubgroupShuffleXor(gmPair, kb.C4), kb.SubgroupShuffleXor(gmPair, kb.C6)
		kb.If(kb.ULt(tGlob, c.T), func() {
			kb.If(kb.LogAnd(gOk, kb.FGt(gmVal, kb.CF0)), func() {
				kb.StoreVec4U32NT(c.scV4Buf, kb.IAdd(kb.IMul(tGlob, nGroups), gGlob), kb.ConstructVec4U32(w0, w1, w2, w3))
			})
			kb.If(isGMV4Leader, func() {
				kb.StoreVec4U32NT(c.gmV4Buf, kb.IAdd(kb.IMul(tGlob, nGMV4Stride), kb.IAdd(wgBGMV4, gmHalfIdx)), kb.ConstructVec4U32(gmPair, g1, g2, g3))
			})
			kb.If(kb.IEq(stC16, kb.C0), func() {
				kb.StoreF32NT(c.sgBuf, kb.IAdd(kb.IMul(tGlob, nSuperGroups), c.wgB), sgMax)
			})
		})
	})
}

func qsaBlockScorerS8CoopV4IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_block_scorer_s8_coop_v4", 256, pcTypes, pcOffs)
	c := qsaScorerS8IRCtx{
		kb: kb, smemK: kb.DeclareSharedU32(128 * 34), smemQ: kb.DeclareSharedU32(64 * 34), smemSc: kb.DeclareSharedF32(192),
	}
	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	c.vNextQ0 = kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	c.vNextQ1 = kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	c.vNextQSc = kb.DeclareLocal(ir.TF32, kb.CF0)
	for tm := range 2 {
		for tn := range 2 {
			for e := range 8 {
				c.accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}
	c.wgB, c.wgT, c.lid, c.lane = kb.WGIdX(), kb.WGIdY(), kb.LocalIdx(), kb.SubLane()
	subID := kb.Shr(c.lid, kb.C5)
	c.subM, c.subN = kb.Shr(subID, kb.C2), kb.BitAnd(subID, kb.C3)
	c.basePos, c.T, c.nBlocks = kb.ArgU32(6), kb.ArgU32(7), kb.ArgU32(8)
	c.c9, c.c15, c.c33, c.c34, c.c36 = kb.U32(9), kb.U32(15), kb.U32(33), kb.U32(34), kb.U32(36)
	c63 := kb.U32(63)
	c.c64, c.c66, c.c127, c.c128, c.c132, c.cS0 = kb.U32(64), kb.U32(66), kb.U32(127), kb.U32(128), kb.U32(132), kb.S32(0)
	c.t0, c.b0 = kb.IMul(c.wgT, c.c64), kb.IMul(c.wgB, c.c128)
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(c.basePos, kb.IAdd(c.t0, c63)), kb.C1), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(c.t0, c.T), kb.ULt(c.b0, maxValidB)), func() {
		c.qAddr, c.kAddr, c.scV4Buf, c.gmV4Buf, c.sgBuf = kb.ArgU64(0), kb.ArgU64(1), kb.ArgU64(2), kb.ArgU64(3), kb.ArgU64(17)
		c.cfClampHi = kb.F32(65504.0)
		c.cV4UZero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
		c.loadInputs(c.t0, c.T)
		c.emitHeadLoop()
		c.emitFineEpilogue(c.nBlocks)
	})
	return kb.Build()
}

// QSATopKSelectV3Spec selects exact 0-ULP Top-K blocks (K=512 -> 2048 KV tokens) with
// compacted surviving SuperGroups, coalesced FP16 GroupMax reads, fused Pass 2A+2B, and Coarse-to-Fine remapping.
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst (SuperGroupMaxAddr required).
func QSATopKSelectV3Spec() rdna4.KernelSpec {
	return BuildQSATopKSelectV3RawSpec()
}

type topKV3Builder struct {
	kb                                     *KB
	smemHist, smemChosen, smemSurv         ir.SharedArray
	smemCtrl, smemMaxRed                   ir.SharedArray
	vAcc, vFound, vEqCnt, vEqMask, vEqRank ir.LocalVar
	vBasePos, vNBlocks                     ir.LocalVar

	t, lid, lane, subID                                  ir.Val
	basePos, T, nBlocks, resCells, selStride, topKB      ir.Val
	usedBitsAddr, chosenBlocksAddr, sgAddr               ir.Val
	candBlocksAddr, candCount, tileBase                  ir.Val
	hasCand, isRefCount, hasUsedBits, hasChosenBlocks    ir.Val
	useRawLogical, resSafe                               ir.Val
	c9, c10, c15, c17, c20, c31, c127, c255, c256, c512  ir.Val
	c1024, c2047, c2048, c2051, cMaxU32                  ir.Val
	scV4Buf, gmU32Buf, selAddr, widthsBuf                ir.Val
	nKV, selBase, nValidKV, nValid, nBlocksEff           ir.Val
	nGroups, nSuperGroups, nValidGroups, nValidSG        ir.Val
	nFullGroups, nFullSG, scBase, gmU32Base, sgBase      ir.Val
	sgInChunk, inSG, inSGWord, inSGOdd, cf2047, bktScale ir.Val
}

func (b *topKV3Builder) mapCell(p ir.Val) ir.Val {
	return b.kb.Select(b.useRawLogical, p, b.kb.UMod(p, b.resSafe))
}

func (b *topKV3Builder) scoreToBkt(vF32 ir.Val) ir.Val {
	kb := b.kb
	return kb.F32ToU32(kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), b.bktScale), kb.CF0, b.cf2047))
}

func (b *topKV3Builder) loadGMCoalesced(sg ir.Val) ir.Val {
	kb := b.kb
	gmP := kb.LoadU32(b.gmU32Buf, kb.IAdd(b.gmU32Base, kb.IAdd(kb.Shl(sg, kb.C3), b.inSGWord)))
	return kb.Select(b.inSGOdd, kb.UnpackFP16High(gmP), kb.UnpackFP16Low(gmP))
}

func (b *topKV3Builder) markPageUsed(pg ir.Val) {
	kb := b.kb
	kb.IfElse(b.isRefCount, func() {
		kb.If(kb.ULt(kb.LoadU32(b.chosenBlocksAddr, pg), kb.C8), func() {
			prev := kb.AtomicAddGlobalU32(b.chosenBlocksAddr, pg, kb.C1)
			kb.If(kb.LogAnd(b.hasUsedBits, kb.IEq(prev, kb.C0)), func() {
				kb.AtomicOrGlobalU32(b.usedBitsAddr, kb.Shr(pg, kb.C5), kb.Shl(kb.C1, kb.BitAnd(pg, b.c31)))
			})
		})
	}, func() {
		kb.If(b.hasUsedBits, func() {
			wordIdx := kb.Shr(pg, kb.C5)
			bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, b.c31))
			kb.If(kb.IEq(kb.BitAnd(kb.LoadU32(b.usedBitsAddr, wordIdx), bitMask), kb.C0), func() {
				kb.AtomicOrGlobalU32(b.usedBitsAddr, wordIdx, bitMask)
			})
		})
	})
}

func (b *topKV3Builder) bitonicSortN(arr ir.SharedArray, maxStageEnd ir.Val) {
	kb := b.kb
	kb.ForU32(kb.C1, maxStageEnd, kb.C1, func(stage ir.Val) {
		kSize := kb.Shl(kb.C1, stage)
		kb.ForU32(kb.C0, stage, kb.C1, func(si ir.Val) {
			sub := kb.ISub(stage, si)
			subM1 := kb.ISub(sub, kb.C1)
			jDist := kb.Shl(kb.C1, subM1)
			lo := kb.BitOr(kb.Shl(kb.Shr(b.lid, subM1), sub), kb.BitAnd(b.lid, kb.ISub(jDist, kb.C1)))
			hi := kb.IAdd(lo, jDist)
			asc := kb.IEq(kb.BitAnd(lo, kSize), kb.C0)
			vLo, vHi := kb.LoadShared(arr, lo), kb.LoadShared(arr, hi)
			swap := kb.Select(asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
			kb.StoreShared(arr, lo, kb.Select(swap, vHi, vLo))
			kb.StoreShared(arr, hi, kb.Select(swap, vLo, vHi))
			kb.WorkgroupBarrier()
		})
	})
}

func (b *topKV3Builder) compactSurvSG(minBkt ir.Val, includeTail bool) (ir.Val, ir.Val) {
	kb := b.kb
	hasMin := kb.UGt(minBkt, kb.C0)
	kb.If(hasMin, func() {
		kb.If(kb.IEq(b.lid, kb.C0), func() {
			kb.StoreShared(b.smemCtrl, kb.C7, kb.C0)
			kb.StoreShared(b.smemCtrl, b.c17, kb.C0)
		})
		kb.WorkgroupBarrier()
		kb.ForU32(b.lid, b.nValidSG, b.c256, func(sg ir.Val) {
			sgBkt := b.scoreToBkt(kb.LoadF32(b.sgAddr, kb.IAdd(b.sgBase, sg)))
			hit := kb.LogAnd(kb.UGt(sgBkt, kb.C0), kb.UGe(sgBkt, minBkt))
			if includeTail {
				hit = kb.LogOr(hit, kb.IEq(sg, b.nFullSG))
			}
			kb.If(hit, func() {
				idx := kb.AtomicAddSharedU32(b.smemCtrl, kb.C7, kb.C1)
				kb.IfElse(kb.ULt(idx, b.c1024), func() { kb.StoreShared(b.smemSurv, idx, sg) }, func() { kb.StoreShared(b.smemCtrl, b.c17, kb.C1) })
			})
		})
		kb.WorkgroupBarrier()
	})
	ov := kb.LogOr(kb.LogNot(hasMin), kb.INe(kb.LoadShared(b.smemCtrl, b.c17), kb.C0))
	return kb.Select(ov, b.nValidSG, kb.LoadShared(b.smemCtrl, kb.C7)), ov
}

func (b *topKV3Builder) findThreshParallel(floorCtrlSlot uint32) {
	kb := b.kb
	revBase := kb.Shl(b.lid, kb.C3)
	cSum := kb.C0
	for k := range uint32(8) {
		cSum = kb.IAdd(cSum, kb.LoadShared(b.smemHist, kb.ISub(b.c2047, kb.IAdd(revBase, kb.U32(k)))))
	}
	wSum := kb.SubgroupUAdd(cSum)
	inWave := kb.SubgroupExclusiveAddU32(cSum)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemCtrl, kb.IAdd(kb.C8, b.subID), wSum) })
	kb.WorkgroupBarrier()
	wavePref, totAll := kb.C0, kb.C0
	for w := range uint32(8) {
		cw := kb.U32(w)
		wv := kb.LoadShared(b.smemCtrl, kb.IAdd(kb.C8, cw))
		wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cw, b.subID), wv, kb.C0))
		totAll = kb.IAdd(totAll, wv)
	}
	tPref := kb.IAdd(wavePref, inWave)
	kb.If(kb.LogAnd(kb.ULt(tPref, b.topKB), kb.UGe(kb.IAdd(tPref, cSum), b.topKB)), func() {
		b.scanThreshChunk(revBase, tPref, floorCtrlSlot)
	})
	kb.If(kb.IEq(b.lid, kb.C0), func() { b.finalizeThreshCtrl(totAll, floorCtrlSlot) })
	kb.WorkgroupBarrier()
	if floorCtrlSlot != 0 {
		kb.ForU32(b.lid, b.c2048, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
		kb.WorkgroupBarrier()
	}
}

func (b *topKV3Builder) scanThreshChunk(revBase, tPref ir.Val, floorCtrlSlot uint32) {
	kb := b.kb
	kb.StoreLocal(b.vAcc, tPref)
	kb.StoreLocal(b.vFound, kb.C0)
	kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			bkt := kb.ISub(b.c2047, kb.IAdd(revBase, k))
			cnt := kb.LoadShared(b.smemHist, bkt)
			cur := kb.LoadLocal(b.vAcc)
			nxt := kb.IAdd(cur, cnt)
			kb.If(kb.UGe(nxt, b.topKB), func() {
				if floorCtrlSlot != 0 {
					kb.StoreShared(b.smemCtrl, kb.U32(floorCtrlSlot), bkt)
				} else {
					kb.StoreShared(b.smemCtrl, kb.C0, bkt)
					kb.StoreShared(b.smemCtrl, kb.C1, cur)
					kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.topKB, cur))
					kb.StoreShared(b.smemCtrl, kb.C16, cnt)
				}
				kb.StoreLocal(b.vFound, kb.C1)
			})
			kb.StoreLocal(b.vAcc, nxt)
		})
	})
}

func (b *topKV3Builder) finalizeThreshCtrl(totAll ir.Val, floorCtrlSlot uint32) {
	kb := b.kb
	kb.If(kb.ULt(totAll, b.topKB), func() {
		if floorCtrlSlot != 0 {
			kb.StoreShared(b.smemCtrl, kb.U32(floorCtrlSlot), kb.C0)
		} else {
			kb.StoreShared(b.smemCtrl, kb.C0, kb.C0)
			kb.StoreShared(b.smemCtrl, kb.C1, totAll)
			kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.topKB, totAll))
			kb.StoreShared(b.smemCtrl, kb.C16, b.cMaxU32)
		}
	})
	if floorCtrlSlot == 0 {
		kb.StoreShared(b.smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C4, kb.C0)
	}
}

func (b *topKV3Builder) forEachScoreWord(g ir.Val, fn func(wCur, bPair ir.Val)) {
	kb := b.kb
	sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.scBase, g))
	bStart := kb.Shl(g, kb.C3)
	w0, w1, w2, w3 := kb.Extract(sv4, 0), kb.Extract(sv4, 1), kb.Extract(sv4, 2), kb.Extract(sv4, 3)
	kb.ForU32(kb.C0, kb.C4, kb.C1, func(wi ir.Val) {
		wLo := kb.Select(kb.IEq(wi, kb.C0), w0, w1)
		wHi := kb.Select(kb.IEq(wi, kb.C2), w2, w3)
		wCur := kb.Select(kb.ULt(wi, kb.C2), wLo, wHi)
		fn(wCur, kb.IAdd(bStart, kb.Shl(wi, kb.C1)))
	})
}

func (b *topKV3Builder) emitHistPass1(nSurv1, ov1, gmFloorBkt ir.Val) {
	kb := b.kb
	kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
		sIdx := kb.IAdd(sChunk, b.sgInChunk)
		kb.If(kb.ULt(sIdx, nSurv1), func() {
			sg := kb.Select(ov1, sIdx, kb.LoadShared(b.smemSurv, kb.Select(ov1, kb.C0, sIdx)))
			g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
			kb.If(kb.ULt(g, b.nValidGroups), func() {
				gmVal := b.loadGMCoalesced(sg)
				gmBkt := b.scoreToBkt(gmVal)
				gHit := kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.LogOr(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, gmFloorBkt)), kb.IEq(g, b.nFullGroups)))
				kb.If(gHit, func() { b.histPass1Group(g, gmFloorBkt) })
			})
		})
	})
	kb.WorkgroupBarrier()
}

func (b *topKV3Builder) histPass1Group(g, gmFloorBkt ir.Val) {
	kb := b.kb
	b.forEachScoreWord(g, func(wCur, bPair ir.Val) {
		vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
		for bp := range uint32(2) {
			blk := kb.IAdd(bPair, kb.U32(bp))
			kb.If(kb.ULt(blk, b.nValid), func() {
				bkt := b.scoreToBkt(vals[bp])
				kb.If(kb.LogAnd(kb.UGt(bkt, kb.C0), kb.UGe(bkt, gmFloorBkt)), func() {
					kb.AtomicAddSharedU32(b.smemHist, bkt, kb.C1)
				})
			})
		}
	})
}

func (b *topKV3Builder) emitFastEq(nSurv1, ov1, threshBkt, strictCount, eqLimit, cntEq ir.Val) {
	kb := b.kb
	kb.ForU32(b.lid, b.c512, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, b.cMaxU32) })
	kb.WorkgroupBarrier()
	kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
		sIdx := kb.IAdd(sChunk, b.sgInChunk)
		kb.If(kb.ULt(sIdx, nSurv1), func() {
			sg := kb.Select(ov1, sIdx, kb.LoadShared(b.smemSurv, kb.Select(ov1, kb.C0, sIdx)))
			g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
			kb.If(kb.ULt(g, b.nValidGroups), func() {
				gmVal := b.loadGMCoalesced(sg)
				kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGe(b.scoreToBkt(gmVal), threshBkt)), func() {
					b.fastEqGroup(g, threshBkt)
				})
			})
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.UGt(eqLimit, kb.C0), func() {
		eqStg := kb.Select(kb.ULt(cntEq, kb.U32(257)), b.c9, b.c10)
		eqStg = kb.Select(kb.ULt(cntEq, kb.U32(129)), kb.C8, eqStg)
		eqStg = kb.Select(kb.ULt(cntEq, kb.U32(65)), kb.C7, eqStg)
		eqStg = kb.Select(kb.ULt(cntEq, kb.U32(33)), kb.C6, eqStg)
		eqStg = kb.Select(kb.ULt(cntEq, b.c17), kb.C5, eqStg)
		b.bitonicSortN(b.smemHist, eqStg)
		kb.ForU32(b.lid, eqLimit, b.c256, func(i ir.Val) {
			kb.StoreShared(b.smemChosen, kb.IAdd(strictCount, i), kb.LoadShared(b.smemHist, i))
		})
		kb.WorkgroupBarrier()
	})
}

func (b *topKV3Builder) fastEqGroup(g, threshBkt ir.Val) {
	kb := b.kb
	b.forEachScoreWord(g, func(wCur, bPair ir.Val) {
		vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
		for bp := range uint32(2) {
			blk := kb.IAdd(bPair, kb.U32(bp))
			kb.If(kb.ULt(blk, b.nValid), func() {
				bkt := b.scoreToBkt(vals[bp])
				kb.IfElse(kb.UGt(bkt, threshBkt), func() {
					slot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C2, kb.C1)
					kb.If(kb.ULt(slot, b.topKB), func() { kb.StoreShared(b.smemChosen, slot, blk) })
				}, func() {
					kb.If(kb.IEq(bkt, threshBkt), func() {
						es := kb.AtomicAddSharedU32(b.smemCtrl, kb.C4, kb.C1)
						kb.If(kb.ULt(es, b.c512), func() { kb.StoreShared(b.smemHist, es, blk) })
					})
				})
			})
		}
	})
}

func (b *topKV3Builder) emitFallbackEq(nSurv1, ov1, threshBkt, strictCount, eqLimit ir.Val) {
	kb := b.kb
	kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
		sIdx := kb.IAdd(sChunk, b.sgInChunk)
		kb.If(kb.ULt(sIdx, nSurv1), func() {
			sg := kb.Select(ov1, sIdx, kb.LoadShared(b.smemSurv, kb.Select(ov1, kb.C0, sIdx)))
			g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
			kb.If(kb.ULt(g, b.nValidGroups), func() {
				gmVal := b.loadGMCoalesced(sg)
				kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGt(b.scoreToBkt(gmVal), threshBkt)), func() {
					b.fallbackStrictGroup(g, threshBkt)
				})
			})
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.UGt(eqLimit, kb.C0), func() {
		kb.ForU32(kb.C0, b.nValidSG, kb.C16, func(sgChunk ir.Val) {
			curEq := kb.LoadShared(b.smemCtrl, kb.C4)
			kb.If(kb.ULt(curEq, eqLimit), func() { b.fallbackEqChunk(sgChunk, curEq, threshBkt, strictCount, eqLimit) })
		})
	})
}

func (b *topKV3Builder) fallbackStrictGroup(g, threshBkt ir.Val) {
	kb := b.kb
	b.forEachScoreWord(g, func(wCur, bPair ir.Val) {
		vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
		for bp := range uint32(2) {
			blk := kb.IAdd(bPair, kb.U32(bp))
			kb.If(kb.ULt(blk, b.nValid), func() {
				kb.If(kb.UGt(b.scoreToBkt(vals[bp]), threshBkt), func() {
					slot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C2, kb.C1)
					kb.If(kb.ULt(slot, b.topKB), func() { kb.StoreShared(b.smemChosen, slot, blk) })
				})
			})
		}
	})
}

func (b *topKV3Builder) fallbackEqChunk(sgChunk, curEq, threshBkt, strictCount, eqLimit ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vEqCnt, kb.C0)
	kb.StoreLocal(b.vEqMask, kb.C0)
	sg := kb.IAdd(sgChunk, b.sgInChunk)
	g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
	kb.If(kb.ULt(g, b.nValidGroups), func() {
		sgBkt := b.scoreToBkt(kb.LoadF32(b.sgAddr, kb.IAdd(b.sgBase, sg)))
		kb.If(kb.UGe(sgBkt, threshBkt), func() {
			gmVal := b.loadGMCoalesced(sg)
			kb.If(kb.UGe(b.scoreToBkt(gmVal), threshBkt), func() { b.fallbackEqGroup(g, gmVal, threshBkt) })
		})
	})
	eqCnt := kb.LoadLocal(b.vEqCnt)
	inWave := kb.SubgroupExclusiveAddU32(eqCnt)
	waveTot := kb.SubgroupUAdd(eqCnt)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemCtrl, kb.IAdd(kb.C8, b.subID), waveTot) })
	kb.WorkgroupBarrier()
	wavePref, chunkTot := kb.C0, kb.C0
	for w := range uint32(8) {
		cw := kb.U32(w)
		wv := kb.LoadShared(b.smemCtrl, kb.IAdd(kb.C8, cw))
		wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cw, b.subID), wv, kb.C0))
		chunkTot = kb.IAdd(chunkTot, wv)
	}
	kb.If(kb.IEq(b.lid, kb.C0), func() { kb.StoreShared(b.smemCtrl, kb.C4, kb.IAdd(curEq, chunkTot)) })
	kb.If(kb.UGt(eqCnt, kb.C0), func() {
		eqMask := kb.LoadLocal(b.vEqMask)
		kb.StoreLocal(b.vEqRank, kb.IAdd(curEq, kb.IAdd(wavePref, inWave)))
		bStart := kb.Shl(g, kb.C3)
		for bitIdx := range uint32(8) {
			kb.If(kb.INe(kb.BitAnd(eqMask, kb.U32(1<<bitIdx)), kb.C0), func() {
				rk := kb.LoadLocal(b.vEqRank)
				kb.If(kb.ULt(rk, eqLimit), func() {
					kb.StoreShared(b.smemChosen, kb.IAdd(strictCount, rk), kb.IAdd(bStart, kb.U32(bitIdx)))
				})
				kb.StoreLocal(b.vEqRank, kb.IAdd(rk, kb.C1))
			})
		}
	})
	kb.WorkgroupBarrier()
}

func (b *topKV3Builder) fallbackEqGroup(g, gmVal, threshBkt ir.Val) {
	kb := b.kb
	bStart := kb.Shl(g, kb.C3)
	kb.IfElse(kb.FGt(gmVal, kb.CF0), func() {
		b.forEachScoreWord(g, func(wCur, bPair ir.Val) {
			vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
			for bp := range uint32(2) {
				blk := kb.IAdd(bPair, kb.U32(bp))
				bitIdx := kb.ISub(blk, bStart)
				kb.If(kb.ULt(blk, b.nValid), func() {
					kb.If(kb.IEq(b.scoreToBkt(vals[bp]), threshBkt), func() {
						kb.StoreLocal(b.vEqCnt, kb.IAdd(kb.LoadLocal(b.vEqCnt), kb.C1))
						kb.StoreLocal(b.vEqMask, kb.BitOr(kb.LoadLocal(b.vEqMask), kb.Shl(kb.C1, bitIdx)))
					})
				})
			}
		})
	}, func() {
		remB := kb.ISub(b.nValid, bStart)
		cnt := kb.Select(kb.ULt(remB, kb.C8), remB, kb.C8)
		mask := kb.Select(kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), b.c255)
		kb.StoreLocal(b.vEqCnt, cnt)
		kb.StoreLocal(b.vEqMask, mask)
	})
}

func (b *topKV3Builder) emitLongContext() {
	kb := b.kb
	b.nValidKV = kb.Shr(b.nKV, kb.C2)
	b.nValid = kb.Select(b.hasCand, b.candCount, b.nValidKV)
	b.nBlocksEff = kb.Select(b.hasCand, b.candCount, b.nBlocks)
	b.nGroups = kb.Shr(kb.IAdd(b.nBlocksEff, kb.C7), kb.C3)
	b.nSuperGroups = kb.Shr(kb.IAdd(b.nBlocksEff, b.c127), kb.C7)
	b.nValidGroups = kb.Shr(kb.IAdd(b.nValid, kb.C7), kb.C3)
	b.nValidSG = kb.Shr(kb.IAdd(b.nValid, b.c127), kb.C7)
	b.nFullGroups = kb.Shr(b.nValid, kb.C3)
	b.nFullSG = kb.Shr(b.nValid, kb.C7)
	b.scBase = kb.IMul(b.t, b.nGroups)
	b.gmU32Base = kb.IMul(b.t, kb.Shl(b.nSuperGroups, kb.C3))
	b.sgBase = kb.IMul(b.t, b.nSuperGroups)
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.sgInChunk = kb.Shr(b.lid, kb.C4)
	b.inSG = kb.BitAnd(b.lid, b.c15)
	b.inSGWord = kb.Shr(b.inSG, kb.C1)
	b.inSGOdd = kb.INe(kb.BitAnd(b.inSG, kb.C1), kb.C0)
	b.cf2047 = kb.F32(2047.0)
	cfTiny := kb.F32(1e-30)

	maxPart := kb.ForU32Accum(b.lid, b.nValidSG, b.c256, kb.CF0, func(sg, curM ir.Val) ir.Val {
		return kb.FMax(curM, kb.LoadF32(b.sgAddr, kb.IAdd(b.sgBase, sg)))
	})
	subM := kb.SubgroupFMax(maxPart)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemMaxRed, b.subID, subM) })
	kb.WorkgroupBarrier()
	maxSc := kb.LoadShared(b.smemMaxRed, kb.C0)
	for s := uint32(1); s < 8; s++ {
		maxSc = kb.FMax(maxSc, kb.LoadShared(b.smemMaxRed, kb.U32(s)))
	}
	b.bktScale = kb.Select(kb.FGt(maxSc, cfTiny), kb.FDiv(b.cf2047, maxSc), kb.CF0)

	kb.ForU32(b.lid, b.c2048, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
	kb.If(kb.ULt(b.lid, b.c20), func() { kb.StoreShared(b.smemCtrl, b.lid, kb.C0) })
	kb.WorkgroupBarrier()

	kb.If(kb.UGe(b.nFullSG, b.topKB), func() {
		kb.ForU32(b.lid, b.nFullSG, b.c256, func(sg ir.Val) {
			sgBkt := b.scoreToBkt(kb.LoadF32(b.sgAddr, kb.IAdd(b.sgBase, sg)))
			kb.If(kb.UGt(sgBkt, kb.C0), func() { kb.AtomicAddSharedU32(b.smemHist, sgBkt, kb.C1) })
		})
		kb.WorkgroupBarrier()
		b.findThreshParallel(6)
	})
	sgFloorBkt := kb.LoadShared(b.smemCtrl, kb.C6)

	kb.If(kb.UGe(b.nFullGroups, b.topKB), func() {
		nSurv0, ov0 := b.compactSurvSG(sgFloorBkt, false)
		kb.ForU32(kb.C0, nSurv0, kb.C16, func(sChunk ir.Val) {
			sIdx := kb.IAdd(sChunk, b.sgInChunk)
			kb.If(kb.ULt(sIdx, nSurv0), func() {
				sg := kb.Select(ov0, sIdx, kb.LoadShared(b.smemSurv, kb.Select(ov0, kb.C0, sIdx)))
				g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
				kb.If(kb.ULt(g, b.nFullGroups), func() {
					gmBkt := b.scoreToBkt(b.loadGMCoalesced(sg))
					kb.If(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, sgFloorBkt)), func() {
						kb.AtomicAddSharedU32(b.smemHist, gmBkt, kb.C1)
					})
				})
			})
		})
		kb.WorkgroupBarrier()
		b.findThreshParallel(5)
	})
	gmFloorBkt := kb.LoadShared(b.smemCtrl, kb.C5)

	nSurv1, ov1 := b.compactSurvSG(gmFloorBkt, true)
	b.emitHistPass1(nSurv1, ov1, gmFloorBkt)
	b.findThreshParallel(0)

	threshBkt := kb.LoadShared(b.smemCtrl, kb.C0)
	strictCount := kb.LoadShared(b.smemCtrl, kb.C1)
	eqLimit := kb.LoadShared(b.smemCtrl, kb.C3)
	cntEq := kb.LoadShared(b.smemCtrl, kb.C16)
	useFastEq := kb.LogAnd(kb.UGt(threshBkt, kb.C0), kb.ULt(cntEq, kb.IAdd(b.c512, kb.C1)))
	kb.IfElse(useFastEq, func() {
		b.emitFastEq(nSurv1, ov1, threshBkt, strictCount, eqLimit, cntEq)
	}, func() {
		b.emitFallbackEq(nSurv1, ov1, threshBkt, strictCount, eqLimit)
	})

	kb.If(b.hasCand, func() {
		tileIdx := kb.IAdd(b.tileBase, kb.Shr(b.t, kb.C6))
		cBase := kb.IMul(tileIdx, b.candCount)
		kb.ForU32(b.lid, b.c512, b.c256, func(i ir.Val) {
			kb.StoreShared(b.smemChosen, i, kb.LoadU32(b.candBlocksAddr, kb.IAdd(cBase, kb.LoadShared(b.smemChosen, i))))
		})
		kb.WorkgroupBarrier()
	})
	b.bitonicSortN(b.smemChosen, b.c10)

	chosenBase := kb.IMul(b.t, b.c512)
	selV4Base := kb.Shr(b.selBase, kb.C2)
	kb.ForU32(b.lid, b.c512, b.c256, func(i ir.Val) {
		blk := kb.LoadShared(b.smemChosen, i)
		b.markPageUsed(blk)
		kb.If(b.hasChosenBlocks, func() { kb.StoreU32(b.chosenBlocksAddr, kb.IAdd(chosenBase, i), blk) })
		baseP := kb.Shl(blk, kb.C2)
		sv4 := kb.ConstructVec4U32(b.mapCell(baseP), b.mapCell(kb.IAdd(baseP, kb.C1)), b.mapCell(kb.IAdd(baseP, kb.C2)), b.mapCell(kb.IAdd(baseP, kb.C3)))
		kb.StoreVec4U32NT(b.selAddr, kb.IAdd(selV4Base, i), sv4)
	})
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		pooledEnd := kb.Shl(b.nValidKV, kb.C2)
		rem := kb.ISub(b.nKV, pooledEnd)
		kb.If(kb.UGt(rem, kb.C0), func() { b.markPageUsed(b.nValidKV) })
		kb.ForU32(kb.C0, rem, kb.C1, func(r ir.Val) {
			kb.StoreU32(b.selAddr, kb.IAdd(b.selBase, kb.IAdd(b.c2048, r)), b.mapCell(kb.IAdd(pooledEnd, r)))
		})
		kb.StoreU32(b.widthsBuf, b.t, kb.IAdd(b.c2048, rem))
	})
}

func qsaTopKSelectV3IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_topk_select_v3", 256, pcTypes, pcOffs)
	b := topKV3Builder{
		kb: kb, smemHist: kb.DeclareSharedU32(2048), smemChosen: kb.DeclareSharedU32(512),
		smemSurv: kb.DeclareSharedU32(1024), smemCtrl: kb.DeclareSharedU32(20), smemMaxRed: kb.DeclareSharedF32(8),
		vAcc: kb.DeclareLocal(ir.TU32, kb.C0), vFound: kb.DeclareLocal(ir.TU32, kb.C0),
		vEqCnt: kb.DeclareLocal(ir.TU32, kb.C0), vEqMask: kb.DeclareLocal(ir.TU32, kb.C0),
		vEqRank: kb.DeclareLocal(ir.TU32, kb.C0), vBasePos: kb.DeclareLocal(ir.TU32, kb.C0), vNBlocks: kb.DeclareLocal(ir.TU32, kb.C0),
		t: kb.WGIdX(), lid: kb.LocalIdx(),
	}
	pcBasePos, pcNBlocks := kb.ArgU32(6), kb.ArgU32(8)
	b.T, b.resCells, b.selStride, b.topKB = kb.ArgU32(7), kb.ArgU32(9), kb.ArgU32(10), kb.ArgU32(11)
	b.usedBitsAddr, b.chosenBlocksAddr = kb.ArgU64(12), kb.ArgU64(13)
	flagsPC, liveBasePosAddr := kb.ArgU32(14), kb.ArgU64(16)
	b.sgAddr, b.candBlocksAddr, b.candCount, b.tileBase = kb.ArgU64(17), kb.ArgU64(18), kb.ArgU32(19), kb.ArgU32(20)
	cU64Zero := kb.U64(0)
	b.hasCand = kb.INeU64(b.candBlocksAddr, cU64Zero)
	b.isRefCount = kb.LogAnd(kb.INeU64(b.chosenBlocksAddr, cU64Zero), kb.INe(kb.BitAnd(flagsPC, kb.C8), kb.C0))
	kb.StoreLocal(b.vBasePos, pcBasePos)
	kb.StoreLocal(b.vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBasePosAddr, cU64Zero), func() {
		lb := kb.LoadU32(liveBasePosAddr, kb.C0)
		kb.StoreLocal(b.vBasePos, lb)
		kb.StoreLocal(b.vNBlocks, kb.Shr(kb.IAdd(lb, b.T), kb.C2))
	})
	b.basePos, b.nBlocks = kb.LoadLocal(b.vBasePos), kb.LoadLocal(b.vNBlocks)
	b.hasUsedBits = kb.INeU64(b.usedBitsAddr, cU64Zero)
	b.hasChosenBlocks = kb.LogAnd(kb.INeU64(b.chosenBlocksAddr, cU64Zero), kb.LogNot(b.isRefCount))
	b.useRawLogical = kb.IEq(b.resCells, kb.C0)
	b.resSafe = kb.Select(b.useRawLogical, kb.C1, b.resCells)
	b.c9, b.c10, b.c15, b.c17, b.c20, b.c31 = kb.U32(9), kb.U32(10), kb.U32(15), kb.U32(17), kb.U32(20), kb.U32(31)
	b.c127, b.c255, b.c256, b.c512, b.c1024 = kb.U32(127), kb.U32(255), kb.U32(256), kb.U32(512), kb.U32(1024)
	b.c2047, b.c2048, b.c2051, b.cMaxU32 = kb.U32(2047), kb.U32(2048), kb.U32(2051), kb.U32(0xFFFFFFFF)

	kb.If(kb.ULt(b.t, b.T), func() {
		b.scV4Buf, b.gmU32Buf, b.selAddr, b.widthsBuf = kb.ArgU64(2), kb.ArgU64(3), kb.ArgU64(4), kb.ArgU64(5)
		b.nKV = kb.IAdd(kb.IAdd(b.basePos, b.t), kb.C1)
		b.selBase = kb.IMul(b.t, b.selStride)
		kb.If(kb.ULt(b.nKV, kb.IAdd(b.c2051, kb.C1)), func() {
			kb.ForU32(b.lid, b.nKV, b.c256, func(p ir.Val) { kb.StoreU32(b.selAddr, kb.IAdd(b.selBase, p), b.mapCell(p)) })
			kb.ForU32(b.lid, kb.Shr(kb.IAdd(b.nKV, kb.C3), kb.C2), b.c256, func(pg ir.Val) { b.markPageUsed(pg) })
			kb.If(kb.IEq(b.lid, kb.C0), func() { kb.StoreU32(b.widthsBuf, b.t, b.nKV) })
		})
		kb.If(kb.UGt(b.nKV, b.c2051), b.emitLongContext)
	})
	return kb.Build()
}
