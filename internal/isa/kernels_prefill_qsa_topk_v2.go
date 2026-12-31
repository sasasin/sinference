package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

type topKV2Builder struct {
	kb                                     *KB
	smemHist, smemChosen, smemCtrl         ir.SharedArray
	smemMaxRed                             ir.SharedArray
	vAcc, vFound, vEqCnt, vEqMask, vEqRank ir.LocalVar
	vBasePos, vNBlocks                     ir.LocalVar

	t, lid, lane, subID            ir.Val
	basePos, T, nBlocks            ir.Val
	resCells, selStride, topKB     ir.Val
	usedBitsAddr, chosenBlocksAddr ir.Val
	hasUsedBits, hasChosenBlocks   ir.Val
	useRawLogical, resSafe         ir.Val
	c31, c256, c512, c2048, c2051  ir.Val
	c2047                          ir.Val
	scV4Buf, gmBuf, selAddr        ir.Val
	widthsBuf                      ir.Val
	nKV, selBase, nValid, gmBase   ir.Val
	nValidGroups, bktScale         ir.Val
	cf2047                         ir.Val
}

func (b *topKV2Builder) mapCell(p ir.Val) ir.Val {
	return b.kb.Select(b.useRawLogical, p, b.kb.UMod(p, b.resSafe))
}

func (b *topKV2Builder) markPageUsed(pg ir.Val) {
	kb := b.kb
	kb.If(b.hasUsedBits, func() {
		wordIdx := kb.Shr(pg, kb.C5)
		bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, b.c31))
		kb.If(kb.IEq(kb.BitAnd(kb.LoadU32(b.usedBitsAddr, wordIdx), bitMask), kb.C0), func() {
			kb.AtomicOrGlobalU32(b.usedBitsAddr, wordIdx, bitMask)
		})
	})
}

func (b *topKV2Builder) scoreToBkt(vF32 ir.Val) ir.Val {
	kb := b.kb
	cl := kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), b.bktScale), kb.CF0, b.cf2047)
	return kb.F32ToU32(cl)
}

func (b *topKV2Builder) scanBuckets(storeFloor bool) {
	kb := b.kb
	kb.ForU32(kb.C0, kb.C8, kb.C1, func(wv ir.Val) {
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			ws := kb.LoadShared(b.smemCtrl, kb.IAdd(kb.C8, wv))
			cur := kb.LoadLocal(b.vAcc)
			nxt := kb.IAdd(cur, ws)
			kb.IfElse(kb.UGe(nxt, b.topKB), func() {
				b.scanWaveBuckets(kb.Shl(wv, kb.C5), storeFloor)
			}, func() {
				kb.StoreLocal(b.vAcc, nxt)
			})
		})
	})
}

func (b *topKV2Builder) scanWaveBuckets(wBase ir.Val, storeFloor bool) {
	kb := b.kb
	kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci ir.Val) {
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			chIdx := kb.IAdd(wBase, ci)
			cs := kb.LoadShared(b.smemChosen, chIdx)
			cCur := kb.LoadLocal(b.vAcc)
			cNxt := kb.IAdd(cCur, cs)
			kb.IfElse(kb.UGe(cNxt, b.topKB), func() {
				b.scanChunkBuckets(kb.Shl(chIdx, kb.C3), storeFloor)
			}, func() {
				kb.StoreLocal(b.vAcc, cNxt)
			})
		})
	})
}

func (b *topKV2Builder) scanChunkBuckets(chRevBase ir.Val, storeFloor bool) {
	kb := b.kb
	kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			bkt := kb.ISub(b.c2047, kb.IAdd(chRevBase, k))
			cnt := kb.LoadShared(b.smemHist, bkt)
			bCur := kb.LoadLocal(b.vAcc)
			bNxt := kb.IAdd(bCur, cnt)
			kb.If(kb.UGe(bNxt, b.topKB), func() {
				if storeFloor {
					kb.StoreShared(b.smemCtrl, kb.C5, bkt)
				} else {
					kb.StoreShared(b.smemCtrl, kb.C0, bkt)
					kb.StoreShared(b.smemCtrl, kb.C1, bCur)
					kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.topKB, bCur))
				}
				kb.StoreLocal(b.vFound, kb.C1)
			})
			kb.StoreLocal(b.vAcc, bNxt)
		})
	})
}

func (b *topKV2Builder) emitPass0And1() ir.Val {
	kb := b.kb
	kb.ForU32(b.lid, b.c2048, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
	kb.If(kb.ULt(b.lid, kb.C8), func() { kb.StoreShared(b.smemCtrl, b.lid, kb.C0) })
	kb.WorkgroupBarrier()

	nFullGroups := kb.Shr(b.nValid, kb.C3)
	kb.If(kb.UGe(nFullGroups, b.topKB), func() {
		kb.ForU32(b.lid, nFullGroups, b.c256, func(g ir.Val) {
			gmBkt := b.scoreToBkt(kb.LoadF32(b.gmBuf, kb.IAdd(b.gmBase, g)))
			kb.If(kb.UGt(gmBkt, kb.C0), func() { kb.AtomicAddSharedU32(b.smemHist, gmBkt, kb.C1) })
		})
		kb.WorkgroupBarrier()
		b.emitWaveSumHist()
		kb.If(kb.IEq(b.lid, kb.C0), func() {
			kb.StoreLocal(b.vAcc, kb.C0)
			kb.StoreLocal(b.vFound, kb.C0)
			kb.StoreShared(b.smemCtrl, kb.C5, kb.C0)
			b.scanBuckets(true)
		})
		kb.WorkgroupBarrier()
		kb.ForU32(b.lid, b.c2048, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
		kb.WorkgroupBarrier()
	})
	gmFloorBkt := kb.LoadShared(b.smemCtrl, kb.C5)

	kb.ForU32(b.lid, b.nValidGroups, b.c256, func(g ir.Val) {
		gmBkt := b.scoreToBkt(kb.LoadF32(b.gmBuf, kb.IAdd(b.gmBase, g)))
		pass1Hit := kb.LogOr(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, gmFloorBkt)), kb.IEq(g, nFullGroups))
		kb.If(pass1Hit, func() { b.histGroupBlocks(g, gmFloorBkt) })
	})
	kb.WorkgroupBarrier()
	return gmFloorBkt
}

func (b *topKV2Builder) emitWaveSumHist() {
	kb := b.kb
	revBase := kb.Shl(b.lid, kb.C3)
	cSum := kb.C0
	for k := range uint32(8) {
		cSum = kb.IAdd(cSum, kb.LoadShared(b.smemHist, kb.ISub(b.c2047, kb.IAdd(revBase, kb.U32(k)))))
	}
	kb.StoreShared(b.smemChosen, b.lid, cSum)
	wSum := kb.SubgroupUAdd(cSum)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemCtrl, kb.IAdd(kb.C8, b.subID), wSum) })
	kb.WorkgroupBarrier()
}

func (b *topKV2Builder) histGroupBlocks(g, gmFloorBkt ir.Val) {
	kb := b.kb
	sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.gmBase, g))
	bStart := kb.Shl(g, kb.C3)
	for wi := range uint32(4) {
		w := kb.Extract(sv4, wi)
		vals := [2]ir.Val{kb.UnpackFP16Low(w), kb.UnpackFP16High(w)}
		for pair := range uint32(2) {
			blk := kb.IAdd(bStart, kb.U32(wi*2+pair))
			kb.If(kb.ULt(blk, b.nValid), func() {
				bkt := b.scoreToBkt(vals[pair])
				kb.If(kb.LogAnd(kb.UGt(bkt, kb.C0), kb.UGe(bkt, gmFloorBkt)), func() {
					kb.AtomicAddSharedU32(b.smemHist, bkt, kb.C1)
				})
			})
		}
	}
}

func (b *topKV2Builder) collectStrictAbove(threshBkt ir.Val) {
	kb := b.kb
	kb.ForU32(b.lid, b.nValidGroups, b.c256, func(g ir.Val) {
		gmBkt := b.scoreToBkt(kb.LoadF32(b.gmBuf, kb.IAdd(b.gmBase, g)))
		kb.If(kb.UGt(gmBkt, threshBkt), func() {
			b.collectStrictGroup(g, threshBkt)
		})
	})
	kb.WorkgroupBarrier()
}

func (b *topKV2Builder) collectStrictGroup(g, threshBkt ir.Val) {
	kb := b.kb
	sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.gmBase, g))
	bStart := kb.Shl(g, kb.C3)
	for wi := range uint32(4) {
		w := kb.Extract(sv4, wi)
		vals := [2]ir.Val{kb.UnpackFP16Low(w), kb.UnpackFP16High(w)}
		for pair := range uint32(2) {
			blk := kb.IAdd(bStart, kb.U32(wi*2+pair))
			kb.If(kb.ULt(blk, b.nValid), func() {
				bkt := b.scoreToBkt(vals[pair])
				kb.If(kb.UGt(bkt, threshBkt), func() {
					slot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C2, kb.C1)
					kb.If(kb.ULt(slot, b.topKB), func() { kb.StoreShared(b.smemChosen, slot, blk) })
				})
			})
		}
	}
}

func (b *topKV2Builder) collectEqTieBreak(threshBkt, strictCount, eqLimit ir.Val) {
	kb := b.kb
	kb.If(kb.UGt(eqLimit, kb.C0), func() {
		kb.ForU32(kb.C0, b.nValidGroups, b.c256, func(gBase ir.Val) {
			curEq := kb.LoadShared(b.smemCtrl, kb.C4)
			kb.If(kb.ULt(curEq, eqLimit), func() {
				b.collectEqChunk(gBase, curEq, threshBkt, strictCount, eqLimit)
			})
		})
	})
}

func (b *topKV2Builder) collectEqChunk(gBase, curEq, threshBkt, strictCount, eqLimit ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vEqCnt, kb.C0)
	kb.StoreLocal(b.vEqMask, kb.C0)
	g := kb.IAdd(gBase, b.lid)
	kb.If(kb.ULt(g, b.nValidGroups), func() {
		gmBkt := b.scoreToBkt(kb.LoadF32(b.gmBuf, kb.IAdd(b.gmBase, g)))
		kb.If(kb.UGe(gmBkt, threshBkt), func() { b.markEqInGroup(g, threshBkt) })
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

func (b *topKV2Builder) markEqInGroup(g, threshBkt ir.Val) {
	kb := b.kb
	sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.gmBase, g))
	bStart := kb.Shl(g, kb.C3)
	for wi := range uint32(4) {
		w := kb.Extract(sv4, wi)
		vals := [2]ir.Val{kb.UnpackFP16Low(w), kb.UnpackFP16High(w)}
		for pair := range uint32(2) {
			bitIdx := wi*2 + pair
			blk := kb.IAdd(bStart, kb.U32(bitIdx))
			kb.If(kb.ULt(blk, b.nValid), func() {
				kb.If(kb.IEq(b.scoreToBkt(vals[pair]), threshBkt), func() {
					kb.StoreLocal(b.vEqCnt, kb.IAdd(kb.LoadLocal(b.vEqCnt), kb.C1))
					kb.StoreLocal(b.vEqMask, kb.BitOr(kb.LoadLocal(b.vEqMask), kb.U32(1<<bitIdx)))
				})
			})
		}
	}
}

func (b *topKV2Builder) emitLongContext() {
	kb := b.kb
	b.nValid = kb.Shr(b.nKV, kb.C2)
	nGroups := kb.Shr(kb.IAdd(b.nBlocks, kb.C7), kb.C3)
	b.gmBase = kb.IMul(b.t, nGroups)
	b.nValidGroups = kb.Shr(kb.IAdd(b.nValid, kb.C7), kb.C3)
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.cf2047 = kb.F32(2047.0)
	cfTiny := kb.F32(1e-30)

	maxPart := kb.ForU32Accum(b.lid, b.nValidGroups, b.c256, kb.CF0, func(g, curM ir.Val) ir.Val {
		return kb.FMax(curM, kb.LoadF32(b.gmBuf, kb.IAdd(b.gmBase, g)))
	})
	subM := kb.SubgroupFMax(maxPart)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemMaxRed, b.subID, subM) })
	kb.WorkgroupBarrier()
	maxSc := kb.LoadShared(b.smemMaxRed, kb.C0)
	for s := uint32(1); s < 8; s++ {
		maxSc = kb.FMax(maxSc, kb.LoadShared(b.smemMaxRed, kb.U32(s)))
	}
	b.bktScale = kb.Select(kb.FGt(maxSc, cfTiny), kb.FDiv(b.cf2047, maxSc), kb.CF0)

	b.emitPass0And1()
	b.emitWaveSumHist()
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreLocal(b.vAcc, kb.C0)
		kb.StoreLocal(b.vFound, kb.C0)
		b.scanBuckets(false)
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			totNZ := kb.LoadLocal(b.vAcc)
			kb.StoreShared(b.smemCtrl, kb.C0, kb.C0)
			kb.StoreShared(b.smemCtrl, kb.C1, totNZ)
			kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.topKB, totNZ))
		})
		kb.StoreShared(b.smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C4, kb.C0)
	})
	kb.WorkgroupBarrier()
	threshBkt := kb.LoadShared(b.smemCtrl, kb.C0)
	strictCount := kb.LoadShared(b.smemCtrl, kb.C1)
	eqLimit := kb.LoadShared(b.smemCtrl, kb.C3)
	b.collectStrictAbove(threshBkt)
	b.collectEqTieBreak(threshBkt, strictCount, eqLimit)
	b.emitSortAndWrite()
}

func (b *topKV2Builder) emitSortAndWrite() {
	kb := b.kb
	kb.ForU32(kb.C1, kb.U32(10), kb.C1, func(stage ir.Val) {
		kSize := kb.Shl(kb.C1, stage)
		kb.ForU32(kb.C0, stage, kb.C1, func(si ir.Val) {
			sub := kb.ISub(stage, si)
			subM1 := kb.ISub(sub, kb.C1)
			jDist := kb.Shl(kb.C1, subM1)
			lo := kb.BitOr(kb.Shl(kb.Shr(b.lid, subM1), sub), kb.BitAnd(b.lid, kb.ISub(jDist, kb.C1)))
			hi := kb.IAdd(lo, jDist)
			asc := kb.IEq(kb.BitAnd(lo, kSize), kb.C0)
			vLo, vHi := kb.LoadShared(b.smemChosen, lo), kb.LoadShared(b.smemChosen, hi)
			swap := kb.Select(asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
			kb.StoreShared(b.smemChosen, lo, kb.Select(swap, vHi, vLo))
			kb.StoreShared(b.smemChosen, hi, kb.Select(swap, vLo, vHi))
			kb.WorkgroupBarrier()
		})
	})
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
		pooledEnd := kb.Shl(b.nValid, kb.C2)
		rem := kb.ISub(b.nKV, pooledEnd)
		kb.If(kb.UGt(rem, kb.C0), func() { b.markPageUsed(b.nValid) })
		kb.ForU32(kb.C0, rem, kb.C1, func(r ir.Val) {
			kb.StoreU32(b.selAddr, kb.IAdd(b.selBase, kb.IAdd(b.c2048, r)), b.mapCell(kb.IAdd(pooledEnd, r)))
		})
		kb.StoreU32(b.widthsBuf, b.t, kb.IAdd(b.c2048, rem))
	})
}

// QSATopKSelectV2Spec selects exact Top-K blocks (K=512 -> 2048 KV tokens) from packed FP16 QSAScores
// with F32 GroupMax pruning and deterministic ascending tie-breaking + Bitonic Sort.
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSATopKSelectV2Spec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_topk_select_v2", 256, pcTypes, pcOffs)
	b := topKV2Builder{
		kb:         kb,
		smemHist:   kb.DeclareSharedU32(2048),
		smemChosen: kb.DeclareSharedU32(512),
		smemCtrl:   kb.DeclareSharedU32(16),
		smemMaxRed: kb.DeclareSharedF32(8),
		vAcc:       kb.DeclareLocal(ir.TU32, kb.C0),
		vFound:     kb.DeclareLocal(ir.TU32, kb.C0),
		vEqCnt:     kb.DeclareLocal(ir.TU32, kb.C0),
		vEqMask:    kb.DeclareLocal(ir.TU32, kb.C0),
		vEqRank:    kb.DeclareLocal(ir.TU32, kb.C0),
		vBasePos:   kb.DeclareLocal(ir.TU32, kb.C0),
		vNBlocks:   kb.DeclareLocal(ir.TU32, kb.C0),
		t:          kb.WGIdX(),
		lid:        kb.LocalIdx(),
	}
	pcBasePos := kb.ArgU32(6)
	b.T = kb.ArgU32(7)
	pcNBlocks := kb.ArgU32(8)
	b.resCells = kb.ArgU32(9)
	b.selStride = kb.ArgU32(10)
	b.topKB = kb.ArgU32(11)
	b.usedBitsAddr = kb.ArgU64(12)
	b.chosenBlocksAddr = kb.ArgU64(13)
	liveBasePosAddr := kb.ArgU64(16)
	cU64Zero := kb.U64(0)

	kb.StoreLocal(b.vBasePos, pcBasePos)
	kb.StoreLocal(b.vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBasePosAddr, cU64Zero), func() {
		lb := kb.LoadU32(liveBasePosAddr, kb.C0)
		kb.StoreLocal(b.vBasePos, lb)
		kb.StoreLocal(b.vNBlocks, kb.Shr(kb.IAdd(lb, b.T), kb.C2))
	})
	b.basePos = kb.LoadLocal(b.vBasePos)
	b.nBlocks = kb.LoadLocal(b.vNBlocks)
	b.hasUsedBits = kb.INeU64(b.usedBitsAddr, cU64Zero)
	b.hasChosenBlocks = kb.INeU64(b.chosenBlocksAddr, cU64Zero)
	b.useRawLogical = kb.IEq(b.resCells, kb.C0)
	b.resSafe = kb.Select(b.useRawLogical, kb.C1, b.resCells)
	b.c31 = kb.U32(31)

	kb.If(kb.ULt(b.t, b.T), func() {
		b.scV4Buf = kb.ArgU64(2)
		b.gmBuf = kb.ArgU64(3)
		b.selAddr = kb.ArgU64(4)
		b.widthsBuf = kb.ArgU64(5)
		b.c256 = kb.U32(256)
		b.c512 = kb.U32(512)
		b.c2048 = kb.U32(2048)
		b.c2051 = kb.U32(2051)
		b.c2047 = kb.U32(2047)
		b.nKV = kb.IAdd(kb.IAdd(b.basePos, b.t), kb.C1)
		b.selBase = kb.IMul(b.t, b.selStride)
		kb.If(kb.ULt(b.nKV, kb.IAdd(b.c2051, kb.C1)), func() {
			kb.ForU32(b.lid, b.nKV, b.c256, func(p ir.Val) { kb.StoreU32(b.selAddr, kb.IAdd(b.selBase, p), b.mapCell(p)) })
			nPagesShort := kb.Shr(kb.IAdd(b.nKV, kb.C3), kb.C2)
			kb.ForU32(b.lid, nPagesShort, b.c256, func(pg ir.Val) { b.markPageUsed(pg) })
			kb.If(kb.IEq(b.lid, kb.C0), func() { kb.StoreU32(b.widthsBuf, b.t, b.nKV) })
		})
		kb.If(kb.UGt(b.nKV, b.c2051), b.emitLongContext)
	})
	return kb.Build()
}
