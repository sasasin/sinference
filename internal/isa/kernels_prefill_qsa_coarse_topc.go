package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSACoarseTopCSpec selects the top CandCount candidate block IDs per 64-query tile
// using a 4-bank 512-bin FP16 histogram + SuperGroupMax skipping + wave-aggregated compaction.
// Grid = (NTiles, 1, 1), local_size_x = 256. Uses QSACoarseTopCPushConst.
func QSACoarseTopCSpec() rdna4.KernelSpec {
	return BuildQSACoarseTopCRawSpec()
}

type coarseTopCIRBuilder struct {
	kb                                        *KB
	smemHist, smemCtrl, smemMaxRed            ir.SharedArray
	vAcc, vFound, vPinCnt                     ir.LocalVar
	vGtMask, vGtCnt, vEqMask, vEqCnt          ir.LocalVar
	vSlotPos, vEqBase, vOutBase               ir.LocalVar
	ti, lid, lane, subID                      ir.Val
	basePos, T, nTiles, nBlocks, candCount    ir.Val
	c15, c64, c127, c255, c256, c511, c2048   ir.Val
	cMaxU32, cfTiny, cfPinThresh, cf510       ir.Val
	scV4Buf, sgBuf, candBuf                   ir.Val
	nValid, candBase, nValidGroups, nValidSG  ir.Val
	scBase, sgBase, sgInChunk, inSG, bktScale ir.Val
}

func (b *coarseTopCIRBuilder) scoreToBkt(vF32 ir.Val) ir.Val {
	kb := b.kb
	u := kb.F32ToU32(kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), b.bktScale), kb.CF0, b.cf510))
	return kb.Select(kb.FGe(vF32, b.cfPinThresh), b.c511, u)
}

func (b *coarseTopCIRBuilder) emitPass1Hist() {
	kb := b.kb
	histBank := kb.BitAnd(b.lid, kb.C3)
	kb.ForU32(kb.C0, b.nValidSG, kb.C16, func(sgChunk ir.Val) {
		sg := kb.IAdd(sgChunk, b.sgInChunk)
		kb.If(kb.ULt(sg, b.nValidSG), func() {
			sgVal := kb.LoadF32(b.sgBuf, kb.IAdd(b.sgBase, sg))
			g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
			kb.If(kb.LogAnd(kb.FGt(sgVal, kb.CF0), kb.ULt(g, b.nValidGroups)), func() {
				b.histGroup(g, histBank)
			})
		})
	})
	pinWave := kb.SubgroupUAdd(kb.LoadLocal(b.vPinCnt))
	kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.UGt(pinWave, kb.C0)), func() {
		kb.AtomicAddSharedU32(b.smemHist, kb.Shl(b.c511, kb.C2), pinWave)
	})
	kb.WorkgroupBarrier()
	b0Off := kb.Shl(b.lid, kb.C2)
	s0 := kb.IAdd(
		kb.IAdd(kb.LoadShared(b.smemHist, b0Off), kb.LoadShared(b.smemHist, kb.IAdd(b0Off, kb.C1))),
		kb.IAdd(kb.LoadShared(b.smemHist, kb.IAdd(b0Off, kb.C2)), kb.LoadShared(b.smemHist, kb.IAdd(b0Off, kb.C3))),
	)
	b1Idx := kb.IAdd(b.lid, b.c256)
	b1Off := kb.Shl(b1Idx, kb.C2)
	s1 := kb.IAdd(
		kb.IAdd(kb.LoadShared(b.smemHist, b1Off), kb.LoadShared(b.smemHist, kb.IAdd(b1Off, kb.C1))),
		kb.IAdd(kb.LoadShared(b.smemHist, kb.IAdd(b1Off, kb.C2)), kb.LoadShared(b.smemHist, kb.IAdd(b1Off, kb.C3))),
	)
	kb.WorkgroupBarrier()
	kb.StoreShared(b.smemHist, b.lid, s0)
	kb.StoreShared(b.smemHist, b1Idx, s1)
	kb.WorkgroupBarrier()
}

func (b *coarseTopCIRBuilder) histGroup(g, histBank ir.Val) {
	kb := b.kb
	sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.scBase, g))
	bStart := kb.Shl(g, kb.C3)
	for wi := range uint32(4) {
		wCur := kb.Extract(sv4, wi)
		vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
		for bp := range uint32(2) {
			blk := kb.IAdd(bStart, kb.U32(wi*2+bp))
			kb.If(kb.ULt(blk, b.nValid), func() {
				bkt := b.scoreToBkt(vals[bp])
				kb.If(kb.UGt(bkt, kb.C0), func() {
					kb.IfElse(kb.IEq(bkt, b.c511), func() {
						kb.StoreLocal(b.vPinCnt, kb.IAdd(kb.LoadLocal(b.vPinCnt), kb.C1))
					}, func() {
						kb.AtomicAddSharedU32(b.smemHist, kb.BitOr(kb.Shl(bkt, kb.C2), histBank), kb.C1)
					})
				})
			})
		}
	}
}

func (b *coarseTopCIRBuilder) findThresh() (ir.Val, ir.Val) {
	kb := b.kb
	revOff := kb.Shl(b.subID, kb.C6)
	wSum := kb.C0
	for j := range uint32(2) {
		bkt := kb.ISub(b.c511, kb.IAdd(revOff, kb.IAdd(kb.U32(j*32), b.lane)))
		wSum = kb.IAdd(wSum, kb.Select(kb.UGt(bkt, kb.C0), kb.LoadShared(b.smemHist, bkt), kb.C0))
	}
	wTot := kb.SubgroupUAdd(wSum)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemCtrl, kb.IAdd(kb.C8, b.subID), wTot) })
	kb.WorkgroupBarrier()
	prefBefore, totAll := kb.C0, kb.C0
	for w := range uint32(8) {
		cw := kb.U32(w)
		wv := kb.LoadShared(b.smemCtrl, kb.IAdd(kb.C8, cw))
		prefBefore = kb.IAdd(prefBefore, kb.Select(kb.ULt(cw, b.subID), wv, kb.C0))
		totAll = kb.IAdd(totAll, wv)
	}
	kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.LogAnd(kb.ULt(prefBefore, b.candCount), kb.UGe(kb.IAdd(prefBefore, wTot), b.candCount))), func() {
		kb.StoreLocal(b.vAcc, prefBefore)
		kb.StoreLocal(b.vFound, kb.C0)
		kb.ForU32(kb.C0, b.c64, kb.C1, func(k ir.Val) {
			kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
				bkt := kb.ISub(b.c511, kb.IAdd(revOff, k))
				cnt := kb.Select(kb.UGt(bkt, kb.C0), kb.LoadShared(b.smemHist, bkt), kb.C0)
				cur := kb.LoadLocal(b.vAcc)
				nxt := kb.IAdd(cur, cnt)
				kb.If(kb.UGe(nxt, b.candCount), func() {
					kb.StoreShared(b.smemCtrl, kb.C0, bkt)
					kb.StoreShared(b.smemCtrl, kb.C1, cur)
					kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.candCount, cur))
					kb.StoreLocal(b.vFound, kb.C1)
				})
				kb.StoreLocal(b.vAcc, nxt)
			})
		})
	})
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.If(kb.ULt(totAll, b.candCount), func() {
			kb.StoreShared(b.smemCtrl, kb.C0, kb.C0)
			kb.StoreShared(b.smemCtrl, kb.C1, totAll)
			kb.StoreShared(b.smemCtrl, kb.C3, kb.ISub(b.candCount, totAll))
		})
		kb.StoreShared(b.smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C4, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C5, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C6, kb.C0)
	})
	kb.WorkgroupBarrier()
	return kb.LoadShared(b.smemCtrl, kb.C0), kb.LoadShared(b.smemCtrl, kb.C3)
}

func (b *coarseTopCIRBuilder) emitPass2Compact(threshBkt, eqLimit ir.Val) {
	kb := b.kb
	kb.ForU32(b.lid, b.nValidSG, b.c256, func(sg ir.Val) {
		kb.If(kb.UGe(b.scoreToBkt(kb.LoadF32(b.sgBuf, kb.IAdd(b.sgBase, sg))), threshBkt), func() {
			slot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C5, kb.C1)
			kb.IfElse(kb.ULt(slot, b.c2048), func() { kb.StoreShared(b.smemHist, slot, sg) }, func() { kb.StoreShared(b.smemCtrl, kb.C6, kb.C1) })
		})
	})
	kb.WorkgroupBarrier()
	survOv := kb.INe(kb.LoadShared(b.smemCtrl, kb.C6), kb.C0)
	nSurv := kb.Select(survOv, b.nValidSG, kb.LoadShared(b.smemCtrl, kb.C5))
	kb.ForU32(kb.C0, nSurv, kb.C16, func(sChunk ir.Val) {
		b.emitPass2Chunk(sChunk, nSurv, survOv, threshBkt, eqLimit)
	})
}

func (b *coarseTopCIRBuilder) emitPass2Chunk(sChunk, nSurv, survOv, threshBkt, eqLimit ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vGtMask, kb.C0)
	kb.StoreLocal(b.vGtCnt, kb.C0)
	kb.StoreLocal(b.vEqMask, kb.C0)
	kb.StoreLocal(b.vEqCnt, kb.C0)
	sIdx := kb.IAdd(sChunk, b.sgInChunk)
	sg := kb.Select(kb.ULt(sIdx, nSurv), kb.Select(survOv, sIdx, kb.LoadShared(b.smemHist, kb.Select(survOv, kb.C0, sIdx))), kb.C0)
	g := kb.IAdd(kb.Shl(sg, kb.C4), b.inSG)
	bStart := kb.Shl(g, kb.C3)
	kb.If(kb.LogAnd(kb.ULt(sIdx, nSurv), kb.ULt(g, b.nValidGroups)), func() {
		b.classifyPass2Group(sg, g, bStart, threshBkt)
	})
	eqCnt := kb.LoadLocal(b.vEqCnt)
	eqInW := kb.SubgroupExclusiveAddU32(eqCnt)
	eqWTot := kb.SubgroupUAdd(eqCnt)
	kb.StoreLocal(b.vEqBase, kb.C0)
	kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.UGt(eqWTot, kb.C0)), func() {
		kb.StoreLocal(b.vEqBase, kb.AtomicAddSharedU32(b.smemCtrl, kb.C4, eqWTot))
	})
	eqStart := kb.IAdd(kb.SubgroupShuffle(kb.LoadLocal(b.vEqBase), kb.C0), eqInW)
	eqAvail := kb.Select(kb.ULt(eqStart, eqLimit), kb.ISub(eqLimit, eqStart), kb.C0)
	eqTake := kb.Select(kb.ULt(eqCnt, eqAvail), eqCnt, eqAvail)
	gtCnt := kb.LoadLocal(b.vGtCnt)
	totLane := kb.IAdd(gtCnt, eqTake)
	totInW := kb.SubgroupExclusiveAddU32(totLane)
	totWTot := kb.SubgroupUAdd(totLane)
	kb.StoreLocal(b.vOutBase, kb.C0)
	kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.UGt(totWTot, kb.C0)), func() {
		kb.StoreLocal(b.vOutBase, kb.AtomicAddSharedU32(b.smemCtrl, kb.C2, totWTot))
	})
	outBase := kb.SubgroupShuffle(kb.LoadLocal(b.vOutBase), kb.C0)
	kb.If(kb.UGt(totLane, kb.C0), func() {
		b.writePass2Masks(bStart, kb.IAdd(outBase, totInW), gtCnt, eqTake)
	})
}

func (b *coarseTopCIRBuilder) classifyPass2Group(sg, g, bStart, threshBkt ir.Val) {
	kb := b.kb
	sgVal := kb.LoadF32(b.sgBuf, kb.IAdd(b.sgBase, sg))
	kb.IfElse(kb.FGt(sgVal, kb.CF0), func() {
		sv4 := kb.LoadVec4U32NT(b.scV4Buf, kb.IAdd(b.scBase, g))
		for wi := range uint32(4) {
			wCur := kb.Extract(sv4, wi)
			vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
			for bp := range uint32(2) {
				bitIdx := kb.U32(wi*2 + bp)
				blk := kb.IAdd(bStart, bitIdx)
				kb.If(kb.ULt(blk, b.nValid), func() {
					bkt := b.scoreToBkt(vals[bp])
					kb.IfElse(kb.UGt(bkt, threshBkt), func() {
						kb.StoreLocal(b.vGtCnt, kb.IAdd(kb.LoadLocal(b.vGtCnt), kb.C1))
						kb.StoreLocal(b.vGtMask, kb.BitOr(kb.LoadLocal(b.vGtMask), kb.Shl(kb.C1, bitIdx)))
					}, func() {
						kb.If(kb.IEq(bkt, threshBkt), func() {
							kb.StoreLocal(b.vEqCnt, kb.IAdd(kb.LoadLocal(b.vEqCnt), kb.C1))
							kb.StoreLocal(b.vEqMask, kb.BitOr(kb.LoadLocal(b.vEqMask), kb.Shl(kb.C1, bitIdx)))
						})
					})
				})
			}
		}
	}, func() {
		kb.If(kb.IEq(threshBkt, kb.C0), func() {
			remB := kb.ISub(b.nValid, bStart)
			cnt := kb.Select(kb.ULt(remB, kb.C8), remB, kb.C8)
			mask := kb.Select(kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), b.c255)
			kb.StoreLocal(b.vEqCnt, cnt)
			kb.StoreLocal(b.vEqMask, mask)
		})
	})
}

func (b *coarseTopCIRBuilder) writePass2Masks(bStart, slotStart, gtCnt, eqTake ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vSlotPos, slotStart)
	gtMask := kb.LoadLocal(b.vGtMask)
	kb.If(kb.UGt(gtCnt, kb.C0), func() {
		for bitIdx := range uint32(8) {
			kb.If(kb.INe(kb.BitAnd(gtMask, kb.U32(1<<bitIdx)), kb.C0), func() {
				sp := kb.LoadLocal(b.vSlotPos)
				kb.If(kb.ULt(sp, b.candCount), func() { kb.StoreU32(b.candBuf, kb.IAdd(b.candBase, sp), kb.IAdd(bStart, kb.U32(bitIdx))) })
				kb.StoreLocal(b.vSlotPos, kb.IAdd(sp, kb.C1))
			})
		}
	})
	kb.If(kb.UGt(eqTake, kb.C0), func() {
		eqMask := kb.LoadLocal(b.vEqMask)
		kb.StoreLocal(b.vEqBase, kb.C0)
		for bitIdx := range uint32(8) {
			kb.If(kb.INe(kb.BitAnd(eqMask, kb.U32(1<<bitIdx)), kb.C0), func() {
				tk := kb.LoadLocal(b.vEqBase)
				kb.If(kb.ULt(tk, eqTake), func() {
					sp := kb.LoadLocal(b.vSlotPos)
					kb.If(kb.ULt(sp, b.candCount), func() { kb.StoreU32(b.candBuf, kb.IAdd(b.candBase, sp), kb.IAdd(bStart, kb.U32(bitIdx))) })
					kb.StoreLocal(b.vSlotPos, kb.IAdd(sp, kb.C1))
					kb.StoreLocal(b.vEqBase, kb.IAdd(tk, kb.C1))
				})
			})
		}
	})
}

func (b *coarseTopCIRBuilder) emitTile() {
	kb := b.kb
	b.scV4Buf, b.sgBuf, b.candBuf = kb.ArgU64(0), kb.ArgU64(1), kb.ArgU64(2)
	tokEndRaw := kb.IMul(kb.IAdd(b.ti, kb.C1), b.c64)
	tokEnd := kb.Select(kb.ULt(tokEndRaw, b.T), tokEndRaw, b.T)
	validRaw := kb.Shr(kb.IAdd(b.basePos, tokEnd), kb.C2)
	b.nValid = kb.Select(kb.ULt(validRaw, b.nBlocks), validRaw, b.nBlocks)
	b.candBase = kb.IMul(b.ti, b.candCount)
	kb.IfElse(kb.LogNot(kb.UGt(b.nValid, b.candCount)), func() {
		kb.ForU32(b.lid, b.candCount, b.c256, func(i ir.Val) {
			kb.StoreU32(b.candBuf, kb.IAdd(b.candBase, i), kb.Select(kb.ULt(i, b.nValid), i, b.cMaxU32))
		})
	}, func() {
		nGroups := kb.Shr(kb.IAdd(b.nBlocks, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(b.nBlocks, b.c127), kb.C7)
		b.nValidGroups = kb.Shr(kb.IAdd(b.nValid, kb.C7), kb.C3)
		b.nValidSG = kb.Shr(kb.IAdd(b.nValid, b.c127), kb.C7)
		b.scBase, b.sgBase = kb.IMul(b.ti, nGroups), kb.IMul(b.ti, nSuperGroups)
		b.sgInChunk, b.inSG = kb.Shr(b.lid, kb.C4), kb.BitAnd(b.lid, b.c15)
		b.cfPinThresh, b.cf510 = kb.F32(65000.0), kb.F32(510.0)
		maxPart := kb.ForU32Accum(b.lid, b.nValidSG, b.c256, kb.CF0, func(sg, curM ir.Val) ir.Val {
			v := kb.LoadF32(b.sgBuf, kb.IAdd(b.sgBase, sg))
			return kb.FMax(curM, kb.Select(kb.FLt(v, b.cfPinThresh), v, kb.CF0))
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemMaxRed, b.subID, subM) })
		kb.WorkgroupBarrier()
		maxSc := kb.LoadShared(b.smemMaxRed, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxSc = kb.FMax(maxSc, kb.LoadShared(b.smemMaxRed, kb.U32(s)))
		}
		b.bktScale = kb.Select(kb.FGt(maxSc, b.cfTiny), kb.FDiv(b.cf510, maxSc), kb.CF0)
		kb.ForU32(b.lid, b.c2048, b.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
		kb.If(kb.ULt(b.lid, kb.C32), func() { kb.StoreShared(b.smemCtrl, b.lid, kb.C0) })
		kb.StoreLocal(b.vPinCnt, kb.C0)
		kb.WorkgroupBarrier()
		b.emitPass1Hist()
		threshBkt, eqLimit := b.findThresh()
		b.emitPass2Compact(threshBkt, eqLimit)
	})
}

func qsaCoarseTopCIRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44}
	kb := NewKB("qsa_coarse_top_c", 256, pcTypes, pcOffs)
	b := coarseTopCIRBuilder{
		kb: kb, smemHist: kb.DeclareSharedU32(2048), smemCtrl: kb.DeclareSharedU32(32), smemMaxRed: kb.DeclareSharedF32(8),
		vAcc: kb.DeclareLocal(ir.TU32, kb.C0), vFound: kb.DeclareLocal(ir.TU32, kb.C0), vPinCnt: kb.DeclareLocal(ir.TU32, kb.C0),
		vGtMask: kb.DeclareLocal(ir.TU32, kb.C0), vGtCnt: kb.DeclareLocal(ir.TU32, kb.C0),
		vEqMask: kb.DeclareLocal(ir.TU32, kb.C0), vEqCnt: kb.DeclareLocal(ir.TU32, kb.C0),
		vSlotPos: kb.DeclareLocal(ir.TU32, kb.C0), vEqBase: kb.DeclareLocal(ir.TU32, kb.C0), vOutBase: kb.DeclareLocal(ir.TU32, kb.C0),
		ti: kb.WGIdX(), lid: kb.LocalIdx(), lane: kb.SubLane(), subID: kb.Shr(kb.LocalIdx(), kb.C5),
		basePos: kb.ArgU32(3), T: kb.ArgU32(4), nTiles: kb.ArgU32(5), nBlocks: kb.ArgU32(6), candCount: kb.ArgU32(7),
		c15: kb.U32(15), c64: kb.U32(64), c127: kb.U32(127), c255: kb.U32(255),
		c256: kb.U32(256), c511: kb.U32(511), c2048: kb.U32(2048), cMaxU32: kb.U32(0xFFFFFFFF), cfTiny: kb.F32(1e-30),
	}
	kb.If(kb.ULt(b.ti, b.nTiles), b.emitTile)
	return kb.Build()
}
