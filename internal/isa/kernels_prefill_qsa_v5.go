package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSAIdxPoolCoarseQPushConst is the kernarg block for QSAIdxPoolCoarseQ (32 bytes).
type QSAIdxPoolCoarseQPushConst struct {
	SrcQS8Addr uint64 // [T, 132 u32] packed S8 IdxQ + 4 F32 scales
	DstQS8Addr uint64 // [NCoarseQ, 132 u32] packed S8 averaged coarse Q + 4 F32 scales
	T          uint32 // number of fine tokens in this batch
	NCoarseQ   uint32 // number of coarse queries (= nTiles * 4)
	SubQ       uint32 // tokens averaged per coarse query (e.g. 16)
	Pad0       uint32
}

// QSACoarseScorerPushConst is the kernarg block for QSACoarseScorerS8 (64 bytes).
type QSACoarseScorerPushConst struct {
	CoarseQAddr      uint64 // [NTiles*4, 132 u32] packed S8 coarse queries
	PooledKAddr      uint64 // [NBlocks, 36 u32] packed S8 pooled K blocks
	CoarseScoresAddr uint64 // [NTiles, ceil(NBlocks/8)] Vec4U32 (8 FP16 scores/group)
	CoarseSGMaxAddr  uint64 // [NTiles, ceil(NBlocks/128)] F32 supergroup maxima
	BasePos          uint32 // absolute token position of token 0 in this batch
	T                uint32 // fine token count in this batch
	NTiles           uint32 // number of 64-query tiles (= ceil(T/64))
	NBlocks          uint32 // total pooled K blocks available
	SinkBlocks       uint32 // leading sink blocks always forced to max score (e.g. 64)
	RecentBlocks     uint32 // trailing causal recent blocks always forced to max score (e.g. 512)
	SubQ             uint32 // coarse query pooling stride: 0 or 16 = 4 coarseQ/tile, 32 = 2 coarseQ/tile
	Pad1             uint32
}

// QSACoarseTopCPushConst is the kernarg block for QSACoarseTopC (48 bytes).
type QSACoarseTopCPushConst struct {
	CoarseScoresAddr uint64 // [NTiles, ceil(NBlocks/8)] Vec4U32 (8 FP16 scores/group)
	CoarseSGMaxAddr  uint64 // [NTiles, ceil(NBlocks/128)] F32 supergroup maxima
	CandBlocksAddr   uint64 // [NTiles, CandCount] u32 candidate block IDs
	BasePos          uint32 // absolute token position of token 0 in this batch
	T                uint32 // fine token count in this batch
	NTiles           uint32 // number of 64-query tiles
	NBlocks          uint32 // total pooled K blocks available
	CandCount        uint32 // candidates per tile (e.g. 16384)
	Pad0             uint32
}

// QSAIdxPoolCoarseQSpec averages SubQ consecutive packed S8 IdxQ queries into 1 packed S8 coarse query.
// Grid = (NCoarseQ, 1, 1), local_size_x = 128. Uses QSAIdxPoolCoarseQPushConst.
func QSAIdxPoolCoarseQSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 20, 24, 28}
	kb := NewKB("qsa_idx_pool_coarse_q", 128, pcTypes, pcOffs)

	var vAcc [4]ir.LocalVar
	for k := range 4 {
		vAcc[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qIdx := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	h := kb.Shr(lid, kb.C5)
	T := kb.ArgU32(2)
	nCoarseQ := kb.ArgU32(3)
	subQ := kb.ArgU32(4)

	kb.If(kb.ULt(qIdx, nCoarseQ), func() {
		srcAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)
		c24, c128, c132, cFF := kb.U32(24), kb.U32(128), kb.U32(132), kb.U32(0xFF)
		cf127, cfNeg127, cfTiny := kb.F32(127.0), kb.F32(-127.0), kb.F32(1e-30)

		t0 := kb.IMul(qIdx, subQ)
		tEndRaw := kb.IAdd(t0, subQ)
		t1 := kb.Select(kb.ULt(tEndRaw, T), tEndRaw, T)
		hWordOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
		hScOff := kb.IAdd(c128, h)

		kb.If(kb.ULt(t0, T), func() {
			kb.ForU32(t0, t1, kb.C1, func(t ir.Val) {
				rowBase := kb.IMul(t, c132)
				qSc := kb.LoadF32(srcAddr, kb.IAdd(rowBase, hScOff))
				w := kb.LoadU32(srcAddr, kb.IAdd(rowBase, hWordOff))
				offs := [4]ir.Val{kb.C0, kb.C8, kb.C16, c24}
				for k := range 4 {
					s := kb.BitFieldSExtract(w, offs[k], kb.C8)
					kb.StoreLocal(vAcc[k], kb.FMA(kb.S32ToF32(s), qSc, kb.LoadLocal(vAcc[k])))
				}
			})
		})

		var a [4]ir.Val
		for k := range 4 {
			a[k] = kb.LoadLocal(vAcc[k])
		}
		maxAbs := kb.SubgroupFMax(kb.FMax(kb.FMax(kb.FAbs(a[0]), kb.FAbs(a[1])), kb.FMax(kb.FAbs(a[2]), kb.FAbs(a[3]))))
		cntU := kb.Select(kb.ULt(t0, T), kb.ISub(t1, t0), kb.C1)
		qScOut := kb.FDiv(maxAbs, kb.FMul(cf127, kb.U32ToF32(cntU)))
		invMax := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		packByte := func(vf ir.Val) ir.Val {
			return kb.BitAnd(kb.BitcastU32(kb.F32ToS32(kb.FClamp(kb.Rndne(kb.FMul(vf, invMax)), cfNeg127, cf127))), cFF)
		}
		packed := kb.BitOr(
			kb.BitOr(packByte(a[0]), kb.Shl(packByte(a[1]), kb.C8)),
			kb.BitOr(kb.Shl(packByte(a[2]), kb.C16), kb.Shl(packByte(a[3]), c24)),
		)
		dstBase := kb.IMul(qIdx, c132)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, hWordOff), packed)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(dstAddr, kb.IAdd(dstBase, hScOff), qScOut) })
	})
	return kb.Build()
}

// QSACoarseScorerS8Spec computes Stage-1 Coarse Block Indexer scores for 16 or 32 tiles (64 coarse queries) x 128 blocks
// using 396-TOPS S8 WMMA, then max-reduces each 4 (SubQ=16) or 2 (SubQ=32) coarse queries per tile and pins Sink/Recent blocks.
// Grid = (ceil(NBlocks/128), ceil(NTiles/tilesPerWG), 1), local_size_x = 256. Uses QSACoarseScorerPushConst.
func QSACoarseScorerS8Spec() rdna4.KernelSpec {
	return BuildQSAScorerS8RawSpec(QSAScorerModeCoarse)
}

type coarseEpilogueArgs struct {
	tileBase, nTiles         ir.Val
	sinkBlocks, recentBlocks ir.Val
	isSubQ32                 ir.Val
	vGM                      ir.LocalVar
	vOutW                    [4]ir.LocalVar
}

func (c *qsaScorerS8IRCtx) emitCoarseEpilogue(a coarseEpilogueArgs) {
	kb := c.kb
	kb.WorkgroupBarrier()
	var kScReg, bPairArr [2]ir.Val
	for tn := range uint32(2) {
		bLoc := kb.IAdd(c.subNInWG, kb.IAdd(kb.U32(tn*16), c.rnLane))
		kScReg[tn] = kb.LoadShared(c.smemSc, bLoc)
		bPairArr[tn] = kb.Shr(bLoc, kb.C1)
	}
	isEvenLane := kb.IEq(kb.BitAnd(c.lane, kb.C1), kb.C0)
	for tm := range uint32(2) {
		tLocBase := kb.IAdd(c.subMInWG, kb.U32(tm*16))
		for e := range uint32(8) {
			mLoc := kb.IAdd(tLocBase, kb.IAdd(c.rmBase, kb.U32(e)))
			mRowK := kb.IMul(mLoc, c.c66)
			for tn := range uint32(2) {
				sc := kb.FClamp(kb.FMul(kb.LoadLocal(c.accSc[tm][tn][e]), kScReg[tn]), kb.CF0, c.cfClampHi)
				partner := kb.SubgroupShuffleXor(sc, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(c.smemK, kb.IAdd(mRowK, bPairArr[tn]), kb.PackHalf2x16(sc, partner))
				})
			}
		}
	}
	kb.WorkgroupBarrier()

	nGroups := kb.Shr(kb.IAdd(c.nBlocks, kb.C7), kb.C3)
	nSuperGroups := kb.Shr(kb.IAdd(c.nBlocks, c.c127), kb.C7)
	stR := kb.Shr(c.lid, kb.C4)
	stC16 := kb.BitAnd(c.lid, c.c15)
	stCU32 := kb.Shl(stC16, kb.C2)
	gGlob := kb.IAdd(kb.Shl(c.wgB, kb.C4), stC16)
	gOk := kb.ULt(gGlob, nGroups)
	bGrpStart := kb.Shl(gGlob, kb.C3)
	nPasses := kb.Select(a.isSubQ32, kb.C2, kb.C1)
	kb.ForU32(kb.C0, nPasses, kb.C1, func(pass ir.Val) {
		tileLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
		tileGlob := kb.IAdd(a.tileBase, tileLoc)
		tileTokEndRaw := kb.IMul(kb.IAdd(tileGlob, kb.C1), c.c64)
		tileTokEnd := kb.Select(kb.ULt(tileTokEndRaw, c.T), tileTokEndRaw, c.T)
		tileValidBRaw := kb.Shr(kb.IAdd(c.basePos, tileTokEnd), kb.C2)
		tileValidB := kb.Select(kb.ULt(tileValidBRaw, c.nBlocks), tileValidBRaw, c.nBlocks)
		recentStart := kb.Select(kb.UGt(tileValidB, a.recentBlocks), kb.ISub(tileValidB, a.recentBlocks), kb.C0)
		m0 := kb.Select(a.isSubQ32, kb.Shl(tileLoc, kb.C1), kb.Shl(tileLoc, kb.C2))
		row0Base := kb.IAdd(kb.IMul(m0, c.c66), stCU32)
		row1Base := kb.IAdd(row0Base, c.c66)
		row2Base := kb.Select(a.isSubQ32, row0Base, kb.IAdd(row1Base, c.c66))
		row3Base := kb.Select(a.isSubQ32, row1Base, kb.IAdd(row2Base, c.c66))
		kb.StoreLocal(a.vGM, kb.CF0)
		for wi := range uint32(4) {
			cwi := kb.U32(wi)
			p0, p1, p2, p3 := kb.LoadShared(c.smemK, kb.IAdd(row0Base, cwi)), kb.LoadShared(c.smemK, kb.IAdd(row1Base, cwi)), kb.LoadShared(c.smemK, kb.IAdd(row2Base, cwi)), kb.LoadShared(c.smemK, kb.IAdd(row3Base, cwi))
			mxLo := kb.FMax(kb.FMax(kb.UnpackFP16Low(p0), kb.UnpackFP16Low(p1)), kb.FMax(kb.UnpackFP16Low(p2), kb.UnpackFP16Low(p3)))
			mxHi := kb.FMax(kb.FMax(kb.UnpackFP16High(p0), kb.UnpackFP16High(p1)), kb.FMax(kb.UnpackFP16High(p2), kb.UnpackFP16High(p3)))
			blkLo := kb.IAdd(bGrpStart, kb.U32(wi*2))
			pinVal := func(blk, raw ir.Val) ir.Val {
				return kb.Select(kb.ULt(blk, tileValidB), kb.Select(kb.LogOr(kb.ULt(blk, a.sinkBlocks), kb.UGe(blk, recentStart)), c.cfClampHi, raw), kb.CF0)
			}
			fLo, fHi := pinVal(blkLo, mxLo), pinVal(kb.IAdd(blkLo, kb.C1), mxHi)
			kb.StoreLocal(a.vOutW[wi], kb.PackHalf2x16(fLo, fHi))
			kb.StoreLocal(a.vGM, kb.FMax(kb.LoadLocal(a.vGM), kb.FMax(fLo, fHi)))
		}
		gmVal := kb.LoadLocal(a.vGM)
		sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C2))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C4))
		sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C8))
		kb.If(kb.ULt(tileGlob, a.nTiles), func() {
			kb.If(gOk, func() {
				v4 := kb.ConstructVec4U32(kb.LoadLocal(a.vOutW[0]), kb.LoadLocal(a.vOutW[1]), kb.LoadLocal(a.vOutW[2]), kb.LoadLocal(a.vOutW[3]))
				kb.StoreVec4U32NT(c.scV4Buf, kb.IAdd(kb.IMul(tileGlob, nGroups), gGlob), v4)
			})
			kb.If(kb.IEq(stC16, kb.C0), func() { kb.StoreF32NT(c.sgBuf, kb.IAdd(kb.IMul(tileGlob, nSuperGroups), c.wgB), sgMax) })
		})
	})
}

func qsaCoarseScorerS8IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("qsa_coarse_scorer_s8", 256, pcTypes, pcOffs)
	c := qsaScorerS8IRCtx{
		kb: kb, coarse: true, smemK: kb.DeclareSharedU32(128 * 34), smemQ: kb.DeclareSharedU32(64 * 34), smemSc: kb.DeclareSharedF32(192),
	}
	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	c.vNextQ0, c.vNextQ1, c.vNextQSc = kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit), kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit), kb.DeclareLocal(ir.TF32, kb.CF0)
	vGM := kb.DeclareLocal(ir.TF32, kb.CF0)
	var vOutW [4]ir.LocalVar
	for k := range 4 {
		vOutW[k] = kb.DeclareLocal(ir.TU32, kb.C0)
	}
	for tm := range 2 {
		for tn := range 2 {
			for e := range 8 {
				c.accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}
	c.wgB = kb.WGIdX()
	wgTG := kb.WGIdY()
	c.lid, c.lane = kb.LocalIdx(), kb.SubLane()
	subID := kb.Shr(c.lid, kb.C5)
	c.subM, c.subN = kb.Shr(subID, kb.C2), kb.BitAnd(subID, kb.C3)
	c.basePos, c.T = kb.ArgU32(4), kb.ArgU32(5)
	nTiles := kb.ArgU32(6)
	c.nBlocks = kb.ArgU32(7)
	sinkBlocks, recentBlocks, subQPC := kb.ArgU32(8), kb.ArgU32(9), kb.ArgU32(10)
	c.c9, c.c15, c.c33, c.c34, c.c36 = kb.U32(9), kb.U32(15), kb.U32(33), kb.U32(34), kb.U32(36)
	c.c64, c.c66, c.c127, c.c128, c.c132, c.cS0 = kb.U32(64), kb.U32(66), kb.U32(127), kb.U32(128), kb.U32(132), kb.S32(0)
	isSubQ32 := kb.IEq(subQPC, kb.C32)
	tilesPerWG := kb.Select(isSubQ32, kb.C32, kb.C16)
	tileBase := kb.IMul(wgTG, tilesPerWG)
	q0 := kb.IMul(wgTG, c.c64)
	nCoarseQ := kb.Select(isSubQ32, kb.Shl(nTiles, kb.C1), kb.Shl(nTiles, kb.C2))
	c.b0 = kb.IMul(c.wgB, c.c128)
	endTile := kb.IAdd(tileBase, tilesPerWG)
	endTokRaw := kb.IMul(kb.Select(kb.ULt(endTile, nTiles), endTile, nTiles), c.c64)
	maxValidB := kb.Shr(kb.IAdd(c.basePos, kb.Select(kb.ULt(endTokRaw, c.T), endTokRaw, c.T)), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(tileBase, nTiles), kb.ULt(c.b0, maxValidB)), func() {
		c.qAddr, c.kAddr, c.scV4Buf, c.sgBuf = kb.ArgU64(0), kb.ArgU64(1), kb.ArgU64(2), kb.ArgU64(3)
		c.cfClampHi = kb.F32(65504.0)
		c.cV4UZero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
		c.loadInputs(q0, nCoarseQ)
		c.emitHeadLoop()
		c.emitCoarseEpilogue(coarseEpilogueArgs{
			tileBase: tileBase, nTiles: nTiles,
			sinkBlocks: sinkBlocks, recentBlocks: recentBlocks,
			isSubQ32: isSubQ32, vGM: vGM, vOutW: vOutW,
		})
	})
	return kb.Build()
}

// QSABlockScorerS8IndirectV4Spec computes Stage-2 Fine exact S8 WMMA scores ONLY for the CandCount
// candidate blocks selected per 64-query tile in CandBlocks[TileBase + wgT, 0..CandCount-1].
// Grid = (ceil(CandCount/128), ceil(T/64), 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSABlockScorerS8IndirectV4Spec() rdna4.KernelSpec {
	return BuildQSAScorerS8RawSpec(QSAScorerModeIndirect)
}

func qsaBlockScorerS8IndirectV4IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_block_scorer_s8_indirect_v4", 256, pcTypes, pcOffs)
	c := qsaScorerS8IRCtx{
		kb: kb, indirect: true, smemK: kb.DeclareSharedU32(128 * 34), smemQ: kb.DeclareSharedU32(64 * 34),
		smemSc: kb.DeclareSharedF32(192), smemCand: kb.DeclareSharedU32(128),
	}
	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	c.vNextQ0, c.vNextQ1, c.vNextQSc = kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit), kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit), kb.DeclareLocal(ir.TF32, kb.CF0)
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
	c.candCount, c.tileBase = kb.ArgU32(19), kb.ArgU32(20)
	c.c9, c.c15, c.c33, c.c34, c.c36 = kb.U32(9), kb.U32(15), kb.U32(33), kb.U32(34), kb.U32(36)
	c.c64, c.c66, c.c127, c.c128, c.c132 = kb.U32(64), kb.U32(66), kb.U32(127), kb.U32(128), kb.U32(132)
	cMaxU32 := kb.U32(0xFFFFFFFF)
	c.cS0 = kb.S32(0)
	c.t0, c.b0 = kb.IMul(c.wgT, c.c64), kb.IMul(c.wgB, c.c128)
	kb.If(kb.LogAnd(kb.ULt(c.t0, c.T), kb.ULt(c.b0, c.candCount)), func() {
		c.qAddr, c.kAddr, c.scV4Buf, c.gmV4Buf, c.sgBuf, c.candBuf = kb.ArgU64(0), kb.ArgU64(1), kb.ArgU64(2), kb.ArgU64(3), kb.ArgU64(17), kb.ArgU64(18)
		c.cfClampHi = kb.F32(65504.0)
		c.cV4UZero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
		candRowBase := kb.IMul(kb.IAdd(c.tileBase, c.wgT), c.candCount)
		kb.If(kb.ULt(c.lid, c.c128), func() {
			cGlob := kb.IAdd(c.b0, c.lid)
			cOk := kb.ULt(cGlob, c.candCount)
			cSafe := kb.Select(cOk, cGlob, kb.C0)
			kb.StoreShared(c.smemCand, c.lid, kb.Select(cOk, kb.LoadU32(c.candBuf, kb.IAdd(candRowBase, cSafe)), cMaxU32))
		})
		kb.WorkgroupBarrier()
		c.loadInputs(c.t0, c.T)
		c.emitHeadLoop()
		c.emitFineEpilogue(c.candCount)
	})
	return kb.Build()
}
