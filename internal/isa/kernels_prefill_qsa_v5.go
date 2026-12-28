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
	for k := 0; k < 4; k++ {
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

		c24 := kb.U32(24)
		c128 := kb.U32(128)
		c132 := kb.U32(132)
		cFF := kb.U32(0xFF)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfTiny := kb.F32(1e-30)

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
				for k := 0; k < 4; k++ {
					s := kb.BitFieldSExtract(w, offs[k], kb.C8)
					prev := kb.LoadLocal(vAcc[k])
					kb.StoreLocal(vAcc[k], kb.FMA(kb.S32ToF32(s), qSc, prev))
				}
			})
		})

		var a [4]ir.Val
		for k := 0; k < 4; k++ {
			a[k] = kb.LoadLocal(vAcc[k])
		}
		maxLoc := kb.FMax(kb.FMax(kb.FAbs(a[0]), kb.FAbs(a[1])), kb.FMax(kb.FAbs(a[2]), kb.FAbs(a[3])))
		maxAbs := kb.SubgroupFMax(maxLoc)
		cntU := kb.Select(kb.ULt(t0, T), kb.ISub(t1, t0), kb.C1)
		cntF := kb.U32ToF32(cntU)
		qScOut := kb.FDiv(maxAbs, kb.FMul(cf127, cntF))
		invMax := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)

		packByte := func(vf ir.Val) ir.Val {
			qf := kb.FClamp(kb.Rndne(kb.FMul(vf, invMax)), cfNeg127, cf127)
			return kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), cFF)
		}
		packed := kb.BitOr(
			kb.BitOr(packByte(a[0]), kb.Shl(packByte(a[1]), kb.C8)),
			kb.BitOr(kb.Shl(packByte(a[2]), kb.C16), kb.Shl(packByte(a[3]), c24)),
		)

		dstBase := kb.IMul(qIdx, c132)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, hWordOff), packed)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(dstAddr, kb.IAdd(dstBase, hScOff), qScOut)
		})
	})
	return kb.Build()
}

// QSACoarseScorerS8Spec computes Stage-1 Coarse Block Indexer scores for 16 or 32 tiles (64 coarse queries) x 128 blocks
// using 396-TOPS S8 WMMA, then max-reduces each 4 (SubQ=16) or 2 (SubQ=32) coarse queries per tile and pins Sink/Recent blocks.
// Grid = (ceil(NBlocks/128), ceil(NTiles/tilesPerWG), 1), local_size_x = 256. Uses QSACoarseScorerPushConst.
func QSACoarseScorerS8Spec() rdna4.KernelSpec {
	return BuildQSAScorerS8RawSpec(QSAScorerModeCoarse)
}

func qsaCoarseScorerS8IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("qsa_coarse_scorer_s8", 256, pcTypes, pcOffs)

	smemK := kb.DeclareSharedU32(128 * 34)
	smemQ := kb.DeclareSharedU32(64 * 34)
	smemSc := kb.DeclareSharedF32(192)

	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	vNextQ0 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQ1 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQSc := kb.DeclareLocal(ir.TF32, kb.CF0)
	vGM := kb.DeclareLocal(ir.TF32, kb.CF0)
	var vOutW [4]ir.LocalVar
	for k := 0; k < 4; k++ {
		vOutW[k] = kb.DeclareLocal(ir.TU32, kb.C0)
	}
	var accSc [2][2][8]ir.LocalVar
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}

	wgB := kb.WGIdX()
	wgTG := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	basePos := kb.ArgU32(4)
	T := kb.ArgU32(5)
	nTiles := kb.ArgU32(6)
	nBlocks := kb.ArgU32(7)
	sinkBlocks := kb.ArgU32(8)
	recentBlocks := kb.ArgU32(9)
	subQPC := kb.ArgU32(10)

	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c33 := kb.U32(33)
	c34 := kb.U32(34)
	c36 := kb.U32(36)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c127 := kb.U32(127)
	c128 := kb.U32(128)
	c132 := kb.U32(132)
	cS0 := kb.S32(0)

	isSubQ32 := kb.IEq(subQPC, kb.C32)
	tilesPerWG := kb.Select(isSubQ32, kb.C32, kb.C16)

	tileBase := kb.IMul(wgTG, tilesPerWG)
	q0 := kb.IMul(wgTG, c64)
	nCoarseQ := kb.Select(isSubQ32, kb.Shl(nTiles, kb.C1), kb.Shl(nTiles, kb.C2))
	b0 := kb.IMul(wgB, c128)
	endTile := kb.IAdd(tileBase, tilesPerWG)
	endTileClamped := kb.Select(kb.ULt(endTile, nTiles), endTile, nTiles)
	endTokRaw := kb.IMul(endTileClamped, c64)
	endTok := kb.Select(kb.ULt(endTokRaw, T), endTokRaw, T)
	maxValidB := kb.Shr(kb.IAdd(basePos, endTok), kb.C2)

	kb.If(kb.LogAnd(kb.ULt(tileBase, nTiles), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.ArgU64(0)
		kAddr := kb.ArgU64(1)
		scV4Buf := kb.ArgU64(2)
		sgBuf := kb.ArgU64(3)

		cfClampHi := kb.F32(65504.0)
		cV4UZero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

		// 1. Load K + kSc + head h=0 coarse Q + qSc
		kRow0 := kb.Shr(lid, kb.C3)
		kColV4 := kb.BitAnd(lid, kb.C7)
		kColU32 := kb.Shl(kColV4, kb.C2)
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			rLoc := kb.IAdd(kRow0, kb.U32(rStep))
			bGlob := kb.IAdd(b0, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(bOk, bGlob, kb.C0)
			kv := kb.Select(bOk, kb.LoadVec4U32(kAddr, kb.IAdd(kb.IMul(bSafe, c9), kColV4)), cV4UZero)
			smBase := kb.IAdd(kb.IMul(rLoc, c34), kColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemK, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}
		kb.If(kb.ULt(lid, c128), func() {
			bGlob := kb.IAdd(b0, lid)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(bOk, bGlob, kb.C0)
			ksc := kb.Select(bOk, kb.LoadF32(kAddr, kb.IAdd(kb.IMul(bSafe, c36), kb.C32)), kb.CF0)
			kb.StoreShared(smemSc, lid, ksc)
		})

		qRow := kb.Shr(lid, kb.C2)
		qCol4 := kb.BitAnd(lid, kb.C3)
		qGlobQ := kb.IAdd(q0, qRow)
		qOkQ := kb.ULt(qGlobQ, nCoarseQ)
		qSafeQ := kb.Select(qOkQ, qGlobQ, kb.C0)
		qRowBaseV4 := kb.IAdd(kb.IMul(qSafeQ, c33), qCol4)
		smQBase0 := kb.IAdd(kb.IMul(qRow, c34), kb.Shl(qCol4, kb.C2))
		smQBase1 := kb.IAdd(smQBase0, kb.C16)

		qGlobSc := kb.IAdd(q0, lid)
		qOkSc := kb.LogAnd(kb.ULt(lid, c64), kb.ULt(qGlobSc, nCoarseQ))
		qSafeSc := kb.Select(qOkSc, qGlobSc, kb.C0)
		qScRowBase := kb.IAdd(kb.IMul(qSafeSc, c132), c128)
		{
			qv0 := kb.Select(qOkQ, kb.LoadVec4U32(qAddr, qRowBaseV4), cV4UZero)
			qv1 := kb.Select(qOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qRowBaseV4, kb.C4)), cV4UZero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(qv0, wi))
				kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(qv1, wi))
			}
			kb.If(kb.ULt(lid, c64), func() {
				kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.Select(qOkSc, kb.LoadF32(qAddr, qScRowBase), kb.CF0))
			})
		}
		kb.WorkgroupBarrier()

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var qRowOff [2]ir.Val
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.U32(tm*16)), c34)
		}
		var kRowOff [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.U32(tn*16)), c34)
		}

		// 2. Software-pipelined 4-head S8 WMMA loop
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(h ir.Val) {
			hNext := kb.IAdd(h, kb.C1)
			hasNextH := kb.ULt(hNext, kb.C4)
			kb.If(hasNextH, func() {
				qBaseNext := kb.IAdd(qRowBaseV4, kb.Shl(hNext, kb.C3))
				kb.StoreLocal(vNextQ0, kb.Select(qOkQ, kb.LoadVec4U32(qAddr, qBaseNext), cV4UZero))
				kb.StoreLocal(vNextQ1, kb.Select(qOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qBaseNext, kb.C4)), cV4UZero))
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreLocal(vNextQSc, kb.Select(qOkSc, kb.LoadF32(qAddr, kb.IAdd(qScRowBase, hNext)), kb.CF0))
				})
			})

			var curC [2][2]ir.Val
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					curC[tm][tn] = kb.WMMAZero(ir.TMatC_S32)
				}
			}
			for ks := uint32(0); ks < 8; ks++ {
				ksOff := kb.U32(ks * 4)
				var mA [2]ir.Val
				for tm := 0; tm < 2; tm++ {
					mA[tm] = kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemQ, kb.IAdd(qRowOff[tm], ksOff), c34, ir.WMMARowMajor)
				}
				var mB [2]ir.Val
				for tn := 0; tn < 2; tn++ {
					mB[tn] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemK, kb.IAdd(kRowOff[tn], ksOff), c34, ir.WMMAColMajor)
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
					}
				}
			}

			for tm := uint32(0); tm < 2; tm++ {
				tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
					qScE := kb.LoadShared(smemSc, kb.IAdd(c128, tLoc))
					for tn := uint32(0); tn < 2; tn++ {
						posS32 := kb.SMax(kb.WMMAExtract(curC[tm][tn], e), cS0)
						prev := kb.LoadLocal(accSc[tm][tn][e])
						kb.StoreLocal(accSc[tm][tn][e], kb.FMA(kb.S32ToF32(posS32), qScE, prev))
					}
				}
			}

			kb.If(hasNextH, func() {
				kb.WorkgroupBarrier()
				nq0 := kb.LoadLocal(vNextQ0)
				nq1 := kb.LoadLocal(vNextQ1)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(nq0, wi))
					kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(nq1, wi))
				}
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.LoadLocal(vNextQSc))
				})
				kb.WorkgroupBarrier()
			})
		})

		// 3. Stage 1 Epilogue: pack 64 coarse-query rows x 128 blocks into smemK[64x66]
		kb.WorkgroupBarrier()
		var kScReg [2]ir.Val
		var bPairArr [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
			kScReg[tn] = kb.LoadShared(smemSc, bLoc)
			bPairArr[tn] = kb.Shr(bLoc, kb.C1)
		}
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
			for e := uint32(0); e < 8; e++ {
				mLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
				mRowK := kb.IMul(mLoc, c66)
				for tn := uint32(0); tn < 2; tn++ {
					sc := kb.FClamp(kb.FMul(kb.LoadLocal(accSc[tm][tn][e]), kScReg[tn]), kb.CF0, cfClampHi)
					partner := kb.SubgroupShuffleXor(sc, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreShared(smemK, kb.IAdd(mRowK, bPairArr[tn]), kb.PackHalf2x16(sc, partner))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		// 4. Stage 2 Epilogue: max-reduce coarse queries per tile + causal mask + sink/recent pinning
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
		stR := kb.Shr(lid, kb.C4)
		stC16 := kb.BitAnd(lid, c15)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shl(wgB, kb.C4), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		bGrpStart := kb.Shl(gGlob, kb.C3)
		nPasses := kb.Select(isSubQ32, kb.C2, kb.C1)

		kb.ForU32(kb.C0, nPasses, kb.C1, func(pass ir.Val) {
			tileLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
			tileGlob := kb.IAdd(tileBase, tileLoc)

			tileTokEndRaw := kb.IMul(kb.IAdd(tileGlob, kb.C1), c64)
			tileTokEnd := kb.Select(kb.ULt(tileTokEndRaw, T), tileTokEndRaw, T)
			tileValidBRaw := kb.Shr(kb.IAdd(basePos, tileTokEnd), kb.C2)
			tileValidB := kb.Select(kb.ULt(tileValidBRaw, nBlocks), tileValidBRaw, nBlocks)
			recentStart := kb.Select(kb.UGt(tileValidB, recentBlocks), kb.ISub(tileValidB, recentBlocks), kb.C0)

			m0 := kb.Select(isSubQ32, kb.Shl(tileLoc, kb.C1), kb.Shl(tileLoc, kb.C2))
			row0Base := kb.IAdd(kb.IMul(m0, c66), stCU32)
			row1Base := kb.IAdd(row0Base, c66)
			row2Base := kb.Select(isSubQ32, row0Base, kb.IAdd(row1Base, c66))
			row3Base := kb.Select(isSubQ32, row1Base, kb.IAdd(row2Base, c66))

			kb.StoreLocal(vGM, kb.CF0)
			for wi := uint32(0); wi < 4; wi++ {
				cwi := kb.U32(wi)
				p0 := kb.LoadShared(smemK, kb.IAdd(row0Base, cwi))
				p1 := kb.LoadShared(smemK, kb.IAdd(row1Base, cwi))
				p2 := kb.LoadShared(smemK, kb.IAdd(row2Base, cwi))
				p3 := kb.LoadShared(smemK, kb.IAdd(row3Base, cwi))
				a0, b0v := kb.UnpackFP16Low(p0), kb.UnpackFP16High(p0)
				a1, b1v := kb.UnpackFP16Low(p1), kb.UnpackFP16High(p1)
				a2, b2v := kb.UnpackFP16Low(p2), kb.UnpackFP16High(p2)
				a3, b3v := kb.UnpackFP16Low(p3), kb.UnpackFP16High(p3)
				mxLo := kb.FMax(kb.FMax(a0, a1), kb.FMax(a2, a3))
				mxHi := kb.FMax(kb.FMax(b0v, b1v), kb.FMax(b2v, b3v))

				blkLo := kb.IAdd(bGrpStart, kb.U32(wi*2))
				blkHi := kb.IAdd(blkLo, kb.C1)
				pinVal := func(blk, raw ir.Val) ir.Val {
					inR := kb.ULt(blk, tileValidB)
					isPin := kb.LogOr(kb.ULt(blk, sinkBlocks), kb.UGe(blk, recentStart))
					return kb.Select(inR, kb.Select(isPin, cfClampHi, raw), kb.CF0)
				}
				fLo := pinVal(blkLo, mxLo)
				fHi := pinVal(blkHi, mxHi)
				kb.StoreLocal(vOutW[wi], kb.PackHalf2x16(fLo, fHi))
				kb.StoreLocal(vGM, kb.FMax(kb.LoadLocal(vGM), kb.FMax(fLo, fHi)))
			}

			gmVal := kb.LoadLocal(vGM)
			sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C2))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C4))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C8))

			kb.If(kb.ULt(tileGlob, nTiles), func() {
				kb.If(gOk, func() {
					v4 := kb.ConstructVec4U32(
						kb.LoadLocal(vOutW[0]),
						kb.LoadLocal(vOutW[1]),
						kb.LoadLocal(vOutW[2]),
						kb.LoadLocal(vOutW[3]),
					)
					kb.StoreVec4U32NT(scV4Buf, kb.IAdd(kb.IMul(tileGlob, nGroups), gGlob), v4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tileGlob, nSuperGroups), wgB), sgMax)
				})
			})
		})
	})
	return kb.Build()
}

// QSACoarseTopCSpec selects the top CandCount candidate block IDs per 64-query tile
// using a 4-bank 512-bin FP16 histogram + SuperGroupMax skipping + wave-aggregated compaction.
// Grid = (NTiles, 1, 1), local_size_x = 256. Uses QSACoarseTopCPushConst.
func QSACoarseTopCSpec() rdna4.KernelSpec {
	return BuildQSACoarseTopCRawSpec()
}

func qsaCoarseTopCIRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44}
	kb := NewKB("qsa_coarse_top_c", 256, pcTypes, pcOffs)

	smemHist := kb.DeclareSharedU32(2048)
	smemCtrl := kb.DeclareSharedU32(32)
	smemMaxRed := kb.DeclareSharedF32(8)

	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vPinCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vGtMask := kb.DeclareLocal(ir.TU32, kb.C0)
	vGtCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqMask := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vSlotPos := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqBase := kb.DeclareLocal(ir.TU32, kb.C0)
	vOutBase := kb.DeclareLocal(ir.TU32, kb.C0)

	ti := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	basePos := kb.ArgU32(3)
	T := kb.ArgU32(4)
	nTiles := kb.ArgU32(5)
	nBlocks := kb.ArgU32(6)
	candCount := kb.ArgU32(7)

	c15 := kb.U32(15)
	c64 := kb.U32(64)
	c127 := kb.U32(127)
	c255 := kb.U32(255)
	c256 := kb.U32(256)
	c511 := kb.U32(511)
	c2048 := kb.U32(2048)
	cMaxU32 := kb.U32(0xFFFFFFFF)
	cfTiny := kb.F32(1e-30)

	kb.If(kb.ULt(ti, nTiles), func() {
		scV4Buf := kb.ArgU64(0)
		sgBuf := kb.ArgU64(1)
		candBuf := kb.ArgU64(2)

		tokEndRaw := kb.IMul(kb.IAdd(ti, kb.C1), c64)
		tokEnd := kb.Select(kb.ULt(tokEndRaw, T), tokEndRaw, T)
		validRaw := kb.Shr(kb.IAdd(basePos, tokEnd), kb.C2)
		nValid := kb.Select(kb.ULt(validRaw, nBlocks), validRaw, nBlocks)
		candBase := kb.IMul(ti, candCount)

		kb.IfElse(kb.LogNot(kb.UGt(nValid, candCount)), func() {
			kb.ForU32(lid, candCount, c256, func(i ir.Val) {
				v := kb.Select(kb.ULt(i, nValid), i, cMaxU32)
				kb.StoreU32(candBuf, kb.IAdd(candBase, i), v)
			})
		}, func() {
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)
			nValidSG := kb.Shr(kb.IAdd(nValid, c127), kb.C7)

			scBase := kb.IMul(ti, nGroups)
			sgBase := kb.IMul(ti, nSuperGroups)
			sgInChunk := kb.Shr(lid, kb.C4)
			inSG := kb.BitAnd(lid, c15)

			// 1. Find maxScore over non-pinned (< 65000) SuperGroupMax
			cfPinThresh := kb.F32(65000.0)
			cf510 := kb.F32(510.0)
			maxPart := kb.ForU32Accum(lid, nValidSG, c256, kb.CF0, func(sg, curM ir.Val) ir.Val {
				v := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
				return kb.FMax(curM, kb.Select(kb.FLt(v, cfPinThresh), v, kb.CF0))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadShared(smemMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadShared(smemMaxRed, kb.U32(s)))
			}
			bktScale := kb.Select(kb.FGt(maxSc, cfTiny), kb.FDiv(cf510, maxSc), kb.CF0)

			scoreToBkt := func(vF32 ir.Val) ir.Val {
				cl := kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf510)
				u := kb.F32ToU32(cl)
				return kb.Select(kb.FGe(vF32, cfPinThresh), c511, u)
			}

			// Zero 4-bank histogram & ctrl
			kb.ForU32(lid, c2048, c256, func(i ir.Val) {
				kb.StoreShared(smemHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, kb.C32), func() {
				kb.StoreShared(smemCtrl, lid, kb.C0)
			})
			kb.StoreLocal(vPinCnt, kb.C0)
			kb.WorkgroupBarrier()

			// 2. Pass 1: 4-bank 512-bin histogram
			histBank := kb.BitAnd(lid, kb.C3)
			kb.ForU32(kb.C0, nValidSG, kb.C16, func(sgChunk ir.Val) {
				sg := kb.IAdd(sgChunk, sgInChunk)
				kb.If(kb.ULt(sg, nValidSG), func() {
					sgVal := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
					g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
					kb.If(kb.LogAnd(kb.FGt(sgVal, kb.CF0), kb.ULt(g, nValidGroups)), func() {
						sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
						bStart := kb.Shl(g, kb.C3)
						for wi := uint32(0); wi < 4; wi++ {
							wCur := kb.Extract(sv4, wi)
							vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
							for bp := uint32(0); bp < 2; bp++ {
								b := kb.IAdd(bStart, kb.U32(wi*2+bp))
								kb.If(kb.ULt(b, nValid), func() {
									bkt := scoreToBkt(vals[bp])
									kb.If(kb.UGt(bkt, kb.C0), func() {
										kb.IfElse(kb.IEq(bkt, c511), func() {
											kb.StoreLocal(vPinCnt, kb.IAdd(kb.LoadLocal(vPinCnt), kb.C1))
										}, func() {
											kb.AtomicAddSharedU32(smemHist, kb.BitOr(kb.Shl(bkt, kb.C2), histBank), kb.C1)
										})
									})
								})
							}
						}
					})
				})
			})
			pinWave := kb.SubgroupUAdd(kb.LoadLocal(vPinCnt))
			kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(pinWave, kb.C0)), func() {
				kb.AtomicAddSharedU32(smemHist, kb.Shl(c511, kb.C2), pinWave)
			})
			kb.WorkgroupBarrier()

			// Collapse 4-bank histogram[512*4] -> histogram[512]
			b0Off := kb.Shl(lid, kb.C2)
			s0 := kb.IAdd(
				kb.IAdd(kb.LoadShared(smemHist, b0Off), kb.LoadShared(smemHist, kb.IAdd(b0Off, kb.C1))),
				kb.IAdd(kb.LoadShared(smemHist, kb.IAdd(b0Off, kb.C2)), kb.LoadShared(smemHist, kb.IAdd(b0Off, kb.C3))),
			)
			b1Idx := kb.IAdd(lid, c256)
			b1Off := kb.Shl(b1Idx, kb.C2)
			s1 := kb.IAdd(
				kb.IAdd(kb.LoadShared(smemHist, b1Off), kb.LoadShared(smemHist, kb.IAdd(b1Off, kb.C1))),
				kb.IAdd(kb.LoadShared(smemHist, kb.IAdd(b1Off, kb.C2)), kb.LoadShared(smemHist, kb.IAdd(b1Off, kb.C3))),
			)
			kb.WorkgroupBarrier()
			kb.StoreShared(smemHist, lid, s0)
			kb.StoreShared(smemHist, b1Idx, s1)
			kb.WorkgroupBarrier()

			// 3. Find threshold bucket for CandCount
			revOff := kb.Shl(subID, kb.C6)
			wSum := kb.C0
			for j := uint32(0); j < 2; j++ {
				idx := kb.IAdd(revOff, kb.IAdd(kb.U32(j*32), lane))
				bkt := kb.ISub(c511, idx)
				wSum = kb.IAdd(wSum, kb.Select(kb.UGt(bkt, kb.C0), kb.LoadShared(smemHist, bkt), kb.C0))
			}
			wTot := kb.SubgroupUAdd(wSum)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), wTot)
			})
			kb.WorkgroupBarrier()

			prefBefore := kb.C0
			totAll := kb.C0
			for w := uint32(0); w < 8; w++ {
				cw := kb.U32(w)
				wv := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, cw))
				prefBefore = kb.IAdd(prefBefore, kb.Select(kb.ULt(cw, subID), wv, kb.C0))
				totAll = kb.IAdd(totAll, wv)
			}
			kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.LogAnd(kb.ULt(prefBefore, candCount), kb.UGe(kb.IAdd(prefBefore, wTot), candCount))), func() {
				kb.StoreLocal(vAcc, prefBefore)
				kb.StoreLocal(vFound, kb.C0)
				kb.ForU32(kb.C0, c64, kb.C1, func(k ir.Val) {
					kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
						bkt := kb.ISub(c511, kb.IAdd(revOff, k))
						cnt := kb.Select(kb.UGt(bkt, kb.C0), kb.LoadShared(smemHist, bkt), kb.C0)
						cur := kb.LoadLocal(vAcc)
						nxt := kb.IAdd(cur, cnt)
						kb.If(kb.UGe(nxt, candCount), func() {
							kb.StoreShared(smemCtrl, kb.C0, bkt)
							kb.StoreShared(smemCtrl, kb.C1, cur)
							kb.StoreShared(smemCtrl, kb.C3, kb.ISub(candCount, cur))
							kb.StoreLocal(vFound, kb.C1)
						})
						kb.StoreLocal(vAcc, nxt)
					})
				})
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.If(kb.ULt(totAll, candCount), func() {
					kb.StoreShared(smemCtrl, kb.C0, kb.C0)
					kb.StoreShared(smemCtrl, kb.C1, totAll)
					kb.StoreShared(smemCtrl, kb.C3, kb.ISub(candCount, totAll))
				})
				kb.StoreShared(smemCtrl, kb.C2, kb.C0)
				kb.StoreShared(smemCtrl, kb.C4, kb.C0)
				kb.StoreShared(smemCtrl, kb.C5, kb.C0)
				kb.StoreShared(smemCtrl, kb.C6, kb.C0)
			})
			kb.WorkgroupBarrier()

			threshBkt := kb.LoadShared(smemCtrl, kb.C0)
			eqLimit := kb.LoadShared(smemCtrl, kb.C3)

			// 4a. Compact surviving SuperGroups (sgBkt >= threshBkt) into smemHist[0..2047]
			kb.ForU32(lid, nValidSG, c256, func(sg ir.Val) {
				sgBkt := scoreToBkt(kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
				kb.If(kb.UGe(sgBkt, threshBkt), func() {
					slot := kb.AtomicAddSharedU32(smemCtrl, kb.C5, kb.C1)
					kb.IfElse(kb.ULt(slot, c2048), func() {
						kb.StoreShared(smemHist, slot, sg)
					}, func() {
						kb.StoreShared(smemCtrl, kb.C6, kb.C1)
					})
				})
			})
			kb.WorkgroupBarrier()
			survOv := kb.INe(kb.LoadShared(smemCtrl, kb.C6), kb.C0)
			nSurv := kb.Select(survOv, nValidSG, kb.LoadShared(smemCtrl, kb.C5))

			// 4b. Zero-barrier wave-aggregated Pass 2 over nSurv surviving SuperGroups
			kb.ForU32(kb.C0, nSurv, kb.C16, func(sChunk ir.Val) {
				kb.StoreLocal(vGtMask, kb.C0)
				kb.StoreLocal(vGtCnt, kb.C0)
				kb.StoreLocal(vEqMask, kb.C0)
				kb.StoreLocal(vEqCnt, kb.C0)
				sIdx := kb.IAdd(sChunk, sgInChunk)
				sg := kb.Select(kb.ULt(sIdx, nSurv), kb.Select(survOv, sIdx, kb.LoadShared(smemHist, kb.Select(survOv, kb.C0, sIdx))), kb.C0)
				g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
				bStart := kb.Shl(g, kb.C3)
				kb.If(kb.LogAnd(kb.ULt(sIdx, nSurv), kb.ULt(g, nValidGroups)), func() {
					sgVal := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
					kb.IfElse(kb.FGt(sgVal, kb.CF0), func() {
						sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
						for wi := uint32(0); wi < 4; wi++ {
							wCur := kb.Extract(sv4, wi)
							vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
							for bp := uint32(0); bp < 2; bp++ {
								bitIdx := kb.U32(wi*2 + bp)
								b := kb.IAdd(bStart, bitIdx)
								kb.If(kb.ULt(b, nValid), func() {
									bkt := scoreToBkt(vals[bp])
									kb.IfElse(kb.UGt(bkt, threshBkt), func() {
										kb.StoreLocal(vGtCnt, kb.IAdd(kb.LoadLocal(vGtCnt), kb.C1))
										kb.StoreLocal(vGtMask, kb.BitOr(kb.LoadLocal(vGtMask), kb.Shl(kb.C1, bitIdx)))
									}, func() {
										kb.If(kb.IEq(bkt, threshBkt), func() {
											kb.StoreLocal(vEqCnt, kb.IAdd(kb.LoadLocal(vEqCnt), kb.C1))
											kb.StoreLocal(vEqMask, kb.BitOr(kb.LoadLocal(vEqMask), kb.Shl(kb.C1, bitIdx)))
										})
									})
								})
							}
						}
					}, func() {
						kb.If(kb.IEq(threshBkt, kb.C0), func() {
							remB := kb.ISub(nValid, bStart)
							cnt := kb.Select(kb.ULt(remB, kb.C8), remB, kb.C8)
							mask := kb.Select(kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), c255)
							kb.StoreLocal(vEqCnt, cnt)
							kb.StoreLocal(vEqMask, mask)
						})
					})
				})

				eqCnt := kb.LoadLocal(vEqCnt)
				eqInW := kb.SubgroupExclusiveAddU32(eqCnt)
				eqWTot := kb.SubgroupUAdd(eqCnt)
				kb.StoreLocal(vEqBase, kb.C0)
				kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(eqWTot, kb.C0)), func() {
					kb.StoreLocal(vEqBase, kb.AtomicAddSharedU32(smemCtrl, kb.C4, eqWTot))
				})
				eqStart := kb.IAdd(kb.SubgroupShuffle(kb.LoadLocal(vEqBase), kb.C0), eqInW)
				eqAvail := kb.Select(kb.ULt(eqStart, eqLimit), kb.ISub(eqLimit, eqStart), kb.C0)
				eqTake := kb.Select(kb.ULt(eqCnt, eqAvail), eqCnt, eqAvail)

				gtCnt := kb.LoadLocal(vGtCnt)
				totLane := kb.IAdd(gtCnt, eqTake)
				totInW := kb.SubgroupExclusiveAddU32(totLane)
				totWTot := kb.SubgroupUAdd(totLane)
				kb.StoreLocal(vOutBase, kb.C0)
				kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(totWTot, kb.C0)), func() {
					kb.StoreLocal(vOutBase, kb.AtomicAddSharedU32(smemCtrl, kb.C2, totWTot))
				})
				outBase := kb.SubgroupShuffle(kb.LoadLocal(vOutBase), kb.C0)
				kb.If(kb.UGt(totLane, kb.C0), func() {
					kb.StoreLocal(vSlotPos, kb.IAdd(outBase, totInW))
					gtMask := kb.LoadLocal(vGtMask)
					kb.If(kb.UGt(gtCnt, kb.C0), func() {
						for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
							kb.If(kb.INe(kb.BitAnd(gtMask, kb.U32(1<<bitIdx)), kb.C0), func() {
								sp := kb.LoadLocal(vSlotPos)
								kb.If(kb.ULt(sp, candCount), func() {
									kb.StoreU32(candBuf, kb.IAdd(candBase, sp), kb.IAdd(bStart, kb.U32(bitIdx)))
								})
								kb.StoreLocal(vSlotPos, kb.IAdd(sp, kb.C1))
							})
						}
					})
					kb.If(kb.UGt(eqTake, kb.C0), func() {
						eqMask := kb.LoadLocal(vEqMask)
						kb.StoreLocal(vEqBase, kb.C0)
						for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
							kb.If(kb.INe(kb.BitAnd(eqMask, kb.U32(1<<bitIdx)), kb.C0), func() {
								tk := kb.LoadLocal(vEqBase)
								kb.If(kb.ULt(tk, eqTake), func() {
									sp := kb.LoadLocal(vSlotPos)
									kb.If(kb.ULt(sp, candCount), func() {
										kb.StoreU32(candBuf, kb.IAdd(candBase, sp), kb.IAdd(bStart, kb.U32(bitIdx)))
									})
									kb.StoreLocal(vSlotPos, kb.IAdd(sp, kb.C1))
									kb.StoreLocal(vEqBase, kb.IAdd(tk, kb.C1))
								})
							})
						}
					})
				})
			})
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

	smemK := kb.DeclareSharedU32(128 * 34)
	smemQ := kb.DeclareSharedU32(64 * 34)
	smemSc := kb.DeclareSharedF32(192)
	smemCand := kb.DeclareSharedU32(128)

	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	vNextQ0 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQ1 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQSc := kb.DeclareLocal(ir.TF32, kb.CF0)

	var accSc [2][2][8]ir.LocalVar
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}

	wgC := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	basePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	nBlocks := kb.ArgU32(8)
	candCount := kb.ArgU32(19)
	tileBase := kb.ArgU32(20)

	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c33 := kb.U32(33)
	c34 := kb.U32(34)
	c36 := kb.U32(36)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c127 := kb.U32(127)
	c128 := kb.U32(128)
	c132 := kb.U32(132)
	cMaxU32 := kb.U32(0xFFFFFFFF)
	cS0 := kb.S32(0)

	t0 := kb.IMul(wgT, c64)
	c0 := kb.IMul(wgC, c128)

	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(c0, candCount)), func() {
		qAddr := kb.ArgU64(0)
		kAddr := kb.ArgU64(1)
		scV4Buf := kb.ArgU64(2)
		gmV4Buf := kb.ArgU64(3)
		sgBuf := kb.ArgU64(17)
		candBuf := kb.ArgU64(18)

		cfClampHi := kb.F32(65504.0)
		cV4UZero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

		// 0. Load 128 candidate block IDs into smemCand[0..127]
		tileIdx := kb.IAdd(tileBase, wgT)
		candRowBase := kb.IMul(tileIdx, candCount)
		kb.If(kb.ULt(lid, c128), func() {
			cGlob := kb.IAdd(c0, lid)
			cOk := kb.ULt(cGlob, candCount)
			cSafe := kb.Select(cOk, cGlob, kb.C0)
			bReal := kb.Select(cOk, kb.LoadU32(candBuf, kb.IAdd(candRowBase, cSafe)), cMaxU32)
			kb.StoreShared(smemCand, lid, bReal)
		})
		kb.WorkgroupBarrier()

		// 1. Indirect-load K[smemCand[0..127]] + kSc + head h=0 Q + qSc
		kRow0 := kb.Shr(lid, kb.C3)
		kColV4 := kb.BitAnd(lid, kb.C7)
		kColU32 := kb.Shl(kColV4, kb.C2)
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			rLoc := kb.IAdd(kRow0, kb.U32(rStep))
			bGlob := kb.LoadShared(smemCand, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(bOk, bGlob, kb.C0)
			kv := kb.Select(bOk, kb.LoadVec4U32(kAddr, kb.IAdd(kb.IMul(bSafe, c9), kColV4)), cV4UZero)
			smBase := kb.IAdd(kb.IMul(rLoc, c34), kColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemK, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}
		kb.If(kb.ULt(lid, c128), func() {
			bGlob := kb.LoadShared(smemCand, lid)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(bOk, bGlob, kb.C0)
			ksc := kb.Select(bOk, kb.LoadF32(kAddr, kb.IAdd(kb.IMul(bSafe, c36), kb.C32)), kb.CF0)
			kb.StoreShared(smemSc, lid, ksc)
		})

		qRow := kb.Shr(lid, kb.C2)
		qCol4 := kb.BitAnd(lid, kb.C3)
		tGlobQ := kb.IAdd(t0, qRow)
		tOkQ := kb.ULt(tGlobQ, T)
		tSafeQ := kb.Select(tOkQ, tGlobQ, kb.C0)
		qRowBaseV4 := kb.IAdd(kb.IMul(tSafeQ, c33), qCol4)
		smQBase0 := kb.IAdd(kb.IMul(qRow, c34), kb.Shl(qCol4, kb.C2))
		smQBase1 := kb.IAdd(smQBase0, kb.C16)

		tGlobSc := kb.IAdd(t0, lid)
		tOkSc := kb.LogAnd(kb.ULt(lid, c64), kb.ULt(tGlobSc, T))
		tSafeSc := kb.Select(tOkSc, tGlobSc, kb.C0)
		qScRowBase := kb.IAdd(kb.IMul(tSafeSc, c132), c128)
		{
			qv0 := kb.Select(tOkQ, kb.LoadVec4U32(qAddr, qRowBaseV4), cV4UZero)
			qv1 := kb.Select(tOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qRowBaseV4, kb.C4)), cV4UZero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(qv0, wi))
				kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(qv1, wi))
			}
			kb.If(kb.ULt(lid, c64), func() {
				kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.Select(tOkSc, kb.LoadF32(qAddr, qScRowBase), kb.CF0))
			})
		}
		kb.WorkgroupBarrier()

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var qRowOff [2]ir.Val
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.U32(tm*16)), c34)
		}
		var kRowOff [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.U32(tn*16)), c34)
		}

		// 2. Software-pipelined 4-head S8 WMMA loop
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(h ir.Val) {
			hNext := kb.IAdd(h, kb.C1)
			hasNextH := kb.ULt(hNext, kb.C4)
			kb.If(hasNextH, func() {
				qBaseNext := kb.IAdd(qRowBaseV4, kb.Shl(hNext, kb.C3))
				kb.StoreLocal(vNextQ0, kb.Select(tOkQ, kb.LoadVec4U32(qAddr, qBaseNext), cV4UZero))
				kb.StoreLocal(vNextQ1, kb.Select(tOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qBaseNext, kb.C4)), cV4UZero))
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreLocal(vNextQSc, kb.Select(tOkSc, kb.LoadF32(qAddr, kb.IAdd(qScRowBase, hNext)), kb.CF0))
				})
			})

			var curC [2][2]ir.Val
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					curC[tm][tn] = kb.WMMAZero(ir.TMatC_S32)
				}
			}
			for ks := uint32(0); ks < 8; ks++ {
				ksOff := kb.U32(ks * 4)
				var mA [2]ir.Val
				for tm := 0; tm < 2; tm++ {
					mA[tm] = kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemQ, kb.IAdd(qRowOff[tm], ksOff), c34, ir.WMMARowMajor)
				}
				var mB [2]ir.Val
				for tn := 0; tn < 2; tn++ {
					mB[tn] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemK, kb.IAdd(kRowOff[tn], ksOff), c34, ir.WMMAColMajor)
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
					}
				}
			}

			for tm := uint32(0); tm < 2; tm++ {
				tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
					qScE := kb.LoadShared(smemSc, kb.IAdd(c128, tLoc))
					for tn := uint32(0); tn < 2; tn++ {
						posS32 := kb.SMax(kb.WMMAExtract(curC[tm][tn], e), cS0)
						prev := kb.LoadLocal(accSc[tm][tn][e])
						kb.StoreLocal(accSc[tm][tn][e], kb.FMA(kb.S32ToF32(posS32), qScE, prev))
					}
				}
			}

			kb.If(hasNextH, func() {
				kb.WorkgroupBarrier()
				nq0 := kb.LoadLocal(vNextQ0)
				nq1 := kb.LoadLocal(vNextQ1)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(nq0, wi))
					kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(nq1, wi))
				}
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.LoadLocal(vNextQSc))
				})
				kb.WorkgroupBarrier()
			})
		})

		// 3. Stage 1 Epilogue: causal mask using real block ID smemCand[bLoc]
		kb.WorkgroupBarrier()
		var kScReg [2]ir.Val
		var bGlobArr [2]ir.Val
		var bOkArr [2]ir.Val
		var bPairArr [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
			kScReg[tn] = kb.LoadShared(smemSc, bLoc)
			bGlobArr[tn] = kb.LoadShared(smemCand, bLoc)
			bOkArr[tn] = kb.ULt(bGlobArr[tn], nBlocks)
			bPairArr[tn] = kb.Shr(bLoc, kb.C1)
		}
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
			for e := uint32(0); e < 8; e++ {
				tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
				tGlob := kb.IAdd(t0, tLoc)
				nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
				tRowK := kb.IMul(tLoc, c66)
				for tn := uint32(0); tn < 2; tn++ {
					sc := kb.FMul(kb.LoadLocal(accSc[tm][tn][e]), kScReg[tn])
					causalOk := kb.LogAnd(bOkArr[tn], kb.ULt(bGlobArr[tn], nValidB))
					clampedSc := kb.Select(causalOk, kb.FClamp(sc, kb.CF0, cfClampHi), kb.CF0)
					partner := kb.SubgroupShuffleXor(clampedSc, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreShared(smemK, kb.IAdd(tRowK, bPairArr[tn]), kb.PackHalf2x16(clampedSc, partner))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		// Stage 2 Epilogue: write Scores, FP16 GroupMax, and F32 SuperGroupMax indexed by candidate coordinate
		nGroups := kb.Shr(kb.IAdd(candCount, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(candCount, c127), kb.C7)
		nGMV4Stride := kb.Shl(nSuperGroups, kb.C1)
		stR := kb.Shr(lid, kb.C4)
		stC16 := kb.BitAnd(lid, c15)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shl(wgC, kb.C4), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		isGMV4Leader := kb.IEq(kb.BitAnd(stC16, kb.C7), kb.C0)
		gmHalfIdx := kb.Shr(stC16, kb.C3)
		wgCGMV4 := kb.Shl(wgC, kb.C1)

		unpackMax := func(u ir.Val) ir.Val {
			return kb.FMax(kb.UnpackFP16Low(u), kb.UnpackFP16High(u))
		}

		kb.ForU32(kb.C0, kb.C4, kb.C1, func(pass ir.Val) {
			tLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
			tGlob := kb.IAdd(t0, tLoc)
			sBase := kb.IAdd(kb.IMul(tLoc, c66), stCU32)
			w0 := kb.LoadShared(smemK, sBase)
			w1 := kb.LoadShared(smemK, kb.IAdd(sBase, kb.C1))
			w2 := kb.LoadShared(smemK, kb.IAdd(sBase, kb.C2))
			w3 := kb.LoadShared(smemK, kb.IAdd(sBase, kb.C3))

			gmVal := kb.FMax(kb.FMax(unpackMax(w0), unpackMax(w1)), kb.FMax(unpackMax(w2), unpackMax(w3)))
			sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C2))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C4))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXor(sgMax, kb.C8))

			gmPair := kb.PackHalf2x16(gmVal, kb.SubgroupShuffleXor(gmVal, kb.C1))
			g1 := kb.SubgroupShuffleXor(gmPair, kb.C2)
			g2 := kb.SubgroupShuffleXor(gmPair, kb.C4)
			g3 := kb.SubgroupShuffleXor(gmPair, kb.C6)

			kb.If(kb.ULt(tGlob, T), func() {
				kb.If(kb.LogAnd(gOk, kb.FGt(gmVal, kb.CF0)), func() {
					v4 := kb.ConstructVec4U32(w0, w1, w2, w3)
					kb.StoreVec4U32NT(scV4Buf, kb.IAdd(kb.IMul(tGlob, nGroups), gGlob), v4)
				})
				kb.If(isGMV4Leader, func() {
					gmV4 := kb.ConstructVec4U32(gmPair, g1, g2, g3)
					kb.StoreVec4U32NT(gmV4Buf, kb.IAdd(kb.IMul(tGlob, nGMV4Stride), kb.IAdd(wgCGMV4, gmHalfIdx)), gmV4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tGlob, nSuperGroups), wgC), sgMax)
				})
			})
		})
	})
	return kb.Build()
}
