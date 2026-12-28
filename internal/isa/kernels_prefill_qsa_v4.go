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

func qsaBlockScorerS8CoopV4IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_block_scorer_s8_coop_v4", 256, pcTypes, pcOffs)

	smemK := kb.DeclareSharedU32(128 * 34)
	smemQ := kb.DeclareSharedU32(64 * 34)
	smemSc := kb.DeclareSharedF32(192)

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

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1
	subN := kb.BitAnd(subID, kb.C3) // 0..3

	basePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	nBlocks := kb.ArgU32(8)

	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c33 := kb.U32(33)
	c34 := kb.U32(34)
	c36 := kb.U32(36)
	c63 := kb.U32(63)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c127 := kb.U32(127)
	c128 := kb.U32(128)
	c132 := kb.U32(132)
	cS0 := kb.S32(0)

	t0 := kb.IMul(wgT, c64)
	b0 := kb.IMul(wgB, c128)
	lastT := kb.IAdd(t0, c63)
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)

	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.ArgU64(0)
		kAddr := kb.ArgU64(1)
		scV4Buf := kb.ArgU64(2)
		gmV4Buf := kb.ArgU64(3)
		sgBuf := kb.ArgU64(17)

		cfClampHi := kb.F32(65504.0)
		cV4UZero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

		// 1. Load K[b0..b0+127] + kSc + head h=0 Q[t0..t0+63] + qSc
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

		// 2. Software-pipelined 4-head S8 WMMA loop with factored kSc + integer SMax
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

		// 3. Stage 1 epilogue: apply kSc once + causal mask + clamp + pack FP16 pairs into smemK[64x66]
		kb.WorkgroupBarrier()
		var kScReg [2]ir.Val
		var bGlobArr [2]ir.Val
		var bOkArr [2]ir.Val
		var bPairArr [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
			kScReg[tn] = kb.LoadShared(smemSc, bLoc)
			bGlobArr[tn] = kb.IAdd(b0, bLoc)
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

		// Stage 2 epilogue: burst-write Scores, packed FP16 GroupMax, and F32 SuperGroupMax
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
		nGMV4Stride := kb.Shl(nSuperGroups, kb.C1)
		stR := kb.Shr(lid, kb.C4)
		stC16 := kb.BitAnd(lid, c15)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shl(wgB, kb.C4), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		isGMV4Leader := kb.IEq(kb.BitAnd(stC16, kb.C7), kb.C0)
		gmHalfIdx := kb.Shr(stC16, kb.C3)
		wgBGMV4 := kb.Shl(wgB, kb.C1)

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
					kb.StoreVec4U32NT(gmV4Buf, kb.IAdd(kb.IMul(tGlob, nGMV4Stride), kb.IAdd(wgBGMV4, gmHalfIdx)), gmV4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tGlob, nSuperGroups), wgB), sgMax)
				})
			})
		})
	})
	return kb.Build()
}

// QSATopKSelectV3Spec selects exact 0-ULP Top-K blocks (K=512 -> 2048 KV tokens) with
// compacted surviving SuperGroups, coalesced FP16 GroupMax reads, fused Pass 2A+2B, and Coarse-to-Fine remapping.
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst (SuperGroupMaxAddr required).
func QSATopKSelectV3Spec() rdna4.KernelSpec {
	return BuildQSATopKSelectV3RawSpec()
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

	smemHist := kb.DeclareSharedU32(2048)
	smemChosen := kb.DeclareSharedU32(512)
	smemSurv := kb.DeclareSharedU32(1024)
	smemCtrl := kb.DeclareSharedU32(20)
	smemMaxRed := kb.DeclareSharedF32(8)

	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqMask := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqRank := kb.DeclareLocal(ir.TU32, kb.C0)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	pcBasePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	pcNBlocks := kb.ArgU32(8)
	resCells := kb.ArgU32(9)
	selStride := kb.ArgU32(10)
	topKB := kb.ArgU32(11)
	usedBitsAddr := kb.ArgU64(12)
	chosenBlocksAddr := kb.ArgU64(13)
	flagsPC := kb.ArgU32(14)
	liveBasePosAddr := kb.ArgU64(16)
	sgAddr := kb.ArgU64(17)
	candBlocksAddr := kb.ArgU64(18)
	candCount := kb.ArgU32(19)
	tileBase := kb.ArgU32(20)
	cU64Zero := kb.U64(0)
	hasCand := kb.INeU64(candBlocksAddr, cU64Zero)
	isRefCount := kb.LogAnd(kb.INeU64(chosenBlocksAddr, cU64Zero), kb.INe(kb.BitAnd(flagsPC, kb.C8), kb.C0))

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBasePosAddr, cU64Zero), func() {
		lb := kb.LoadU32(liveBasePosAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)
	hasUsedBits := kb.INeU64(usedBitsAddr, cU64Zero)
	hasChosenBlocks := kb.LogAnd(kb.INeU64(chosenBlocksAddr, cU64Zero), kb.LogNot(isRefCount))
	useRawLogical := kb.IEq(resCells, kb.C0)
	resSafe := kb.Select(useRawLogical, kb.C1, resCells)
	mapCell := func(p ir.Val) ir.Val {
		return kb.Select(useRawLogical, p, kb.UMod(p, resSafe))
	}

	c9 := kb.U32(9)
	c10 := kb.U32(10)
	c15 := kb.U32(15)
	c17 := kb.U32(17)
	c20 := kb.U32(20)
	c31 := kb.U32(31)
	c127 := kb.U32(127)
	c255 := kb.U32(255)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c1024 := kb.U32(1024)
	c2047 := kb.U32(2047)
	c2048 := kb.U32(2048)
	c2051 := kb.U32(2051)
	cMaxU32 := kb.U32(0xFFFFFFFF)

	markPageUsed := func(pg ir.Val) {
		kb.IfElse(isRefCount, func() {
			kb.If(kb.ULt(kb.LoadU32(chosenBlocksAddr, pg), kb.C8), func() {
				prev := kb.AtomicAddGlobalU32(chosenBlocksAddr, pg, kb.C1)
				kb.If(kb.LogAnd(hasUsedBits, kb.IEq(prev, kb.C0)), func() {
					wordIdx := kb.Shr(pg, kb.C5)
					bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
					kb.AtomicOrGlobalU32(usedBitsAddr, wordIdx, bitMask)
				})
			})
		}, func() {
			kb.If(hasUsedBits, func() {
				wordIdx := kb.Shr(pg, kb.C5)
				bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
				kb.If(kb.IEq(kb.BitAnd(kb.LoadU32(usedBitsAddr, wordIdx), bitMask), kb.C0), func() {
					kb.AtomicOrGlobalU32(usedBitsAddr, wordIdx, bitMask)
				})
			})
		})
	}

	bitonicSortN := func(arr ir.SharedArray, maxStageEnd ir.Val) {
		kb.ForU32(kb.C1, maxStageEnd, kb.C1, func(stage ir.Val) {
			kSize := kb.Shl(kb.C1, stage)
			kb.ForU32(kb.C0, stage, kb.C1, func(si ir.Val) {
				sub := kb.ISub(stage, si)
				subM1 := kb.ISub(sub, kb.C1)
				jDist := kb.Shl(kb.C1, subM1)
				lo := kb.BitOr(kb.Shl(kb.Shr(lid, subM1), sub), kb.BitAnd(lid, kb.ISub(jDist, kb.C1)))
				hi := kb.IAdd(lo, jDist)
				asc := kb.IEq(kb.BitAnd(lo, kSize), kb.C0)
				vLo := kb.LoadShared(arr, lo)
				vHi := kb.LoadShared(arr, hi)
				swap := kb.Select(asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
				kb.StoreShared(arr, lo, kb.Select(swap, vHi, vLo))
				kb.StoreShared(arr, hi, kb.Select(swap, vLo, vHi))
				kb.WorkgroupBarrier()
			})
		})
	}

	kb.If(kb.ULt(t, T), func() {
		scV4Buf := kb.ArgU64(2)
		gmU32Buf := kb.ArgU64(3)
		selAddr := kb.ArgU64(4)
		widthsBuf := kb.ArgU64(5)

		nKV := kb.IAdd(kb.IAdd(basePos, t), kb.C1)
		selBase := kb.IMul(t, selStride)

		// Short-context fast path (<= 2051 KV tokens)
		isShort := kb.ULt(nKV, kb.IAdd(c2051, kb.C1))
		kb.If(isShort, func() {
			kb.ForU32(lid, nKV, c256, func(p ir.Val) {
				kb.StoreU32(selAddr, kb.IAdd(selBase, p), mapCell(p))
			})
			nPagesShort := kb.Shr(kb.IAdd(nKV, kb.C3), kb.C2)
			kb.ForU32(lid, nPagesShort, c256, func(pg ir.Val) {
				markPageUsed(pg)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, nKV)
			})
		})

		// Long-context path (> 2051 KV tokens)
		kb.If(kb.UGt(nKV, c2051), func() {
			nValidKV := kb.Shr(nKV, kb.C2)
			nValid := kb.Select(hasCand, candCount, nValidKV)
			nBlocksEff := kb.Select(hasCand, candCount, nBlocks)
			nGroups := kb.Shr(kb.IAdd(nBlocksEff, kb.C7), kb.C3)
			nSuperGroups := kb.Shr(kb.IAdd(nBlocksEff, c127), kb.C7)
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)
			nValidSG := kb.Shr(kb.IAdd(nValid, c127), kb.C7)
			nFullGroups := kb.Shr(nValid, kb.C3)
			nFullSG := kb.Shr(nValid, kb.C7)

			scBase := kb.IMul(t, nGroups)
			gmU32Base := kb.IMul(t, kb.Shl(nSuperGroups, kb.C3))
			sgBase := kb.IMul(t, nSuperGroups)

			lane := kb.SubLane()
			subID := kb.Shr(lid, kb.C5)
			sgInChunk := kb.Shr(lid, kb.C4)
			inSG := kb.BitAnd(lid, c15)
			inSGWord := kb.Shr(inSG, kb.C1)
			inSGOdd := kb.INe(kb.BitAnd(inSG, kb.C1), kb.C0)
			cf2047 := kb.F32(2047.0)
			cfTiny := kb.F32(1e-30)

			// 1. Find maxScore over SuperGroupMax
			maxPart := kb.ForU32Accum(lid, nValidSG, c256, kb.CF0, func(sg, curM ir.Val) ir.Val {
				return kb.FMax(curM, kb.LoadF32(sgAddr, kb.IAdd(sgBase, sg)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadShared(smemMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadShared(smemMaxRed, kb.U32(s)))
			}
			bktScale := kb.Select(kb.FGt(maxSc, cfTiny), kb.FDiv(cf2047, maxSc), kb.CF0)

			scoreToBkt := func(vF32 ir.Val) ir.Val {
				cl := kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf2047)
				return kb.F32ToU32(cl)
			}

			loadGMCoalesced := func(sg ir.Val) ir.Val {
				gmP := kb.LoadU32(gmU32Buf, kb.IAdd(gmU32Base, kb.IAdd(kb.Shl(sg, kb.C3), inSGWord)))
				return kb.Select(inSGOdd, kb.UnpackFP16High(gmP), kb.UnpackFP16Low(gmP))
			}

			compactSurvSG := func(minBkt ir.Val, includeTail bool) (ir.Val, ir.Val) {
				hasMin := kb.UGt(minBkt, kb.C0)
				kb.If(hasMin, func() {
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreShared(smemCtrl, kb.C7, kb.C0)
						kb.StoreShared(smemCtrl, c17, kb.C0)
					})
					kb.WorkgroupBarrier()
					kb.ForU32(lid, nValidSG, c256, func(sg ir.Val) {
						sgBkt := scoreToBkt(kb.LoadF32(sgAddr, kb.IAdd(sgBase, sg)))
						hit := kb.LogAnd(kb.UGt(sgBkt, kb.C0), kb.UGe(sgBkt, minBkt))
						if includeTail {
							hit = kb.LogOr(hit, kb.IEq(sg, nFullSG))
						}
						kb.If(hit, func() {
							idx := kb.AtomicAddSharedU32(smemCtrl, kb.C7, kb.C1)
							kb.IfElse(kb.ULt(idx, c1024), func() {
								kb.StoreShared(smemSurv, idx, sg)
							}, func() {
								kb.StoreShared(smemCtrl, c17, kb.C1)
							})
						})
					})
					kb.WorkgroupBarrier()
				})
				ov := kb.LogOr(kb.LogNot(hasMin), kb.INe(kb.LoadShared(smemCtrl, c17), kb.C0))
				nSurv := kb.Select(ov, nValidSG, kb.LoadShared(smemCtrl, kb.C7))
				return nSurv, ov
			}

			findThreshParallel := func(floorCtrlSlot uint32) {
				revBase := kb.Shl(lid, kb.C3)
				cSum := kb.C0
				for k := uint32(0); k < 8; k++ {
					bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.U32(k)))
					cSum = kb.IAdd(cSum, kb.LoadShared(smemHist, bkt))
				}
				wSum := kb.SubgroupUAdd(cSum)
				inWave := kb.SubgroupExclusiveAddU32(cSum)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), wSum)
				})
				kb.WorkgroupBarrier()
				wavePref := kb.C0
				totAll := kb.C0
				for w := uint32(0); w < 8; w++ {
					cw := kb.U32(w)
					wv := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, cw))
					wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cw, subID), wv, kb.C0))
					totAll = kb.IAdd(totAll, wv)
				}
				tPref := kb.IAdd(wavePref, inWave)
				tEnd := kb.IAdd(tPref, cSum)
				kb.If(kb.LogAnd(kb.ULt(tPref, topKB), kb.UGe(tEnd, topKB)), func() {
					kb.StoreLocal(vAcc, tPref)
					kb.StoreLocal(vFound, kb.C0)
					kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
						kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
							bkt := kb.ISub(c2047, kb.IAdd(revBase, k))
							cnt := kb.LoadShared(smemHist, bkt)
							cur := kb.LoadLocal(vAcc)
							nxt := kb.IAdd(cur, cnt)
							kb.If(kb.UGe(nxt, topKB), func() {
								if floorCtrlSlot != 0 {
									kb.StoreShared(smemCtrl, kb.U32(floorCtrlSlot), bkt)
								} else {
									kb.StoreShared(smemCtrl, kb.C0, bkt)
									kb.StoreShared(smemCtrl, kb.C1, cur)
									kb.StoreShared(smemCtrl, kb.C3, kb.ISub(topKB, cur))
									kb.StoreShared(smemCtrl, kb.C16, cnt)
								}
								kb.StoreLocal(vFound, kb.C1)
							})
							kb.StoreLocal(vAcc, nxt)
						})
					})
				})
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.If(kb.ULt(totAll, topKB), func() {
						if floorCtrlSlot != 0 {
							kb.StoreShared(smemCtrl, kb.U32(floorCtrlSlot), kb.C0)
						} else {
							kb.StoreShared(smemCtrl, kb.C0, kb.C0)
							kb.StoreShared(smemCtrl, kb.C1, totAll)
							kb.StoreShared(smemCtrl, kb.C3, kb.ISub(topKB, totAll))
							kb.StoreShared(smemCtrl, kb.C16, cMaxU32)
						}
					})
					if floorCtrlSlot == 0 {
						kb.StoreShared(smemCtrl, kb.C2, kb.C0)
						kb.StoreShared(smemCtrl, kb.C4, kb.C0)
					}
				})
				kb.WorkgroupBarrier()
				if floorCtrlSlot != 0 {
					kb.ForU32(lid, c2048, c256, func(i ir.Val) {
						kb.StoreShared(smemHist, i, kb.C0)
					})
					kb.WorkgroupBarrier()
				}
			}

			// Zero histogram & ctrl
			kb.ForU32(lid, c2048, c256, func(i ir.Val) {
				kb.StoreShared(smemHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, c20), func() {
				kb.StoreShared(smemCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 0a: SuperGroupMax lower-bound pruning
			kb.If(kb.UGe(nFullSG, topKB), func() {
				kb.ForU32(lid, nFullSG, c256, func(sg ir.Val) {
					sgBkt := scoreToBkt(kb.LoadF32(sgAddr, kb.IAdd(sgBase, sg)))
					kb.If(kb.UGt(sgBkt, kb.C0), func() {
						kb.AtomicAddSharedU32(smemHist, sgBkt, kb.C1)
					})
				})
				kb.WorkgroupBarrier()
				findThreshParallel(6)
			})
			sgFloorBkt := kb.LoadShared(smemCtrl, kb.C6)

			// Pass 0b: GroupMax lower-bound pruning
			kb.If(kb.UGe(nFullGroups, topKB), func() {
				nSurv0, ov0 := compactSurvSG(sgFloorBkt, false)
				kb.ForU32(kb.C0, nSurv0, kb.C16, func(sChunk ir.Val) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv0), func() {
						sg := kb.Select(ov0, sIdx, kb.LoadShared(smemSurv, kb.Select(ov0, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nFullGroups), func() {
							gmBkt := scoreToBkt(loadGMCoalesced(sg))
							kb.If(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, sgFloorBkt)), func() {
								kb.AtomicAddSharedU32(smemHist, gmBkt, kb.C1)
							})
						})
					})
				})
				kb.WorkgroupBarrier()
				findThreshParallel(5)
			})
			gmFloorBkt := kb.LoadShared(smemCtrl, kb.C5)

			// Compact surviving supergroups for Pass 1 & Pass 2
			nSurv1, ov1 := compactSurvSG(gmFloorBkt, true)

			// Pass 1: Exact block histogram
			kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
				sIdx := kb.IAdd(sChunk, sgInChunk)
				kb.If(kb.ULt(sIdx, nSurv1), func() {
					sg := kb.Select(ov1, sIdx, kb.LoadShared(smemSurv, kb.Select(ov1, kb.C0, sIdx)))
					g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
					kb.If(kb.ULt(g, nValidGroups), func() {
						gmVal := loadGMCoalesced(sg)
						gmBkt := scoreToBkt(gmVal)
						gHit := kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.LogOr(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, gmFloorBkt)), kb.IEq(g, nFullGroups)))
						kb.If(gHit, func() {
							sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
							bStart := kb.Shl(g, kb.C3)
							w0 := kb.Extract(sv4, 0)
							w1 := kb.Extract(sv4, 1)
							w2 := kb.Extract(sv4, 2)
							w3 := kb.Extract(sv4, 3)
							kb.ForU32(kb.C0, kb.C4, kb.C1, func(wi ir.Val) {
								wLo := kb.Select(kb.IEq(wi, kb.C0), w0, w1)
								wHi := kb.Select(kb.IEq(wi, kb.C2), w2, w3)
								wCur := kb.Select(kb.ULt(wi, kb.C2), wLo, wHi)
								vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
								bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
								for bp := uint32(0); bp < 2; bp++ {
									b := kb.IAdd(bPair, kb.U32(bp))
									kb.If(kb.ULt(b, nValid), func() {
										bkt := scoreToBkt(vals[bp])
										kb.If(kb.LogAnd(kb.UGt(bkt, kb.C0), kb.UGe(bkt, gmFloorBkt)), func() {
											kb.AtomicAddSharedU32(smemHist, bkt, kb.C1)
										})
									})
								}
							})
						})
					})
				})
			})
			kb.WorkgroupBarrier()
			findThreshParallel(0)

			threshBkt := kb.LoadShared(smemCtrl, kb.C0)
			strictCount := kb.LoadShared(smemCtrl, kb.C1)
			eqLimit := kb.LoadShared(smemCtrl, kb.C3)
			cntEq := kb.LoadShared(smemCtrl, kb.C16)
			useFastEq := kb.LogAnd(kb.UGt(threshBkt, kb.C0), kb.ULt(cntEq, kb.IAdd(c512, kb.C1)))

			// Fused Pass 2A+2B when threshBkt > 0 && cntEq <= 512
			kb.IfElse(useFastEq, func() {
				kb.ForU32(lid, c512, c256, func(i ir.Val) {
					kb.StoreShared(smemHist, i, cMaxU32)
				})
				kb.WorkgroupBarrier()
				kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv1), func() {
						sg := kb.Select(ov1, sIdx, kb.LoadShared(smemSurv, kb.Select(ov1, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmVal := loadGMCoalesced(sg)
							gmBkt := scoreToBkt(gmVal)
							kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGe(gmBkt, threshBkt)), func() {
								sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
								bStart := kb.Shl(g, kb.C3)
								w0 := kb.Extract(sv4, 0)
								w1 := kb.Extract(sv4, 1)
								w2 := kb.Extract(sv4, 2)
								w3 := kb.Extract(sv4, 3)
								kb.ForU32(kb.C0, kb.C4, kb.C1, func(wi ir.Val) {
									wLo := kb.Select(kb.IEq(wi, kb.C0), w0, w1)
									wHi := kb.Select(kb.IEq(wi, kb.C2), w2, w3)
									wCur := kb.Select(kb.ULt(wi, kb.C2), wLo, wHi)
									vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
									bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
									for bp := uint32(0); bp < 2; bp++ {
										b := kb.IAdd(bPair, kb.U32(bp))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(vals[bp])
											kb.IfElse(kb.UGt(bkt, threshBkt), func() {
												slot := kb.AtomicAddSharedU32(smemCtrl, kb.C2, kb.C1)
												kb.If(kb.ULt(slot, topKB), func() {
													kb.StoreShared(smemChosen, slot, b)
												})
											}, func() {
												kb.If(kb.IEq(bkt, threshBkt), func() {
													es := kb.AtomicAddSharedU32(smemCtrl, kb.C4, kb.C1)
													kb.If(kb.ULt(es, c512), func() {
														kb.StoreShared(smemHist, es, b)
													})
												})
											})
										})
									}
								})
							})
						})
					})
				})
				kb.WorkgroupBarrier()
				kb.If(kb.UGt(eqLimit, kb.C0), func() {
					eqStg := kb.Select(kb.ULt(cntEq, kb.U32(257)), c9, c10)
					eqStg = kb.Select(kb.ULt(cntEq, kb.U32(129)), kb.C8, eqStg)
					eqStg = kb.Select(kb.ULt(cntEq, kb.U32(65)), kb.C7, eqStg)
					eqStg = kb.Select(kb.ULt(cntEq, kb.U32(33)), kb.C6, eqStg)
					eqStg = kb.Select(kb.ULt(cntEq, c17), kb.C5, eqStg)
					bitonicSortN(smemHist, eqStg)
					kb.ForU32(lid, eqLimit, c256, func(i ir.Val) {
						kb.StoreShared(smemChosen, kb.IAdd(strictCount, i), kb.LoadShared(smemHist, i))
					})
					kb.WorkgroupBarrier()
				})
			}, func() {
				// Fallback path when threshBkt == 0 or cntEq > 512
				kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk ir.Val) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv1), func() {
						sg := kb.Select(ov1, sIdx, kb.LoadShared(smemSurv, kb.Select(ov1, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmVal := loadGMCoalesced(sg)
							gmBkt := scoreToBkt(gmVal)
							kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGt(gmBkt, threshBkt)), func() {
								sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
								bStart := kb.Shl(g, kb.C3)
								w0 := kb.Extract(sv4, 0)
								w1 := kb.Extract(sv4, 1)
								w2 := kb.Extract(sv4, 2)
								w3 := kb.Extract(sv4, 3)
								kb.ForU32(kb.C0, kb.C4, kb.C1, func(wi ir.Val) {
									wLo := kb.Select(kb.IEq(wi, kb.C0), w0, w1)
									wHi := kb.Select(kb.IEq(wi, kb.C2), w2, w3)
									wCur := kb.Select(kb.ULt(wi, kb.C2), wLo, wHi)
									vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
									bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
									for bp := uint32(0); bp < 2; bp++ {
										b := kb.IAdd(bPair, kb.U32(bp))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(vals[bp])
											kb.If(kb.UGt(bkt, threshBkt), func() {
												slot := kb.AtomicAddSharedU32(smemCtrl, kb.C2, kb.C1)
												kb.If(kb.ULt(slot, topKB), func() {
													kb.StoreShared(smemChosen, slot, b)
												})
											})
										})
									}
								})
							})
						})
					})
				})
				kb.WorkgroupBarrier()
				kb.If(kb.UGt(eqLimit, kb.C0), func() {
					kb.ForU32(kb.C0, nValidSG, kb.C16, func(sgChunk ir.Val) {
						curEq := kb.LoadShared(smemCtrl, kb.C4)
						kb.If(kb.ULt(curEq, eqLimit), func() {
							kb.StoreLocal(vEqCnt, kb.C0)
							kb.StoreLocal(vEqMask, kb.C0)
							sg := kb.IAdd(sgChunk, sgInChunk)
							g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
							kb.If(kb.ULt(g, nValidGroups), func() {
								sgBkt := scoreToBkt(kb.LoadF32(sgAddr, kb.IAdd(sgBase, sg)))
								kb.If(kb.UGe(sgBkt, threshBkt), func() {
									gmVal := loadGMCoalesced(sg)
									gmBkt := scoreToBkt(gmVal)
									kb.If(kb.UGe(gmBkt, threshBkt), func() {
										bStart := kb.Shl(g, kb.C3)
										kb.IfElse(kb.FGt(gmVal, kb.CF0), func() {
											sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
											w0 := kb.Extract(sv4, 0)
											w1 := kb.Extract(sv4, 1)
											w2 := kb.Extract(sv4, 2)
											w3 := kb.Extract(sv4, 3)
											kb.ForU32(kb.C0, kb.C4, kb.C1, func(wi ir.Val) {
												wLo := kb.Select(kb.IEq(wi, kb.C0), w0, w1)
												wHi := kb.Select(kb.IEq(wi, kb.C2), w2, w3)
												wCur := kb.Select(kb.ULt(wi, kb.C2), wLo, wHi)
												vals := [2]ir.Val{kb.UnpackFP16Low(wCur), kb.UnpackFP16High(wCur)}
												bitBase := kb.Shl(wi, kb.C1)
												for bp := uint32(0); bp < 2; bp++ {
													bitIdx := kb.IAdd(bitBase, kb.U32(bp))
													b := kb.IAdd(bStart, bitIdx)
													kb.If(kb.ULt(b, nValid), func() {
														bkt := scoreToBkt(vals[bp])
														kb.If(kb.IEq(bkt, threshBkt), func() {
															kb.StoreLocal(vEqCnt, kb.IAdd(kb.LoadLocal(vEqCnt), kb.C1))
															kb.StoreLocal(vEqMask, kb.BitOr(kb.LoadLocal(vEqMask), kb.Shl(kb.C1, bitIdx)))
														})
													})
												}
											})
										}, func() {
											remB := kb.ISub(nValid, bStart)
											cnt := kb.Select(kb.ULt(remB, kb.C8), remB, kb.C8)
											mask := kb.Select(kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), c255)
											kb.StoreLocal(vEqCnt, cnt)
											kb.StoreLocal(vEqMask, mask)
										})
									})
								})
							})
							eqCnt := kb.LoadLocal(vEqCnt)
							inWave := kb.SubgroupExclusiveAddU32(eqCnt)
							waveTot := kb.SubgroupUAdd(eqCnt)
							kb.If(kb.IEq(lane, kb.C0), func() {
								kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), waveTot)
							})
							kb.WorkgroupBarrier()
							wavePref := kb.C0
							chunkTot := kb.C0
							for w := uint32(0); w < 8; w++ {
								cw := kb.U32(w)
								wv := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, cw))
								wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cw, subID), wv, kb.C0))
								chunkTot = kb.IAdd(chunkTot, wv)
							}
							kb.If(kb.IEq(lid, kb.C0), func() {
								kb.StoreShared(smemCtrl, kb.C4, kb.IAdd(curEq, chunkTot))
							})
							kb.If(kb.UGt(eqCnt, kb.C0), func() {
								eqMask := kb.LoadLocal(vEqMask)
								kb.StoreLocal(vEqRank, kb.IAdd(curEq, kb.IAdd(wavePref, inWave)))
								bStart := kb.Shl(g, kb.C3)
								for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
									kb.If(kb.INe(kb.BitAnd(eqMask, kb.U32(1<<bitIdx)), kb.C0), func() {
										rk := kb.LoadLocal(vEqRank)
										kb.If(kb.ULt(rk, eqLimit), func() {
											kb.StoreShared(smemChosen, kb.IAdd(strictCount, rk), kb.IAdd(bStart, kb.U32(bitIdx)))
										})
										kb.StoreLocal(vEqRank, kb.IAdd(rk, kb.C1))
									})
								}
							})
							kb.WorkgroupBarrier()
						})
					})
				})
			})

			// Remap candidate indices -> logical block IDs when Coarse-to-Fine indirect mode is active
			kb.If(hasCand, func() {
				tileIdx := kb.IAdd(tileBase, kb.Shr(t, kb.C6))
				cBase := kb.IMul(tileIdx, candCount)
				kb.ForU32(lid, c512, c256, func(i ir.Val) {
					cIdx := kb.LoadShared(smemChosen, i)
					kb.StoreShared(smemChosen, i, kb.LoadU32(candBlocksAddr, kb.IAdd(cBase, cIdx)))
				})
				kb.WorkgroupBarrier()
			})

			// Bitonic Sort smemChosen[0..511] ascending
			bitonicSortN(smemChosen, c10)

			// Expand 512 sorted blocks -> 2048 KV cell indices
			chosenBase := kb.IMul(t, c512)
			selV4Base := kb.Shr(selBase, kb.C2)
			kb.ForU32(lid, c512, c256, func(i ir.Val) {
				b := kb.LoadShared(smemChosen, i)
				markPageUsed(b)
				kb.If(hasChosenBlocks, func() {
					kb.StoreU32(chosenBlocksAddr, kb.IAdd(chosenBase, i), b)
				})
				baseP := kb.Shl(b, kb.C2)
				sv4 := kb.ConstructVec4U32(
					mapCell(baseP),
					mapCell(kb.IAdd(baseP, kb.C1)),
					mapCell(kb.IAdd(baseP, kb.C2)),
					mapCell(kb.IAdd(baseP, kb.C3)),
				)
				kb.StoreVec4U32NT(selAddr, kb.IAdd(selV4Base, i), sv4)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				pooledEnd := kb.Shl(nValidKV, kb.C2)
				rem := kb.ISub(nKV, pooledEnd)
				kb.If(kb.UGt(rem, kb.C0), func() {
					markPageUsed(nValidKV)
				})
				kb.ForU32(kb.C0, rem, kb.C1, func(r ir.Val) {
					kb.StoreU32(selAddr, kb.IAdd(selBase, kb.IAdd(c2048, r)), mapCell(kb.IAdd(pooledEnd, r)))
				})
				kb.StoreU32(widthsBuf, t, kb.IAdd(c2048, rem))
			})
		})
	})
	return kb.Build()
}
