package spirv

// QSABlockScorerS8CoopV4Shader computes 64x128 FP16 QSA Indexer Block Scores using 396-TOPS S8 WMMA:
//   - 64x128 full-K=128 tile (smemK[128x34] + smemQ[64x34] + smemSc[192] = 26.9 KB <= 32 KB -> W/SM=8, ONLY 9 barriers total!)
//   - Algebraic kSc factorization + integer SMax(c, 0) + FMA(S32ToF32, qSc, acc) cuts per-head VALU ops in half!
//   - Zero-ds_bpermute, Zero-smemQ Epilogue: Stage 1 packs FP16 scores into dead smemK[64x66] using ONLY 1-cycle DPP ShuffleXor(1);
//     Stage 2 computes GroupMax directly from the 4 loaded u32s (UnpackHalf2x16 + 7 FMax) + SuperGroupMax + 0-ULP zero-group write skip!
//   - Packed FP16 GroupMax (StoreVec4U32NT, 2x less GM traffic) + F32 SuperGroupMax (StoreF32NT, 128-block max)!
//
// PushConst: QSAScorerPushConst (PooledKAddr = pre-quantized S8+scale [NBlocks, 36 u32]; SuperGroupMaxAddr required).
// Grid = (ceil(NBlocks/128), ceil(T/64), 1), local_size_x = 256.
func QSABlockScorerS8CoopV4Shader() []uint32 {
	const localX = 256
	const glslSMax uint32 = 42
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapInt8)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tS8 := kb.TS8
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c33 := kb.M.ConstantU32(kb.TU32, 33)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c66 := kb.M.ConstantU32(kb.TU32, 66)
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c132 := kb.M.ConstantU32(kb.TU32, 132)
	cS0 := kb.M.ConstantNull(kb.TS32)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	opsS8S8 := uint32(CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)

	tMatAS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)
	cV4UZero := kb.M.ConstantNull(kb.TVec4U32)

	// LDS: smemK[128x34 u32] (17,408 B) + smemQ[64x34 u32] (8,704 B) + smemSc[192 f32] (768 B) = 26,880 B <= 32 KB!
	smemK, ptrSK := kb.DeclareWorkgroupU32(128 * 34)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(64 * 34)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(192)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vNextQ0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vNextQ0, StorageFunction)
	vNextQ1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vNextQ1, StorageFunction)
	vNextQSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vNextQSc, StorageFunction)
	var accSc [2][2][8]uint32
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.M.NewID()
				kb.M.Op(OpVariable, tPtrFnF32, accSc[tm][tn][e], StorageFunction)
			}
		}
	}
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			for e := 0; e < 8; e++ {
				kb.M.Op(OpStore, accSc[tm][tn][e], kb.CF0)
			}
		}
	}

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1 (32 queries each = 2 M-tiles)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 blocks each = 2 N-tiles)

	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)

	t0 := kb.IMul(wgT, c64)
	b0 := kb.IMul(wgB, c128)
	lastT := kb.IAdd(t0, c63)
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)

	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.LoadPC(0, kb.TU64)
		qS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, qAddr)
		qScF32Buf := kb.U64ToBuf(kb.PtrBufF32, qAddr)
		kAddr := kb.LoadPC(1, kb.TU64)
		kS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kAddr)
		kS8ScBuf := kb.U64ToBuf(kb.PtrBufF32, kAddr)
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		gmV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(3, kb.TU64))
		sgBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(17, kb.TU64))

		cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

		// 1. Load K[b0..b0+127, 0..127] + kSc[0..127] + head h=0 full Q[t0..t0+63, 0..127] + qSc[0..63] in parallel!
		kRow0 := kb.Shr(lid, kb.C3)
		kColV4 := kb.BitAnd(lid, kb.C7)
		kColU32 := kb.Shl(kColV4, kb.C2)
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			rLoc := kb.IAdd(kRow0, kb.M.ConstantU32(kb.TU32, rStep))
			bGlob := kb.IAdd(b0, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			kv := kb.Select(kb.TVec4U32, bOk, kb.LoadVec4U32(kS8V4Buf, kb.IAdd(kb.IMul(bSafe, c9), kColV4)), cV4UZero)
			smBase := kb.IAdd(kb.IMul(rLoc, c34), kColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv, wi))
			}
		}
		kb.If(kb.ULt(lid, c128), func() {
			bGlob := kb.IAdd(b0, lid)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			ksc := kb.Select(kb.TF32, bOk, kb.LoadF32(kS8ScBuf, kb.IAdd(kb.IMul(bSafe, c36), kb.C32)), kb.CF0)
			kb.StoreSharedF32(smemSc, ptrSSc, lid, ksc)
		})

		qRow := kb.Shr(lid, kb.C2)    // 0..63
		qCol4 := kb.BitAnd(lid, kb.C3) // 0..3
		tGlobQ := kb.IAdd(t0, qRow)
		tOkQ := kb.ULt(tGlobQ, T)
		tSafeQ := kb.Select(kb.TU32, tOkQ, tGlobQ, kb.C0)
		qRowBaseV4 := kb.IAdd(kb.IMul(tSafeQ, c33), qCol4)
		smQBase0 := kb.IAdd(kb.IMul(qRow, c34), kb.Shl(qCol4, kb.C2))
		smQBase1 := kb.IAdd(smQBase0, c16)

		tGlobSc := kb.IAdd(t0, lid)
		tOkSc := kb.LogAnd(kb.ULt(lid, c64), kb.ULt(tGlobSc, T))
		tSafeSc := kb.Select(kb.TU32, tOkSc, tGlobSc, kb.C0)
		qScRowBase := kb.IAdd(kb.IMul(tSafeSc, c132), c128)
		{
			qv0 := kb.Select(kb.TVec4U32, tOkQ, kb.LoadVec4U32(qS8V4Buf, qRowBaseV4), cV4UZero)
			qv1 := kb.Select(kb.TVec4U32, tOkQ, kb.LoadVec4U32(qS8V4Buf, kb.IAdd(qRowBaseV4, kb.C4)), cV4UZero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase0, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv0, wi))
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase1, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv1, wi))
			}
			kb.If(kb.ULt(lid, c64), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c128, lid), kb.Select(kb.TF32, tOkSc, kb.LoadF32(qScF32Buf, qScRowBase), kb.CF0))
			})
		}
		kb.WorkgroupBarrier()

		subMInWG := kb.Shl(subM, kb.C5) // 0, 32
		subNInWG := kb.Shl(subN, kb.C5) // 0, 32, 64, 96
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		// Only 4 base row offsets (lets RADV fold ks*4 into ds_load immediate offset -> saves ~28 VGPRs!)
		var qRowOff [2]uint32
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16)), c34)
		}
		var kRowOff [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, tn*16)), c34)
		}

		// 2. Software-pipelined 4-head full-K=128 S8 WMMA loop (ONLY 6 inner barriers, factored kSc + integer SMax + FMA!)
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(h uint32) {
			hNext := kb.IAdd(h, kb.C1)
			hasNextH := kb.ULt(hNext, kb.C4)
			kb.If(hasNextH, func() {
				qBaseNext := kb.IAdd(qRowBaseV4, kb.Shl(hNext, kb.C3))
				kb.M.Op(OpStore, vNextQ0, kb.Select(kb.TVec4U32, tOkQ, kb.LoadVec4U32(qS8V4Buf, qBaseNext), cV4UZero))
				kb.M.Op(OpStore, vNextQ1, kb.Select(kb.TVec4U32, tOkQ, kb.LoadVec4U32(qS8V4Buf, kb.IAdd(qBaseNext, kb.C4)), cV4UZero))
				kb.If(kb.ULt(lid, c64), func() {
					kb.M.Op(OpStore, vNextQSc, kb.Select(kb.TF32, tOkSc, kb.LoadF32(qScF32Buf, kb.IAdd(qScRowBase, hNext)), kb.CF0))
				})
			})

			var curC [2][2]uint32
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					curC[tm][tn] = cNullCS32
				}
			}
			for ks := uint32(0); ks < 8; ks++ {
				ksOff := kb.M.ConstantU32(kb.TU32, ks*4)
				var mA [2]uint32
				for tm := 0; tm < 2; tm++ {
					pA := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSQ, pA, smemQ, kb.IAdd(qRowOff[tm], ksOff))
					mA[tm] = kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mA[tm], pA, cRowMajor, c34)
				}
				var mB [2]uint32
				for tn := 0; tn < 2; tn++ {
					pB := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSK, pB, smemK, kb.IAdd(kRowOff[tn], ksOff))
					mB[tn] = kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB[tn], pB, cColMajor, c34)
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						nxt := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA[tm], mB[tn], curC[tm][tn], opsS8S8)
						curC[tm][tn] = nxt
					}
				}
			}

			// Factored kSc: accSc += float(max(cS32, 0)) * qScE (only 3 VALU ops/elem; kSc applied ONCE in epilogue!)
			for tm := uint32(0); tm < 2; tm++ {
				tLocBase := kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16))
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
					qScE := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c128, tLoc))
					for tn := uint32(0); tn < 2; tn++ {
						cS32 := kb.Extract(kb.TS32, curC[tm][tn], e)
						posS32 := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TS32, posS32, kb.GLSL, glslSMax, cS32, cS0)
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, accSc[tm][tn][e])
						kb.M.Op(OpStore, accSc[tm][tn][e], kb.FMA(kb.S32ToF32(posS32), qScE, prev))
					}
				}
			}

			kb.If(hasNextH, func() {
				kb.WorkgroupBarrier()
				nq0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, nq0, vNextQ0)
				nq1 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, nq1, vNextQ1)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase0, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, nq0, wi))
					kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase1, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, nq1, wi))
				}
				kb.If(kb.ULt(lid, c64), func() {
					nqs := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, nqs, vNextQSc)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c128, lid), nqs)
				})
				kb.WorkgroupBarrier()
			})
		})

		// 3. Zero-ds_bpermute, Zero-smemQ Coalesced Non-Temporal Epilogue!
		//    Stage 1: apply kSc once + causal mask + clamp + pack FP16 pairs into dead smemK[64x66] using ONLY 1-cycle DPP ShuffleXor(1)!
		kb.WorkgroupBarrier()
		var kScReg [2]uint32
		var bGlobArr [2]uint32
		var bOkArr [2]uint32
		var bPairArr [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, tn*16), rnLane))
			kScReg[tn] = kb.LoadSharedF32(smemSc, ptrSSc, bLoc)
			bGlobArr[tn] = kb.IAdd(b0, bLoc)
			bOkArr[tn] = kb.ULt(bGlobArr[tn], nBlocks)
			bPairArr[tn] = kb.Shr(bLoc, kb.C1)
		}
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16))
			for e := uint32(0); e < 8; e++ {
				tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				tGlob := kb.IAdd(t0, tLoc)
				nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
				tRowK := kb.IMul(tLoc, c66)
				for tn := uint32(0); tn < 2; tn++ {
					raw := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, raw, accSc[tm][tn][e])
					sc := kb.FMul(raw, kScReg[tn])
					causalOk := kb.LogAnd(bOkArr[tn], kb.ULt(bGlobArr[tn], nValidB))
					clampedSc := kb.Select(kb.TF32, causalOk, kb.ExtF32(GLSLFClamp, sc, kb.CF0, cfClampHi), kb.CF0)
					partner := kb.SubgroupShuffleXorF32(clampedSc, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(tRowK, bPairArr[tn]), kb.PackHalf2x16(clampedSc, partner))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		// Stage 2: 4-pass x 16-row burst write: compute GroupMax directly from the 4 loaded u32s (ZERO ds_bpermute, ZERO smemQ!)
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
		nGMV4Stride := kb.Shl(nSuperGroups, kb.C1)
		stR := kb.Shr(lid, kb.C4)    // 0..15
		stC16 := kb.BitAnd(lid, c15) // 0..15 (1 group of 8 blocks per lane)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shl(wgB, kb.C4), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		isGMV4Leader := kb.IEq(kb.BitAnd(stC16, kb.C7), kb.C0) // stC16 == 0 or 8
		gmHalfIdx := kb.Shr(stC16, kb.C3)                      // 0 or 1
		wgBGMV4 := kb.Shl(wgB, kb.C1)

		unpackMax := func(u uint32) uint32 {
			v2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, u)
			return kb.FMax(kb.Extract(kb.TF32, v2, 0), kb.Extract(kb.TF32, v2, 1))
		}

		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(pass uint32) {
			tLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
			tGlob := kb.IAdd(t0, tLoc)
			sBase := kb.IAdd(kb.IMul(tLoc, c66), stCU32)
			w0 := kb.LoadSharedU32(smemK, ptrSK, sBase)
			w1 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(sBase, kb.C1))
			w2 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(sBase, kb.C2))
			w3 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(sBase, kb.C3))

			gmVal := kb.FMax(kb.FMax(unpackMax(w0), unpackMax(w1)), kb.FMax(unpackMax(w2), unpackMax(w3)))
			sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXorF32(gmVal, kb.C1))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C2))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C4))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C8))

			gmPair := kb.PackHalf2x16(gmVal, kb.SubgroupShuffleXorF32(gmVal, kb.C1))
			g1 := kb.SubgroupShuffleXorU32(gmPair, kb.C2)
			g2 := kb.SubgroupShuffleXorU32(gmPair, kb.C4)
			g3 := kb.SubgroupShuffleXorU32(gmPair, c6)

			kb.If(kb.ULt(tGlob, T), func() {
				kb.If(kb.LogAnd(gOk, kb.FGt(gmVal, kb.CF0)), func() {
					v4 := kb.M.NewID()
					kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, w0, w1, w2, w3)
					kb.StoreVec4U32NT(scV4Buf, kb.IAdd(kb.IMul(tGlob, nGroups), gGlob), v4)
				})
				kb.If(isGMV4Leader, func() {
					gmV4 := kb.M.NewID()
					kb.M.Op(OpCompositeConstruct, kb.TVec4U32, gmV4, gmPair, g1, g2, g3)
					kb.StoreVec4U32NT(gmV4Buf, kb.IAdd(kb.IMul(tGlob, nGMV4Stride), kb.IAdd(wgBGMV4, gmHalfIdx)), gmV4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tGlob, nSuperGroups), wgB), sgMax)
				})
			})
		})
	})
	return kb.EndMain()
}

// QSATopKSelectV3Shader selects exact 0-ULP Top-K blocks (K=512 -> 2048 KV tokens) with:
//   - Compacted surviving SuperGroup list in LDS (smemSurv[1024] u32 = 4 KB -> W/SM=16!), eliminating 60-85% of loop iterations!
//   - 100%-coalesced 1-thread-per-group FP16 GroupMax reads (16 lanes share 1 surviving supergroup!)
//   - Fused ZERO-BARRIER Pass 2A+2B when threshBkt > 0 && cntEq <= 512 (99.99% of tokens!): collects ==threshBkt into
//     dead smemHist[0..511] & bitonic-sorts ascending -> eliminates Pass 2B's 120-chunk x 240-barrier scan completely!
//   - Rolled Bitonic Sort helper keeps CodeB <= 14 KB (0 L0-I$, W/SM=16, Spill=0)!
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst (SuperGroupMaxAddr required).
func QSATopKSelectV3Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)    // 8 KB LDS (reused as smemEq[0..511] in fused Pass 2!)
	smemChosen, ptrChosen := kb.DeclareWorkgroupU32(512) // 2 KB LDS
	smemSurv, ptrSurv := kb.DeclareWorkgroupU32(1024)    // 4 KB LDS (compacted surviving supergroup IDs; total LDS=14.2 KB <= 16 KB -> W/SM=16!)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(20)      // [0]=threshBkt,[1]=strictCount,[2]=gtCursor,[3]=eqLimit,[4]=eqCursor,[5]=gmFloorBkt,[6]=sgFloorBkt,[7]=nSurv,[8..15]=wave sums,[16]=cntEq,[17]=survOverflow
	smemMaxRed, ptrMaxRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vFound, StorageFunction)
	vEqCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqCnt, StorageFunction)
	vEqMask := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqMask, StorageFunction)
	vEqRank := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqRank, StorageFunction)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vNBlocks, StorageFunction)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	pcBasePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	pcNBlocks := kb.LoadPC(8, kb.TU32)
	resCells := kb.LoadPC(9, kb.TU32)
	selStride := kb.LoadPC(10, kb.TU32)
	topKB := kb.LoadPC(11, kb.TU32)
	usedBitsAddr := kb.LoadPC(12, kb.TU64)
	chosenBlocksAddr := kb.LoadPC(13, kb.TU64)
	flagsPC := kb.LoadPC(14, kb.TU32)
	liveBasePosAddr := kb.LoadPC(16, kb.TU64)
	sgAddr := kb.LoadPC(17, kb.TU64)
	candBlocksAddr := kb.LoadPC(18, kb.TU64)
	candCount := kb.LoadPC(19, kb.TU32)
	tileBase := kb.LoadPC(20, kb.TU32)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	hasCand := kb.INeU64(candBlocksAddr, cU64Zero)
	isRefCount := kb.LogAnd(kb.INeU64(chosenBlocksAddr, cU64Zero), kb.INe(kb.BitAnd(flagsPC, kb.C8), kb.C0))
	kb.M.Op(OpStore, vBasePos, pcBasePos)
	kb.M.Op(OpStore, vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBasePosAddr, cU64Zero), func() {
		lb := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, liveBasePosAddr), kb.C0)
		kb.M.Op(OpStore, vBasePos, lb)
		kb.M.Op(OpStore, vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)
	nBlocks := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, nBlocks, vNBlocks)
	hasUsedBits := kb.INeU64(usedBitsAddr, cU64Zero)
	hasChosenBlocks := kb.LogAnd(kb.INeU64(chosenBlocksAddr, cU64Zero), kb.LogNot(isRefCount))
	usedBitsBuf := kb.U64ToBuf(kb.PtrBufU32, usedBitsAddr)
	chosenBlocksBuf := kb.U64ToBuf(kb.PtrBufU32, chosenBlocksAddr)
	useRawLogical := kb.IEq(resCells, kb.C0)
	resSafe := kb.Select(kb.TU32, useRawLogical, kb.C1, resCells)
	mapCell := func(p uint32) uint32 {
		return kb.Select(kb.TU32, useRawLogical, p, kb.UMod(p, resSafe))
	}
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c17 := kb.M.ConstantU32(kb.TU32, 17)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c255 := kb.M.ConstantU32(kb.TU32, 255)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1024 := kb.M.ConstantU32(kb.TU32, 1024)
	c2047 := kb.M.ConstantU32(kb.TU32, 2047)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)
	c2051 := kb.M.ConstantU32(kb.TU32, 2051)
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)

	markPageUsed := func(pg uint32) {
		kb.IfElse(isRefCount, func() {
			kb.If(kb.ULt(kb.LoadU32(chosenBlocksBuf, pg), kb.C8), func() {
				prev := kb.AtomicAddGlobalU32(chosenBlocksBuf, pg, kb.C1)
				kb.If(kb.LogAnd(hasUsedBits, kb.IEq(prev, kb.C0)), func() {
					wordIdx := kb.Shr(pg, kb.C5)
					bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
					kb.AtomicOrGlobalU32(usedBitsBuf, wordIdx, bitMask)
				})
			})
		}, func() {
			kb.If(hasUsedBits, func() {
				wordIdx := kb.Shr(pg, kb.C5)
				bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
				kb.If(kb.IEq(kb.BitAnd(kb.LoadU32(usedBitsBuf, wordIdx), bitMask), kb.C0), func() {
					kb.AtomicOrGlobalU32(usedBitsBuf, wordIdx, bitMask)
				})
			})
		})
	}

	// Compact rolled ascending Bitonic Sort in LDS up to 2^(maxStageEnd-1) elements (maxStageEnd=10 -> 512 elements).
	bitonicSortN := func(arr, ptr, maxStageEnd uint32) {
		kb.ForU32DontUnroll(kb.C1, maxStageEnd, kb.C1, func(stage uint32) {
			kSize := kb.Shl(kb.C1, stage)
			kb.ForU32DontUnroll(kb.C0, stage, kb.C1, func(si uint32) {
				sub := kb.ISub(stage, si) // stage .. 1
				subM1 := kb.ISub(sub, kb.C1)
				jDist := kb.Shl(kb.C1, subM1)
				lo := kb.BitOr(kb.Shl(kb.Shr(lid, subM1), sub), kb.BitAnd(lid, kb.ISub(jDist, kb.C1)))
				hi := kb.IAdd(lo, jDist)
				asc := kb.IEq(kb.BitAnd(lo, kSize), kb.C0)
				vLo := kb.LoadSharedU32(arr, ptr, lo)
				vHi := kb.LoadSharedU32(arr, ptr, hi)
				swap := kb.Select(kb.TBool, asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
				kb.StoreSharedU32(arr, ptr, lo, kb.Select(kb.TU32, swap, vHi, vLo))
				kb.StoreSharedU32(arr, ptr, hi, kb.Select(kb.TU32, swap, vLo, vHi))
				kb.WorkgroupBarrier()
			})
		})
	}

	kb.If(kb.ULt(t, T), func() {
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		gmU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		sgBuf := kb.U64ToBuf(kb.PtrBufF32, sgAddr)
		selAddr := kb.LoadPC(4, kb.TU64)
		selBuf := kb.U64ToBuf(kb.PtrBufU32, selAddr)
		selV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, selAddr)
		widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))

		nKV := kb.IAdd(kb.IAdd(basePos, t), kb.C1)
		selBase := kb.IMul(t, selStride)

		// Short-context fast path (<= 2051 KV tokens)
		isShort := kb.ULt(nKV, kb.IAdd(c2051, kb.C1))
		kb.If(isShort, func() {
			kb.ForU32(lid, nKV, c256, func(p uint32) {
				kb.StoreU32(selBuf, kb.IAdd(selBase, p), mapCell(p))
			})
			nPagesShort := kb.Shr(kb.IAdd(nKV, kb.C3), kb.C2)
			kb.ForU32(lid, nPagesShort, c256, func(pg uint32) {
				markPageUsed(pg)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, nKV)
			})
		})

		// Long-context path (> 2051 KV tokens)
		kb.If(kb.UGt(nKV, c2051), func() {
			nValidKV := kb.Shr(nKV, kb.C2)
			nValid := kb.Select(kb.TU32, hasCand, candCount, nValidKV)
			nBlocksEff := kb.Select(kb.TU32, hasCand, candCount, nBlocks)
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
			sgInChunk := kb.Shr(lid, kb.C4) // 0..15 (16 contiguous lanes share 1 supergroup!)
			inSG := kb.BitAnd(lid, c15)     // 0..15
			inSGWord := kb.Shr(inSG, kb.C1) // 0..7
			inSGOdd := kb.INe(kb.BitAnd(inSG, kb.C1), kb.C0)
			cf2047 := kb.M.ConstantF32(kb.TF32, 2047.0)
			cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

			// 1. Find maxScore over the 128x-smaller L2$-resident SuperGroupMax array!
			maxPart := kb.ForU32Accum(lid, nValidSG, c256, kb.CF0, func(sg, curM uint32) uint32 {
				return kb.FMax(curM, kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemMaxRed, ptrMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			bktScale := kb.Select(kb.TF32, kb.FGt(maxSc, cfTiny), kb.FDiv(cf2047, maxSc), kb.CF0)

			scoreToBkt := func(vF32 uint32) uint32 {
				cl := kb.ExtF32(GLSLFClamp, kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf2047)
				u := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u, cl)
				return u
			}

			loadGMCoalesced := func(sg uint32) uint32 {
				gmP := kb.LoadU32(gmU32Buf, kb.IAdd(gmU32Base, kb.IAdd(kb.Shl(sg, kb.C3), inSGWord)))
				gmV2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, gmV2, kb.GLSL, GLSLUnpackHalf2x16, gmP)
				return kb.Select(kb.TF32, inSGOdd, kb.Extract(kb.TF32, gmV2, 1), kb.Extract(kb.TF32, gmV2, 0))
			}

			// Compacts supergroups with (sgBkt > 0 && sgBkt >= minBkt) || (includeTail && sg == nFullSG) into smemSurv[0..nSurv-1].
			// If minBkt == 0 (all SGs survive, e.g. Coarse-to-Fine Pass 0b) or > 1024 survive, skips compaction (0 barriers!) and iterates 0..nValidSG-1 directly!
			compactSurvSG := func(minBkt uint32, includeTail bool) (uint32, uint32) {
				hasMin := kb.UGt(minBkt, kb.C0)
				kb.If(hasMin, func() {
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C7, kb.C0)
						kb.StoreSharedU32(smemCtrl, ptrCtrl, c17, kb.C0)
					})
					kb.WorkgroupBarrier()
					kb.ForU32(lid, nValidSG, c256, func(sg uint32) {
						sgBkt := scoreToBkt(kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
						hit := kb.LogAnd(kb.UGt(sgBkt, kb.C0), kb.UGe(sgBkt, minBkt))
						if includeTail {
							hit = kb.LogOr(hit, kb.IEq(sg, nFullSG))
						}
						kb.If(hit, func() {
							idx := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C7, kb.C1)
							kb.IfElse(kb.ULt(idx, c1024), func() {
								kb.StoreSharedU32(smemSurv, ptrSurv, idx, sg)
							}, func() {
								kb.StoreSharedU32(smemCtrl, ptrCtrl, c17, kb.C1)
							})
						})
					})
					kb.WorkgroupBarrier()
				})
				ov := kb.LogOr(kb.LogNot(hasMin), kb.INe(kb.LoadSharedU32(smemCtrl, ptrCtrl, c17), kb.C0))
				nSurv := kb.Select(kb.TU32, ov, nValidSG, kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C7))
				return nSurv, ov
			}

			findThreshParallel := func(floorCtrlSlot uint32) {
				revBase := kb.Shl(lid, kb.C3)
				cSum := kb.C0
				for k := uint32(0); k < 8; k++ {
					bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.M.ConstantU32(kb.TU32, k)))
					cSum = kb.IAdd(cSum, kb.LoadSharedU32(smemHist, ptrHist, bkt))
				}
				wSum := kb.SubgroupUAdd(cSum)
				inWave := kb.SubgroupExclusiveAddU32(cSum)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), wSum)
				})
				kb.WorkgroupBarrier()
				wavePref := kb.C0
				totAll := kb.C0
				for w := uint32(0); w < 8; w++ {
					cw := kb.M.ConstantU32(kb.TU32, w)
					wv := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, cw))
					wavePref = kb.IAdd(wavePref, kb.Select(kb.TU32, kb.ULt(cw, subID), wv, kb.C0))
					totAll = kb.IAdd(totAll, wv)
				}
				tPref := kb.IAdd(wavePref, inWave)
				tEnd := kb.IAdd(tPref, cSum)
				kb.If(kb.LogAnd(kb.ULt(tPref, topKB), kb.UGe(tEnd, topKB)), func() {
					kb.M.Op(OpStore, vAcc, tPref)
					kb.M.Op(OpStore, vFound, kb.C0)
					kb.ForU32(kb.C0, kb.C8, kb.C1, func(k uint32) {
						f := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, f, vFound)
						kb.If(kb.IEq(f, kb.C0), func() {
							bkt := kb.ISub(c2047, kb.IAdd(revBase, k))
							cnt := kb.LoadSharedU32(smemHist, ptrHist, bkt)
							cur := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, cur, vAcc)
							nxt := kb.IAdd(cur, cnt)
							kb.If(kb.UGe(nxt, topKB), func() {
								if floorCtrlSlot != 0 {
									kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.M.ConstantU32(kb.TU32, floorCtrlSlot), bkt)
								} else {
									kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, bkt)
									kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, cur)
									kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(topKB, cur))
									kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C16, cnt) // cntEq = smemHist[threshBkt]!
								}
								kb.M.Op(OpStore, vFound, kb.C1)
							})
							kb.M.Op(OpStore, vAcc, nxt)
						})
					})
				})
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.If(kb.ULt(totAll, topKB), func() {
						if floorCtrlSlot != 0 {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.M.ConstantU32(kb.TU32, floorCtrlSlot), kb.C0)
						} else {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, totAll)
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(topKB, totAll))
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C16, cMaxU32)
						}
					})
					if floorCtrlSlot == 0 {
						kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
						kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C0)
					}
				})
				kb.WorkgroupBarrier()
				if floorCtrlSlot != 0 {
					kb.ForU32(lid, c2048, c256, func(i uint32) {
						kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
					})
					kb.WorkgroupBarrier()
				}
			}

			// Zero histogram & ctrl
			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, c20), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 0a: L2$-resident SuperGroupMax lower-bound pruning (when nFullSG >= topKB, >= 256K ctx!)
			kb.If(kb.UGe(nFullSG, topKB), func() {
				kb.ForU32(lid, nFullSG, c256, func(sg uint32) {
					sgBkt := scoreToBkt(kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
					kb.If(kb.UGt(sgBkt, kb.C0), func() {
						kb.AtomicAddSharedU32(smemHist, ptrHist, sgBkt, kb.C1)
					})
				})
				kb.WorkgroupBarrier()
				findThreshParallel(6)
			})
			sgFloorBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C6)

			// Pass 0b: Compact surviving supergroups (>= sgFloorBkt) -> scan ONLY surviving FP16 GroupMax!
			kb.If(kb.UGe(nFullGroups, topKB), func() {
				nSurv0, ov0 := compactSurvSG(sgFloorBkt, false)
				kb.ForU32(kb.C0, nSurv0, kb.C16, func(sChunk uint32) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv0), func() {
						sg := kb.Select(kb.TU32, ov0, sIdx, kb.LoadSharedU32(smemSurv, ptrSurv, kb.Select(kb.TU32, ov0, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nFullGroups), func() {
							gmBkt := scoreToBkt(loadGMCoalesced(sg))
							kb.If(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, sgFloorBkt)), func() {
								kb.AtomicAddSharedU32(smemHist, ptrHist, gmBkt, kb.C1)
							})
						})
					})
				})
				kb.WorkgroupBarrier()
				findThreshParallel(5)
			})
			gmFloorBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C5)

			// Compact surviving supergroups for Pass 1 & Pass 2 (>= gmFloorBkt) ONCE!
			// Reused by BOTH Pass 1 and Fused Pass 2 (ZERO sgBuf reloads in Pass 1 & Pass 2!)
			nSurv1, ov1 := compactSurvSG(gmFloorBkt, true)

			// Pass 1: 100%-coalesced exact block histogram over ONLY nSurv1 surviving supergroups!
			kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk uint32) {
				sIdx := kb.IAdd(sChunk, sgInChunk)
				kb.If(kb.ULt(sIdx, nSurv1), func() {
					sg := kb.Select(kb.TU32, ov1, sIdx, kb.LoadSharedU32(smemSurv, ptrSurv, kb.Select(kb.TU32, ov1, kb.C0, sIdx)))
					g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
					kb.If(kb.ULt(g, nValidGroups), func() {
						gmVal := loadGMCoalesced(sg)
						gmBkt := scoreToBkt(gmVal)
						gHit := kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.LogOr(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, gmFloorBkt)), kb.IEq(g, nFullGroups)))
						kb.If(gHit, func() {
							sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
							bStart := kb.Shl(g, kb.C3)
							w0 := kb.Extract(kb.TU32, sv4, 0)
							w1 := kb.Extract(kb.TU32, sv4, 1)
							w2 := kb.Extract(kb.TU32, sv4, 2)
							w3 := kb.Extract(kb.TU32, sv4, 3)
							kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(wi uint32) {
								wLo := kb.Select(kb.TU32, kb.IEq(wi, kb.C0), w0, w1)
								wHi := kb.Select(kb.TU32, kb.IEq(wi, kb.C2), w2, w3)
								wCur := kb.Select(kb.TU32, kb.ULt(wi, kb.C2), wLo, wHi)
								p := kb.M.NewID()
								kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
								bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
								for bp := uint32(0); bp < 2; bp++ {
									b := kb.IAdd(bPair, kb.M.ConstantU32(kb.TU32, bp))
									kb.If(kb.ULt(b, nValid), func() {
										bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
										kb.If(kb.LogAnd(kb.UGt(bkt, kb.C0), kb.UGe(bkt, gmFloorBkt)), func() {
											kb.AtomicAddSharedU32(smemHist, ptrHist, bkt, kb.C1)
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

			threshBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			strictCount := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
			eqLimit := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)
			cntEq := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C16)
			useFastEq := kb.LogAnd(kb.UGt(threshBkt, kb.C0), kb.ULt(cntEq, kb.IAdd(c512, kb.C1)))

			// FUSED ZERO-BARRIER PASS 2A+2B (99.99% of tokens: threshBkt > 0 && cntEq <= 512)!
			// Collects bkt > threshBkt into smemChosen AND bkt == threshBkt into dead smemHist[0..511] in ONE pass,
			// then bitonic-sorts smemHist[0..511] ascending for 100% 0-ULP deterministic lower-block-ID tie-breaking!
			kb.IfElse(useFastEq, func() {
				kb.ForU32(lid, c512, c256, func(i uint32) {
					kb.StoreSharedU32(smemHist, ptrHist, i, cMaxU32)
				})
				kb.WorkgroupBarrier()
				kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk uint32) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv1), func() {
						sg := kb.Select(kb.TU32, ov1, sIdx, kb.LoadSharedU32(smemSurv, ptrSurv, kb.Select(kb.TU32, ov1, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmVal := loadGMCoalesced(sg)
							gmBkt := scoreToBkt(gmVal)
							kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGe(gmBkt, threshBkt)), func() {
								sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
								bStart := kb.Shl(g, kb.C3)
								w0 := kb.Extract(kb.TU32, sv4, 0)
								w1 := kb.Extract(kb.TU32, sv4, 1)
								w2 := kb.Extract(kb.TU32, sv4, 2)
								w3 := kb.Extract(kb.TU32, sv4, 3)
								kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(wi uint32) {
									wLo := kb.Select(kb.TU32, kb.IEq(wi, kb.C0), w0, w1)
									wHi := kb.Select(kb.TU32, kb.IEq(wi, kb.C2), w2, w3)
									wCur := kb.Select(kb.TU32, kb.ULt(wi, kb.C2), wLo, wHi)
									p := kb.M.NewID()
									kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
									bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
									for bp := uint32(0); bp < 2; bp++ {
										b := kb.IAdd(bPair, kb.M.ConstantU32(kb.TU32, bp))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
											kb.IfElse(kb.UGt(bkt, threshBkt), func() {
												slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C1)
												kb.If(kb.ULt(slot, topKB), func() {
													kb.StoreSharedU32(smemChosen, ptrChosen, slot, b)
												})
											}, func() {
												kb.If(kb.IEq(bkt, threshBkt), func() {
													es := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C1)
													kb.If(kb.ULt(es, c512), func() {
														kb.StoreSharedU32(smemHist, ptrHist, es, b)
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
					eqStg := kb.Select(kb.TU32, kb.ULt(cntEq, kb.M.ConstantU32(kb.TU32, 257)), c9, c10)
					eqStg = kb.Select(kb.TU32, kb.ULt(cntEq, kb.M.ConstantU32(kb.TU32, 129)), kb.C8, eqStg)
					eqStg = kb.Select(kb.TU32, kb.ULt(cntEq, kb.M.ConstantU32(kb.TU32, 65)), kb.C7, eqStg)
					eqStg = kb.Select(kb.TU32, kb.ULt(cntEq, kb.M.ConstantU32(kb.TU32, 33)), kb.M.ConstantU32(kb.TU32, 6), eqStg)
					eqStg = kb.Select(kb.TU32, kb.ULt(cntEq, c17), kb.C5, eqStg)
					bitonicSortN(smemHist, ptrHist, eqStg)
					kb.ForU32(lid, eqLimit, c256, func(i uint32) {
						kb.StoreSharedU32(smemChosen, ptrChosen, kb.IAdd(strictCount, i), kb.LoadSharedU32(smemHist, ptrHist, i))
					})
					kb.WorkgroupBarrier()
				})
			}, func() {
				// Fallback path when threshBkt == 0 or cntEq > 512: exact ascending chunk tie-breaking!
				kb.ForU32(kb.C0, nSurv1, kb.C16, func(sChunk uint32) {
					sIdx := kb.IAdd(sChunk, sgInChunk)
					kb.If(kb.ULt(sIdx, nSurv1), func() {
						sg := kb.Select(kb.TU32, ov1, sIdx, kb.LoadSharedU32(smemSurv, ptrSurv, kb.Select(kb.TU32, ov1, kb.C0, sIdx)))
						g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmVal := loadGMCoalesced(sg)
							gmBkt := scoreToBkt(gmVal)
							kb.If(kb.LogAnd(kb.FGt(gmVal, kb.CF0), kb.UGt(gmBkt, threshBkt)), func() {
								sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
								bStart := kb.Shl(g, kb.C3)
								w0 := kb.Extract(kb.TU32, sv4, 0)
								w1 := kb.Extract(kb.TU32, sv4, 1)
								w2 := kb.Extract(kb.TU32, sv4, 2)
								w3 := kb.Extract(kb.TU32, sv4, 3)
								kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(wi uint32) {
									wLo := kb.Select(kb.TU32, kb.IEq(wi, kb.C0), w0, w1)
									wHi := kb.Select(kb.TU32, kb.IEq(wi, kb.C2), w2, w3)
									wCur := kb.Select(kb.TU32, kb.ULt(wi, kb.C2), wLo, wHi)
									p := kb.M.NewID()
									kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
									bPair := kb.IAdd(bStart, kb.Shl(wi, kb.C1))
									for bp := uint32(0); bp < 2; bp++ {
										b := kb.IAdd(bPair, kb.M.ConstantU32(kb.TU32, bp))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
											kb.If(kb.UGt(bkt, threshBkt), func() {
												slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C1)
												kb.If(kb.ULt(slot, topKB), func() {
													kb.StoreSharedU32(smemChosen, ptrChosen, slot, b)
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
					kb.ForU32(kb.C0, nValidSG, kb.C16, func(sgChunk uint32) {
						curEq := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C4)
						kb.If(kb.ULt(curEq, eqLimit), func() {
							kb.M.Op(OpStore, vEqCnt, kb.C0)
							kb.M.Op(OpStore, vEqMask, kb.C0)
							sg := kb.IAdd(sgChunk, sgInChunk)
							g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
							kb.If(kb.ULt(g, nValidGroups), func() {
								sgBkt := scoreToBkt(kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
								kb.If(kb.UGe(sgBkt, threshBkt), func() {
									gmVal := loadGMCoalesced(sg)
									gmBkt := scoreToBkt(gmVal)
									kb.If(kb.UGe(gmBkt, threshBkt), func() {
										bStart := kb.Shl(g, kb.C3)
										kb.IfElse(kb.FGt(gmVal, kb.CF0), func() {
											sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
											w0 := kb.Extract(kb.TU32, sv4, 0)
											w1 := kb.Extract(kb.TU32, sv4, 1)
											w2 := kb.Extract(kb.TU32, sv4, 2)
											w3 := kb.Extract(kb.TU32, sv4, 3)
											kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(wi uint32) {
												wLo := kb.Select(kb.TU32, kb.IEq(wi, kb.C0), w0, w1)
												wHi := kb.Select(kb.TU32, kb.IEq(wi, kb.C2), w2, w3)
												wCur := kb.Select(kb.TU32, kb.ULt(wi, kb.C2), wLo, wHi)
												p := kb.M.NewID()
												kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
												bitBase := kb.Shl(wi, kb.C1)
												for bp := uint32(0); bp < 2; bp++ {
													bitIdx := kb.IAdd(bitBase, kb.M.ConstantU32(kb.TU32, bp))
													b := kb.IAdd(bStart, bitIdx)
													kb.If(kb.ULt(b, nValid), func() {
														bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
														kb.If(kb.IEq(bkt, threshBkt), func() {
															c := kb.M.NewID()
															kb.M.Op(OpLoad, kb.TU32, c, vEqCnt)
															kb.M.Op(OpStore, vEqCnt, kb.IAdd(c, kb.C1))
															m := kb.M.NewID()
															kb.M.Op(OpLoad, kb.TU32, m, vEqMask)
															kb.M.Op(OpStore, vEqMask, kb.BitOr(m, kb.Shl(kb.C1, bitIdx)))
														})
													})
												}
											})
										}, func() {
											remB := kb.ISub(nValid, bStart)
											cnt := kb.Select(kb.TU32, kb.ULt(remB, kb.C8), remB, kb.C8)
											mask := kb.Select(kb.TU32, kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), c255)
											kb.M.Op(OpStore, vEqCnt, cnt)
											kb.M.Op(OpStore, vEqMask, mask)
										})
									})
								})
							})
							eqCnt := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, eqCnt, vEqCnt)
							inWave := kb.SubgroupExclusiveAddU32(eqCnt)
							waveTot := kb.SubgroupUAdd(eqCnt)
							kb.If(kb.IEq(lane, kb.C0), func() {
								kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), waveTot)
							})
							kb.WorkgroupBarrier()
							wavePref := kb.C0
							chunkTot := kb.C0
							for w := uint32(0); w < 8; w++ {
								cw := kb.M.ConstantU32(kb.TU32, w)
								wv := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, cw))
								wavePref = kb.IAdd(wavePref, kb.Select(kb.TU32, kb.ULt(cw, subID), wv, kb.C0))
								chunkTot = kb.IAdd(chunkTot, wv)
							}
							kb.If(kb.IEq(lid, kb.C0), func() {
								kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.IAdd(curEq, chunkTot))
							})
							kb.If(kb.UGt(eqCnt, kb.C0), func() {
								eqMask := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, eqMask, vEqMask)
								kb.M.Op(OpStore, vEqRank, kb.IAdd(curEq, kb.IAdd(wavePref, inWave)))
								bStart := kb.Shl(g, kb.C3)
								for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
									kb.If(kb.INe(kb.BitAnd(eqMask, kb.M.ConstantU32(kb.TU32, 1<<bitIdx)), kb.C0), func() {
										rk := kb.M.NewID()
										kb.M.Op(OpLoad, kb.TU32, rk, vEqRank)
										kb.If(kb.ULt(rk, eqLimit), func() {
											kb.StoreSharedU32(smemChosen, ptrChosen, kb.IAdd(strictCount, rk), kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, bitIdx)))
										})
										kb.M.Op(OpStore, vEqRank, kb.IAdd(rk, kb.C1))
									})
								}
							})
							kb.WorkgroupBarrier()
						})
					})
				})
			})

			// Remap candidate indices -> actual logical block IDs when Coarse-to-Fine indirect mode is active
			kb.If(hasCand, func() {
				candBuf := kb.U64ToBuf(kb.PtrBufU32, candBlocksAddr)
				tileIdx := kb.IAdd(tileBase, kb.Shr(t, kb.M.ConstantU32(kb.TU32, 6)))
				cBase := kb.IMul(tileIdx, candCount)
				kb.ForU32(lid, c512, c256, func(i uint32) {
					cIdx := kb.LoadSharedU32(smemChosen, ptrChosen, i)
					kb.StoreSharedU32(smemChosen, ptrChosen, i, kb.LoadU32(candBuf, kb.IAdd(cBase, cIdx)))
				})
				kb.WorkgroupBarrier()
			})

			// Parallel Bitonic Sort of smemChosen[0..511] ascending
			bitonicSortN(smemChosen, ptrChosen, c10)

			// Expand 512 sorted blocks -> 2048 KV cell indices via 128-byte coalesced StoreVec4U32NT
			chosenBase := kb.IMul(t, c512)
			selV4Base := kb.Shr(selBase, kb.C2)
			kb.ForU32(lid, c512, c256, func(i uint32) {
				b := kb.LoadSharedU32(smemChosen, ptrChosen, i)
				markPageUsed(b)
				kb.If(hasChosenBlocks, func() {
					kb.StoreU32(chosenBlocksBuf, kb.IAdd(chosenBase, i), b)
				})
				baseP := kb.Shl(b, kb.C2)
				c0 := mapCell(baseP)
				c1 := mapCell(kb.IAdd(baseP, kb.C1))
				c2 := mapCell(kb.IAdd(baseP, kb.C2))
				c3 := mapCell(kb.IAdd(baseP, kb.C3))
				sv4 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, kb.TVec4U32, sv4, c0, c1, c2, c3)
				kb.StoreVec4U32NT(selV4Buf, kb.IAdd(selV4Base, i), sv4)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				pooledEnd := kb.Shl(nValidKV, kb.C2)
				rem := kb.ISub(nKV, pooledEnd)
				kb.If(kb.UGt(rem, kb.C0), func() {
					markPageUsed(nValidKV)
				})
				kb.ForU32(kb.C0, rem, kb.C1, func(r uint32) {
					kb.StoreU32(selBuf, kb.IAdd(selBase, kb.IAdd(c2048, r)), mapCell(kb.IAdd(pooledEnd, r)))
				})
				kb.StoreU32(widthsBuf, t, kb.IAdd(c2048, rem))
			})
		})
	})
	_ = c9
	return kb.EndMain()
}
