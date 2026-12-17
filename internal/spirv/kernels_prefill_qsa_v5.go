package spirv

// QSAIdxPoolCoarseQPushConst is the push constant block for QSAIdxPoolCoarseQShader (32 bytes).
type QSAIdxPoolCoarseQPushConst struct {
	SrcQS8Addr uint64 // [T, 132 u32] packed S8 IdxQ + 4 F32 scales
	DstQS8Addr uint64 // [NCoarseQ, 132 u32] packed S8 averaged coarse Q + 4 F32 scales
	T          uint32 // number of fine tokens in this batch
	NCoarseQ   uint32 // number of coarse queries (= nTiles * 4)
	SubQ       uint32 // tokens averaged per coarse query (e.g. 16)
	Pad0       uint32
}

// QSACoarseScorerPushConst is the push constant block for QSACoarseScorerS8Shader (64 bytes).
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
	SubQ             uint32 // coarse query pooling stride: 0 or 16 = 4 coarseQ/tile (16 tiles/WG), 32 = 2 coarseQ/tile (32 tiles/WG)
	Pad1             uint32
}

// QSACoarseTopCPushConst is the push constant block for QSACoarseTopCShader (48 bytes).
type QSACoarseTopCPushConst struct {
	CoarseScoresAddr uint64 // [NTiles, ceil(NBlocks/8)] Vec4U32 (8 FP16 scores/group)
	CoarseSGMaxAddr  uint64 // [NTiles, ceil(NBlocks/128)] F32 supergroup maxima
	CandBlocksAddr   uint64 // [NTiles, CandCount] u32 ascending candidate block IDs
	BasePos          uint32 // absolute token position of token 0 in this batch
	T                uint32 // fine token count in this batch
	NTiles           uint32 // number of 64-query tiles
	NBlocks          uint32 // total pooled K blocks available
	CandCount        uint32 // candidates per tile (e.g. 16384)
	Pad0             uint32
}

// QSAIdxPoolCoarseQShader averages SubQ consecutive packed S8 IdxQ queries into 1 packed S8 coarse query!
// Zero-LDS, zero-barrier 4-wave design: 1 Wave32 per head, each lane owns 1 u32 (4 consecutive S8 dims)
// for 100% coalesced 128-byte loads/stores and zero subgroup shuffles!
// Grid = (NCoarseQ, 1, 1), local_size_x = 128.
func QSAIdxPoolCoarseQShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [4]uint32
	for k := 0; k < 4; k++ {
		vAcc[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[k], StorageFunction)
	}

	qIdx := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()     // 0..31 (u32 word index within head)
	h := kb.Shr(lid, kb.C5)  // 0..3 (head index)
	T := kb.LoadPC(2, kb.TU32)
	nCoarseQ := kb.LoadPC(3, kb.TU32)
	subQ := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(qIdx, nCoarseQ), func() {
		srcAddr := kb.LoadPC(0, kb.TU64)
		dstAddr := kb.LoadPC(1, kb.TU64)
		srcU32 := kb.U64ToBuf(kb.PtrBufU32, srcAddr)
		srcF32 := kb.U64ToBuf(kb.PtrBufF32, srcAddr)
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, dstAddr)
		dstF32 := kb.U64ToBuf(kb.PtrBufF32, dstAddr)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c132 := kb.M.ConstantU32(kb.TU32, 132)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		for k := 0; k < 4; k++ {
			kb.M.Op(OpStore, vAcc[k], kb.CF0)
		}

		t0 := kb.IMul(qIdx, subQ)
		tEndRaw := kb.IAdd(t0, subQ)
		t1 := kb.Select(kb.TU32, kb.ULt(tEndRaw, T), tEndRaw, T)
		hWordOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
		hScOff := kb.IAdd(c128, h)

		kb.If(kb.ULt(t0, T), func() {
			kb.ForU32DontUnroll(t0, t1, kb.C1, func(t uint32) {
				rowBase := kb.IMul(t, c132)
				qSc := kb.LoadF32(srcF32, kb.IAdd(rowBase, hScOff))
				w := kb.LoadU32(srcU32, kb.IAdd(rowBase, hWordOff))
				offs := [4]uint32{kb.C0, kb.C8, kb.C16, c24}
				for k := 0; k < 4; k++ {
					s := kb.BitFieldSExtract(w, offs[k], kb.C8)
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, vAcc[k])
					kb.M.Op(OpStore, vAcc[k], kb.FMA(kb.S32ToF32(s), qSc, prev))
				}
			})
		})

		var a [4]uint32
		for k := 0; k < 4; k++ {
			a[k] = kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, a[k], vAcc[k])
		}
		maxLoc := kb.FMax(kb.FMax(kb.FAbs(a[0]), kb.FAbs(a[1])), kb.FMax(kb.FAbs(a[2]), kb.FAbs(a[3])))
		maxAbs := kb.SubgroupFMax(maxLoc)
		cntU := kb.Select(kb.TU32, kb.ULt(t0, T), kb.ISub(t1, t0), kb.C1)
		cntF := kb.U32ToF32(cntU)
		qScOut := kb.FDiv(maxAbs, kb.FMul(cf127, cntF))
		invMax := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)

		packByte := func(vf uint32) uint32 {
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invMax)), cfNeg127, cf127)
			s := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, s, qf)
			return kb.BitAnd(kb.BitcastU32(s), cFF)
		}
		b0 := packByte(a[0])
		b1 := packByte(a[1])
		b2 := packByte(a[2])
		b3 := packByte(a[3])
		packed := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, kb.C16), kb.Shl(b3, c24)))

		dstBase := kb.IMul(qIdx, c132)
		kb.StoreU32(dstU32, kb.IAdd(dstBase, hWordOff), packed)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(dstF32, kb.IAdd(dstBase, hScOff), qScOut)
		})
	})
	return kb.EndMain()
}

// QSACoarseScorerS8Shader computes Stage-1 Coarse Block Indexer scores for 16 tiles (64 coarse queries) x 128 blocks
// using 396-TOPS S8 WMMA, then max-reduces each 4 consecutive coarse queries into 1 tile row in LDS before writing
// packed FP16 CoarseScores [NTiles, ceil(NBlocks/8)] Vec4U32 and CoarseSGMax [NTiles, ceil(NBlocks/128)] F32!
// Unconditionally pins leading SinkBlocks and trailing causal RecentBlocks to 65504.0 so Top-C always preserves them.
// Grid = (ceil(NBlocks/128), ceil(NTiles/16), 1), local_size_x = 256.
func QSACoarseScorerS8Shader() []uint32 {
	const localX = 256
	const glslSMax uint32 = 42
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapInt8)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tS8 := kb.TS8
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c33 := kb.M.ConstantU32(kb.TU32, 33)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c36 := kb.M.ConstantU32(kb.TU32, 36)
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

	// LDS: 26,880 B <= 32 KB -> W/SM = 8!
	smemK, ptrSK := kb.DeclareWorkgroupU32(128 * 34)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(64 * 34)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(192)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vNextQ0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vNextQ0, StorageFunction)
	vNextQ1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vNextQ1, StorageFunction)
	vNextQSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vNextQSc, StorageFunction)
	vGM := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vGM, StorageFunction)
	var vOutW [4]uint32
	for k := 0; k < 4; k++ {
		vOutW[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vOutW[k], StorageFunction)
	}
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
	wgTG := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1
	subN := kb.BitAnd(subID, kb.C3) // 0..3

	basePos := kb.LoadPC(4, kb.TU32)
	T := kb.LoadPC(5, kb.TU32)
	nTiles := kb.LoadPC(6, kb.TU32)
	nBlocks := kb.LoadPC(7, kb.TU32)
	sinkBlocks := kb.LoadPC(8, kb.TU32)
	recentBlocks := kb.LoadPC(9, kb.TU32)
	subQPC := kb.LoadPC(10, kb.TU32)
	isSubQ32 := kb.IEq(subQPC, kb.C32)
	tilesPerWG := kb.Select(kb.TU32, isSubQ32, kb.C32, c16)

	tileBase := kb.IMul(wgTG, tilesPerWG) // 16 tiles/WG (SubQ=16) or 32 tiles/WG (SubQ=32)
	q0 := kb.IMul(wgTG, c64)              // always 64 coarse queries/WG
	nCoarseQ := kb.Select(kb.TU32, isSubQ32, kb.Shl(nTiles, kb.C1), kb.Shl(nTiles, kb.C2))
	b0 := kb.IMul(wgB, c128)
	endTile := kb.IAdd(tileBase, tilesPerWG)
	endTileClamped := kb.Select(kb.TU32, kb.ULt(endTile, nTiles), endTile, nTiles)
	endTokRaw := kb.IMul(endTileClamped, c64)
	endTok := kb.Select(kb.TU32, kb.ULt(endTokRaw, T), endTokRaw, T)
	maxValidB := kb.Shr(kb.IAdd(basePos, endTok), kb.C2)

	kb.If(kb.LogAnd(kb.ULt(tileBase, nTiles), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.LoadPC(0, kb.TU64)
		qS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, qAddr)
		qScF32Buf := kb.U64ToBuf(kb.PtrBufF32, qAddr)
		kAddr := kb.LoadPC(1, kb.TU64)
		kS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kAddr)
		kS8ScBuf := kb.U64ToBuf(kb.PtrBufF32, kAddr)
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		sgBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

		// 1. Load K[b0..b0+127] + kSc + head h=0 coarse Q[q0..q0+63] + qSc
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

		qRow := kb.Shr(lid, kb.C2)
		qCol4 := kb.BitAnd(lid, kb.C3)
		qGlobQ := kb.IAdd(q0, qRow)
		qOkQ := kb.ULt(qGlobQ, nCoarseQ)
		qSafeQ := kb.Select(kb.TU32, qOkQ, qGlobQ, kb.C0)
		qRowBaseV4 := kb.IAdd(kb.IMul(qSafeQ, c33), qCol4)
		smQBase0 := kb.IAdd(kb.IMul(qRow, c34), kb.Shl(qCol4, kb.C2))
		smQBase1 := kb.IAdd(smQBase0, c16)

		qGlobSc := kb.IAdd(q0, lid)
		qOkSc := kb.LogAnd(kb.ULt(lid, c64), kb.ULt(qGlobSc, nCoarseQ))
		qSafeSc := kb.Select(kb.TU32, qOkSc, qGlobSc, kb.C0)
		qScRowBase := kb.IAdd(kb.IMul(qSafeSc, c132), c128)
		{
			qv0 := kb.Select(kb.TVec4U32, qOkQ, kb.LoadVec4U32(qS8V4Buf, qRowBaseV4), cV4UZero)
			qv1 := kb.Select(kb.TVec4U32, qOkQ, kb.LoadVec4U32(qS8V4Buf, kb.IAdd(qRowBaseV4, kb.C4)), cV4UZero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase0, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv0, wi))
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smQBase1, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv1, wi))
			}
			kb.If(kb.ULt(lid, c64), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c128, lid), kb.Select(kb.TF32, qOkSc, kb.LoadF32(qScF32Buf, qScRowBase), kb.CF0))
			})
		}
		kb.WorkgroupBarrier()

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var qRowOff [2]uint32
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16)), c34)
		}
		var kRowOff [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, tn*16)), c34)
		}

		// 2. Software-pipelined 4-head full-K=128 S8 WMMA loop (identical core to V4!)
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(h uint32) {
			hNext := kb.IAdd(h, kb.C1)
			hasNextH := kb.ULt(hNext, kb.C4)
			kb.If(hasNextH, func() {
				qBaseNext := kb.IAdd(qRowBaseV4, kb.Shl(hNext, kb.C3))
				kb.M.Op(OpStore, vNextQ0, kb.Select(kb.TVec4U32, qOkQ, kb.LoadVec4U32(qS8V4Buf, qBaseNext), cV4UZero))
				kb.M.Op(OpStore, vNextQ1, kb.Select(kb.TVec4U32, qOkQ, kb.LoadVec4U32(qS8V4Buf, kb.IAdd(qBaseNext, kb.C4)), cV4UZero))
				kb.If(kb.ULt(lid, c64), func() {
					kb.M.Op(OpStore, vNextQSc, kb.Select(kb.TF32, qOkSc, kb.LoadF32(qScF32Buf, kb.IAdd(qScRowBase, hNext)), kb.CF0))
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

		// 3. Stage 1 Epilogue: pack 64 coarse-query rows x 128 blocks as FP16 pairs into dead smemK[64x66]
		kb.WorkgroupBarrier()
		var kScReg [2]uint32
		var bPairArr [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, tn*16), rnLane))
			kScReg[tn] = kb.LoadSharedF32(smemSc, ptrSSc, bLoc)
			bPairArr[tn] = kb.Shr(bLoc, kb.C1)
		}
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16))
			for e := uint32(0); e < 8; e++ {
				mLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				mRowK := kb.IMul(mLoc, c66)
				for tn := uint32(0); tn < 2; tn++ {
					raw := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, raw, accSc[tm][tn][e])
					sc := kb.ExtF32(GLSLFClamp, kb.FMul(raw, kScReg[tn]), kb.CF0, cfClampHi)
					partner := kb.SubgroupShuffleXorF32(sc, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(mRowK, bPairArr[tn]), kb.PackHalf2x16(sc, partner))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		// 4. Stage 2 Epilogue: 1 pass (SubQ=16: 16 tiles x 4 rows) or 2 passes (SubQ=32: 32 tiles x 2 rows)
		//    Reduce max across consecutive coarse queries per tile, apply causal mask + sink/recent pinning, write NT!
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
		stR := kb.Shr(lid, kb.C4)    // 0..15 (tile within pass)
		stC16 := kb.BitAnd(lid, c15) // 0..15 (group of 8 blocks within 128)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shl(wgB, kb.C4), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		bGrpStart := kb.Shl(gGlob, kb.C3)
		nPasses := kb.Select(kb.TU32, isSubQ32, kb.C2, kb.C1)
		kb.ForU32DontUnroll(kb.C0, nPasses, kb.C1, func(pass uint32) {
			tileLoc := kb.IAdd(kb.Shl(pass, kb.C4), stR)
			tileGlob := kb.IAdd(tileBase, tileLoc)

			tileTokEndRaw := kb.IMul(kb.IAdd(tileGlob, kb.C1), c64)
			tileTokEnd := kb.Select(kb.TU32, kb.ULt(tileTokEndRaw, T), tileTokEndRaw, T)
			tileValidBRaw := kb.Shr(kb.IAdd(basePos, tileTokEnd), kb.C2)
			tileValidB := kb.Select(kb.TU32, kb.ULt(tileValidBRaw, nBlocks), tileValidBRaw, nBlocks)
			recentStart := kb.Select(kb.TU32, kb.UGt(tileValidB, recentBlocks), kb.ISub(tileValidB, recentBlocks), kb.C0)

			m0 := kb.Select(kb.TU32, isSubQ32, kb.Shl(tileLoc, kb.C1), kb.Shl(tileLoc, kb.C2))
			row0Base := kb.IAdd(kb.IMul(m0, c66), stCU32)
			row1Base := kb.IAdd(row0Base, c66)
			row2Base := kb.Select(kb.TU32, isSubQ32, row0Base, kb.IAdd(row1Base, c66))
			row3Base := kb.Select(kb.TU32, isSubQ32, row1Base, kb.IAdd(row2Base, c66))

			kb.M.Op(OpStore, vGM, kb.CF0)
			for wi := uint32(0); wi < 4; wi++ {
				cwi := kb.M.ConstantU32(kb.TU32, wi)
				p0 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(row0Base, cwi))
				p1 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(row1Base, cwi))
				p2 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(row2Base, cwi))
				p3 := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(row3Base, cwi))
				unpack2 := func(u uint32) (uint32, uint32) {
					v2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, u)
					return kb.Extract(kb.TF32, v2, 0), kb.Extract(kb.TF32, v2, 1)
				}
				a0, b0v := unpack2(p0)
				a1, b1v := unpack2(p1)
				a2, b2v := unpack2(p2)
				a3, b3v := unpack2(p3)
				mxLo := kb.FMax(kb.FMax(a0, a1), kb.FMax(a2, a3))
				mxHi := kb.FMax(kb.FMax(b0v, b1v), kb.FMax(b2v, b3v))

				blkLo := kb.IAdd(bGrpStart, kb.M.ConstantU32(kb.TU32, wi*2))
				blkHi := kb.IAdd(blkLo, kb.C1)
				pinVal := func(blk, raw uint32) uint32 {
					inR := kb.ULt(blk, tileValidB)
					isPin := kb.LogOr(kb.ULt(blk, sinkBlocks), kb.UGe(blk, recentStart))
					return kb.Select(kb.TF32, inR, kb.Select(kb.TF32, isPin, cfClampHi, raw), kb.CF0)
				}
				fLo := pinVal(blkLo, mxLo)
				fHi := pinVal(blkHi, mxHi)
				kb.M.Op(OpStore, vOutW[wi], kb.PackHalf2x16(fLo, fHi))
				curGM := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curGM, vGM)
				kb.M.Op(OpStore, vGM, kb.FMax(curGM, kb.FMax(fLo, fHi)))
			}

			gmVal := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, gmVal, vGM)
			sgMax := kb.FMax(gmVal, kb.SubgroupShuffleXorF32(gmVal, kb.C1))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C2))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C4))
			sgMax = kb.FMax(sgMax, kb.SubgroupShuffleXorF32(sgMax, kb.C8))

			kb.If(kb.ULt(tileGlob, nTiles), func() {
				kb.If(gOk, func() {
					var ow [4]uint32
					for wi := 0; wi < 4; wi++ {
						ow[wi] = kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, ow[wi], vOutW[wi])
					}
					v4 := kb.M.NewID()
					kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, ow[0], ow[1], ow[2], ow[3])
					kb.StoreVec4U32NT(scV4Buf, kb.IAdd(kb.IMul(tileGlob, nGroups), gGlob), v4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tileGlob, nSuperGroups), wgB), sgMax)
				})
			})
		})
	})
	return kb.EndMain()
}

// QSACoarseTopCShader selects the top CandCount (e.g. 16,384) candidate block IDs per 64-query tile
// in STRICTLY ASCENDING logical block order using a 2048-bin FP16 histogram + SuperGroupMax skipping
// + deterministic WG prefix-sum compaction (zero sorting, only 8.3 KB LDS -> W/SM=16, 0 spills!).
// Grid = (NTiles, 1, 1), local_size_x = 256.
func QSACoarseTopCShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// LDS: smemHist[2048] (8 KB) + smemCtrl[32] (128 B) + smemMaxRed[8] (32 B) = 8,352 B <= 16 KB -> W/SM=16!
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(32) // [0]=threshBkt,[1]=strictCnt,[2]=curOut,[3]=eqLimit,[4]=curEq,[8..15]=wave sums,[16..23]=wave sums2
	smemMaxRed, ptrMaxRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vFound, StorageFunction)
	vPinCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vPinCnt, StorageFunction)
	vGtMask := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vGtMask, StorageFunction)
	vGtCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vGtCnt, StorageFunction)
	vEqMask := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqMask, StorageFunction)
	vEqCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqCnt, StorageFunction)
	vSlotPos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vSlotPos, StorageFunction)
	vEqBase := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqBase, StorageFunction)
	vOutBase := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vOutBase, StorageFunction)

	ti := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	basePos := kb.LoadPC(3, kb.TU32)
	T := kb.LoadPC(4, kb.TU32)
	nTiles := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.LoadPC(6, kb.TU32)
	candCount := kb.LoadPC(7, kb.TU32)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c511 := kb.M.ConstantU32(kb.TU32, 511)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

	kb.If(kb.ULt(ti, nTiles), func() {
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		sgBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		candBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))

		tokEndRaw := kb.IMul(kb.IAdd(ti, kb.C1), c64)
		tokEnd := kb.Select(kb.TU32, kb.ULt(tokEndRaw, T), tokEndRaw, T)
		validRaw := kb.Shr(kb.IAdd(basePos, tokEnd), kb.C2)
		nValid := kb.Select(kb.TU32, kb.ULt(validRaw, nBlocks), validRaw, nBlocks)
		candBase := kb.IMul(ti, candCount)

		kb.IfElse(kb.LogNot(kb.UGt(nValid, candCount)), func() {
			kb.ForU32(lid, candCount, c256, func(i uint32) {
				v := kb.Select(kb.TU32, kb.ULt(i, nValid), i, cMaxU32)
				kb.StoreU32(candBuf, kb.IAdd(candBase, i), v)
			})
		}, func() {
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			nSuperGroups := kb.Shr(kb.IAdd(nBlocks, c127), kb.C7)
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)
			nValidSG := kb.Shr(kb.IAdd(nValid, c127), kb.C7)

			scBase := kb.IMul(ti, nGroups)
			sgBase := kb.IMul(ti, nSuperGroups)
			sgInChunk := kb.Shr(lid, kb.C4) // 0..15
			inSG := kb.BitAnd(lid, c15)     // 0..15

			// 1. Find maxScore over non-pinned (< 65000) SuperGroupMax so regular scores span full [0..510] buckets!
			//    Pinned sink/recent blocks (>= 65000) always map to dedicated bucket 511 (wave-aggregated into vPinCnt).
			//    512 bins x 4 banks = 2048 u32s in existing 8 KB smemHist -> 4x less LDS atomic bank contention!
			cfPinThresh := kb.M.ConstantF32(kb.TF32, 65000.0)
			cf510 := kb.M.ConstantF32(kb.TF32, 510.0)
			maxPart := kb.ForU32Accum(lid, nValidSG, c256, kb.CF0, func(sg, curM uint32) uint32 {
				v := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
				return kb.FMax(curM, kb.Select(kb.TF32, kb.FLt(v, cfPinThresh), v, kb.CF0))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemMaxRed, ptrMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			bktScale := kb.Select(kb.TF32, kb.FGt(maxSc, cfTiny), kb.FDiv(cf510, maxSc), kb.CF0)

			scoreToBkt := func(vF32 uint32) uint32 {
				cl := kb.ExtF32(GLSLFClamp, kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf510)
				u := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u, cl)
				return kb.Select(kb.TU32, kb.FGe(vF32, cfPinThresh), c511, u)
			}

			// Zero 4-bank histogram & ctrl
			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, c32), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, lid, kb.C0)
			})
			kb.M.Op(OpStore, vPinCnt, kb.C0)
			kb.WorkgroupBarrier()

			// 2. Pass 1: 4-bank replicated 512-bin histogram with unrolled 4-word Vec4 unpack (4x less LDS contention!)
			histBank := kb.BitAnd(lid, kb.C3)
			kb.ForU32(kb.C0, nValidSG, kb.C16, func(sgChunk uint32) {
				sg := kb.IAdd(sgChunk, sgInChunk)
				kb.If(kb.ULt(sg, nValidSG), func() {
					sgVal := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
					g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
					kb.If(kb.LogAnd(kb.FGt(sgVal, kb.CF0), kb.ULt(g, nValidGroups)), func() {
						sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
						bStart := kb.Shl(g, kb.C3)
						for wi := uint32(0); wi < 4; wi++ {
							wCur := kb.Extract(kb.TU32, sv4, wi)
							p := kb.M.NewID()
							kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
							for bp := uint32(0); bp < 2; bp++ {
								b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+bp))
								kb.If(kb.ULt(b, nValid), func() {
									bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
									kb.If(kb.UGt(bkt, kb.C0), func() {
										kb.IfElse(kb.IEq(bkt, c511), func() {
											pc := kb.M.NewID()
											kb.M.Op(OpLoad, kb.TU32, pc, vPinCnt)
											kb.M.Op(OpStore, vPinCnt, kb.IAdd(pc, kb.C1))
										}, func() {
											kb.AtomicAddSharedU32(smemHist, ptrHist, kb.BitOr(kb.Shl(bkt, kb.C2), histBank), kb.C1)
										})
									})
								})
							}
						}
					})
				})
			})
			pinLoc := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, pinLoc, vPinCnt)
			pinWave := kb.SubgroupUAdd(pinLoc)
			kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(pinWave, kb.C0)), func() {
				kb.AtomicAddSharedU32(smemHist, ptrHist, kb.Shl(c511, kb.C2), pinWave)
			})
			kb.WorkgroupBarrier()

			// Collapse 4-bank histogram[512*4] -> histogram[512] in-place
			b0Off := kb.Shl(lid, kb.C2)
			s0 := kb.IAdd(
				kb.IAdd(kb.LoadSharedU32(smemHist, ptrHist, b0Off), kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b0Off, kb.C1))),
				kb.IAdd(kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b0Off, kb.C2)), kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b0Off, kb.C3))),
			)
			b1Idx := kb.IAdd(lid, c256)
			b1Off := kb.Shl(b1Idx, kb.C2)
			s1 := kb.IAdd(
				kb.IAdd(kb.LoadSharedU32(smemHist, ptrHist, b1Off), kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b1Off, kb.C1))),
				kb.IAdd(kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b1Off, kb.C2)), kb.LoadSharedU32(smemHist, ptrHist, kb.IAdd(b1Off, kb.C3))),
			)
			kb.WorkgroupBarrier()
			kb.StoreSharedU32(smemHist, ptrHist, lid, s0)
			kb.StoreSharedU32(smemHist, ptrHist, b1Idx, s1)
			kb.WorkgroupBarrier()

			// 3. Find threshold bucket for CandCount (8-wave parallel descending prefix sum over 512 bins)
			revOff := kb.Shl(subID, kb.M.ConstantU32(kb.TU32, 6))
			wSum := kb.C0
			for j := uint32(0); j < 2; j++ {
				idx := kb.IAdd(revOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*32), lane))
				bkt := kb.ISub(c511, idx)
				wSum = kb.IAdd(wSum, kb.Select(kb.TU32, kb.UGt(bkt, kb.C0), kb.LoadSharedU32(smemHist, ptrHist, bkt), kb.C0))
			}
			wTot := kb.SubgroupUAdd(wSum)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), wTot)
			})
			kb.WorkgroupBarrier()

			prefBefore := kb.C0
			totAll := kb.C0
			for w := uint32(0); w < 8; w++ {
				cw := kb.M.ConstantU32(kb.TU32, w)
				wv := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, cw))
				prefBefore = kb.IAdd(prefBefore, kb.Select(kb.TU32, kb.ULt(cw, subID), wv, kb.C0))
				totAll = kb.IAdd(totAll, wv)
			}
			kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.LogAnd(kb.ULt(prefBefore, candCount), kb.UGe(kb.IAdd(prefBefore, wTot), candCount))), func() {
				kb.M.Op(OpStore, vAcc, prefBefore)
				kb.M.Op(OpStore, vFound, kb.C0)
				kb.ForU32DontUnroll(kb.C0, c64, kb.C1, func(k uint32) {
					fnd := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, fnd, vFound)
					kb.If(kb.IEq(fnd, kb.C0), func() {
						bkt := kb.ISub(c511, kb.IAdd(revOff, k))
						cnt := kb.Select(kb.TU32, kb.UGt(bkt, kb.C0), kb.LoadSharedU32(smemHist, ptrHist, bkt), kb.C0)
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, cur, vAcc)
						nxt := kb.IAdd(cur, cnt)
						kb.If(kb.UGe(nxt, candCount), func() {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, bkt)
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, cur)
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(candCount, cur))
							kb.M.Op(OpStore, vFound, kb.C1)
						})
						kb.M.Op(OpStore, vAcc, nxt)
					})
				})
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.If(kb.ULt(totAll, candCount), func() {
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, totAll)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(candCount, totAll))
				})
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C5, kb.C0) // nSurv
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C6, kb.C0) // survOverflow
			})
			kb.WorkgroupBarrier()

			threshBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			eqLimit := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)

			// 4a. Compact surviving SuperGroups (sgBkt >= threshBkt) into dead smemHist[0..2047]!
			//     Eliminates all non-surviving SG iterations AND all 246 inner barriers!
			kb.ForU32(lid, nValidSG, c256, func(sg uint32) {
				sgBkt := scoreToBkt(kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg)))
				kb.If(kb.UGe(sgBkt, threshBkt), func() {
					slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C5, kb.C1)
					kb.IfElse(kb.ULt(slot, c2048), func() {
						kb.StoreSharedU32(smemHist, ptrHist, slot, sg)
					}, func() {
						kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C6, kb.C1)
					})
				})
			})
			kb.WorkgroupBarrier()
			survOv := kb.INe(kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C6), kb.C0)
			nSurv := kb.Select(kb.TU32, survOv, nValidSG, kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C5))

			// 4b. ZERO-BARRIER, Wave32-Aggregated Pass 2 over ONLY nSurv surviving SuperGroups (32x fewer LDS atomics!)
			c255 := kb.M.ConstantU32(kb.TU32, 255)
			kb.ForU32(kb.C0, nSurv, kb.C16, func(sChunk uint32) {
				kb.M.Op(OpStore, vGtMask, kb.C0)
				kb.M.Op(OpStore, vGtCnt, kb.C0)
				kb.M.Op(OpStore, vEqMask, kb.C0)
				kb.M.Op(OpStore, vEqCnt, kb.C0)
				sIdx := kb.IAdd(sChunk, sgInChunk)
				sg := kb.Select(kb.TU32, kb.ULt(sIdx, nSurv), kb.Select(kb.TU32, survOv, sIdx, kb.LoadSharedU32(smemHist, ptrHist, kb.Select(kb.TU32, survOv, kb.C0, sIdx))), kb.C0)
				g := kb.IAdd(kb.Shl(sg, kb.C4), inSG)
				bStart := kb.Shl(g, kb.C3)
				kb.If(kb.LogAnd(kb.ULt(sIdx, nSurv), kb.ULt(g, nValidGroups)), func() {
					sgVal := kb.LoadF32(sgBuf, kb.IAdd(sgBase, sg))
					kb.IfElse(kb.FGt(sgVal, kb.CF0), func() {
						sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(scBase, g))
						for wi := uint32(0); wi < 4; wi++ {
							wCur := kb.Extract(kb.TU32, sv4, wi)
							p := kb.M.NewID()
							kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, wCur)
							for bp := uint32(0); bp < 2; bp++ {
								bitIdx := kb.M.ConstantU32(kb.TU32, wi*2+bp)
								b := kb.IAdd(bStart, bitIdx)
								kb.If(kb.ULt(b, nValid), func() {
									bkt := scoreToBkt(kb.Extract(kb.TF32, p, bp))
									kb.IfElse(kb.UGt(bkt, threshBkt), func() {
										c := kb.M.NewID()
										kb.M.Op(OpLoad, kb.TU32, c, vGtCnt)
										kb.M.Op(OpStore, vGtCnt, kb.IAdd(c, kb.C1))
										m := kb.M.NewID()
										kb.M.Op(OpLoad, kb.TU32, m, vGtMask)
										kb.M.Op(OpStore, vGtMask, kb.BitOr(m, kb.Shl(kb.C1, bitIdx)))
									}, func() {
										kb.If(kb.IEq(bkt, threshBkt), func() {
											c := kb.M.NewID()
											kb.M.Op(OpLoad, kb.TU32, c, vEqCnt)
											kb.M.Op(OpStore, vEqCnt, kb.IAdd(c, kb.C1))
											m := kb.M.NewID()
											kb.M.Op(OpLoad, kb.TU32, m, vEqMask)
											kb.M.Op(OpStore, vEqMask, kb.BitOr(m, kb.Shl(kb.C1, bitIdx)))
										})
									})
								})
							}
						}
					}, func() {
						kb.If(kb.IEq(threshBkt, kb.C0), func() {
							remB := kb.ISub(nValid, bStart)
							cnt := kb.Select(kb.TU32, kb.ULt(remB, kb.C8), remB, kb.C8)
							mask := kb.Select(kb.TU32, kb.ULt(cnt, kb.C8), kb.ISub(kb.Shl(kb.C1, cnt), kb.C1), c255)
							kb.M.Op(OpStore, vEqCnt, cnt)
							kb.M.Op(OpStore, vEqMask, mask)
						})
					})
				})

				// Wave32-aggregated reservation for eqCnt and gtCnt -> only 1 LDS atomic per wave (ZERO WG barriers!)
				eqCnt := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, eqCnt, vEqCnt)
				eqInW := kb.SubgroupExclusiveAddU32(eqCnt)
				eqWTot := kb.SubgroupUAdd(eqCnt)
				kb.M.Op(OpStore, vEqBase, kb.C0)
				kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(eqWTot, kb.C0)), func() {
					kb.M.Op(OpStore, vEqBase, kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C4, eqWTot))
				})
				eqBase0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, eqBase0, vEqBase)
				eqStart := kb.IAdd(kb.SubgroupShuffleU32(eqBase0, kb.C0), eqInW)
				eqAvail := kb.Select(kb.TU32, kb.ULt(eqStart, eqLimit), kb.ISub(eqLimit, eqStart), kb.C0)
				eqTake := kb.Select(kb.TU32, kb.ULt(eqCnt, eqAvail), eqCnt, eqAvail)

				gtCnt := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, gtCnt, vGtCnt)
				totLane := kb.IAdd(gtCnt, eqTake)
				totInW := kb.SubgroupExclusiveAddU32(totLane)
				totWTot := kb.SubgroupUAdd(totLane)
				kb.M.Op(OpStore, vOutBase, kb.C0)
				kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.UGt(totWTot, kb.C0)), func() {
					kb.M.Op(OpStore, vOutBase, kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, totWTot))
				})
				outBase0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, outBase0, vOutBase)
				outBase := kb.SubgroupShuffleU32(outBase0, kb.C0)
				kb.If(kb.UGt(totLane, kb.C0), func() {
					kb.M.Op(OpStore, vSlotPos, kb.IAdd(outBase, totInW))
					gtMask := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, gtMask, vGtMask)
					kb.If(kb.UGt(gtCnt, kb.C0), func() {
						for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
							bitM := kb.M.ConstantU32(kb.TU32, 1<<bitIdx)
							kb.If(kb.INe(kb.BitAnd(gtMask, bitM), kb.C0), func() {
								sp := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, sp, vSlotPos)
								kb.If(kb.ULt(sp, candCount), func() {
									kb.StoreU32(candBuf, kb.IAdd(candBase, sp), kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, bitIdx)))
								})
								kb.M.Op(OpStore, vSlotPos, kb.IAdd(sp, kb.C1))
							})
						}
					})
					kb.If(kb.UGt(eqTake, kb.C0), func() {
						eqMask := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, eqMask, vEqMask)
						kb.M.Op(OpStore, vEqBase, kb.C0) // local taken counter
						for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
							bitM := kb.M.ConstantU32(kb.TU32, 1<<bitIdx)
							kb.If(kb.INe(kb.BitAnd(eqMask, bitM), kb.C0), func() {
								tk := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, tk, vEqBase)
								kb.If(kb.ULt(tk, eqTake), func() {
									sp := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, sp, vSlotPos)
									kb.If(kb.ULt(sp, candCount), func() {
										kb.StoreU32(candBuf, kb.IAdd(candBase, sp), kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, bitIdx)))
									})
									kb.M.Op(OpStore, vSlotPos, kb.IAdd(sp, kb.C1))
									kb.M.Op(OpStore, vEqBase, kb.IAdd(tk, kb.C1))
								})
							})
						}
					})
				})
			})
		})
	})
	return kb.EndMain()
}

// QSABlockScorerS8IndirectV4Shader computes Stage-2 Fine exact S8 WMMA scores ONLY for the CandCount
// candidate blocks selected per 64-query tile in CandBlocks[TileBase + wgT, 0..CandCount-1]!
// Identical 396-TOPS 64x128 full-K=128 WMMA core to V4 (27.4 KB LDS <= 32 KB -> W/SM=8, Spill=0),
// cutting 960K fine scoring & Scores/GroupMax output traffic by ~15.3x (250,368 -> 16,384 blocks)!
// PushConst: QSAScorerPushConst (CandBlocksAddr, CandCount, TileBase required).
// Grid = (ceil(CandCount/128), ceil(T/64), 1), local_size_x = 256.
func QSABlockScorerS8IndirectV4Shader() []uint32 {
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
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c66 := kb.M.ConstantU32(kb.TU32, 66)
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c132 := kb.M.ConstantU32(kb.TU32, 132)
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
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

	// LDS: smemK[128x34] (17,408 B) + smemQ[64x34] (8,704 B) + smemSc[192] (768 B) + smemCand[128] (512 B) = 27,392 B <= 32 KB -> W/SM=8!
	smemK, ptrSK := kb.DeclareWorkgroupU32(128 * 34)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(64 * 34)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(192)
	smemCand, ptrSCand := kb.DeclareWorkgroupU32(128)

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

	wgC := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1
	subN := kb.BitAnd(subID, kb.C3) // 0..3

	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)
	candCount := kb.LoadPC(19, kb.TU32)
	tileBase := kb.LoadPC(20, kb.TU32)

	t0 := kb.IMul(wgT, c64)
	c0 := kb.IMul(wgC, c128)

	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(c0, candCount)), func() {
		qAddr := kb.LoadPC(0, kb.TU64)
		qS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, qAddr)
		qScF32Buf := kb.U64ToBuf(kb.PtrBufF32, qAddr)
		kAddr := kb.LoadPC(1, kb.TU64)
		kS8V4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kAddr)
		kS8ScBuf := kb.U64ToBuf(kb.PtrBufF32, kAddr)
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		gmV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(3, kb.TU64))
		sgBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(17, kb.TU64))
		candBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(18, kb.TU64))

		cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

		// 0. Load 128 candidate block IDs for this 64-query tile into smemCand[0..127]
		tileIdx := kb.IAdd(tileBase, wgT)
		candRowBase := kb.IMul(tileIdx, candCount)
		kb.If(kb.ULt(lid, c128), func() {
			cGlob := kb.IAdd(c0, lid)
			cOk := kb.ULt(cGlob, candCount)
			cSafe := kb.Select(kb.TU32, cOk, cGlob, kb.C0)
			bReal := kb.Select(kb.TU32, cOk, kb.LoadU32(candBuf, kb.IAdd(candRowBase, cSafe)), cMaxU32)
			kb.StoreSharedU32(smemCand, ptrSCand, lid, bReal)
		})
		kb.WorkgroupBarrier()

		// 1. Indirect-load K[smemCand[0..127]] + kSc + head h=0 Q[t0..t0+63] + qSc
		kRow0 := kb.Shr(lid, kb.C3)
		kColV4 := kb.BitAnd(lid, kb.C7)
		kColU32 := kb.Shl(kColV4, kb.C2)
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			rLoc := kb.IAdd(kRow0, kb.M.ConstantU32(kb.TU32, rStep))
			bGlob := kb.LoadSharedU32(smemCand, ptrSCand, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			kv := kb.Select(kb.TVec4U32, bOk, kb.LoadVec4U32(kS8V4Buf, kb.IAdd(kb.IMul(bSafe, c9), kColV4)), cV4UZero)
			smBase := kb.IAdd(kb.IMul(rLoc, c34), kColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv, wi))
			}
		}
		kb.If(kb.ULt(lid, c128), func() {
			bGlob := kb.LoadSharedU32(smemCand, ptrSCand, lid)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			ksc := kb.Select(kb.TF32, bOk, kb.LoadF32(kS8ScBuf, kb.IAdd(kb.IMul(bSafe, c36), kb.C32)), kb.CF0)
			kb.StoreSharedF32(smemSc, ptrSSc, lid, ksc)
		})

		qRow := kb.Shr(lid, kb.C2)
		qCol4 := kb.BitAnd(lid, kb.C3)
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

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var qRowOff [2]uint32
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16)), c34)
		}
		var kRowOff [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, tn*16)), c34)
		}

		// 2. Software-pipelined 4-head full-K=128 S8 WMMA loop (100% dense!)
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

		// 3. Stage 1 Epilogue: exact causal mask using real block ID smemCand[bLoc]!
		kb.WorkgroupBarrier()
		var kScReg [2]uint32
		var bGlobArr [2]uint32
		var bOkArr [2]uint32
		var bPairArr [2]uint32
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, tn*16), rnLane))
			kScReg[tn] = kb.LoadSharedF32(smemSc, ptrSSc, bLoc)
			bGlobArr[tn] = kb.LoadSharedU32(smemCand, ptrSCand, bLoc)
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

		// Stage 2 Epilogue: write Scores, FP16 GroupMax, and F32 SuperGroupMax indexed by candidate coordinate [0..CandCount-1]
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
					kb.StoreVec4U32NT(gmV4Buf, kb.IAdd(kb.IMul(tGlob, nGMV4Stride), kb.IAdd(wgCGMV4, gmHalfIdx)), gmV4)
				})
				kb.If(kb.IEq(stC16, kb.C0), func() {
					kb.StoreF32NT(sgBuf, kb.IAdd(kb.IMul(tGlob, nSuperGroups), wgC), sgMax)
				})
			})
		})
	})
	return kb.EndMain()
}
