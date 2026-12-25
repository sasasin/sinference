package spirv

// GDNChunkPushConst is the push constant block for Chunkwise Parallel WY GDN shaders (112 bytes).
type GDNChunkPushConst struct {
	QKVAddr       uint64 // [T, 10240] f32: Q[0..2047], K[2048..4095], V[4096..10239]
	AlphaAddr     uint64 // [T, 48] f32 (Prep reads alpha, overwrites IN-PLACE with chunk cumsum G[t, h]!)
	BetaAddr      uint64 // [T, 48] f32
	DtBiasAddr    uint64 // [48] f32
	SSMAAddr      uint64 // [48] f32
	WAddr         uint64 // [48, NChunks, 64, 128] fp16 (aliased in Buf12K upper half!)
	UAddr         uint64 // [48, NChunks, 64, 128] fp16 (Prep writes U_tilde, State overwrites IN-PLACE with U!)
	StateAddr     uint64 // [48, 128, 128] f32 (in/out final recurrent state S)
	StateHistAddr uint64 // [48, NChunks, 128, 128] fp16 (aliased in Buf12K lower half: per-chunk incoming state S_c!)
	ZOutAddr      uint64 // [T, 48, 128] f32 (ws.Buf6K: OutNorm reads Z, overwrites IN-PLACE with RMSNorm(O)*normW*sigmoid(Z)!)
	NormWAddr     uint64 // [128] f32 (gl.ssmNorm)
	T             uint32
	NChunks       uint32
	Pad0          uint32
	Pad1          uint32
}

// GDNChunkPrepShader executes Stage 1 of Chunkwise Parallel WY Gated DeltaNet (C=64) across ALL (NChunks x 48) WGs in parallel!
// Optimized for RDNA4: compact < 16 KB code, 128-bit StoreVec4U32 (8 FP16s/store via PackHalf2x16!), zero scalar 16-bit global writes!
// Grid = (NChunks, 48, 1), local_size_x = 128 (4 Wave32s).
func GDNChunkPrepShader() []uint32 {
	return gdnChunkPrep(false)
}

// GDNChunkPrepF16Shader is the FP16-QKVOut variant of GDNChunkPrepShader (2x less QKVOut DRAM traffic, < 28 KB code!).
func GDNChunkPrepF16Shader() []uint32 {
	return gdnChunkPrep(true)
}

func gdnChunkPrep(qkvIsF16 bool) []uint32 {
	const localX = 256 // 8 Wave32s (4 row-tiles x 2 col-halves) -> 2 WGs/CU = 16 waves/CU (W/SM=8, 2x occupancy!)
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c66 := kb.M.ConstantU32(kb.TU32, 66) // 128 f16 = 64 u32 -> stride 66 u32s (8B aligned, bank-conflict free!)
	c34 := kb.M.ConstantU32(kb.TU32, 34) // 64 f16  = 32 u32 -> stride 34 u32s (8B aligned, bank-conflict free!)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cV4Zero := kb.M.ConstantNull(kb.TVec4U32)

	// Packed array<u32> LDS = 16,896 (KV) + 8,704 (T) + 4,096 (C for 4-wave 16x16 inv/5b) + 512 (G/Bet) = 30,208 B (< 32 KB -> 2 WGs/CU = 16 waves/CU!)
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(64 * 66)
	smemT, ptrST := kb.DeclareWorkgroupU32(64 * 34)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)
	smemG, ptrSG := kb.DeclareWorkgroupF32(64)
	smemBet, ptrSBet := kb.DeclareWorkgroupF32(64)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	sumVar := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, sumVar, StorageFunction)

	h := kb.WGIdX()
	c := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	waveR := kb.Shr(subID, kb.C1)   // 0..3 (16 rows each)
	waveC := kb.BitAnd(subID, kb.C1) // 0..1 (splits 128 cols in half!)

	qkvAddr := kb.LoadPC(0, kb.TU64)
	qkvV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qkvAddr)
	qkvV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, qkvAddr)
	c1280 := kb.M.ConstantU32(kb.TU32, 1280) // 10240 / 8 uvec4 FP16!
	c256F16 := kb.M.ConstantU32(kb.TU32, 256)
	c512F16 := kb.M.ConstantU32(kb.TU32, 512)
	_ = qkvV4
	_ = qkvV4U32
	_ = c1280
	_ = c256F16
	_ = c512F16
	alphaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	betaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	dtBiasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	ssmABuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	wU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	uU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	T := kb.LoadPC(11, kb.TU32)

	t0 := kb.Shl(c, kb.C6)
	gIdx := kb.BitAnd(h, kb.M.ConstantU32(kb.TU32, 15))
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c2560 := kb.M.ConstantU32(kb.TU32, 2560)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1024 := kb.M.ConstantU32(kb.TU32, 1024)
	cf20 := kb.M.ConstantF32(kb.TF32, 20.0)
	cfNeg1000 := kb.M.ConstantF32(kb.TF32, -1000.0)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)
	cfNeg1 := kb.M.ConstantF32(kb.TF32, -1.0)
	_ = c2560
	_ = c512
	_ = c1024

	clampF16 := func(v uint32) uint32 {
		return kb.ExtF32(GLSLFClamp, v, cfClampLo, cfClampHi)
	}

	// 1. Compute g[0..63] & beta[0..63] + PARALLEL 2-wave SubgroupInclusiveAdd cumsum G[0..63]!
	dtBias := kb.LoadF32(dtBiasBuf, h)
	ssmA := kb.LoadF32(ssmABuf, h)
	kb.If(kb.ULt(lid, c64), func() {
		ti := kb.IAdd(t0, lid)
		ok := kb.ULt(ti, T)
		tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
		abIdx := kb.IAdd(kb.IMul(tiSafe, c48), h)
		aRaw := kb.FAdd(kb.LoadF32(alphaBuf, abIdx), dtBias)
		sp := kb.Select(kb.TF32, kb.FGt(aRaw, cf20), aRaw, kb.Log(kb.FAdd(kb.CF1, kb.Exp(aRaw))))
		gv := kb.Select(kb.TF32, ok, kb.FMul(ssmA, sp), kb.CF0)
		bv := kb.Select(kb.TF32, ok, kb.Sigmoid(kb.LoadF32(betaBuf, abIdx)), kb.CF0)
		kb.StoreSharedF32(smemBet, ptrSBet, lid, bv)
		kb.StoreSharedF32(smemG, ptrSG, lid, kb.SubgroupInclusiveAddF32(gv))
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(lid, c64), func() {
		gVal := kb.LoadSharedF32(smemG, ptrSG, lid)
		w0Tot := kb.LoadSharedF32(smemG, ptrSG, kb.M.ConstantU32(kb.TU32, 31))
		gFinal := kb.Select(kb.TF32, kb.UGe(lid, kb.C32), kb.FAdd(gVal, w0Tot), gVal)
		kb.StoreSharedF32(smemG, ptrSG, lid, gFinal)
		ti := kb.IAdd(t0, lid)
		kb.If(kb.ULt(ti, T), func() {
			kb.StoreF32(alphaBuf, kb.IAdd(kb.IMul(ti, c48), h), gFinal)
		})
	})

	// 2. Load K[t0..t0+63, gIdx, 0..127] into packed array<u32> smemKV[64 x 66 u32] across ALL 256 threads!
	row8 := kb.Shr(lid, kb.C5) // 0..7 (8 rows/iter for F32)
	colU32 := kb.Shl(lane, kb.C1)
	row16 := kb.Shr(lid, kb.C4)       // 0..15 (16 rows/iter for F16 -> only 4 iters!)
	colV8 := kb.BitAnd(lid, c15)      // 0..15
	colU32_8 := kb.Shl(colV8, kb.C2)  // 0, 4, ..., 60
	if qkvIsF16 {
		kHeadF16Off := kb.IAdd(c256F16, kb.Shl(gIdx, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(row16, kb.M.ConstantU32(kb.TU32, rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
			kv := kb.Select(kb.TVec4U32, ok, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kHeadF16Off, colV8))), cV4Zero)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32_8)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv, wi))
			}
		}
	} else {
		kHeadV4Off := kb.IAdd(c512, kb.Shl(gIdx, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(row8, kb.M.ConstantU32(kb.TU32, rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
			kv := kb.LoadVec4F32(qkvV4, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kHeadV4Off, lane)))
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
			p0 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, kv, 0)), clampF16(kb.Extract(kb.TF32, kv, 1))), kb.C0)
			p1 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, kv, 2)), clampF16(kb.Extract(kb.TF32, kv, 3))), kb.C0)
			kb.StoreSharedU32(smemKV, ptrSKV, smBase, p0)
			kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 CoopMatrix extract layout: 0 or 8!
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

	storeMatCToT := func(mat, dstR, dstC uint32, neg bool) {
		colPair := kb.IAdd(kb.M.ConstantU32(kb.TU32, dstC*8), kb.Shr(rnLane, kb.C1))
		rBase := kb.IAdd(kb.M.ConstantU32(kb.TU32, dstR*16), rmBase)
		for e := uint32(0); e < 8; e++ {
			v := kb.Extract(kb.TF32, mat, e)
			if neg {
				v = kb.FMul(v, cfNeg1)
			}
			v = clampF16(v)
			v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
			pk := kb.PackHalf2x16(v, v1)
			kb.If(isEvenCol, func() {
				rr := kb.IAdd(rBase, kb.M.ConstantU32(kb.TU32, e))
				kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(rr, c34), colPair), pk)
			})
		}
	}

	// 3. Balanced 8-wave lower-triangular A = tril(K@K^T): max 2 blocks/wave (2x faster than 4-wave!)
	brOff := kb.Shl(waveR, kb.C4)
	brKVBase := kb.IMul(brOff, c66)
	kb.ForU32DontUnroll(waveC, kb.IAdd(waveR, kb.C1), kb.C2, func(bc uint32) {
		bcOff := kb.Shl(bc, kb.C4)
		bcKVBase := kb.IMul(bcOff, c66)
		acc := cNullC
		for ks := uint32(0); ks < 8; ks++ {
			ksOff := kb.M.ConstantU32(kb.TU32, ks*8)
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pA, smemKV, kb.IAdd(brKVBase, ksOff))
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pB, smemKV, kb.IAdd(bcKVBase, ksOff))
			mA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c66)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cColMajor, c66)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, acc)
			acc = nxt
		}
		j := kb.IAdd(bcOff, rnLane)
		gj := kb.LoadSharedF32(smemG, ptrSG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := uint32(0); e < 8; e++ {
			i := kb.IAdd(brOff, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
			dot := kb.Extract(kb.TF32, acc, e)
			gi := kb.LoadSharedF32(smemG, ptrSG, i)
			bi := kb.LoadSharedF32(smemBet, ptrSBet, i)
			keep := kb.UGt(i, j)
			diff := kb.Select(kb.TF32, keep, kb.FSub(gi, gj), cfNeg1000)
			val := kb.Select(kb.TF32, keep, clampF16(kb.FMul(kb.FMul(bi, kb.Exp(diff)), dot)), kb.CF0)
			val1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(val), kb.C1))
			pk := kb.PackHalf2x16(val, val1)
			kb.If(isEvenCol, func() {
				kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(i, c34), jPair), pk)
			})
		}
	})
	// Zero strictly upper 16x16 blocks of smemT across all 256 threads (8 iters!)
	zColPair := lane // 0..31
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(row8, kb.M.ConstantU32(kb.TU32, rStep))
		kb.If(kb.UGt(kb.Shr(zColPair, kb.C3), kb.Shr(ri, kb.C4)), func() {
			kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(ri, c34), zColPair), kb.C0)
		})
	}
	kb.WorkgroupBarrier()

	// 4. Invert the 4 diagonal 16x16 blocks T_bb = (I + A_bb)^{-1} in parallel on waves 0..3!
	subCBase := kb.IMul(kb.BitAnd(subID, kb.C3), c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)
	kb.If(kb.ULt(subID, kb.C4), func() {
		bOff := kb.Shl(subID, kb.C4)
		for e := uint32(0); e < 8; e++ {
			flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
			rr := kb.Shr(flat, kb.C4)
			cc := kb.BitAnd(flat, c15)
			kb.StoreSharedF32(smemC, ptrSC, kb.IAdd(subCBase, flat), kb.Select(kb.TF32, kb.IEq(rr, cc), kb.CF1, kb.CF0))
		}
		kb.If(kb.ULt(lane, c16), func() {
			j := lane
			kb.ForU32DontUnroll(kb.C1, c16, kb.C1, func(ci uint32) {
				kb.If(kb.ULt(j, ci), func() {
					kb.M.Op(OpStore, sumVar, kb.CF0)
					iGlob := kb.IAdd(bOff, ci)
					aRowBase := kb.IMul(iGlob, c34)
					kb.ForU32DontUnroll(j, ci, kb.C1, func(m uint32) {
						mGlob := kb.IAdd(bOff, m)
						pkA := kb.LoadSharedU32(smemT, ptrST, kb.IAdd(aRowBase, kb.Shr(mGlob, kb.C1)))
						p2 := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pkA)
						aVal := kb.Select(kb.TF32, kb.INe(kb.BitAnd(mGlob, kb.C1), kb.C0), kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0))
						tVal := kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, kb.IAdd(kb.Shl(m, kb.C4), j)))
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, sumVar)
						kb.M.Op(OpStore, sumVar, kb.FMA(aVal, tVal, prev))
					})
					tot := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, tot, sumVar)
					kb.StoreSharedF32(smemC, ptrSC, kb.IAdd(subCBase, kb.IAdd(kb.Shl(ci, kb.C4), j)), kb.FMul(tot, cfNeg1))
				})
			})
		})
		bColPair := kb.Shr(bOff, kb.C1)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
			rr := kb.Shr(flatPair, kb.C3)
			cp := kb.BitAnd(flatPair, kb.C7)
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := clampF16(kb.LoadSharedF32(smemC, ptrSC, cIdx))
			v1 := clampF16(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(cIdx, kb.C1)))
			kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(kb.IAdd(bOff, rr), c34), kb.IAdd(bColPair, cp)), kb.PackHalf2x16(v0, v1))
		}
	})
	kb.WorkgroupBarrier()

	loadTA := func(br, bc uint32) uint32 {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrST, p, smemT, kb.M.ConstantU32(kb.TU32, br*16*34+bc*8))
		m := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, m, p, cRowMajor, c34)
		return m
	}
	loadTB := func(br, bc uint32) uint32 {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrST, p, smemT, kb.M.ConstantU32(kb.TU32, br*16*34+bc*8))
		m := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, m, p, cRowMajor, c34)
		return m
	}

	// 5. Hierarchical 32x32 block inversion (direct OpCompositeExtract on 5a; 4-wave smemC on 5b!)
	kb.If(kb.IEq(subID, kb.C0), func() {
		r := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r, loadTA(1, 0), loadTB(0, 0), cNullC)
		storeMatCToT(r, 1, 0, false)
		kb.SubgroupBarrier()
		res := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, res, loadTA(1, 1), loadTB(1, 0), cNullC)
		storeMatCToT(res, 1, 0, true)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r, loadTA(3, 2), loadTB(2, 2), cNullC)
		storeMatCToT(r, 3, 2, false)
		kb.SubgroupBarrier()
		res := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, res, loadTA(3, 3), loadTB(3, 2), cNullC)
		storeMatCToT(res, 3, 2, true)
	})
	kb.WorkgroupBarrier()

	// 5b1: B_BL = A_BL @ T_TL on waves 0..3
	kb.If(kb.IEq(subID, kb.C0), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(2, 0), loadTB(0, 0), cNullC)
		r1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r1, loadTA(2, 1), loadTB(1, 0), r0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r1, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(2, 1), loadTB(1, 1), cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r0, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C2), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(3, 0), loadTB(0, 0), cNullC)
		r1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r1, loadTA(3, 1), loadTB(1, 0), r0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r1, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C3), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(3, 1), loadTB(1, 1), cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r0, cRowMajor, c16)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(subID, kb.C4), func() {
		blR := kb.IAdd(kb.C2, kb.Shr(subID, kb.C1))
		blC := kb.BitAnd(subID, kb.C1)
		blROff := kb.Shl(blR, kb.C4)
		blCPair := kb.Shl(blC, kb.C3)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
			rr := kb.IAdd(blROff, kb.Shr(flatPair, kb.C3))
			cp := kb.IAdd(blCPair, kb.BitAnd(flatPair, kb.C7))
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := clampF16(kb.LoadSharedF32(smemC, ptrSC, cIdx))
			v1 := clampF16(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(cIdx, kb.C1)))
			kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(rr, c34), cp), kb.PackHalf2x16(v0, v1))
		}
	})
	kb.WorkgroupBarrier()

	// 5b2: T_BL = -T_BR @ B_BL on waves 0..3
	kb.If(kb.IEq(subID, kb.C0), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(2, 2), loadTB(2, 0), cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r0, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(2, 2), loadTB(2, 1), cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r0, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C2), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(3, 2), loadTB(2, 0), cNullC)
		r1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r1, loadTA(3, 3), loadTB(3, 0), r0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r1, cRowMajor, c16)
	})
	kb.If(kb.IEq(subID, kb.C3), func() {
		r0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r0, loadTA(3, 2), loadTB(2, 1), cNullC)
		r1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, r1, loadTA(3, 3), loadTB(3, 1), r0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, r1, cRowMajor, c16)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(subID, kb.C4), func() {
		blR := kb.IAdd(kb.C2, kb.Shr(subID, kb.C1))
		blC := kb.BitAnd(subID, kb.C1)
		blROff := kb.Shl(blR, kb.C4)
		blCPair := kb.Shl(blC, kb.C3)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
			rr := kb.IAdd(blROff, kb.Shr(flatPair, kb.C3))
			cp := kb.IAdd(blCPair, kb.BitAnd(flatPair, kb.C7))
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := clampF16(kb.FMul(kb.LoadSharedF32(smemC, ptrSC, cIdx), cfNeg1))
			v1 := clampF16(kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(cIdx, kb.C1)), cfNeg1))
			kb.StoreSharedU32(smemT, ptrST, kb.IAdd(kb.IMul(rr, c34), cp), kb.PackHalf2x16(v0, v1))
		}
	})
	// Scale K in packed smemKV by beta[i]*exp(G[i]) across ALL 256 threads (8 iters, overlapped before barrier!)
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(row8, kb.M.ConstantU32(kb.TU32, rStep))
		sc := kb.FMul(kb.LoadSharedF32(smemBet, ptrSBet, ri), kb.Exp(kb.LoadSharedF32(smemG, ptrSG, ri)))
		smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
		for wi := uint32(0); wi < 2; wi++ {
			idx := kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi))
			p2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.LoadSharedU32(smemKV, ptrSKV, idx))
			k0 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 0), sc))
			k1 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 1), sc))
			kb.StoreSharedU32(smemKV, ptrSKV, idx, kb.PackHalf2x16(k0, k1))
		}
	}
	kb.WorkgroupBarrier()

	// 6. ALL 8 WAVES compute W = T @ (beta*exp(G)*K) (4 N-blocks/wave, ZERO smemC, direct OpCompositeExtract + StoreU32NT!)
	chunkU32Base := kb.Shl(kb.IAdd(kb.IMul(c, c48), h), kb.M.ConstantU32(kb.TU32, 12)) // * 4096 u32s (64*64)
	nbStart := kb.Shl(waveC, kb.C2)                                                    // 0 or 4
	colPair16 := kb.Shr(rnLane, kb.C1)                                                 // 0..7 u32s
	emitTMatMulStoreDirect := func(dstU32Buf uint32) {
		tRowOff := kb.IMul(brOff, c34)
		var mA [4]uint32
		for kbBlk := uint32(0); kbBlk < 4; kbBlk++ {
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrST, pA, smemT, kb.IAdd(tRowOff, kb.M.ConstantU32(kb.TU32, kbBlk*8)))
			mA[kbBlk] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA[kbBlk], pA, cRowMajor, c34)
		}
		for nLoc := uint32(0); nLoc < 4; nLoc++ {
			nb := kb.IAdd(nbStart, kb.M.ConstantU32(kb.TU32, nLoc))
			nb8 := kb.Shl(nb, kb.C3)
			acc := cNullC
			for kbBlk := uint32(0); kbBlk < 4; kbBlk++ {
				pB := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pB, smemKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, kbBlk*16*66), nb8))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cRowMajor, c66)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA[kbBlk], mB, acc)
				acc = nxt
			}
			dstCol := kb.IAdd(nb8, colPair16)
			for e := uint32(0); e < 8; e++ {
				v0 := clampF16(kb.Extract(kb.TF32, acc, e))
				v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v0), kb.C1))
				pk := kb.PackHalf2x16(v0, v1)
				kb.If(isEvenCol, func() {
					rr := kb.IAdd(brOff, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
					kb.StoreU32NT(dstU32Buf, kb.IAdd(chunkU32Base, kb.IAdd(kb.Shl(rr, kb.C6), dstCol)), pk)
				})
			}
		}
	}
	emitTMatMulStoreDirect(wU32Buf)
	kb.WorkgroupBarrier()

	// 7. Load beta[i] * V[t0..t0+63, h, 0..127] across ALL 256 threads -> U_tilde = T @ (beta*V)!
	if qkvIsF16 {
		vHeadF16Off := kb.IAdd(c512F16, kb.Shl(h, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(row16, kb.M.ConstantU32(kb.TU32, rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
			vv := kb.LoadVec4U32NT(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(vHeadF16Off, colV8)))
			bi := kb.Select(kb.TF32, ok, kb.LoadSharedF32(smemBet, ptrSBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32_8)
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, vv, wi))
				e0 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 0), bi))
				e1 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 1), bi))
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.PackHalf2x16(e0, e1))
			}
		}
	} else {
		vHeadV4Off := kb.IAdd(c1024, kb.Shl(h, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(row8, kb.M.ConstantU32(kb.TU32, rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
			vv := kb.LoadVec4F32NT(qkvV4, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(vHeadV4Off, lane)))
			bi := kb.Select(kb.TF32, ok, kb.LoadSharedF32(smemBet, ptrSBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
			p0 := kb.PackHalf2x16(clampF16(kb.FMul(kb.Extract(kb.TF32, vv, 0), bi)), clampF16(kb.FMul(kb.Extract(kb.TF32, vv, 1), bi)))
			p1 := kb.PackHalf2x16(clampF16(kb.FMul(kb.Extract(kb.TF32, vv, 2), bi)), clampF16(kb.FMul(kb.Extract(kb.TF32, vv, 3), bi)))
			kb.StoreSharedU32(smemKV, ptrSKV, smBase, p0)
			kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()
	emitTMatMulStoreDirect(uU32Buf)

	return kb.EndMain()
}
