package spirv

import "math"

// GDNChunkStateShader executes Stage 2 (minimal sequential state recurrence!) of Chunkwise Parallel WY GDN across 192 WGs!
// Phase 10.6d upgrade:
//   - Grid = (48 heads, 4 V-blocks of 32 cols = 192 WGs = 64 CUs x 3 WGs/CU -> ONE zero-tail wave!), local_size_x = 128.
//   - 18.7 KB LDS (array<u32> packed FP16, ZERO smemC via direct RDNA4 OpCompositeExtract!) -> 2x fewer LDS writes!
// Uses GDNChunkPushConst.
func GDNChunkStateShader() []uint32 {
	return gdnChunkState(false)
}

// GDNChunkStateF16Shader is the compile-time FP16-QKVOut specialized Stage 2 kernel (zero F32 branch bloat, pipelined W/K loads, 1x Exp!).
func GDNChunkStateF16Shader() []uint32 {
	return gdnChunkState(true)
}

func gdnChunkState(forceF16QKV bool) []uint32 {
	const localX = 128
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
	c18 := kb.M.ConstantU32(kb.TU32, 18) // 32 FP16 cols = 16 u32s -> stride 18 u32s (bank-conflict free!)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS Budget = 18,688 B (< 21.8 KB -> 3 WGs/CU -> ALL 192 WGs execute in ONE wave, ZERO smemC!):
	//   smemS  (128*18 u32 = 9,216 B): S_c[128, 32] fp16
	//   smemWK (64*18 u32  = 4,608 B): W_c[64, 32] or K_dec[64, 32] fp16
	//   smemU  (64*18 u32  = 4,608 B): U_tilde / U_c[64, 32] fp16
	//   smemG  (128 f32    =   512 B: [0..63] cumG, [64..127] kDec -> zero WAR race on smemG[63]!)
	smemS, ptrSS := kb.DeclareWorkgroupU32(128 * 18)
	smemWK, ptrSWK := kb.DeclareWorkgroupU32(64 * 18)
	smemU, ptrSU := kb.DeclareWorkgroupU32(64 * 18)
	smemG, ptrSG := kb.DeclareWorkgroupF32(128)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var regS [4][8]uint32
	for ks := 0; ks < 4; ks++ {
		for e := 0; e < 8; e++ {
			regS[ks][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, regS[ks][e], StorageFunction)
		}
	}

	h := kb.WGIdX()    // 0..47
	vBlk := kb.WGIdY() // 0..3 (32 V-cols each!)
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..3
	subK := kb.Shr(subID, kb.C1)    // 0 or 1
	subN := kb.BitAnd(subID, kb.C1) // 0 or 1

	qkvAddr := kb.LoadPC(0, kb.TU64)
	qkvV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qkvAddr)
	qkvV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, qkvAddr)
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(5, kb.TU64))
	uV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	stateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	sHistV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(8, kb.TU64))
	T := kb.LoadPC(11, kb.TU32)
	nChunks := kb.LoadPC(12, kb.TU32)
	qkvIsF16 := kb.INe(kb.BitAnd(kb.LoadPC(13, kb.TU32), kb.C2), kb.C0)

	gIdx := kb.BitAnd(h, kb.M.ConstantU32(kb.TU32, 15))
	vCol0 := kb.Shl(vBlk, kb.C5)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1280 := kb.M.ConstantU32(kb.TU32, 1280)
	c2560 := kb.M.ConstantU32(kb.TU32, 2560)
	c16384 := kb.M.ConstantU32(kb.TU32, 16384)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)
	clampF16 := func(v uint32) uint32 {
		return kb.ExtF32(GLSLFClamp, v, cfClampLo, cfClampHi)
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 extract layout: 0 or 8!
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	// Load initial F32 state S[h] ONCE into regS[4][8] in RDNA4 extract layout!
	sBase := kb.IMul(h, c16384)
	sColLoc := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)
	sColPair := kb.Shr(sColLoc, kb.C1) // 0..15 u32s
	sColGlob := kb.IAdd(vCol0, sColLoc)
	for ks := uint32(0); ks < 4; ks++ {
		kBase := kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
		for e := uint32(0); e < 8; e++ {
			ki := kb.IAdd(kBase, kb.M.ConstantU32(kb.TU32, e))
			sv := kb.LoadF32(stateBuf, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), sColGlob)))
			kb.M.Op(OpStore, regS[ks][e], sv)
		}
	}

	uRow0 := kb.Shr(lid, kb.C2)     // 0..31
	uColV4 := kb.BitAnd(lid, kb.C3) // 0..3
	uColU32 := kb.Shl(uColV4, kb.C2)
	kRow0 := kb.Shr(lid, kb.C3)     // 0..15
	kColV4 := kb.BitAnd(lid, kb.C7) // 0..7
	kColU32 := kb.Shl(kColV4, kb.C1)
	vBlkV4Off := kb.Shl(vBlk, kb.C2)
	kHeadV4Off := kb.IAdd(c512, kb.Shl(gIdx, kb.C5))
	kHeadF16Off := kb.IAdd(c256, kb.Shl(gIdx, kb.C4))
	mRowBase := kb.Shl(subID, kb.C4)

	kb.ForU32(kb.C0, nChunks, kb.C1, func(c uint32) {
		t0 := kb.Shl(c, kb.C6)
		hcIdx := kb.IAdd(kb.IMul(c, c48), h)
		chunkV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 10))
		sHistV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 11))

		// 1. Stage S_c -> packed FP16 smemS[128 x 18 u32] + load G[0..63] + load U_tilde[64, 32]!
		for ks := uint32(0); ks < 4; ks++ {
			kBase := kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
			for e := uint32(0); e < 8; e++ {
				sv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, sv, regS[ks][e])
				c0 := clampF16(sv)
				c1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(c0), kb.C1))
				pk := kb.PackHalf2x16(c0, c1)
				kb.If(isEvenCol, func() {
					ki := kb.IAdd(kBase, kb.M.ConstantU32(kb.TU32, e))
					kb.StoreSharedU32(smemS, ptrSS, kb.IAdd(kb.IMul(ki, c18), sColPair), pk)
				})
			}
		}
		kb.If(kb.ULt(lid, c64), func() {
			ti := kb.IAdd(t0, lid)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.ISub(T, kb.C1))
			kb.StoreSharedF32(smemG, ptrSG, lid, kb.LoadF32(gBuf, kb.IAdd(kb.IMul(tiSafe, c48), h)))
		})
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rStep))
			utV4 := kb.LoadVec4U32(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(vBlkV4Off, uColV4))))
			smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemU, ptrSU, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, utV4, wi))
			}
		}
		kb.WorkgroupBarrier()

		// Save S_c[128, 32] FP16 to StateHistAddr via 4 coalesced 128-bit StoreVec4U32NT/thread!
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			ki := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rStep))
			smB := kb.IAdd(kb.IMul(ki, c18), uColU32)
			v4 := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
				kb.LoadSharedU32(smemS, ptrSS, smB),
				kb.LoadSharedU32(smemS, ptrSS, kb.IAdd(smB, kb.C1)),
				kb.LoadSharedU32(smemS, ptrSS, kb.IAdd(smB, kb.C2)),
				kb.LoadSharedU32(smemS, ptrSS, kb.IAdd(smB, kb.C3)),
			)
			kb.StoreVec4U32NT(sHistV4Buf, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(ki, kb.C4), kb.IAdd(vBlkV4Off, uColV4))), v4)
		}

		// 2. Software-pipelined WS[64, 32] = W_c[64, 128] @ S_c[128, 32] across 4 K-strips of 32 (W_c is shared 4x across vBlk -> keep L3 cached!)
		loadWStrip := func(ks uint32) [2]uint32 {
			kV4Off := kb.M.ConstantU32(kb.TU32, ks*4)
			var wv [2]uint32
			for rIdx := uint32(0); rIdx < 2; rIdx++ {
				ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rIdx*32))
				wv[rIdx] = kb.LoadVec4U32(wV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(kV4Off, uColV4))))
			}
			return wv
		}
		commitWStrip := func(wv [2]uint32) {
			for rIdx := uint32(0); rIdx < 2; rIdx++ {
				ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rIdx*32))
				smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemWK, ptrSWK, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, wv[rIdx], wi))
				}
			}
		}
		commitWStrip(loadWStrip(0))
		kb.WorkgroupBarrier()
		ws0 := cNullC
		ws1 := cNullC
		for ks := uint32(0); ks < 4; ks++ {
			var nextW [2]uint32
			if ks+1 < 4 {
				nextW = loadWStrip(ks + 1)
			}
			for kk := uint32(0); kk < 2; kk++ {
				pA := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSWK, pA, smemWK, kb.IAdd(kb.IMul(mRowBase, c18), kb.M.ConstantU32(kb.TU32, kk*8)))
				mA := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c18)
				sOff := (ks*32 + kk*16) * 18
				pB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSS, pB0, smemS, kb.M.ConstantU32(kb.TU32, sOff))
				pB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSS, pB1, smemS, kb.M.ConstantU32(kb.TU32, sOff+8))
				mB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB0, pB0, cRowMajor, c18)
				mB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB1, pB1, cRowMajor, c18)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, mA, mB0, ws0)
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, mA, mB1, ws1)
				ws0, ws1 = n0, n1
			}
			if ks+1 < 4 {
				kb.WorkgroupBarrier()
				commitWStrip(nextW)
				kb.WorkgroupBarrier()
			}
		}

		// Direct register-only U_c = U_tilde - WS (ZERO smemC!) + precompute kDec[0..63] into smemG[64..127] BEFORE 1 combined barrier!
		gEnd := kb.LoadSharedF32(smemG, ptrSG, kb.M.ConstantU32(kb.TU32, 63))
		decEnd := kb.Exp(gEnd)
		wsTiles := [2]uint32{ws0, ws1}
		for nt := uint32(0); nt < 2; nt++ {
			colPair := kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*8), kb.Shr(rnLane, kb.C1))
			for e := uint32(0); e < 8; e++ {
				ri := kb.IAdd(mRowBase, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				uIdx := kb.IAdd(kb.IMul(ri, c18), colPair)
				uPair := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, uPair, kb.GLSL, GLSLUnpackHalf2x16, kb.LoadSharedU32(smemU, ptrSU, uIdx))
				uOld := kb.Select(kb.TF32, isOddCol, kb.Extract(kb.TF32, uPair, 1), kb.Extract(kb.TF32, uPair, 0))
				ok := kb.ULt(kb.IAdd(t0, ri), T)
				uNew := kb.Select(kb.TF32, ok, clampF16(kb.FSub(uOld, kb.Extract(kb.TF32, wsTiles[nt], e))), kb.CF0)
				uNew1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(uNew), kb.C1))
				pk := kb.PackHalf2x16(uNew, uNew1)
				kb.If(isEvenCol, func() {
					kb.StoreSharedU32(smemU, ptrSU, uIdx, pk)
				})
			}
		}
		kb.If(kb.ULt(lid, c64), func() {
			ti := kb.IAdd(t0, lid)
			ok := kb.ULt(ti, T)
			kDec := kb.Select(kb.TF32, ok, kb.Exp(kb.FSub(gEnd, kb.LoadSharedF32(smemG, ptrSG, lid))), kb.CF0)
			kb.StoreSharedF32(smemG, ptrSG, kb.IAdd(lid, c64), kDec)
		})
		kb.WorkgroupBarrier()
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rStep))
			smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
			v4 := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
				kb.LoadSharedU32(smemU, ptrSU, smB),
				kb.LoadSharedU32(smemU, ptrSU, kb.IAdd(smB, kb.C1)),
				kb.LoadSharedU32(smemU, ptrSU, kb.IAdd(smB, kb.C2)),
				kb.LoadSharedU32(smemU, ptrSU, kb.IAdd(smB, kb.C3)),
			)
			kb.StoreVec4U32NT(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(vBlkV4Off, uColV4))), v4)
		}

		// 3. Update S_{c+1} = exp(G_end)*S_c + K_dec^T @ U_c (kDec[0..63] already ready in smemG[64..127]!)
		kRowOffU32 := kb.Shl(subK, kb.C3) // 0 or 8 u32s
		uColOffU32 := kb.Shl(subN, kb.C3) // 0 or 8 u32s
		if forceF16QKV {
			loadKF16Strip := func(ks uint32) [2]uint32 {
				kF16Off := kb.IAdd(kHeadF16Off, kb.M.ConstantU32(kb.TU32, ks*4))
				var kv [2]uint32
				for rIdx := uint32(0); rIdx < 2; rIdx++ {
					ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rIdx*32))
					ti := kb.IAdd(t0, ri)
					tiSafe := kb.Select(kb.TU32, kb.ULt(ti, T), ti, kb.C0)
					kv[rIdx] = kb.LoadVec4U32(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kF16Off, uColV4)))
				}
				return kv
			}
			commitKF16Strip := func(kv [2]uint32) {
				for rIdx := uint32(0); rIdx < 2; rIdx++ {
					ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rIdx*32))
					kDec := kb.LoadSharedF32(smemG, ptrSG, kb.IAdd(ri, c64))
					smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
					for wi := uint32(0); wi < 4; wi++ {
						p2 := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, kv[rIdx], wi))
						k0 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 0), kDec))
						k1 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 1), kDec))
						kb.StoreSharedU32(smemWK, ptrSWK, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.PackHalf2x16(k0, k1))
					}
				}
			}
			commitKF16Strip(loadKF16Strip(0))
			kb.WorkgroupBarrier()
			for ks := uint32(0); ks < 4; ks++ {
				var nextK [2]uint32
				if ks+1 < 4 {
					nextK = loadKF16Strip(ks + 1)
				}
				dS := cNullC
				for ts := uint32(0); ts < 4; ts++ {
					pKT := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSWK, pKT, smemWK, kb.IAdd(kb.M.ConstantU32(kb.TU32, ts*16*18), kRowOffU32))
					pU := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSU, pU, smemU, kb.IAdd(kb.M.ConstantU32(kb.TU32, ts*16*18), uColOffU32))
					mA := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pKT, cColMajor, c18)
					mB := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pU, cRowMajor, c18)
					nxt := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, dS)
					dS = nxt
				}
				for e := uint32(0); e < 8; e++ {
					dv := kb.Extract(kb.TF32, dS, e)
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, regS[ks][e])
					kb.M.Op(OpStore, regS[ks][e], kb.FMA(prev, decEnd, dv))
				}
				kb.WorkgroupBarrier()
				if ks+1 < 4 {
					commitKF16Strip(nextK)
					kb.WorkgroupBarrier()
				}
			}
		} else {
			for ks := uint32(0); ks < 4; ks++ {
				kV4Off := kb.IAdd(kHeadV4Off, kb.M.ConstantU32(kb.TU32, ks*8))
				kF16Off := kb.IAdd(kHeadF16Off, kb.M.ConstantU32(kb.TU32, ks*4))
				kb.IfElse(qkvIsF16, func() {
					for rStep := uint32(0); rStep < 64; rStep += 32 {
						ri := kb.IAdd(uRow0, kb.M.ConstantU32(kb.TU32, rStep))
						ti := kb.IAdd(t0, ri)
						tiSafe := kb.Select(kb.TU32, kb.ULt(ti, T), ti, kb.C0)
						kv := kb.LoadVec4U32(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kF16Off, uColV4)))
						kDec := kb.LoadSharedF32(smemG, ptrSG, kb.IAdd(ri, c64))
						smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
						for wi := uint32(0); wi < 4; wi++ {
							p2 := kb.M.NewID()
							kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, kv, wi))
							k0 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 0), kDec))
							k1 := clampF16(kb.FMul(kb.Extract(kb.TF32, p2, 1), kDec))
							kb.StoreSharedU32(smemWK, ptrSWK, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.PackHalf2x16(k0, k1))
						}
					}
				}, func() {
					for rStep := uint32(0); rStep < 64; rStep += 16 {
						ri := kb.IAdd(kRow0, kb.M.ConstantU32(kb.TU32, rStep))
						ti := kb.IAdd(t0, ri)
						tiSafe := kb.Select(kb.TU32, kb.ULt(ti, T), ti, kb.C0)
						kv := kb.LoadVec4F32(qkvV4, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kV4Off, kColV4)))
						kDec := kb.LoadSharedF32(smemG, ptrSG, kb.IAdd(ri, c64))
						k0 := clampF16(kb.FMul(kb.Extract(kb.TF32, kv, 0), kDec))
						k1 := clampF16(kb.FMul(kb.Extract(kb.TF32, kv, 1), kDec))
						k2 := clampF16(kb.FMul(kb.Extract(kb.TF32, kv, 2), kDec))
						k3 := clampF16(kb.FMul(kb.Extract(kb.TF32, kv, 3), kDec))
						smB := kb.IAdd(kb.IMul(ri, c18), kColU32)
						kb.StoreSharedU32(smemWK, ptrSWK, smB, kb.PackHalf2x16(k0, k1))
						kb.StoreSharedU32(smemWK, ptrSWK, kb.IAdd(smB, kb.C1), kb.PackHalf2x16(k2, k3))
					}
				})
				kb.WorkgroupBarrier()
				dS := cNullC
				for ts := uint32(0); ts < 4; ts++ {
					pKT := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSWK, pKT, smemWK, kb.IAdd(kb.M.ConstantU32(kb.TU32, ts*16*18), kRowOffU32))
					pU := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSU, pU, smemU, kb.IAdd(kb.M.ConstantU32(kb.TU32, ts*16*18), uColOffU32))
					mA := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pKT, cColMajor, c18)
					mB := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pU, cRowMajor, c18)
					nxt := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, dS)
					dS = nxt
				}
				for e := uint32(0); e < 8; e++ {
					dv := kb.Extract(kb.TF32, dS, e)
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, regS[ks][e])
					kb.M.Op(OpStore, regS[ks][e], kb.FMA(prev, decEnd, dv))
				}
				kb.WorkgroupBarrier()
			}
		}
	})

	// Store final F32 state S[h] ONCE back to VRAM!
	for ks := uint32(0); ks < 4; ks++ {
		kBase := kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
		for e := uint32(0); e < 8; e++ {
			ki := kb.IAdd(kBase, kb.M.ConstantU32(kb.TU32, e))
			sv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, sv, regS[ks][e])
			kb.StoreF32(stateBuf, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), sColGlob)), sv)
		}
	}
	return kb.EndMain()
}

// GDNChunkOutNormShader executes Stage 3 (100% parallel across all NChunks x 48 WGs!) AND FUSES GDNOutNorm!
// Phase 10.6d upgrade:
//   - ZERO smemC (direct RDNA4 OpCompositeExtract!) + array<u32> packed FP16 LDS (2x fewer ds_write ops!)
//   - 16-row smemB strips -> LDS = 31.2 KB < 32 KB -> 2 WGs/CU = 16 waves/CU (2x OCCUPANCY vs 42 KB old kernel!)
// Grid = (48, NChunks, 1), local_size_x = 256 (8 Wave32s). Uses GDNChunkPushConst.
func GDNChunkOutNormShader() []uint32 {
	return gdnChunkOutNorm(false)
}

// GDNChunkOutNormF16Shader is the compile-time FP16-QKVOut + F32-Z + FP16-Out specialized Stage 3 kernel
// with FULL software-pipelined K, StateHist (16 GB!), and U_c (8 GB!) prefetch overlapped with WMMAs!
func GDNChunkOutNormF16Shader() []uint32 {
	return gdnChunkOutNorm(true)
}

func gdnChunkOutNorm(forceF16Path bool) []uint32 {
	const localX = 256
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
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c66 := kb.M.ConstantU32(kb.TU32, 66) // 128 f16 = 64 u32 -> stride 66 u32s (8B aligned, bank-conflict free!)
	c34 := kb.M.ConstantU32(kb.TU32, 34) // 64 f16  = 32 u32 -> stride 34 u32s (8B aligned, bank-conflict free!)
	c18 := kb.M.ConstantU32(kb.TU32, 18) // 32 f16  = 16 u32 -> stride 18 u32s (8B aligned for ds_read_b64, bank-conflict free!)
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

	// LDS Budget = 31,488 B (< 32,768 B -> 2 WGs/CU = 16 waves/CU = 2x Occupancy!!):
	//   smemQ   (64*66 u32 = 16,896 B): Q_c[64, 128] fp16 loaded ONCE!
	//   smemM   (64*34 u32 =  8,704 B): M_intra[64, 64] fp16
	//   smemB   (1152 u32  =  4,608 B): K_strip[64, 32] (64*18) | S_strip[16, 128] (16*66) | U_strip[16, 128] (16*66)
	//   smemG (256 B) + smemRed (512 B) + smemNW (512 B) = 1,280 B
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(64 * 66)
	smemM, ptrSM := kb.DeclareWorkgroupU32(64 * 34)
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 18)
	smemG, ptrSG := kb.DeclareWorkgroupF32(64)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(64 * 2)
	smemNW, ptrSNW := kb.DeclareWorkgroupF32(128)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vZ := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vZ, StorageFunction)

	h := kb.WGIdX()
	c := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	waveR := kb.Shr(subID, kb.C1)    // 0..3 (16 rows each = ALL 64 rows!)
	waveV := kb.BitAnd(subID, kb.C1) // 0..1 (64 V-cols each = ALL 128 V-cols!)

	qkvAddr := kb.LoadPC(0, kb.TU64)
	qkvV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qkvAddr)
	qkvV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, qkvAddr)
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outF16U32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	uV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	sHistV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(8, kb.TU64))
	zOutAddr := kb.LoadPC(9, kb.TU64)
	zOutBuf := kb.U64ToBuf(kb.PtrBufF32, zOutAddr)
	zF16U32Buf := kb.U64ToBuf(kb.PtrBufU32, zOutAddr)
	normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(10, kb.TU64))
	T := kb.LoadPC(11, kb.TU32)
	pad0 := kb.LoadPC(13, kb.TU32)
	outIsF16 := kb.INe(kb.BitAnd(pad0, kb.C1), kb.C0)
	qkvIsF16 := kb.INe(kb.BitAnd(pad0, kb.C2), kb.C0)
	zIsF16 := kb.INe(kb.BitAnd(pad0, kb.C4), kb.C0) // bit 2 ONLY (keep Z in F32 when pad0=3!)

	t0 := kb.Shl(c, kb.C6)
	gIdx := kb.BitAnd(h, kb.M.ConstantU32(kb.TU32, 15))
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1280 := kb.M.ConstantU32(kb.TU32, 1280)
	c2560 := kb.M.ConstantU32(kb.TU32, 2560)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c3072 := kb.M.ConstantU32(kb.TU32, 3072) // 6144 / 2 u32s
	cfInvSqrt128 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(128.0)))
	cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	cfNeg1000 := kb.M.ConstantF32(kb.TF32, -1000.0)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)
	clampF16 := func(v uint32) uint32 {
		return kb.ExtF32(GLSLFClamp, v, cfClampLo, cfClampHi)
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 extract layout: 0 or 8!
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	qHeadV4Off := kb.Shl(gIdx, kb.C5)
	kHeadV4Off := kb.IAdd(c512, qHeadV4Off)
	qHeadF16Off := kb.Shl(gIdx, kb.C4)
	kHeadF16Off := kb.IAdd(c256, qHeadF16Off)
	hcIdx := kb.IAdd(kb.IMul(c, c48), h)
	chunkV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 10))
	sHistV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 11))

	// 1. Load G[0..63], normW[0..127], and Q_c[64, 128] ONCE into smemQ[64 x 66 u32]!
	kb.If(kb.ULt(lid, c64), func() {
		ti := kb.IAdd(t0, lid)
		ok := kb.ULt(ti, T)
		tiSafe := kb.Select(kb.TU32, ok, ti, kb.ISub(T, kb.C1))
		kb.StoreSharedF32(smemG, ptrSG, lid, kb.LoadF32(gBuf, kb.IAdd(kb.IMul(tiSafe, c48), h)))
	})
	kb.If(kb.ULt(lid, c128), func() {
		kb.StoreSharedF32(smemNW, ptrSNW, lid, kb.LoadF32(normWBuf, lid))
	})
	suRow := kb.Shr(lid, kb.C4)   // 0..15
	suColV4 := kb.BitAnd(lid, c15) // 0..15
	suColU32 := kb.Shl(suColV4, kb.C2)
	qRow0 := kb.Shr(lid, kb.C5) // 0..7
	qColU32 := kb.Shl(lane, kb.C1)
	if forceF16Path {
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(suRow, kb.M.ConstantU32(kb.TU32, rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
			qv := kb.Select(kb.TVec4U32, ok, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(qHeadF16Off, suColV4))), cV4Zero)
			smB := kb.IAdd(kb.IMul(ri, c66), suColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv, wi))
			}
		}
	} else {
		kb.IfElse(qkvIsF16, func() {
			for rStep := uint32(0); rStep < 64; rStep += 16 {
				ri := kb.IAdd(suRow, kb.M.ConstantU32(kb.TU32, rStep))
				ti := kb.IAdd(t0, ri)
				ok := kb.ULt(ti, T)
				tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
				qv := kb.Select(kb.TVec4U32, ok, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(qHeadF16Off, suColV4))), cV4Zero)
				smB := kb.IAdd(kb.IMul(ri, c66), suColU32)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smB, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, qv, wi))
				}
			}
		}, func() {
			for rStep := uint32(0); rStep < 64; rStep += 8 {
				ri := kb.IAdd(qRow0, kb.M.ConstantU32(kb.TU32, rStep))
				ti := kb.IAdd(t0, ri)
				ok := kb.ULt(ti, T)
				tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
				qv := kb.LoadVec4F32(qkvV4, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(qHeadV4Off, lane)))
				smB := kb.IAdd(kb.IMul(ri, c66), qColU32)
				p0 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, qv, 0)), clampF16(kb.Extract(kb.TF32, qv, 1))), kb.C0)
				p1 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, qv, 2)), clampF16(kb.Extract(kb.TF32, qv, 3))), kb.C0)
				kb.StoreSharedU32(smemQ, ptrSQ, smB, p0)
				kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smB, kb.C1), p1)
			}
		})
	}
	kb.WorkgroupBarrier()

	// 2. Software-pipelined M_intra[64, 64] = tril((Q_c @ K_c^T) * exp(G_i - G_j)) in 4 K-strips of 32!
	kRow0 := kb.Shr(lid, kb.C3)
	kColV4 := kb.BitAnd(lid, kb.C7)
	kColU32 := kb.Shl(kColV4, kb.C1)
	kfRow := kb.Shr(lid, kb.C2)     // 0..63 (for FP16: 1 LoadVec4U32/thread!)
	kfColV4 := kb.BitAnd(lid, kb.C3) // 0..3
	kfColU32 := kb.Shl(kfColV4, kb.C2)
	kfSmBase := kb.IAdd(kb.IMul(kfRow, c18), kfColU32)
	kfTi := kb.IAdd(t0, kfRow)
	kfOk := kb.ULt(kfTi, T)
	kfRowBase := kb.IAdd(kb.IMul(kb.Select(kb.TU32, kfOk, kfTi, kb.C0), c1280), kb.IAdd(kHeadF16Off, kfColV4))
	qWaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c66)
	qk0 := cNullC
	qk1 := cNullC
	if forceF16Path {
		storeKV4 := func(kv uint32) {
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(kfSmBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv, wi))
			}
		}
		storeKV4(kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kfRowBase), cV4Zero))
		kb.WorkgroupBarrier()
		for kh := uint32(0); kh < 4; kh++ {
			var nextK uint32
			if kh+1 < 4 {
				nextK = kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kfRowBase, kb.M.ConstantU32(kb.TU32, (kh+1)*4))), cV4Zero)
			}
			for ks := uint32(0); ks < 2; ks++ {
				pA := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSQ, pA, smemQ, kb.IAdd(qWaveRowBase, kb.M.ConstantU32(kb.TU32, kh*16+ks*8)))
				mA := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c66)
				pB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(kb.IMul(kb.Shl(waveV, kb.C5), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				pB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(waveV, kb.C5), c16), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				mB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB0, pB0, cColMajor, c18)
				mB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB1, pB1, cColMajor, c18)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, mA, mB0, qk0)
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, mA, mB1, qk1)
				qk0, qk1 = n0, n1
			}
			kb.WorkgroupBarrier()
			if kh+1 < 4 {
				storeKV4(nextK)
				kb.WorkgroupBarrier()
			}
		}
	} else {
		for kh := uint32(0); kh < 4; kh++ {
			kV4Off := kb.IAdd(kHeadV4Off, kb.M.ConstantU32(kb.TU32, kh*8))
			kb.IfElse(qkvIsF16, func() {
				kv := kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kfRowBase, kb.M.ConstantU32(kb.TU32, kh*4))), cV4Zero)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(kfSmBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv, wi))
				}
			}, func() {
				for rStep := uint32(0); rStep < 64; rStep += 32 {
					ri := kb.IAdd(kRow0, kb.M.ConstantU32(kb.TU32, rStep))
					ti := kb.IAdd(t0, ri)
					ok := kb.ULt(ti, T)
					tiSafe := kb.Select(kb.TU32, ok, ti, kb.C0)
					kv := kb.LoadVec4F32(qkvV4, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kV4Off, kColV4)))
					smB := kb.IAdd(kb.IMul(ri, c18), kColU32)
					p0 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, kv, 0)), clampF16(kb.Extract(kb.TF32, kv, 1))), kb.C0)
					p1 := kb.Select(kb.TU32, ok, kb.PackHalf2x16(clampF16(kb.Extract(kb.TF32, kv, 2)), clampF16(kb.Extract(kb.TF32, kv, 3))), kb.C0)
					kb.StoreSharedU32(smemB, ptrSB, smB, p0)
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(smB, kb.C1), p1)
				}
			})
			kb.WorkgroupBarrier()
			for ks := uint32(0); ks < 2; ks++ {
				pA := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSQ, pA, smemQ, kb.IAdd(qWaveRowBase, kb.M.ConstantU32(kb.TU32, kh*16+ks*8)))
				mA := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c66)
				pB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(kb.IMul(kb.Shl(waveV, kb.C5), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				pB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(waveV, kb.C5), c16), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				mB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB0, pB0, cColMajor, c18)
				mB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB1, pB1, cColMajor, c18)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, mA, mB0, qk0)
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, mA, mB1, qk1)
				qk0, qk1 = n0, n1
			}
			kb.WorkgroupBarrier()
		}
	}

	// Direct register-only OpCompositeExtract -> pack FP16 into smemM[64 x 34 u32] (ZERO smemC!)
	qkTiles := [2]uint32{qk0, qk1}
	for nt := uint32(0); nt < 2; nt++ {
		j := kb.IAdd(kb.Shl(waveV, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
		gj := kb.LoadSharedF32(smemG, ptrSG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := uint32(0); e < 8; e++ {
			i := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
			gi := kb.LoadSharedF32(smemG, ptrSG, i)
			keep := kb.UGe(i, j)
			diff := kb.Select(kb.TF32, keep, kb.FSub(gi, gj), cfNeg1000)
			val := kb.Select(kb.TF32, keep, clampF16(kb.FMul(kb.Exp(diff), kb.Extract(kb.TF32, qkTiles[nt], e))), kb.CF0)
			val1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(val), kb.C1))
			pk := kb.PackHalf2x16(val, val1)
			kb.If(isEvenCol, func() {
				kb.StoreSharedU32(smemM, ptrSM, kb.IAdd(kb.IMul(i, c34), jPair), pk)
			})
		}
	}
	kb.WorkgroupBarrier()

	// 3. Software-pipelined O_inter[64, 128] = Q_c @ S_c in 8 strips (prefetches strip+1 StateHist BEFORE 4 WMMAs!)
	suSmBase := kb.IAdd(kb.IMul(suRow, c66), suColU32)
	vHalfU32 := kb.Shl(waveV, kb.C5) // 0 or 32 u32s (0 or 64 f16s)
	vHalfD := kb.Shl(waveV, kb.C6)   // 0 or 64 dims
	oi := [4]uint32{cNullC, cNullC, cNullC, cNullC}
	storeStripB := func(v4 uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(suSmBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, v4, wi))
		}
	}
	storeStripB(kb.LoadVec4U32(sHistV4Buf, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4))))
	kb.WorkgroupBarrier()
	for strip := uint32(0); strip < 8; strip++ {
		var nextS uint32
		if strip+1 < 8 {
			kRowN := kb.IAdd(kb.M.ConstantU32(kb.TU32, (strip+1)*16), suRow)
			nextS = kb.LoadVec4U32(sHistV4Buf, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(kRowN, kb.C4), suColV4)))
		}
		pA := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSQ, pA, smemQ, kb.IAdd(qWaveRowBase, kb.M.ConstantU32(kb.TU32, strip*8)))
		mA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c66)
		for nt := uint32(0); nt < 4; nt++ {
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB, smemB, kb.IAdd(vHalfU32, kb.M.ConstantU32(kb.TU32, nt*8)))
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cRowMajor, c66)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, oi[nt])
			oi[nt] = nxt
		}
		kb.WorkgroupBarrier()
		if strip+1 < 8 {
			storeStripB(nextS)
			kb.WorkgroupBarrier()
		}
	}

	// Extract exp(G[ri]) * O_inter directly from registers into oReg[4][8] (overlapped with U_c strip 0 prefetch!)
	uPref0 := kb.LoadVec4U32(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4)))
	var expG [8]uint32
	for e := uint32(0); e < 8; e++ {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
		expG[e] = kb.Exp(kb.LoadSharedF32(smemG, ptrSG, ri))
	}
	var oReg [4][8]uint32
	for nt := uint32(0); nt < 4; nt++ {
		for e := uint32(0); e < 8; e++ {
			oReg[nt][e] = kb.FMul(kb.Extract(kb.TF32, oi[nt], e), expG[e])
		}
	}

	// 4. Software-pipelined O_intra[64, 128] = M_intra @ U_c in 4 strips (prefetches strip+1 U_c BEFORE 4 WMMAs!)
	oa := [4]uint32{cNullC, cNullC, cNullC, cNullC}
	mWaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c34)
	storeStripB(uPref0)
	kb.WorkgroupBarrier()
	for strip := uint32(0); strip < 4; strip++ {
		var nextU uint32
		if strip+1 < 4 {
			uRowN := kb.IAdd(kb.M.ConstantU32(kb.TU32, (strip+1)*16), suRow)
			nextU = kb.LoadVec4U32(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(uRowN, kb.C4), suColV4)))
		}
		pA := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSM, pA, smemM, kb.IAdd(mWaveRowBase, kb.M.ConstantU32(kb.TU32, strip*8)))
		mA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c34)
		for nt := uint32(0); nt < 4; nt++ {
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB, smemB, kb.IAdd(vHalfU32, kb.M.ConstantU32(kb.TU32, nt*8)))
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cRowMajor, c66)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, oa[nt])
			oa[nt] = nxt
		}
		if strip+1 < 4 {
			kb.WorkgroupBarrier()
			storeStripB(nextU)
			kb.WorkgroupBarrier()
		}
	}

	// 5. Direct register-only O = (O_inter + O_intra)/sqrt(128) + in-wave 16-lane sqSum + FUSED RMSNorm * normW * sigmoid(Z)!
	isRowLeader := kb.IEq(rnLane, kb.C0)
	for e := uint32(0); e < 8; e++ {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
		sq4 := kb.CF0
		for nt := uint32(0); nt < 4; nt++ {
			v := kb.FMul(kb.FAdd(oReg[nt][e], kb.Extract(kb.TF32, oa[nt], e)), cfInvSqrt128)
			oReg[nt][e] = v
			sq4 = kb.FMA(v, v, sq4)
		}
		for _, off := range []uint32{8, 4, 2, 1} {
			sq4 = kb.FAdd(sq4, kb.SubgroupShuffleXorF32(sq4, kb.M.ConstantU32(kb.TU32, off)))
		}
		kb.If(isRowLeader, func() {
			kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(kb.Shl(ri, kb.C1), waveV), sq4)
		})
	}
	kb.WorkgroupBarrier()

	hOff128 := kb.Shl(h, kb.C7)
	hOff64 := kb.Shl(h, kb.C6)
	for e := uint32(0); e < 8; e++ {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
		ti := kb.IAdd(t0, ri)
		tOk := kb.ULt(ti, T)
		redBase := kb.Shl(ri, kb.C1)
		totSq := kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, redBase), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redBase, kb.C1)))
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), cfEps)))
		zRowBase := kb.IAdd(kb.IMul(kb.Select(kb.TU32, tOk, ti, kb.C0), c6144), hOff128)
		f16RowBase := kb.IAdd(kb.IMul(kb.Select(kb.TU32, tOk, ti, kb.C0), c3072), hOff64)
		for nt := uint32(0); nt < 4; nt++ {
			d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
			zIdx := kb.IAdd(zRowBase, d)
			var zf uint32
			if forceF16Path {
				zf = kb.LoadF32(zOutBuf, zIdx)
			} else {
				kb.IfElse(zIsF16, func() {
					pkZ := kb.LoadU32(zF16U32Buf, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)))
					p2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pkZ)
					kb.M.Op(OpStore, vZ, kb.Select(kb.TF32, isOddCol, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0)))
				}, func() {
					kb.M.Op(OpStore, vZ, kb.LoadF32(zOutBuf, zIdx))
				})
				zf = kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, zf, vZ)
			}
			nw := kb.LoadSharedF32(smemNW, ptrSNW, d)
			outVal := kb.FMul(kb.FMul(kb.FMul(oReg[nt][e], invRMS), nw), kb.Sigmoid(zf))
			if forceF16Path {
				outVal1 := kb.SubgroupShuffleXorF32(outVal, kb.C1)
				pk := kb.PackHalf2x16(outVal, outVal1)
				kb.If(kb.LogAnd(tOk, isEvenCol), func() {
					kb.StoreU32(outF16U32Buf, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
				})
			} else {
				kb.IfElse(outIsF16, func() {
					outVal1 := kb.SubgroupShuffleXorF32(outVal, kb.C1)
					pk := kb.PackHalf2x16(outVal, outVal1)
					kb.If(kb.LogAnd(tOk, isEvenCol), func() {
						kb.StoreU32(outF16U32Buf, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
					})
				}, func() {
					kb.If(tOk, func() {
						kb.StoreF32(zOutBuf, zIdx, outVal)
					})
				})
			}
		}
	}
	return kb.EndMain()
}

// PrefillGDNConvL2Shader fuses PrefillGDNConv (causal depthwise conv1d k=4 + SiLU) AND GDNL2Norm (32 Q/K heads)
// into ONE single dispatch processing 16 consecutive tokens per WG with a 4-VGPR sliding window!
// Phase 10.6d upgrade:
//   - 4x fewer WGs (Grid = (80, ceil(T/16), 1) = 92K WGs vs 368K!)
//   - Eliminates unconditional histBuf loads on 99.9% of WGs (only tBase == 0 touches histBuf!) -> ~3x fewer DRAM loads!
//   - 128-bit LoadVec4F32 for all 4 conv weights in 1 instruction!
// Grid = (80, ceil(T/16), 1), local_size_x = 128 (4 Wave32s = exact 128-dim head!). Uses PrefillGDNConvPushConst.
func PrefillGDNConvL2Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8) // double-buffered 2x4 waves -> eliminates 16 of 32 barriers/WG!
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vT0 := kb.M.NewID()
	vT1 := kb.M.NewID()
	vT2 := kb.M.NewID()
	vCur := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vT0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vT1, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vT2, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vCur, StorageFunction)

	wgX := kb.WGIdX() // 0..79 (0..15=Q, 16..31=K, 32..79=V!)
	tBase := kb.Shl(kb.WGIdY(), kb.C4)
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wgX, kb.C7), lid)
	chPair := kb.Shr(ch, kb.C1)
	isEvenCh := kb.IEq(kb.BitAnd(ch, kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	T := kb.LoadPC(4, kb.TU32)
	pad := kb.LoadPC(5, kb.TU32)
	inIsF16 := kb.INe(kb.BitAnd(pad, kb.C1), kb.C0)
	outIsF16 := kb.INe(kb.BitAnd(pad, kb.C2), kb.C0)

	c32 := kb.C32
	c16 := kb.C16
	c5120 := kb.M.ConstantU32(kb.TU32, 5120)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

	kb.If(kb.ULt(tBase, T), func() {
		inAddr := kb.LoadPC(0, kb.TU64)
		inBuf := kb.U64ToBuf(kb.PtrBufF32, inAddr)
		inU32Buf := kb.U64ToBuf(kb.PtrBufU32, inAddr)
		outAddr := kb.LoadPC(1, kb.TU64)
		outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))

		loadIn := func(tok, dstVar uint32) {
			kb.IfElse(inIsF16, func() {
				pk := kb.LoadU32(inU32Buf, kb.IAdd(kb.IMul(tok, c5120), chPair))
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pk)
				kb.M.Op(OpStore, dstVar, kb.Select(kb.TF32, isOddCh, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0)))
			}, func() {
				kb.M.Op(OpStore, dstVar, kb.LoadF32(inBuf, kb.IAdd(kb.IMul(tok, c10240), ch)))
			})
		}
		storeOut := func(tok, val uint32) {
			kb.IfElse(outIsF16, func() {
				v1 := kb.SubgroupShuffleXorF32(val, kb.C1)
				pk := kb.PackHalf2x16(val, v1)
				kb.If(isEvenCh, func() {
					kb.StoreU32(outU32Buf, kb.IAdd(kb.IMul(tok, c5120), chPair), pk)
				})
			}, func() {
				kb.StoreF32(outBuf, kb.IAdd(kb.IMul(tok, c10240), ch), val)
			})
		}

		// Load all 4 conv weights ONCE in ONE 128-bit LoadVec4F32!
		wv := kb.LoadVec4F32(wV4Buf, ch)
		w0 := kb.Extract(kb.TF32, wv, 0)
		w1 := kb.Extract(kb.TF32, wv, 1)
		w2 := kb.Extract(kb.TF32, wv, 2)
		w3 := kb.Extract(kb.TF32, wv, 3)

		// Load 3 initial history taps: ONLY tBase == 0 reads histBuf; 99.9% of WGs read inBuf directly!
		kb.IfElse(kb.IEq(tBase, kb.C0), func() {
			kb.M.Op(OpStore, vT0, kb.LoadF32(histBuf, ch))
			kb.M.Op(OpStore, vT1, kb.LoadF32(histBuf, kb.IAdd(c10240, ch)))
			kb.M.Op(OpStore, vT2, kb.LoadF32(histBuf, kb.IAdd(kb.M.ConstantU32(kb.TU32, 20480), ch)))
		}, func() {
			b0 := kb.ISub(tBase, kb.C3)
			loadIn(b0, vT0)
			loadIn(kb.IAdd(b0, kb.C1), vT1)
			loadIn(kb.IAdd(b0, kb.C2), vT2)
		})

		rem := kb.ISub(T, tBase)
		nTok := kb.Select(kb.TU32, kb.ULt(rem, c16), rem, c16)
		needL2 := kb.ULt(wgX, c32)

		kb.ForU32(kb.C0, nTok, kb.C1, func(dt uint32) {
			t := kb.IAdd(tBase, dt)
			t0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, t0, vT0)
			t1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, t1, vT1)
			t2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, t2, vT2)
			loadIn(t, vCur)
			t3 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, t3, vCur)
			kb.M.Op(OpStore, vT0, t1)
			kb.M.Op(OpStore, vT1, t2)
			kb.M.Op(OpStore, vT2, t3)

			acc := kb.FMul(w0, t0)
			acc = kb.FMA(w1, t1, acc)
			acc = kb.FMA(w2, t2, acc)
			acc = kb.FMA(w3, t3, acc)
			val := kb.SiLU(acc)
			kb.IfElse(needL2, func() {
				subSq := kb.SubgroupFAdd(kb.FMul(val, val))
				redOff := kb.Shl(kb.BitAnd(dt, kb.C1), kb.C2) // 0 or 4 (alternating buffer -> 1 barrier/tok instead of 2!)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, subID), subSq) })
				kb.WorkgroupBarrier()
				totSq := kb.FAdd(
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, redOff), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C1))),
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C2)), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C3))),
				)
				invL2 := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(totSq, cfEps)))
				storeOut(t, kb.FMul(val, invL2))
			}, func() {
				storeOut(t, val)
			})
		})
	})
	return kb.EndMain()
}

// PrefillGDNConvL2F16Shader is the 100% 0-ULP bit-exact compile-time FP16-in + FP16-out Conv1D (k=4) + SiLU + L2Norm kernel!
// Optimizations vs generic PrefillGDNConvL2Shader:
//   - 64 tokens/WG (Grid = (80, ceil(T/64), 1)) -> 4x fewer WGs and 4x fewer redundant 3-tap boundary reads (67/64 vs 19/16)
//   - Compile-time FP16-in/FP16-out with LoadU32NT + StoreU32NT (eliminates RFO write-allocate DRAM overhead!)
//   - Hoists needL2 (wgX < 32) OUTSIDE the 64-token loop -> 48 V-heads (60% of WGs) run ZERO barriers & ZERO L2-norm ops!
//   - Exact same SubgroupFAdd + 4-wave smemRed reduction tree -> GUARANTEED 0-ULP bit-exact with PrefillGDNConvL2Shader!
func PrefillGDNConvL2F16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8) // double-buffered 2x4 waves -> 1 barrier/tok for Q/K heads
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vT0 := kb.M.NewID()
	vT1 := kb.M.NewID()
	vT2 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vT0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vT1, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vT2, StorageFunction)

	wgX := kb.WGIdX()                  // 0..79 (0..15=Q, 16..31=K, 32..79=V!)
	tBase := kb.Shl(kb.WGIdY(), kb.C6) // 64 tokens/WG!
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wgX, kb.C7), lid)
	chPair := kb.Shr(ch, kb.C1)
	isEvenCh := kb.IEq(kb.BitAnd(ch, kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	T := kb.LoadPC(4, kb.TU32)

	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c5120 := kb.M.ConstantU32(kb.TU32, 5120)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

	kb.If(kb.ULt(tBase, T), func() {
		inU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		outU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))

		loadInF16NT := func(tok uint32) uint32 {
			pk := kb.LoadU32NT(inU32Buf, kb.IAdd(kb.IMul(tok, c5120), chPair))
			p2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pk)
			return kb.Select(kb.TF32, isOddCh, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0))
		}
		storeOutF16NT := func(tok, val uint32) {
			v1 := kb.SubgroupShuffleXorF32(val, kb.C1)
			pk := kb.PackHalf2x16(val, v1)
			kb.If(isEvenCh, func() {
				kb.StoreU32NT(outU32Buf, kb.IAdd(kb.IMul(tok, c5120), chPair), pk)
			})
		}

		// Load all 4 conv weights ONCE in ONE 128-bit LoadVec4F32!
		wv := kb.LoadVec4F32(wV4Buf, ch)
		w0 := kb.Extract(kb.TF32, wv, 0)
		w1 := kb.Extract(kb.TF32, wv, 1)
		w2 := kb.Extract(kb.TF32, wv, 2)
		w3 := kb.Extract(kb.TF32, wv, 3)

		// Load 3 initial history taps: ONLY tBase == 0 reads histBuf; all other WGs (tBase >= 64) read inU32Buf!
		kb.IfElse(kb.IEq(tBase, kb.C0), func() {
			kb.M.Op(OpStore, vT0, kb.LoadF32(histBuf, ch))
			kb.M.Op(OpStore, vT1, kb.LoadF32(histBuf, kb.IAdd(c10240, ch)))
			kb.M.Op(OpStore, vT2, kb.LoadF32(histBuf, kb.IAdd(kb.M.ConstantU32(kb.TU32, 20480), ch)))
		}, func() {
			b0 := kb.ISub(tBase, kb.C3)
			kb.M.Op(OpStore, vT0, loadInF16NT(b0))
			kb.M.Op(OpStore, vT1, loadInF16NT(kb.IAdd(b0, kb.C1)))
			kb.M.Op(OpStore, vT2, loadInF16NT(kb.IAdd(b0, kb.C2)))
		})

		rem := kb.ISub(T, tBase)
		nTok := kb.Select(kb.TU32, kb.ULt(rem, c64), rem, c64)
		needL2 := kb.ULt(wgX, c32)

		kb.IfElse(needL2, func() {
			// Q/K heads (wgX 0..31): exact SubgroupFAdd + 4-wave smemRed L2 norm!
			kb.ForU32DontUnroll(kb.C0, nTok, kb.C1, func(dt uint32) {
				t := kb.IAdd(tBase, dt)
				t0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t0, vT0)
				t1 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t1, vT1)
				t2 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t2, vT2)
				t3 := loadInF16NT(t)
				kb.M.Op(OpStore, vT0, t1)
				kb.M.Op(OpStore, vT1, t2)
				kb.M.Op(OpStore, vT2, t3)

				acc := kb.FMA(w3, t3, kb.FMA(w2, t2, kb.FMA(w1, t1, kb.FMul(w0, t0))))
				val := kb.SiLU(acc)
				subSq := kb.SubgroupFAdd(kb.FMul(val, val))
				redOff := kb.Shl(kb.BitAnd(dt, kb.C1), kb.C2)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, subID), subSq) })
				kb.WorkgroupBarrier()
				totSq := kb.FAdd(
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, redOff), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C1))),
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C2)), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redOff, kb.C3))),
				)
				invL2 := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(totSq, cfEps)))
				storeOutF16NT(t, kb.FMul(val, invL2))
			})
		}, func() {
			// V heads (wgX 32..79, 60% of WGs): ZERO barriers, ZERO L2-norm ops!
			kb.ForU32DontUnroll(kb.C0, nTok, kb.C1, func(dt uint32) {
				t := kb.IAdd(tBase, dt)
				t0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t0, vT0)
				t1 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t1, vT1)
				t2 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, t2, vT2)
				t3 := loadInF16NT(t)
				kb.M.Op(OpStore, vT0, t1)
				kb.M.Op(OpStore, vT1, t2)
				kb.M.Op(OpStore, vT2, t3)

				acc := kb.FMA(w3, t3, kb.FMA(w2, t2, kb.FMA(w1, t1, kb.FMul(w0, t0))))
				storeOutF16NT(t, kb.SiLU(acc))
			})
		})
	})
	return kb.EndMain()
}

// GDNChunkOutNormS8Shader fuses 2 adjacent V-heads (h0=2*wgX, h1=2*wgX+1 = 256 dims) of Stage 3 GDNChunkOutNormF16
// AND QuantizePerBlock256FP16ToS8 into ONE single pass!
// Eliminates all 36 QuantBlk256F16S8 dispatches (-18 ms on 16K, -36 ms on 32K) AND halves Stage 3 output DRAM writes
// (201 MB -> 100 MB per layer = -6.5 ms on 16K, -13 ms on 32K) while keeping 0-ULP bit-exact parity via FP16 rounding!
// LDS = smemH0(16384) + smemM(8704) + smemB(4608) + smemQ16(2560) + smemG(256) = 32,512 B <= 32 KB (2 WGs/CU, W/SM=8!).
// Uses GDNChunkPushConst: WAddr = OutS8 [T, 6144], BetaAddr = OutSc [T, 24] F32.
// Grid = (24, NChunks, 1), local_size_x = 256.
func GDNChunkOutNormS8Shader() []uint32 {
	const localX = 256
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
	c10 := kb.M.ConstantU32(kb.TU32, 10) // 16 f16 = 8 u32 -> stride 10 u32s (8B aligned, bank-conflict free!)
	c16 := kb.C16
	c18 := kb.M.ConstantU32(kb.TU32, 18) // 32 f16 = 16 u32 -> stride 18 u32s (8B aligned!)
	c34 := kb.M.ConstantU32(kb.TU32, 34) // 64 f16 = 32 u32 -> stride 34 u32s (8B aligned!)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c66 := kb.M.ConstantU32(kb.TU32, 66) // 128 f16 = 64 u32 -> stride 66 u32s (8B aligned!)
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

	// LDS Budget = 32,512 B (<= 32,768 B -> 2 WGs/CU = 16 waves/CU, ZERO LOW_OCC!):
	smemH0, ptrSH0 := kb.DeclareWorkgroupU32(64 * 64)   // 16,384 B: Head 0 FP16 output [64, 128]
	smemM, ptrSM := kb.DeclareWorkgroupU32(64 * 34)     //  8,704 B: Q_strip[64,32] in Step 2, M_intra[64,64] in Steps 3-4
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 18)     //  4,608 B: K_strip / S_strip / U_strip / Step 5 red[128]
	smemQ16, ptrSQ16 := kb.DeclareWorkgroupU32(64 * 10) //  2,560 B: Q_strip[64,16] in Step 3
	smemG, ptrSG := kb.DeclareWorkgroupF32(64)          //    256 B: cumG[64]

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vQK [2]uint32
	var vOI [4]uint32
	for i := 0; i < 2; i++ {
		vQK[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vQK[i], StorageFunction)
	}
	for i := 0; i < 4; i++ {
		vOI[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vOI[i], StorageFunction)
	}

	wgX := kb.WGIdX() // 0..23 (each WG computes 2 adjacent heads: 2*wgX and 2*wgX+1 = 1 exact 256-dim S8 block!)
	c := kb.WGIdY()   // chunk index 0..NChunks-1
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	waveR := kb.Shr(subID, kb.C1)   // 0..3 (16 rows each = ALL 64 rows!)
	waveV := kb.BitAnd(subID, kb.C1) // 0..1 (64 V-cols each = ALL 128 V-cols!)

	qkvAddr := kb.LoadPC(0, kb.TU64)
	qkvV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, qkvAddr)
	qkvU32 := kb.U64ToBuf(kb.PtrBufU32, qkvAddr)
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))       // BetaAddr slot -> OutSc [T, 24] F32
	outS8V4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(5, kb.TU64))    // WAddr slot -> OutS8 [T, 6144] S8 (128B coalesced!)
	uV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	sHistV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(8, kb.TU64))
	zOutBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(9, kb.TU64))
	normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(10, kb.TU64))
	T := kb.LoadPC(11, kb.TU32)

	t0 := kb.Shl(c, kb.C6)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c384 := kb.M.ConstantU32(kb.TU32, 384) // 6144 s8 / 16 bytes (uvec4)
	c1280 := kb.M.ConstantU32(kb.TU32, 1280)
	c5120 := kb.M.ConstantU32(kb.TU32, 5120) // 10240 f16 / 2 u32s
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cfInvSqrt128 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(128.0)))
	cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	cfNeg1000 := kb.M.ConstantF32(kb.TF32, -1000.0)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	clampF16 := func(v uint32) uint32 {
		return kb.ExtF32(GLSLFClamp, v, cfClampLo, cfClampHi)
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)
	isPackLeader := kb.IEq(kb.BitAnd(rnLane, kb.C3), kb.C0)
	isRowLeader := kb.IEq(rnLane, kb.C0)
	isScaleLeader := kb.LogAnd(kb.IEq(waveV, kb.C0), isRowLeader)
	vHalfU32 := kb.Shl(waveV, kb.C5) // 0 or 32 u32s
	vHalfD := kb.Shl(waveV, kb.C6)   // 0 or 64 dims

	// Each thread only ever accesses 4 fixed normW weights (shared across all 48 V-heads -> 4 VGPRs, 0 LDS!)
	var nw [4]uint32
	for nt := uint32(0); nt < 4; nt++ {
		d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
		nw[nt] = kb.LoadF32(normWBuf, d)
	}

	// Precompute thread-invariant loader indices
	kfRow := kb.Shr(lid, kb.C2)     // 0..63
	kfColV4 := kb.BitAnd(lid, kb.C3) // 0..3
	kfColU32 := kb.Shl(kfColV4, kb.C2)
	kfSmBase := kb.IAdd(kb.IMul(kfRow, c18), kfColU32)
	kfTi := kb.IAdd(t0, kfRow)
	kfOk := kb.ULt(kfTi, T)
	kfTiSafe := kb.Select(kb.TU32, kfOk, kfTi, kb.C0)
	kfTok1280 := kb.IMul(kfTiSafe, c1280)

	q16Pair := kb.Shl(kfColV4, kb.C1) // 0, 2, 4, 6 u32s
	q16SmBase := kb.IAdd(kb.IMul(kfRow, c10), q16Pair)
	q16Tok5120 := kb.IMul(kfTiSafe, c5120)

	suRow := kb.Shr(lid, kb.C4)   // 0..15
	suColV4 := kb.BitAnd(lid, c15) // 0..15
	suColU32 := kb.Shl(suColV4, kb.C2)
	suSmBase := kb.IAdd(kb.IMul(suRow, c66), suColU32)

	q18WaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c18)
	q10WaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c10)
	mWaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c34)

	storeV4To := func(arr, ptrT, base, v4 uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(arr, ptrT, kb.IAdd(base, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, v4, wi))
		}
	}

	// Process hi=0 (h0=2*wgX -> smemH0) and hi=1 (h1=2*wgX+1 -> fuse with smemH0 -> S8 + Scale) with DontUnroll (CodeB << 32 KB!)
	kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(hi uint32) {
		h := kb.IAdd(kb.Shl(wgX, kb.C1), hi)
		gIdx := kb.BitAnd(h, c15)
		qHeadF16Off := kb.Shl(gIdx, kb.C4)
		kHeadF16Off := kb.IAdd(c256, qHeadF16Off)
		qHeadU32Off := kb.Shl(gIdx, kb.C6) // gIdx * 64 u32s
		hcIdx := kb.IAdd(kb.IMul(c, c48), h)
		chunkV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 10))
		sHistV4Off := kb.Shl(hcIdx, kb.M.ConstantU32(kb.TU32, 11))

		// 1. Load G[0..63] into smemG
		kb.If(kb.ULt(lid, c64), func() {
			ti := kb.IAdd(t0, lid)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(kb.TU32, ok, ti, kb.ISub(T, kb.C1))
			kb.StoreSharedF32(smemG, ptrSG, lid, kb.LoadF32(gBuf, kb.IAdd(kb.IMul(tiSafe, c48), h)))
		})

		// 2. Software-pipelined M_intra[64, 64] = tril((Q_c @ K_c^T) * exp(G_i - G_j)) in 4 K-strips of 32 (DontUnroll -> tiny CodeB!)
		qfRowBase := kb.IAdd(kfTok1280, kb.IAdd(qHeadF16Off, kfColV4))
		kfRowBase := kb.IAdd(kfTok1280, kb.IAdd(kHeadF16Off, kfColV4))
		kb.M.Op(OpStore, vQK[0], cNullC)
		kb.M.Op(OpStore, vQK[1], cNullC)
		storeV4To(smemM, ptrSM, kfSmBase, kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, qfRowBase), cV4Zero))
		storeV4To(smemB, ptrSB, kfSmBase, kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kfRowBase), cV4Zero))
		kb.WorkgroupBarrier()
		emitQKStrip := func() {
			c0 := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, c0, vQK[0])
			c1 := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, c1, vQK[1])
			for ks := uint32(0); ks < 2; ks++ {
				pA := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSM, pA, smemM, kb.IAdd(q18WaveRowBase, kb.M.ConstantU32(kb.TU32, ks*8)))
				mA := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c18)
				pB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(kb.IMul(kb.Shl(waveV, kb.C5), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				pB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(waveV, kb.C5), c16), c18), kb.M.ConstantU32(kb.TU32, ks*8)))
				mB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB0, pB0, cColMajor, c18)
				mB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB1, pB1, cColMajor, c18)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, mA, mB0, c0)
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, mA, mB1, c1)
				c0, c1 = n0, n1
			}
			kb.M.Op(OpStore, vQK[0], c0)
			kb.M.Op(OpStore, vQK[1], c1)
		}
		kb.ForU32DontUnroll(kb.C1, kb.C4, kb.C1, func(khNext uint32) {
			off := kb.Shl(khNext, kb.C2)
			nextQ := kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kb.IAdd(qfRowBase, off)), cV4Zero)
			nextK := kb.Select(kb.TVec4U32, kfOk, kb.LoadVec4U32(qkvV4U32, kb.IAdd(kfRowBase, off)), cV4Zero)
			emitQKStrip()
			kb.WorkgroupBarrier()
			storeV4To(smemM, ptrSM, kfSmBase, nextQ)
			storeV4To(smemB, ptrSB, kfSmBase, nextK)
			kb.WorkgroupBarrier()
		})
		emitQKStrip()
		kb.WorkgroupBarrier()

		// Write M_intra[64, 64] packed FP16 into smemM (stride 34)
		qk0 := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, qk0, vQK[0])
		qk1 := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, qk1, vQK[1])
		qkTiles := [2]uint32{qk0, qk1}
		for nt := uint32(0); nt < 2; nt++ {
			j := kb.IAdd(kb.Shl(waveV, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
			gj := kb.LoadSharedF32(smemG, ptrSG, j)
			jPair := kb.Shr(j, kb.C1)
			for e := uint32(0); e < 8; e++ {
				i := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				gi := kb.LoadSharedF32(smemG, ptrSG, i)
				keep := kb.UGe(i, j)
				diff := kb.Select(kb.TF32, keep, kb.FSub(gi, gj), cfNeg1000)
				val := kb.Select(kb.TF32, keep, clampF16(kb.FMul(kb.Exp(diff), kb.Extract(kb.TF32, qkTiles[nt], e))), kb.CF0)
				val1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(val), kb.C1))
				pk := kb.PackHalf2x16(val, val1)
				kb.If(isEvenCol, func() {
					kb.StoreSharedU32(smemM, ptrSM, kb.IAdd(kb.IMul(i, c34), jPair), pk)
				})
			}
		}

		// 3. Software-pipelined O_inter[64, 128] = Q_c @ S_c in 8 strips of 16 (DontUnroll -> tiny CodeB!)
		q16RowBase := kb.IAdd(q16Tok5120, kb.IAdd(qHeadU32Off, q16Pair))
		loadQ16Dyn := func(strip uint32) (uint32, uint32) {
			off := kb.IAdd(q16RowBase, kb.Shl(strip, kb.C3))
			q0 := kb.Select(kb.TU32, kfOk, kb.LoadU32(qkvU32, off), kb.C0)
			q1 := kb.Select(kb.TU32, kfOk, kb.LoadU32(qkvU32, kb.IAdd(off, kb.C1)), kb.C0)
			return q0, q1
		}
		for nt := 0; nt < 4; nt++ {
			kb.M.Op(OpStore, vOI[nt], cNullC)
		}
		q0Init, q1Init := loadQ16Dyn(kb.C0)
		kb.StoreSharedU32(smemQ16, ptrSQ16, q16SmBase, q0Init)
		kb.StoreSharedU32(smemQ16, ptrSQ16, kb.IAdd(q16SmBase, kb.C1), q1Init)
		storeV4To(smemB, ptrSB, suSmBase, kb.LoadVec4U32NT(sHistV4Buf, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4))))
		kb.WorkgroupBarrier()
		emitOIStrip := func() {
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ16, pA, smemQ16, q10WaveRowBase)
			mA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c10)
			for nt := uint32(0); nt < 4; nt++ {
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, cur, vOI[nt])
				pB := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB, smemB, kb.IAdd(vHalfU32, kb.M.ConstantU32(kb.TU32, nt*8)))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cRowMajor, c66)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, cur)
				kb.M.Op(OpStore, vOI[nt], nxt)
			}
		}
		kb.ForU32DontUnroll(kb.C1, kb.C8, kb.C1, func(stripNext uint32) {
			kRowN := kb.IAdd(kb.Shl(stripNext, kb.C4), suRow)
			nextS := kb.LoadVec4U32NT(sHistV4Buf, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(kRowN, kb.C4), suColV4)))
			nq0, nq1 := loadQ16Dyn(stripNext)
			emitOIStrip()
			kb.WorkgroupBarrier()
			kb.StoreSharedU32(smemQ16, ptrSQ16, q16SmBase, nq0)
			kb.StoreSharedU32(smemQ16, ptrSQ16, kb.IAdd(q16SmBase, kb.C1), nq1)
			storeV4To(smemB, ptrSB, suSmBase, nextS)
			kb.WorkgroupBarrier()
		})
		emitOIStrip()
		kb.WorkgroupBarrier()

		// Extract exp(G[ri]) * O_inter into oReg[4][8] (overlapped with NT U_c strip 0 prefetch!)
		uPref0 := kb.LoadVec4U32NT(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4)))
		var expG [8]uint32
		for e := uint32(0); e < 8; e++ {
			ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
			expG[e] = kb.Exp(kb.LoadSharedF32(smemG, ptrSG, ri))
		}
		var oReg [4][8]uint32
		for nt := uint32(0); nt < 4; nt++ {
			oiVal := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, oiVal, vOI[nt])
			for e := uint32(0); e < 8; e++ {
				oReg[nt][e] = kb.FMul(kb.Extract(kb.TF32, oiVal, e), expG[e])
			}
		}

		// 4. Software-pipelined O_intra[64, 128] = M_intra @ U_c in 4 strips!
		oa := [4]uint32{cNullC, cNullC, cNullC, cNullC}
		storeV4To(smemB, ptrSB, suSmBase, uPref0)
		kb.WorkgroupBarrier()
		for strip := uint32(0); strip < 4; strip++ {
			var nextU uint32
			if strip+1 < 4 {
				uRowN := kb.IAdd(kb.M.ConstantU32(kb.TU32, (strip+1)*16), suRow)
				nextU = kb.LoadVec4U32NT(uV4Buf, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(uRowN, kb.C4), suColV4)))
			}
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSM, pA, smemM, kb.IAdd(mWaveRowBase, kb.M.ConstantU32(kb.TU32, strip*8)))
			mA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, pA, cRowMajor, c34)
			for nt := uint32(0); nt < 4; nt++ {
				pB := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, pB, smemB, kb.IAdd(vHalfU32, kb.M.ConstantU32(kb.TU32, nt*8)))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pB, cRowMajor, c66)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA, mB, oa[nt])
				oa[nt] = nxt
			}
			if strip+1 < 4 {
				kb.WorkgroupBarrier()
				storeV4To(smemB, ptrSB, suSmBase, nextU)
				kb.WorkgroupBarrier()
			}
		}
		kb.WorkgroupBarrier() // smemB is now dead -> reuse smemB[0..127] for Step 5 reductions!

		// 5. RMSNorm * normW * sigmoid(Z) -> FP16-rounded values!
		for e := uint32(0); e < 8; e++ {
			ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
			sq4 := kb.CF0
			for nt := uint32(0); nt < 4; nt++ {
				v := kb.FMul(kb.FAdd(oReg[nt][e], kb.Extract(kb.TF32, oa[nt], e)), cfInvSqrt128)
				oReg[nt][e] = v
				sq4 = kb.FMA(v, v, sq4)
			}
			for _, off := range []uint32{8, 4, 2, 1} {
				sq4 = kb.FAdd(sq4, kb.SubgroupShuffleXorF32(sq4, kb.M.ConstantU32(kb.TU32, off)))
			}
			kb.If(isRowLeader, func() {
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(kb.Shl(ri, kb.C1), waveV), kb.F32ToU32Bits(sq4))
			})
		}
		kb.WorkgroupBarrier()

		hOff128 := kb.Shl(h, kb.C7)
		for e := uint32(0); e < 8; e++ {
			ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
			ti := kb.IAdd(t0, ri)
			tOk := kb.ULt(ti, T)
			redBase := kb.Shl(ri, kb.C1)
			totSq := kb.FAdd(
				kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, redBase)),
				kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(redBase, kb.C1))),
			)
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), cfEps)))
			zRowBase := kb.IAdd(kb.IMul(kb.Select(kb.TU32, tOk, ti, kb.C0), c6144), hOff128)
			for nt := uint32(0); nt < 4; nt++ {
				d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
				zf := kb.LoadF32NT(zOutBuf, kb.IAdd(zRowBase, d))
				outVal := kb.FMul(kb.FMul(kb.FMul(oReg[nt][e], invRMS), nw[nt]), kb.Sigmoid(zf))
				// Exact FP16 round-trip for 0-ULP parity with GDNChunkOutNormF16 + QuantBlk256F16S8!
				pSelf := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, pSelf, kb.GLSL, GLSLUnpackHalf2x16, kb.PackHalf2x16(outVal, outVal))
				oReg[nt][e] = kb.Extract(kb.TF32, pSelf, 0)
			}
		}

		kb.IfElse(kb.IEq(hi, kb.C0), func() {
			// Head 0: stage FP16 output into smemH0[64 x 64 u32] for joint 256-block S8 quantization after Head 1!
			for e := uint32(0); e < 8; e++ {
				ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				riBase := kb.Shl(ri, kb.C6) // ri * 64 u32s
				for nt := uint32(0); nt < 4; nt++ {
					d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
					v0 := oReg[nt][e]
					v1 := kb.SubgroupShuffleXorF32(v0, kb.C1)
					pk := kb.PackHalf2x16(v0, v1)
					kb.If(isEvenCol, func() {
						kb.StoreSharedU32(smemH0, ptrSH0, kb.IAdd(riBase, kb.Shr(d, kb.C1)), pk)
					})
				}
			}
			kb.WorkgroupBarrier()
		}, func() {
			// Head 1: compute joint 256-dim maxAbs across smemH0 (Head 0) + oReg (Head 1), quantize & store S8 + Scale!
			kb.WorkgroupBarrier() // finish reading smemB from RMSNorm before reusing smemB for maxAbs!
			for e := uint32(0); e < 8; e++ {
				ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				riBase := kb.Shl(ri, kb.C6)
				m4 := kb.CF0
				for nt := uint32(0); nt < 4; nt++ {
					d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
					pk0 := kb.LoadSharedU32(smemH0, ptrSH0, kb.IAdd(riBase, kb.Shr(d, kb.C1)))
					p2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pk0)
					h0v := kb.Select(kb.TF32, isOddCol, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0))
					m4 = kb.FMax(m4, kb.FMax(kb.FAbs(h0v), kb.FAbs(oReg[nt][e])))
				}
				for _, off := range []uint32{8, 4, 2, 1} {
					m4 = kb.FMax(m4, kb.SubgroupShuffleXorF32(m4, kb.M.ConstantU32(kb.TU32, off)))
				}
				kb.If(isRowLeader, func() {
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(kb.Shl(ri, kb.C1), waveV), kb.F32ToU32Bits(m4))
				})
			}
			kb.WorkgroupBarrier()

			// Quantize Head 0 -> dead smemM[64 x 32 u32 = 8,192 B] (ZERO collision with smemH0!), 1 barrier,
			// then quantize Head 1 -> smemH0[64 x 32 u32] (eliminates 7 of 8 WorkgroupBarriers in Step 5!).
			var invScArr [8]uint32
			for e := uint32(0); e < 8; e++ {
				ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				ti := kb.IAdd(t0, ri)
				tOk := kb.ULt(ti, T)
				redBase := kb.Shl(ri, kb.C1)
				maxAbs := kb.FMax(
					kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, redBase)),
					kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(redBase, kb.C1))),
				)
				sc := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				invScArr[e] = invSc
				kb.If(kb.LogAnd(tOk, isScaleLeader), func() {
					kb.StoreF32NT(outScBuf, kb.IAdd(kb.IMul(ti, c24), wgX), sc)
				})
				riBase64 := kb.Shl(ri, kb.C6)
				riBase32 := kb.Shl(ri, kb.C5)
				for nt := uint32(0); nt < 4; nt++ {
					d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
					pk0 := kb.LoadSharedU32(smemH0, ptrSH0, kb.IAdd(riBase64, kb.Shr(d, kb.C1)))
					p2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pk0)
					h0v := kb.Select(kb.TF32, isOddCol, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0))
					q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(h0v, invSc), cfNeg127, cf127)), cFF)
					packH0 := kb.BitOr(
						kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
						kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), c24)),
					)
					kb.If(isPackLeader, func() {
						kb.StoreSharedU32(smemM, ptrSM, kb.IAdd(riBase32, kb.Shr(d, kb.C2)), packH0)
					})
				}
			}
			kb.WorkgroupBarrier() // smemH0 is now dead; store Head 1 packed S8 into smemH0[64 x 32 u32]!
			for e := uint32(0); e < 8; e++ {
				ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
				riBase32 := kb.Shl(ri, kb.C5)
				invSc := invScArr[e]
				for nt := uint32(0); nt < 4; nt++ {
					d := kb.IAdd(vHalfD, kb.IAdd(kb.M.ConstantU32(kb.TU32, nt*16), rnLane))
					q1 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(oReg[nt][e], invSc), cfNeg127, cf127)), cFF)
					packH1 := kb.BitOr(
						kb.BitOr(q1, kb.Shl(kb.SubgroupShuffleXorU32(q1, kb.C1), kb.C8)),
						kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q1, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q1, kb.C3), c24)),
					)
					kb.If(isPackLeader, func() {
						kb.StoreSharedU32(smemH0, ptrSH0, kb.IAdd(riBase32, kb.Shr(d, kb.C2)), packH1)
					})
				}
			}
			kb.WorkgroupBarrier()
			// 100% 128-byte coalesced non-temporal flush: suColV4 0..7 reads Head 0 (smemM), 8..15 reads Head 1 (smemH0)!
			blkV4Off := kb.IAdd(kb.Shl(wgX, kb.C4), suColV4)
			isH1Flush := kb.UGe(suColV4, kb.C8)
			locColU32 := kb.Shl(kb.BitAnd(suColV4, kb.C7), kb.C2)
			for rStep := uint32(0); rStep < 64; rStep += 16 {
				ri := kb.IAdd(suRow, kb.M.ConstantU32(kb.TU32, rStep))
				ti := kb.IAdd(t0, ri)
				kb.If(kb.ULt(ti, T), func() {
					smIdx := kb.IAdd(kb.Shl(ri, kb.C5), locColU32)
					kb.IfElse(isH1Flush, func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemH0, ptrSH0, smIdx),
							kb.LoadSharedU32(smemH0, ptrSH0, kb.IAdd(smIdx, kb.C1)),
							kb.LoadSharedU32(smemH0, ptrSH0, kb.IAdd(smIdx, kb.C2)),
							kb.LoadSharedU32(smemH0, ptrSH0, kb.IAdd(smIdx, kb.C3)),
						)
						kb.StoreVec4U32NT(outS8V4, kb.IAdd(kb.IMul(ti, c384), blkV4Off), v4)
					}, func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemM, ptrSM, smIdx),
							kb.LoadSharedU32(smemM, ptrSM, kb.IAdd(smIdx, kb.C1)),
							kb.LoadSharedU32(smemM, ptrSM, kb.IAdd(smIdx, kb.C2)),
							kb.LoadSharedU32(smemM, ptrSM, kb.IAdd(smIdx, kb.C3)),
						)
						kb.StoreVec4U32NT(outS8V4, kb.IAdd(kb.IMul(ti, c384), blkV4Off), v4)
					})
				})
			}
		})
	})
	return kb.EndMain()
}
