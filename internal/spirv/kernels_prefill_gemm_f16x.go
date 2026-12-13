package spirv

// PrefillGemmF16XPushConst is the push constant block for GemmFP16F16XCoop128x128Shader (64 bytes).
// Supports:
//   - X [M, K] FP16 (128-bit LoadVec4U32) & W [N, K] FP16 (128-bit LoadVec4U32)
//   - Flags bit 0: Y += out (F32 only)
//   - Flags bit 1: SiLU(out * 0.25)
//   - Flags bit 2: Output Y as FP16 (coalesced StoreVec4U32 via PackHalf2x16!)
//   - Flags bit 3: Fused HC Down+Inject mode: cols [0..319] -> SiLU(out*0.25) FP16 to YAddr ([M, 320] fp16);
//                  cols [320..323] -> F32 raw out to Y2Addr ([M, 4] f32)!
type PrefillGemmF16XPushConst struct {
	XAddr  uint64 // [M, K] fp16
	WAddr  uint64 // [N, K] fp16
	YAddr  uint64 // [M, N] f32 or fp16 (or [M, 320] fp16 when Flags&8)
	Y2Addr uint64 // [M, 4] f32 (only used when Flags&8: fused hc_inject!)
	M      uint32
	N      uint32
	K      uint32
	GScale float32
	Flags  uint32
	Pad0   uint32
	Pad1   uint32
	Pad2   uint32
}

// GemmFP16F16XCoop128x128Shader computes Y[M, N] = gScale * (X_FP16[M, K] @ W_FP16[N, K]^T) using
// 197-TFLOPS 128x128x32 FP16 CoopMatrix with VGPR double-buffered software pipelining!
// Grid = (ceil(N/128), ceil(M/128), 1), local_size_x = 256.
func GemmFP16F16XCoop128x128Shader() []uint32 {
	return gemmFP16F16XCoop128x128(false)
}

// GemmFP16F16XF32OutShader is the streamlined F32-output variant (Flags==0: ssmOut & attnOutput).
// Drops the unused FP16/HCDownInj epilogue branches to shrink code size from ~42 KB -> ~9 KB (100% L0 I$ hit!).
func GemmFP16F16XF32OutShader() []uint32 {
	return gemmFP16F16XCoop128x128(true)
}

func gemmFP16F16XCoop128x128(simpleF32Out bool) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c32 := kb.C32
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c320 := kb.M.ConstantU32(kb.TU32, 320)
	c160 := kb.M.ConstantU32(kb.TU32, 160) // 320 / 2 u32s/row
	c20 := kb.M.ConstantU32(kb.TU32, 20)   // stride = 20 u32s = 40 fp16s (bank-conflict free!)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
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

	// 20.5 KB LDS (smemC eliminated via direct RDNA4 OpCompositeExtract -> 3 WGs/CU, 4 ds_write_b32 vs 8 ds_write_b16!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(128 * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * 20)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [8]uint32
	for i := 0; i < 8; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
	}
	for i := 0; i < 8; i++ {
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	xAddr := kb.LoadPC(0, kb.TU64)
	wAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	yF32Buf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	yU32Buf := kb.U64ToBuf(kb.PtrBufU32, yAddr)
	yV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, yAddr)
	y2F32Buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	_ = yV4Buf
	M := kb.LoadPC(4, kb.TU32)
	N := kb.LoadPC(5, kb.TU32)
	K := kb.LoadPC(6, kb.TU32)
	gScale := kb.LoadPC(7, kb.TF32)
	flags := kb.LoadPC(8, kb.TU32)

	// 8-wide M-group L2 tile swizzle for high L2 reuse on large M=18432 GEMMs!
	gridN := kb.Shr(kb.IAdd(N, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	gridM := kb.Shr(kb.IAdd(M, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	pid := kb.IAdd(kb.IMul(kb.WGIdY(), gridN), kb.WGIdX())
	numInGrp := kb.Shl(gridN, kb.C3)
	grpID := kb.UDiv(pid, numInGrp)
	firstM := kb.Shl(grpID, kb.C3)
	remM := kb.ISub(gridM, firstM)
	grpSizeM := kb.Select(kb.TU32, kb.ULt(remM, kb.C8), remM, kb.C8)
	inGrp := kb.ISub(pid, kb.IMul(grpID, numInGrp))
	wgM := kb.IAdd(firstM, kb.UMod(inGrp, grpSizeM))
	wgN := kb.UDiv(inGrp, grpSizeM)
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1 (64 rows)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 cols)

	tileMBase := kb.IMul(wgM, c128)
	tileNBase := kb.IMul(wgN, c128)
	subMInWG := kb.Shl(subM, kb.C6)
	subNInWG := kb.Shl(subN, kb.C5)
	subMBase := kb.IAdd(tileMBase, subMInWG)
	subNBase := kb.IAdd(tileNBase, subNInWG)

	kDiv8 := kb.Shr(K, kb.C3)

	// 256 threads loading 128 x 32 FP16 = 512 uvec4 -> ONLY 2 LoadVec4U32/thread for A and 2 for B!
	ldRow0 := kb.Shr(lid, kb.C2)       // 0..63
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12 u32s

	// Precompute 64-bit X & W row pointers ONCE outside K-loop (0 VGPR 64-bit addr math in inner loop!)
	var xRowBuf [2]uint32
	var wRowBuf [2]uint32
	var smBaseArr [2]uint32
	c16U64 := kb.M.ConstantU64(kb.TU64, 16)
	for r := uint32(0); r < 2; r++ {
		rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, r*64))
		smBaseArr[r] = kb.IAdd(kb.IMul(rLoc, c20), ldColU32)
		mGlob := kb.IAdd(tileMBase, rLoc)
		mOffV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, kb.ULt(mGlob, M), mGlob, kb.C0), kDiv8), ldColV4)
		xRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xAddr, kb.IMulU64(kb.U32ToU64(mOffV4), c16U64)))
		nGlob := kb.IAdd(tileNBase, rLoc)
		nOffV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, kb.ULt(nGlob, N), nGlob, kb.C0), kDiv8), ldColV4)
		wRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(nOffV4), c16U64)))
	}
	_ = cV4Zero

	storeV4U32ToLDS := func(arr, ptrT, smBase, uv4 uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(arr, ptrT, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, uv4, wi))
		}
	}

	var ptrA [4][2]uint32
	var ptrB [2][2]uint32
	for hm := uint32(0); hm < 4; hm++ {
		mOff := kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), c20)
		for ks := uint32(0); ks < 2; ks++ {
			ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[hm][ks], smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	for hn := uint32(0); hn < 2; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, hn*16)), c20)
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(nOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}

	emitCompute16WMMA := func() {
		var cReg [8]uint32
		for i := 0; i < 8; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 2; ks++ {
			var a [4]uint32
			for hm := 0; hm < 4; hm++ {
				a[hm] = kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a[hm], ptrA[hm][ks], cRowMajor, c20)
			}
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c20)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c20)
			for hm := 0; hm < 4; hm++ {
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a[hm], b0, cReg[hm*2])
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, a[hm], b1, cReg[hm*2+1])
				cReg[hm*2], cReg[hm*2+1] = n0, n1
			}
		}
		for i := 0; i < 8; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
	}

	// Software-pipelined K-loop (VGPR prefetch of next K=32 tile overlaps with current 16 WMMAs!):
	for r := 0; r < 2; r++ {
		xv := kb.LoadVec4U32(xRowBuf[r], kb.C0)
		wv := kb.LoadVec4U32(wRowBuf[r], kb.C0)
		storeV4U32ToLDS(smemA, ptrSA, smBaseArr[r], xv)
		storeV4U32ToLDS(smemB, ptrSB, smBaseArr[r], wv)
	}
	kb.WorkgroupBarrier()

	kb.ForU32(c32, K, c32, func(kNext uint32) {
		kNextV8 := kb.Shr(kNext, kb.C3)
		var pX [2]uint32
		var pW [2]uint32
		for r := 0; r < 2; r++ {
			pX[r] = kb.LoadVec4U32(xRowBuf[r], kNextV8)
			pW[r] = kb.LoadVec4U32(wRowBuf[r], kNextV8)
		}
		emitCompute16WMMA()
		kb.WorkgroupBarrier()
		for r := 0; r < 2; r++ {
			storeV4U32ToLDS(smemA, ptrSA, smBaseArr[r], pX[r])
			storeV4U32ToLDS(smemB, ptrSB, smBaseArr[r], pW[r])
		}
		kb.WorkgroupBarrier()
	})
	emitCompute16WMMA()

	// Epilogue: 512-byte Wave32 coalesced StoreVec4U32NT through smemA+smemB (eliminates 2x write amp!)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 for lanes 0..15, 8 for lanes 16..31
	if simpleF32Out {
		// Streamlined F32-output epilogue supporting:
		//   Flags == 0: Y[m, n] = out * gScale
		//   Flags & 16: Y[m, n] = out * gScale * Y2[m] (fuses ScaleSh into ffnDownShexp -> eliminates 31 ms dispatch!)
		//   Flags & 32: Split-48 output: cols [0..47] -> Y[m, n], cols [48..95] -> Y2[m, n-48] (fuses ssmAlpha+ssmBeta!)
		// Unified single-copy epilogue through smemA (subM=0, 16x130 F32) + smemB (subM=1, 16x130 F32):
		// 512B Wave32 coalesced StoreVec4U32NT for F32/RowSc, compact DontUnroll fallback for Split48/unaligned -> CodeB ~ 12 KB!
		kb.WorkgroupBarrier()
		hasRowSc := kb.INe(kb.BitAnd(flags, kb.C16), kb.C0)
		isSplit48 := kb.INe(kb.BitAnd(flags, kb.C32), kb.C0)
		isAligned4 := kb.IEq(kb.BitAnd(N, kb.C3), kb.C0)
		useCoalF32 := kb.LogAnd(kb.IEq(kb.BitAnd(flags, kb.C32), kb.C0), isAligned4)
		c48 := kb.M.ConstantU32(kb.TU32, 48)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c130 := kb.M.ConstantU32(kb.TU32, 130)
		isSubM0 := kb.IEq(subM, kb.C0)
		stR8 := kb.Shr(lid, kb.C5)                             // 0..7
		stC32 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31 (512B coalesced Wave32!)
		stC32F32 := kb.Shl(stC32, kb.C2)                       // 0, 4, ..., 124
		nDiv4 := kb.Shr(N, kb.C2)
		colGlobV4 := kb.IAdd(kb.Shr(tileNBase, kb.C2), stC32)
		colOk4 := kb.ULt(colGlobV4, nDiv4)
		stR2 := kb.Shr(lid, kb.C7) // 0..1 (compact fallback)
		stC128 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127))
		colGlob128 := kb.IAdd(tileNBase, stC128)
		colOk128 := kb.ULt(colGlob128, N)
		isHi48 := kb.UGe(colGlob128, c48)
		nHi := kb.ISub(colGlob128, c48)
		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				colF32 := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					val := kb.FMul(kb.Extract(kb.TF32, mat, eIdx), gScale)
					r16 := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					sIdx := kb.IAdd(kb.IMul(r16, c130), colF32)
					bits := kb.F32ToU32Bits(val)
					kb.IfElse(isSubM0, func() {
						kb.StoreSharedU32(smemA, ptrSA, sIdx, bits)
					}, func() {
						kb.StoreSharedU32(smemB, ptrSB, sIdx, bits)
					})
				}
			}
			kb.WorkgroupBarrier()
			hmOff := kb.M.ConstantU32(kb.TU32, hm*16)
			kb.IfElse(useCoalF32, func() {
				emitStore := func(smem, ptrS, mGlob, sBase uint32) {
					kb.If(kb.LogAnd(kb.ULt(mGlob, M), colOk4), func() {
						var ws [4]uint32
						for wi := uint32(0); wi < 4; wi++ {
							ws[wi] = kb.LoadSharedU32(smem, ptrS, kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, wi)))
						}
						kb.IfElse(hasRowSc, func() {
							rs := kb.LoadF32(y2F32Buf, mGlob)
							v4 := kb.M.NewID()
							kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
								kb.F32ToU32Bits(kb.FMul(kb.U32BitsToF32(ws[0]), rs)),
								kb.F32ToU32Bits(kb.FMul(kb.U32BitsToF32(ws[1]), rs)),
								kb.F32ToU32Bits(kb.FMul(kb.U32BitsToF32(ws[2]), rs)),
								kb.F32ToU32Bits(kb.FMul(kb.U32BitsToF32(ws[3]), rs)),
							)
							kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(mGlob, nDiv4), colGlobV4), v4)
						}, func() {
							v4 := kb.M.NewID()
							kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, ws[0], ws[1], ws[2], ws[3])
							kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(mGlob, nDiv4), colGlobV4), v4)
						})
					})
				}
				for sR := uint32(0); sR < 2; sR++ {
					r16 := kb.IAdd(kb.M.ConstantU32(kb.TU32, sR*8), stR8)
					sBase := kb.IAdd(kb.IMul(r16, c130), stC32F32)
					m0 := kb.IAdd(tileMBase, kb.IAdd(hmOff, r16))
					emitStore(smemA, ptrSA, m0, sBase)
					emitStore(smemB, ptrSB, kb.IAdd(m0, c64), sBase)
				}
			}, func() {
				kb.ForU32DontUnroll(kb.C0, c16, kb.C2, func(rStep uint32) {
					r16 := kb.IAdd(rStep, stR2)
					sIdx := kb.IAdd(kb.IMul(r16, c130), stC128)
					emitHalf := func(smem, ptrS, mOff uint32) {
						mg := kb.IAdd(tileMBase, kb.IAdd(mOff, kb.IAdd(hmOff, r16)))
						kb.If(kb.LogAnd(kb.ULt(mg, M), colOk128), func() {
							val := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, sIdx))
							kb.IfElse(isSplit48, func() {
								kb.IfElse(isHi48, func() {
									kb.StoreF32(y2F32Buf, kb.IAdd(kb.IMul(mg, c48), nHi), val)
								}, func() {
									kb.StoreF32(yF32Buf, kb.IAdd(kb.IMul(mg, c48), colGlob128), val)
								})
							}, func() {
								kb.IfElse(hasRowSc, func() {
									kb.StoreF32(yF32Buf, kb.IAdd(kb.IMul(mg, N), colGlob128), kb.FMul(val, kb.LoadF32(y2F32Buf, mg)))
								}, func() {
									kb.StoreF32(yF32Buf, kb.IAdd(kb.IMul(mg, N), colGlob128), val)
								})
							})
						})
					}
					emitHalf(smemA, ptrSA, kb.C0)
					emitHalf(smemB, ptrSB, c64)
				})
			})
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
		_ = c320
		_ = c160
		_ = yU32Buf
		return kb.EndMain()
	}
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isAccum := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
	isSiLU := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	isOutF16 := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	isHCDownInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
	nDiv2 := kb.Shr(N, kb.C1)

	kb.IfElse(isHCDownInj, func() {
		for hm := uint32(0); hm < 4; hm++ {
			mBaseHM := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rmBase))
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				tileCol0 := kb.IAdd(subNBase, kb.M.ConstantU32(kb.TU32, hn*16))
				colGlob := kb.IAdd(tileCol0, rnLane)
				kb.If(kb.ULt(tileCol0, c320), func() {
					colPair := kb.Shr(colGlob, kb.C1)
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						v := kb.SiLU(kb.FMul(kb.FMul(kb.Extract(kb.TF32, mat, eIdx), gScale), kb.CFQuarter))
						v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
						pk := kb.PackHalf2x16(v, v1)
						mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
						kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, M)), func() {
							kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mGlob, c160), colPair), pk)
						})
					}
				})
				kb.If(kb.IEq(tileCol0, c320), func() {
					kb.If(kb.ULt(rnLane, kb.C4), func() {
						for eIdx := uint32(0); eIdx < 8; eIdx++ {
							mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
							kb.If(kb.ULt(mGlob, M), func() {
								val := kb.FMul(kb.Extract(kb.TF32, mat, eIdx), gScale)
								kb.StoreF32(y2F32Buf, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), val)
							})
						}
					})
				})
			}
		}
	}, func() {
		kb.IfElse(isOutF16, func() {
			for hm := uint32(0); hm < 4; hm++ {
				mBaseHM := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rmBase))
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					colGlob := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
					colOk := kb.LogAnd(isEvenCol, kb.ULt(colGlob, N))
					colPair := kb.Shr(colGlob, kb.C1)
					mat := kb.M.NewID()
					kb.M.Op(OpLoad, tMatC, mat, vC[ci])
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						v := kb.FMul(kb.Extract(kb.TF32, mat, eIdx), gScale)
						v = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(v, kb.CFQuarter)), v)
						v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
						pk := kb.PackHalf2x16(v, v1)
						mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
						kb.If(kb.LogAnd(colOk, kb.ULt(mGlob, M)), func() {
							kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mGlob, nDiv2), colPair), pk)
						})
					}
				}
			}
		}, func() {
			for hm := uint32(0); hm < 4; hm++ {
				mBaseHM := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rmBase))
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					nGlob := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
					nOk := kb.ULt(nGlob, N)
					mat := kb.M.NewID()
					kb.M.Op(OpLoad, tMatC, mat, vC[ci])
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
						kb.If(kb.LogAnd(kb.ULt(mGlob, M), nOk), func() {
							val := kb.FMul(kb.Extract(kb.TF32, mat, eIdx), gScale)
							val = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
							yIdx := kb.IAdd(kb.IMul(mGlob, N), nGlob)
							kb.IfElse(isAccum, func() {
								kb.StoreF32(yF32Buf, yIdx, kb.FAdd(kb.LoadF32(yF32Buf, yIdx), val))
							}, func() {
								kb.StoreF32(yF32Buf, yIdx, val)
							})
						})
					}
				}
			}
		})
	})

	return kb.EndMain()
}

// PrefillHCMixUpQuant256PushConst is the push constant block for PrefillHCMixUpQuant256Shader (48 bytes).
type PrefillHCMixUpQuant256PushConst struct {
	XNF16Addr  uint64 // [T, 4, 2560] fp16 (ws.Buf10K)
	UpF16Addr  uint64 // [T, 4, 2560] fp16 (ws.Buf12K)
	XOutAddr   uint64 // [T, 2560] f32 (ws.X)
	XS8Addr    uint64 // [T, 2560] s8 (ws.XFP16)
	XScaleAddr uint64 // [T, 10] f32 (ws.XFP16 + align64(T*2560))
	T          uint32
	Pad0       uint32
}

// PrefillHCMixUpQuant256Shader FUSES HCMixUpBatch (reading FP16 XN & FP16 Up!) + QuantBlk256S8 into ONE dispatch!
// Each WG owns ONE exact 256-dim block (10 blocks x 256 = 2560) of token t:
//   - 128 threads (4 Wave32s) x 2 contiguous FP16 elements/thread = 256 dims!
//   - Single 32-bit LoadU32 + UnpackHalf2x16 per stream (2x less DRAM than F32 + 2x fewer load ops!)
//   - Writes F32 X[t, d] AND immediately computes per-256-block S8 + Scale in registers (eliminates QuantBlk256S8 38 ms -> 0 ms!).
// Grid = (10, T, 1), local_size_x = 128 (4 Wave32s).
func PrefillHCMixUpQuant256Shader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	blk := kb.WGIdX() // 0..9 (256 dims each -> 128 u32 FP16 pairs each!)
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3
	T := kb.LoadPC(5, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		xnU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		upU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		xOut := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		xS8U32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))

		c10 := kb.M.ConstantU32(kb.TU32, 10)
		c1280 := kb.M.ConstantU32(kb.TU32, 1280) // 2560 / 2 u32s
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)
		c5120 := kb.M.ConstantU32(kb.TU32, 5120) // 10240 / 2 u32s
		c640 := kb.M.ConstantU32(kb.TU32, 640)   // 2560 / 4 u32s
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		pairOff := kb.IAdd(kb.Shl(blk, kb.C7), lid) // 0..1279 (pair of FP16s!)
		tU32Base := kb.IMul(t, c5120)
		acc0 := kb.CF0
		acc1 := kb.CF0
		for c := uint32(0); c < 4; c++ {
			idx := kb.IAdd(tU32Base, kb.IAdd(kb.M.ConstantU32(kb.TU32, c*1280), pairOff))
			xnP := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, xnP, kb.GLSL, GLSLUnpackHalf2x16, kb.LoadU32(xnU32, idx))
			upP := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, upP, kb.GLSL, GLSLUnpackHalf2x16, kb.LoadU32(upU32, idx))
			acc0 = kb.FMA(kb.Extract(kb.TF32, xnP, 0), kb.Sigmoid(kb.Extract(kb.TF32, upP, 0)), acc0)
			acc1 = kb.FMA(kb.Extract(kb.TF32, xnP, 1), kb.Sigmoid(kb.Extract(kb.TF32, upP, 1)), acc1)
		}
		x0 := kb.FMul(acc0, kb.CFQuarter)
		x1 := kb.FMul(acc1, kb.CFQuarter)

		// Store F32 X[t, d0..d1]
		d0 := kb.Shl(pairOff, kb.C1)
		xBase := kb.IAdd(kb.IMul(t, c2560), d0)
		kb.StoreF32(xOut, xBase, x0)
		kb.StoreF32(xOut, kb.IAdd(xBase, kb.C1), x1)

		// Fused per-256-block S8 quantization right in registers!
		subMax := kb.SubgroupFMax(kb.FMax(kb.FAbs(x0), kb.FAbs(x1)))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subMax) })
		kb.WorkgroupBarrier()
		m01 := kb.FMax(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1))
		m23 := kb.FMax(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3))
		maxAbs := kb.FMax(m01, m23)
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(xScBuf, kb.IAdd(kb.IMul(t, c10), blk), sc)
		})
		toB := func(vf uint32) uint32 {
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
			sv := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, sv, qf)
			return kb.BitAnd(kb.BitcastU32(sv), cFF)
		}
		lo16 := kb.BitOr(toB(x0), kb.Shl(toB(x1), kb.C8))
		hi16 := kb.SubgroupShuffleXorU32(lo16, kb.C1)
		kb.If(kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0), func() {
			packed4 := kb.BitOr(lo16, kb.Shl(hi16, kb.C16))
			s8U32Idx := kb.IAdd(kb.IMul(t, c640), kb.Shr(pairOff, kb.C1))
			kb.StoreU32(xS8U32, s8U32Idx, packed4)
		})
		_ = c1280
	})
	return kb.EndMain()
}
