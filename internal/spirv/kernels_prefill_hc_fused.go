package spirv

// FusedHCUpMixQuant256PushConst is the push constant block for FusedHCUpMixQuant256Shader (56 bytes -> 64 aligned).
type FusedHCUpMixQuant256PushConst struct {
	LoAddr     uint64 // [T, 320] fp16
	WUpAddr    uint64 // [10240, 320] fp16 (row-major: 4 streams x 2560 dims x 320)
	XNF16Addr  uint64 // [T, 10240] fp16
	XOutAddr   uint64 // [T, 2560] f32 (or fp16 when using FusedHCUpMixQuant256F16XShader)
	XS8Addr    uint64 // [T, 2560] s8 (packed u32)
	XScaleAddr uint64 // [T, 10] f32 (per-256-block scale)
	T          uint32
	Pad0       uint32
}

// FusedHCDownInjectSingleReadShader computes hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE pass that reads XN [T, 10240] FP16 ONLY ONCE (instead of 3x across 3 N-tiles -> saves 72 GB GDDR6 traffic!).
// Phase 10.7 upgrade: Tile = 48 x 336 x 32 (12 Wave32s = 384 threads: 3M x 4N, 1x5/6 tiles/wave = ONLY 48 VGPRs!):
//   - Grid = (ceil(T/48), 1, 1) -> 384 WGs at 18K = EXACT 6.00 WGs/CU (0% tail waste!)
//   - Drops vC from 96 -> 48 VGPRs -> VGPR <= 112 -> W/SM >= 12 -> 2 WGs/CU = 24 waves/CU (1.5x occupancy!)
//   - LDS = 27.6 KB (<= 32 KB -> 2 WGs/CU!), only 3.5 uvec4/thread for smemB!
//
// Grid = (ceil(T/48), 1, 1), local_size_x = 384. Uses PrefillGemmF16XPushConst (Flags&8 enables Y2Addr hc_inject write).
func FusedHCDownInjectSingleReadShader() []uint32 {
	const localX = 384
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
	c18 := kb.M.ConstantU32(kb.TU32, 18) // stride = 18 u32s = 72 B (8B aligned, bank-conflict free!)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c80 := kb.M.ConstantU32(kb.TU32, 80)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c160 := kb.M.ConstantU32(kb.TU32, 160) // 320 / 2 u32s/row for Lo FP16
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	c288 := kb.M.ConstantU32(kb.TU32, 288)
	c320 := kb.M.ConstantU32(kb.TU32, 320)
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

	// LDS: smemA (48*18 u32 = 3,456 B) + smemB (336*18 u32 = 24,192 B) = 27,648 B (<= 32 KB -> 2 WGs/CU = 24 waves/CU!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(48 * 18)
	smemB, ptrSB := kb.DeclareWorkgroupU32(336 * 18)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vPX := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vPX, StorageFunction)
	vPW3 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vPW3, StorageFunction)
	var vC [6]uint32 // 1M (16 rows/wave) x (5 down N-tiles + 1 inject N-tile on subN==3) = ONLY 48 VGPRs!
	for hn := 0; hn < 6; hn++ {
		vC[hn] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[hn], StorageFunction)
	}
	for hn := 0; hn < 6; hn++ {
		kb.M.Op(OpStore, vC[hn], cNullC)
	}

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	yU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	y2F32Buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	N := kb.LoadPC(5, kb.TU32)
	K := kb.LoadPC(6, kb.TU32)
	flags := kb.LoadPC(8, kb.TU32)

	wgM := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..11
	subM := kb.Shr(subID, kb.C2)    // 0..2 (16 rows each -> 48 rows!)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (80 cols each -> 320 cols; subN==3 +16 = 336!)

	tileMBase := kb.IMul(wgM, c48)  // wgM * 48
	subMInWG := kb.Shl(subM, kb.C4) // 0, 16, 32
	subNInWG := kb.IMul(subN, c80)  // 0, 80, 160, 240
	subMBase := kb.IAdd(tileMBase, subMInWG)
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
	isInjWave := kb.LogAnd(kb.IEq(subN, kb.C3), hasInj)

	kDiv8 := kb.Shr(K, kb.C3)          // K / 8 vec4_u32
	ldRow := kb.Shr(lid, kb.C2)        // 0..95
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

	isALd := kb.ULt(ldRow, c48)
	mGlobA := kb.IAdd(tileMBase, ldRow)
	mOkA := kb.LogAnd(isALd, kb.ULt(mGlobA, M))
	mRowBaseV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOkA, mGlobA, kb.C0), kDiv8), ldColV4)
	smABase := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)

	// 384 threads (96 rows/pass) load 336 rows of smemB: s=0 (0..95), s=1 (96..191), s=2 (192..287), s=3 (288..335 for ldRow < 48)!
	wRow0BaseV4 := kb.IAdd(kb.IMul(ldRow, kDiv8), ldColV4)
	wRow1BaseV4 := kb.IAdd(kb.IMul(kb.IAdd(ldRow, c96), kDiv8), ldColV4)
	wRow2BaseV4 := kb.IAdd(kb.IMul(kb.IAdd(ldRow, c192), kDiv8), ldColV4)
	rW3 := kb.IAdd(ldRow, c288)
	w3Ok := kb.LogAnd(isALd, kb.ULt(rW3, N))
	wRow3BaseV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, w3Ok, rW3, kb.C0), kDiv8), ldColV4)

	smB0Base := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smB1Base := kb.IAdd(smB0Base, kb.M.ConstantU32(kb.TU32, 96*18))
	smB2Base := kb.IAdd(smB0Base, kb.M.ConstantU32(kb.TU32, 192*18))
	smB3Base := kb.IAdd(smB0Base, kb.M.ConstantU32(kb.TU32, 288*18))

	storeV4U32 := func(smem, ptrS, smBase, uv4, ok uint32) {
		vSel := kb.Select(kb.TVec4U32, ok, uv4, cV4Zero)
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, vSel, wi))
		}
	}
	storeV4U32NoMask := func(smem, ptrS, smBase, uv4 uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, uv4, wi))
		}
	}

	var ptrA [2]uint32
	mOff := kb.IMul(subMInWG, c18)
	for ks := uint32(0); ks < 2; ks++ {
		ptrA[ks] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSA, ptrA[ks], smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
	}
	var ptrB [6][2]uint32
	for hn := uint32(0); hn < 5; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, hn*16)), c18)
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(nOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	for ks := uint32(0); ks < 2; ks++ {
		ptrB[5][ks] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSB, ptrB[5][ks], smemB, kb.IAdd(kb.IMul(c320, c18), kb.M.ConstantU32(kb.TU32, ks*8)))
	}

	emitWMMA := func() {
		for ks := uint32(0); ks < 2; ks++ {
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[ks], cRowMajor, c18)
			for hn := 0; hn < 5; hn++ {
				b := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b, ptrB[hn][ks], cColMajor, c18)
				c0 := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, c0, vC[hn])
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a0, b, c0)
				kb.M.Op(OpStore, vC[hn], n0)
			}
			kb.If(isInjWave, func() {
				b := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b, ptrB[5][ks], cColMajor, c18)
				c0 := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, c0, vC[5])
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a0, b, c0)
				kb.M.Op(OpStore, vC[5], n0)
			})
		}
	}

	// Preload K = 0
	{
		kb.If(isALd, func() {
			storeV4U32(smemA, ptrSA, smABase, kb.LoadVec4U32NT(xV4Buf, mRowBaseV4), mOkA)
		})
		storeV4U32NoMask(smemB, ptrSB, smB0Base, kb.LoadVec4U32(wV4Buf, wRow0BaseV4))
		storeV4U32NoMask(smemB, ptrSB, smB1Base, kb.LoadVec4U32(wV4Buf, wRow1BaseV4))
		storeV4U32NoMask(smemB, ptrSB, smB2Base, kb.LoadVec4U32(wV4Buf, wRow2BaseV4))
		kb.If(isALd, func() {
			storeV4U32(smemB, ptrSB, smB3Base, kb.LoadVec4U32(wV4Buf, wRow3BaseV4), w3Ok)
		})
		kb.WorkgroupBarrier()
	}

	// Full software-pipelined K-loop: prefetch pX (NT, guarded by isALd!) + pW[0..3] overlapped with 10-12 WMMAs x 2 WGs/CU!
	kb.ForU32(c32, K, c32, func(kNext uint32) {
		kV8 := kb.Shr(kNext, kb.C3)
		pW0 := kb.LoadVec4U32(wV4Buf, kb.IAdd(wRow0BaseV4, kV8))
		pW1 := kb.LoadVec4U32(wV4Buf, kb.IAdd(wRow1BaseV4, kV8))
		pW2 := kb.LoadVec4U32(wV4Buf, kb.IAdd(wRow2BaseV4, kV8))
		kb.If(isALd, func() {
			kb.M.Op(OpStore, vPX, kb.LoadVec4U32NT(xV4Buf, kb.IAdd(mRowBaseV4, kV8)))
			kb.M.Op(OpStore, vPW3, kb.LoadVec4U32(wV4Buf, kb.IAdd(wRow3BaseV4, kV8)))
		})
		emitWMMA()
		kb.WorkgroupBarrier()
		storeV4U32NoMask(smemB, ptrSB, smB0Base, pW0)
		storeV4U32NoMask(smemB, ptrSB, smB1Base, pW1)
		storeV4U32NoMask(smemB, ptrSB, smB2Base, pW2)
		kb.If(isALd, func() {
			pX := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TVec4U32, pX, vPX)
			pW3 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TVec4U32, pW3, vPW3)
			storeV4U32(smemA, ptrSA, smABase, pX, mOkA)
			storeV4U32(smemB, ptrSB, smB3Base, pW3, w3Ok)
		})
		kb.WorkgroupBarrier()
	})
	emitWMMA()

	// Epilogue: Direct RDNA4 OpCompositeExtract (ZERO smemC!)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

	mBaseHM := kb.IAdd(subMBase, rmBase)
	for hn := uint32(0); hn < 5; hn++ {
		mat := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, mat, vC[hn])
		colGlob := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
		colPair := kb.Shr(colGlob, kb.C1)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			v := kb.SiLU(kb.FMul(kb.Extract(kb.TF32, mat, eIdx), kb.CFQuarter))
			v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
			pk := kb.PackHalf2x16(v, v1)
			mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
			kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, M)), func() {
				kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mGlob, c160), colPair), pk)
			})
		}
	}
	kb.If(isInjWave, func() {
		mat := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, mat, vC[5])
		kb.If(kb.ULt(rnLane, kb.C4), func() {
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
				kb.If(kb.ULt(mGlob, M), func() {
					kb.StoreF32(y2F32Buf, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), kb.Extract(kb.TF32, mat, eIdx))
				})
			}
		})
	})

	return kb.EndMain()
}

// FusedHCDownInjectSmallTShader is the high-occupancy small-T specialization of FusedHCDownInjectSingleReadShader
// for T <= 1024 (where Grid=(ceil(T/48), 1, 1) only launches 3..22 WGs on 64-CU R9700!).
// Uses 16M x 16N output tiles with 4-way K-split across 4 Wave32s (128 threads/WG, 0 workgroup barriers in K-loop!):
//   - Grid = (ceil(M/16), 21, 1) when Flags&8 != 0 (N=324), else (ceil(M/16), 20, 1) (N=320)
//   - At T=100: 147 WGs x 4 waves = 588 waves across 64 CUs (vs 3 WGs!), with XN+W (~8.6 MB) 100% resident in 64 MB L3!
//   - Uses exact same PrefillGemmF16XPushConst ABI.
func FusedHCDownInjectSmallTShader() []uint32 {
	const localX = 128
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
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c160 := kb.M.ConstantU32(kb.TU32, 160)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c288 := kb.M.ConstantU32(kb.TU32, 288) // 16 * 18
	c320 := kb.M.ConstantU32(kb.TU32, 320)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c768 := kb.M.ConstantU32(kb.TU32, 768)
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

	// Per-wave private LDS slices: 4 * 16 * 18 u32 = 4608 B each + 4 * 256 f32 = 4096 B reduction = 13,312 B total
	smemA, ptrSA := kb.DeclareWorkgroupU32(4 * 16 * 18)
	smemB, ptrSB := kb.DeclareWorkgroupU32(4 * 16 * 18)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnMatC, vC, StorageFunction)
	kb.M.Op(OpStore, vC, cNullC)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	yU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	y2F32Buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	N := kb.LoadPC(5, kb.TU32)
	K := kb.LoadPC(6, kb.TU32)
	flags := kb.LoadPC(8, kb.TU32)

	wgM := kb.WGIdX()
	wgN := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	tileMBase := kb.Shl(wgM, kb.C4) // wgM * 16
	tileNBase := kb.Shl(wgN, kb.C4) // wgN * 16
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)

	kDiv8 := kb.Shr(K, kb.C3) // K / 8 vec4_u32
	ldRow0 := kb.Shr(lane, kb.C2)
	ldRow1 := kb.IAdd(ldRow0, kb.C8)
	ldColV4 := kb.BitAnd(lane, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	mGlob0 := kb.IAdd(tileMBase, ldRow0)
	mGlob1 := kb.IAdd(tileMBase, ldRow1)
	mOk0 := kb.ULt(mGlob0, M)
	mOk1 := kb.ULt(mGlob1, M)
	nGlob0 := kb.IAdd(tileNBase, ldRow0)
	nGlob1 := kb.IAdd(tileNBase, ldRow1)
	nOk0 := kb.ULt(nGlob0, N)
	nOk1 := kb.ULt(nGlob1, N)

	aBase0 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOk0, mGlob0, kb.C0), kDiv8), ldColV4)
	aBase1 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOk1, mGlob1, kb.C0), kDiv8), ldColV4)
	bBase0 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, nOk0, nGlob0, kb.C0), kDiv8), ldColV4)
	bBase1 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, nOk1, nGlob1, kb.C0), kDiv8), ldColV4)

	waveLDSBase := kb.IMul(subID, c288)
	smA0 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow0, c18), ldColU32))
	smA1 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow1, c18), ldColU32))
	smB0 := smA0
	smB1 := smA1

	var ptrA [2]uint32
	var ptrB [2]uint32
	for ks := uint32(0); ks < 2; ks++ {
		off := kb.IAdd(waveLDSBase, kb.M.ConstantU32(kb.TU32, ks*8))
		ptrA[ks] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSA, ptrA[ks], smemA, off)
		ptrB[ks] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSB, ptrB[ks], smemB, off)
	}

	storeV4U32 := func(smem, ptrS, smBase, uv4, ok uint32) {
		vSel := kb.Select(kb.TVec4U32, ok, uv4, cV4Zero)
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, vSel, wi))
		}
	}

	kStart := kb.Shl(subID, kb.C5) // subID * 32

	// 4-way interleaved K-split loop: zero workgroup barriers!
	kb.ForU32(kStart, K, c128, func(k uint32) {
		kV8 := kb.Shr(k, kb.C3)
		a0 := kb.LoadVec4U32(xV4Buf, kb.IAdd(aBase0, kV8))
		a1 := kb.LoadVec4U32(xV4Buf, kb.IAdd(aBase1, kV8))
		b0 := kb.LoadVec4U32(wV4Buf, kb.IAdd(bBase0, kV8))
		b1 := kb.LoadVec4U32(wV4Buf, kb.IAdd(bBase1, kV8))
		storeV4U32(smemA, ptrSA, smA0, a0, mOk0)
		storeV4U32(smemA, ptrSA, smA1, a1, mOk1)
		storeV4U32(smemB, ptrSB, smB0, b0, nOk0)
		storeV4U32(smemB, ptrSB, smB1, b1, nOk1)
		kb.M.Op(OpControlBarrier, kb.CScopeSub, kb.CScopeSub, kb.CSemWG)
		for ks := uint32(0); ks < 2; ks++ {
			ma := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, ma, ptrA[ks], cRowMajor, c18)
			mb := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mb, ptrB[ks], cColMajor, c18)
			mc := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mc, vC)
			mn := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, mn, ma, mb, mc)
			kb.M.Op(OpStore, vC, mn)
		}
		kb.M.Op(OpControlBarrier, kb.CScopeSub, kb.CScopeSub, kb.CSemWG)
	})

	// Cross-wave reduction in smemRed[subID*256 + row*16 + col]
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	redBase := kb.Shl(subID, kb.C8) // subID * 256

	mat := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, mat, vC)
	for eIdx := uint32(0); eIdx < 8; eIdx++ {
		rInTile := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
		idx := kb.IAdd(redBase, kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane))
		kb.StoreSharedF32(smemRed, ptrSRed, idx, kb.Extract(kb.TF32, mat, eIdx))
	}
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(subID, kb.C0), func() {
		isDownTile := kb.ULt(tileNBase, c320)
		mBaseHM := kb.IAdd(tileMBase, rmBase)
		kb.IfElse(isDownTile, func() {
			colGlob := kb.IAdd(tileNBase, rnLane)
			colPair := kb.Shr(colGlob, kb.C1)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				rInTile := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
				cell := kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane)
				s01 := kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, cell), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c256)))
				s23 := kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c512)), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c768)))
				sum := kb.FAdd(s01, s23)
				v := kb.SiLU(kb.FMul(sum, kb.CFQuarter))
				v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
				pk := kb.PackHalf2x16(v, v1)
				mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
				kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, M)), func() {
					kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mGlob, c160), colPair), pk)
				})
			}
		}, func() {
			kb.If(kb.LogAnd(hasInj, kb.ULt(rnLane, kb.C4)), func() {
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rInTile := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					cell := kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane)
					s01 := kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, cell), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c256)))
					s23 := kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c512)), kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(cell, c768)))
					sum := kb.FAdd(s01, s23)
					mGlob := kb.IAdd(mBaseHM, kb.M.ConstantU32(kb.TU32, eIdx))
					kb.If(kb.ULt(mGlob, M), func() {
						kb.StoreF32(y2F32Buf, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), sum)
					})
				}
			})
		})
	})

	return kb.EndMain()
}

// FusedHCUpMixQuant256Shader fuses hc_up (W_up[10240, 320] @ Lo[T, 320]) + HCMixUp (sum_{c=0..3} XN_c * Sigmoid(Up_c) * 0.25)
// + per-256-block S8 quantization into ONE single kernel!
// Phase 10.6e upgrade (localX = 256, M_tile = 32, d_tile = 256):
//   - stride = 18 u32 (8B aligned, bank-conflict free, 21.2 KB LDS -> 3 WGs/CU possible!)
//   - Software-pipelined K-loop (overlaps Lo + W_up prefetch with 8 WMMAs!)
//   - 100% 512-byte coalesced 128-bit LoadVec4U32 for XN staged in ONE pass via free smemB (ZERO scalar 16-bit loads!)
//
// Grid = (D/256 = 10, ceil(T/32), 1), local_size_x = 256.
func FusedHCUpMixQuant256Shader() []uint32 {
	return fusedHCUpMixQuant256(false, true)
}

// FusedHCUpMixQuant256F16XShader is the FP16-X output variant: writes XOutAddr as packed FP16 [T, 2560]
// AND per-256-block S8 into XS8Addr/XScaleAddr (for FFN layers feeding MoE GateUp + Shared Expert!).
func FusedHCUpMixQuant256F16XShader() []uint32 {
	return fusedHCUpMixQuant256(true, true)
}

func fusedHCUpMixQuant256(outXAsF16, quant256 bool) []uint32 {
	const localX = 256 // 8 Wave32s (2M x 4N, M_tile=32, LDS=21.5 KB <= 21.8 KB -> target VGPR<=128, W/SM=12 = 3 WGs/CU!)
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c32 := kb.C32
	c18 := kb.M.ConstantU32(kb.TU32, 18) // 8B aligned, bank-conflict free!
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c40 := kb.M.ConstantU32(kb.TU32, 40) // 320 / 8 uvec4
	c130 := kb.M.ConstantU32(kb.TU32, 130)
	c320 := kb.M.ConstantU32(kb.TU32, 320)
	c640 := kb.M.ConstantU32(kb.TU32, 640)   // 2560 / 4 u32s
	c1280 := kb.M.ConstantU32(kb.TU32, 1280) // 2560 / 2 u32s AND 10240 / 8 uvec4!
	c2560 := kb.M.ConstantU32(kb.TU32, 2560)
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

	// LDS: smemA (32*18 = 2,304 B) + smemB (256*18 = 18,432 B) + smemMax (512 B) = 21,248 B (<= 21.8 KB -> 3 WGs/CU!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(32 * 18)
	smemB, ptrSB := kb.DeclareWorkgroupU32(256 * 18)
	smemMax, ptrSMax := kb.DeclareWorkgroupF32(32 * 4)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accX [4][8]uint32 // 32 VGPRs
	for hn := 0; hn < 4; hn++ {
		for e := 0; e < 8; e++ {
			accX[hn][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accX[hn][e], StorageFunction)
		}
	}
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32 // 32 VGPRs
	for hn := 0; hn < 4; hn++ {
		vC[hn] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[hn], StorageFunction)
	}
	tPtrFnV4 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vPrefLo := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4, vPrefLo, StorageFunction)
	for hn := 0; hn < 4; hn++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accX[hn][e], kb.CF0)
		}
	}

	loV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	wUpV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	xnV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	xOutAddr := kb.LoadPC(3, kb.TU64)
	xOutBuf := kb.U64ToBuf(kb.PtrBufF32, xOutAddr)
	xOutU32Buf := kb.U64ToBuf(kb.PtrBufU32, xOutAddr)
	xS8U32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	xScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	T := kb.LoadPC(6, kb.TU32)

	blk256 := kb.WGIdX() // 0..9
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1 (16 rows each -> 32 rows)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (64 cols each -> 256 cols!)

	dBase := kb.Shl(blk256, kb.C8)   // blk256 * 256
	dBaseV8 := kb.Shl(blk256, kb.C5) // blk256 * 32 uvec4
	tileMBase := kb.Shl(wgM, kb.C5)  // wgM * 32
	subMInWG := kb.Shl(subM, kb.C4)  // 0 or 16
	subNInWG := kb.Shl(subN, kb.C6)  // 0, 64, 128, 192

	ldRow := kb.Shr(lid, kb.C2)        // 0..63
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12
	isALoader := kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 128))
	mGlobA := kb.IAdd(tileMBase, ldRow)
	mOkA := kb.ULt(mGlobA, T)
	loRowBaseV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOkA, mGlobA, kb.C0), c40), ldColV4)
	smABase := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smB0Base := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smBStride := kb.M.ConstantU32(kb.TU32, 64*18)
	wRowStride := kb.M.ConstantU32(kb.TU32, 64*40)

	// Coalesced 512-byte burst mapping for staging ALL 32 rows x 256 FP16 of XN into free smemB in ONE pass!
	xnLdRow0 := kb.Shr(lid, kb.C5)                             // 0..7
	xnLdColV4 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31 (32 uvec4 = 256 FP16!)
	xnLdColU32 := kb.Shl(xnLdColV4, kb.C2)                     // 0..124

	var ptrA [2]uint32
	for ks := uint32(0); ks < 2; ks++ {
		ptrA[ks] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSA, ptrA[ks], smemA, kb.IAdd(kb.IMul(subMInWG, c18), kb.M.ConstantU32(kb.TU32, ks*8)))
	}
	var ptrB [4][2]uint32
	for hn := uint32(0); hn < 4; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, hn*16)), c18)
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(nOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	emitWMMA := func() {
		var a [2]uint32
		for ks := uint32(0); ks < 2; ks++ {
			a[ks] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a[ks], ptrA[ks], cRowMajor, c18)
		}
		for hn := uint32(0); hn < 4; hn++ {
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cur, vC[hn])
			for ks := uint32(0); ks < 2; ks++ {
				b := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b, ptrB[hn][ks], cColMajor, c18)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, a[ks], b, cur)
				cur = nxt
			}
			kb.M.Op(OpStore, vC[hn], cur)
		}
	}

	// Rolled loop over all 4 HC streams c = 0..3 with FULL software-pipelined K-loop (Lo + all 4 W prefetched!) & 128-bit coalesced XN!
	kb.ForU32(kb.C0, kb.C4, kb.C1, func(c uint32) {
		for hn := 0; hn < 4; hn++ {
			kb.M.Op(OpStore, vC[hn], cNullC)
		}
		c2560Off := kb.IMul(c, c2560)
		wRow0 := kb.IAdd(kb.IMul(kb.IAdd(kb.IAdd(c2560Off, dBase), ldRow), c40), ldColV4)

		// Preload k = 0
		kb.If(isALoader, func() {
			lv := kb.Select(kb.TVec4U32, mOkA, kb.LoadVec4U32(loV4Buf, loRowBaseV4), cV4Zero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smABase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, lv, wi))
			}
		})
		for s := uint32(0); s < 4; s++ {
			cs := kb.M.ConstantU32(kb.TU32, s)
			wv := kb.LoadVec4U32(wUpV4Buf, kb.IAdd(wRow0, kb.IMul(cs, wRowStride)))
			sb := kb.IAdd(smB0Base, kb.IMul(cs, smBStride))
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(sb, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, wv, wi))
			}
		}
		kb.WorkgroupBarrier()

		// Full software-pipelined K-loop kNext = 32..288 (prefetch Lo + ALL 4 W overlapped with 8 WMMAs!)
		kb.ForU32(c32, c320, c32, func(kNext uint32) {
			kV8 := kb.Shr(kNext, kb.C3)
			kb.If(isALoader, func() {
				kb.M.Op(OpStore, vPrefLo, kb.Select(kb.TVec4U32, mOkA, kb.LoadVec4U32(loV4Buf, kb.IAdd(loRowBaseV4, kV8)), cV4Zero))
			})
			wK0 := kb.IAdd(wRow0, kV8)
			var pW [4]uint32
			for s := uint32(0); s < 4; s++ {
				pW[s] = kb.LoadVec4U32(wUpV4Buf, kb.IAdd(wK0, kb.IMul(kb.M.ConstantU32(kb.TU32, s), wRowStride)))
			}
			emitWMMA()
			kb.WorkgroupBarrier()
			kb.If(isALoader, func() {
				lv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, lv, vPrefLo)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smABase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, lv, wi))
				}
			})
			for s := uint32(0); s < 4; s++ {
				sb := kb.IAdd(smB0Base, kb.IMul(kb.M.ConstantU32(kb.TU32, s), smBStride))
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(sb, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, pW[s], wi))
				}
			}
			kb.WorkgroupBarrier()
		})
		emitWMMA()
		kb.WorkgroupBarrier()

		// Stage ALL 32 rows x 256 FP16 of XN into free smemB via NT 128-bit burst (keeps 6.5 MB W_up + 11.8 MB Lo hot in 64 MB L2$!)
		xnColBaseV8 := kb.IAdd(kb.IMul(c, c320), kb.IAdd(dBaseV8, xnLdColV4))
		for rs := uint32(0); rs < 4; rs++ {
			rLoc := kb.IAdd(xnLdRow0, kb.M.ConstantU32(kb.TU32, rs*8))
			mGlob := kb.IAdd(tileMBase, rLoc)
			mSafe := kb.Select(kb.TU32, kb.ULt(mGlob, T), mGlob, kb.C0)
			xv := kb.LoadVec4U32NT(xnV4Buf, kb.IAdd(kb.IMul(mSafe, c1280), xnColBaseV8))
			sb := kb.IAdd(kb.IMul(rLoc, c130), xnLdColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(sb, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, xv, wi))
			}
		}
		kb.WorkgroupBarrier()

		for hn := uint32(0); hn < 4; hn++ {
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mat, vC[hn])
			col256 := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
			colPair := kb.Shr(col256, kb.C1)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				r32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx)))
				pkU32 := kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(kb.IMul(r32, c130), colPair))
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pkU32)
				xnF := kb.Select(kb.TF32, isOddCol, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0))
				upF := kb.Sigmoid(kb.Extract(kb.TF32, mat, eIdx))
				prev := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, prev, accX[hn][eIdx])
				kb.M.Op(OpStore, accX[hn][eIdx], kb.FMA(xnF, upF, prev))
			}
		}
		kb.WorkgroupBarrier()
	})

	isRowLeader := kb.IEq(rnLane, kb.C0)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	isSubN0 := kb.IEq(subN, kb.C0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)

	for eIdx := uint32(0); eIdx < 8; eIdx++ {
		rIn32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx)))
		mGlob := kb.IAdd(tileMBase, rIn32)
		mOk := kb.ULt(mGlob, T)
		maxLocal := kb.CF0
		for hn := uint32(0); hn < 4; hn++ {
			vRaw := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, vRaw, accX[hn][eIdx])
			v := kb.FMul(vRaw, kb.CFQuarter)
			if quant256 {
				kb.M.Op(OpStore, accX[hn][eIdx], v)
				maxLocal = kb.FMax(maxLocal, kb.FAbs(v))
			}
			colD := kb.IAdd(dBase, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)))
			if outXAsF16 {
				v1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(v), kb.C1))
				pk := kb.PackHalf2x16(v, v1)
				kb.If(kb.LogAnd(mOk, isEvenCol), func() {
					kb.StoreU32(xOutU32Buf, kb.IAdd(kb.IMul(mGlob, c1280), kb.Shr(colD, kb.C1)), pk)
				})
			} else {
				kb.If(mOk, func() {
					kb.StoreF32(xOutBuf, kb.IAdd(kb.IMul(mGlob, c2560), colD), v)
				})
			}
		}
		_ = xOutBuf
		_ = xOutU32Buf
		_ = isEvenCol
		if quant256 {
			for _, off := range []uint32{8, 4, 2, 1} {
				o := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(maxLocal), kb.M.ConstantU32(kb.TU32, off)))
				maxLocal = kb.FMax(maxLocal, o)
			}
			kb.If(isRowLeader, func() {
				kb.StoreSharedF32(smemMax, ptrSMax, kb.IAdd(kb.Shl(rIn32, kb.C2), subN), maxLocal)
			})
		}
	}
	if quant256 {
		kb.WorkgroupBarrier()

		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			rIn32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx)))
			mGlob := kb.IAdd(tileMBase, rIn32)
			mBase := kb.Shl(rIn32, kb.C2)
			m01 := kb.FMax(kb.LoadSharedF32(smemMax, ptrSMax, mBase), kb.LoadSharedF32(smemMax, ptrSMax, kb.IAdd(mBase, kb.C1)))
			m23 := kb.FMax(kb.LoadSharedF32(smemMax, ptrSMax, kb.IAdd(mBase, kb.C2)), kb.LoadSharedF32(smemMax, ptrSMax, kb.IAdd(mBase, kb.C3)))
			maxAbs := kb.FMax(m01, m23)
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			mOk := kb.ULt(mGlob, T)
			kb.If(kb.LogAnd(mOk, kb.LogAnd(isSubN0, isRowLeader)), func() {
				kb.StoreF32(xScBuf, kb.IAdd(kb.IMul(mGlob, c10), blk256), sc)
			})
			for hn := uint32(0); hn < 4; hn++ {
				v := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, v, accX[hn][eIdx])
				q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(v, invSc), cfNeg127, cf127)), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				colD := kb.IAdd(dBase, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)))
				kb.If(kb.LogAnd(mOk, isPackLeader), func() {
					kb.StoreU32(xS8U32Buf, kb.IAdd(kb.IMul(mGlob, c640), kb.Shr(colD, kb.C2)), pk)
				})
			}
		}
	}
	_ = isPackLeader
	_ = isSubN0
	_ = isRowLeader
	_ = cf127
	_ = cfNeg127
	_ = cfInv127
	_ = cfTiny
	_ = cFF
	_ = c10
	_ = c640
	_ = xS8U32Buf
	_ = xScBuf
	_ = smemMax
	_ = ptrSMax
	return kb.EndMain()
}
