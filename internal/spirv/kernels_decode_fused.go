package spirv

// DecodeHCDownSiLUPushConst is the 32-byte push constant for DecodeHCDownSiLUShader.
type DecodeHCDownSiLUPushConst struct {
	WAddr uint64
	XAddr uint64
	YAddr uint64
	Rows  uint32 // 320
	Cols  uint32 // 10240
}

// DecodeHCUpMixPushConst is the 40-byte push constant for DecodeHCUpMixShader.
type DecodeHCUpMixPushConst struct {
	WUpAddr   uint64 // [10240, 320] Q8_0 SoA
	LoAddr    uint64 // [T, 320] F32
	XNAddr    uint64 // [T, 10240] F32
	XAddr     uint64 // [T, 2560] F32
	XHostAddr uint64 // [T, 2560] F32 (only written when writeHostX=true)
}

// DecodeRouterShDotPushConst is the 40-byte push constant for DecodeRouterShDotShader.
type DecodeRouterShDotPushConst struct {
	XAddr         uint64 // [T, 2560] F32
	WRouterAddr   uint64 // [512, 2560] F32
	RouterOutAddr uint64 // [T, 512] F32
	WShDotAddr    uint64 // [2560] F32
	ShDotOutAddr  uint64 // [T] F32
}

// DecodeSharedGateUpPushConst is the 32-byte push constant for DecodeSharedGateUpSwiGLUShader.
type DecodeSharedGateUpPushConst struct {
	XAddr        uint64 // [T, 2560] F32
	WShGateAddr  uint64 // [640, 2560] Q8_0 SoA
	WShUpAddr    uint64 // [640, 2560] Q8_0 SoA
	ShHidOutAddr uint64 // [T, 640] F32
}

// DecodeHCDownSiLUShader computes Y[t, r] = SiLU(0.25 * (W_q8_soa[r] . X[t])) for hc_*_down [320 x 10240].
// Grid = (320, 1, 1) -> EXACTLY 5 WGs/CU on R9700 (64 CUs), 16 W/SM, ~2 KB L0-I$, 0 global barriers!
func DecodeHCDownSiLUShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(uint32(batchT * 4))
	kb.BeginMain(localX)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU64(kb.TU64, 34)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	nb64 := kb.U32ToU64(nb)
	rowBytes := kb.IMulU64(nb64, c34)
	scaleBytes := kb.IMulU64(nb64, kb.M.ConstantU64(kb.TU64, 2))

	rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
	scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
	qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	bStart := kb.Shr(lid, kb.C3)    // 0..15
	wInBlk := kb.BitAnd(lid, kb.C7) // 0..7

	initAccs := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		initAccs[t] = kb.CF0
	}
	var partials []uint32
	if batchT <= 2 {
		// 2-block-unrolled Q8_0 SoA loop for T<=2 (low VGPR, 2x memory ILP -> 6.9 -> 4.9 us on T=1!)
		partials = kb.ForU32AccumNDontUnroll(bStart, nb, kb.C32, initAccs, func(b0 uint32, accs []uint32) []uint32 {
			b1 := kb.IAdd(b0, kb.C16)
			idx0 := kb.IAdd(kb.Shl(b0, kb.C3), wInBlk)
			idx1 := kb.IAdd(kb.Shl(b1, kb.C3), wInBlk)
			d0 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b0))
			qW0 := kb.LoadU32(qsU32Buf, idx0)
			d1 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b1))
			qW1 := kb.LoadU32(qsU32Buf, idx1)

			q00 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C0, kb.C8))
			q01 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C8, kb.C8))
			q02 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C16, kb.C8))
			q03 := kb.S32ToF32(kb.BitFieldSExtract(qW0, c24, kb.C8))

			q10 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C0, kb.C8))
			q11 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C8, kb.C8))
			q12 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C16, kb.C8))
			q13 := kb.S32ToF32(kb.BitFieldSExtract(qW1, c24, kb.C8))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				x0Idx, x1Idx := idx0, idx1
				if t > 0 {
					tOff := kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4)
					x0Idx = kb.IAdd(idx0, tOff)
					x1Idx = kb.IAdd(idx1, tOff)
				}
				xv0 := kb.LoadVec4F32NP(xV4Buf, x0Idx)
				xv1 := kb.LoadVec4F32NP(xV4Buf, x1Idx)
				bs0 := kb.FMul(q00, kb.Extract(kb.TF32, xv0, 0))
				bs0 = kb.FMA(q01, kb.Extract(kb.TF32, xv0, 1), bs0)
				bs0 = kb.FMA(q02, kb.Extract(kb.TF32, xv0, 2), bs0)
				bs0 = kb.FMA(q03, kb.Extract(kb.TF32, xv0, 3), bs0)
				a := kb.FMA(d0, bs0, accs[t])

				bs1 := kb.FMul(q10, kb.Extract(kb.TF32, xv1, 0))
				bs1 = kb.FMA(q11, kb.Extract(kb.TF32, xv1, 1), bs1)
				bs1 = kb.FMA(q12, kb.Extract(kb.TF32, xv1, 2), bs1)
				bs1 = kb.FMA(q13, kb.Extract(kb.TF32, xv1, 3), bs1)
				outAccs[t] = kb.FMA(d1, bs1, a)
			}
			return outAccs
		})
	} else {
		// Low-VGPR 1-block rolled loop for T>=3 with nontemporal weight streaming (keeps 200 KB X hot in L1$/L2$, 16 W/SM!)
		partials = kb.ForU32AccumNDontUnroll(bStart, nb, kb.C16, initAccs, func(b uint32, accs []uint32) []uint32 {
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			qWord := kb.LoadU32NT(qsU32Buf, idx)
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
				bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
				bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
				outAccs[t] = kb.FMA(d, bs, accs[t])
			}
			return outAccs
		})
	}

	for t := 0; t < batchT; t++ {
		subS := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t*4)), subID), subS)
		})
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			base := uint32(t * 4)
			s0 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, base))
			s1 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, base+1))
			s2 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, base+2))
			s3 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, base+3))
			tot := kb.SiLU(kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), kb.CFQuarter))
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
			}
			kb.StoreF32NP(yBuf, yIdx, tot)
		}
	})
	return kb.EndMain()
}

// DecodeHCUpMixShader fuses hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d] (and optionally XHost[t, d]).
// Grid = (640, 1, 1) -> EXACTLY 10 WGs/CU on R9700 (640*4 = 2560 d's, 0 tail!), 5 KB LDS for lo[T, 320],
// lane==0 only xnBuf loads & Sigmoid, 16 W/SM, ~3 KB L0-I$!
func DecodeHCUpMixShader(batchT int, writeHostX bool) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	const D = 2560
	const K = 320
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemV4, ptrSV4 := kb.DeclareWorkgroupVec4F32(uint32(batchT * (K / 4)))
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vMix := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		vMix[t] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vMix[t], StorageFunction)
		kb.M.Op(OpStore, vMix[t], kb.CF0)
	}

	wUpAddr := kb.LoadPC(0, kb.TU64)
	loV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	xnBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	var xHostBuf uint32
	if writeHostX {
		xHostBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	}

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	cD := kb.M.ConstantU32(kb.TU32, D)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	nb := kb.M.ConstantU32(kb.TU32, K/32)
	totalLoV4 := kb.M.ConstantU32(kb.TU32, uint32(batchT*(K/4)))
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*34)
	scaleBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*2)

	kb.ForU32(lid, totalLoV4, c128, func(i uint32) {
		kb.StoreSharedVec4F32(smemV4, ptrSV4, i, kb.LoadVec4F32NP(loV4Buf, i))
	})
	kb.WorkgroupBarrier()

	d := kb.IAdd(kb.Shl(wg, kb.C2), subID) // 0..2559 exact!
	bLane := kb.Shr(lane, kb.C3)           // 0..3
	wInBlk := kb.BitAnd(lane, kb.C7)       // 0..7
	b1Lane := kb.IAdd(bLane, kb.C4)        // 4..7
	b2Lane := kb.IAdd(bLane, kb.C8)        // 8..11
	b2Ok := kb.ULt(b2Lane, nb)             // true for lanes 0..15 (blocks 8, 9)
	b2Safe := kb.Select(kb.TU32, b2Ok, b2Lane, kb.C0)
	idx0 := kb.IAdd(kb.Shl(bLane, kb.C3), wInBlk)
	idx1 := kb.IAdd(kb.Shl(b1Lane, kb.C3), wInBlk)
	idx2 := kb.IAdd(kb.Shl(b2Safe, kb.C3), wInBlk)

	kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(c uint32) {
		row := kb.IAdd(kb.IMul(c, cD), d)
		rowBase := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

		if batchT <= 2 {
			// Full 3-block unroll for T<=2 (11.6 -> 9.5 us on T=1!)
			sc0 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, bLane))
			qw0 := kb.LoadU32(qsU32Buf, idx0)
			sc1 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b1Lane))
			qw1 := kb.LoadU32(qsU32Buf, idx1)
			sc2 := kb.Select(kb.TF32, b2Ok, kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b2Safe)), kb.CF0)
			qw2 := kb.LoadU32(qsU32Buf, idx2)

			q00 := kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C0, kb.C8))
			q01 := kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C8, kb.C8))
			q02 := kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C16, kb.C8))
			q03 := kb.S32ToF32(kb.BitFieldSExtract(qw0, c24, kb.C8))

			q10 := kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C0, kb.C8))
			q11 := kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C8, kb.C8))
			q12 := kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C16, kb.C8))
			q13 := kb.S32ToF32(kb.BitFieldSExtract(qw1, c24, kb.C8))

			q20 := kb.S32ToF32(kb.BitFieldSExtract(qw2, kb.C0, kb.C8))
			q21 := kb.S32ToF32(kb.BitFieldSExtract(qw2, kb.C8, kb.C8))
			q22 := kb.S32ToF32(kb.BitFieldSExtract(qw2, kb.C16, kb.C8))
			q23 := kb.S32ToF32(kb.BitFieldSExtract(qw2, c24, kb.C8))

			for t := 0; t < batchT; t++ {
				tOff := kb.M.ConstantU32(kb.TU32, uint32(t*(K/4)))
				xv0 := kb.LoadSharedVec4F32(smemV4, ptrSV4, kb.IAdd(idx0, tOff))
				xv1 := kb.LoadSharedVec4F32(smemV4, ptrSV4, kb.IAdd(idx1, tOff))
				xv2 := kb.LoadSharedVec4F32(smemV4, ptrSV4, kb.IAdd(idx2, tOff))

				bs0 := kb.FMul(q00, kb.Extract(kb.TF32, xv0, 0))
				bs0 = kb.FMA(q01, kb.Extract(kb.TF32, xv0, 1), bs0)
				bs0 = kb.FMA(q02, kb.Extract(kb.TF32, xv0, 2), bs0)
				bs0 = kb.FMA(q03, kb.Extract(kb.TF32, xv0, 3), bs0)
				acc := kb.FMul(sc0, bs0)

				bs1 := kb.FMul(q10, kb.Extract(kb.TF32, xv1, 0))
				bs1 = kb.FMA(q11, kb.Extract(kb.TF32, xv1, 1), bs1)
				bs1 = kb.FMA(q12, kb.Extract(kb.TF32, xv1, 2), bs1)
				bs1 = kb.FMA(q13, kb.Extract(kb.TF32, xv1, 3), bs1)
				acc = kb.FMA(sc1, bs1, acc)

				bs2 := kb.FMul(q20, kb.Extract(kb.TF32, xv2, 0))
				bs2 = kb.FMA(q21, kb.Extract(kb.TF32, xv2, 1), bs2)
				bs2 = kb.FMA(q22, kb.Extract(kb.TF32, xv2, 2), bs2)
				bs2 = kb.FMA(q23, kb.Extract(kb.TF32, xv2, 3), bs2)
				acc = kb.FMA(sc2, bs2, acc)

				upVal := kb.SubgroupFAdd(acc)
				kb.If(kb.IEq(lane, kb.C0), func() {
					xnIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), row)
					xnVal := kb.LoadF32NP(xnBuf, xnIdx)
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
					kb.M.Op(OpStore, vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), cur))
				})
			}
		} else {
			// Phase 22: Issue all 3 Q8_0 SoA block loads upfront (3x GDDR6 MLP, 0 inner loop overhead, low VGPR <=96!)
			// while decoding one block at a time so register pressure stays minimal (16 W/SM!).
			sc0 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, bLane))
			qw0 := kb.LoadU32NT(qsU32Buf, idx0)
			sc1 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b1Lane))
			qw1 := kb.LoadU32NT(qsU32Buf, idx1)
			sc2 := kb.Select(kb.TF32, b2Ok, kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b2Safe)), kb.CF0)
			qw2 := kb.LoadU32NT(qsU32Buf, idx2)

			accs := make([]uint32, batchT)
			evalBlk := func(sc, qw, idx uint32, first bool) {
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qw, c24, kb.C8))
				for t := 0; t < batchT; t++ {
					xIdx := idx
					if t > 0 {
						xIdx = kb.IAdd(idx, kb.M.ConstantU32(kb.TU32, uint32(t*(K/4))))
					}
					xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, xIdx)
					bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
					bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
					bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
					bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
					if first {
						accs[t] = kb.FMul(sc, bs)
					} else {
						accs[t] = kb.FMA(sc, bs, accs[t])
					}
				}
			}
			evalBlk(sc0, qw0, idx0, true)
			evalBlk(sc1, qw1, idx1, false)
			evalBlk(sc2, qw2, idx2, false)
			for t := 0; t < batchT; t++ {
				upVal := kb.SubgroupFAdd(accs[t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					xnIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), row)
					xnVal := kb.LoadF32NP(xnBuf, xnIdx)
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
					kb.M.Op(OpStore, vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), cur))
				})
			}
		}
	})

	cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
	kb.If(kb.IEq(lane, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			xIdx := d
			if t > 0 {
				xIdx = kb.IAdd(d, kb.M.ConstantU32(kb.TU32, uint32(t)*D))
			}
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
			res := kb.FMul(cur, kb.CFQuarter)
			kb.StoreF32NP(xBuf, xIdx, res)
			if writeHostX {
				kb.StoreF32MakeAvail(xHostBuf, xIdx, res, cScopeDev)
			}
		}
	})
	return kb.EndMain()
}

// DecodeRouterShDotShader computes Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32) at peak GDDR6 bandwidth!
// Grid = (512, 1, 1) -> EXACTLY 8 WGs/CU on R9700, local_size_x = 64 (2 Wave32s/WG = 16 waves/CU!),
// ZERO LDS K-tiling barriers (50 KB X stays 100% hot in RDNA4 L1$/L2$), 2x-unrolled 128-bit LoadVec4F32NT bursts!
func DecodeRouterShDotShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	const localX = 64
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(uint32(batchT * 4))
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vShAcc := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		vShAcc[t] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vShAcc[t], StorageFunction)
		kb.M.Op(OpStore, vShAcc[t], kb.CF0)
	}

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	wRouterAddr := kb.LoadPC(1, kb.TU64)
	routerBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	wShV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	shDotBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..1

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	colsV4 := kb.M.ConstantU32(kb.TU32, D/4) // 640 (exact multiple of 128 -> 5 iters x 2 loads = 10 loads/thread!)
	rowBytesF32 := kb.M.ConstantU64(kb.TU64, uint64(D)*4)

	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), rowBytesF32)))
	isShWG := kb.IEq(row, kb.C0)

	initAccs := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumNDontUnroll(lid, colsV4, c128, initAccs, func(iv0 uint32, accs []uint32) []uint32 {
		iv1 := kb.IAdd(iv0, c64)
		// Issue 2 x 128-bit nontemporal weight loads back-to-back (keeps 50 KB X hot in L0$/L1$/L2$!)
		wv0 := kb.LoadVec4F32NT(wV4Buf, iv0)
		wv1 := kb.LoadVec4F32NT(wV4Buf, iv1)
		f00, f01, f02, f03 := kb.Extract(kb.TF32, wv0, 0), kb.Extract(kb.TF32, wv0, 1), kb.Extract(kb.TF32, wv0, 2), kb.Extract(kb.TF32, wv0, 3)
		f10, f11, f12, f13 := kb.Extract(kb.TF32, wv1, 0), kb.Extract(kb.TF32, wv1, 1), kb.Extract(kb.TF32, wv1, 2), kb.Extract(kb.TF32, wv1, 3)

		outAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			x0Idx, x1Idx := iv0, iv1
			if t > 0 {
				tOff := kb.M.ConstantU32(kb.TU32, uint32(t*(D/4)))
				x0Idx = kb.IAdd(iv0, tOff)
				x1Idx = kb.IAdd(iv1, tOff)
			}
			xv0 := kb.LoadVec4F32NP(xV4Buf, x0Idx)
			xv1 := kb.LoadVec4F32NP(xV4Buf, x1Idx)
			a := kb.FMA(f00, kb.Extract(kb.TF32, xv0, 0), accs[t])
			a = kb.FMA(f01, kb.Extract(kb.TF32, xv0, 1), a)
			a = kb.FMA(f02, kb.Extract(kb.TF32, xv0, 2), a)
			a = kb.FMA(f03, kb.Extract(kb.TF32, xv0, 3), a)
			a = kb.FMA(f10, kb.Extract(kb.TF32, xv1, 0), a)
			a = kb.FMA(f11, kb.Extract(kb.TF32, xv1, 1), a)
			a = kb.FMA(f12, kb.Extract(kb.TF32, xv1, 2), a)
			outAccs[t] = kb.FMA(f13, kb.Extract(kb.TF32, xv1, 3), a)
		}
		kb.If(isShWG, func() {
			ws0 := kb.LoadVec4F32NP(wShV4Buf, iv0)
			ws1 := kb.LoadVec4F32NP(wShV4Buf, iv1)
			s00, s01, s02, s03 := kb.Extract(kb.TF32, ws0, 0), kb.Extract(kb.TF32, ws0, 1), kb.Extract(kb.TF32, ws0, 2), kb.Extract(kb.TF32, ws0, 3)
			s10, s11, s12, s13 := kb.Extract(kb.TF32, ws1, 0), kb.Extract(kb.TF32, ws1, 1), kb.Extract(kb.TF32, ws1, 2), kb.Extract(kb.TF32, ws1, 3)
			for t := 0; t < batchT; t++ {
				x0Idx, x1Idx := iv0, iv1
				if t > 0 {
					tOff := kb.M.ConstantU32(kb.TU32, uint32(t*(D/4)))
					x0Idx = kb.IAdd(iv0, tOff)
					x1Idx = kb.IAdd(iv1, tOff)
				}
				xv0 := kb.LoadVec4F32NP(xV4Buf, x0Idx)
				xv1 := kb.LoadVec4F32NP(xV4Buf, x1Idx)
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
				a := kb.FMA(s00, kb.Extract(kb.TF32, xv0, 0), cur)
				a = kb.FMA(s01, kb.Extract(kb.TF32, xv0, 1), a)
				a = kb.FMA(s02, kb.Extract(kb.TF32, xv0, 2), a)
				a = kb.FMA(s03, kb.Extract(kb.TF32, xv0, 3), a)
				a = kb.FMA(s10, kb.Extract(kb.TF32, xv1, 0), a)
				a = kb.FMA(s11, kb.Extract(kb.TF32, xv1, 1), a)
				a = kb.FMA(s12, kb.Extract(kb.TF32, xv1, 2), a)
				a = kb.FMA(s13, kb.Extract(kb.TF32, xv1, 3), a)
				kb.M.Op(OpStore, vShAcc[t], a)
			}
		})
		return outAccs
	})

	for t := 0; t < batchT; t++ {
		subS := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t*2)), subID), subS)
		})
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			s0 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, uint32(t*2)))
			s1 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, uint32(t*2+1)))
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*512))
			}
			kb.StoreF32(routerBuf, yIdx, kb.FAdd(s0, s1))
		}
	})
	kb.If(isShWG, func() {
		shOff := uint32(batchT * 2)
		for t := 0; t < batchT; t++ {
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
			subS := kb.SubgroupFAdd(cur)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(kb.M.ConstantU32(kb.TU32, shOff+uint32(t*2)), subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				s0 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, shOff+uint32(t*2)))
				s1 := kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, shOff+uint32(t*2+1)))
				kb.StoreF32(shDotBuf, kb.M.ConstantU32(kb.TU32, uint32(t)), kb.FAdd(s0, s1))
			}
		})
	})
	return kb.EndMain()
}

// DecodeSharedGateUpSwiGLUShader fuses SharedGate + SharedUp + SwiGLU (640 x 2560 Q8_0 SoA -> scShHid)
// using 4 KB LDS K-tiles! Grid = (160, 1, 1) -> 640 exact rows (1 row/wave, 0 tail!), 16 W/SM, ~2.5 KB L0-I$!
func DecodeSharedGateUpSwiGLUShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	const D = 2560
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64}
	pcOffs := []uint32{0, 8, 16, 24}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemV4, ptrSV4 := kb.DeclareWorkgroupVec4F32(uint32(batchT * 64))
	kb.BeginMain(localX)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	wShGateAddr := kb.LoadPC(1, kb.TU64)
	wShUpAddr := kb.LoadPC(2, kb.TU64)
	shHidBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	colsV4 := kb.M.ConstantU32(kb.TU32, D/4)
	tileV4Total := kb.M.ConstantU32(kb.TU32, uint32(batchT*64))
	rowBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*34)
	scaleBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*2)

	row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
	gBase := kb.IAddU64(wShGateAddr, rOff)
	uBase := kb.IAddU64(wShUpAddr, rOff)
	gSc := kb.U64ToBuf(kb.PtrBufU16, gBase)
	gQs := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBase, scaleBytesQ8))
	uSc := kb.U64ToBuf(kb.PtrBufU16, uBase)
	uQs := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBase, scaleBytesQ8))

	bLane := kb.Shr(lane, kb.C3)    // 0..3
	wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

	initAccs := make([]uint32, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}
	partials := kb.ForU32AccumNDontUnroll(kb.C0, c10, kb.C1, initAccs, func(tile uint32, accs []uint32) []uint32 {
		tileBaseV4 := kb.Shl(tile, kb.C6)
		tileBaseB := kb.Shl(tile, kb.C3)
		kb.ForU32(lid, tileV4Total, c128, func(idx uint32) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreSharedVec4F32(smemV4, ptrSV4, idx, kb.LoadVec4F32NP(xV4Buf, gIdx))
		})
		kb.WorkgroupBarrier()

		cur := make([]uint32, 2*batchT)
		copy(cur, accs)
		for bStep := uint32(0); bStep < 2; bStep++ {
			locB := bLane
			if bStep == 1 {
				locB = kb.IAdd(bLane, kb.C4)
			}
			b := kb.IAdd(tileBaseB, locB)
			locIdx := kb.IAdd(kb.Shl(locB, kb.C3), wInBlk)
			gIdx := kb.IAdd(tileBaseV4, locIdx)

			dg := kb.UnpackFP16Low(kb.LoadU16AsU32(gSc, b))
			du := kb.UnpackFP16Low(kb.LoadU16AsU32(uSc, b))
			gw := kb.LoadU32(gQs, gIdx)
			uw := kb.LoadU32(uQs, gIdx)
			gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
			gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
			gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
			gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, c24, kb.C8))
			uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
			uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
			uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
			uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, c24, kb.C8))

			for t := 0; t < batchT; t++ {
				sIdx := locIdx
				if t > 0 {
					sIdx = kb.IAdd(locIdx, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
				}
				xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
				x0 := kb.Extract(kb.TF32, xv, 0)
				x1 := kb.Extract(kb.TF32, xv, 1)
				x2 := kb.Extract(kb.TF32, xv, 2)
				x3 := kb.Extract(kb.TF32, xv, 3)

				gs := kb.FMul(gq0, x0)
				gs = kb.FMA(gq1, x1, gs)
				gs = kb.FMA(gq2, x2, gs)
				gs = kb.FMA(gq3, x3, gs)
				cur[t] = kb.FMA(dg, gs, cur[t])

				us := kb.FMul(uq0, x0)
				us = kb.FMA(uq1, x1, us)
				us = kb.FMA(uq2, x2, us)
				us = kb.FMA(uq3, x3, us)
				cur[batchT+t] = kb.FMA(du, us, cur[batchT+t])
			}
		}
		kb.WorkgroupBarrier()
		return cur
	})

	for t := 0; t < batchT; t++ {
		gSum := kb.SubgroupFAdd(partials[t])
		uSum := kb.SubgroupFAdd(partials[batchT+t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*640))
			}
			kb.StoreF32NP(shHidBuf, yIdx, kb.FMul(kb.SiLU(gSum), uSum))
		})
	}
	return kb.EndMain()
}
