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
	partials := kb.ForU32AccumNDontUnroll(bStart, nb, kb.C16, initAccs, func(b uint32, accs []uint32) []uint32 {
		d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
		idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
		qWord := kb.LoadU32(qsU32Buf, idx)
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
	colsV4 := kb.M.ConstantU32(kb.TU32, K/4)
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

	kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(c uint32) {
		row := kb.IAdd(kb.IMul(c, cD), d)
		rowBase := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumNDontUnroll(bLane, nb, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
			sc := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			qWord := kb.LoadU32(qsU32Buf, idx)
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
				xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, xIdx)
				bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
				bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
				outAccs[t] = kb.FMA(sc, bs, accs[t])
			}
			return outAccs
		})
		for t := 0; t < batchT; t++ {
			upVal := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				xnIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), row)
				xnVal := kb.LoadF32NP(xnBuf, xnIdx)
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
				kb.M.Op(OpStore, vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), cur))
			})
		}
	})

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
				kb.StoreF32(xHostBuf, xIdx, res)
			}
		}
	})
	return kb.EndMain()
}

// DecodeRouterShDotShader computes Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32) using 4 KB LDS K-tiles!
// Grid = (128, 1, 1) -> EXACTLY 2 WGs/CU on R9700 (512 waves = 512 exact rows, 0 tail!), 16 W/SM, ~2 KB L0-I$!
// Dispatched concurrently with DecodeSharedGateUpSwiGLUShader (160 WGs) with ZERO barrier between them!
func DecodeRouterShDotShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	const D = 2560
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemV4, ptrSV4 := kb.DeclareWorkgroupVec4F32(uint32(batchT * 64))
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

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	colsV4 := kb.M.ConstantU32(kb.TU32, D/4)
	tileV4Total := kb.M.ConstantU32(kb.TU32, uint32(batchT*64))
	rowBytesF32 := kb.M.ConstantU64(kb.TU64, uint64(D)*4)

	row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), rowBytesF32)))
	isShWave := kb.IEq(row, kb.C0)

	initAccs := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumNDontUnroll(kb.C0, c10, kb.C1, initAccs, func(tile uint32, accs []uint32) []uint32 {
		tileBaseV4 := kb.Shl(tile, kb.C6)
		kb.ForU32(lid, tileV4Total, c128, func(idx uint32) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreSharedVec4F32(smemV4, ptrSV4, idx, kb.LoadVec4F32NP(xV4Buf, gIdx))
		})
		kb.WorkgroupBarrier()

		curAccs := make([]uint32, batchT)
		copy(curAccs, accs)
		for half := uint32(0); half < 2; half++ {
			locV4 := lane
			if half == 1 {
				locV4 = kb.IAdd(lane, kb.C32)
			}
			wv := kb.LoadVec4F32NP(wV4Buf, kb.IAdd(tileBaseV4, locV4))
			f0 := kb.Extract(kb.TF32, wv, 0)
			f1 := kb.Extract(kb.TF32, wv, 1)
			f2 := kb.Extract(kb.TF32, wv, 2)
			f3 := kb.Extract(kb.TF32, wv, 3)

			for t := 0; t < batchT; t++ {
				sIdx := locV4
				if t > 0 {
					sIdx = kb.IAdd(locV4, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
				}
				xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
				a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), curAccs[t])
				a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
				a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
				curAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
			}
			kb.If(isShWave, func() {
				wsh := kb.LoadVec4F32NP(wShV4Buf, kb.IAdd(tileBaseV4, locV4))
				s0 := kb.Extract(kb.TF32, wsh, 0)
				s1 := kb.Extract(kb.TF32, wsh, 1)
				s2 := kb.Extract(kb.TF32, wsh, 2)
				s3 := kb.Extract(kb.TF32, wsh, 3)
				for t := 0; t < batchT; t++ {
					sIdx := locV4
					if t > 0 {
						sIdx = kb.IAdd(locV4, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
					}
					xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
					a := kb.FMA(s0, kb.Extract(kb.TF32, xv, 0), cur)
					a = kb.FMA(s1, kb.Extract(kb.TF32, xv, 1), a)
					a = kb.FMA(s2, kb.Extract(kb.TF32, xv, 2), a)
					a = kb.FMA(s3, kb.Extract(kb.TF32, xv, 3), a)
					kb.M.Op(OpStore, vShAcc[t], a)
				}
			})
		}
		kb.WorkgroupBarrier()
		return curAccs
	})

	for t := 0; t < batchT; t++ {
		sum := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*512))
			}
			kb.StoreF32(routerBuf, yIdx, sum)
		})
	}
	kb.If(isShWave, func() {
		for t := 0; t < batchT; t++ {
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
			sum := kb.SubgroupFAdd(cur)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(shDotBuf, kb.M.ConstantU32(kb.TU32, uint32(t)), sum)
			})
		}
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
