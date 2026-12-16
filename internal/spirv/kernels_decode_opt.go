package spirv

import "github.com/sasasin/sinference/internal/gguf"

// HitPlanEntry is a 32-byte GPU-readable descriptor for one VRAM-hit MoE expert.
type HitPlanEntry struct {
	BDAGate uint64
	BDAUp   uint64
	BDADown uint64
	Weight  float32
	Pad     uint32
}

// MultiExpertPushConst is the push constant block for MultiExpertGateUpSwiGLU & MultiExpertDownAccum.
type MultiExpertPushConst struct {
	PlanAddr uint64 // array of HitPlanEntry (32 bytes each: 4 x u64 or u64/u64/u64/f32/u32)
	XAddr    uint64 // GateUp: x[2560]; DownAccum: expHid[numHits * 640]
	OutAddr  uint64 // GateUp: expHid[numHits * 640]; DownAccum: prevOut[2560]
	LutAddr  uint64 // iq2xxs_grid, iq2s_grid, or kvalues_iq4nl
	Lut2Addr uint64 // ksigns_iq2xs (for IQ2_XXS)
	NumHits  uint32
	Rows     uint32 // GateUp: 640; DownAccum: 2560
	Cols     uint32 // GateUp: 2560; DownAccum: 640
}

// MatVecQ8_0_SoAShader computes MatVec on load-time repacked Q8_0 Row-SoA weights (batchT=1).
func MatVecQ8_0_SoAShader() []uint32 {
	return MatVecQ8_0_SoA_BatchShader(1)
}

// MatVecQ8_0_SoA_ZeroBarV3Shader is a zero-LDS, zero-WorkgroupBarrier, 128-bit LoadVec4U32NT Q8_0 Row-SoA MatVec
// for cols % 512 == 0 (2560, 4096, 6144, 10240) and batchT in 1..6:
//   - 8 rows/WG (4 Wave32s x 2 rows/wave), Grid = (ceil(Rows/8), 1, 1), local_size_x = 128.
//   - Each Wave32 loads 16 contiguous Q8_0 blocks (512 cols = 512B) per row via ONE 128-bit LoadVec4U32NT!
//   - Zero LDS and zero WorkgroupBarrier() -> 16 W/SM full occupancy, zero barrier stalls, X stays hot in vL1$!
//   - 0-ULP pure FP32 math (exact match vs BatchV2!).
func MatVecQ8_0_SoA_ZeroBarV3Shader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	if batchT > 6 {
		batchT = 6
	}
	const localX = 128 // 4 Wave32 subgroups x 2 rows/wave = 8 rows/WG
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	scale := kb.LoadPC(7, kb.TF32)
	accum := kb.LoadPC(8, kb.TU32)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	row0 := kb.IAdd(kb.Shl(wgX, kb.C3), kb.Shl(subID, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	rOk0 := kb.ULt(row0, rows)
	rOk1 := kb.ULt(row1, rows)
	rSafe0 := kb.Select(kb.TU32, rOk0, row0, kb.C0)
	rSafe1 := kb.Select(kb.TU32, rOk1, row1, kb.C0)
	rb0 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe0), rowBytes))
	rb1 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe1), rowBytes))
	scBuf0 := kb.U64ToBuf(kb.PtrBufU16, rb0)
	qsV4Buf0 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(rb0, scaleBytes))
	scBuf1 := kb.U64ToBuf(kb.PtrBufU16, rb1)
	qsV4Buf1 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(rb1, scaleBytes))

	bLane := kb.Shr(lane, kb.C1) // 0..15 (2 consecutive lanes share 1 Q8_0 block!)
	laneX4 := kb.Shl(lane, kb.C2)

	initAccs := make([]uint32, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}

	partials := kb.ForU32AccumNDontUnroll(kb.C0, nb, kb.C16, initAccs, func(b0 uint32, accs []uint32) []uint32 {
		scIdx := kb.IAdd(b0, bLane)
		qV4Idx := kb.IAdd(kb.Shl(b0, kb.C1), lane)
		xBase := kb.IAdd(kb.Shl(b0, kb.C3), laneX4)

		// Issue BOTH 128-bit nontemporal row loads (1024B total/wave) + fp16 scales upfront!
		d0 := kb.Select(kb.TF32, rOk0, kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf0, scIdx)), kb.CF0)
		q0 := kb.LoadVec4U32NT(qsV4Buf0, qV4Idx)
		d1 := kb.Select(kb.TF32, rOk1, kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf1, scIdx)), kb.CF0)
		q1 := kb.LoadVec4U32NT(qsV4Buf1, qV4Idx)

		s0 := make([]uint32, batchT)
		s1 := make([]uint32, batchT)
		for wIdx := uint32(0); wIdx < 4; wIdx++ {
			w0 := kb.Extract(kb.TU32, q0, wIdx)
			w1 := kb.Extract(kb.TU32, q1, wIdx)
			r0_0 := kb.S32ToF32(kb.BitFieldSExtract(w0, kb.C0, kb.C8))
			r0_1 := kb.S32ToF32(kb.BitFieldSExtract(w0, kb.C8, kb.C8))
			r0_2 := kb.S32ToF32(kb.BitFieldSExtract(w0, kb.C16, kb.C8))
			r0_3 := kb.S32ToF32(kb.BitFieldSExtract(w0, c24, kb.C8))
			r1_0 := kb.S32ToF32(kb.BitFieldSExtract(w1, kb.C0, kb.C8))
			r1_1 := kb.S32ToF32(kb.BitFieldSExtract(w1, kb.C8, kb.C8))
			r1_2 := kb.S32ToF32(kb.BitFieldSExtract(w1, kb.C16, kb.C8))
			r1_3 := kb.S32ToF32(kb.BitFieldSExtract(w1, c24, kb.C8))

			xwOff := xBase
			if wIdx > 0 {
				xwOff = kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, wIdx))
			}
			for t := 0; t < batchT; t++ {
				gx := xwOff
				if t > 0 {
					gx = kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4), xwOff)
				}
				xv := kb.LoadVec4F32(xV4Buf, gx)
				x0, x1, x2, x3 := kb.Extract(kb.TF32, xv, 0), kb.Extract(kb.TF32, xv, 1), kb.Extract(kb.TF32, xv, 2), kb.Extract(kb.TF32, xv, 3)
				p0 := kb.FMA(r0_3, x3, kb.FMA(r0_2, x2, kb.FMA(r0_1, x1, kb.FMul(r0_0, x0))))
				p1 := kb.FMA(r1_3, x3, kb.FMA(r1_2, x2, kb.FMA(r1_1, x1, kb.FMul(r1_0, x0))))
				if wIdx == 0 {
					s0[t] = p0
					s1[t] = p1
				} else {
					s0[t] = kb.FAdd(s0[t], p0)
					s1[t] = kb.FAdd(s1[t], p1)
				}
			}
		}
		outAccs := make([]uint32, 2*batchT)
		for t := 0; t < batchT; t++ {
			outAccs[t] = kb.FMA(d0, s0[t], accs[t])
			outAccs[batchT+t] = kb.FMA(d1, s1[t], accs[batchT+t])
		}
		return outAccs
	})

	for r := 0; r < 2; r++ {
		rRow := row0
		rOk := rOk0
		if r == 1 {
			rRow = row1
			rOk = rOk1
		}
		kb.If(rOk, func() {
			for t := 0; t < batchT; t++ {
				sum := kb.SubgroupFAdd(partials[r*batchT+t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					yIdx := rRow
					if t > 0 {
						yIdx = kb.IAdd(rRow, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
					}
					scaled := kb.FMul(sum, scale)
					kb.IfElse(kb.INe(accum, kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), scaled))
					}, func() {
						kb.StoreF32(yBuf, yIdx, scaled)
					})
				})
			}
		})
	}
	return kb.EndMain()
}

// MatVecQ8_0_SoA_BatchV2Shader is a 0-ULP pure-FP32, low-VGPR, shared-smemX Q8_0 Row-SoA MatVec for batchT in 1..4.
// Fixes vL1$ thrashing (40 KB X > 32 KB RDNA4 vL1$ at T=4) and boosts memory ILP:
//   - 8 rows/WG (4 Wave32s x 2 rows/wave), Grid = (ceil(Rows/8), 1, 1), local_size_x = 128.
//   - Cooperative smemX[batchT x 128 f32] (only 2 KB LDS at T=4!): 1 coalesced LoadVec4F32 per thread, ZERO global X thrashing.
//   - 2 rows in flight per wave (256B full cache-line burst) with rolled ForU32AccumNDontUnroll -> low VGPR & max occupancy!
func MatVecQ8_0_SoA_BatchV2Shader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	if batchT > 8 {
		batchT = 8
	}
	const localX = 128 // 4 Wave32 subgroups x 2 rows/wave = 8 rows/WG
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// Phase 21: 2x wider K-tile (8 Q8_0 blocks = 256 floats = 64 vec4f32 per token!) -> HALVES barriers (40->20),
	// 128-bit ds_read_b128 LoadSharedVec4F32, and 2x weight ILP (2 blocks/row in flight simultaneously)!
	smemXV4, ptrSXV4 := kb.DeclareWorkgroupVec4F32(uint32(batchT * 64))
	kb.BeginMain(localX)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	scale := kb.LoadPC(7, kb.TF32)
	accum := kb.LoadPC(8, kb.TU32)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	// 2 rows per wave (8 rows/WG), wave-uniform (SGPR!) pointers!
	row0 := kb.IAdd(kb.Shl(wgX, kb.C3), kb.Shl(subID, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	rOk0 := kb.ULt(row0, rows)
	rOk1 := kb.ULt(row1, rows)
	rSafe0 := kb.Select(kb.TU32, rOk0, row0, kb.C0)
	rSafe1 := kb.Select(kb.TU32, rOk1, row1, kb.C0)
	rb0 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe0), rowBytes))
	rb1 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe1), rowBytes))
	scBuf0 := kb.U64ToBuf(kb.PtrBufU16, rb0)
	qsBuf0 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rb0, scaleBytes))
	scBuf1 := kb.U64ToBuf(kb.PtrBufU16, rb1)
	qsBuf1 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rb1, scaleBytes))

	bLane := kb.Shr(lane, kb.C3) // 0..3
	tileV4Total := kb.M.ConstantU32(kb.TU32, uint32(batchT*64))

	initAccs := make([]uint32, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}

	partials := kb.ForU32AccumNDontUnroll(kb.C0, nb, kb.C8, initAccs, func(b0 uint32, accs []uint32) []uint32 {
		ba := kb.IAdd(b0, bLane)
		bb := kb.IAdd(ba, kb.C4)
		baOk := kb.ULt(ba, nb)
		bbOk := kb.ULt(bb, nb)
		baSafe := kb.Select(kb.TU32, baOk, ba, kb.C0)
		bbSafe := kb.Select(kb.TU32, bbOk, bb, kb.C0)
		qBase := kb.Shl(b0, kb.C3)
		qaIdx := kb.IAdd(qBase, lane)
		qbIdx := kb.IAdd(qaIdx, kb.C32)
		qaSafe := kb.Select(kb.TU32, baOk, qaIdx, kb.C0)
		qbSafe := kb.Select(kb.TU32, bbOk, qbIdx, kb.C0)

		// 1. All 128 threads cooperatively stage smemXV4[0..batchT-1, 0..63] with ZERO idle waves!
		kb.ForU32(lid, tileV4Total, c128, func(idx uint32) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gj := kb.IAdd(qBase, j)
			kb.If(kb.ULt(gj, colsV4), func() {
				kb.StoreSharedVec4F32(smemXV4, ptrSXV4, idx, kb.LoadVec4F32(xV4Buf, kb.IAdd(kb.IMul(t, colsV4), gj)))
			})
		})

		// 2. Issue ALL 4 nontemporal weight blocks (2 rows x 2 blocks = 512B/wave!) BEFORE WorkgroupBarrier!
		d0a := kb.Select(kb.TF32, kb.LogAnd(rOk0, baOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf0, baSafe)), kb.CF0)
		q0a := kb.LoadU32NT(qsBuf0, qaSafe)
		d1a := kb.Select(kb.TF32, kb.LogAnd(rOk1, baOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf1, baSafe)), kb.CF0)
		q1a := kb.LoadU32NT(qsBuf1, qaSafe)
		d0b := kb.Select(kb.TF32, kb.LogAnd(rOk0, bbOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf0, bbSafe)), kb.CF0)
		q0b := kb.LoadU32NT(qsBuf0, qbSafe)
		d1b := kb.Select(kb.TF32, kb.LogAnd(rOk1, bbOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf1, bbSafe)), kb.CF0)
		q1b := kb.LoadU32NT(qsBuf1, qbSafe)

		kb.WorkgroupBarrier()

		r0a0, r0a1, r0a2, r0a3 := kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, c24, kb.C8))
		r1a0, r1a1, r1a2, r1a3 := kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, c24, kb.C8))
		r0b0, r0b1, r0b2, r0b3 := kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, c24, kb.C8))
		r1b0, r1b1, r1b2, r1b3 := kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, c24, kb.C8))

		outAccs := make([]uint32, 2*batchT)
		for t := 0; t < batchT; t++ {
			tOff := kb.M.ConstantU32(kb.TU32, uint32(t*64))
			xva := kb.LoadSharedVec4F32(smemXV4, ptrSXV4, kb.IAdd(tOff, lane))
			xvb := kb.LoadSharedVec4F32(smemXV4, ptrSXV4, kb.IAdd(tOff, kb.IAdd(lane, kb.C32)))

			xa0, xa1, xa2, xa3 := kb.Extract(kb.TF32, xva, 0), kb.Extract(kb.TF32, xva, 1), kb.Extract(kb.TF32, xva, 2), kb.Extract(kb.TF32, xva, 3)
			xb0, xb1, xb2, xb3 := kb.Extract(kb.TF32, xvb, 0), kb.Extract(kb.TF32, xvb, 1), kb.Extract(kb.TF32, xvb, 2), kb.Extract(kb.TF32, xvb, 3)

			s0a := kb.FMA(r0a3, xa3, kb.FMA(r0a2, xa2, kb.FMA(r0a1, xa1, kb.FMul(r0a0, xa0))))
			s0b := kb.FMA(r0b3, xb3, kb.FMA(r0b2, xb2, kb.FMA(r0b1, xb1, kb.FMul(r0b0, xb0))))
			outAccs[t] = kb.FMA(d0b, s0b, kb.FMA(d0a, s0a, accs[t]))

			s1a := kb.FMA(r1a3, xa3, kb.FMA(r1a2, xa2, kb.FMA(r1a1, xa1, kb.FMul(r1a0, xa0))))
			s1b := kb.FMA(r1b3, xb3, kb.FMA(r1b2, xb2, kb.FMA(r1b1, xb1, kb.FMul(r1b0, xb0))))
			outAccs[batchT+t] = kb.FMA(d1b, s1b, kb.FMA(d1a, s1a, accs[batchT+t]))
		}
		_ = c64
		kb.WorkgroupBarrier()
		return outAccs
	})

	for r := 0; r < 2; r++ {
		rRow := row0
		rOk := rOk0
		if r == 1 {
			rRow = row1
			rOk = rOk1
		}
		kb.If(rOk, func() {
			for t := 0; t < batchT; t++ {
				sum := kb.SubgroupFAdd(partials[r*batchT+t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					yIdx := rRow
					if t > 0 {
						yIdx = kb.IAdd(rRow, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
					}
					scaled := kb.FMul(sum, scale)
					kb.IfElse(kb.INe(accum, kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), scaled))
					}, func() {
						kb.StoreF32(yBuf, yIdx, scaled)
					})
				})
			}
		})
	}
	return kb.EndMain()
}

// MatVecQ8_0_SoA_BatchShader computes Y[t, row] = scale * (W_soa[row] . X[t]) for batchT in 1..4 tokens simultaneously
// with 100% 128-BYTE CACHE-LINE COALESCING (8 lanes/block -> 4 contiguous blocks = 128 bytes per LoadU32 across Wave32)!
// Layout per row (nb = cols/32 blocks, nb*34 bytes): [0..nb*2) fp16 scales, [nb*2..nb*34) int8 qs.
func MatVecQ8_0_SoA_BatchShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128 // 4 Wave32 subgroups = 4 rows/WG
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.LoadPC(5, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		xAddr := kb.LoadPC(1, kb.TU64)
		yAddr := kb.LoadPC(2, kb.TU64)
		cols := kb.LoadPC(6, kb.TU32)
		scale := kb.LoadPC(7, kb.TF32)
		accum := kb.LoadPC(8, kb.TU32)

		c34 := kb.M.ConstantU32(kb.TU32, 34)
		c24 := kb.M.ConstantU32(kb.TU32, 24)
		nb := kb.Shr(cols, kb.C5)
		colsV4 := kb.Shr(cols, kb.C2)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

		tColsOff := make([]uint32, batchT)
		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
			if t > 0 {
				tColsOff[t] = kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4)
			}
		}

		// 100%-COALESCED 128B MAPPING:
		// 32 lanes = 4 contiguous blocks (bOff = lane >> 3 in 0..3) x 8 words/block (wOff = lane & 7 in 0..7)!
		// Lane l reads qsU32Buf[bBase*8 + l] -> EXACT 128-byte contiguous GDDR6 cache line per LoadU32!
		bLane := kb.Shr(lane, kb.C3)    // 0..3
		wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

		partials := kb.ForU32AccumN(bLane, nb, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk) // b*8 + wInBlk == (bBase*8 + lane), 100% contiguous!
			qWord := kb.LoadU32(qsU32Buf, idx)
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, tColsOff[t])
				}
				xv := kb.LoadVec4F32(xV4Buf, xIdx)
				bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
				bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
				outAccs[t] = kb.FMA(d, bs, accs[t])
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			cT := kb.M.ConstantU32(kb.TU32, uint32(t))
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(cT, rows))
				}
				scaled := kb.FMul(sum, scale)
				kb.If(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), scaled))
				})
				kb.If(kb.IEq(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, scaled)
				})
			})
		}
	})
	return kb.EndMain()
}

// MatVecQ6_K_FastShader uses LDS-staged 100%-coalesced 32-bit loads (4 u32 loads/lane = 420 B = 2 blocks) + FMA!
// Every Q6_K matrix in Qwen3.8-Flash-Next has even nb (cols in {2560, 6144, 10240} -> nb in {10, 24, 40}),
// so every pair of blocks (420 bytes = 105 uint32 words) is strictly 4-byte aligned!
// Grid = (ceil(Rows/4), 1, 1), local_size_x = 128 (4 Wave32 subgroups = 4 rows/WG).
func MatVecQ6_K_FastShader() []uint32 {
	return MatVecQ6_K_BatchShader(1)
}

// MatVecQ6_K_BatchShader computes Y[t, row] = scale * (W[row] . X[t]) for batchT in 1..4 tokens simultaneously
// with ONE single coalesced pass over W! (For T >= 5, use MatVecQ6_K_CoopFP16V2Shader.)
// PushConst: same MatVecPushConst (Scale=scale, Accum=accum; X is [batchT, cols], Y is [batchT, rows]).
func MatVecQ6_K_BatchShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128 // 4 Wave32 subgroups = 4 rows/WG
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// 4 Wave32s x 108 u32s = 432 u32s = 1,728 bytes LDS (16 W/SM, ZERO WorkgroupBarriers, 4-VGPR pipelined LoadU32NT!)
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 108)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vW0 := kb.M.NewID()
	vW1 := kb.M.NewID()
	vW2 := kb.M.NewID()
	vW3 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vW0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnU32, vW1, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnU32, vW2, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnU32, vW3, StorageFunction)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.LoadPC(5, kb.TU32)
	rOk := kb.ULt(row, rows)

	kb.If(rOk, func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		xAddr := kb.LoadPC(1, kb.TU64)
		yAddr := kb.LoadPC(2, kb.TU64)
		cols := kb.LoadPC(6, kb.TU32)
		scale := kb.LoadPC(7, kb.TF32)
		accum := kb.LoadPC(8, kb.TU32)

		c9 := kb.M.ConstantU32(kb.TU32, 9)
		c105 := kb.M.ConstantU32(kb.TU32, 105)
		c108 := kb.M.ConstantU32(kb.TU32, 108)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c96 := kb.M.ConstantU32(kb.TU32, 96)
		c210 := kb.M.ConstantU32(kb.TU32, 210)
		c52 := kb.M.ConstantU32(kb.TU32, 52)
		c104 := kb.M.ConstantU32(kb.TU32, 104)
		c192 := kb.M.ConstantU32(kb.TU32, 192)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
		cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)
		cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

		nb := kb.Shr(cols, kb.C8)
		nPairs := kb.Shr(nb, kb.C1) // nb / 2 (always exact for cols in {2560, 6144, 10240})
		rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c210))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wRowU32 := kb.U64ToBuf(kb.PtrBufU32, rowBase)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
		colsV4 := kb.Shr(cols, kb.C2)

		subBase := kb.IMul(subID, c108)

		// Lane mapping within 2-block pair (32 lanes = 2 blocks x 16 lanes/block):
		bLane := kb.Shr(lane, kb.C4)                          // 0 (even block @ byte 0) or 1 (odd block @ byte 210)
		isOdd := kb.INe(bLane, kb.C0)
		half := kb.BitAnd(kb.Shr(lane, kb.C3), kb.C1)         // 0 or 1
		g4 := kb.BitAnd(lane, kb.C7)                          // 0..7
		is := kb.Shr(g4, kb.C2)                               // 0 or 1
		// Byte offsets within a 210-byte block (all multiples of 4 except sc which is 1-byte):
		qlByteOff := kb.IAdd(kb.Shl(half, kb.C6), kb.Shl(g4, kb.C2))                 // half*64 + g4*4
		qhByteOff := kb.IAdd(c128, kb.IAdd(kb.Shl(half, kb.C5), kb.Shl(g4, kb.C2))) // 128 + half*32 + g4*4
		scByteOff := kb.IAdd(c192, kb.IAdd(kb.Shl(half, kb.C3), is))                // 192 + half*8 + is (we need sc+0, sc+2, sc+4, sc+6)
		xV4Half := kb.IAdd(kb.Shl(half, kb.C5), g4)                                 // half*32 + g4

		// Read 4 bytes from smemW starting at (bLane*210 + byteOff), where byteOff is 4-byte aligned!
		// Even bLane: byteOff/4 is exact word. Odd bLane: (210+byteOff) is 2 mod 4 -> (w0>>16)|(w1<<16).
		readPairU32 := func(byteOff uint32) uint32 {
			effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
			wIdx := kb.IAdd(subBase, kb.Shr(effByte, kb.C2))
			w0 := kb.LoadSharedU32(smemW, ptrSmemW, wIdx)
			w1 := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(wIdx, kb.C1))
			oddVal := kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16))
			return kb.Select(kb.TU32, isOdd, oddVal, w0)
		}
		// Read 1 signed byte from smemW at (bLane*210 + byteOff) as F32.
		readPairS8F32 := func(byteOff uint32) uint32 {
			effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
			w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(effByte, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(effByte, kb.C3), kb.C3) // (effByte & 3) * 8
			return kb.S32ToF32(kb.BitFieldSExtract(w, bitOff, kb.C8))
		}

		tColsOff := make([]uint32, batchT)
		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
			if t > 0 {
				tColsOff[t] = kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4)
			}
		}

		// 4-VGPR software-pipelined LoadU32NT prefetch for ALL batchT (16 W/SM, ZERO WorkgroupBarriers!)
		var partials []uint32
		evalBody := func(p uint32, accs []uint32) []uint32 {
			w0 := kb.M.NewID()
			w1 := kb.M.NewID()
			w2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, w0, vW0)
			kb.M.Op(OpLoad, kb.TU32, w1, vW1)
			kb.M.Op(OpLoad, kb.TU32, w2, vW2)
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), w0)
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), w1)
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, c64)), w2)
			kb.If(kb.ULt(lane, c9), func() {
				w3 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, w3, vW3)
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, c96)), w3)
			})
			kb.SubgroupBarrier()
			nextP := kb.IAdd(p, kb.C1)
			kb.If(kb.ULt(nextP, nPairs), func() {
				pBase := kb.IMul(nextP, c105)
				kb.M.Op(OpStore, vW0, kb.LoadU32NT(wRowU32, kb.IAdd(pBase, lane)))
				kb.M.Op(OpStore, vW1, kb.LoadU32NT(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, kb.C32))))
				kb.M.Op(OpStore, vW2, kb.LoadU32NT(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, c64))))
				kb.If(kb.ULt(lane, c9), func() {
					kb.M.Op(OpStore, vW3, kb.LoadU32NT(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, c96))))
				})
			})

			// Decode d (fp16): even at word 52 low16, odd at word 104 high16
			dEven := kb.BitAnd(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, c52)), cFFFF)
			dOdd := kb.Shr(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, c104)), kb.C16)
			d := kb.UnpackFP16Low(kb.Select(kb.TU32, isOdd, dOdd, dEven))

			sc0 := kb.FMul(d, readPairS8F32(scByteOff))
			sc2 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C2)))
			sc4 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C4)))
			sc6 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C6)))

			ql0W := readPairU32(qlByteOff)
			ql32W := readPairU32(kb.IAdd(qlByteOff, kb.C32))
			qhW := readPairU32(qhByteOff)

			// Unpack 16 weights (4x4) ONCE in registers, then multiply against all batchT tokens!
			var q1, q2, q3, q4 [4]uint32
			for k := uint32(0); k < 4; k++ {
				sh := kb.M.ConstantU32(kb.TU32, k*8)
				ql0 := kb.BitFieldUExtract(ql0W, sh, kb.C8)
				ql32 := kb.BitFieldUExtract(ql32W, sh, kb.C8)
				qhB := kb.BitFieldUExtract(qhW, sh, kb.C8)

				q1[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4))), cf32)
				q2[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql32, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4))), cf32)
				q3[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4))), cf32)
				q4[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql32, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4))), cf32)
			}

			b := kb.IAdd(kb.Shl(p, kb.C1), bLane)
			xBlockV4 := kb.IAdd(kb.Shl(b, kb.C6), xV4Half) // b*64 + half*32 + g4

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xBaseV4 := xBlockV4
				if t > 0 {
					xBaseV4 = kb.IAdd(xBlockV4, tColsOff[t])
				}
				xv0 := kb.LoadVec4F32(xV4Buf, xBaseV4)
				xv2 := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.C8))
				xv4 := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.C16))
				xv6 := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, 24)))

				var s0, s2, s4, s6 uint32 = kb.CF0, kb.CF0, kb.CF0, kb.CF0
				for k := uint32(0); k < 4; k++ {
					s0 = kb.FMA(q1[k], kb.Extract(kb.TF32, xv0, k), s0)
					s2 = kb.FMA(q2[k], kb.Extract(kb.TF32, xv2, k), s2)
					s4 = kb.FMA(q3[k], kb.Extract(kb.TF32, xv4, k), s4)
					s6 = kb.FMA(q4[k], kb.Extract(kb.TF32, xv6, k), s6)
				}
				acc := kb.FMA(sc0, s0, accs[t])
				acc = kb.FMA(sc2, s2, acc)
				acc = kb.FMA(sc4, s4, acc)
				acc = kb.FMA(sc6, s6, acc)
				outAccs[t] = acc
			}
			return outAccs
		}
		kb.M.Op(OpStore, vW0, kb.LoadU32NT(wRowU32, lane))
		kb.M.Op(OpStore, vW1, kb.LoadU32NT(wRowU32, kb.IAdd(lane, kb.C32)))
		kb.M.Op(OpStore, vW2, kb.LoadU32NT(wRowU32, kb.IAdd(lane, c64)))
		kb.If(kb.ULt(lane, c9), func() {
			kb.M.Op(OpStore, vW3, kb.LoadU32NT(wRowU32, kb.IAdd(lane, c96)))
		})
		partials = kb.ForU32AccumNDontUnroll(kb.C0, nPairs, kb.C1, initAccs, evalBody)

		for t := 0; t < batchT; t++ {
			cT := kb.M.ConstantU32(kb.TU32, uint32(t))
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(cT, rows))
				}
				scaled := kb.FMul(sum, scale)
				kb.If(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), scaled))
				})
				kb.If(kb.IEq(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, scaled)
				})
			})
		}
	})
	return kb.EndMain()
}

// MultiExpertGateUpSwiGLUShader fuses gate + up + SwiGLU across ALL NumHits VRAM-hit experts in ONE dispatch!
// Uses LDS-staged 100%-coalesced 32-bit global loads (2 blocks per iter = 33 or 41 u32s = 2 loads/lane) + shared x loads + FMA!
// Grid = (Rows/4, NumHits, 1), local_size_x = 128 (4 Wave32 subgroups = 4 rows/WG).
// Supports IQ2_XXS (8 layers) and IQ2_S (40 layers).
func MultiExpertGateUpSwiGLUShader(gateType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// 4 Wave32s x 44 u32s = 176 u32s = 704 bytes LDS (holds 2 blocks of IQ2_S [41 u32] or IQ2_XXS [33 u32])
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 44)
	kb.BeginMain(localX)

	wgX := kb.WGIdX()
	hitIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	numHits := kb.LoadPC(5, kb.TU32)
	rows := kb.LoadPC(6, kb.TU32)
	cols := kb.LoadPC(7, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		kb.If(kb.ULt(hitIdx, numHits), func() {
			planU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(0, kb.TU64))
			xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
			lutAddr := kb.LoadPC(3, kb.TU64)
			lut2Addr := kb.LoadPC(4, kb.TU64)

			pBase := kb.Shl(hitIdx, kb.C2)
			gBaseAddr := kb.LoadU64(planU64, pBase)
			uBaseAddr := kb.LoadU64(planU64, kb.IAdd(pBase, kb.C1))

			row64 := kb.U32ToU64(row)
			nb := kb.Shr(cols, kb.C8) // cols / 256 (always 10 -> 5 pairs)
			nPairs := kb.Shr(nb, kb.C1)
			ib32 := kb.Shr(lane, kb.C2)
			l := kb.BitAnd(lane, kb.C3)
			xLaneV4 := kb.Shl(lane, kb.C1) // lane * 2 vec4s (= lane * 8 floats)
			cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
			c44 := kb.M.ConstantU32(kb.TU32, 44)
			subBase := kb.IMul(subID, c44)

			// Helper: read 1 byte / 2 bytes / 4 bytes from smemW[subBase...] at byteOff
			smemU8 := func(byteOff uint32) uint32 {
				w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
				bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
				return kb.BitFieldUExtract(w, bitOff, kb.C8)
			}
			smemU16 := func(byteOff uint32) uint32 {
				// byteOff is always 2-byte aligned (block size 66 or 82 is even)
				w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
				bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3) // 0 or 16
				return kb.BitFieldUExtract(w, bitOff, kb.C16)
			}
			smemU32Unaligned2 := func(byteOff uint32) uint32 {
				wIdx := kb.IAdd(subBase, kb.Shr(byteOff, kb.C2))
				w0 := kb.LoadSharedU32(smemW, ptrSmemW, wIdx)
				w1 := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(wIdx, kb.C1))
				isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
				return kb.Select(kb.TU32, isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
			}

			var pairWords uint32
			var blkBytes uint32
			if gateType == gguf.TypeIQ2_XXS {
				pairWords = 33 // 132 bytes = 2 x 66 B
				blkBytes = 66
			} else {
				pairWords = 41 // 164 bytes = 2 x 82 B
				blkBytes = 82
			}
			cPairW := kb.M.ConstantU32(kb.TU32, pairWords)
			cRemW := kb.M.ConstantU32(kb.TU32, pairWords-32)
			cBlkB := kb.M.ConstantU32(kb.TU32, blkBytes)

			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(cBlkB))
			gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
			uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))
			gridBuf := kb.U64ToBuf(kb.PtrBufU64, lutAddr)
			signsBuf := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)

			// Evaluate one block at smem byte offset bOff against already-loaded (xv0, xv1)
			evalBlock := func(bOff, xv0, xv1 uint32) uint32 {
				d := kb.UnpackFP16Low(smemU16(bOff))
				var db, gIdx, sgn uint32
				if gateType == gguf.TypeIQ2_XXS {
					c28 := kb.M.ConstantU32(kb.TU32, 28)
					c127 := kb.M.ConstantU32(kb.TU32, 127)
					subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
					gIdx = smemU8(kb.IAdd(subOff, l))
					aux1 := smemU32Unaligned2(kb.IAdd(subOff, kb.C4))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, c28)))), kb.CFQuarter)
					sgn = kb.LoadU8AsU32(signsBuf, kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), c127))
				} else {
					c34 := kb.M.ConstantU32(kb.TU32, 34)
					c66 := kb.M.ConstantU32(kb.TU32, 66)
					c74 := kb.M.ConstantU32(kb.TU32, 74)
					c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
					c300 := kb.M.ConstantU32(kb.TU32, 0x300)
					qsB := smemU8(kb.IAdd(bOff, kb.IAdd(kb.C2, lane)))
					sgn = smemU8(kb.IAdd(bOff, kb.IAdd(c34, lane)))
					qhB := smemU8(kb.IAdd(bOff, kb.IAdd(c66, ib32)))
					scB := smemU8(kb.IAdd(bOff, kb.IAdd(c74, ib32)))
					isHiHalf := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
					scNib := kb.Select(kb.TU32, isHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, c0F))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
					qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
					gIdx = kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), c300))
				}
				grid64 := kb.LoadU64(gridBuf, gIdx)
				s8 := kb.CF0
				for j := uint32(0); j < 8; j++ {
					c8j := kb.U32ToU64(kb.M.ConstantU32(kb.TU32, j*8))
					magF := kb.U32ToF32(kb.BitAnd(kb.U64ToU32(kb.ShrU64(grid64, c8j)), cFF))
					bit := kb.INe(kb.BitAnd(sgn, kb.M.ConstantU32(kb.TU32, 1<<j)), kb.C0)
					sm := kb.Select(kb.TF32, bit, kb.FNeg(magF), magF)
					xv := xv0
					if j >= 4 {
						xv = xv1
					}
					s8 = kb.FMA(sm, kb.Extract(kb.TF32, xv, j&3), s8)
				}
				return kb.FMul(db, s8)
			}

			loadPair := func(wBuf, p uint32) {
				wOff := kb.IMul(p, cPairW)
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), kb.LoadU32(wBuf, kb.IAdd(wOff, lane)))
				kb.If(kb.ULt(lane, cRemW), func() {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadU32(wBuf, kb.IAdd(wOff, kb.IAdd(lane, kb.C32))))
				})
				kb.SubgroupBarrier()
			}

			accs := kb.ForU32AccumN(kb.C0, nPairs, kb.C1, []uint32{kb.CF0, kb.CF0}, func(p uint32, a []uint32) []uint32 {
				b0 := kb.Shl(p, kb.C1)
				x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
				x1Idx := kb.IAdd(x0Idx, kb.M.ConstantU32(kb.TU32, 64))
				xv00 := kb.LoadVec4F32(xV4Buf, x0Idx)
				xv01 := kb.LoadVec4F32(xV4Buf, kb.IAdd(x0Idx, kb.C1))
				xv10 := kb.LoadVec4F32(xV4Buf, x1Idx)
				xv11 := kb.LoadVec4F32(xV4Buf, kb.IAdd(x1Idx, kb.C1))

				loadPair(gU32, p)
				gAcc := kb.FAdd(a[0], kb.FAdd(evalBlock(kb.C0, xv00, xv01), evalBlock(cBlkB, xv10, xv11)))

				loadPair(uU32, p)
				uAcc := kb.FAdd(a[1], kb.FAdd(evalBlock(kb.C0, xv00, xv01), evalBlock(cBlkB, xv10, xv11)))

				return []uint32{gAcc, uAcc}
			})

			gSum := kb.SubgroupFAdd(accs[0])
			uSum := kb.SubgroupFAdd(accs[1])
			kb.If(kb.IEq(lane, kb.C0), func() {
				outIdx := kb.IAdd(kb.IMul(hitIdx, rows), row)
				kb.StoreF32(outBuf, outIdx, kb.FMul(kb.SiLU(gSum), uSum))
			})
		})
	})
	return kb.EndMain()
}

// MultiExpertDownAccumShader computes sum_{h=0..NumHits-1} weight[h] * (down_h @ expHid[h]) and adds into OutAddr (prevOut)
// in ONE SINGLE DISPATCH using LDS-staged 100%-coalesced 32-bit global loads, zero idle lanes, vec4 x loads, and FMA!
// Grid = (Rows/4, 1, 1), local_size_x = 128.
// Supports IQ4_NL (24 layers), Q2_0 (23 layers), and Q5_0 (Layer 4).
func MultiExpertDownAccumShader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// Max row size for cols=640: IQ4_NL=90 u32, Q2_0=45 u32, Q5_0=110 u32 -> 112 u32/sub = 448 u32 = 1.79 KB LDS!
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 112)
	smemLut, ptrSmemLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	numHits := kb.LoadPC(5, kb.TU32)
	rows := kb.LoadPC(6, kb.TU32)
	cols := kb.LoadPC(7, kb.TU32)

	// Load IQ4_NL 16-entry LUT into LDS once per workgroup
	if downType == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(3, kb.TU64))
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSmemLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(row, rows), func() {
		planAddr := kb.LoadPC(0, kb.TU64)
		planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
		planF32 := kb.U64ToBuf(kb.PtrBufF32, planAddr)
		hidBaseAddr := kb.LoadPC(1, kb.TU64)
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		row64 := kb.U32ToU64(row)
		c112 := kb.M.ConstantU32(kb.TU32, 112)
		subBase := kb.IMul(subID, c112)

		smemU16 := func(byteOff uint32) uint32 {
			w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C16)
		}
		smemU32Unaligned2 := func(byteOff uint32) uint32 {
			wIdx := kb.IAdd(subBase, kb.Shr(byteOff, kb.C2))
			w0 := kb.LoadSharedU32(smemW, ptrSmemW, wIdx)
			w1 := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(wIdx, kb.C1))
			isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
			return kb.Select(kb.TU32, isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
		}

		totalAcc := kb.ForU32Accum(kb.C0, numHits, kb.C1, kb.CF0, func(h, accH uint32) uint32 {
			pBase64 := kb.Shl(h, kb.C2)
			dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
			wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
			xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
			xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)

			var dotPart uint32
			switch downType {
			case gguf.TypeIQ4_NL:
				// cols=640 -> nb=20 blocks -> 360 bytes = 90 u32 words -> 3 coalesced u32 loads/lane!
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
				nb := kb.Shr(cols, kb.C5)
				rowBytesU32 := kb.IMul(nb, c18)
				rowWords := kb.Shr(rowBytesU32, kb.C2)
				wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dAddr, kb.IMulU64(row64, kb.U32ToU64(rowBytesU32))))
				kb.ForU32(lane, rowWords, kb.C32, func(wi uint32) {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
				})
				kb.SubgroupBarrier()

				// 20 blocks x 4 chunks (4 qs-bytes each) = 80 chunks across 32 lanes (zero idle lanes!)
				nChunks := kb.Shl(nb, kb.C2)
				dotPart = kb.ForU32Accum(lane, nChunks, kb.C32, kb.CF0, func(c, acc uint32) uint32 {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c18)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4) // b*8 + q4
					xvLo := kb.LoadVec4F32(xV4Buf, xBaseV4)
					xvHi := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.C4))
					bs := kb.CF0
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						v0 := kb.LoadSharedF32(smemLut, ptrSmemLut, kb.BitAnd(qb, c0F))
						v1 := kb.LoadSharedF32(smemLut, ptrSmemLut, kb.Shr(qb, kb.C4))
						bs = kb.FMA(v0, kb.Extract(kb.TF32, xvLo, k), bs)
						bs = kb.FMA(v1, kb.Extract(kb.TF32, xvHi, k), bs)
					}
					return kb.FMA(d, bs, acc)
				})

			case gguf.TypeQ2_0:
				// cols=640 -> nb=10 blocks -> 180 bytes = 45 u32 words -> 2 coalesced u32 loads/lane!
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				nb := kb.Shr(cols, kb.C6)
				rowBytesU32 := kb.IMul(nb, c18)
				rowWords := kb.Shr(rowBytesU32, kb.C2)
				wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dAddr, kb.IMulU64(row64, kb.U32ToU64(rowBytesU32))))
				kb.ForU32(lane, rowWords, kb.C32, func(wi uint32) {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
				})
				kb.SubgroupBarrier()

				// 10 blocks x 4 chunks (4 qs-bytes = 16 elems = 4 vec4s each) = 40 chunks across 32 lanes!
				nChunks := kb.Shl(nb, kb.C2)
				dotPart = kb.ForU32Accum(lane, nChunks, kb.C32, kb.CF0, func(c, acc uint32) uint32 {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c18)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C4), kb.Shl(q4, kb.C2)) // b*16 + q4*4
					bs := kb.CF0
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						xv := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, k)))
						q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
						q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
						q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
						q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
						bs = kb.FMA(q0, kb.Extract(kb.TF32, xv, 0), bs)
						bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
						bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
						bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
					}
					return kb.FMA(d, bs, acc)
				})

			case gguf.TypeQ5_0:
				// cols=640 -> nb=20 blocks -> 440 bytes = 110 u32 words -> 4 coalesced u32 loads/lane!
				c22 := kb.M.ConstantU32(kb.TU32, 22)
				c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
				cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
				nb := kb.Shr(cols, kb.C5)
				rowBytesU32 := kb.IMul(nb, c22)
				rowWords := kb.Shr(rowBytesU32, kb.C2)
				wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dAddr, kb.IMulU64(row64, kb.U32ToU64(rowBytesU32))))
				kb.ForU32(lane, rowWords, kb.C32, func(wi uint32) {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
				})
				kb.SubgroupBarrier()

				nChunks := kb.Shl(nb, kb.C2)
				dotPart = kb.ForU32Accum(lane, nChunks, kb.C32, kb.CF0, func(c, acc uint32) uint32 {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c22)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					xvLo := kb.LoadVec4F32(xV4Buf, xBaseV4)
					xvHi := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.C4))
					jBase := kb.Shl(q4, kb.C2)
					bs := kb.CF0
					for k := uint32(0); k < 4; k++ {
						j := kb.IAdd(jBase, kb.M.ConstantU32(kb.TU32, k))
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, j), kb.C1), kb.C4)
						xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(j, kb.C16)), kb.C1), kb.C4)
						q0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
						q1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
						bs = kb.FMA(q0, kb.Extract(kb.TF32, xvLo, k), bs)
						bs = kb.FMA(q1, kb.Extract(kb.TF32, xvHi, k), bs)
					}
					return kb.FMA(d, bs, acc)
				})
			}

			return kb.FMA(wF32, dotPart, accH)
		})

		sum := kb.SubgroupFAdd(totalAcc)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(outBuf, row, kb.FAdd(kb.LoadF32(outBuf, row), sum))
		})
	})
	return kb.EndMain()
}

// ZeroBufShader zeroes Count float32s at AAddr (ElemPushConst: AAddr, Count). LocalX=256.
func ZeroBufShader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	i := kb.GIdX()
	cnt := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(i, cnt), func() {
		buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		kb.StoreF32(buf, i, kb.CF0)
	})
	return kb.EndMain()
}

// MTPFuseRShader computes C[tok*4*D + c*D + d] = A[tok*D + d] + B[tok*4*D + c*D + d] for c in 0..3, d in 0..D-1
// (ElemPushConst: A=embProj, B=hidProj, C=R, Count=D).
// Grid = (ceil(4*D/128), T, 1), local_size_x = 128.
func MTPFuseRShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	idx := kb.GIdX()
	tok := kb.WGIdY()
	D := kb.LoadPC(3, kb.TU32)
	hcd := kb.Shl(D, kb.C2)
	kb.If(kb.ULt(idx, hcd), func() {
		embBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		hidBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		rBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		d := kb.UMod(idx, D)
		embIdx := kb.IAdd(kb.IMul(tok, D), d)
		rIdx := kb.IAdd(kb.IMul(tok, hcd), idx)
		kb.StoreF32(rBuf, rIdx, kb.FAdd(kb.LoadF32(embBuf, embIdx), kb.LoadF32(hidBuf, rIdx)))
	})
	return kb.EndMain()
}

// MatVecQ8_0_SoA_SmallRowsBatchShader uses 1 WG (256 threads = 8 Wave32s) per output row for small-row Q8_0 SoA matrices
// (hc_attn_down, hc_ffn_down, output_hc_down [320 x 10240]), achieving 320 WGs across 64 CUs with 100% 128B coalescing!
// Grid = (Rows, 1, 1), local_size_x = 256.
func MatVecQ8_0_SoA_SmallRowsBatchShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 256 // 8 Wave32 subgroups per row!
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(uint32(8 * batchT))
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(5, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		xAddr := kb.LoadPC(1, kb.TU64)
		yAddr := kb.LoadPC(2, kb.TU64)
		cols := kb.LoadPC(6, kb.TU32)
		scale := kb.LoadPC(7, kb.TF32)
		accum := kb.LoadPC(8, kb.TU32)

		c34 := kb.M.ConstantU32(kb.TU32, 34)
		c24 := kb.M.ConstantU32(kb.TU32, 24)
		nb := kb.Shr(cols, kb.C5)
		colsV4 := kb.Shr(cols, kb.C2)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}

		// 256 threads = 32 contiguous Q8_0 blocks (8 threads/block) per step -> 1,024 B contiguous GDDR6 bursts!
		bInit := kb.Shr(lid, kb.C3)     // 0..31
		wInBlk := kb.BitAnd(lid, kb.C7) // 0..7

		partials := kb.ForU32AccumN(bInit, nb, kb.C32, initAccs, func(b uint32, accs []uint32) []uint32 {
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
				xv := kb.LoadVec4F32(xV4Buf, xIdx)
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
				kb.StoreSharedF32(smem, ptrSmem, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t*8)), subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				base := uint32(t * 8)
				tot := kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, base))
				for s := uint32(1); s < 8; s++ {
					tot = kb.FAdd(tot, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, base+s)))
				}
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
				}
				scaled := kb.FMul(tot, scale)
				kb.If(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), scaled))
				})
				kb.If(kb.IEq(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, scaled)
				})
			}
		})
	})
	return kb.EndMain()
}

// MTPRouterTop10PushConst is the push constant block for MTPRouterTop10Shader (single-submit 100%-GPU MTP routing!).
type MTPRouterTop10PushConst struct {
	RouterAddr   uint64 // [512] f32 router logits
	XAddr        uint64 // [D] f32 input x
	ShGateWAddr  uint64 // [D] f32 ffn_gate_inp_shexp
	PlanAddr     uint64 // [10] BatchHitPlanEntry (32 B each)
	RangesAddr   uint64 // [1] BatchTokenRange (16 B)
	ExpGateUpBDA uint64 // base BDA of MTP 512 Q2_0 gate_up_proj
	ExpDownBDA   uint64 // base BDA of MTP 512 Q2_0 down_proj
	ExpGUStride  uint64 // bytes per expert in gate_up_proj
	ExpUpOff     uint64 // byte offset of up within gate_up_proj
	ExpDnStride  uint64 // bytes per expert in down_proj
	D            uint32
	Pad          uint32
}

// MTPRouterTop10Shader computes Top-10 experts (exact tie-break: lower ID), renormalized softmax weights,
// shared expert sigmoid gate (dot(ShGateW, X)), and directly populates BatchHitPlanEntry[0..9] + BatchTokenRange[0]
// on GPU, fusing MTP.Step() from 2 GPU submits into 1 SINGLE GPU submit!
// Grid = (1, 1, 1), local_size_x = 256.
func MTPRouterTop10Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemLogits, ptrLogits := kb.DeclareWorkgroupF32(512)
	smemMaxV, ptrMaxV := kb.DeclareWorkgroupF32(256)
	smemMaxI, ptrMaxI := kb.DeclareWorkgroupU32(256)
	smemTopV, ptrTopV := kb.DeclareWorkgroupF32(10)
	smemTopI, ptrTopI := kb.DeclareWorkgroupU32(10)
	smemDot, ptrDot := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	routerBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	shWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	planAddr := kb.LoadPC(3, kb.TU64)
	rangesAddr := kb.LoadPC(4, kb.TU64)
	expGUBDA := kb.LoadPC(5, kb.TU64)
	expDnBDA := kb.LoadPC(6, kb.TU64)
	expGUStride := kb.LoadPC(7, kb.TU64)
	expUpOff := kb.LoadPC(8, kb.TU64)
	expDnStride := kb.LoadPC(9, kb.TU64)
	D := kb.LoadPC(10, kb.TU32)

	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// 1. Load 512 router logits into LDS (2 per thread) + compute shared expert gate dot(ShGateW, X) in parallel!
	kb.StoreSharedF32(smemLogits, ptrLogits, lid, kb.LoadF32(routerBuf, lid))
	lid256 := kb.IAdd(lid, c256)
	kb.StoreSharedF32(smemLogits, ptrLogits, lid256, kb.LoadF32(routerBuf, lid256))

	dotPart := kb.ForU32Accum(lid, D, c256, kb.CF0, func(i, acc uint32) uint32 {
		return kb.FMA(kb.LoadF32(shWBuf, i), kb.LoadF32(xBuf, i), acc)
	})
	dotSub := kb.SubgroupFAdd(dotPart)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemDot, ptrDot, subID, dotSub)
	})
	kb.WorkgroupBarrier()

	// 2. 10 rounds of parallel workgroup argmax over smemLogits[0..511] (exact lower-ID tie-break)
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	kb.ForU32(kb.C0, c10, kb.C1, func(k uint32) {
		v0 := kb.LoadSharedF32(smemLogits, ptrLogits, lid)
		v1 := kb.LoadSharedF32(smemLogits, ptrLogits, lid256)
		take1 := kb.FGt(v1, v0) // strictly greater -> lower ID (lid) wins ties!
		kb.StoreSharedF32(smemMaxV, ptrMaxV, lid, kb.Select(kb.TF32, take1, v1, v0))
		kb.StoreSharedU32(smemMaxI, ptrMaxI, lid, kb.Select(kb.TU32, take1, lid256, lid))
		kb.WorkgroupBarrier()

		for stride := uint32(128); stride >= 1; stride >>= 1 {
			cS := kb.M.ConstantU32(kb.TU32, stride)
			kb.If(kb.ULt(lid, cS), func() {
				aV := kb.LoadSharedF32(smemMaxV, ptrMaxV, lid)
				aI := kb.LoadSharedU32(smemMaxI, ptrMaxI, lid)
				oIdx := kb.IAdd(lid, cS)
				bV := kb.LoadSharedF32(smemMaxV, ptrMaxV, oIdx)
				bI := kb.LoadSharedU32(smemMaxI, ptrMaxI, oIdx)
				bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
				kb.StoreSharedF32(smemMaxV, ptrMaxV, lid, kb.Select(kb.TF32, bWins, bV, aV))
				kb.StoreSharedU32(smemMaxI, ptrMaxI, lid, kb.Select(kb.TU32, bWins, bI, aI))
			})
			kb.WorkgroupBarrier()
		}
		kb.If(kb.IEq(lid, kb.C0), func() {
			winV := kb.LoadSharedF32(smemMaxV, ptrMaxV, kb.C0)
			winI := kb.LoadSharedU32(smemMaxI, ptrMaxI, kb.C0)
			kb.StoreSharedF32(smemTopV, ptrTopV, k, winV)
			kb.StoreSharedU32(smemTopI, ptrTopI, k, winI)
			kb.StoreSharedF32(smemLogits, ptrLogits, winI, cNegInf)
		})
		kb.WorkgroupBarrier()
	})

	// 3. Thread 0 writes normalized Top-10 weights into BatchHitPlanEntry[0..9] + SharedScale into BatchTokenRange[0]!
	kb.If(kb.IEq(lid, kb.C0), func() {
		planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
		planF32 := kb.U64ToBuf(kb.PtrBufF32, planAddr)
		planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
		rangesU32 := kb.U64ToBuf(kb.PtrBufU32, rangesAddr)
		rangesF32 := kb.U64ToBuf(kb.PtrBufF32, rangesAddr)

		maxR := kb.LoadSharedF32(smemTopV, ptrTopV, kb.C0)
		var exps [10]uint32
		sumExp := kb.CF0
		for k := uint32(0); k < 10; k++ {
			ck := kb.M.ConstantU32(kb.TU32, k)
			ev := kb.Exp(kb.FSub(kb.LoadSharedF32(smemTopV, ptrTopV, ck), maxR))
			exps[k] = ev
			sumExp = kb.FAdd(sumExp, ev)
		}
		invSum := kb.FDiv(kb.CF1, sumExp)
		for k := uint32(0); k < 10; k++ {
			ck := kb.M.ConstantU32(kb.TU32, k)
			eid := kb.U32ToU64(kb.LoadSharedU32(smemTopI, ptrTopI, ck))
			gBase := kb.IAddU64(expGUBDA, kb.IMulU64(eid, expGUStride))
			uBase := kb.IAddU64(gBase, expUpOff)
			dBase := kb.IAddU64(expDnBDA, kb.IMulU64(eid, expDnStride))
			p64 := kb.M.ConstantU32(kb.TU32, k*4)
			p32 := kb.M.ConstantU32(kb.TU32, k*8)
			kb.StoreU64(planU64, p64, gBase)
			kb.StoreU64(planU64, kb.IAdd(p64, kb.C1), uBase)
			kb.StoreU64(planU64, kb.IAdd(p64, kb.C2), dBase)
			kb.StoreF32(planF32, kb.IAdd(p32, kb.M.ConstantU32(kb.TU32, 6)), kb.FMul(exps[k], invSum))
			kb.StoreU32(planU32, kb.IAdd(p32, kb.C7), kb.C0)
		}

		// Sum the 8 subgroup partials for shared expert gate
		sgDot := kb.LoadSharedF32(smemDot, ptrDot, kb.C0)
		for s := uint32(1); s < 8; s++ {
			sgDot = kb.FAdd(sgDot, kb.LoadSharedF32(smemDot, ptrDot, kb.M.ConstantU32(kb.TU32, s)))
		}
		sg := kb.Sigmoid(sgDot)
		kb.StoreU32(rangesU32, kb.C0, kb.C0)
		kb.StoreU32(rangesU32, kb.C1, c10)
		kb.StoreF32(rangesF32, kb.C2, sg)
		kb.StoreU32(rangesU32, kb.C3, kb.C0)
	})
	return kb.EndMain()
}

// ArgmaxTop1ProbPushConst is the push constant block for ArgmaxTop1ProbShader (eliminates 234 KB CPU logit readback in MTP!).
type ArgmaxTop1ProbPushConst struct {
	LogitsAddr uint64 // [Count] f32 logits in pure DEVICE_LOCAL VRAM
	OutAddr    uint64 // [2] u32/f32 in HOST_CACHED SysRAM: outU32[0]=bestIdx, outF32[1]=top1Prob
	Count      uint32
	Pad        uint32
}

// ArgmaxTop1ProbShader finds argmax and softmax top-1 probability over Count logits on GPU, writing only 8 bytes to host!
// Grid = (1, 1, 1), local_size_x = 256.
func ArgmaxTop1ProbShader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(256)
	smemI, ptrI := kb.DeclareWorkgroupU32(256)
	smemSum, ptrSum := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	logitsBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	outAddr := kb.LoadPC(1, kb.TU64)
	count := kb.LoadPC(2, kb.TU32)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)
	cNeg20 := kb.M.ConstantF32(kb.TF32, -20.0)

	// Pass 1: per-thread argmax across stride-256 elements
	bestV, bestI := kb.ForU32AccumPairF32U32(lid, count, c256, cNegInf, kb.C0, func(i, curV, curI uint32) (uint32, uint32) {
		v := kb.LoadF32(logitsBuf, i)
		better := kb.FGt(v, curV)
		return kb.Select(kb.TF32, better, v, curV), kb.Select(kb.TU32, better, i, curI)
	})
	kb.StoreSharedF32(smemV, ptrV, lid, bestV)
	kb.StoreSharedU32(smemI, ptrI, lid, bestI)
	kb.WorkgroupBarrier()

	for stride := uint32(128); stride >= 1; stride >>= 1 {
		cS := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadSharedF32(smemV, ptrV, lid)
			aI := kb.LoadSharedU32(smemI, ptrI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadSharedF32(smemV, ptrV, oIdx)
			bI := kb.LoadSharedU32(smemI, ptrI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreSharedF32(smemV, ptrV, lid, kb.Select(kb.TF32, bWins, bV, aV))
			kb.StoreSharedU32(smemI, ptrI, lid, kb.Select(kb.TU32, bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	maxVal := kb.LoadSharedF32(smemV, ptrV, kb.C0)
	// Pass 2: sum exp(v - maxVal) for all v - maxVal > -20.0
	partSum := kb.ForU32Accum(lid, count, c256, kb.CF0, func(i, acc uint32) uint32 {
		diff := kb.FSub(kb.LoadF32(logitsBuf, i), maxVal)
		add := kb.Select(kb.TF32, kb.FGt(diff, cNeg20), kb.Exp(diff), kb.CF0)
		return kb.FAdd(acc, add)
	})
	subSum := kb.SubgroupFAdd(partSum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemSum, ptrSum, subID, subSum)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.LoadSharedF32(smemSum, ptrSum, kb.C0)
		for s := uint32(1); s < 8; s++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smemSum, ptrSum, kb.M.ConstantU32(kb.TU32, s)))
		}
		outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		kb.StoreU32(outU32, kb.C0, kb.LoadSharedU32(smemI, ptrI, kb.C0))
		kb.StoreF32(outF32, kb.C1, kb.FDiv(kb.CF1, tot))
	})
	return kb.EndMain()
}

// ArgmaxTop1ProbStage1Shader computes per-WG (maxVal, bestIdx, sumExp) across 64 WGs x 256 threads = 16,384 threads!
// Replaces 1-WG serial ArgmaxTop1Prob (122 us -> ~4 us = 30x faster!).
// Writes 64 x 4 u32/f32 partials to OutAddr: [w*4+0]=maxVal(f32), [w*4+1]=bestIdx(u32), [w*4+2]=sumExp(f32).
// Grid = (64, 1, 1), local_size_x = 256. Uses ArgmaxTop1ProbPushConst.
func ArgmaxTop1ProbStage1Shader() []uint32 {
	const localX = 256
	const numWGs = 64
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(256)
	smemI, ptrI := kb.DeclareWorkgroupU32(256)
	smemSum, ptrSum := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	logitsBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	outAddr := kb.LoadPC(1, kb.TU64)
	count := kb.LoadPC(2, kb.TU32)
	cStride := kb.M.ConstantU32(kb.TU32, numWGs*localX)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)
	cNeg20 := kb.M.ConstantF32(kb.TF32, -20.0)
	startIdx := kb.IAdd(kb.Shl(wg, kb.C8), lid) // wg*256 + lid

	bestV, bestI := kb.ForU32AccumPairF32U32(startIdx, count, cStride, cNegInf, kb.C0, func(i, curV, curI uint32) (uint32, uint32) {
		v := kb.LoadF32(logitsBuf, i)
		better := kb.FGt(v, curV)
		return kb.Select(kb.TF32, better, v, curV), kb.Select(kb.TU32, better, i, curI)
	})
	kb.StoreSharedF32(smemV, ptrV, lid, bestV)
	kb.StoreSharedU32(smemI, ptrI, lid, bestI)
	kb.WorkgroupBarrier()

	for stride := uint32(128); stride >= 1; stride >>= 1 {
		cS := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadSharedF32(smemV, ptrV, lid)
			aI := kb.LoadSharedU32(smemI, ptrI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadSharedF32(smemV, ptrV, oIdx)
			bI := kb.LoadSharedU32(smemI, ptrI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreSharedF32(smemV, ptrV, lid, kb.Select(kb.TF32, bWins, bV, aV))
			kb.StoreSharedU32(smemI, ptrI, lid, kb.Select(kb.TU32, bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	maxVal := kb.LoadSharedF32(smemV, ptrV, kb.C0)
	partSum := kb.ForU32Accum(startIdx, count, cStride, kb.CF0, func(i, acc uint32) uint32 {
		diff := kb.FSub(kb.LoadF32(logitsBuf, i), maxVal)
		add := kb.Select(kb.TF32, kb.FGt(diff, cNeg20), kb.Exp(diff), kb.CF0)
		return kb.FAdd(acc, add)
	})
	subSum := kb.SubgroupFAdd(partSum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemSum, ptrSum, subID, subSum)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.LoadSharedF32(smemSum, ptrSum, kb.C0)
		for s := uint32(1); s < 8; s++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smemSum, ptrSum, kb.M.ConstantU32(kb.TU32, s)))
		}
		outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		base := kb.Shl(wg, kb.C2)
		kb.StoreF32(outF32, base, maxVal)
		kb.StoreU32(outU32, kb.IAdd(base, kb.C1), kb.LoadSharedU32(smemI, ptrI, kb.C0))
		kb.StoreF32(outF32, kb.IAdd(base, kb.C2), tot)
	})
	return kb.EndMain()
}

// ArgmaxTop1ProbStage2Shader merges the 64 Stage-1 partials into the final (bestIdx, top1Prob) in HOST_CACHED OutAddr!
// Grid = (1, 1, 1), local_size_x = 64. Uses ArgmaxTop1ProbPushConst (LogitsAddr = Stage1 partials, OutAddr = final 8B output, Count = 64).
func ArgmaxTop1ProbStage2Shader() []uint32 {
	const localX = 64
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(64)
	smemI, ptrI := kb.DeclareWorkgroupU32(64)
	smemSum, ptrSum := kb.DeclareWorkgroupF32(2)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	partAddr := kb.LoadPC(0, kb.TU64)
	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	partU32 := kb.U64ToBuf(kb.PtrBufU32, partAddr)
	outAddr := kb.LoadPC(1, kb.TU64)
	cNeg20 := kb.M.ConstantF32(kb.TF32, -20.0)

	base := kb.Shl(lid, kb.C2)
	myMax := kb.LoadF32(partF32, base)
	myIdx := kb.LoadU32(partU32, kb.IAdd(base, kb.C1))
	mySum := kb.LoadF32(partF32, kb.IAdd(base, kb.C2))

	kb.StoreSharedF32(smemV, ptrV, lid, myMax)
	kb.StoreSharedU32(smemI, ptrI, lid, myIdx)
	kb.WorkgroupBarrier()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cS := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadSharedF32(smemV, ptrV, lid)
			aI := kb.LoadSharedU32(smemI, ptrI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadSharedF32(smemV, ptrV, oIdx)
			bI := kb.LoadSharedU32(smemI, ptrI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreSharedF32(smemV, ptrV, lid, kb.Select(kb.TF32, bWins, bV, aV))
			kb.StoreSharedU32(smemI, ptrI, lid, kb.Select(kb.TU32, bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	gMax := kb.LoadSharedF32(smemV, ptrV, kb.C0)
	diff := kb.FSub(myMax, gMax)
	scaled := kb.Select(kb.TF32, kb.LogAnd(kb.FGt(mySum, kb.CF0), kb.FGt(diff, cNeg20)), kb.FMul(mySum, kb.Exp(diff)), kb.CF0)
	subS := kb.SubgroupFAdd(scaled)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemSum, ptrSum, subID, subS)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.FAdd(kb.LoadSharedF32(smemSum, ptrSum, kb.C0), kb.LoadSharedF32(smemSum, ptrSum, kb.C1))
		outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		kb.StoreU32(outU32, kb.C0, kb.LoadSharedU32(smemI, ptrI, kb.C0))
		kb.StoreF32(outF32, kb.C1, kb.FDiv(kb.CF1, tot))
	})
	return kb.EndMain()
}

// ArgmaxTop1GatePushConst is for ArgmaxTop1ProbStage2GateShader (48 bytes).
// Merges 64 Stage-1 partials into (bestIdx, top1Prob), tracks cumulative MTP probability on GPU,
// records activeSteps/cumProb in OutHdrAddr, and writes {gx,gy,gz} or {0,0,0} into CtrlAddr's
// VkDispatchIndirectCommand table so subsequent MTP draft steps early-stop on GPU with zero CPU sync!
type ArgmaxTop1GatePushConst struct {
	PartAddr   uint64 // [64 * 4 u32] Stage-1 partials
	OutAddr    uint64 // [2 u32] scTop1Out + step*8: [0]=bestIdx(u32), [1]=top1Prob(f32)
	OutHdrAddr uint64 // [2 u32] scTop1Out + 56: [0]=activeSteps(u32), [1]=cumProb(f32)
	CtrlAddr   uint64 // scDraftCtrl (DEVICE_LOCAL): u32[0]=cumProb(f32), u32[1]=activeSteps, u32[2]=stopped, u32[4+slot*3..+2]=indirect {gx,gy,gz}
	CfgAddr    uint64 // scDraftCfg (HOST_CACHED): f32[0]=minCumProb, u32[1]=numSlots, u32[4+slot*3..+2]=template {gx,gy,gz}
	StepIdx    uint32 // 0 .. 6
	IsLast     uint32 // 1 if final step in CB (no indirect slot update needed)
}

// ArgmaxTop1ProbStage2GateShader is the fused Stage-2 Argmax + GPU MTP early-stop gate controller.
// Grid = (1, 1, 1) (direct for Step 0, indirect-gated for Step >= 1), local_size_x = 64.
// Supports up to 64 unique indirect dispatch slots (32 slots used in practice).
func ArgmaxTop1ProbStage2GateShader() []uint32 {
	const localX = 64
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(64)
	smemI, ptrI := kb.DeclareWorkgroupU32(64)
	smemSum, ptrSum := kb.DeclareWorkgroupF32(2)
	smemStop, ptrStop := kb.DeclareWorkgroupU32(1)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	partAddr := kb.LoadPC(0, kb.TU64)
	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	partU32 := kb.U64ToBuf(kb.PtrBufU32, partAddr)
	outAddr := kb.LoadPC(1, kb.TU64)
	outHdrAddr := kb.LoadPC(2, kb.TU64)
	ctrlAddr := kb.LoadPC(3, kb.TU64)
	cfgAddr := kb.LoadPC(4, kb.TU64)
	stepIdx := kb.LoadPC(5, kb.TU32)
	isLast := kb.LoadPC(6, kb.TU32)
	cNeg20 := kb.M.ConstantF32(kb.TF32, -20.0)

	base := kb.Shl(lid, kb.C2)
	myMax := kb.LoadF32(partF32, base)
	myIdx := kb.LoadU32(partU32, kb.IAdd(base, kb.C1))
	mySum := kb.LoadF32(partF32, kb.IAdd(base, kb.C2))

	kb.StoreSharedF32(smemV, ptrV, lid, myMax)
	kb.StoreSharedU32(smemI, ptrI, lid, myIdx)
	kb.WorkgroupBarrier()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cS := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadSharedF32(smemV, ptrV, lid)
			aI := kb.LoadSharedU32(smemI, ptrI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadSharedF32(smemV, ptrV, oIdx)
			bI := kb.LoadSharedU32(smemI, ptrI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreSharedF32(smemV, ptrV, lid, kb.Select(kb.TF32, bWins, bV, aV))
			kb.StoreSharedU32(smemI, ptrI, lid, kb.Select(kb.TU32, bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	gMax := kb.LoadSharedF32(smemV, ptrV, kb.C0)
	diff := kb.FSub(myMax, gMax)
	scaled := kb.Select(kb.TF32, kb.LogAnd(kb.FGt(mySum, kb.CF0), kb.FGt(diff, cNeg20)), kb.FMul(mySum, kb.Exp(diff)), kb.CF0)
	subS := kb.SubgroupFAdd(scaled)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemSum, ptrSum, subID, subS)
	})
	kb.WorkgroupBarrier()

	ctrlU32 := kb.U64ToBuf(kb.PtrBufU32, ctrlAddr)
	ctrlF32 := kb.U64ToBuf(kb.PtrBufF32, ctrlAddr)
	cfgU32 := kb.U64ToBuf(kb.PtrBufU32, cfgAddr)
	cfgF32 := kb.U64ToBuf(kb.PtrBufF32, cfgAddr)

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.FAdd(kb.LoadSharedF32(smemSum, ptrSum, kb.C0), kb.LoadSharedF32(smemSum, ptrSum, kb.C1))
		topProb := kb.FDiv(kb.CF1, tot)
		bestIdx := kb.LoadSharedU32(smemI, ptrI, kb.C0)

		outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		kb.StoreU32(outU32, kb.C0, bestIdx)
		kb.StoreF32(outF32, kb.C1, topProb)

		prevCum := kb.Select(kb.TF32, kb.IEq(stepIdx, kb.C0), kb.CF1, kb.LoadF32(ctrlF32, kb.C0))
		newCum := kb.FMul(prevCum, topProb)
		minCum := kb.LoadF32(cfgF32, kb.C0)
		stopBool := kb.FLt(newCum, minCum)
		stopU32 := kb.Select(kb.TU32, stopBool, kb.C1, kb.C0)
		activeSteps := kb.IAdd(stepIdx, kb.C1)

		kb.StoreF32(ctrlF32, kb.C0, newCum)
		kb.StoreU32(ctrlU32, kb.C1, activeSteps)
		kb.StoreU32(ctrlU32, kb.C2, stopU32)

		outHdrU32 := kb.U64ToBuf(kb.PtrBufU32, outHdrAddr)
		outHdrF32 := kb.U64ToBuf(kb.PtrBufF32, outHdrAddr)
		kb.StoreU32(outHdrU32, kb.C0, activeSteps)
		kb.StoreF32(outHdrF32, kb.C1, newCum)

		kb.StoreSharedU32(smemStop, ptrStop, kb.C0, stopU32)
	})
	kb.WorkgroupBarrier()

	// Parallel indirect slot update (1 thread per unique dispatch grid slot, up to 64 slots):
	// - Step 0: always initialize every slot to either template {gx,gy,gz} (continue) or {0,0,0} (early-stop).
	// - Step >= 1 (non-last): only zero out slots when stopFlag != 0 (continue leaves active slots untouched!).
	kb.If(kb.IEq(isLast, kb.C0), func() {
		numSlots := kb.LoadU32(cfgU32, kb.C1)
		stopFlag := kb.LoadSharedU32(smemStop, ptrStop, kb.C0)
		kb.If(kb.ULt(lid, numSlots), func() {
			slotOff := kb.IAdd(kb.C4, kb.IMul(lid, kb.C3))
			isStep0 := kb.IEq(stepIdx, kb.C0)
			doZero := kb.INe(stopFlag, kb.C0)
			kb.If(doZero, func() {
				kb.StoreU32(ctrlU32, slotOff, kb.C0)
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C1), kb.C0)
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C2), kb.C0)
			})
			kb.If(kb.LogAnd(isStep0, kb.IEq(stopFlag, kb.C0)), func() {
				kb.StoreU32(ctrlU32, slotOff, kb.LoadU32(cfgU32, slotOff))
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C1), kb.LoadU32(cfgU32, kb.IAdd(slotOff, kb.C1)))
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C2), kb.LoadU32(cfgU32, kb.IAdd(slotOff, kb.C2)))
			})
		})
	})
	return kb.EndMain()
}

// MatVecQ4_0_SoA_T1Shader computes y = scale * (W_q4_0_soa * x) for T=1 (used by MTP 58,625-vocab draftHead!).
// Row layout: [nb*2 B fp16 scales] + [nb*16 B contiguous packed nibbles (q0=lo, q1=hi, value = q - 8)].
// Grid = (ceil(Rows/8), 1, 1), local_size_x = 128 (4 Wave32s x 2 rows/wave = 8 rows/WG, 1 KB LDS, 16 W/SM!).
// Each lane reads 1 u32 = 8 contiguous nibbles = 2 contiguous vec4f32s -> 580+ GB/s (~145 us vs 283 us Q6_K!).
func MatVecQ4_0_SoA_T1Shader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// 8 blocks x 32 floats = 256 floats = 64 vec4f32 (1 KB LDS!)
	smemXV4, ptrSXV4 := kb.DeclareWorkgroupVec4F32(64)
	kb.BeginMain(localX)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	scale := kb.LoadPC(7, kb.TF32)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	nb := kb.Shr(cols, kb.C5) // 80 for cols=2560
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	row0 := kb.IAdd(kb.Shl(wgX, kb.C3), kb.Shl(subID, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	rOk0 := kb.ULt(row0, rows)
	rOk1 := kb.ULt(row1, rows)
	rSafe0 := kb.Select(kb.TU32, rOk0, row0, kb.C0)
	rSafe1 := kb.Select(kb.TU32, rOk1, row1, kb.C0)
	rb0 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe0), rowBytes))
	rb1 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe1), rowBytes))
	scBuf0 := kb.U64ToBuf(kb.PtrBufU16, rb0)
	qsBuf0 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rb0, scaleBytes))
	scBuf1 := kb.U64ToBuf(kb.PtrBufU16, rb1)
	qsBuf1 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rb1, scaleBytes))

	bLane := kb.Shr(lane, kb.C2) // 0..7 (8 blocks/iter = 256 floats/iter -> 10 iters for cols=2560!)
	lane2 := kb.Shl(lane, kb.C1) // 0..62 (2 vec4f32s per lane!)

	dotQ4 := func(qw, xv0, xv1 uint32) uint32 {
		q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qw, c0F)), cf8)
		q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C4), c0F)), cf8)
		q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C8), c0F)), cf8)
		q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.M.ConstantU32(kb.TU32, 12)), c0F)), cf8)
		q4 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C16), c0F)), cf8)
		q5 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.M.ConstantU32(kb.TU32, 20)), c0F)), cf8)
		q6 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.M.ConstantU32(kb.TU32, 24)), c0F)), cf8)
		q7 := kb.FSub(kb.U32ToF32(kb.Shr(qw, kb.M.ConstantU32(kb.TU32, 28))), cf8)
		s := kb.FMul(q0, kb.Extract(kb.TF32, xv0, 0))
		s = kb.FMA(q1, kb.Extract(kb.TF32, xv0, 1), s)
		s = kb.FMA(q2, kb.Extract(kb.TF32, xv0, 2), s)
		s = kb.FMA(q3, kb.Extract(kb.TF32, xv0, 3), s)
		s = kb.FMA(q4, kb.Extract(kb.TF32, xv1, 0), s)
		s = kb.FMA(q5, kb.Extract(kb.TF32, xv1, 1), s)
		s = kb.FMA(q6, kb.Extract(kb.TF32, xv1, 2), s)
		return kb.FMA(q7, kb.Extract(kb.TF32, xv1, 3), s)
	}

	partials := kb.ForU32AccumNDontUnroll(kb.C0, nb, kb.C8, []uint32{kb.CF0, kb.CF0}, func(b0 uint32, accs []uint32) []uint32 {
		b := kb.IAdd(b0, bLane)
		bOk := kb.ULt(b, nb)
		bSafe := kb.Select(kb.TU32, bOk, b, kb.C0)
		qIdx := kb.IAdd(kb.Shl(b0, kb.C2), lane)
		qSafe := kb.Select(kb.TU32, bOk, qIdx, kb.C0)
		xBase := kb.Shl(b0, kb.C3) // b0 * 8 vec4f32s

		kb.If(kb.ULt(lid, c64), func() {
			gx := kb.IAdd(xBase, lid)
			kb.If(kb.ULt(gx, colsV4), func() {
				kb.StoreSharedVec4F32(smemXV4, ptrSXV4, lid, kb.LoadVec4F32(xV4Buf, gx))
			})
		})

		// Issue BOTH rows' full 128B bursts BEFORE WorkgroupBarrier!
		d0 := kb.Select(kb.TF32, kb.LogAnd(rOk0, bOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf0, bSafe)), kb.CF0)
		q0 := kb.LoadU32NT(qsBuf0, qSafe)
		d1 := kb.Select(kb.TF32, kb.LogAnd(rOk1, bOk), kb.UnpackFP16Low(kb.LoadU16AsU32(scBuf1, bSafe)), kb.CF0)
		q1 := kb.LoadU32NT(qsBuf1, qSafe)

		kb.WorkgroupBarrier()

		xv0 := kb.LoadSharedVec4F32(smemXV4, ptrSXV4, lane2)
		xv1 := kb.LoadSharedVec4F32(smemXV4, ptrSXV4, kb.IAdd(lane2, kb.C1))
		a0 := kb.FMA(d0, dotQ4(q0, xv0, xv1), accs[0])
		a1 := kb.FMA(d1, dotQ4(q1, xv0, xv1), accs[1])

		kb.WorkgroupBarrier()
		return []uint32{a0, a1}
	})

	kb.If(rOk0, func() {
		s0 := kb.SubgroupFAdd(partials[0])
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(yBuf, row0, kb.FMul(s0, scale)) })
	})
	kb.If(rOk1, func() {
		s1 := kb.SubgroupFAdd(partials[1])
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(yBuf, row1, kb.FMul(s1, scale)) })
	})
	return kb.EndMain()
}
