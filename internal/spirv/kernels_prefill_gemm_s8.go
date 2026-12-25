package spirv

// QuantizePerRowS8FastShader quantizes X[row, 0..Cols-1] F32 -> Dst S8 (packed u32) + Scale[row] F32 (maxAbs/127).
// Uses 128-bit vec4 F32 loads + 32-bit packed S8 stores (~600 GB/s on R9700).
// Grid = (min(Rows, 32768), ceil(Rows/32768), 1), local_size_x = 128. Requires Cols % 4 == 0.
func QuantizePerRowS8FastShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	cGridX := kb.M.ConstantU32(kb.TU32, 32768)
	row := kb.IAdd(kb.IMul(kb.WGIdY(), cGridX), kb.WGIdX())
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV4 := kb.Shr(cols, kb.C2)
		rowBaseV4 := kb.IMul(row, colsV4)
		c128 := kb.M.ConstantU32(kb.TU32, localX)

		maxPart := kb.ForU32Accum(lid, colsV4, c128, kb.CF0, func(i4, curMax uint32) uint32 {
			v := kb.LoadVec4F32(srcV4, kb.IAdd(rowBaseV4, i4))
			m0 := kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 0)), kb.FAbs(kb.Extract(kb.TF32, v, 1)))
			m1 := kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 2)), kb.FAbs(kb.Extract(kb.TF32, v, 3)))
			return kb.FMax(curMax, kb.FMax(m0, m1))
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		m01 := kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1))
		m23 := kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C2), kb.LoadSharedF32(smem, ptrSmem, kb.C3))
		maxAbs := kb.FMax(m01, m23)

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() { kb.StoreF32(scBuf, row, sc) })

		kb.ForU32(lid, colsV4, c128, func(i4 uint32) {
			idx := kb.IAdd(rowBaseV4, i4)
			v := kb.LoadVec4F32(srcV4, idx)
			s0 := f32ToClampedS8(kb, kb.FMul(kb.Extract(kb.TF32, v, 0), invSc), cfNeg127, cf127)
			s1 := f32ToClampedS8(kb, kb.FMul(kb.Extract(kb.TF32, v, 1), invSc), cfNeg127, cf127)
			s2 := f32ToClampedS8(kb, kb.FMul(kb.Extract(kb.TF32, v, 2), invSc), cfNeg127, cf127)
			s3 := f32ToClampedS8(kb, kb.FMul(kb.Extract(kb.TF32, v, 3), invSc), cfNeg127, cf127)
			kb.StoreU32(dstU32, idx, pack4S32ToS8U32(kb, s0, s1, s2, s3))
		})
	})
	return kb.EndMain()
}

// QuantizePerRowFP16ToS8Shader quantizes packed FP16 X[row, 0..Cols-1] -> Dst S8 (packed u32) + Scale[row] F32.
// Uses 128-bit uvec4 (8 FP16s) loads + 32-bit packed S8 stores. Grid = (min(Rows, 32768), ceil(Rows/32768), 1), localX = 128.
// Requires Cols % 8 == 0.
func QuantizePerRowFP16ToS8Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	cGridX := kb.M.ConstantU32(kb.TU32, 32768)
	row := kb.IAdd(kb.IMul(kb.WGIdY(), cGridX), kb.WGIdX())
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64)) // 8 FP16s per uvec4
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))       // 4 S8s per u32
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV8 := kb.Shr(cols, kb.C3)
		colsV4 := kb.Shr(cols, kb.C2)
		rowBaseV8 := kb.IMul(row, colsV8)
		rowBaseV4 := kb.IMul(row, colsV4)
		c128 := kb.M.ConstantU32(kb.TU32, localX)

		maxPart := kb.ForU32Accum(lid, colsV8, c128, kb.CF0, func(i8, curMax uint32) uint32 {
			xv := kb.LoadVec4U32(srcV4U32, kb.IAdd(rowBaseV8, i8))
			m := curMax
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv, wi))
				m = kb.FMax(m, kb.FMax(kb.FAbs(kb.Extract(kb.TF32, p2, 0)), kb.FAbs(kb.Extract(kb.TF32, p2, 1))))
			}
			return m
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		m01 := kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1))
		m23 := kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C2), kb.LoadSharedF32(smem, ptrSmem, kb.C3))
		maxAbs := kb.FMax(m01, m23)

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() { kb.StoreF32(scBuf, row, sc) })

		kb.ForU32(lid, colsV8, c128, func(i8 uint32) {
			xv := kb.LoadVec4U32(srcV4U32, kb.IAdd(rowBaseV8, i8))
			var f [8]uint32
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv, wi))
				f[wi*2+0] = kb.Extract(kb.TF32, p2, 0)
				f[wi*2+1] = kb.Extract(kb.TF32, p2, 1)
			}
			dstBase := kb.IAdd(rowBaseV4, kb.Shl(i8, kb.C1))
			for h := 0; h < 2; h++ {
				s0 := f32ToClampedS8(kb, kb.FMul(f[h*4+0], invSc), cfNeg127, cf127)
				s1 := f32ToClampedS8(kb, kb.FMul(f[h*4+1], invSc), cfNeg127, cf127)
				s2 := f32ToClampedS8(kb, kb.FMul(f[h*4+2], invSc), cfNeg127, cf127)
				s3 := f32ToClampedS8(kb, kb.FMul(f[h*4+3], invSc), cfNeg127, cf127)
				kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.M.ConstantU32(kb.TU32, uint32(h))), pack4S32ToS8U32(kb, s0, s1, s2, s3))
			}
		})
	})
	return kb.EndMain()
}

// QuantizePerBlock256FP16ToS8Shader quantizes packed FP16 X[Rows, Cols] -> per-256-block S8 + Scale[Rows, Cols/256] F32!
// ZERO LDS, ZERO WorkgroupBarriers: 1 Wave32 (32 lanes x 8 FP16s via 128-bit LoadVec4U32) = 1 exact 256-dim block!
// Grid = (Cols/256, min(Rows, 32768), ceil(Rows/32768)), local_size_x = 32. Uses QuantPushConst.
func QuantizePerBlock256FP16ToS8Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	blk := kb.WGIdX()
	cGridY := kb.M.ConstantU32(kb.TU32, 32768)
	row := kb.IAdd(kb.IMul(kb.WGIdZ(), cGridY), kb.WGIdY())
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64)) // 8 FP16s per uvec4
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))       // 4 S8s per u32
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV8 := kb.Shr(cols, kb.C3)
		colsV4 := kb.Shr(cols, kb.C2)
		nBlk := kb.Shr(cols, kb.C8)
		v8Off := kb.IAdd(kb.Shl(blk, kb.C5), lane) // blk*32 + lane (32 x 8 = 256 FP16s!)
		xv := kb.LoadVec4U32(srcV4U32, kb.IAdd(kb.IMul(row, colsV8), v8Off))

		var f [8]uint32
		for wi := uint32(0); wi < 4; wi++ {
			p2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv, wi))
			f[wi*2+0] = kb.Extract(kb.TF32, p2, 0)
			f[wi*2+1] = kb.Extract(kb.TF32, p2, 1)
		}
		m0 := kb.FMax(kb.FMax(kb.FAbs(f[0]), kb.FAbs(f[1])), kb.FMax(kb.FAbs(f[2]), kb.FAbs(f[3])))
		m1 := kb.FMax(kb.FMax(kb.FAbs(f[4]), kb.FAbs(f[5])), kb.FMax(kb.FAbs(f[6]), kb.FAbs(f[7])))
		maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nBlk), blk), sc)
		})
		dstBase := kb.IAdd(kb.IMul(row, colsV4), kb.Shl(v8Off, kb.C1))
		for h := 0; h < 2; h++ {
			s0 := f32ToClampedS8(kb, kb.FMul(f[h*4+0], invSc), cfNeg127, cf127)
			s1 := f32ToClampedS8(kb, kb.FMul(f[h*4+1], invSc), cfNeg127, cf127)
			s2 := f32ToClampedS8(kb, kb.FMul(f[h*4+2], invSc), cfNeg127, cf127)
			s3 := f32ToClampedS8(kb, kb.FMul(f[h*4+3], invSc), cfNeg127, cf127)
			kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.M.ConstantU32(kb.TU32, uint32(h))), pack4S32ToS8U32(kb, s0, s1, s2, s3))
		}
	})
	return kb.EndMain()
}

// QuantizePerBlock512FP16ToS8Shader quantizes packed FP16 X[Rows, Cols] -> per-512-block S8 + Scale[Rows, Cols/512] F32!
// ZERO LDS, ZERO WorkgroupBarriers: 1 Wave32 (32 lanes x 16 FP16s via 2x 128-bit LoadVec4U32) = 1 exact 512-dim block!
// Grid = (Cols/512, min(Rows, 32768), ceil(Rows/32768)), local_size_x = 32. Uses QuantPushConst.
func QuantizePerBlock512FP16ToS8Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	blk := kb.WGIdX()
	cGridY := kb.M.ConstantU32(kb.TU32, 32768)
	row := kb.IAdd(kb.IMul(kb.WGIdZ(), cGridY), kb.WGIdY())
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64)) // 8 FP16s per uvec4
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))       // 4 S8s per u32
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV8 := kb.Shr(cols, kb.C3)
		colsV4 := kb.Shr(cols, kb.C2)
		nBlk := kb.Shr(cols, kb.M.ConstantU32(kb.TU32, 9))
		rowV8 := kb.IMul(row, colsV8)
		rowV4 := kb.IMul(row, colsV4)
		v8Off0 := kb.IAdd(kb.Shl(blk, kb.C6), lane) // blk*64 + lane
		v8Off1 := kb.IAdd(v8Off0, kb.C32)           // blk*64 + 32 + lane
		xv0 := kb.LoadVec4U32(srcV4U32, kb.IAdd(rowV8, v8Off0))
		xv1 := kb.LoadVec4U32(srcV4U32, kb.IAdd(rowV8, v8Off1))

		var f [16]uint32
		for wi := uint32(0); wi < 4; wi++ {
			p2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv0, wi))
			f[wi*2+0] = kb.Extract(kb.TF32, p2, 0)
			f[wi*2+1] = kb.Extract(kb.TF32, p2, 1)
			p2b := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, p2b, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv1, wi))
			f[8+wi*2+0] = kb.Extract(kb.TF32, p2b, 0)
			f[8+wi*2+1] = kb.Extract(kb.TF32, p2b, 1)
		}
		m := kb.CF0
		for i := 0; i < 16; i += 4 {
			m01 := kb.FMax(kb.FAbs(f[i]), kb.FAbs(f[i+1]))
			m23 := kb.FMax(kb.FAbs(f[i+2]), kb.FAbs(f[i+3]))
			m = kb.FMax(m, kb.FMax(m01, m23))
		}
		maxAbs := kb.SubgroupFMax(m)

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nBlk), blk), sc)
		})
		dstBase0 := kb.IAdd(rowV4, kb.Shl(v8Off0, kb.C1))
		dstBase1 := kb.IAdd(rowV4, kb.Shl(v8Off1, kb.C1))
		for h := 0; h < 2; h++ {
			s0 := f32ToClampedS8(kb, kb.FMul(f[h*4+0], invSc), cfNeg127, cf127)
			s1 := f32ToClampedS8(kb, kb.FMul(f[h*4+1], invSc), cfNeg127, cf127)
			s2 := f32ToClampedS8(kb, kb.FMul(f[h*4+2], invSc), cfNeg127, cf127)
			s3 := f32ToClampedS8(kb, kb.FMul(f[h*4+3], invSc), cfNeg127, cf127)
			kb.StoreU32NT(dstU32, kb.IAdd(dstBase0, kb.M.ConstantU32(kb.TU32, uint32(h))), pack4S32ToS8U32(kb, s0, s1, s2, s3))
			s4 := f32ToClampedS8(kb, kb.FMul(f[8+h*4+0], invSc), cfNeg127, cf127)
			s5 := f32ToClampedS8(kb, kb.FMul(f[8+h*4+1], invSc), cfNeg127, cf127)
			s6 := f32ToClampedS8(kb, kb.FMul(f[8+h*4+2], invSc), cfNeg127, cf127)
			s7 := f32ToClampedS8(kb, kb.FMul(f[8+h*4+3], invSc), cfNeg127, cf127)
			kb.StoreU32NT(dstU32, kb.IAdd(dstBase1, kb.M.ConstantU32(kb.TU32, uint32(h))), pack4S32ToS8U32(kb, s4, s5, s6, s7))
		}
	})
	return kb.EndMain()
}

// GemmS8Coop128x128Shader computes Y[M, N] = gScale * (X_S8[M, K] @ W_S8[N, K]^T) using 396-TOPS S8xS8->S32 CoopMatrix!
// Tile = 128 x 128 x 64, local_size_x = 256 (8 Wave32s: 2M x 4N, each wave computes 4x2 = 8 tiles of 16x16 = 64x32!).
// - per256=false: software-pipelined global-to-VGPR prefetch hides 100% of GDDR6 latency behind 32 WMMAs/iter!
//   28.7 KB LDS -> 2 WGs/CU = 16 waves/CU, zero in-loop S32->F32 flushes!
// - per256=true: per-256-block scales (for K=6144 ssm_out / attn_output & K=10240 HC down), 128 WMMAs per wave per flush!
// Supports PrefillGemmPushConst Flags: bit0 = Y += out (accumulate), bit1 = SiLU(out).
// Grid = (ceil(N/128), ceil(M/128), 1), local_size_x = 256. Requires K % 64 == 0 (or K % 256 == 0 if per256).
func GemmS8Coop128x128Shader(per256 bool) []uint32 {
	if per256 {
		return GemmS8Coop128x128BlockShader(256)
	}
	return GemmS8Coop128x128BlockShader(0)
}

// GemmS8Coop128x128BlockShader generalizes GemmS8Coop128x128Shader across kBlock = 0 (per-row), 256, or 512!
// kBlock=512 halves S32->F32 flush overhead vs kBlock=256 (256 WMMAs/flush vs 128 -> ~228 TOPS vs 202 TOPS!).
func GemmS8Coop128x128BlockShader(kBlock uint32) []uint32 {
	perBlk := kBlock > 0
	var blkShift uint32 = 8
	if kBlock == 512 {
		blkShift = 9
	}
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cOuter := kb.M.ConstantU32(kb.TU32, kBlock)
	cBlkShift := kb.M.ConstantU32(kb.TU32, blkShift)
	c20 := kb.M.ConstantU32(kb.TU32, 20) // stride = 20 u32s (80 B = 16B aligned -> ds_write_b128 + ds_read_b128, bank-conflict free, 21.5 KB LDS!)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS: smemA (10,240 B) + smemB (10,240 B) + scales (1,024 B) = 21,504 B (16B-aligned stride 20 -> ds_write_b128/ds_read_b128!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(128 * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * 20)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(128)
	smemWSc, ptrSWSc := kb.DeclareWorkgroupF32(128)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [8]uint32 // 4M x 2N tiles: ci = hm*2 + hn
	for i := 0; i < 8; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
	}
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAccF [8][8]uint32
	if perBlk {
		for ti := 0; ti < 8; ti++ {
			for e := 0; e < 8; e++ {
				vAccF[ti][e] = kb.M.NewID()
				kb.M.Op(OpVariable, tPtrFnF32, vAccF[ti][e], StorageFunction)
			}
		}
	}
	var vPrefA [2]uint32
	var vPrefB [2]uint32
	if !perBlk {
		tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
		for r := 0; r < 2; r++ {
			vPrefA[r] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnV4U32, vPrefA[r], StorageFunction)
			vPrefB[r] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnV4U32, vPrefB[r], StorageFunction)
		}
	}

	// Initialize function variables after all OpVariable declarations (SPIR-V entry block rule)
	for i := 0; i < 8; i++ {
		kb.M.Op(OpStore, vC[i], cNullC)
	}
	if perBlk {
		for ti := 0; ti < 8; ti++ {
			for e := 0; e < 8; e++ {
				kb.M.Op(OpStore, vAccF[ti][e], kb.CF0)
			}
		}
	}

	xAddr := kb.LoadPC(0, kb.TU64)
	wAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	wScAddr := kb.LoadPC(4, kb.TU64)
	M := kb.LoadPC(5, kb.TU32)
	N := kb.LoadPC(6, kb.TU32)
	K := kb.LoadPC(7, kb.TU32)
	gScale := kb.LoadPC(8, kb.TF32)
	flags := kb.LoadPC(9, kb.TU32)

	// 8-wide M-group L2 cache tile swizzle: 8x L2 reuse on W & X tiles for large M=18432 GEMMs!
	gridN := kb.Shr(kb.IAdd(N, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	gridM := kb.Shr(kb.IAdd(M, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	pid := kb.IAdd(kb.IMul(kb.WGIdY(), gridN), kb.WGIdX())
	numInGrp := kb.Shl(gridN, kb.C3) // 8 * gridN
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
	subM := kb.Shr(subID, kb.C2)    // 0..1 (each covers 64 rows = 4x16)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (each covers 32 cols = 2x16)

	tileMBase := kb.IMul(wgM, c128)
	tileNBase := kb.IMul(wgN, c128)
	subMInWG := kb.Shl(subM, kb.C6) // 0 or 64
	subNInWG := kb.Shl(subN, kb.C5) // 0, 32, 64, 96

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xAddr)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	yU32Buf := kb.U64ToBuf(kb.PtrBufU32, yAddr)
	xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
	wScBuf := kb.U64ToBuf(kb.PtrBufF32, wScAddr)

	kDiv16 := kb.Shr(K, kb.C4)
	ldRow0 := kb.Shr(lid, kb.C2)       // 0..63
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

	// Precompute 64-bit X & W row pointers ONCE outside K-loop (0 VGPR 64-bit addr math in inner loop!)
	var xRowBuf [2]uint32
	var wRowBuf [2]uint32
	var smBaseArr [2]uint32
	c16U64 := kb.M.ConstantU64(kb.TU64, 16)
	for r := uint32(0); r < 2; r++ {
		rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, r*64))
		smBaseArr[r] = kb.IAdd(kb.IMul(rLoc, c20), ldColU32)

		mGlob := kb.IAdd(tileMBase, rLoc)
		mSafe := kb.Select(kb.TU32, kb.ULt(mGlob, M), mGlob, kb.C0)
		mOffV4 := kb.IAdd(kb.IMul(mSafe, kDiv16), ldColV4)
		xRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xAddr, kb.IMulU64(kb.U32ToU64(mOffV4), c16U64)))

		nGlob := kb.IAdd(tileNBase, rLoc)
		nSafe := kb.Select(kb.TU32, kb.ULt(nGlob, N), nGlob, kb.C0)
		nOffV4 := kb.IAdd(kb.IMul(nSafe, kDiv16), ldColV4)
		wRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(nOffV4), c16U64)))
	}
	_ = xV4Buf
	_ = wV4Buf

	subMOff := kb.IMul(subMInWG, c20)
	subNOff := kb.IMul(subNInWG, c20)

	emitCompute32WMMA := func() {
		var cReg [8]uint32
		for i := 0; i < 8; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*4)
			pB0 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(subNOff, kOff))
			pB1 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(subNOff, kb.M.ConstantU32(kb.TU32, 16*20+ks*4)))
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, pB0, cColMajor, c20)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, pB1, cColMajor, c20)
			for hm := uint32(0); hm < 4; hm++ {
				pA := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.IAdd(subMOff, kb.M.ConstantU32(kb.TU32, hm*16*20+ks*4)))
				a := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a, pA, cRowMajor, c20)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a, b0, cReg[hm*2], matOps)
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, a, b1, cReg[hm*2+1], matOps)
				cReg[hm*2], cReg[hm*2+1] = n0, n1
			}
		}
		for i := 0; i < 8; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
	}

	storeV4ToLDS := func(smem, ptrS, smBase, v uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, v, wi))
		}
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 CoopMatrix extract layout: 0 for lanes 0..15, 8 for lanes 16..31
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isAccum := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
	isSiLU := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	isOutF16 := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	nDiv2 := kb.Shr(N, kb.C1)

	if !perBlk {
		// Software-pipelined K-loop: preload k=0 into smem, then overlap global load(k+64) with 32 WMMAs(k)!
		for r := 0; r < 2; r++ {
			xv := kb.LoadVec4U32(xRowBuf[r], kb.C0)
			wv := kb.LoadVec4U32(wRowBuf[r], kb.C0)
			storeV4ToLDS(smemA, ptrSA, smBaseArr[r], xv)
			storeV4ToLDS(smemB, ptrSB, smBaseArr[r], wv)
		}
		kb.WorkgroupBarrier()

		kb.ForU32DontUnroll(c64, K, c64, func(kNext uint32) {
			kNextV4 := kb.Shr(kNext, kb.C4)
			// 1. Issue global memory prefetches for kNext into VGPRs BEFORE WMMA!
			for r := 0; r < 2; r++ {
				kb.M.Op(OpStore, vPrefA[r], kb.LoadVec4U32(xRowBuf[r], kNextV4))
				kb.M.Op(OpStore, vPrefB[r], kb.LoadVec4U32(wRowBuf[r], kNextV4))
			}
			// 2. Run 32 WMMAs on current smemA/smemB while global loads are in flight!
			emitCompute32WMMA()
			kb.WorkgroupBarrier()
			// 3. Commit prefetched VGPRs into smemA/smemB
			for r := 0; r < 2; r++ {
				pa := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, pa, vPrefA[r])
				pb := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, pb, vPrefB[r])
				storeV4ToLDS(smemA, ptrSA, smBaseArr[r], pa)
				storeV4ToLDS(smemB, ptrSB, smBaseArr[r], pb)
			}
			kb.WorkgroupBarrier()
		})
		// Final tile WMMA
		emitCompute32WMMA()

		// Load per-row scales into LDS once (128 X scales + 128 W scales)
		kb.If(kb.ULt(lid, c128), func() {
			mg := kb.IAdd(tileMBase, lid)
			ms := kb.Select(kb.TF32, kb.ULt(mg, M), kb.LoadF32(xScBuf, kb.Select(kb.TU32, kb.ULt(mg, M), mg, kb.C0)), kb.CF0)
			kb.StoreSharedF32(smemXSc, ptrSXSc, lid, kb.FMul(ms, gScale))
		})
		kb.If(kb.UGe(lid, c128), func() {
			loc := kb.ISub(lid, c128)
			ng := kb.IAdd(tileNBase, loc)
			ws := kb.Select(kb.TF32, kb.ULt(ng, N), kb.LoadF32(wScBuf, kb.Select(kb.TU32, kb.ULt(ng, N), ng, kb.C0)), kb.CF0)
			kb.StoreSharedF32(smemWSc, ptrSWSc, loc, ws)
		})
		kb.WorkgroupBarrier()

		wSc0 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, rnLane))
		wSc1 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, kb.IAdd(c16, rnLane)))

		// Unified single-copy epilogue through dead smemA (subM=0, 16x130 F32) + smemB (subM=1, 16x130 F32):
		// 256B coalesced StoreVec4U32NT (FP16, Flags=4!) & 512B Wave32 coalesced StoreVec4U32NT (F32, Flags=0), CodeB << 20 KB!
		yV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, yAddr)
		isAligned8 := kb.IEq(kb.BitAnd(N, kb.M.ConstantU32(kb.TU32, 7)), kb.C0)
		isAligned4 := kb.IEq(kb.BitAnd(N, kb.C3), kb.C0)
		isFastF16 := kb.LogAnd(isOutF16, isAligned8)
		isFastF32 := kb.LogAnd(kb.IEq(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, 5)), kb.C0), isAligned4)
		c130 := kb.M.ConstantU32(kb.TU32, 130)
		isSubM0 := kb.IEq(subM, kb.C0)
		stR16 := kb.Shr(lid, kb.C4)                            // 0..15 (for FP16 256B store)
		stC16 := kb.BitAnd(lid, c15)                           // 0..15
		stC16F32 := kb.Shl(stC16, kb.C3)                       // 0, 8, ..., 120
		nDiv8 := kb.Shr(N, kb.C3)
		colGlobV8 := kb.IAdd(kb.Shr(tileNBase, kb.C3), stC16)
		colOk8 := kb.ULt(colGlobV8, nDiv8)
		stR8 := kb.Shr(lid, kb.C5)                             // 0..7 (for F32 512B store)
		stC32 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31
		stC32F32 := kb.Shl(stC32, kb.C2)                       // 0, 4, ..., 124
		nDiv4 := kb.Shr(N, kb.C2)
		colGlobV4 := kb.IAdd(kb.Shr(tileNBase, kb.C2), stC32)
		colOk4 := kb.ULt(colGlobV4, nDiv4)
		stR2 := kb.Shr(lid, kb.C7)                             // 0..1 (for rare fallback)
		stC128 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127))
		colGlob128 := kb.IAdd(tileNBase, stC128)
		colOk128 := kb.ULt(colGlob128, N)
		_ = isEvenCol

		for hm := uint32(0); hm < 4; hm++ {
			var xScs [8]uint32
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
				xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm)))
			}
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wSc := wSc0
				if hn == 1 {
					wSc = wSc1
				}
				colF32 := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					r16 := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					val := kb.FMul(kb.S32ToF32(kb.Extract(kb.TS32, mat, eIdx)), kb.FMul(xScs[eIdx], wSc))
					val = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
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
			kb.IfElse(isFastF32, func() {
				for sR := uint32(0); sR < 2; sR++ {
					r16 := kb.IAdd(kb.M.ConstantU32(kb.TU32, sR*8), stR8)
					sBase := kb.IAdd(kb.IMul(r16, c130), stC32F32)
					m0 := kb.IAdd(tileMBase, kb.IAdd(hmOff, r16))
					kb.If(kb.LogAnd(kb.ULt(m0, M), colOk4), func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemA, ptrSA, sBase),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C1)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C2)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C3)),
						)
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m0, nDiv4), colGlobV4), v4)
					})
					m1 := kb.IAdd(m0, c64)
					kb.If(kb.LogAnd(kb.ULt(m1, M), colOk4), func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemB, ptrSB, sBase),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C1)),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C2)),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C3)),
						)
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m1, nDiv4), colGlobV4), v4)
					})
				}
			}, func() {
				kb.IfElse(isFastF16, func() {
					sBase := kb.IAdd(kb.IMul(stR16, c130), stC16F32)
					pack8 := func(smem, ptrS uint32) uint32 {
						var pk [4]uint32
						for p := uint32(0); p < 4; p++ {
							f0 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, p*2))))
							f1 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, p*2+1))))
							pk[p] = kb.PackHalf2x16(f0, f1)
						}
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, pk[0], pk[1], pk[2], pk[3])
						return v4
					}
					m0 := kb.IAdd(tileMBase, kb.IAdd(hmOff, stR16))
					kb.If(kb.LogAnd(kb.ULt(m0, M), colOk8), func() {
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m0, nDiv8), colGlobV8), pack8(smemA, ptrSA))
					})
					m1 := kb.IAdd(m0, c64)
					kb.If(kb.LogAnd(kb.ULt(m1, M), colOk8), func() {
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m1, nDiv8), colGlobV8), pack8(smemB, ptrSB))
					})
				}, func() {
					kb.ForU32DontUnroll(kb.C0, c16, kb.C2, func(rStep uint32) {
						r16 := kb.IAdd(rStep, stR2)
						sIdx := kb.IAdd(kb.IMul(r16, c130), stC128)
						emitHalf := func(smem, ptrS, mOff uint32) {
							mg := kb.IAdd(tileMBase, kb.IAdd(mOff, kb.IAdd(hmOff, r16)))
							kb.If(kb.LogAnd(kb.ULt(mg, M), colOk128), func() {
								fv := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, sIdx))
								kb.IfElse(isOutF16, func() {
									fv1 := kb.SubgroupShuffleXorF32(fv, kb.C1)
									kb.If(kb.IEq(kb.BitAnd(stC128, kb.C1), kb.C0), func() {
										kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mg, nDiv2), kb.Shr(colGlob128, kb.C1)), kb.PackHalf2x16(fv, fv1))
									})
								}, func() {
									yIdx := kb.IAdd(kb.IMul(mg, N), colGlob128)
									kb.IfElse(isAccum, func() {
										kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), fv))
									}, func() {
										kb.StoreF32(yBuf, yIdx, fv)
									})
								})
							})
						}
						emitHalf(smemA, ptrSA, kb.C0)
						emitHalf(smemB, ptrSB, c64)
					})
				})
			})
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
	} else {
		// perBlk=true (256 or 512): UNBROKEN software-pipelined 128x128x64 K-loop across kOuter boundaries + direct OpCompositeExtract!
		nBlk := kb.Shr(K, cBlkShift)
		// Preload block 0's subOff=0 + scales ONCE before the kOuter loop!
		kb.If(kb.ULt(lid, c128), func() {
			mg := kb.IAdd(tileMBase, lid)
			ok := kb.ULt(mg, M)
			ms := kb.Select(kb.TF32, ok, kb.LoadF32(xScBuf, kb.IMul(kb.Select(kb.TU32, ok, mg, kb.C0), nBlk)), kb.CF0)
			kb.StoreSharedF32(smemXSc, ptrSXSc, lid, ms)
		})
		kb.If(kb.UGe(lid, c128), func() {
			loc := kb.ISub(lid, c128)
			ng := kb.IAdd(tileNBase, loc)
			ok := kb.ULt(ng, N)
			ws := kb.Select(kb.TF32, ok, kb.LoadF32(wScBuf, kb.IMul(kb.Select(kb.TU32, ok, ng, kb.C0), nBlk)), kb.CF0)
			kb.StoreSharedF32(smemWSc, ptrSWSc, loc, ws)
		})
		for r := 0; r < 2; r++ {
			xv := kb.LoadVec4U32(xRowBuf[r], kb.C0)
			wv := kb.LoadVec4U32(wRowBuf[r], kb.C0)
			storeV4ToLDS(smemA, ptrSA, smBaseArr[r], xv)
			storeV4ToLDS(smemB, ptrSB, smBaseArr[r], wv)
		}
		kb.WorkgroupBarrier()

		scRowM := kb.IAdd(tileMBase, lid)
		scOkM := kb.ULt(scRowM, M)
		scBaseM := kb.IMul(kb.Select(kb.TU32, scOkM, scRowM, kb.C0), nBlk)
		scLocN := kb.ISub(lid, c128)
		scRowN := kb.IAdd(tileNBase, scLocN)
		scOkN := kb.ULt(scRowN, N)
		scBaseN := kb.IMul(kb.Select(kb.TU32, scOkN, scRowN, kb.C0), nBlk)
		isLidLo := kb.ULt(lid, c128)
		c4U64 := kb.M.ConstantU64(kb.TU64, 4)
		scRowAddrM := kb.IAddU64(xScAddr, kb.IMulU64(kb.U32ToU64(scBaseM), c4U64))
		scRowAddrN := kb.IAddU64(wScAddr, kb.IMulU64(kb.U32ToU64(scBaseN), c4U64))
		scRowBuf := kb.U64ToBuf(kb.PtrBufF32, kb.Select(kb.TU64, isLidLo, scRowAddrM, scRowAddrN))
		scOk := kb.Select(kb.TBool, isLidLo, scOkM, scOkN)

		kb.ForU32(kb.C0, K, cOuter, func(kOuter uint32) {
			for i := 0; i < 8; i++ {
				kb.M.Op(OpStore, vC[i], cNullC)
			}
			// Pipelined subOff = 64 .. kBlock-64: overlap global loads with 32 WMMAs (DontUnroll keeps CodeB << 32 KB L0 I$!)
			kb.ForU32DontUnroll(c64, cOuter, c64, func(subOff uint32) {
				kNextV4 := kb.Shr(kb.IAdd(kOuter, subOff), kb.C4)
				var pA [2]uint32
				var pB [2]uint32
				for r := 0; r < 2; r++ {
					pA[r] = kb.LoadVec4U32(xRowBuf[r], kNextV4)
					pB[r] = kb.LoadVec4U32(wRowBuf[r], kNextV4)
				}
				emitCompute32WMMA()
				kb.WorkgroupBarrier()
				for r := 0; r < 2; r++ {
					storeV4ToLDS(smemA, ptrSA, smBaseArr[r], pA[r])
					storeV4ToLDS(smemB, ptrSB, smBaseArr[r], pB[r])
				}
				kb.WorkgroupBarrier()
			})

			// Unbroken pipeline: prefetch NEXT kOuter's subOff=0 + NEXT block scales BEFORE final tile WMMA + F32 flush!
			kNextOuter := kb.IAdd(kOuter, cOuter)
			hasNext := kb.ULt(kNextOuter, K)
			kNextV4 := kb.Shr(kb.Select(kb.TU32, hasNext, kNextOuter, kb.C0), kb.C4)
			bNext := kb.Shr(kb.Select(kb.TU32, hasNext, kNextOuter, kb.C0), cBlkShift)
			var pA [2]uint32
			var pB [2]uint32
			for r := 0; r < 2; r++ {
				pA[r] = kb.LoadVec4U32(xRowBuf[r], kNextV4)
				pB[r] = kb.LoadVec4U32(wRowBuf[r], kNextV4)
			}
			prefSc := kb.Select(kb.TF32, scOk, kb.LoadF32(scRowBuf, bNext), kb.CF0)

			// Final subOff = kBlock-64 tile WMMA (overlapped with next block's data + scale global loads!)
			emitCompute32WMMA()

			// Direct register-only RDNA4 S32 -> scaled F32 accumulation:
			// Batch all 8 xSc LDS loads + 16 S32ToF32 conversions per hm to hide LDS latency & unlock dual-issue FMA!
			wSc0 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, rnLane))
			wSc1 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, kb.IAdd(c16, rnLane)))
			for hm := uint32(0); hm < 4; hm++ {
				mat0 := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat0, vC[hm*2])
				mat1 := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat1, vC[hm*2+1])
				hmBase := kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16))
				var xScs [8]uint32
				var f0s [8]uint32
				var f1s [8]uint32
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, kb.IAdd(hmBase, rm))
					f0s[eIdx] = kb.S32ToF32(kb.Extract(kb.TS32, mat0, eIdx))
					f1s[eIdx] = kb.S32ToF32(kb.Extract(kb.TS32, mat1, eIdx))
				}
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					prev0 := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev0, vAccF[hm*2][eIdx])
					kb.M.Op(OpStore, vAccF[hm*2][eIdx], kb.FMA(f0s[eIdx], kb.FMul(xScs[eIdx], wSc0), prev0))
					prev1 := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev1, vAccF[hm*2+1][eIdx])
					kb.M.Op(OpStore, vAccF[hm*2+1][eIdx], kb.FMA(f1s[eIdx], kb.FMul(xScs[eIdx], wSc1), prev1))
				}
			}

			// Commit next block's prefetched data + scales into LDS (0 global loads after barrier!)
			kb.If(hasNext, func() {
				kb.WorkgroupBarrier()
				kb.IfElse(isLidLo, func() {
					kb.StoreSharedF32(smemXSc, ptrSXSc, lid, prefSc)
				}, func() {
					kb.StoreSharedF32(smemWSc, ptrSWSc, scLocN, prefSc)
				})
				for r := 0; r < 2; r++ {
					storeV4ToLDS(smemA, ptrSA, smBaseArr[r], pA[r])
					storeV4ToLDS(smemB, ptrSB, smBaseArr[r], pB[r])
				}
				kb.WorkgroupBarrier()
			})
		})

		// Unified single-copy epilogue through smemA (subM=0, 16x130 F32) + smemB (subM=1, 16x130 F32):
		// 256B coalesced StoreVec4U32NT (FP16) & 512B Wave32 coalesced StoreVec4U32NT (F32), CodeB << 32 KB!
		kb.WorkgroupBarrier()
		yV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, yAddr)
		isAligned8 := kb.IEq(kb.BitAnd(N, kb.M.ConstantU32(kb.TU32, 7)), kb.C0)
		isAligned4 := kb.IEq(kb.BitAnd(N, kb.C3), kb.C0)
		isFastF16 := kb.LogAnd(isOutF16, isAligned8)
		isFastF32 := kb.LogAnd(kb.IEq(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, 5)), kb.C0), isAligned4)
		c130 := kb.M.ConstantU32(kb.TU32, 130)
		isSubM0 := kb.IEq(subM, kb.C0)
		stR16 := kb.Shr(lid, kb.C4)                            // 0..15 (for FP16 256B store)
		stC16 := kb.BitAnd(lid, c15)                           // 0..15
		stC16F32 := kb.Shl(stC16, kb.C3)                       // 0, 8, ..., 120
		nDiv8 := kb.Shr(N, kb.C3)
		colGlobV8 := kb.IAdd(kb.Shr(tileNBase, kb.C3), stC16)
		colOk8 := kb.ULt(colGlobV8, nDiv8)
		stR8 := kb.Shr(lid, kb.C5)                             // 0..7 (for F32 512B store)
		stC32 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31
		stC32F32 := kb.Shl(stC32, kb.C2)                       // 0, 4, ..., 124
		nDiv4 := kb.Shr(N, kb.C2)
		colGlobV4 := kb.IAdd(kb.Shr(tileNBase, kb.C2), stC32)
		colOk4 := kb.ULt(colGlobV4, nDiv4)
		stR2 := kb.Shr(lid, kb.C7)                             // 0..1 (for rare fallback)
		stC128 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127))
		colGlob128 := kb.IAdd(tileNBase, stC128)
		colOk128 := kb.ULt(colGlob128, N)
		_ = isEvenCol

		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				colF32 := kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					acc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, acc, vAccF[ci][eIdx])
					val := kb.FMul(acc, gScale)
					val = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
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
			kb.IfElse(isFastF32, func() {
				for sR := uint32(0); sR < 2; sR++ {
					r16 := kb.IAdd(kb.M.ConstantU32(kb.TU32, sR*8), stR8)
					sBase := kb.IAdd(kb.IMul(r16, c130), stC32F32)
					m0 := kb.IAdd(tileMBase, kb.IAdd(hmOff, r16))
					kb.If(kb.LogAnd(kb.ULt(m0, M), colOk4), func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemA, ptrSA, sBase),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C1)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C2)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C3)),
						)
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m0, nDiv4), colGlobV4), v4)
					})
					m1 := kb.IAdd(m0, c64)
					kb.If(kb.LogAnd(kb.ULt(m1, M), colOk4), func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemB, ptrSB, sBase),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C1)),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C2)),
							kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(sBase, kb.C3)),
						)
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m1, nDiv4), colGlobV4), v4)
					})
				}
			}, func() {
				kb.IfElse(isFastF16, func() {
					sBase := kb.IAdd(kb.IMul(stR16, c130), stC16F32)
					pack8 := func(smem, ptrS uint32) uint32 {
						var pk [4]uint32
						for p := uint32(0); p < 4; p++ {
							f0 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, p*2))))
							f1 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, p*2+1))))
							pk[p] = kb.PackHalf2x16(f0, f1)
						}
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, pk[0], pk[1], pk[2], pk[3])
						return v4
					}
					m0 := kb.IAdd(tileMBase, kb.IAdd(hmOff, stR16))
					kb.If(kb.LogAnd(kb.ULt(m0, M), colOk8), func() {
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m0, nDiv8), colGlobV8), pack8(smemA, ptrSA))
					})
					m1 := kb.IAdd(m0, c64)
					kb.If(kb.LogAnd(kb.ULt(m1, M), colOk8), func() {
						kb.StoreVec4U32NT(yV4Buf, kb.IAdd(kb.IMul(m1, nDiv8), colGlobV8), pack8(smemB, ptrSB))
					})
				}, func() {
					// Rare fallback for isAccum or unaligned edge-shape N
					kb.ForU32DontUnroll(kb.C0, c16, kb.C2, func(rStep uint32) {
						r16 := kb.IAdd(rStep, stR2)
						sIdx := kb.IAdd(kb.IMul(r16, c130), stC128)
						emitHalf := func(smem, ptrS, mOff uint32) {
							mg := kb.IAdd(tileMBase, kb.IAdd(mOff, kb.IAdd(hmOff, r16)))
							kb.If(kb.LogAnd(kb.ULt(mg, M), colOk128), func() {
								fv := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, sIdx))
								kb.IfElse(isOutF16, func() {
									fv1 := kb.SubgroupShuffleXorF32(fv, kb.C1)
									kb.If(kb.IEq(kb.BitAnd(stC128, kb.C1), kb.C0), func() {
										kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mg, nDiv2), kb.Shr(colGlob128, kb.C1)), kb.PackHalf2x16(fv, fv1))
									})
								}, func() {
									yIdx := kb.IAdd(kb.IMul(mg, N), colGlob128)
									kb.IfElse(isAccum, func() {
										kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), fv))
									}, func() {
										kb.StoreF32(yBuf, yIdx, fv)
									})
								})
							})
						}
						emitHalf(smemA, ptrSA, kb.C0)
						emitHalf(smemB, ptrSB, c64)
					})
				})
			})
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
	}

	return kb.EndMain()
}

// GemmS8Coop64x128Per256Shader is a high-occupancy 64x128x64 Per-256-block S8xS8->S32 CoopMatrix GEMM!
// Halves accumulator VGPRs (vC[4]+vAccF[4][8] = 64 vs 128!) & LDS (14.6 KB vs 19.5 KB) -> VGPR<=128, W/SM=12 (3 WGs/CU)!
// Grid = (ceil(N/128), ceil(M/64), 1), local_size_x = 256 (8 Wave32s: 2M x 4N, each wave computes 2x2 = 4 tiles of 16x16!).
func GemmS8Coop64x128Per256Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS = 4,608 (A) + 9,216 (B) + 768 (Sc) = 14,592 B (fits 4 WGs/CU!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 18)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * 18)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(64)
	smemWSc, ptrSWSc := kb.DeclareWorkgroupF32(128)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32 // 2M x 2N = ONLY 32 VGPRs!
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
	}
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAccF [4][8]uint32 // ONLY 32 VGPRs!
	for ti := 0; ti < 4; ti++ {
		for e := 0; e < 8; e++ {
			vAccF[ti][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAccF[ti][e], StorageFunction)
		}
	}
	tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vPrefA := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnV4U32, vPrefA, StorageFunction)
	var vPrefB [2]uint32
	for r := 0; r < 2; r++ {
		vPrefB[r] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnV4U32, vPrefB[r], StorageFunction)
	}
	for i := 0; i < 4; i++ {
		kb.M.Op(OpStore, vC[i], cNullC)
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, vAccF[i][e], kb.CF0)
		}
	}

	xAddr := kb.LoadPC(0, kb.TU64)
	wAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	wScAddr := kb.LoadPC(4, kb.TU64)
	M := kb.LoadPC(5, kb.TU32)
	N := kb.LoadPC(6, kb.TU32)
	K := kb.LoadPC(7, kb.TU32)
	gScale := kb.LoadPC(8, kb.TF32)
	flags := kb.LoadPC(9, kb.TU32)

	// 16-wide M-group L2 cache tile swizzle (16 x 64 = 1024 tokens -> same L2 reuse as 8x128!)
	gridN := kb.Shr(kb.IAdd(N, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	gridM := kb.Shr(kb.IAdd(M, kb.M.ConstantU32(kb.TU32, 63)), kb.C6)
	pid := kb.IAdd(kb.IMul(kb.WGIdY(), gridN), kb.WGIdX())
	numInGrp := kb.Shl(gridN, kb.C4) // 16 * gridN
	grpID := kb.UDiv(pid, numInGrp)
	firstM := kb.Shl(grpID, kb.C4)
	remM := kb.ISub(gridM, firstM)
	grpSizeM := kb.Select(kb.TU32, kb.ULt(remM, c16), remM, c16)
	inGrp := kb.ISub(pid, kb.IMul(grpID, numInGrp))
	wgM := kb.IAdd(firstM, kb.UMod(inGrp, grpSizeM))
	wgN := kb.UDiv(inGrp, grpSizeM)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1 (32 rows each = 2x16)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 cols each = 2x16)

	tileMBase := kb.IMul(wgM, c64)
	tileNBase := kb.IMul(wgN, c128)
	subMInWG := kb.Shl(subM, kb.C5) // 0 or 32
	subNInWG := kb.Shl(subN, kb.C5) // 0, 32, 64, 96
	subMBase := kb.IAdd(tileMBase, subMInWG)
	subNBase := kb.IAdd(tileNBase, subNInWG)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xAddr)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	yU32Buf := kb.U64ToBuf(kb.PtrBufU32, yAddr)
	xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
	wScBuf := kb.U64ToBuf(kb.PtrBufF32, wScAddr)

	kDiv16 := kb.Shr(K, kb.C4)
	nb256 := kb.Shr(K, kb.C8)
	ldRow0 := kb.Shr(lid, kb.C2)       // 0..63
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

	smBaseA := kb.IAdd(kb.IMul(ldRow0, c18), ldColU32)
	mGlobA := kb.IAdd(tileMBase, ldRow0)
	mOkA := kb.ULt(mGlobA, M)
	mRowBaseV4 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOkA, mGlobA, kb.C0), kDiv16), ldColV4)

	var nOkArr [2]uint32
	var nRowBaseV4 [2]uint32
	var smBaseB [2]uint32
	for r := uint32(0); r < 2; r++ {
		rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, r*64))
		smBaseB[r] = kb.IAdd(kb.IMul(rLoc, c18), ldColU32)
		nGlob := kb.IAdd(tileNBase, rLoc)
		nOkArr[r] = kb.ULt(nGlob, N)
		nRowBaseV4[r] = kb.IAdd(kb.IMul(kb.Select(kb.TU32, nOkArr[r], nGlob, kb.C0), kDiv16), ldColV4)
	}

	subMOff := kb.IMul(subMInWG, c18)
	subNOff := kb.IMul(subNInWG, c18)
	emitCompute16WMMA := func() {
		var cReg [4]uint32
		for i := 0; i < 4; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*4)
			pA0 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, pA0, smemA, kb.IAdd(subMOff, kOff))
			pA1 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, pA1, smemA, kb.IAdd(subMOff, kb.M.ConstantU32(kb.TU32, 16*18+ks*4)))
			pB0 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(subNOff, kOff))
			pB1 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(subNOff, kb.M.ConstantU32(kb.TU32, 16*18+ks*4)))
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, pA0, cRowMajor, c18)
			a1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, pA1, cRowMajor, c18)
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, pB0, cColMajor, c18)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, pB1, cColMajor, c18)
			n0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a0, b0, cReg[0], matOps)
			n1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, a0, b1, cReg[1], matOps)
			n2 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n2, a1, b0, cReg[2], matOps)
			n3 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n3, a1, b1, cReg[3], matOps)
			cReg[0], cReg[1], cReg[2], cReg[3] = n0, n1, n2, n3
		}
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
	}
	storeV4ToLDS := func(smem, ptrS, smBase, v, ok uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			w := kb.Select(kb.TU32, ok, kb.Extract(kb.TU32, v, wi), kb.C0)
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
		}
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isAccum := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
	isSiLU := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	isOutF16 := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	nDiv2 := kb.Shr(N, kb.C1)

	scRowM := kb.IAdd(tileMBase, lid)
	scOkM := kb.ULt(scRowM, M)
	scBaseM := kb.IMul(kb.Select(kb.TU32, scOkM, scRowM, kb.C0), nb256)
	scLocN := kb.ISub(lid, c128)
	scRowN := kb.IAdd(tileNBase, scLocN)
	scOkN := kb.ULt(scRowN, N)
	scBaseN := kb.IMul(kb.Select(kb.TU32, scOkN, scRowN, kb.C0), nb256)
	isScM := kb.ULt(lid, c64)
	isScN := kb.UGe(lid, c128)

	// Preload kOuter=0, subOff=0 + block 0 scales
	kb.If(isScM, func() {
		kb.StoreSharedF32(smemXSc, ptrSXSc, lid, kb.Select(kb.TF32, scOkM, kb.LoadF32(xScBuf, scBaseM), kb.CF0))
	})
	kb.If(isScN, func() {
		kb.StoreSharedF32(smemWSc, ptrSWSc, scLocN, kb.Select(kb.TF32, scOkN, kb.LoadF32(wScBuf, scBaseN), kb.CF0))
	})
	storeV4ToLDS(smemA, ptrSA, smBaseA, kb.LoadVec4U32(xV4Buf, mRowBaseV4), mOkA)
	for r := 0; r < 2; r++ {
		storeV4ToLDS(smemB, ptrSB, smBaseB[r], kb.LoadVec4U32(wV4Buf, nRowBaseV4[r]), nOkArr[r])
	}
	kb.WorkgroupBarrier()

	kb.ForU32(kb.C0, K, c256, func(kOuter uint32) {
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cNullC)
		}
		kb.ForU32(c64, c256, c64, func(subOff uint32) {
			kNextV4 := kb.Shr(kb.IAdd(kOuter, subOff), kb.C4)
			kb.M.Op(OpStore, vPrefA, kb.LoadVec4U32(xV4Buf, kb.IAdd(mRowBaseV4, kNextV4)))
			for r := 0; r < 2; r++ {
				kb.M.Op(OpStore, vPrefB[r], kb.LoadVec4U32(wV4Buf, kb.IAdd(nRowBaseV4[r], kNextV4)))
			}
			emitCompute16WMMA()
			kb.WorkgroupBarrier()
			pa := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TVec4U32, pa, vPrefA)
			storeV4ToLDS(smemA, ptrSA, smBaseA, pa, mOkA)
			for r := 0; r < 2; r++ {
				pb := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, pb, vPrefB[r])
				storeV4ToLDS(smemB, ptrSB, smBaseB[r], pb, nOkArr[r])
			}
			kb.WorkgroupBarrier()
		})

		kNextOuter := kb.IAdd(kOuter, c256)
		hasNext := kb.ULt(kNextOuter, K)
		kNextV4 := kb.Shr(kb.Select(kb.TU32, hasNext, kNextOuter, kb.C0), kb.C4)
		kb.M.Op(OpStore, vPrefA, kb.LoadVec4U32(xV4Buf, kb.IAdd(mRowBaseV4, kNextV4)))
		for r := 0; r < 2; r++ {
			kb.M.Op(OpStore, vPrefB[r], kb.LoadVec4U32(wV4Buf, kb.IAdd(nRowBaseV4[r], kNextV4)))
		}
		emitCompute16WMMA()

		wSc0 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, rnLane))
		wSc1 := kb.LoadSharedF32(smemWSc, ptrSWSc, kb.IAdd(subNInWG, kb.IAdd(c16, rnLane)))
		for hm := uint32(0); hm < 2; hm++ {
			var xScs [8]uint32
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
				xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm)))
			}
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wSc := wSc0
				if hn == 1 {
					wSc = wSc1
				}
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					s32Val := kb.Extract(kb.TS32, mat, eIdx)
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, vAccF[ci][eIdx])
					kb.M.Op(OpStore, vAccF[ci][eIdx], kb.FMA(kb.S32ToF32(s32Val), kb.FMul(xScs[eIdx], wSc), prev))
				}
			}
		}
		kb.If(hasNext, func() {
			kb.WorkgroupBarrier()
			bNext := kb.Shr(kNextOuter, kb.C8)
			kb.If(isScM, func() {
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, kb.Select(kb.TF32, scOkM, kb.LoadF32(xScBuf, kb.IAdd(scBaseM, bNext)), kb.CF0))
			})
			kb.If(isScN, func() {
				kb.StoreSharedF32(smemWSc, ptrSWSc, scLocN, kb.Select(kb.TF32, scOkN, kb.LoadF32(wScBuf, kb.IAdd(scBaseN, bNext)), kb.CF0))
			})
			pa := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TVec4U32, pa, vPrefA)
			storeV4ToLDS(smemA, ptrSA, smBaseA, pa, mOkA)
			for r := 0; r < 2; r++ {
				pb := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TVec4U32, pb, vPrefB[r])
				storeV4ToLDS(smemB, ptrSB, smBaseB[r], pb, nOkArr[r])
			}
			kb.WorkgroupBarrier()
		})
	})

	for hm := uint32(0); hm < 2; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			nGlob := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
			nOk := kb.ULt(nGlob, N)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
				mGlob := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
				mOk := kb.ULt(mGlob, M)
				acc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, acc, vAccF[ci][eIdx])
				val := kb.FMul(acc, gScale)
				val = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
				kb.IfElse(isOutF16, func() {
					val1 := kb.SubgroupShuffleXorF32(val, kb.C1)
					pk := kb.PackHalf2x16(val, val1)
					kb.If(kb.LogAnd(kb.LogAnd(mOk, nOk), isEvenCol), func() {
						kb.StoreU32(yU32Buf, kb.IAdd(kb.IMul(mGlob, nDiv2), kb.Shr(nGlob, kb.C1)), pk)
					})
				}, func() {
					kb.If(kb.LogAnd(mOk, nOk), func() {
						yIdx := kb.IAdd(kb.IMul(mGlob, N), nGlob)
						kb.IfElse(isAccum, func() {
							kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
						}, func() {
							kb.StoreF32(yBuf, yIdx, val)
						})
					})
				})
			}
		}
	}
	return kb.EndMain()
}

// GemmFP16Coop128x128Shader computes Y[M, N] = gScale * (X_F32[M, K] @ W[N, K]^T) using 197-TFLOPS 128x128x32 FP16 CoopMatrix!
// W is FP16 (wIsF32=false: ssmOut, attnOutput, hcDown, hcUp, ffnDownShexp, BF16 gates) or F32 (wIsF32=true: Router).
// Reads F32 X directly on-the-fly (ZERO ConvertF32ToFP16 calls!), 28.7 KB LDS -> 2 WGs/CU = 16 waves/CU.
// Supports Flags: bit0 = Y += out, bit1 = SiLU(out * 0.25). Grid = (ceil(N/128), ceil(M/128), 1), local_size_x = 256.
func GemmFP16Coop128x128Shader(wIsF32 bool) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c32 := kb.C32
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c40 := kb.M.ConstantU32(kb.TU32, 40)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cF16Zero := kb.M.ConstantNull(tF16)

	declSharedF16 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tF16, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tF16)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	// 28.7 KB LDS -> 2 WGs/CU = 16 waves/CU
	smemA, ptrSA := declSharedF16(128 * 40)
	smemB, ptrSB := declSharedF16(128 * 40)
	smemC, ptrSC := kb.DeclareWorkgroupF32(8 * 256)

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
	M := kb.LoadPC(5, kb.TU32)
	N := kb.LoadPC(6, kb.TU32)
	K := kb.LoadPC(7, kb.TU32)
	gScale := kb.LoadPC(8, kb.TF32)
	flags := kb.LoadPC(9, kb.TU32)

	// 8-wide M-group L2 cache tile swizzle: 8x L2 reuse on W & X tiles for large M=18432 GEMMs!
	gridN := kb.Shr(kb.IAdd(N, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	gridM := kb.Shr(kb.IAdd(M, kb.M.ConstantU32(kb.TU32, 127)), kb.C7)
	pid := kb.IAdd(kb.IMul(kb.WGIdY(), gridN), kb.WGIdX())
	numInGrp := kb.Shl(gridN, kb.C3) // 8 * gridN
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

	xV4F32Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	wV4F32Buf := kb.U64ToBuf(kb.PtrBufVec4F32, wAddr)
	wV4U32Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	kDiv4 := kb.Shr(K, kb.C2)
	kDiv8 := kb.Shr(K, kb.C3)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)

	// A load mapping: 256 threads = 32 rows x 8 vec4_f32 (32 elems/row) -> 4 passes for 128 rows!
	ldRowF32 := kb.Shr(lid, kb.C3)     // 0..31
	ldColF32V4 := kb.BitAnd(lid, kb.C7) // 0..7
	ldColF32 := kb.Shl(ldColF32V4, kb.C2)
	// B (FP16) load mapping: 256 threads = 64 rows x 4 uvec4 (32 FP16/row) -> 2 passes for 128 rows!
	ldRowU16 := kb.Shr(lid, kb.C2)     // 0..63
	ldColU16V4 := kb.BitAnd(lid, kb.C3) // 0..3
	ldColU16 := kb.Shl(ldColU16V4, kb.C3)

	var ptrA [4][2]uint32
	var ptrB [2][2]uint32
	for hm := uint32(0); hm < 4; hm++ {
		mOff := kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), c40)
		for ks := uint32(0); ks < 2; ks++ {
			ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[hm][ks], smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*16)))
		}
	}
	for hn := uint32(0); hn < 2; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, hn*16)), c40)
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(nOff, kb.M.ConstantU32(kb.TU32, ks*16)))
		}
	}

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	kb.ForU32(kb.C0, K, c32, func(kBase uint32) {
		kBaseV4 := kb.Shr(kBase, kb.C2)
		kBaseV8 := kb.Shr(kBase, kb.C3)

		// Load A [128 x 32] F32 -> FP16 into smemA
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			rLoc := kb.IAdd(ldRowF32, kb.M.ConstantU32(kb.TU32, rStep))
			smBase := kb.IAdd(kb.IMul(rLoc, c40), ldColF32)
			mGlob := kb.IAdd(tileMBase, rLoc)
			mOk := kb.ULt(mGlob, M)
			mSafe := kb.Select(kb.TU32, mOk, mGlob, kb.C0)
			xv := kb.LoadVec4F32(xV4F32Buf, kb.IAdd(kb.IMul(mSafe, kDiv4), kb.IAdd(kBaseV4, ldColF32V4)))
			for wi := uint32(0); wi < 4; wi++ {
				xf := kb.ExtF32(GLSLFClamp, kb.Extract(kb.TF32, xv, wi), cfClampLo, cfClampHi)
				xE := kb.M.NewID()
				kb.M.Op(OpFConvert, tF16, xE, xf)
				pa := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSA, pa, smemA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
				kb.M.Op(OpStore, pa, kb.Select(tF16, mOk, xE, cF16Zero))
			}
		}

		// Load B [128 x 32] FP16 (or F32) into smemB
		if wIsF32 {
			for rStep := uint32(0); rStep < 128; rStep += 32 {
				rLoc := kb.IAdd(ldRowF32, kb.M.ConstantU32(kb.TU32, rStep))
				smBase := kb.IAdd(kb.IMul(rLoc, c40), ldColF32)
				nGlob := kb.IAdd(tileNBase, rLoc)
				nOk := kb.ULt(nGlob, N)
				nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
				wv := kb.LoadVec4F32(wV4F32Buf, kb.IAdd(kb.IMul(nSafe, kDiv4), kb.IAdd(kBaseV4, ldColF32V4)))
				for wi := uint32(0); wi < 4; wi++ {
					wf := kb.ExtF32(GLSLFClamp, kb.Extract(kb.TF32, wv, wi), cfClampLo, cfClampHi)
					wE := kb.M.NewID()
					kb.M.Op(OpFConvert, tF16, wE, wf)
					pb := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
					kb.M.Op(OpStore, pb, kb.Select(tF16, nOk, wE, cF16Zero))
				}
			}
		} else {
			for rStep := uint32(0); rStep < 128; rStep += 64 {
				rLoc := kb.IAdd(ldRowU16, kb.M.ConstantU32(kb.TU32, rStep))
				smBase := kb.IAdd(kb.IMul(rLoc, c40), ldColU16)
				nGlob := kb.IAdd(tileNBase, rLoc)
				nOk := kb.ULt(nGlob, N)
				nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
				wv := kb.LoadVec4U32(wV4U32Buf, kb.IAdd(kb.IMul(nSafe, kDiv8), kb.IAdd(kBaseV8, ldColU16V4)))
				for wi := uint32(0); wi < 4; wi++ {
					packed := kb.Extract(kb.TU32, wv, wi)
					lo16 := kb.M.NewID()
					kb.M.Op(OpUConvert, kb.TU16, lo16, kb.BitAnd(packed, cFFFF))
					loE := kb.M.NewID()
					kb.M.Op(OpBitcast, tF16, loE, lo16)
					pb0 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb0, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi*2)))
					kb.M.Op(OpStore, pb0, kb.Select(tF16, nOk, loE, cF16Zero))

					hi16 := kb.M.NewID()
					kb.M.Op(OpUConvert, kb.TU16, hi16, kb.Shr(packed, kb.C16))
					hiE := kb.M.NewID()
					kb.M.Op(OpBitcast, tF16, hiE, hi16)
					pb1 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb1, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi*2+1)))
					kb.M.Op(OpStore, pb1, kb.Select(tF16, nOk, hiE, cF16Zero))
				}
			}
		}

		kb.WorkgroupBarrier()

		var cReg [8]uint32
		for i := 0; i < 8; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 2; ks++ {
			var a [4]uint32
			for hm := 0; hm < 4; hm++ {
				a[hm] = kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a[hm], ptrA[hm][ks], cRowMajor, c40)
			}
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c40)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c40)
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
		kb.WorkgroupBarrier()
	})

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shr(lane, kb.C4)
	isAccum := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
	isSiLU := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			nGlob := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
			nOk := kb.ULt(nGlob, N)
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mat, vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, mat, cRowMajor, c16)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
				rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx*2))
				mGlob := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
				kb.If(kb.LogAnd(kb.ULt(mGlob, M), nOk), func() {
					val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, flat)), gScale)
					val = kb.Select(kb.TF32, isSiLU, kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
					yIdx := kb.IAdd(kb.IMul(mGlob, N), nGlob)
					kb.IfElse(isAccum, func() {
						kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
					}, func() {
						kb.StoreF32(yBuf, yIdx, val)
					})
				})
			}
		}
	}
	return kb.EndMain()
}
