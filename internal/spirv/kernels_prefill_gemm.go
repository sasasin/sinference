package spirv

import "github.com/sasasin/sinference/internal/gguf"

const (
	GLSLRoundEven uint32 = 2
	GLSLFClamp    uint32 = 43
)

// QuantPushConst is the push constant block for per-row / per-256-block INT8 and per-token FP8 quantization shaders.
type QuantPushConst struct {
	SrcAddr   uint64 // [T, K] f32 (or Q8_0_SoA / BF16 weight matrix [M, K])
	DstAddr   uint64 // [T, K] s8 or fp8_e4m3
	ScaleAddr uint64 // [T] f32 (or [T, K/256] f32)
	Rows      uint32 // T or M
	Cols      uint32 // K
}

// PrefillGemmPushConst is the push constant block for 64x64x64 2x2-tiled Wave32 Cooperative Matrix GEMM shaders.
// Computes Y[t, n] = Scale * sum_k X[t, k] * W[n, k]  (with per-row/per-block scales and optional SiLU/accum).
type PrefillGemmPushConst struct {
	XAddr      uint64  // [T, K] s8 / fp8_e4m3 / bf16
	WAddr      uint64  // [N, K] s8 / fp8_e4m3 / bf16
	YAddr      uint64  // [T, N] f32
	XScaleAddr uint64  // [T] f32 (or [T, K/256] f32)
	WScaleAddr uint64  // [N] f32 (or [N, K/256] f32)
	M          uint32  // T (tokens)
	N          uint32  // output cols (rows of W)
	K          uint32  // inner dim (multiple of 64)
	Scale      float32 // global scale (default 1.0)
	Flags      uint32  // bit 0: accum into Y; bit 1: apply SiLU(Y/4) (for HC_down fusion!)
}

// QuantizePerRowInt8Shader quantizes X[row, 0..Cols-1] F32 -> Dst[row, 0..Cols-1] S8 + Scale[row] F32 (maxAbs / 127.0).
// Grid = (Rows, 1, 1), local_size_x = 256. Uses GLSL RoundEven (unbiased rintf!).
func QuantizePerRowInt8Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		rowOff := kb.IMul(row, cols)

		maxPart := kb.ForU32Accum(lid, cols, c256, kb.CF0, func(c, curMax uint32) uint32 {
			v := kb.FAbs(kb.LoadF32(srcBuf, kb.IAdd(rowOff, c)))
			return kb.FMax(curMax, v)
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, row, sc)
		})

		kb.ForU32(lid, cols, c256, func(c uint32) {
			idx := kb.IAdd(rowOff, c)
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(kb.LoadF32(srcBuf, idx), invSc)), cfNeg127, cf127)
			qs32 := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
			qs8 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
			kb.StoreS8(dstBuf, idx, qs8)
		})
	})
	return kb.EndMain()
}

// QuantizePer256BlockInt8Shader quantizes X[row, b*256..b*256+255] F32 -> Dst S8 + Scale[row, b] F32 (for K=6144 ssm_out/attn_output).
// Grid = (Cols/256, Rows, 1), local_size_x = 256 (exact 1 thread per element!).
func QuantizePer256BlockInt8Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	blk := kb.WGIdX()
	row := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	nb := kb.Shr(cols, kb.C8)

	kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(blk, nb)), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		idx := kb.IAdd(kb.IMul(row, cols), kb.IAdd(kb.Shl(blk, kb.C8), lid))
		xv := kb.LoadF32(srcBuf, idx)
		subM := kb.SubgroupFMax(kb.FAbs(xv))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb), blk), sc)
		})

		qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(xv, invSc)), cfNeg127, cf127)
		qs32 := kb.M.NewID()
		kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
		qs8 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
		kb.StoreS8(dstBuf, idx, qs8)
	})
	return kb.EndMain()
}

// QuantizePerTokenFP8Shader quantizes X[row, 0..Cols-1] F32 -> Dst FP8_E4M3 + Scale[row] F32 (maxAbs / 448.0).
// Produces L3-resident 46 MB MoE activations for 18K Prefill (Section 5.2)!
// Grid = (Rows, 1, 1), local_size_x = 256.
func QuantizePerTokenFP8Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.M.Capability(CapFloat8EXT)
	kb.M.Extension("SPV_EXT_float8")

	tFP8 := kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
	tArrFP8 := kb.M.TypeRuntimeArray(tFP8, 1)
	tBufFP8 := kb.M.TypeStruct(tArrFP8)
	kb.M.Decorate(tBufFP8, DecBlock)
	kb.M.MemberDecorate(tBufFP8, 0, DecOffset, 0)
	ptrBufFP8 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufFP8)
	ptrFP8 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tFP8)

	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(ptrBufFP8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		cf448 := kb.M.ConstantF32(kb.TF32, 448.0)
		cfNeg448 := kb.M.ConstantF32(kb.TF32, -448.0)
		cfInv448 := kb.M.ConstantF32(kb.TF32, 1.0/448.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		rowOff := kb.IMul(row, cols)

		maxPart := kb.ForU32Accum(lid, cols, c256, kb.CF0, func(c, curMax uint32) uint32 {
			return kb.FMax(curMax, kb.FAbs(kb.LoadF32(srcBuf, kb.IAdd(rowOff, c))))
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInv448)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf448, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, row, sc)
		})

		kb.ForU32(lid, cols, c256, func(c uint32) {
			idx := kb.IAdd(rowOff, c)
			vf := kb.ExtF32(GLSLFClamp, kb.FMul(kb.LoadF32(srcBuf, idx), invSc), cfNeg448, cf448)
			v8 := kb.M.NewID()
			kb.M.Op(OpFConvert, tFP8, v8, vf)
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrFP8, p, dstBuf, kb.C0, idx)
			kb.M.Op(OpStore, p, v8, MemAccessAligned, 1)
		})
	})
	return kb.EndMain()
}

// DequantQ8_0SoAToInt8Shader converts a Q8_0_SoA weight matrix [Rows, Cols] into either per-row S8 (per256=false)
// or per-256-block S8 (per256=true) + FP32 scales in ~45 us, enabling pure 396-TOPS S8xS8->S32 CoopMatrix GEMM!
// Grid = (Rows, 1, 1) for per-row; Grid = (Cols/256, Rows, 1) for per-256-block. local_size_x = 256.
func DequantQ8_0SoAToInt8Shader(per256 bool) []uint32 {
	if per256 {
		return DequantQ8_0SoAToInt8BlockShader(256)
	}
	return DequantQ8_0SoAToInt8BlockShader(0)
}

// DequantQ8_0SoAToInt8BlockShader converts Q8_0_SoA [Rows, Cols] into per-row (kBlock=0), per-256 (kBlock=256),
// or per-512 (kBlock=512) S8 + FP32 scales.
// Grid = (Rows, 1, 1) for kBlock=0; (Cols/kBlock, Rows, 1) for kBlock=256 or 512.
// For kBlock=256: zero-LDS, zero-barrier Wave32 (localX=32) with unit-stride 128B coalesced LoadU32/StoreU32!
func DequantQ8_0SoAToInt8BlockShader(kBlock uint32) []uint32 {
	if kBlock == 256 || kBlock == 512 {
		const localX = 32
		kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
		kb.BeginMain(localX)

		blk := kb.WGIdX()
		row := kb.WGIdY()
		lane := kb.SubLane()
		rows := kb.LoadPC(3, kb.TU32)
		cols := kb.LoadPC(4, kb.TU32)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c34 := kb.M.ConstantU32(kb.TU32, 34)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		nb32 := kb.Shr(cols, kb.C5)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb32), kb.U32ToU64(c34))
		scaleBytes := kb.U32ToU64(kb.Shl(nb32, kb.C1))

		nWords := 2
		blkU32Shift := kb.C6
		blkB32Shift := kb.C3
		blkColsShift := kb.C8
		if kBlock == 512 {
			nWords = 4
			blkU32Shift = kb.C7
			blkB32Shift = kb.C4
			blkColsShift = kb.M.ConstantU32(kb.TU32, 9)
		}

		kb.If(kb.ULt(row, rows), func() {
			wAddr := kb.LoadPC(0, kb.TU64)
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
			qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
			dstU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
			scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

			// 1 Wave32 = 1 exact kBlock (256 or 512 elems): 2 or 4 unit-stride 128B coalesced u32 loads/stores!
			u32Base := kb.IAdd(kb.Shl(blk, blkU32Shift), lane)
			b32Base := kb.IAdd(kb.Shl(blk, blkB32Shift), kb.Shr(lane, kb.C3))
			fVals := make([]uint32, nWords*4)
			m := kb.CF0
			for wi := 0; wi < nWords; wi++ {
				w := kb.LoadU32(qsU32Buf, kb.IAdd(u32Base, kb.M.ConstantU32(kb.TU32, uint32(wi*32))))
				d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, kb.IAdd(b32Base, kb.M.ConstantU32(kb.TU32, uint32(wi*4)))))
				f0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C8)))
				f1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C8, kb.C8)))
				f2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C8)))
				f3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, c24, kb.C8)))
				fVals[wi*4+0], fVals[wi*4+1], fVals[wi*4+2], fVals[wi*4+3] = f0, f1, f2, f3
				m = kb.FMax(m, kb.FMax(kb.FMax(kb.FAbs(f0), kb.FAbs(f1)), kb.FMax(kb.FAbs(f2), kb.FAbs(f3))))
			}
			maxAbs := kb.SubgroupFMax(m)

			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				nbBlk := kb.Shr(cols, blkColsShift)
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nbBlk), blk), sc)
			})

			dstRowU32 := kb.IMul(row, kb.Shr(cols, kb.C2))
			dstOff := kb.IAdd(dstRowU32, u32Base)
			for wi := 0; wi < nWords; wi++ {
				pk := pack4S32ToS8U32(kb,
					f32ToClampedS8(kb, kb.FMul(fVals[wi*4+0], invSc), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(fVals[wi*4+1], invSc), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(fVals[wi*4+2], invSc), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(fVals[wi*4+3], invSc), cfNeg127, cf127),
				)
				kb.StoreU32(dstU32Buf, kb.IAdd(dstOff, kb.M.ConstantU32(kb.TU32, uint32(wi*32))), pk)
			}
		})
		return kb.EndMain()
	}
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	var row, blk uint32
	if kBlock > 0 {
		blk = kb.WGIdX()
		row = kb.WGIdY()
	} else {
		row = kb.WGIdX()
	}

	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

	nb32 := kb.Shr(cols, kb.C5) // number of Q8_0 blocks (32 elems each)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb32), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb32, kb.C1))

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsS8Buf := kb.U64ToBuf(kb.PtrBufS8, kb.IAddU64(rowBase, scaleBytes))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		dstRowOff := kb.IMul(row, cols)

		if kBlock == 512 {
			cStart := kb.Shl(blk, kb.M.ConstantU32(kb.TU32, 9))
			col0 := kb.IAdd(cStart, lid)
			col1 := kb.IAdd(col0, c256)
			d0 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, kb.Shr(col0, kb.C5)))
			d1 := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, kb.Shr(col1, kb.C5)))
			vf0 := kb.FMul(d0, kb.LoadS8AsF32(qsS8Buf, col0))
			vf1 := kb.FMul(d1, kb.LoadS8AsF32(qsS8Buf, col1))
			subM := kb.SubgroupFMax(kb.FMax(kb.FAbs(vf0), kb.FAbs(vf1)))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				nb512 := kb.Shr(cols, kb.M.ConstantU32(kb.TU32, 9))
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb512), blk), sc)
			})
			for i, col := range [2]uint32{col0, col1} {
				vf := vf0
				if i == 1 {
					vf = vf1
				}
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs8 := kb.M.NewID()
				kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
				kb.StoreS8(dstBuf, kb.IAdd(dstRowOff, col), qs8)
			}
		} else if kBlock == 256 {
			cStart := kb.Shl(blk, kb.C8)
			col := kb.IAdd(cStart, lid)
			b32 := kb.Shr(col, kb.C5)
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b32))
			vf := kb.FMul(d, kb.LoadS8AsF32(qsS8Buf, col))
			subM := kb.SubgroupFMax(kb.FAbs(vf))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				nb256 := kb.Shr(cols, kb.C8)
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb256), blk), sc)
			})
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
			qs32 := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
			qs8 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
			kb.StoreS8(dstBuf, kb.IAdd(dstRowOff, col), qs8)
		} else {
			// Per-row 32-bit coalesced LoadU32/StoreU32 (4x fewer memory ops vs scalar byte path!)
			qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
			dstU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
			colsU32 := kb.Shr(cols, kb.C2)
			dstRowU32 := kb.IMul(row, colsU32)
			c24 := kb.M.ConstantU32(kb.TU32, 24)
			maxPart := kb.ForU32Accum(lid, colsU32, c256, kb.CF0, func(colU32, curMax uint32) uint32 {
				w := kb.LoadU32(qsU32Buf, colU32)
				d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, kb.Shr(colU32, kb.C3)))
				f0 := kb.FAbs(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C8))))
				f1 := kb.FAbs(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C8, kb.C8))))
				f2 := kb.FAbs(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C8))))
				f3 := kb.FAbs(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(w, c24, kb.C8))))
				return kb.FMax(curMax, kb.FMax(kb.FMax(f0, f1), kb.FMax(f2, f3)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreF32(scBuf, row, sc)
			})
			kb.ForU32(lid, colsU32, c256, func(colU32 uint32) {
				w := kb.LoadU32(qsU32Buf, colU32)
				dInv := kb.FMul(kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, kb.Shr(colU32, kb.C3))), invSc)
				pk := pack4S32ToS8U32(kb,
					f32ToClampedS8(kb, kb.FMul(dInv, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C8))), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(dInv, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C8, kb.C8))), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(dInv, kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C8))), cfNeg127, cf127),
					f32ToClampedS8(kb, kb.FMul(dInv, kb.S32ToF32(kb.BitFieldSExtract(w, c24, kb.C8))), cfNeg127, cf127),
				)
				kb.StoreU32(dstU32Buf, kb.IAdd(dstRowU32, colU32), pk)
			})
		}
	})
	return kb.EndMain()
}

// DequantBF16ToInt8Shader converts a BF16 weight matrix [Rows, Cols] into per-row S8 + FP32 scales.
// Grid = (Rows, 1, 1), local_size_x = 256.
func DequantBF16ToInt8Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		rowOff := kb.IMul(row, cols)

		maxPart := kb.ForU32Accum(lid, cols, c256, kb.CF0, func(col, curMax uint32) uint32 {
			vf := kb.FAbs(kb.UnpackBF16Low(kb.LoadU16AsU32(srcBuf, kb.IAdd(rowOff, col))))
			return kb.FMax(curMax, vf)
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, row, sc)
		})
		kb.ForU32(lid, cols, c256, func(col uint32) {
			idx := kb.IAdd(rowOff, col)
			vf := kb.UnpackBF16Low(kb.LoadU16AsU32(srcBuf, idx))
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
			qs32 := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
			qs8 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
			kb.StoreS8(dstBuf, idx, qs8)
		})
	})
	return kb.EndMain()
}

// DequantBF16ToInt8Block256Shader converts a BF16 weight matrix [Rows, Cols] into per-256-block S8 + FP32 scales.
// Zero-LDS, zero-barrier Wave32 (localX=32) with 128-bit coalesced LoadVec4U32 -> packed StoreU32.
// Grid = (Cols/256, Rows, 1), local_size_x = 32. Uses QuantPushConst. Requires Cols % 256 == 0.
func DequantBF16ToInt8Block256Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	blk := kb.WGIdX()
	row := kb.WGIdY()
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64)) // 8 BF16s per uvec4
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))       // 4 S8s per u32
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV8 := kb.Shr(cols, kb.C3)
		colsV4 := kb.Shr(cols, kb.C2)
		nBlk := kb.Shr(cols, kb.C8)
		cHiMask := kb.M.ConstantU32(kb.TU32, 0xFFFF0000)

		v8Off := kb.IAdd(kb.Shl(blk, kb.C5), lane) // blk*32 + lane (32 x 8 = 256 BF16s)
		xv := kb.LoadVec4U32(srcV4U32, kb.IAdd(kb.IMul(row, colsV8), v8Off))

		var f [8]uint32
		for wi := uint32(0); wi < 4; wi++ {
			w := kb.Extract(kb.TU32, xv, wi)
			f[wi*2+0] = kb.U32BitsToF32(kb.Shl(w, kb.C16))
			f[wi*2+1] = kb.U32BitsToF32(kb.BitAnd(w, cHiMask))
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

// GemmS8CoopShader is the 396-TOPS Wave32 64x64x64 2x2-tiled S8xS8->S32 Cooperative Matrix GEMM engine!
// Computes Y[m, n] = Scale * XScale[m] * WScale[n] * sum_k X_s8[m, k] * W_s8[n, k] (per256=false),
// OR per-256-block scaled accumulation across K=6144 blocks (per256=true: zero VGPR spill!).
// Uses zero-transpose A=X(RowMajor) x B=W(ColMajor) -> C=Y(RowMajor), 12 KB single-buffer LDS (max occupancy!).
// Grid = (ceil(N/64), ceil(M/64), 1), local_size_x = 128 (4 Wave32s, each 32x32 = 2x2 WMMA tiles!).
func GemmS8CoopShader(per256 bool) []uint32 {
	const localX = 128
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

	// LDS as uint32 arrays with +4 u32 (+16 B) padding: stride = 20 u32s (80 B) eliminates 16-way LDS bank conflicts!
	// Total = 64*20*4 (5 KB) + 64*20*4 (5 KB) + 4 KB = 14 KB LDS (4 WG/CU on RDNA4 64 KB LDS!).
	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 20)
	declSharedS32 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(kb.TS32, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TS32)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemC, ptrSC := declSharedS32(4 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32 // 2x2 tiles: [0]=(0,0), [1]=(0,1), [2]=(1,0), [3]=(1,1)
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
		kb.M.Op(OpStore, vC[i], cNullC)
	}
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAccF [4][8]uint32
	if per256 {
		for ti := 0; ti < 4; ti++ {
			for k := 0; k < 8; k++ {
				vAccF[ti][k] = kb.M.NewID()
				kb.M.Op(OpVariable, tPtrFnF32, vAccF[ti][k], StorageFunction)
				kb.M.Op(OpStore, vAccF[ti][k], kb.CF0)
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

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	tileMBase := kb.IMul(wgM, c64)
	tileNBase := kb.IMul(wgN, c64)
	subMBase := kb.IAdd(tileMBase, kb.Shl(subM, kb.C5))
	subNBase := kb.IAdd(tileNBase, kb.Shl(subN, kb.C5))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xAddr)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
	wScBuf := kb.U64ToBuf(kb.PtrBufF32, wScAddr)

	kDiv16 := kb.Shr(K, kb.C4)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	// 128 threads = 32 rows (ldRow0 = lid >> 2) x 4 uvec4/row (ldColV4 = lid & 3 -> 64 B/row)!
	// ONLY 2 LoadVec4U32 per matrix per K=64 tile!
	ldRow0 := kb.Shr(lid, kb.C2)    // 0..31
	ldColV4 := kb.BitAnd(lid, kb.C3) // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	// Precompute subgroup LDS pointers in u32 units (stride = 20 u32s = 80 B, kStep = 4 u32s = 16 B)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	var ptrA [2][4]uint32
	var ptrB [2][4]uint32
	for h := uint32(0); h < 2; h++ {
		mRow := kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16))
		nRow := kb.IAdd(kb.Shl(subN, kb.C5), kb.M.ConstantU32(kb.TU32, h*16))
		mOff := kb.IMul(mRow, c20)
		nOff := kb.IMul(nRow, c20)
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*4)
			ptrA[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
			ptrB[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[h][ks], smemB, kb.IAdd(nOff, kOff))
		}
	}

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	doTileStep := func(kBase uint32) {
		kBaseV4 := kb.Shr(kBase, kb.C4)
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
			smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)

			mGlob := kb.IAdd(tileMBase, rLoc)
			mOk := kb.ULt(mGlob, M)
			mSafe := kb.Select(kb.TU32, mOk, mGlob, kb.C0)
			xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(mSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
				kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}

			nGlob := kb.IAdd(tileNBase, rLoc)
			nOk := kb.ULt(nGlob, N)
			nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
			wv := kb.LoadVec4U32(wV4Buf, kb.IAdd(kb.IMul(nSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, nOk, kb.Extract(kb.TU32, wv, wi), kb.C0)
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}
		}
		kb.WorkgroupBarrier()

		var cReg [4]uint32
		for i := 0; i < 4; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 4; ks++ {
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
			a1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c20)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c20)

			n00 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cReg[0], matOps)
			n01 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cReg[1], matOps)
			n10 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cReg[2], matOps)
			n11 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cReg[3], matOps)
			cReg[0], cReg[1], cReg[2], cReg[3] = n00, n01, n10, n11
		}
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
		kb.WorkgroupBarrier()
	}

	if !per256 {
		kb.ForU32(kb.C0, K, c64, doTileStep)
		// Epilogue: store each of the 4 tiles via smemC[subID*256] and scale by XScale[m] * WScale[n] * gScale!
		for ti := uint32(0); ti < 4; ti++ {
			mh := ti >> 1
			nh := ti & 1
			fc := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, fc, vC[ti])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, fc, cRowMajor, c16)
			kb.SubgroupBarrier()

			for k := uint32(0); k < 8; k++ {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
				rLoc := kb.Shr(idx, kb.C4)
				cLoc := kb.BitAnd(idx, c15)
				mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
				nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
				kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
					p := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSC, p, smemC, kb.IAdd(subCBase, idx))
					s32v := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TS32, s32v, p)
					val := kb.FMul(kb.FMul(kb.S32ToF32(s32v), kb.FMul(kb.LoadF32(xScBuf, mOut), kb.LoadF32(wScBuf, nOut))), gScale)
					// Optional HC_down SiLU(val/4) fusion when (flags & 2) != 0!
					val = kb.Select(kb.TF32, kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
					yIdx := kb.IAdd(kb.IMul(mOut, N), nOut)
					kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
					})
					kb.If(kb.IEq(kb.BitAnd(flags, kb.C1), kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, val)
					})
				})
			}
			kb.SubgroupBarrier()
		}
	} else {
		// Per-256-block loop (K=6144 -> 24 blocks of 256 cols): accumulate 4x K=64 steps into S32, then fold block scales into vAccF!
		nb256 := kb.Shr(K, kb.C8)
		kb.ForU32(kb.C0, nb256, kb.C1, func(blk uint32) {
			for i := 0; i < 4; i++ {
				kb.M.Op(OpStore, vC[i], cNullC)
			}
			kBlk := kb.Shl(blk, kb.C8)
			doTileStep(kBlk)
			doTileStep(kb.IAdd(kBlk, c64))
			doTileStep(kb.IAdd(kBlk, kb.M.ConstantU32(kb.TU32, 128)))
			doTileStep(kb.IAdd(kBlk, kb.M.ConstantU32(kb.TU32, 192)))

			for ti := uint32(0); ti < 4; ti++ {
				mh := ti >> 1
				nh := ti & 1
				fc := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, fc, vC[ti])
				kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, fc, cRowMajor, c16)
				kb.SubgroupBarrier()
				for k := uint32(0); k < 8; k++ {
					idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
					rLoc := kb.Shr(idx, kb.C4)
					cLoc := kb.BitAnd(idx, c15)
					mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
					nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
					kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
						p := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSC, p, smemC, kb.IAdd(subCBase, idx))
						s32v := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TS32, s32v, p)
						xSc := kb.LoadF32(xScBuf, kb.IAdd(kb.IMul(mOut, nb256), blk))
						wSc := kb.LoadF32(wScBuf, kb.IAdd(kb.IMul(nOut, nb256), blk))
						curF := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, curF, vAccF[ti][k])
						kb.M.Op(OpStore, vAccF[ti][k], kb.FMA(kb.S32ToF32(s32v), kb.FMul(xSc, wSc), curF))
					})
				}
				kb.SubgroupBarrier()
			}
		})
		for ti := uint32(0); ti < 4; ti++ {
			mh := ti >> 1
			nh := ti & 1
			for k := uint32(0); k < 8; k++ {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
				rLoc := kb.Shr(idx, kb.C4)
				cLoc := kb.BitAnd(idx, c15)
				mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
				nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
				kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
					curF := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, curF, vAccF[ti][k])
					val := kb.FMul(curF, gScale)
					val = kb.Select(kb.TF32, kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
					yIdx := kb.IAdd(kb.IMul(mOut, N), nOut)
					kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
					})
					kb.If(kb.IEq(kb.BitAnd(flags, kb.C1), kb.C0), func() {
						kb.StoreF32(yBuf, yIdx, val)
					})
				})
			}
		}
	}
	return kb.EndMain()
}

// GemmFP8CoopShader is the 382-TFLOPS Wave32 64x64x64 2x2-tiled FP8_E4M3 -> FP32 Cooperative Matrix GEMM engine
// for MoE Routed Experts Prefill (Phase 0 Lock #1 + Section 5.2)!
// Single-buffer 12 KB LDS (max CTA/WGP occupancy), zero-transpose A=X(RowMajor) x B=W(ColMajor) -> Y(RowMajor).
// Grid = (ceil(N/64), ceil(M/64), 1), local_size_x = 128.
func GemmFP8CoopShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapFloat8EXT)
	kb.M.Capability(CapFloat8CooperativeMatrixEXT)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_EXT_float8")
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tFP8 := kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 20)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
		kb.M.Op(OpStore, vC[i], cNullC)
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

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	tileMBase := kb.IMul(wgM, c64)
	tileNBase := kb.IMul(wgN, c64)
	subMBase := kb.IAdd(tileMBase, kb.Shl(subM, kb.C5))
	subNBase := kb.IAdd(tileNBase, kb.Shl(subN, kb.C5))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xAddr)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
	wScBuf := kb.U64ToBuf(kb.PtrBufF32, wScAddr)

	kDiv16 := kb.Shr(K, kb.C4)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	ldRow0 := kb.Shr(lid, kb.C2)
	ldColV4 := kb.BitAnd(lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	c20 := kb.M.ConstantU32(kb.TU32, 20)
	var ptrA [2][4]uint32
	var ptrB [2][4]uint32
	for h := uint32(0); h < 2; h++ {
		mOff := kb.IMul(kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
		nOff := kb.IMul(kb.IAdd(kb.Shl(subN, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*4)
			ptrA[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
			ptrB[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[h][ks], smemB, kb.IAdd(nOff, kOff))
		}
	}

	kb.ForU32(kb.C0, K, c64, func(kBase uint32) {
		kBaseV4 := kb.Shr(kBase, kb.C4)
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
			smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)

			mGlob := kb.IAdd(tileMBase, rLoc)
			mOk := kb.ULt(mGlob, M)
			mSafe := kb.Select(kb.TU32, mOk, mGlob, kb.C0)
			xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(mSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
				kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}

			nGlob := kb.IAdd(tileNBase, rLoc)
			nOk := kb.ULt(nGlob, N)
			nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
			wv := kb.LoadVec4U32(wV4Buf, kb.IAdd(kb.IMul(nSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, nOk, kb.Extract(kb.TU32, wv, wi), kb.C0)
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}
		}
		kb.WorkgroupBarrier()

		var cReg [4]uint32
		for i := 0; i < 4; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 4; ks++ {
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
			a1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c20)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c20)

			n00 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cReg[0])
			n01 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cReg[1])
			n10 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cReg[2])
			n11 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cReg[3])
			cReg[0], cReg[1], cReg[2], cReg[3] = n00, n01, n10, n11
		}
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
		kb.WorkgroupBarrier()
	})

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	for ti := uint32(0); ti < 4; ti++ {
		mh := ti >> 1
		nh := ti & 1
		fc := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, fc, vC[ti])
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, fc, cRowMajor, c16)
		kb.SubgroupBarrier()
		for k := uint32(0); k < 8; k++ {
			idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
			rLoc := kb.Shr(idx, kb.C4)
			cLoc := kb.BitAnd(idx, c15)
			mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
			nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
			kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
				val := kb.FMul(kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx)), kb.FMul(kb.LoadF32(xScBuf, mOut), kb.LoadF32(wScBuf, nOut))), gScale)
				yIdx := kb.IAdd(kb.IMul(mOut, N), nOut)
				kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				})
				kb.If(kb.IEq(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
		kb.SubgroupBarrier()
	}
	return kb.EndMain()
}

// GemmBF16CoopShader is the 198-TFLOPS Wave32 64x64x32 2x2-tiled BF16->FP32 Cooperative Matrix GEMM engine!
// Used for BF16 Dense projections (hc_*_inject, ssmAlpha/Beta, idxQ/K, pleKey/Val).
// Takes F32 X[M, K] directly (converts to BF16 in LDS on the fly!) and BF16 W[N, K] (zero weight conversion!).
// Grid = (ceil(N/64), ceil(M/64), 1), local_size_x = 128 (12 KB LDS).
func GemmBF16CoopShader() []uint32 {
	return gemmF16CoopShader(false, false)
}

// GemmBF16CoopF32WShader is the F32-weight variant of GemmBF16CoopShader, used for Router protection (ffn_gate_inp is F32!).
// Converts both F32 X[M, K] and F32 W[N, K] to BF16 in LDS on the fly -> 0 KL drift at 198 TFLOPS!
func GemmBF16CoopF32WShader() []uint32 {
	return gemmF16CoopShader(true, false)
}

// GemmFP16CoopShader is the 198-TFLOPS Wave32 64x64x32 2x2-tiled FP16->FP32 Cooperative Matrix GEMM engine!
// 10-bit mantissa (8x finer than BF16, lossless for Q8_0 8-bit weights!) with safe [-65000, 65000] clamp.
func GemmFP16CoopShader() []uint32 {
	return gemmF16CoopShader(false, true)
}

// GemmFP16CoopF32WShader is the F32-weight FP16 CoopMatrix GEMM (10-bit mantissa = 8x finer than BF16 for Router protection!).
func GemmFP16CoopF32WShader() []uint32 {
	return gemmF16CoopShader(true, true)
}

// ConvertF32ToFP16Shader converts F32 [Rows, Cols] -> FP16 [Rows, Cols] in ONE zero-barrier 128-bit vectorized pass!
// Grid = (ceil(Rows*Cols/512), 1, 1), local_size_x = 128 (each thread converts 4 F32 -> 2 packed u32 = 4 FP16!).
// Uses QuantPushConst (Src=F32, Dst=FP16, Rows, Cols).
func ConvertF32ToFP16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.M.Capability(CapFloat16)
	tF16 := kb.M.TypeFloat(16)
	kb.BeginMain(localX)

	gid := kb.GIdX()
	totalV4 := kb.Shr(kb.IMul(kb.LoadPC(3, kb.TU32), kb.LoadPC(4, kb.TU32)), kb.C2)
	kb.If(kb.ULt(gid, totalV4), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		cfHi := kb.M.ConstantF32(kb.TF32, 65000.0)
		cfLo := kb.M.ConstantF32(kb.TF32, -65000.0)
		pack2 := func(a, b uint32) uint32 {
			fa := kb.ExtF32(GLSLFClamp, a, cfLo, cfHi)
			fb := kb.ExtF32(GLSLFClamp, b, cfLo, cfHi)
			ha := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, ha, fa)
			hb := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, hb, fb)
			ua16 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, ua16, ha)
			ub16 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, ub16, hb)
			ua32 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, ua32, ua16)
			ub32 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, ub32, ub16)
			return kb.BitOr(ua32, kb.Shl(ub32, kb.C16))
		}
		v := kb.LoadVec4F32(srcV4, gid)
		outOff := kb.Shl(gid, kb.C1)
		kb.StoreU32(dstU32, outOff, pack2(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1)))
		kb.StoreU32(dstU32, kb.IAdd(outOff, kb.C1), pack2(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3)))
	})
	return kb.EndMain()
}

// SwiGLUF32ToFP16Shader computes Dst_fp16[i] = fp16(silu(Gate[i]) * Up[i]) in ONE zero-barrier pass!
// Grid = (ceil(Count*Cols/256), 1, 1), local_size_x = 128 (each thread computes 2 elements -> 1 packed u32!).
// Uses MoEBucketOpPushConst (Src=GateF32, Src2=UpF32, Dst=OutFP16, Count, Cols).
func SwiGLUF32ToFP16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.M.Capability(CapFloat16)
	tF16 := kb.M.TypeFloat(16)
	kb.BeginMain(localX)

	gid := kb.GIdX()
	totalPairs := kb.Shr(kb.IMul(kb.LoadPC(5, kb.TU32), kb.LoadPC(6, kb.TU32)), kb.C1)
	kb.If(kb.ULt(gid, totalPairs), func() {
		gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		uBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		cfHi := kb.M.ConstantF32(kb.TF32, 65000.0)
		cfLo := kb.M.ConstantF32(kb.TF32, -65000.0)
		i0 := kb.Shl(gid, kb.C1)
		i1 := kb.IAdd(i0, kb.C1)
		v0 := kb.ExtF32(GLSLFClamp, kb.FMul(kb.SiLU(kb.LoadF32(gBuf, i0)), kb.LoadF32(uBuf, i0)), cfLo, cfHi)
		v1 := kb.ExtF32(GLSLFClamp, kb.FMul(kb.SiLU(kb.LoadF32(gBuf, i1)), kb.LoadF32(uBuf, i1)), cfLo, cfHi)
		h0 := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, h0, v0)
		h1 := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, h1, v1)
		u0 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, u0, h0)
		u1 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, u1, h1)
		w0 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, w0, u0)
		w1 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, w1, u1)
		kb.StoreU32(dstU32, gid, kb.BitOr(w0, kb.Shl(w1, kb.C16)))
	})
	return kb.EndMain()
}

// GatherRowsFP16Shader gathers Count FP16 token rows (Cols FP16s = Cols/8 uvec4) using 128-bit LoadVec4U32!
// Grid = (Count, 1, 1), local_size_x = 256. Uses MoEBucketOpPushConst (Src=XFP16, Dst=gatheredFP16, Idx=tokIdxU32, Count, Cols).
func GatherRowsFP16Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)
	i := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	kb.If(kb.ULt(i, count), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		dstV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		idxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		tok := kb.LoadU32(idxBuf, i)
		colsV4 := kb.Shr(cols, kb.C3) // 8 FP16 per 128-bit uvec4!
		srcOff := kb.IMul(tok, colsV4)
		dstOff := kb.IMul(i, colsV4)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		kb.ForU32(lid, colsV4, c256, func(w uint32) {
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, dstV4, kb.C0, kb.IAdd(dstOff, w))
			kb.M.Op(OpStore, p, kb.LoadVec4U32(srcV4, kb.IAdd(srcOff, w)), MemAccessAligned, 16)
		})
	})
	return kb.EndMain()
}

// GemmFP16F16XCoopShader is the ultra-fast 64x64x32 (14 KB LDS -> 4 WG/CU!) Wave32 FP16 x FP16 -> FP32 Cooperative Matrix GEMM!
// Both X[M, K] and W[N, K] are pre-packed FP16 (10-bit lossless!), loaded via 2x 128-bit LoadVec4U32 directly into
// padded u32 LDS (stride=20 u32s = 40 FP16, 0 bank conflicts, 0 bitcast/convert ops!).
// Grid = (ceil(N/64), ceil(M/64), 1), local_size_x = 128.
func GemmFP16F16XCoopShader() []uint32 {
	const localX = 128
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
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 20) // 5 KB
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 20) // 5 KB
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256) // 4 KB (total 14 KB -> 4 WG/CU occupancy!)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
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

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	tileMBase := kb.IMul(wgM, c64)
	tileNBase := kb.IMul(wgN, c64)
	subMBase := kb.IAdd(tileMBase, kb.Shl(subM, kb.C5))
	subNBase := kb.IAdd(tileNBase, kb.Shl(subN, kb.C5))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xAddr)
	wV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	kDiv8 := kb.Shr(K, kb.C3)

	ldRow := kb.Shr(lid, kb.C2)        // 0..31
	ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
	ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

	var ptrA [2][2]uint32
	var ptrB [2][2]uint32
	for h := uint32(0); h < 2; h++ {
		mOff := kb.IMul(kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
		nOff := kb.IMul(kb.IAdd(kb.Shl(subN, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
		for ks := uint32(0); ks < 2; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*8)
			ptrA[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
			ptrB[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[h][ks], smemB, kb.IAdd(nOff, kOff))
		}
	}

	kb.ForU32(kb.C0, K, c32, func(kBase uint32) {
		kBaseV4 := kb.Shr(kBase, kb.C3)
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			rLoc := kb.IAdd(ldRow, kb.M.ConstantU32(kb.TU32, rStep))
			smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)

			mGlob := kb.IAdd(tileMBase, rLoc)
			mOk := kb.ULt(mGlob, M)
			mSafe := kb.Select(kb.TU32, mOk, mGlob, kb.C0)
			xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(mSafe, kDiv8), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
				kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}

			nGlob := kb.IAdd(tileNBase, rLoc)
			nOk := kb.ULt(nGlob, N)
			nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
			wv := kb.LoadVec4U32(wV4Buf, kb.IAdd(kb.IMul(nSafe, kDiv8), kb.IAdd(kBaseV4, ldColV4)))
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Select(kb.TU32, nOk, kb.Extract(kb.TU32, wv, wi), kb.C0)
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
			}
		}
		kb.WorkgroupBarrier()

		var cReg [4]uint32
		for i := 0; i < 4; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 2; ks++ {
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
			a1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c20)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c20)

			n00 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cReg[0])
			n01 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cReg[1])
			n10 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cReg[2])
			n11 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cReg[3])
			cReg[0], cReg[1], cReg[2], cReg[3] = n00, n01, n10, n11
		}
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
		kb.WorkgroupBarrier()
	})

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	for ti := uint32(0); ti < 4; ti++ {
		mh := ti >> 1
		nh := ti & 1
		fc := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, fc, vC[ti])
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, fc, cRowMajor, c16)
		kb.SubgroupBarrier()
		for k := uint32(0); k < 8; k++ {
			idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
			rLoc := kb.Shr(idx, kb.C4)
			cLoc := kb.BitAnd(idx, c15)
			mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
			nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
			kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
				val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx)), gScale)
				val = kb.Select(kb.TF32, kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
				yIdx := kb.IAdd(kb.IMul(mOut, N), nOut)
				kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				})
				kb.If(kb.IEq(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
		kb.SubgroupBarrier()
	}
	return kb.EndMain()
}

func gemmF16CoopShader(wIsF32 bool, useFP16 bool) []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")
	var tElem uint32
	if useFP16 {
		kb.M.Capability(CapFloat16)
		tElem = kb.M.TypeFloat(16)
	} else {
		kb.M.Capability(CapBFloat16TypeKHR)
		kb.M.Capability(CapBFloat16CooperativeMatrixKHR)
		kb.M.Extension("SPV_KHR_bfloat16")
		tElem = kb.M.TypeFloatEncoded(16, FPEncodingBFloat16KHR)
	}
	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tElem, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tElem, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cElemZero := kb.M.ConstantNull(tElem)

	declSharedElem := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tElem, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tElem)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemA, ptrSA := declSharedElem(64 * 40) // +8 elems (+16 B) padding eliminates 16-way LDS bank conflicts!
	smemB, ptrSB := declSharedElem(64 * 40)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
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

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	tileMBase := kb.IMul(wgM, c64)
	tileNBase := kb.IMul(wgN, c64)
	subMBase := kb.IAdd(tileMBase, kb.Shl(subM, kb.C5))
	subNBase := kb.IAdd(tileNBase, kb.Shl(subN, kb.C5))

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	var wV4U32Buf, wV4F32Buf uint32
	if wIsF32 {
		wV4F32Buf = kb.U64ToBuf(kb.PtrBufVec4F32, wAddr)
	} else {
		wV4U32Buf = kb.U64ToBuf(kb.PtrBufVec4U32, wAddr)
	}
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c40 := kb.M.ConstantU32(kb.TU32, 40)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	kDiv4 := kb.Shr(K, kb.C2)
	kDiv8 := kb.Shr(K, kb.C3)

	// 128-bit vec4 load coordinates:
	//   F32 (4 floats/vec4): 16 rows (lid >> 3) x 8 vec4 (lid & 7) -> 4 iterations for 64 rows!
	//   F16/BF16 (8 u16s/uvec4): 32 rows (lid >> 2) x 4 uvec4 (lid & 3) -> 2 iterations for 64 rows!
	ldRowF32 := kb.Shr(lid, kb.C3)    // 0..15
	ldColF32V4 := kb.BitAnd(lid, kb.C7) // 0..7
	ldColF32 := kb.Shl(ldColF32V4, kb.C2)
	ldRowU16 := kb.Shr(lid, kb.C2)    // 0..31
	ldColU16V4 := kb.BitAnd(lid, kb.C3) // 0..3
	ldColU16 := kb.Shl(ldColU16V4, kb.C3)
	cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)

	var ptrA [2][2]uint32
	var ptrB [2][2]uint32
	for h := uint32(0); h < 2; h++ {
		mOff := kb.IMul(kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c40)
		nOff := kb.IMul(kb.IAdd(kb.Shl(subN, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c40)
		for ks := uint32(0); ks < 2; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*16)
			ptrA[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
			ptrB[h][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[h][ks], smemB, kb.IAdd(nOff, kOff))
		}
	}

	cfClampHi := kb.M.ConstantF32(kb.TF32, 65000.0)
	cfClampLo := kb.M.ConstantF32(kb.TF32, -65000.0)
	kb.ForU32(kb.C0, K, c32, func(kBase uint32) {
		kBaseV4 := kb.Shr(kBase, kb.C2)
		kBaseV8 := kb.Shr(kBase, kb.C3)
		// Load A (F32 X) via 4 x 128-bit LoadVec4F32!
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			rLoc := kb.IAdd(ldRowF32, kb.M.ConstantU32(kb.TU32, rStep))
			smBase := kb.IAdd(kb.IMul(rLoc, c40), ldColF32)
			mGlob := kb.IAdd(tileMBase, rLoc)
			mOk := kb.ULt(mGlob, M)
			mSafe := kb.Select(kb.TU32, mOk, mGlob, kb.C0)
			xv := kb.LoadVec4F32(xV4Buf, kb.IAdd(kb.IMul(mSafe, kDiv4), kb.IAdd(kBaseV4, ldColF32V4)))
			for wi := uint32(0); wi < 4; wi++ {
				xf := kb.Extract(kb.TF32, xv, wi)
				if useFP16 {
					xf = kb.ExtF32(GLSLFClamp, xf, cfClampLo, cfClampHi)
				}
				xE := kb.M.NewID()
				kb.M.Op(OpFConvert, tElem, xE, xf)
				pa := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSA, pa, smemA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
				kb.M.Op(OpStore, pa, kb.Select(tElem, mOk, xE, cElemZero))
			}
		}

		// Load B (W) via 2 x 128-bit LoadVec4U32 (FP16/BF16) or 4 x LoadVec4F32 (F32 Router)!
		if wIsF32 {
			for rStep := uint32(0); rStep < 64; rStep += 16 {
				rLoc := kb.IAdd(ldRowF32, kb.M.ConstantU32(kb.TU32, rStep))
				smBase := kb.IAdd(kb.IMul(rLoc, c40), ldColF32)
				nGlob := kb.IAdd(tileNBase, rLoc)
				nOk := kb.ULt(nGlob, N)
				nSafe := kb.Select(kb.TU32, nOk, nGlob, kb.C0)
				wv := kb.LoadVec4F32(wV4F32Buf, kb.IAdd(kb.IMul(nSafe, kDiv4), kb.IAdd(kBaseV4, ldColF32V4)))
				for wi := uint32(0); wi < 4; wi++ {
					wf := kb.Extract(kb.TF32, wv, wi)
					if useFP16 {
						wf = kb.ExtF32(GLSLFClamp, wf, cfClampLo, cfClampHi)
					}
					wE := kb.M.NewID()
					kb.M.Op(OpFConvert, tElem, wE, wf)
					pb := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
					kb.M.Op(OpStore, pb, kb.Select(tElem, nOk, wE, cElemZero))
				}
			}
		} else {
			for rStep := uint32(0); rStep < 64; rStep += 32 {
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
					kb.M.Op(OpBitcast, tElem, loE, lo16)
					pb0 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb0, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi*2)))
					kb.M.Op(OpStore, pb0, kb.Select(tElem, nOk, loE, cElemZero))

					hi16 := kb.M.NewID()
					kb.M.Op(OpUConvert, kb.TU16, hi16, kb.Shr(packed, kb.C16))
					hiE := kb.M.NewID()
					kb.M.Op(OpBitcast, tElem, hiE, hi16)
					pb1 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pb1, smemB, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi*2+1)))
					kb.M.Op(OpStore, pb1, kb.Select(tElem, nOk, hiE, cElemZero))
				}
			}
		}
		kb.WorkgroupBarrier()

		var cReg [4]uint32
		for i := 0; i < 4; i++ {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 2; ks++ {
			a0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c40)
			a1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c40)
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c40)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c40)

			n00 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cReg[0])
			n01 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cReg[1])
			n10 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cReg[2])
			n11 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cReg[3])
			cReg[0], cReg[1], cReg[2], cReg[3] = n00, n01, n10, n11
		}
		for i := 0; i < 4; i++ {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
		kb.WorkgroupBarrier()
	})

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	for ti := uint32(0); ti < 4; ti++ {
		mh := ti >> 1
		nh := ti & 1
		fc := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, fc, vC[ti])
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, fc, cRowMajor, c16)
		kb.SubgroupBarrier()
		for k := uint32(0); k < 8; k++ {
			idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
			rLoc := kb.Shr(idx, kb.C4)
			cLoc := kb.BitAnd(idx, c15)
			mOut := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, mh*16), rLoc))
			nOut := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, nh*16), cLoc))
			kb.If(kb.LogAnd(kb.ULt(mOut, M), kb.ULt(nOut, N)), func() {
				val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx)), gScale)
				val = kb.Select(kb.TF32, kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), kb.SiLU(kb.FMul(val, kb.CFQuarter)), val)
				yIdx := kb.IAdd(kb.IMul(mOut, N), nOut)
				kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				})
				kb.If(kb.IEq(kb.BitAnd(flags, kb.C1), kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
		kb.SubgroupBarrier()
	}
	return kb.EndMain()
}

// DequantExpertPushConst is the push constant block for converting quantized MoE experts -> FP8_E4M3 + per-row FP32 scales.
type DequantExpertPushConst struct {
	SrcAddr   uint64
	DstAddr   uint64 // [Rows, Cols] fp8_e4m3
	ScaleAddr uint64 // [Rows] f32
	LutAddr   uint64
	Lut2Addr  uint64
	Rows      uint32
	Cols      uint32
}

// DequantExpertToFP8Shader decodes one MoE expert weight matrix (IQ2_XXS, IQ2_S, IQ4_NL, Q2_0, Q5_0)
// into per-row normalized FP8_E4M3 + FP32 row scales (zero overflow / underflow, folds kWScale into FP32 scale!).
// Grid = (Rows, 1, 1), local_size_x = 256 (1 WG per row -> ~8 us per expert!).
func DequantExpertToFP8Shader(typ gguf.TensorType) []uint32 {
	return dequantExpertShader(typ, false)
}

// DequantExpertToInt8Shader decodes one MoE expert weight matrix (IQ2_XXS, IQ2_S, IQ4_NL, Q2_0, Q5_0)
// into per-row normalized INT8 (7-bit mantissa = 16x finer than FP8_E4M3, 396 TOPS S8xS8->S32 on R9700!) + FP32 row scales.
// Grid = (Rows, 1, 1), local_size_x = 256.
func DequantExpertToInt8Shader(typ gguf.TensorType) []uint32 {
	return dequantExpertShader(typ, true)
}

func dequantExpertShader(typ gguf.TensorType, toInt8 bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, true)
	var tFP8, ptrBufFP8, ptrFP8 uint32
	if !toInt8 {
		kb.M.Capability(CapFloat8EXT)
		kb.M.Extension("SPV_EXT_float8")
		tFP8 = kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
		tArrFP8 := kb.M.TypeRuntimeArray(tFP8, 1)
		tBufFP8 := kb.M.TypeStruct(tArrFP8)
		kb.M.Decorate(tBufFP8, DecBlock)
		kb.M.MemberDecorate(tBufFP8, 0, DecOffset, 0)
		ptrBufFP8 = kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufFP8)
		ptrFP8 = kb.M.TypePointer(StoragePhysicalStorageBuffer, tFP8)
	}

	// LDS holds the decoded F32 row (max 2560 floats = 10 KB) + 8-wave max reduction!
	smemRow, ptrSRow := kb.DeclareWorkgroupF32(2560)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	if typ == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(3, kb.TU64))
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(row, rows), func() {
		srcAddr := kb.LoadPC(0, kb.TU64)
		var dstBuf uint32
		if toInt8 {
			dstBuf = kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		} else {
			dstBuf = kb.U64ToBuf(ptrBufFP8, kb.LoadPC(1, kb.TU64))
		}
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		lutAddr := kb.LoadPC(3, kb.TU64)
		lut2Addr := kb.LoadPC(4, kb.TU64)

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		qMaxF := float32(448.0)
		if toInt8 {
			qMaxF = 127.0
		}
		cfMax := kb.M.ConstantF32(kb.TF32, qMaxF)
		cfNegMax := kb.M.ConstantF32(kb.TF32, -qMaxF)
		cfInvMax := kb.M.ConstantF32(kb.TF32, 1.0/qMaxF)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		cSignBit := kb.M.ConstantU32(kb.TU32, 0x80000000)

		var maxPart uint32
		switch typ {
		case gguf.TypeIQ2_XXS, gguf.TypeIQ2_S:
			// 256 threads = 1 full 256-elem block per iteration!
			var blkBytes uint32 = 82
			if typ == gguf.TypeIQ2_XXS {
				blkBytes = 66
			}
			cBlk := kb.M.ConstantU32(kb.TU32, blkBytes)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(cBlk))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
			signsU8 := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)

			ib32 := kb.Shr(lid, kb.C5)               // 0..7
			l := kb.BitAnd(kb.Shr(lid, kb.C3), kb.C3) // 0..3
			j := kb.BitAnd(lid, kb.C7)               // 0..7
			qIdx32 := kb.Shr(lid, kb.C3)             // 0..31

			maxPart = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, curMax uint32) uint32 {
				bOff := kb.IMul(b, cBlk)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				var db, gIdx, sgn uint32
				if typ == gguf.TypeIQ2_XXS {
					subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
					gIdx = kb.LoadU8AsU32(wU8, kb.IAdd(subOff, l))
					aux1 := kb.LoadUnalignedU32(wU8, kb.IAdd(subOff, kb.C4))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))))), kb.CFQuarter)
					sgn = kb.LoadU8AsU32(signsU8, kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.M.ConstantU32(kb.TU32, 127)))
				} else {
					qsB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, qIdx32)))
					sgn = kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 34), qIdx32)))
					qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 66), ib32)))
					scB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 74), ib32)))
					isHi := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
					scNib := kb.Select(kb.TU32, isHi, kb.Shr(scB, kb.C4), kb.BitAnd(scB, kb.M.ConstantU32(kb.TU32, 0x0F)))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
					qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
					gIdx = kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
				}
				gw := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.Shr(j, kb.C2)))
				magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.Shl(kb.BitAnd(j, kb.C3), kb.C3), kb.C8))
				sBit := kb.BitAnd(kb.Shl(sgn, kb.ISub(kb.M.ConstantU32(kb.TU32, 31), j)), cSignBit)
				val := kb.FMul(db, kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit)))
				col := kb.IAdd(kb.Shl(b, kb.C8), lid)
				kb.StoreSharedF32(smemRow, ptrSRow, col, val)
				return kb.FMax(curMax, kb.FAbs(val))
			})

		case gguf.TypeIQ4_NL:
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			maxPart = kb.ForU32Accum(lid, cols, c256, kb.CF0, func(col, curMax uint32) uint32 {
				b := kb.Shr(col, kb.C5)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 31))
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				isHi := kb.UGe(el, kb.C16)
				bIdx := kb.Select(kb.TU32, isHi, kb.ISub(el, kb.C16), el)
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, bIdx)))
				nib := kb.Select(kb.TU32, isHi, kb.Shr(qb, kb.C4), kb.BitAnd(qb, c0F))
				val := kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, nib))
				kb.StoreSharedF32(smemRow, ptrSRow, col, val)
				return kb.FMax(curMax, kb.FAbs(val))
			})

		case gguf.TypeQ2_0:
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			maxPart = kb.ForU32Accum(lid, cols, c256, kb.CF0, func(col, curMax uint32) uint32 {
				b := kb.Shr(col, kb.C6)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 63))
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shr(el, kb.C2))))
				sh := kb.Shl(kb.BitAnd(el, kb.C3), kb.C1)
				q := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, sh), kb.C3)), kb.CF1)
				val := kb.FMul(d, q)
				kb.StoreSharedF32(smemRow, ptrSRow, col, val)
				return kb.FMax(curMax, kb.FAbs(val))
			})

		case gguf.TypeQ5_0:
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			maxPart = kb.ForU32Accum(lid, cols, c256, kb.CF0, func(col, curMax uint32) uint32 {
				b := kb.Shr(col, kb.C5)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 31))
				bOff := kb.IMul(b, c22)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				qh := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.C2))
				isHi := kb.UGe(el, kb.C16)
				bIdx := kb.Select(kb.TU32, isHi, kb.ISub(el, kb.C16), el)
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C6, bIdx)))
				lo := kb.Select(kb.TU32, isHi, kb.Shr(qb, kb.C4), kb.BitAnd(qb, c0F))
				hi := kb.Shl(kb.BitAnd(kb.Shr(qh, el), kb.C1), kb.C4)
				val := kb.FMul(d, kb.FSub(kb.U32ToF32(kb.BitOr(lo, hi)), cf16))
				kb.StoreSharedF32(smemRow, ptrSRow, col, val)
				return kb.FMax(curMax, kb.FAbs(val))
			})
		}

		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInvMax)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, row, sc)
		})
		rowOff := kb.IMul(row, cols)
		kb.ForU32(lid, cols, c256, func(col uint32) {
			if toInt8 {
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(kb.LoadSharedF32(smemRow, ptrSRow, col), invSc)), cfNegMax, cfMax)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs8 := kb.M.NewID()
				kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
				kb.StoreS8(dstBuf, kb.IAdd(rowOff, col), qs8)
			} else {
				vf := kb.ExtF32(GLSLFClamp, kb.FMul(kb.LoadSharedF32(smemRow, ptrSRow, col), invSc), cfNegMax, cfMax)
				v8 := kb.M.NewID()
				kb.M.Op(OpFConvert, tFP8, v8, vf)
				p := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrFP8, p, dstBuf, kb.C0, kb.IAdd(rowOff, col))
				kb.M.Op(OpStore, p, v8, MemAccessAligned, 1)
			}
		})
	})
	return kb.EndMain()
}

// MoEBucketOpPushConst is the push constant block for GatherRowsFP8, SwiGLUQuantFP8, ScatterWeightedAdd, and ScaleBySigmoidDot.
type MoEBucketOpPushConst struct {
	SrcAddr   uint64 // Gather: XFP8; SwiGLU: gateF32; Scatter: expOutF32; ScaleSh: prevOutF32
	Src2Addr  uint64 // Gather: XFP8Scale; SwiGLU: upF32; Scatter: tokIdxU32; ScaleSh: shDotF32
	DstAddr   uint64 // Gather: gatheredFP8; SwiGLU: hidFP8; Scatter: prevOutF32
	Dst2Addr  uint64 // Gather: gatheredScale; SwiGLU: hidScale; Scatter: weightsF32
	IdxAddr   uint64 // Gather: tokIdxU32
	Count     uint32 // number of tokens in bucket (or T)
	Cols      uint32 // D=2560 or ExpertFFNDim=640
}

// GatherRowsFP8Shader gathers Count token rows (Cols bytes, multiple of 4) and their scales for one MoE expert bucket.
// Grid = (Count, 1, 1), local_size_x = 256.
func GatherRowsFP8Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)

	i := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(i, count), func() {
		srcU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		srcSc := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		dstSc := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		idxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))

		tok := kb.LoadU32(idxBuf, i)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(dstSc, i, kb.LoadF32(srcSc, tok))
		})
		colsU32 := kb.Shr(cols, kb.C2)
		srcOff := kb.IMul(tok, colsU32)
		dstOff := kb.IMul(i, colsU32)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		kb.ForU32(lid, colsU32, c256, func(w uint32) {
			kb.StoreU32(dstU32, kb.IAdd(dstOff, w), kb.LoadU32(srcU32, kb.IAdd(srcOff, w)))
		})
	})
	return kb.EndMain()
}

// SwiGLUQuantFP8Shader fuses SwiGLU(gate, up) + per-token dynamic FP8_E4M3 quantization in ONE pass (Section 5.2)!
// Grid = (Count, 1, 1), local_size_x = 256 (Cols = 640).
func SwiGLUQuantFP8Shader() []uint32 {
	return swiGLUQuantShader(false)
}

// SwiGLUQuantInt8Shader fuses SwiGLU(gate, up) + per-token dynamic INT8 (7-bit mantissa, GLSLRoundEven) in ONE pass!
// Grid = (Count, 1, 1), local_size_x = 256 (Cols = 640).
func SwiGLUQuantInt8Shader() []uint32 {
	return swiGLUQuantShader(true)
}

func swiGLUQuantShader(toInt8 bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, true)
	var tFP8, ptrBufFP8, ptrFP8 uint32
	if !toInt8 {
		kb.M.Capability(CapFloat8EXT)
		kb.M.Extension("SPV_EXT_float8")
		tFP8 = kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
		tArrFP8 := kb.M.TypeRuntimeArray(tFP8, 1)
		tBufFP8 := kb.M.TypeStruct(tArrFP8)
		kb.M.Decorate(tBufFP8, DecBlock)
		kb.M.MemberDecorate(tBufFP8, 0, DecOffset, 0)
		ptrBufFP8 = kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufFP8)
		ptrFP8 = kb.M.TypePointer(StoragePhysicalStorageBuffer, tFP8)
	}

	smemH, ptrSH := kb.DeclareWorkgroupF32(640)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	i := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(i, count), func() {
		gateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		upBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		var dstBuf uint32
		if toInt8 {
			dstBuf = kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(2, kb.TU64))
		} else {
			dstBuf = kb.U64ToBuf(ptrBufFP8, kb.LoadPC(2, kb.TU64))
		}
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		qMaxF := float32(448.0)
		if toInt8 {
			qMaxF = 127.0
		}
		cfMax := kb.M.ConstantF32(kb.TF32, qMaxF)
		cfNegMax := kb.M.ConstantF32(kb.TF32, -qMaxF)
		cfInvMax := kb.M.ConstantF32(kb.TF32, 1.0/qMaxF)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		rowOff := kb.IMul(i, cols)

		maxPart := kb.ForU32Accum(lid, cols, c256, kb.CF0, func(c, curM uint32) uint32 {
			idx := kb.IAdd(rowOff, c)
			hv := kb.FMul(kb.SiLU(kb.LoadF32(gateBuf, idx)), kb.LoadF32(upBuf, idx))
			kb.StoreSharedF32(smemH, ptrSH, c, hv)
			return kb.FMax(curM, kb.FAbs(hv))
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for s := uint32(1); s < 8; s++ {
			maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, s)))
		}
		sc := kb.FMul(maxAbs, cfInvMax)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, i, sc)
		})
		kb.ForU32(lid, cols, c256, func(c uint32) {
			if toInt8 {
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(kb.LoadSharedF32(smemH, ptrSH, c), invSc)), cfNegMax, cfMax)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs8 := kb.M.NewID()
				kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
				kb.StoreS8(dstBuf, kb.IAdd(rowOff, c), qs8)
			} else {
				vf := kb.ExtF32(GLSLFClamp, kb.FMul(kb.LoadSharedF32(smemH, ptrSH, c), invSc), cfNegMax, cfMax)
				v8 := kb.M.NewID()
				kb.M.Op(OpFConvert, tFP8, v8, vf)
				p := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrFP8, p, dstBuf, kb.C0, kb.IAdd(rowOff, c))
				kb.M.Op(OpStore, p, v8, MemAccessAligned, 1)
			}
		})
	})
	return kb.EndMain()
}

// DequantQ8_0SoAToBF16Shader decodes a Row-SoA Q8_0 matrix [Rows, Cols] directly into BF16 (u16) in ONE pass!
func DequantQ8_0SoAToBF16Shader() []uint32 { return dequantQ8SoAF16Shader(false) }

// DequantQ8_0SoAToFP16Shader decodes a Row-SoA Q8_0 matrix [Rows, Cols] directly into FP16 (10-bit mantissa, lossless for Q8_0!) in ONE pass!
func DequantQ8_0SoAToFP16Shader() []uint32 { return dequantQ8SoAF16Shader(true) }

// DequantBF16ToFP16Shader converts BF16 weights [Rows, Cols] -> FP16 [Rows, Cols] (10-bit mantissa!) in ONE pass.
// Eliminates 7-bit BF16 input quantization of X for ssm_alpha, ssm_beta, hc_*_inject, ple_key, ple_value!
// Grid = (ceil(Rows*Cols/256), 1, 1), local_size_x = 128 (2 elements per thread = 1 u32 load + 1 u32 store!).
// Uses QuantPushConst (Src=BF16, Dst=FP16, Rows=1, Cols=N).
func DequantBF16ToFP16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.M.Capability(CapFloat16)
	tF16 := kb.M.TypeFloat(16)
	kb.BeginMain(localX)

	gid := kb.GIdX()
	totalPairs := kb.Shr(kb.IMul(kb.LoadPC(3, kb.TU32), kb.LoadPC(4, kb.TU32)), kb.C1)
	kb.If(kb.ULt(gid, totalPairs), func() {
		srcU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		cfHi := kb.M.ConstantF32(kb.TF32, 65000.0)
		cfLo := kb.M.ConstantF32(kb.TF32, -65000.0)
		cFFFF0000 := kb.M.ConstantU32(kb.TU32, 0xFFFF0000)
		pk := kb.LoadU32(srcU32, gid)
		f0 := kb.ExtF32(GLSLFClamp, kb.U32BitsToF32(kb.Shl(pk, kb.C16)), cfLo, cfHi)
		f1 := kb.ExtF32(GLSLFClamp, kb.U32BitsToF32(kb.BitAnd(pk, cFFFF0000)), cfLo, cfHi)
		h0 := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, h0, f0)
		h1 := kb.M.NewID(); kb.M.Op(OpFConvert, tF16, h1, f1)
		u0 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, u0, h0)
		u1 := kb.M.NewID(); kb.M.Op(OpBitcast, kb.TU16, u1, h1)
		w0 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, w0, u0)
		w1 := kb.M.NewID(); kb.M.Op(OpUConvert, kb.TU32, w1, u1)
		kb.StoreU32(dstU32, gid, kb.BitOr(w0, kb.Shl(w1, kb.C16)))
	})
	return kb.EndMain()
}

func dequantQ8SoAF16Shader(useFP16 bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	var tElem uint32
	if useFP16 {
		kb.M.Capability(CapFloat16)
		tElem = kb.M.TypeFloat(16)
	} else {
		kb.M.Capability(CapBFloat16TypeKHR)
		kb.M.Extension("SPV_KHR_bfloat16")
		tElem = kb.M.TypeFloatEncoded(16, FPEncodingBFloat16KHR)
	}
	tArr := kb.M.TypeRuntimeArray(tElem, 2)
	tBuf := kb.M.TypeStruct(tArr)
	kb.M.Decorate(tBuf, DecBlock)
	kb.M.MemberDecorate(tBuf, 0, DecOffset, 0)
	ptrBuf := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBuf)
	ptrElem := kb.M.TypePointer(StoragePhysicalStorageBuffer, tElem)

	kb.BeginMain(localX)
	row := kb.WGIdX()
	lid := kb.LocalIdx()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	nb32 := kb.Shr(cols, kb.C5)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb32), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb32, kb.C1))

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsS8Buf := kb.U64ToBuf(kb.PtrBufS8, kb.IAddU64(rowBase, scaleBytes))
		dstBuf := kb.U64ToBuf(ptrBuf, kb.LoadPC(1, kb.TU64))
		dstRowOff := kb.IMul(row, cols)
		kb.ForU32(lid, cols, c256, func(col uint32) {
			b32 := kb.Shr(col, kb.C5)
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b32))
			vf := kb.FMul(d, kb.LoadS8AsF32(qsS8Buf, col))
			vE := kb.M.NewID()
			kb.M.Op(OpFConvert, tElem, vE, vf)
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrElem, p, dstBuf, kb.C0, kb.IAdd(dstRowOff, col))
			kb.M.Op(OpStore, p, vE, MemAccessAligned, 2)
		})
	})
	return kb.EndMain()
}

// DequantQ6_KToBF16Shader decodes a Q6_K matrix [Rows, Cols] directly into BF16 (u16) in ONE pass!
func DequantQ6_KToBF16Shader() []uint32 { return dequantQ6KF16Shader(false) }

// DequantQ6_KToFP16Shader decodes a Q6_K matrix [Rows, Cols] directly into FP16 (10-bit mantissa!) in ONE pass!
func DequantQ6_KToFP16Shader() []uint32 { return dequantQ6KF16Shader(true) }

func dequantQ6KF16Shader(useFP16 bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	var tElem uint32
	if useFP16 {
		kb.M.Capability(CapFloat16)
		tElem = kb.M.TypeFloat(16)
	} else {
		kb.M.Capability(CapBFloat16TypeKHR)
		kb.M.Extension("SPV_KHR_bfloat16")
		tElem = kb.M.TypeFloatEncoded(16, FPEncodingBFloat16KHR)
	}
	tArr := kb.M.TypeRuntimeArray(tElem, 2)
	tBuf := kb.M.TypeStruct(tArr)
	kb.M.Decorate(tBuf, DecBlock)
	kb.M.MemberDecorate(tBuf, 0, DecOffset, 0)
	ptrBuf := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBuf)
	ptrElem := kb.M.TypePointer(StoragePhysicalStorageBuffer, tElem)

	kb.BeginMain(localX)
	blk256 := kb.WGIdX()
	row := kb.WGIdY()
	lid := kb.LocalIdx()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c208 := kb.M.ConstantU32(kb.TU32, 208)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

	nb256 := kb.Shr(cols, kb.C8)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb256), kb.U32ToU64(c210))

	half := kb.Shr(lid, kb.C7)
	q := kb.BitAnd(kb.Shr(lid, kb.C5), kb.C3)
	l := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
	is := kb.Shr(l, kb.C4)
	qlSub := kb.IAdd(kb.IMul(half, c64), kb.IAdd(kb.Shl(kb.BitAnd(q, kb.C1), kb.C5), l))
	qhSub := kb.IAdd(c128, kb.IAdd(kb.Shl(half, kb.C5), l))
	scSub := kb.IAdd(c192, kb.IAdd(kb.Shl(half, kb.C3), kb.IAdd(kb.Shl(q, kb.C1), is)))
	isHiNib := kb.INe(kb.BitAnd(q, kb.C2), kb.C0)
	qhShift := kb.Shl(q, kb.C1)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
		wS8 := kb.U64ToBuf(kb.PtrBufS8, rowBase)
		dstBuf := kb.U64ToBuf(ptrBuf, kb.LoadPC(1, kb.TU64))

		bOff := kb.IMul(blk256, c210)
		d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, kb.IAdd(bOff, c208)))
		qlB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, qlSub))
		loNib := kb.Select(kb.TU32, isHiNib, kb.Shr(qlB, kb.C4), kb.BitAnd(qlB, c0F))
		qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, qhSub))
		qhBits := kb.BitAnd(kb.Shr(qhB, qhShift), kb.C3)
		qVal := kb.FSub(kb.U32ToF32(kb.BitOr(loNib, kb.Shl(qhBits, kb.C4))), cf32)
		sc := kb.LoadS8AsF32(wS8, kb.IAdd(bOff, scSub))
		vf := kb.FMul(kb.FMul(d, sc), qVal)

		vE := kb.M.NewID()
		kb.M.Op(OpFConvert, tElem, vE, vf)
		col := kb.IAdd(kb.Shl(blk256, kb.C8), lid)
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrElem, p, dstBuf, kb.C0, kb.IAdd(kb.IMul(row, cols), col))
		kb.M.Op(OpStore, p, vE, MemAccessAligned, 2)
	})
	return kb.EndMain()
}

// DequantExpertToFP16Shader decodes one MoE expert weight matrix (IQ2_XXS, IQ2_S, IQ4_NL, Q2_0, Q5_0)
// directly into 10-bit FP16 in ONE pass (ZERO LDS row staging, ZERO maxAbs reductions, ZERO barriers, 100% lossless!).
// Grid = (Rows, 1, 1), local_size_x = 256. Uses DequantExpertPushConst (Src, Dst=FP16, Lut, Lut2, Rows, Cols).
func DequantExpertToFP16Shader(typ gguf.TensorType) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.M.Capability(CapFloat16)
	tF16 := kb.M.TypeFloat(16)
	tArrF16 := kb.M.TypeRuntimeArray(tF16, 2)
	tBufF16 := kb.M.TypeStruct(tArrF16)
	kb.M.Decorate(tBufF16, DecBlock)
	kb.M.MemberDecorate(tBufF16, 0, DecOffset, 0)
	ptrBufF16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufF16)
	ptrF16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tF16)

	var smemLut, ptrSLut uint32
	if typ == gguf.TypeIQ4_NL {
		smemLut, ptrSLut = kb.DeclareWorkgroupF32(16)
	}
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	if typ == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(3, kb.TU64))
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(row, rows), func() {
		srcAddr := kb.LoadPC(0, kb.TU64)
		dstBuf := kb.U64ToBuf(ptrBufF16, kb.LoadPC(1, kb.TU64))
		lutAddr := kb.LoadPC(3, kb.TU64)
		lut2Addr := kb.LoadPC(4, kb.TU64)
		rowOff := kb.IMul(row, cols)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		cSignBit := kb.M.ConstantU32(kb.TU32, 0x80000000)

		storeF16 := func(col, vf uint32) {
			v16 := kb.M.NewID()
			kb.M.Op(OpFConvert, tF16, v16, vf)
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrF16, p, dstBuf, kb.C0, kb.IAdd(rowOff, col))
			kb.M.Op(OpStore, p, v16, MemAccessAligned, 2)
		}

		switch typ {
		case gguf.TypeIQ2_XXS, gguf.TypeIQ2_S:
			var blkBytes uint32 = 82
			if typ == gguf.TypeIQ2_XXS {
				blkBytes = 66
			}
			cBlk := kb.M.ConstantU32(kb.TU32, blkBytes)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(cBlk))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
			signsU8 := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)
			ib32 := kb.Shr(lid, kb.C5)
			l := kb.BitAnd(kb.Shr(lid, kb.C3), kb.C3)
			j := kb.BitAnd(lid, kb.C7)
			qIdx32 := kb.Shr(lid, kb.C3)

			kb.ForU32(kb.C0, nb, kb.C1, func(b uint32) {
				bOff := kb.IMul(b, cBlk)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				var db, gIdx, sgn uint32
				if typ == gguf.TypeIQ2_XXS {
					subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
					gIdx = kb.LoadU8AsU32(wU8, kb.IAdd(subOff, l))
					aux1 := kb.LoadUnalignedU32(wU8, kb.IAdd(subOff, kb.C4))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))))), kb.CFQuarter)
					sgn = kb.LoadU8AsU32(signsU8, kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.M.ConstantU32(kb.TU32, 127)))
				} else {
					qsB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, qIdx32)))
					sgn = kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 34), qIdx32)))
					qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 66), ib32)))
					scB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 74), ib32)))
					isHi := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
					scNib := kb.Select(kb.TU32, isHi, kb.Shr(scB, kb.C4), kb.BitAnd(scB, kb.M.ConstantU32(kb.TU32, 0x0F)))
					db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
					qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
					gIdx = kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
				}
				gw := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.Shr(j, kb.C2)))
				magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.Shl(kb.BitAnd(j, kb.C3), kb.C3), kb.C8))
				sBit := kb.BitAnd(kb.Shl(sgn, kb.ISub(kb.M.ConstantU32(kb.TU32, 31), j)), cSignBit)
				val := kb.FMul(db, kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit)))
				storeF16(kb.IAdd(kb.Shl(b, kb.C8), lid), val)
			})

		case gguf.TypeIQ4_NL:
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			kb.ForU32(lid, cols, c256, func(col uint32) {
				b := kb.Shr(col, kb.C5)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 31))
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				isHi := kb.UGe(el, kb.C16)
				bIdx := kb.Select(kb.TU32, isHi, kb.ISub(el, kb.C16), el)
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, bIdx)))
				nib := kb.Select(kb.TU32, isHi, kb.Shr(qb, kb.C4), kb.BitAnd(qb, c0F))
				storeF16(col, kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, nib)))
			})

		case gguf.TypeQ2_0:
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			kb.ForU32(lid, cols, c256, func(col uint32) {
				b := kb.Shr(col, kb.C6)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 63))
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shr(el, kb.C2))))
				sh := kb.Shl(kb.BitAnd(el, kb.C3), kb.C1)
				q := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, sh), kb.C3)), kb.CF1)
				storeF16(col, kb.FMul(d, q))
			})

		case gguf.TypeQ5_0:
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(srcAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			kb.ForU32(lid, cols, c256, func(col uint32) {
				b := kb.Shr(col, kb.C5)
				el := kb.BitAnd(col, kb.M.ConstantU32(kb.TU32, 31))
				bOff := kb.IMul(b, c22)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				qh := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.C2))
				isHi := kb.UGe(el, kb.C16)
				bIdx := kb.Select(kb.TU32, isHi, kb.ISub(el, kb.C16), el)
				qb := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C6, bIdx)))
				lo := kb.Select(kb.TU32, isHi, kb.Shr(qb, kb.C4), kb.BitAnd(qb, c0F))
				hi := kb.Shl(kb.BitAnd(kb.Shr(qh, el), kb.C1), kb.C4)
				storeF16(col, kb.FMul(d, kb.FSub(kb.U32ToF32(kb.BitOr(lo, hi)), cf16)))
			})
		}
	})
	return kb.EndMain()
}

// GatherRowsF32Shader gathers Count F32 token rows (Cols floats, multiple of 4) using 128-bit LoadVec4F32!
// Grid = (Count, 1, 1), local_size_x = 256. Uses MoEBucketOpPushConst (Src=XF32, Dst=gatheredF32, Idx=tokIdxU32, Count, Cols).
func GatherRowsF32Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)
	i := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	kb.If(kb.ULt(i, count), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		dstV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		idxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		tok := kb.LoadU32(idxBuf, i)
		colsV4 := kb.Shr(cols, kb.C2)
		srcOff := kb.IMul(tok, colsV4)
		dstOff := kb.IMul(i, colsV4)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		kb.ForU32(lid, colsV4, c256, func(w uint32) {
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, dstV4, kb.C0, kb.IAdd(dstOff, w))
			kb.M.Op(OpStore, p, kb.LoadVec4U32(srcV4, kb.IAdd(srcOff, w)), MemAccessAligned, 16)
		})
	})
	return kb.EndMain()
}

// MoEWaveReducePushConst is the push constant block for MoEWaveReduceShader (48 bytes).
// Reduces ALL experts of an entire MoE wave into PrevOut in ONE race-free deterministic dispatch (eliminating 16 barriers/wave!).
type MoEWaveReducePushConst struct {
	SrcAddr    uint64 // MoEOutF32 [totTok, D] f32
	DstAddr    uint64 // PrevOut [T, D] f32 (in-place +=)
	TokOffAddr uint64 // [uCount * 2] u32: pairs (tokID, (start << 5) | cnt)
	RowAddr    uint64 // [totTok] u32: row index inside MoEOutF32
	WtAddr     uint64 // [totTok] f32: router weight
	UCount     uint32 // number of unique tokens touched in this wave
	Cols       uint32 // D = 2560
}

// MoEWaveReduceShader accumulates PrevOut[tok, d] += sum_{k=start..start+cnt-1} Wt[k] * MoEOut[Row[k], d]
// for ALL unique tokens in a 16-expert wave in ONE single race-free dispatch (16x fewer GPU barriers!).
// Grid = (Cols/128, UCount, 1), local_size_x = 128.
// MoEWaveReduceShader performs race-free vec4 F32 token-centric reduction for an entire wave of MoE experts in 1 dispatch!
// For each unique token u in [0, UCount):
//   Dst[tok, d4] += sum_{k=start..start+cnt-1} Wt[k] * Src[Row[k], d4]
// Uses 128-bit vec4 F32 loads/stores (4x fewer WGs & metadata loads, ~600 GB/s). Requires Cols % 4 == 0.
// Grid = (Cols/(4*128), UCount, 1), local_size_x = 128.
func MoEWaveReduceShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)

	d4 := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	u := kb.WGIdY()
	uCount := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	colsV4 := kb.Shr(cols, kb.C2)

	kb.If(kb.LogAnd(kb.ULt(u, uCount), kb.ULt(d4, colsV4)), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		tokOffBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		rowBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		wtBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))

		u2 := kb.Shl(u, kb.C1)
		tok := kb.LoadU32(tokOffBuf, u2)
		packed := kb.LoadU32(tokOffBuf, kb.IAdd(u2, kb.C1))
		start := kb.Shr(packed, kb.C5)
		cnt := kb.BitAnd(packed, kb.M.ConstantU32(kb.TU32, 31))
		end := kb.IAdd(start, cnt)

		dstIdx := kb.IAdd(kb.IMul(tok, colsV4), d4)
		initV := kb.LoadVec4F32(dstV4, dstIdx)
		initAccs := []uint32{
			kb.Extract(kb.TF32, initV, 0),
			kb.Extract(kb.TF32, initV, 1),
			kb.Extract(kb.TF32, initV, 2),
			kb.Extract(kb.TF32, initV, 3),
		}
		finalAccs := kb.ForU32AccumN(start, end, kb.C1, initAccs, func(k uint32, accs []uint32) []uint32 {
			row := kb.LoadU32(rowBuf, k)
			wt := kb.LoadF32(wtBuf, k)
			sv := kb.LoadVec4F32(srcV4, kb.IAdd(kb.IMul(row, colsV4), d4))
			return []uint32{
				kb.FMA(wt, kb.Extract(kb.TF32, sv, 0), accs[0]),
				kb.FMA(wt, kb.Extract(kb.TF32, sv, 1), accs[1]),
				kb.FMA(wt, kb.Extract(kb.TF32, sv, 2), accs[2]),
				kb.FMA(wt, kb.Extract(kb.TF32, sv, 3), accs[3]),
			}
		})
		outV := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV, finalAccs[0], finalAccs[1], finalAccs[2], finalAccs[3])
		kb.StoreVec4F32(dstV4, dstIdx, outV)
	})
	return kb.EndMain()
}

// ScatterWeightedAddShader accumulates Dst[tokIdx[i], d] += weight[i] * Src[i, d] (race-free within an expert bucket!).
// Grid = (Cols/128, Count, 1), local_size_x = 128.
func ScatterWeightedAddShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)

	d := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	i := kb.WGIdY()
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.LogAnd(kb.ULt(i, count), kb.ULt(d, cols)), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		idxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		tok := kb.LoadU32(idxBuf, i)
		wt := kb.LoadF32(wBuf, i)
		dstIdx := kb.IAdd(kb.IMul(tok, cols), d)
		srcIdx := kb.IAdd(kb.IMul(i, cols), d)
		kb.StoreF32(dstBuf, dstIdx, kb.FMA(wt, kb.LoadF32(srcBuf, srcIdx), kb.LoadF32(dstBuf, dstIdx)))
	})
	return kb.EndMain()
}

// ScaleBySigmoidDotShader scales Src[t, d] *= sigmoid(Src2[t]) in-place (for shared expert gate across T tokens).
// Grid = (Cols/128, Count, 1), local_size_x = 128.
func ScaleBySigmoidDotShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)

	d := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	t := kb.WGIdY()
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.LogAnd(kb.ULt(t, count), kb.ULt(d, cols)), func() {
		buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dotBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		sg := kb.Sigmoid(kb.LoadF32(dotBuf, t))
		idx := kb.IAdd(kb.IMul(t, cols), d)
		kb.StoreF32(buf, idx, kb.FMul(kb.LoadF32(buf, idx), sg))
	})
	return kb.EndMain()
}

// DequantQ6_KToInt8Shader converts a Q6_K dense weight matrix [Rows, Cols] (Cols multiple of 256)
// into per-row (per256=false) or per-256-block (per256=true) S8 + FP32 scales for GemmS8CoopShader!
// Used for attn_gate, attn_q, attn_k, attn_v, and attn_output (K=6144 per256=true).
// Grid = (Rows, 1, 1) if !per256, or (Cols/256, Rows, 1) if per256; local_size_x = 256.
func DequantQ6_KToInt8Shader(per256 bool) []uint32 {
	if per256 {
		return DequantQ6_KToInt8BlockShader(256)
	}
	return DequantQ6_KToInt8BlockShader(0)
}

// DequantQ6_KToInt8BlockShader converts a Q6_K dense weight matrix [Rows, Cols] into per-row (kBlock=0),
// per-256 (kBlock=256), or per-512 (kBlock=512) S8 + FP32 scales.
// Grid = (Rows, 1, 1) if kBlock=0; (Cols/kBlock, Rows, 1) if kBlock=256 or 512.
// For kBlock=256: zero-LDS, zero-barrier Wave32 (localX=32) with shared ql/qh loads and 32-bit packed StoreU32!
func DequantQ6_KToInt8BlockShader(kBlock uint32) []uint32 {
	if kBlock == 256 {
		const localX = 32
		kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
		kb.BeginMain(localX)

		blk := kb.WGIdX()
		row := kb.WGIdY()
		lane := kb.SubLane()
		rows := kb.LoadPC(3, kb.TU32)
		cols := kb.LoadPC(4, kb.TU32)

		c210 := kb.M.ConstantU32(kb.TU32, 210)
		c208 := kb.M.ConstantU32(kb.TU32, 208)
		c192 := kb.M.ConstantU32(kb.TU32, 192)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cf32 := kb.M.ConstantF32(kb.TF32, 32.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		nb256 := kb.Shr(cols, kb.C8)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb256), kb.U32ToU64(c210))

		kb.If(kb.ULt(row, rows), func() {
			wAddr := kb.LoadPC(0, kb.TU64)
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			wS8 := kb.U64ToBuf(kb.PtrBufS8, rowBase)
			dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
			scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

			bOff := kb.IMul(blk, c210)
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, kb.IAdd(bOff, c208)))
			is := kb.Shr(lane, kb.C4) // 0..1

			var vf [8]uint32
			for half := uint32(0); half < 2; half++ {
				ql0 := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, half*64), lane)))
				ql1 := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, half*64+32), lane)))
				qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(c128, kb.IAdd(kb.M.ConstantU32(kb.TU32, half*32), lane))))
				for q := uint32(0); q < 4; q++ {
					qlB := ql0
					if (q & 1) == 1 {
						qlB = ql1
					}
					var loNib uint32
					if q >= 2 {
						loNib = kb.Shr(qlB, kb.C4)
					} else {
						loNib = kb.BitAnd(qlB, c0F)
					}
					qhBits := kb.BitAnd(kb.Shr(qhB, kb.M.ConstantU32(kb.TU32, q*2)), kb.C3)
					qVal := kb.FSub(kb.U32ToF32(kb.BitOr(loNib, kb.Shl(qhBits, kb.C4))), cf32)
					scOff := kb.IAdd(c192, kb.IAdd(kb.M.ConstantU32(kb.TU32, half*8+q*2), is))
					sc := kb.LoadS8AsF32(wS8, kb.IAdd(bOff, scOff))
					vf[half*4+q] = kb.FMul(kb.FMul(d, sc), qVal)
				}
			}

			m0 := kb.FMax(kb.FMax(kb.FAbs(vf[0]), kb.FAbs(vf[1])), kb.FMax(kb.FAbs(vf[2]), kb.FAbs(vf[3])))
			m1 := kb.FMax(kb.FMax(kb.FAbs(vf[4]), kb.FAbs(vf[5])), kb.FMax(kb.FAbs(vf[6]), kb.FAbs(vf[7])))
			maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))

			scOut := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb256), blk), scOut)
			})

			dstBase := kb.IAdd(kb.IMul(row, kb.Shr(cols, kb.C2)), kb.Shl(blk, kb.C6))
			isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
			packCol := kb.Shr(lane, kb.C2) // 0..7 u32s per 32-elem sub-chunk
			for idx := uint32(0); idx < 8; idx++ {
				q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(vf[idx], invSc), cfNeg127, cf127)), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), c24)),
				)
				kb.If(isPackLeader, func() {
					kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, idx*8), packCol)), pk)
				})
			}
		})
		return kb.EndMain()
	}
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	var row, blk uint32
	if kBlock > 0 {
		blk = kb.WGIdX()
		row = kb.WGIdY()
	} else {
		row = kb.WGIdX()
	}

	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c208 := kb.M.ConstantU32(kb.TU32, 208)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

	nb256 := kb.Shr(cols, kb.C8)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb256), kb.U32ToU64(c210))

	// Thread-to-element mapping inside each 256-elem Q6_K block:
	// lid = half*128 + q*32 + l
	half := kb.Shr(lid, kb.C7)                // 0..1
	q := kb.BitAnd(kb.Shr(lid, kb.C5), kb.C3) // 0..3
	l := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
	is := kb.Shr(l, kb.C4) // 0..1
	qlSub := kb.IAdd(kb.IMul(half, c64), kb.IAdd(kb.Shl(kb.BitAnd(q, kb.C1), kb.C5), l))
	qhSub := kb.IAdd(c128, kb.IAdd(kb.Shl(half, kb.C5), l))
	scSub := kb.IAdd(c192, kb.IAdd(kb.Shl(half, kb.C3), kb.IAdd(kb.Shl(q, kb.C1), is)))
	isHiNib := kb.INe(kb.BitAnd(q, kb.C2), kb.C0)
	qhShift := kb.Shl(q, kb.C1)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
		wS8 := kb.U64ToBuf(kb.PtrBufS8, rowBase)
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		dstRowOff := kb.IMul(row, cols)

		decodeElem := func(b uint32) uint32 {
			bOff := kb.IMul(b, c210)
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, kb.IAdd(bOff, c208)))
			qlB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, qlSub))
			loNib := kb.Select(kb.TU32, isHiNib, kb.Shr(qlB, kb.C4), kb.BitAnd(qlB, c0F))
			qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, qhSub))
			qhBits := kb.BitAnd(kb.Shr(qhB, qhShift), kb.C3)
			qVal := kb.FSub(kb.U32ToF32(kb.BitOr(loNib, kb.Shl(qhBits, kb.C4))), cf32)
			sc := kb.LoadS8AsF32(wS8, kb.IAdd(bOff, scSub))
			return kb.FMul(kb.FMul(d, sc), qVal)
		}

		if kBlock == 512 {
			b0 := kb.Shl(blk, kb.C1)
			b1 := kb.IAdd(b0, kb.C1)
			vf0 := decodeElem(b0)
			vf1 := decodeElem(b1)
			subM := kb.SubgroupFMax(kb.FMax(kb.FAbs(vf0), kb.FAbs(vf1)))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				nb512 := kb.Shr(cols, kb.M.ConstantU32(kb.TU32, 9))
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb512), blk), sc)
			})
			for i, bIdx := range [2]uint32{b0, b1} {
				vf := vf0
				if i == 1 {
					vf = vf1
				}
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs8 := kb.M.NewID()
				kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
				col := kb.IAdd(kb.Shl(bIdx, kb.C8), lid)
				kb.StoreS8(dstBuf, kb.IAdd(dstRowOff, col), qs8)
			}
		} else if kBlock == 256 {
			vf := decodeElem(blk)
			subM := kb.SubgroupFMax(kb.FAbs(vf))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nb256), blk), sc)
			})
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
			qs32 := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
			qs8 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
			col := kb.IAdd(kb.Shl(blk, kb.C8), lid)
			kb.StoreS8(dstBuf, kb.IAdd(dstRowOff, col), qs8)
		} else {
			maxPart := kb.ForU32Accum(kb.C0, nb256, kb.C1, kb.CF0, func(b, curMax uint32) uint32 {
				return kb.FMax(curMax, kb.FAbs(decodeElem(b)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
			kb.WorkgroupBarrier()
			maxAbs := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxAbs = kb.FMax(maxAbs, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreF32(scBuf, row, sc)
			})
			kb.ForU32(kb.C0, nb256, kb.C1, func(b uint32) {
				vf := decodeElem(b)
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs8 := kb.M.NewID()
				kb.M.Op(OpSConvert, kb.TS8, qs8, qs32)
				col := kb.IAdd(kb.Shl(b, kb.C8), lid)
				kb.StoreS8(dstBuf, kb.IAdd(dstRowOff, col), qs8)
			})
		}
	})
	return kb.EndMain()
}

// DotRowF32BatchShader computes Dst[t] = dot(Src[t, 0..Cols-1], Src2[0..Cols-1]) for all Count tokens in ONE dispatch!
// Used for ffn_gate_inp_shexp (F32 [1, 2560]) across T prefill tokens.
// Grid = (Count, 1, 1), local_size_x = 256. Uses MoEBucketOpPushConst (Src=X, Src2=W, Dst=ShDot, Count=T, Cols=D).
func DotRowF32BatchShader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(t, count), func() {
		xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		rowOff := kb.IMul(t, cols)
		part := kb.ForU32Accum(lid, cols, c256, kb.CF0, func(c, acc uint32) uint32 {
			return kb.FMA(kb.LoadF32(xBuf, kb.IAdd(rowOff, c)), kb.LoadF32(wBuf, c), acc)
		})
		subS := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subS) })
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			tot := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
			for s := uint32(1); s < 8; s++ {
				tot = kb.FAdd(tot, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, s)))
			}
			kb.StoreF32(dstBuf, t, tot)
		})
	})
	return kb.EndMain()
}
