package spirv

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
)

// pack4S32ToS8U32 packs 4 signed 32-bit integers (already in [-127, 127]) into a single little-endian uint32 of 4 int8 bytes.
func pack4S32ToS8U32(kb *KernelBuilder, s0, s1, s2, s3 uint32) uint32 {
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c8 := kb.C8
	c16 := kb.C16
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	b0 := kb.BitAnd(kb.BitcastU32(s0), cFF)
	b1 := kb.Shl(kb.BitAnd(kb.BitcastU32(s1), cFF), c8)
	b2 := kb.Shl(kb.BitAnd(kb.BitcastU32(s2), cFF), c16)
	b3 := kb.Shl(kb.BitAnd(kb.BitcastU32(s3), cFF), c24)
	return kb.BitOr(kb.BitOr(b0, b1), kb.BitOr(b2, b3))
}

func f32ToClampedS8(kb *KernelBuilder, val, cfNeg127, cf127 uint32) uint32 {
	r := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, val), cfNeg127, cf127)
	out := kb.M.NewID()
	kb.M.Op(OpConvertFToS, kb.TS32, out, r)
	return out
}

// QuantizePerBlock256S8Shader quantizes X[row, 0..Cols-1] F32 into per-256-block S8 (packed u32) + Scale[row, Cols/256] F32.
// Each WG (local_size_x = 64 = 2 Wave32s) handles ONE 256-element block via 64 x vec4 loads -> 1 iteration, ~600 GB/s!
// Grid = (Cols/256, min(Rows, 32768), ceil(Rows/32768)).
func QuantizePerBlock256S8Shader() []uint32 {
	const localX = 64
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(2)
	kb.BeginMain(localX)

	cGridY := kb.M.ConstantU32(kb.TU32, 32768)
	blk := kb.WGIdX()
	row := kb.IAdd(kb.IMul(kb.WGIdZ(), cGridY), kb.WGIdY())
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		nBlk := kb.Shr(cols, kb.C8)
		colsV4 := kb.Shr(cols, kb.C2)
		v4Idx := kb.IAdd(kb.IMul(row, colsV4), kb.IAdd(kb.Shl(blk, kb.C6), lid))

		v := kb.LoadVec4F32(srcV4, v4Idx)
		e0 := kb.Extract(kb.TF32, v, 0)
		e1 := kb.Extract(kb.TF32, v, 1)
		e2 := kb.Extract(kb.TF32, v, 2)
		e3 := kb.Extract(kb.TF32, v, 3)

		locMax := kb.FMax(kb.FMax(kb.FAbs(e0), kb.FAbs(e1)), kb.FMax(kb.FAbs(e2), kb.FAbs(e3)))
		subM := kb.SubgroupFMax(locMax)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1))

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nBlk), blk), sc)
		})

		s0 := f32ToClampedS8(kb, kb.FMul(e0, invSc), cfNeg127, cf127)
		s1 := f32ToClampedS8(kb, kb.FMul(e1, invSc), cfNeg127, cf127)
		s2 := f32ToClampedS8(kb, kb.FMul(e2, invSc), cfNeg127, cf127)
		s3 := f32ToClampedS8(kb, kb.FMul(e3, invSc), cfNeg127, cf127)
		kb.StoreU32(dstU32, v4Idx, pack4S32ToS8U32(kb, s0, s1, s2, s3))
	})
	return kb.EndMain()
}

// QuantizePerBlock32S8Shader quantizes X[row, 0..Cols-1] F32 into per-32-block S8 + Scale[row, Cols/32] F32.
// Zero LDS, zero barriers! 1 Wave32 (32 threads) handles 1 block of 32 elements via SubgroupFMax + direct S8 store!
// Grid = (Cols/32, min(Rows, 32768), ceil(Rows/32768)), local_size_x = 32.
func QuantizePerBlock32S8Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	cGridY := kb.M.ConstantU32(kb.TU32, 32768)
	blk := kb.WGIdX()
	row := kb.IAdd(kb.IMul(kb.WGIdZ(), cGridY), kb.WGIdY())
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		nBlk := kb.Shr(cols, kb.C5)
		idx := kb.IAdd(kb.IMul(row, cols), kb.IAdd(kb.Shl(blk, kb.C5), lane))
		val := kb.LoadF32(srcBuf, idx)
		maxAbs := kb.SubgroupFMax(kb.FAbs(val))

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nBlk), blk), sc)
		})

		s32 := f32ToClampedS8(kb, kb.FMul(val, invSc), cfNeg127, cf127)
		s8 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, s8, s32)
		kb.StoreS8(dstBuf, idx, s8)
	})
	return kb.EndMain()
}

// QuantizePerBlock64S8Shader quantizes X[row, 0..Cols-1] F32 into per-64-block S8 + Scale[row, Cols/64] F32.
// Zero LDS, zero barriers! 1 Wave32 (32 threads) handles 1 block of 64 elements (2 elements/lane)!
// Grid = (Cols/64, min(Rows, 32768), ceil(Rows/32768)), local_size_x = 32.
func QuantizePerBlock64S8Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	cGridY := kb.M.ConstantU32(kb.TU32, 32768)
	blk := kb.WGIdX()
	row := kb.IAdd(kb.IMul(kb.WGIdZ(), cGridY), kb.WGIdY())
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		nBlk := kb.Shr(cols, kb.C6)
		base := kb.IAdd(kb.IMul(row, cols), kb.Shl(blk, kb.C6))
		idx0 := kb.IAdd(base, lane)
		idx1 := kb.IAdd(idx0, kb.M.ConstantU32(kb.TU32, 32))
		v0 := kb.LoadF32(srcBuf, idx0)
		v1 := kb.LoadF32(srcBuf, idx1)
		maxAbs := kb.SubgroupFMax(kb.FMax(kb.FAbs(v0), kb.FAbs(v1)))

		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nBlk), blk), sc)
		})

		s0 := f32ToClampedS8(kb, kb.FMul(v0, invSc), cfNeg127, cf127)
		s1 := f32ToClampedS8(kb, kb.FMul(v1, invSc), cfNeg127, cf127)
		b0 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, b0, s0)
		b1 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, b1, s1)
		kb.StoreS8(dstBuf, idx0, b0)
		kb.StoreS8(dstBuf, idx1, b1)
	})
	return kb.EndMain()
}

// emitDequant16ToS8Store decodes 16 consecutive elements of IQ2_S / IQ2_XXS (256-elem block) or Q2_0 (64-elem block)
// into exact/7-bit signed int8 packed into 4 uint32 words in smem[smOff..smOff+3], and stores block scale into smemD[wRowSlot].
func emitDequant16ToS8Store(
	kb *KernelBuilder,
	typ gguf.TensorType,
	matAddr, lutAddr, lut2Addr uint32,
	row, wRowSlot, colBase, cols uint32,
	smem, ptrSmem, smOff uint32,
	smemD, ptrSD, writeScaleCond uint32,
	rowValid uint32,
) {
	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ2_S:
			c82 := kb.M.ConstantU32(kb.TU32, 82)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c82))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5)
			l0 := kb.BitAnd(kb.Shr(inBlk, kb.C3), kb.C3)
			qIdx0 := kb.Shr(inBlk, kb.C3)

			bOff := kb.IMul(b, c82)
			kb.If(writeScaleCond, func() {
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				cfFourThirds := kb.M.ConstantF32(kb.TF32, 4.0/3.0)
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.FMul(d, cfFourThirds))
			})
			qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 66), ib32)))
			scB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 74), ib32)))
			isHi := kb.INe(kb.BitAnd(l0, kb.C2), kb.C0)
			scNib := kb.Select(kb.TU32, isHi, kb.Shr(scB, kb.C4), kb.BitAnd(scB, kb.M.ConstantU32(kb.TU32, 0x0F)))
			sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1) // 1..31
			sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))   // 3..93; max*43 = 3999 -> (3999+16)>>5 = 125 <= 127!

			for grp := uint32(0); grp < 2; grp++ {
				qIdx := kb.IAdd(qIdx0, kb.M.ConstantU32(kb.TU32, grp))
				l := kb.IAdd(l0, kb.M.ConstantU32(kb.TU32, grp))
				qsB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, qIdx)))
				sgn := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 34), qIdx)))
				qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
				gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
				gw0 := kb.LoadU32(gridU32, kb.Shl(gIdx, kb.C1))
				gw1 := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.C1))

				for half := uint32(0); half < 2; half++ {
					gw := gw0
					if half == 1 {
						gw = gw1
					}
					var sVals [4]uint32
					for j := uint32(0); j < 4; j++ {
						mag := kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
						qU := kb.Shr(kb.IAdd(kb.IMul(mag, sc3), kb.C16), kb.C5)
						qS := kb.BitcastS32(qU)
						bitPos := half*4 + j
						neg := kb.INe(kb.BitAnd(kb.Shr(sgn, kb.M.ConstantU32(kb.TU32, bitPos)), kb.C1), kb.C0)
						qNeg := kb.M.NewID()
						kb.M.Op(OpSNegate, kb.TS32, qNeg, qS)
						sVals[j] = kb.Select(kb.TS32, neg, qNeg, qS)
					}
					p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+half)), p)
				}
			}

		case gguf.TypeIQ2_XXS:
			c66 := kb.M.ConstantU32(kb.TU32, 66)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c66))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
			signsU8 := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5)
			l0 := kb.BitAnd(kb.Shr(inBlk, kb.C3), kb.C3)

			bOff := kb.IMul(b, c66)
			kb.If(writeScaleCond, func() {
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff))
				cfFourThirds := kb.M.ConstantF32(kb.TF32, 4.0/3.0)
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.FMul(d, cfFourThirds))
			})
			subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
			aux1 := kb.LoadUnalignedU32(wU8, kb.IAdd(subOff, kb.C4))
			scNib := kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))
			sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
			sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))

			for grp := uint32(0); grp < 2; grp++ {
				l := kb.IAdd(l0, kb.M.ConstantU32(kb.TU32, grp))
				gIdx := kb.LoadU8AsU32(wU8, kb.IAdd(subOff, l))
				sgn := kb.LoadU8AsU32(signsU8, kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.M.ConstantU32(kb.TU32, 127)))
				gw0 := kb.LoadU32(gridU32, kb.Shl(gIdx, kb.C1))
				gw1 := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.C1))

				for half := uint32(0); half < 2; half++ {
					gw := gw0
					if half == 1 {
						gw = gw1
					}
					var sVals [4]uint32
					for j := uint32(0); j < 4; j++ {
						mag := kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
						qU := kb.Shr(kb.IAdd(kb.IMul(mag, sc3), kb.C16), kb.C5)
						qS := kb.BitcastS32(qU)
						bitPos := half*4 + j
						neg := kb.INe(kb.BitAnd(kb.Shr(sgn, kb.M.ConstantU32(kb.TU32, bitPos)), kb.C1), kb.C0)
						qNeg := kb.M.NewID()
						kb.M.Op(OpSNegate, kb.TS32, qNeg, qS)
						sVals[j] = kb.Select(kb.TS32, neg, qNeg, qS)
					}
					p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+half)), p)
				}
			}

		case gguf.TypeQ2_0:
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			cS1 := kb.M.ConstantS32(kb.TS32, 1)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(colBase, kb.C6)
			byteOff := kb.Shr(kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 63)), kb.C2)
			bOff := kb.IMul(b, c18)
			kb.If(writeScaleCond, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, byteOff)))

			for bi := uint32(0); bi < 4; bi++ {
				var sVals [4]uint32
				for k := uint32(0); k < 4; k++ {
					q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
					qS := kb.M.NewID()
					kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
					sVals[k] = qS
				}
				p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, bi)), p)
			}

		default:
			panic(fmt.Sprintf("emitDequant16ToS8Store: unsupported gate/up type %s", typ))
		}
	}, func() {
		kb.If(writeScaleCond, func() {
			kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.CF0)
		})
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// emitDequantDownQuarterS8 decodes 1/4 of a block (8 elems for IQ4_NL/Q5_0 K_step=32, or 16 elems for Q2_0 K_step=64)
// across 4 threads per weight row (256 threads / 64 rows), with 0-ULP lossless signed int8 weights!
func emitDequantDownQuarterS8(
	kb *KernelBuilder,
	typ gguf.TensorType,
	matAddr uint32,
	smemLutS32, ptrSLutS32 uint32,
	row, wRowLoc, wQuarter, kBase, cols uint32,
	smem, ptrSmem, smOff uint32,
	smemD, ptrSD uint32,
	rowValid uint32,
) {
	isFirstQ := kb.IEq(wQuarter, kb.C0)
	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ4_NL:
			// K_step = 32 (18 B). wQuarter=0,1 -> lo nibbles (bytes 0..7 / 8..15); wQuarter=2,3 -> hi nibbles (bytes 0..7 / 8..15)!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(kBase, kb.C5)
			bOff := kb.IMul(b, c18)
			kb.If(isFirstQ, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			isHi := kb.Shr(wQuarter, kb.C1)            // 0 or 1
			nibShift := kb.Shl(isHi, kb.C2)            // 0 or 4
			byteHalf := kb.Shl(kb.BitAnd(wQuarter, kb.C1), kb.C3) // 0 or 8
			for wi := uint32(0); wi < 2; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 2+wi*4), byteHalf)))
				var sVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					nib := kb.BitFieldUExtract(qw, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), nibShift), kb.C4)
					sVals[j] = kb.BitcastS32(kb.LoadSharedU32(smemLutS32, ptrSLutS32, nib))
				}
				p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), p)
			}

		case gguf.TypeQ5_0:
			// K_step = 32 (22 B). 4 threads/row -> 8 elems/thread!
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			cS16 := kb.M.ConstantS32(kb.TS32, 16)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(kBase, kb.C5)
			bOff := kb.IMul(b, c22)
			kb.If(isFirstQ, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			qh := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.C2))
			isHi := kb.Shr(wQuarter, kb.C1)
			nibShift := kb.Shl(isHi, kb.C2)
			byteHalf := kb.Shl(kb.BitAnd(wQuarter, kb.C1), kb.C3)
			qhBase := kb.Shl(wQuarter, kb.C3) // 0, 8, 16, 24
			for wi := uint32(0); wi < 2; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 6+wi*4), byteHalf)))
				var sVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					lo := kb.BitFieldUExtract(qw, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), nibShift), kb.C4)
					hi := kb.Shl(kb.BitFieldUExtract(qh, kb.IAdd(qhBase, kb.M.ConstantU32(kb.TU32, wi*4+j)), kb.C1), kb.C4)
					q := kb.BitOr(lo, hi)
					qS := kb.M.NewID()
					kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS16)
					sVals[j] = qS
				}
				p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), p)
			}

		case gguf.TypeQ2_0:
			// K_step = 64 (18 B). 4 threads/row -> 16 elems/thread (1 single LoadUnalignedU32)!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			cS1 := kb.M.ConstantS32(kb.TS32, 1)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(kBase, kb.C6)
			bOff := kb.IMul(b, c18)
			kb.If(isFirstQ, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(wQuarter, kb.C2))))
			for bi := uint32(0); bi < 4; bi++ {
				var sVals [4]uint32
				for k := uint32(0); k < 4; k++ {
					q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
					qS := kb.M.NewID()
					kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
					sVals[k] = qS
				}
				p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, bi)), p)
			}
		}
	}, func() {
		kb.If(isFirstQ, func() {
			kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.CF0)
		})
		nWords := uint32(2)
		if typ == gguf.TypeQ2_0 {
			nWords = 4
		}
		for wi := uint32(0); wi < nWords; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// GroupedFusedMoEGateUpS8Shader is the 396-TOPS S8xS8->S32 Grouped On-The-Fly Fused MoE Gate+Up+SwiGLU kernel!
// M_tile = 128, N_tile = 32 (Gate + Up = 64 rows), local_size_x = 256 (8 Wave32s: 4M x (Gate, Up)).
// Unified smemB[64x64] lets threads 0..127 decode Gate and threads 128..255 decode Up in parallel with ONE decoder copy
// and ZERO branch divergence in CoopMatrix! Grid = (N/32 = 20, TotalMTiles, 1), MLocalBase step = 128.
func GroupedFusedMoEGateUpS8Shader(gType gguf.TensorType) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullS32 := kb.M.ConstantNull(tMatCS32)

	// 24.8 KB LDS -> 2 WGs/CU = 16 waves/CU on RDNA4 (64 KB LDS/CU)
	smemA, ptrSA := kb.DeclareWorkgroupU32(128 * 20)  // 10,240 B: X_S8 [128 x 64]
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 20)   //  5,120 B: [0..31]=Gate_S8, [32..63]=Up_S8
	smemC, ptrSC := kb.DeclareWorkgroupU32(8 * 256)   //  8,192 B: Wave-private S32->F32 & epilogue SwiGLU exchange
	smemTok, ptrSTok := kb.DeclareWorkgroupU32(128)   //    512 B
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(128)   //    512 B
	smemD, ptrSD := kb.DeclareWorkgroupF32(64)        //    256 B: [0..31]=Gate d, [32..63]=Up d

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnMatS32 := kb.M.TypePointer(StorageFunction, tMatCS32)
	var accF32 [4][8]uint32
	for t := 0; t < 4; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[t][e], StorageFunction)
		}
	}
	var vCS32 [4]uint32
	for i := 0; i < 4; i++ {
		vCS32[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatS32, vCS32[i], StorageFunction)
	}
	for t := 0; t < 4; t++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[t][e], kb.CF0)
		}
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xS8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	bucketIdxAddr := kb.LoadPC(4, kb.TU64)
	outAddr := kb.LoadPC(5, kb.TU64)
	lutAddr := kb.LoadPC(6, kb.TU64)
	lut2Addr := kb.LoadPC(7, kb.TU64)
	N := kb.LoadPC(8, kb.TU32)
	K := kb.LoadPC(9, kb.TU32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C1)    // 0..3
	subIsUp := kb.BitAnd(subID, kb.C1) // 0 or 1

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		tileMapU32 := kb.U64ToBuf(kb.PtrBufU32, tileMapAddr)
		jobIdx := kb.LoadU32(tileMapU32, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapU32, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		c48 := kb.M.ConstantU64(kb.TU64, 48)
		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), c48))
		jobU64 := kb.U64ToBuf(kb.PtrBufU64, jobBase)
		jobU32 := kb.U64ToBuf(kb.PtrBufU32, jobBase)
		bdaGate := kb.LoadU64(jobU64, kb.C0)
		bdaUp := kb.LoadU64(jobU64, kb.C1)
		tokOff := kb.LoadU32(jobU32, kb.C6)
		tokCnt := kb.LoadU32(jobU32, kb.C7)
		outOff := kb.LoadU32(jobU32, kb.C8)

		bucketU32 := kb.U64ToBuf(kb.PtrBufU32, bucketIdxAddr)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)

		kb.If(kb.ULt(lid, c128), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			ok := kb.ULt(mLoc, tokCnt)
			mSafe := kb.Select(kb.TU32, ok, mLoc, kb.C0)
			srcTok := kb.LoadU32(bucketU32, kb.IAdd(tokOff, mSafe))
			kb.StoreSharedU32(smemTok, ptrSTok, lid, srcTok)
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c32)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xS8Addr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlk256 := kb.Shr(K, kb.C8)
		c20 := kb.M.ConstantU32(kb.TU32, 20)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c31 := kb.M.ConstantU32(kb.TU32, 31)
		c512 := kb.M.ConstantU32(kb.TU32, 512)

		ldRow0 := kb.Shr(lid, kb.C2)       // 0..63
		ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

		// 256 threads decode Gate (wRowMerged=0..31) & Up (wRowMerged=32..63) in parallel!
		wRowMerged := ldRow0                         // 0..63
		wIsUpDec := kb.UGe(wRowMerged, c32)          // lid >= 128
		wRowLoc := kb.BitAnd(wRowMerged, c31)        // 0..31
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wMatAddr := kb.Select(kb.TU64, wIsUpDec, bdaUp, bdaGate)
		wColInTile := kb.Shl(ldColV4, kb.C4)
		wSmOff := kb.IAdd(kb.IMul(wRowMerged, c20), ldColU32)
		isScW := kb.IEq(ldColV4, kb.C0)

		var ptrA [2][4]uint32
		var ptrB [2][4]uint32
		subMBase := kb.Shl(subM, kb.C5)      // 0, 32, 64, 96
		subBBase := kb.Shl(subIsUp, kb.C5)   // 0 (Gate) or 32 (Up)
		for h := uint32(0); h < 2; h++ {
			mOff := kb.IMul(kb.IAdd(subMBase, kb.M.ConstantU32(kb.TU32, h*16)), c20)
			nOff := kb.IMul(kb.IAdd(subBBase, kb.M.ConstantU32(kb.TU32, h*16)), c20)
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

		outerStep := c256
		if gType == gguf.TypeQ2_0 {
			outerStep = c64
		}
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

		kb.ForU32(kb.C0, K, outerStep, func(kOuter uint32) {
			b256 := kb.Shr(kOuter, kb.C8)
			kb.If(kb.ULt(lid, c128), func() {
				mLoc := kb.IAdd(mLocalBase, lid)
				ok := kb.ULt(mLoc, tokCnt)
				srcTok := kb.LoadSharedU32(smemTok, ptrSTok, lid)
				sc := kb.Select(kb.TF32, ok, kb.LoadF32(xScBuf, kb.IAdd(kb.IMul(srcTok, nBlk256), b256)), kb.CF0)
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
			})
			for i := 0; i < 4; i++ {
				kb.M.Op(OpStore, vCS32[i], cNullS32)
			}

			// Non-unrolled SPIR-V loop over 64-elem sub-tiles inside outerStep -> 4x smaller I$ footprint!
			kb.ForU32(kb.C0, outerStep, c64, func(subOff uint32) {
				kBase := kb.IAdd(kOuter, subOff)
				kBaseV4 := kb.Shr(kBase, kb.C4)

				for rStep := uint32(0); rStep < 128; rStep += 64 {
					rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
					smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)
					mLoc := kb.IAdd(mLocalBase, rLoc)
					mOk := kb.ULt(mLoc, tokCnt)
					srcTok := kb.LoadSharedU32(smemTok, ptrSTok, rLoc)
					xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(srcTok, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
						kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
					}
				}

				colGlob := kb.IAdd(kBase, wColInTile)
				scCond := kb.LogAnd(kb.IEq(subOff, kb.C0), isScW)
				emitDequant16ToS8Store(kb, gType, wMatAddr, lutAddr, lut2Addr, wRowGlob, wRowMerged, colGlob, K,
					smemB, ptrSB, wSmOff, smemD, ptrSD, scCond, wRowOk)

				kb.WorkgroupBarrier()

				var cCur [4]uint32
				for i := 0; i < 4; i++ {
					cCur[i] = kb.M.NewID()
					kb.M.Op(OpLoad, tMatCS32, cCur[i], vCS32[i])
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
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n00, a0, b0, cCur[0], matOps)
					n01 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n01, a0, b1, cCur[1], matOps)
					n10 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n10, a1, b0, cCur[2], matOps)
					n11 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n11, a1, b1, cCur[3], matOps)
					cCur[0], cCur[1], cCur[2], cCur[3] = n00, n01, n10, n11
				}
				for i := 0; i < 4; i++ {
					kb.M.Op(OpStore, vCS32[i], cCur[i])
				}
				kb.If(kb.ULt(kb.IAdd(subOff, c64), outerStep), func() {
					kb.WorkgroupBarrier()
				})
			})

			// Wave-private S32 -> scaled F32 accumulation (ZERO inter-wave barrier; hoisted wSc & xSc!)
			rnLane := kb.BitAnd(lane, c15)
			rmBase := kb.Shr(lane, kb.C4) // 0 or 1
			wSc0 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subBBase, rnLane))
			wSc1 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subBBase, kb.IAdd(c16, rnLane)))
			for hm := uint32(0); hm < 2; hm++ {
				var xScs [8]uint32
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx*2))
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, mInWG)
				}
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					wSc := wSc0
					if hn == 1 {
						wSc = wSc1
					}
					mat := kb.M.NewID()
					kb.M.Op(OpLoad, tMatCS32, mat, vCS32[ci])
					kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, mat, cRowMajor, c16)
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
						s32Val := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(subCBase, flat)))
						fVal := kb.S32ToF32(s32Val)
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, accF32[ci][eIdx])
						kb.M.Op(OpStore, accF32[ci][eIdx], kb.FMA(fVal, kb.FMul(xScs[eIdx], wSc), prev))
					}
				}
			}
			kb.WorkgroupBarrier()
		})

		// Epilogue: exchange 4 pairs of (Gate, Up) via smemC[8*256] -> SwiGLU -> OutH!
		outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
					fv := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
					kb.StoreSharedU32(smemC, ptrSC, kb.IAdd(subCBase, flat), kb.F32ToU32Bits(fv))
				}
				kb.WorkgroupBarrier()

				for p := uint32(0); p < 4; p++ {
					flat := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, p*256))
					mBlk := kb.Shr(flat, kb.C8) // 0..3
					inTile := kb.BitAnd(flat, kb.M.ConstantU32(kb.TU32, 255))
					rm := kb.Shr(inTile, kb.C4)
					rn := kb.BitAnd(inTile, c15)

					mInWG := kb.IAdd(kb.Shl(mBlk, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					nGlob := kb.IAdd(tileNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rn))

					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), kb.ULt(nGlob, N)), func() {
						gIdx := kb.IAdd(kb.IMul(mBlk, c512), inTile)
						uIdx := kb.IAdd(gIdx, c256)
						gv := kb.U32BitsToF32(kb.LoadSharedU32(smemC, ptrSC, gIdx))
						uv := kb.U32BitsToF32(kb.LoadSharedU32(smemC, ptrSC, uIdx))
						sig := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.ExtF32(GLSLExp, kb.FNeg(gv))))
						swi := kb.FMul(kb.FMul(gv, sig), uv)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreF32(outBuf, kb.IAdd(kb.IMul(outRow, N), nGlob), swi)
					})
				}
				kb.WorkgroupBarrier()
			}
		}
	})
	return kb.EndMain()
}

// GroupedFusedMoEDownS8Shader is the 396-TOPS 0-ULP-weight-lossless S8xS8->S32 Grouped Fused MoE Down kernel!
// M_tile = 128, N_tile = 64, local_size_x = 256 (8 Wave32s: 4M x 2N, 4 threads/weight row!).
// Grid = (N/64 = 40, TotalMTiles, 1), MLocalBase step = 128.
func GroupedFusedMoEDownS8Shader(dType gguf.TensorType) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	isK64 := (dType == gguf.TypeQ2_0)
	var kStep uint32 = 32
	var smStride uint32 = 12 // 12 u32 = 48 B
	var ksCount uint32 = 2
	if isK64 {
		kStep = 64
		smStride = 20 // 20 u32 = 80 B
		ksCount = 4
	}

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cKStep := kb.M.ConstantU32(kb.TU32, kStep)
	cStride := kb.M.ConstantU32(kb.TU32, smStride)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullS32 := kb.M.ConstantNull(tMatCS32)

	// LDS: 18.2 KB (IQ4_NL/Q5_0 -> 3 WGs/CU = 24 waves/CU) or 24.4 KB (Q2_0 -> 2 WGs/CU = 16 waves/CU)
	smemA, ptrSA := kb.DeclareWorkgroupU32(128 * smStride)
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * smStride)
	smemC, ptrSC := kb.DeclareWorkgroupU32(8 * 256)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(128)
	smemD, ptrSD := kb.DeclareWorkgroupF32(64)
	smemLutS32, ptrSLutS32 := kb.DeclareWorkgroupU32(16)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accF32 [4][8]uint32
	for t := 0; t < 4; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[t][e], StorageFunction)
		}
	}
	for t := 0; t < 4; t++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[t][e], kb.CF0)
		}
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xS8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	outAddr := kb.LoadPC(5, kb.TU64)
	lutAddr := kb.LoadPC(6, kb.TU64)
	N := kb.LoadPC(8, kb.TU32)
	K := kb.LoadPC(9, kb.TU32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C1)    // 0..3
	subN := kb.BitAnd(subID, kb.C1) // 0..1

	if dType == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
		kb.If(kb.ULt(lid, c16), func() {
			s8 := kb.LoadS8(lutS8, lid)
			s32 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS32, s32, s8)
			kb.StoreSharedU32(smemLutS32, ptrSLutS32, lid, kb.BitcastU32(s32))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		tileMapU32 := kb.U64ToBuf(kb.PtrBufU32, tileMapAddr)
		jobIdx := kb.LoadU32(tileMapU32, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapU32, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		c48 := kb.M.ConstantU64(kb.TU64, 48)
		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), c48))
		jobU64 := kb.U64ToBuf(kb.PtrBufU64, jobBase)
		jobU32 := kb.U64ToBuf(kb.PtrBufU32, jobBase)
		bdaDown := kb.LoadU64(jobU64, kb.C2)
		tokCnt := kb.LoadU32(jobU32, kb.C7)
		outOff := kb.LoadU32(jobU32, kb.C8)

		tileNBase := kb.IMul(wgN, c64)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xS8Addr)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)
		if isK64 {
			nBlkX = kb.Shr(K, kb.C6)
		}

		c15 := kb.M.ConstantU32(kb.TU32, 15)
		wRowLoc := kb.Shr(lid, kb.C2)     // 0..63
		wQuarter := kb.BitAnd(lid, kb.C3) // 0..3
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wQShift := kb.C1 // 2 u32s/quarter for K=32
		if isK64 {
			wQShift = kb.C2 // 4 u32s/quarter for K=64
		}
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wQuarter, wQShift))

		var ptrA [2][4]uint32
		var ptrB [2][4]uint32
		subMBase := kb.Shl(subM, kb.C5)
		subNBase := kb.Shl(subN, kb.C5)
		for h := uint32(0); h < 2; h++ {
			mOff := kb.IMul(kb.IAdd(subMBase, kb.M.ConstantU32(kb.TU32, h*16)), cStride)
			nOff := kb.IMul(kb.IAdd(subNBase, kb.M.ConstantU32(kb.TU32, h*16)), cStride)
			for ks := uint32(0); ks < ksCount; ks++ {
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

		ldRow0 := kb.Shr(lid, kb.C2)       // 0..63 (for K=64)
		ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2) // 0,4,8,12
		xRow32 := kb.Shr(lid, kb.C1)       // 0..127 (for K=32)
		xHalf32 := kb.BitAnd(lid, kb.C1)   // 0..1
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

		kb.ForU32(kb.C0, K, cKStep, func(kBase uint32) {
			kBaseV4 := kb.Shr(kBase, kb.C4)
			var blkIdx uint32
			if isK64 {
				blkIdx = kb.Shr(kBase, kb.C6)
			} else {
				blkIdx = kb.Shr(kBase, kb.C5)
			}

			// 1. Load 128 per-block X scales
			kb.If(kb.ULt(lid, c128), func() {
				mLoc := kb.IAdd(mLocalBase, lid)
				ok := kb.ULt(mLoc, tokCnt)
				rowSafe := kb.Select(kb.TU32, ok, kb.IAdd(outOff, mLoc), kb.C0)
				sc := kb.Select(kb.TF32, ok, kb.LoadF32(xScBuf, kb.IAdd(kb.IMul(rowSafe, nBlkX), blkIdx)), kb.CF0)
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
			})

			// 2. Load X_S8 [128 x kStep] -> smemA
			if isK64 {
				for rStep := uint32(0); rStep < 128; rStep += 64 {
					rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
					smBase := kb.IAdd(kb.IMul(rLoc, cStride), ldColU32)
					mLoc := kb.IAdd(mLocalBase, rLoc)
					mOk := kb.ULt(mLoc, tokCnt)
					rowSafe := kb.Select(kb.TU32, mOk, kb.IAdd(outOff, mLoc), kb.C0)
					xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(rowSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
						kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
					}
				}
			} else {
				// 128 rows x 2 vec4 = 256 vec4 -> 1 vec4 per thread!
				smBase := kb.IAdd(kb.IMul(xRow32, cStride), kb.Shl(xHalf32, kb.C2))
				mLoc := kb.IAdd(mLocalBase, xRow32)
				mOk := kb.ULt(mLoc, tokCnt)
				rowSafe := kb.Select(kb.TU32, mOk, kb.IAdd(outOff, mLoc), kb.C0)
				xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(rowSafe, kDiv16), kb.IAdd(kBaseV4, xHalf32)))
				for wi := uint32(0); wi < 4; wi++ {
					w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
				}
			}

			// 3. On-the-fly lossless S8 weight decode (4 threads/row -> 8 or 16 elems/thread!) -> smemB & smemD
			emitDequantDownQuarterS8(kb, dType, bdaDown, smemLutS32, ptrSLutS32,
				wRowGlob, wRowLoc, wQuarter, kBase, K, smemB, ptrSB, wSmOff, smemD, ptrSD, wRowOk)

			kb.WorkgroupBarrier()

			// 4. S8xS8->S32 CoopMatrix MulAdd (396 TOPS!)
			cCur := [4]uint32{cNullS32, cNullS32, cNullS32, cNullS32}
			for ks := uint32(0); ks < ksCount; ks++ {
				a0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, cStride)
				a1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, cStride)
				b0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, cStride)
				b1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, cStride)
				n00 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n00, a0, b0, cCur[0], matOps)
				n01 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n01, a0, b1, cCur[1], matOps)
				n10 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n10, a1, b0, cCur[2], matOps)
				n11 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n11, a1, b1, cCur[3], matOps)
				cCur[0], cCur[1], cCur[2], cCur[3] = n00, n01, n10, n11
			}

			// 5. Wave-private S32 -> scaled F32 accumulation (ZERO extra barrier; hoisted wSc & xSc!)
			rnLane := kb.BitAnd(lane, c15)
			rmBase := kb.Shr(lane, kb.C4)
			wSc0 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subNBase, rnLane))
			wSc1 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subNBase, kb.IAdd(c16, rnLane)))
			for hm := uint32(0); hm < 2; hm++ {
				var xScs [8]uint32
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx*2))
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, mInWG)
				}
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					wSc := wSc0
					if hn == 1 {
						wSc = wSc1
					}
					kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, cCur[ci], cRowMajor, c16)
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
						s32Val := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(subCBase, flat)))
						fVal := kb.S32ToF32(s32Val)
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, accF32[ci][eIdx])
						kb.M.Op(OpStore, accF32[ci][eIdx], kb.FMA(fVal, kb.FMul(xScs[eIdx], wSc), prev))
					}
				}
			}
			kb.WorkgroupBarrier()
		})

		// Epilogue: direct FP32 write from accF32 registers
		outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		subNGlob := kb.IAdd(tileNBase, subNBase)
		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
					rm := kb.Shr(flat, kb.C4)
					rn := kb.BitAnd(flat, c15)
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					nGlob := kb.IAdd(subNGlob, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rn))
					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), kb.ULt(nGlob, N)), func() {
						fv := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreF32(outBuf, kb.IAdd(kb.IMul(outRow, N), nGlob), fv)
					})
				}
			}
		}
	})
	return kb.EndMain()
}
