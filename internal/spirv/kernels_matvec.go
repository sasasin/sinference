package spirv

import "github.com/sasasin/sinference/internal/gguf"

// MatVecPushConst is the uniform push-constant block for all 9 quantized Wave32 MatVec kernels.
// Layout (48 bytes):
//   0: WAddr    (u64) - weight matrix BDA (row-major [rows, cols])
//   8: XAddr    (u64) - input FP32 vector BDA [cols]
//  16: YAddr    (u64) - output FP32 vector BDA [rows]
//  24: LutAddr  (u64) - optional LUT BDA (iq2xxs_grid, iq2s_grid, or kvalues_iq4nl)
//  32: Lut2Addr (u64) - optional second LUT BDA (ksigns_iq2xs for IQ2_XXS)
//  40: Rows     (u32)
//  44: Cols     (u32)
//  48: Scale    (f32) - output scale (e.g. 1.0 or MoE expert weight)
//  52: Accum    (u32) - 0: Y[r] = Scale*dot, 1: Y[r] += Scale*dot
type MatVecPushConst struct {
	WAddr    uint64
	XAddr    uint64
	YAddr    uint64
	LutAddr  uint64
	Lut2Addr uint64
	Rows     uint32
	Cols     uint32
	Scale    float32
	Accum    uint32
}

// MatVecShader generates a Wave32 (local_size_x = 128, 4 output rows/WG) quantized matrix-vector shader
// for any of the 9 weight quantization formats used by UD-IQ2_XS (all except IQ4_XS which is CPU embed lookup).
func MatVecShader(typ gguf.TensorType) []uint32 {
	const localX = 128 // 4 Wave32 subgroups = 4 rows per WG
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // lid / 32 -> 0..3
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	rows := kb.LoadPC(5, kb.TU32)
	inBounds := kb.ULt(row, rows)
	kb.If(inBounds, func() {
		wAddr := kb.LoadPC(0, kb.TU64)
		xAddr := kb.LoadPC(1, kb.TU64)
		yAddr := kb.LoadPC(2, kb.TU64)
		lutAddr := kb.LoadPC(3, kb.TU64)
		lut2Addr := kb.LoadPC(4, kb.TU64)
		cols := kb.LoadPC(6, kb.TU32)
		scale := kb.LoadPC(7, kb.TF32)
		accum := kb.LoadPC(8, kb.TU32)

		xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
		row64 := kb.U32ToU64(row)

		var partial uint32

		switch typ {
		case gguf.TypeF32:
			rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U32ToU64(kb.C4))
			wRow := kb.U64ToBuf(kb.PtrBufF32, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			partial = kb.ForU32Accum(lane, cols, kb.C32, kb.CF0, func(i, acc uint32) uint32 {
				return kb.FAdd(acc, kb.FMul(kb.LoadF32(wRow, i), kb.LoadF32(xBuf, i)))
			})

		case gguf.TypeBF16:
			rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U32ToU64(kb.C2))
			wRow := kb.U64ToBuf(kb.PtrBufU16, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			partial = kb.ForU32Accum(lane, cols, kb.C32, kb.CF0, func(i, acc uint32) uint32 {
				wv := kb.UnpackBF16Low(kb.LoadU16AsU32(wRow, i))
				return kb.FAdd(acc, kb.FMul(wv, kb.LoadF32(xBuf, i)))
			})

		case gguf.TypeQ8_0:
			// 32 elems / 34 bytes per block
			c34 := kb.M.ConstantU32(kb.TU32, 34)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			wRowS8 := kb.U64ToBuf(kb.PtrBufS8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c34)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C32, kb.C1, kb.CF0, func(j, s uint32) uint32 {
					qv := kb.LoadS8AsF32(wRowS8, kb.IAdd(qsOff, j))
					xv := kb.LoadF32(xBuf, kb.IAdd(xBase, j))
					return kb.FAdd(s, kb.FMul(qv, xv))
				})
				return kb.FAdd(acc, kb.FMul(d, bs))
			})

		case gguf.TypeQ5_0:
			// 32 elems / 22 bytes: fp16 d (2B) + u32 qh (4B) + u8 qs[16]
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c22)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				qh := kb.LoadUnalignedU32(wRowU8, kb.IAdd(bOff, kb.C2))
				qsOff := kb.IAdd(bOff, kb.C6)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s uint32) uint32 {
					qb := kb.LoadU8AsU32(wRowU8, kb.IAdd(qsOff, j))
					xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, j), kb.C1), kb.C4)
					xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(j, kb.C16)), kb.C1), kb.C4)
					q0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					s = kb.FAdd(s, kb.FMul(q0, kb.LoadF32(xBuf, kb.IAdd(xBase, j))))
					s = kb.FAdd(s, kb.FMul(q1, kb.LoadF32(xBuf, kb.IAdd(xBase, kb.IAdd(j, kb.C16)))))
					return s
				})
				return kb.FAdd(acc, kb.FMul(d, bs))
			})

		case gguf.TypeIQ4_NL:
			// 32 elems / 18 bytes: fp16 d (2B) + u8 qs[16], split-half nibbles + kvalues_iq4nl LUT (16 int8s)
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s uint32) uint32 {
					qb := kb.LoadU8AsU32(wRowU8, kb.IAdd(qsOff, j))
					v0 := kb.LoadS8AsF32(lutS8, kb.BitAnd(qb, c0F))
					v1 := kb.LoadS8AsF32(lutS8, kb.Shr(qb, kb.C4))
					s = kb.FAdd(s, kb.FMul(v0, kb.LoadF32(xBuf, kb.IAdd(xBase, j))))
					s = kb.FAdd(s, kb.FMul(v1, kb.LoadF32(xBuf, kb.IAdd(xBase, kb.IAdd(j, kb.C16)))))
					return s
				})
				return kb.FAdd(acc, kb.FMul(d, bs))
			})

		case gguf.TypeQ2_0:
			// 64 elems / 18 bytes: fp16 d (2B) + u8 qs[16], 4 elems/byte LSB-first {0,1,2,3}->{-1,0,+1,+2}
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C6)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s uint32) uint32 {
					qb := kb.LoadU8AsU32(wRowU8, kb.IAdd(qsOff, j))
					xj := kb.IAdd(xBase, kb.Shl(j, kb.C2))
					q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
					q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
					q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
					q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
					s = kb.FAdd(s, kb.FMul(q0, kb.LoadF32(xBuf, xj)))
					s = kb.FAdd(s, kb.FMul(q1, kb.LoadF32(xBuf, kb.IAdd(xj, kb.C1))))
					s = kb.FAdd(s, kb.FMul(q2, kb.LoadF32(xBuf, kb.IAdd(xj, kb.C2))))
					s = kb.FAdd(s, kb.FMul(q3, kb.LoadF32(xBuf, kb.IAdd(xj, kb.C3))))
					return s
				})
				return kb.FAdd(acc, kb.FMul(d, bs))
			})

		case gguf.TypeQ6_K:
			// 256 elems / 210 bytes: ql[128] + qh[64] + int8 scales[16] + fp16 d (at +208)
			// Parallelize at 32-lane granularity: each lane handles (l = lane, half = 0..1) across blocks!
			c210 := kb.M.ConstantU32(kb.TU32, 210)
			c208 := kb.M.ConstantU32(kb.TU32, 208)
			c192 := kb.M.ConstantU32(kb.TU32, 192)
			c128 := kb.M.ConstantU32(kb.TU32, 128)
			c96 := kb.M.ConstantU32(kb.TU32, 96)
			c64 := kb.M.ConstantU32(kb.TU32, 64)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf32 := kb.M.ConstantF32(kb.TF32, 32.0)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c210))
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			wRowS8 := kb.U64ToBuf(kb.PtrBufS8, rowBase)
			is := kb.Shr(lane, kb.C4) // lane / 16 -> 0 or 1
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c210)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, kb.IAdd(bOff, c208)))
				xBlk := kb.Shl(b, kb.C8)
				var blkSum uint32 = kb.CF0
				for half := uint32(0); half < 2; half++ {
					qlOff := kb.IAdd(bOff, kb.M.ConstantU32(kb.TU32, half*64))
					qhOff := kb.IAdd(kb.IAdd(bOff, c128), kb.M.ConstantU32(kb.TU32, half*32))
					scOff := kb.IAdd(kb.IAdd(bOff, c192), kb.M.ConstantU32(kb.TU32, half*8))
					xH := kb.IAdd(xBlk, kb.M.ConstantU32(kb.TU32, half*128))

					ql0 := kb.LoadU8AsU32(wRowU8, kb.IAdd(qlOff, lane))
					ql32 := kb.LoadU8AsU32(wRowU8, kb.IAdd(qlOff, kb.IAdd(lane, kb.C32)))
					qhB := kb.LoadU8AsU32(wRowU8, kb.IAdd(qhOff, lane))

					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4))), cf32)
					q2 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql32, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4))), cf32)
					q3 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4))), cf32)
					q4 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql32, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4))), cf32)

					sc0 := kb.LoadS8AsF32(wRowS8, kb.IAdd(scOff, is))
					sc2 := kb.LoadS8AsF32(wRowS8, kb.IAdd(scOff, kb.IAdd(is, kb.C2)))
					sc4 := kb.LoadS8AsF32(wRowS8, kb.IAdd(scOff, kb.IAdd(is, kb.C4)))
					sc6 := kb.LoadS8AsF32(wRowS8, kb.IAdd(scOff, kb.IAdd(is, kb.C6)))

					blkSum = kb.FAdd(blkSum, kb.FMul(kb.FMul(sc0, q1), kb.LoadF32(xBuf, kb.IAdd(xH, lane))))
					blkSum = kb.FAdd(blkSum, kb.FMul(kb.FMul(sc2, q2), kb.LoadF32(xBuf, kb.IAdd(xH, kb.IAdd(lane, kb.C32)))))
					blkSum = kb.FAdd(blkSum, kb.FMul(kb.FMul(sc4, q3), kb.LoadF32(xBuf, kb.IAdd(xH, kb.IAdd(lane, c64)))))
					blkSum = kb.FAdd(blkSum, kb.FMul(kb.FMul(sc6, q4), kb.LoadF32(xBuf, kb.IAdd(xH, kb.IAdd(lane, c96)))))
				}
				return kb.FAdd(acc, kb.FMul(d, blkSum))
			})

		case gguf.TypeIQ2_XXS:
			// 256 elems / 66 bytes: fp16 d (2B) + 8 subblocks * 8 bytes (4 grid indices + 4-byte aux1).
			// Map 32 lanes directly to (ib32 = lane >> 2 [0..7], l = lane & 3 [0..3]) -> each lane does 8 elements per block!
			c66 := kb.M.ConstantU32(kb.TU32, 66)
			c28 := kb.M.ConstantU32(kb.TU32, 28)
			c127 := kb.M.ConstantU32(kb.TU32, 127)
			cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c66))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			gridBuf := kb.U64ToBuf(kb.PtrBufU64, lutAddr)
			signsBuf := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)
			ib32 := kb.Shr(lane, kb.C2)
			l := kb.BitAnd(lane, kb.C3)
			l7 := kb.IMul(l, kb.C7)
			subOffConst := kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)) // 2 + ib32*8
			xLaneOff := kb.Shl(lane, kb.C3)                    // lane * 8
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c66)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				subOff := kb.IAdd(bOff, subOffConst)
				gIdx := kb.LoadU8AsU32(wRowU8, kb.IAdd(subOff, l))
				aux1 := kb.LoadUnalignedU32(wRowU8, kb.IAdd(subOff, kb.C4))
				db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, c28)))), kb.CFQuarter)
				grid64 := kb.LoadU64(gridBuf, gIdx)
				sgnIdx := kb.BitAnd(kb.Shr(aux1, l7), c127)
				sgn := kb.LoadU8AsU32(signsBuf, sgnIdx)
				xBase := kb.IAdd(kb.Shl(b, kb.C8), xLaneOff)
				s8 := kb.CF0
				for j := uint32(0); j < 8; j++ {
					cj := kb.M.ConstantU32(kb.TU32, j)
					c8j := kb.U32ToU64(kb.M.ConstantU32(kb.TU32, j*8))
					magU32 := kb.BitAnd(kb.U64ToU32(kb.ShrU64(grid64, c8j)), cFF)
					magF := kb.U32ToF32(magU32)
					bit := kb.INe(kb.BitAnd(sgn, kb.M.ConstantU32(kb.TU32, 1<<j)), kb.C0)
					signedMag := kb.Select(kb.TF32, bit, kb.FNeg(magF), magF)
					s8 = kb.FAdd(s8, kb.FMul(signedMag, kb.LoadF32(xBuf, kb.IAdd(xBase, cj))))
				}
				return kb.FAdd(acc, kb.FMul(db, s8))
			})

		case gguf.TypeIQ2_S:
			// 256 elems / 82 bytes: fp16 d (2B) + qs[32] (+2) + signs[32] (+34) + qh[8] (+66) + scales[8] (+74)
			// 32 lanes map directly to (ib32 = lane >> 2, l = lane & 3), 8 elems per lane per block!
			c82 := kb.M.ConstantU32(kb.TU32, 82)
			c34 := kb.M.ConstantU32(kb.TU32, 34)
			c66 := kb.M.ConstantU32(kb.TU32, 66)
			c74 := kb.M.ConstantU32(kb.TU32, 74)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			c300 := kb.M.ConstantU32(kb.TU32, 0x300)
			cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c82))
			wRowU8 := kb.U64ToBuf(kb.PtrBufU8, kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes)))
			gridBuf := kb.U64ToBuf(kb.PtrBufU64, lutAddr)
			ib32 := kb.Shr(lane, kb.C2)
			l := kb.BitAnd(lane, kb.C3)
			qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1)) // 8 - 2*l
			isHiHalf := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
			xLaneOff := kb.Shl(lane, kb.C3)
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc uint32) uint32 {
				bOff := kb.IMul(b, c82)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wRowU8, bOff))
				qsB := kb.LoadU8AsU32(wRowU8, kb.IAdd(bOff, kb.IAdd(kb.C2, lane)))
				sgn := kb.LoadU8AsU32(wRowU8, kb.IAdd(bOff, kb.IAdd(c34, lane)))
				qhB := kb.LoadU8AsU32(wRowU8, kb.IAdd(bOff, kb.IAdd(c66, ib32)))
				scB := kb.LoadU8AsU32(wRowU8, kb.IAdd(bOff, kb.IAdd(c74, ib32)))
				scNib := kb.Select(kb.TU32, isHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, c0F))
				dl := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
				gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), c300))
				grid64 := kb.LoadU64(gridBuf, gIdx)
				xBase := kb.IAdd(kb.Shl(b, kb.C8), xLaneOff)
				s8 := kb.CF0
				for j := uint32(0); j < 8; j++ {
					cj := kb.M.ConstantU32(kb.TU32, j)
					c8j := kb.U32ToU64(kb.M.ConstantU32(kb.TU32, j*8))
					magU32 := kb.BitAnd(kb.U64ToU32(kb.ShrU64(grid64, c8j)), cFF)
					magF := kb.U32ToF32(magU32)
					bit := kb.INe(kb.BitAnd(sgn, kb.M.ConstantU32(kb.TU32, 1<<j)), kb.C0)
					signedMag := kb.Select(kb.TF32, bit, kb.FNeg(magF), magF)
					s8 = kb.FAdd(s8, kb.FMul(signedMag, kb.LoadF32(xBuf, kb.IAdd(xBase, cj))))
				}
				return kb.FAdd(acc, kb.FMul(dl, s8))
			})
		}

		// Wave32 hardware subgroup reduction
		sum := kb.SubgroupFAdd(partial)
		isLane0 := kb.IEq(lane, kb.C0)
		kb.If(isLane0, func() {
			scaled := kb.FMul(sum, scale)
			doAccum := kb.INe(accum, kb.C0)
			kb.If(doAccum, func() {
				prev := kb.LoadF32(yBuf, row)
				kb.StoreF32(yBuf, row, kb.FAdd(prev, scaled))
			})
			noAccum := kb.IEq(accum, kb.C0)
			kb.If(noAccum, func() {
				kb.StoreF32(yBuf, row, scaled)
			})
		})
	})

	return kb.EndMain()
}
