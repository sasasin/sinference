package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MatVecPushConst is the 56-byte kernarg block for Wave32 quantized MatVec kernels.
type MatVecPushConst struct {
	WAddr    uint64  // off 0
	XAddr    uint64  // off 8
	YAddr    uint64  // off 16
	LutAddr  uint64  // off 24
	Lut2Addr uint64  // off 32
	Rows     uint32  // off 40
	Cols     uint32  // off 44
	Scale    float32 // off 48
	Accum    uint32  // off 52
}

var (
	matVecArgTypes = []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32}
	matVecArgOffs  = []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
)

// MatVecSpec generates a Wave32 (localX=128, 4 output rows/WG) quantized matrix-vector kernel
// for F32, BF16, Q8_0, Q5_0, IQ4_NL, Q2_0, Q6_K, IQ2_XXS, IQ2_S.
func MatVecSpec(typ gguf.TensorType) rdna4.KernelSpec {
	const localX = 128
	kb := NewKB(fmt.Sprintf("MatVec_%d", typ), localX, matVecArgTypes, matVecArgOffs)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		lutAddr := kb.ArgU64(3)
		lut2Addr := kb.ArgU64(4)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		row64 := kb.U32ToU64(row)
		var partial ir.Val

		switch typ {
		case gguf.TypeF32:
			rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U64(4))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, cols, kb.C32, kb.CF0, func(i, acc ir.Val) ir.Val {
				return kb.FMA(kb.LoadF32(wRow, i), kb.LoadF32(xAddr, i), acc)
			})

		case gguf.TypeBF16:
			rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U64(2))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, cols, kb.C32, kb.CF0, func(i, acc ir.Val) ir.Val {
				wv := kb.UnpackBF16Low(kb.LoadU16(wRow, i))
				return kb.FMA(wv, kb.LoadF32(xAddr, i), acc)
			})

		case gguf.TypeQ8_0:
			c34 := kb.U32(34)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(34))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c34)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C32, kb.C1, kb.CF0, func(j, s ir.Val) ir.Val {
					qv := kb.LoadS8AsF32(wRow, kb.IAdd(qsOff, j))
					xv := kb.LoadF32(xAddr, kb.IAdd(xBase, j))
					return kb.FMA(qv, xv, s)
				})
				return kb.FMA(d, bs, acc)
			})

		case gguf.TypeQ5_0:
			c22 := kb.U32(22)
			c0F := kb.U32(0x0F)
			cf16 := kb.F32(16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(22))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c22)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				qh := kb.LoadUnalignedU32(wRow, kb.IAdd(bOff, kb.C2))
				qsOff := kb.IAdd(bOff, kb.C6)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s ir.Val) ir.Val {
					qb := kb.LoadU8(wRow, kb.IAdd(qsOff, j))
					xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, j), kb.C1), kb.C4)
					xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(j, kb.C16)), kb.C1), kb.C4)
					q0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					s = kb.FMA(q0, kb.LoadF32(xAddr, kb.IAdd(xBase, j)), s)
					s = kb.FMA(q1, kb.LoadF32(xAddr, kb.IAdd(xBase, kb.IAdd(j, kb.C16))), s)
					return s
				})
				return kb.FMA(d, bs, acc)
			})

		case gguf.TypeIQ4_NL:
			c18 := kb.U32(18)
			c0F := kb.U32(0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(18))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C5)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s ir.Val) ir.Val {
					qb := kb.LoadU8(wRow, kb.IAdd(qsOff, j))
					v0 := kb.LoadS8AsF32(lutAddr, kb.BitAnd(qb, c0F))
					v1 := kb.LoadS8AsF32(lutAddr, kb.Shr(qb, kb.C4))
					s = kb.FMA(v0, kb.LoadF32(xAddr, kb.IAdd(xBase, j)), s)
					s = kb.FMA(v1, kb.LoadF32(xAddr, kb.IAdd(xBase, kb.IAdd(j, kb.C16))), s)
					return s
				})
				return kb.FMA(d, bs, acc)
			})

		case gguf.TypeQ2_0:
			c18 := kb.U32(18)
			nb := kb.Shr(cols, kb.C6)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(18))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			partial = kb.ForU32Accum(lane, nb, kb.C32, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c18)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				qsOff := kb.IAdd(bOff, kb.C2)
				xBase := kb.Shl(b, kb.C6)
				bs := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, kb.CF0, func(j, s ir.Val) ir.Val {
					qb := kb.LoadU8(wRow, kb.IAdd(qsOff, j))
					xj := kb.IAdd(xBase, kb.Shl(j, kb.C2))
					q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
					q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
					q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
					q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
					s = kb.FMA(q0, kb.LoadF32(xAddr, xj), s)
					s = kb.FMA(q1, kb.LoadF32(xAddr, kb.IAdd(xj, kb.C1)), s)
					s = kb.FMA(q2, kb.LoadF32(xAddr, kb.IAdd(xj, kb.C2)), s)
					s = kb.FMA(q3, kb.LoadF32(xAddr, kb.IAdd(xj, kb.C3)), s)
					return s
				})
				return kb.FMA(d, bs, acc)
			})

		case gguf.TypeQ6_K:
			c210 := kb.U32(210)
			c208 := kb.U32(208)
			c192 := kb.U32(192)
			c128 := kb.U32(128)
			c96 := kb.U32(96)
			c64 := kb.U32(64)
			c0F := kb.U32(0x0F)
			cf32 := kb.F32(32.0)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(210))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			is := kb.Shr(lane, kb.C4)
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c210)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, kb.IAdd(bOff, c208)))
				xBlk := kb.Shl(b, kb.C8)
				blkSum := kb.CF0
				for half := uint32(0); half < 2; half++ {
					qlOff := kb.IAdd(bOff, kb.U32(half*64))
					qhOff := kb.IAdd(kb.IAdd(bOff, c128), kb.U32(half*32))
					scOff := kb.IAdd(kb.IAdd(bOff, c192), kb.U32(half*8))
					xH := kb.IAdd(xBlk, kb.U32(half*128))

					ql0 := kb.LoadU8(wRow, kb.IAdd(qlOff, lane))
					ql32 := kb.LoadU8(wRow, kb.IAdd(qlOff, kb.IAdd(lane, kb.C32)))
					qhB := kb.LoadU8(wRow, kb.IAdd(qhOff, lane))

					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4))), cf32)
					q2 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql32, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4))), cf32)
					q3 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4))), cf32)
					q4 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql32, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4))), cf32)

					sc0 := kb.LoadS8AsF32(wRow, kb.IAdd(scOff, is))
					sc2 := kb.LoadS8AsF32(wRow, kb.IAdd(scOff, kb.IAdd(is, kb.C2)))
					sc4 := kb.LoadS8AsF32(wRow, kb.IAdd(scOff, kb.IAdd(is, kb.C4)))
					sc6 := kb.LoadS8AsF32(wRow, kb.IAdd(scOff, kb.IAdd(is, kb.C6)))

					blkSum = kb.FMA(kb.FMul(sc0, q1), kb.LoadF32(xAddr, kb.IAdd(xH, lane)), blkSum)
					blkSum = kb.FMA(kb.FMul(sc2, q2), kb.LoadF32(xAddr, kb.IAdd(xH, kb.IAdd(lane, kb.C32))), blkSum)
					blkSum = kb.FMA(kb.FMul(sc4, q3), kb.LoadF32(xAddr, kb.IAdd(xH, kb.IAdd(lane, c64))), blkSum)
					blkSum = kb.FMA(kb.FMul(sc6, q4), kb.LoadF32(xAddr, kb.IAdd(xH, kb.IAdd(lane, c96))), blkSum)
				}
				return kb.FMA(d, blkSum, acc)
			})

		case gguf.TypeIQ2_XXS:
			c66 := kb.U32(66)
			c28 := kb.U32(28)
			c127 := kb.U32(127)
			cFF := kb.U32(0xFF)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(66))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			ib32 := kb.Shr(lane, kb.C2)
			l := kb.BitAnd(lane, kb.C3)
			l7 := kb.IMul(l, kb.C7)
			subOffConst := kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3))
			xLaneOff := kb.Shl(lane, kb.C3)
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c66)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				subOff := kb.IAdd(bOff, subOffConst)
				gIdx := kb.LoadU8(wRow, kb.IAdd(subOff, l))
				aux1 := kb.LoadUnalignedU32(wRow, kb.IAdd(subOff, kb.C4))
				db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, c28)))), kb.CFQuarter)
				grid64 := kb.LoadU64(lutAddr, gIdx)
				sgnIdx := kb.BitAnd(kb.Shr(aux1, l7), c127)
				sgn := kb.LoadU8(lut2Addr, sgnIdx)
				xBase := kb.IAdd(kb.Shl(b, kb.C8), xLaneOff)
				s8 := kb.CF0
				for j := uint32(0); j < 8; j++ {
					magU32 := kb.BitAnd(kb.U64ToU32(kb.ShrU64(grid64, kb.U64(uint64(j*8)))), cFF)
					magF := kb.U32ToF32(magU32)
					bit := kb.INe(kb.BitAnd(sgn, kb.U32(1<<j)), kb.C0)
					signedMag := kb.Select(bit, kb.FNeg(magF), magF)
					s8 = kb.FMA(signedMag, kb.LoadF32(xAddr, kb.IAdd(xBase, kb.U32(j))), s8)
				}
				return kb.FMA(db, s8, acc)
			})

		case gguf.TypeIQ2_S:
			c82 := kb.U32(82)
			c34 := kb.U32(34)
			c66 := kb.U32(66)
			c74 := kb.U32(74)
			c0F := kb.U32(0x0F)
			c300 := kb.U32(0x300)
			cFF := kb.U32(0xFF)
			nb := kb.Shr(cols, kb.C8)
			rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(82))
			wRow := kb.IAddU64(wAddr, kb.IMulU64(row64, rowBytes))
			ib32 := kb.Shr(lane, kb.C2)
			l := kb.BitAnd(lane, kb.C3)
			qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
			isHiHalf := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
			xLaneOff := kb.Shl(lane, kb.C3)
			partial = kb.ForU32Accum(kb.C0, nb, kb.C1, kb.CF0, func(b, acc ir.Val) ir.Val {
				bOff := kb.IMul(b, c82)
				d := kb.UnpackFP16Low(kb.LoadUnalignedU16(wRow, bOff))
				qsB := kb.LoadU8(wRow, kb.IAdd(bOff, kb.IAdd(kb.C2, lane)))
				sgn := kb.LoadU8(wRow, kb.IAdd(bOff, kb.IAdd(c34, lane)))
				qhB := kb.LoadU8(wRow, kb.IAdd(bOff, kb.IAdd(c66, ib32)))
				scB := kb.LoadU8(wRow, kb.IAdd(bOff, kb.IAdd(c74, ib32)))
				scNib := kb.Select(isHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, c0F))
				dl := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
				gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), c300))
				grid64 := kb.LoadU64(lutAddr, gIdx)
				xBase := kb.IAdd(kb.Shl(b, kb.C8), xLaneOff)
				s8 := kb.CF0
				for j := uint32(0); j < 8; j++ {
					magU32 := kb.BitAnd(kb.U64ToU32(kb.ShrU64(grid64, kb.U64(uint64(j*8)))), cFF)
					magF := kb.U32ToF32(magU32)
					bit := kb.INe(kb.BitAnd(sgn, kb.U32(1<<j)), kb.C0)
					signedMag := kb.Select(bit, kb.FNeg(magF), magF)
					s8 = kb.FMA(signedMag, kb.LoadF32(xAddr, kb.IAdd(xBase, kb.U32(j))), s8)
				}
				return kb.FMA(dl, s8, acc)
			})

		default:
			panic(fmt.Sprintf("isa.MatVecSpec: unsupported TensorType %d", typ))
		}

		sum := kb.SubgroupFAdd(partial)
		kb.If(kb.IEq(lane, kb.C0), func() {
			scaled := kb.FMul(sum, scale)
			kb.IfElse(kb.INe(accum, kb.C0), func() {
				kb.StoreF32(yAddr, row, kb.FAdd(kb.LoadF32(yAddr, row), scaled))
			}, func() {
				kb.StoreF32(yAddr, row, scaled)
			})
		})
	})

	return kb.Build()
}

// MatVecF32_BatchSpec computes Y[t, row] = scale * (W_f32[row] . X[t]) for batchT tokens simultaneously
// using 128-bit vec4 loads for both W and X. Grid = (ceil(Rows/4), 1, 1), localX = 128.
func MatVecF32_BatchSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MatVecF32_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U64(4))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		colsV4 := kb.Shr(cols, kb.C2)

		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(lane, colsV4, kb.C32, initAccs, func(v4Idx ir.Val, accs []ir.Val) []ir.Val {
			wv := kb.LoadVec4F32(rowBase, v4Idx)
			f0, f1, f2, f3 := kb.Extract(wv, 0), kb.Extract(wv, 1), kb.Extract(wv, 2), kb.Extract(wv, 3)
			out := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx)
				a := kb.FMA(f0, kb.Extract(xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(xv, 1), a)
				a = kb.FMA(f2, kb.Extract(xv, 2), a)
				out[t] = kb.FMA(f3, kb.Extract(xv, 3), a)
			}
			return out
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
				}
				scaled := kb.FMul(sum, scale)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
				}, func() {
					kb.StoreF32(yAddr, yIdx, scaled)
				})
			})
		}
	})
	return kb.Build()
}

// MatVecBF16_BatchSpec computes Y[t, row] = scale * (W_bf16[row] . X[t]) for batchT tokens simultaneously.
// Grid = (ceil(Rows/4), 1, 1), localX = 128.
func MatVecBF16_BatchSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MatVecBF16_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U64(2))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		colsV4 := kb.Shr(cols, kb.C2)

		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(lane, colsV4, kb.C32, initAccs, func(v4Idx ir.Val, accs []ir.Val) []ir.Val {
			wIdx := kb.Shl(v4Idx, kb.C1)
			w01 := kb.LoadU32(rowBase, wIdx)
			w23 := kb.LoadU32(rowBase, kb.IAdd(wIdx, kb.C1))
			f0 := kb.UnpackBF16Low(w01)
			f1 := kb.UnpackBF16High(w01)
			f2 := kb.UnpackBF16Low(w23)
			f3 := kb.UnpackBF16High(w23)

			out := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx)
				a := kb.FMA(f0, kb.Extract(xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(xv, 1), a)
				a = kb.FMA(f2, kb.Extract(xv, 2), a)
				out[t] = kb.FMA(f3, kb.Extract(xv, 3), a)
			}
			return out
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
				}
				scaled := kb.FMul(sum, scale)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
				}, func() {
					kb.StoreF32(yAddr, yIdx, scaled)
				})
			})
		}
	})
	return kb.Build()
}

// MatVecBF16_SmallRowsBatchSpec uses 1 WG (256 threads = 8 Wave32s) per output row for small-row BF16 matrices.
// Grid = (Rows, 1, 1), localX = 256.
func MatVecBF16_SmallRowsBatchSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 256
	kb := NewKB(fmt.Sprintf("MatVecBF16Small_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)
	smem := kb.DeclareSharedF32(uint32(8 * batchT))

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U64(2))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		colsV4 := kb.Shr(cols, kb.C2)
		c256 := kb.U32(256)

		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(lid, colsV4, c256, initAccs, func(v4Idx ir.Val, accs []ir.Val) []ir.Val {
			wIdx := kb.Shl(v4Idx, kb.C1)
			w01 := kb.LoadU32(rowBase, wIdx)
			w23 := kb.LoadU32(rowBase, kb.IAdd(wIdx, kb.C1))
			f0 := kb.UnpackBF16Low(w01)
			f1 := kb.UnpackBF16High(w01)
			f2 := kb.UnpackBF16Low(w23)
			f3 := kb.UnpackBF16High(w23)

			out := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx)
				a := kb.FMA(f0, kb.Extract(xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(xv, 1), a)
				a = kb.FMA(f2, kb.Extract(xv, 2), a)
				out[t] = kb.FMA(f3, kb.Extract(xv, 3), a)
			}
			return out
		})

		for t := 0; t < batchT; t++ {
			subS := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smem, kb.IAdd(kb.U32(uint32(t*8)), subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				base := uint32(t * 8)
				tot := kb.LoadShared(smem, kb.U32(base))
				for s := uint32(1); s < 8; s++ {
					tot = kb.FAdd(tot, kb.LoadShared(smem, kb.U32(base+s)))
				}
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
				}
				scaled := kb.FMul(tot, scale)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
				}, func() {
					kb.StoreF32(yAddr, yIdx, scaled)
				})
			}
		})
	})
	return kb.Build()
}

// MatVecQ8_0_SoA_BatchV2Spec computes Y[t, row] = scale * (W_q8_soa[row] . X[t]) for batchT in 1..8
// with 8-block (256-float) cooperative LDS X-tiling and 2 rows/wave (8 rows/WG).
// Grid = (ceil(Rows/8), 1, 1), localX = 128.
func MatVecQ8_0_SoA_BatchV2Spec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	if batchT > 8 {
		batchT = 8
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MatVecQ8SoAV2_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)
	smemXV4 := kb.DeclareSharedVec4F32(uint32(batchT * 64))

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(5)
	cols := kb.ArgU32(6)
	scale := kb.ArgF32(7)
	accum := kb.ArgU32(8)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c24 := kb.U32(24)
	c63 := kb.U32(63)
	c128 := kb.U32(128)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

	row0 := kb.IAdd(kb.Shl(wgX, kb.C3), kb.Shl(subID, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	rOk0 := kb.ULt(row0, rows)
	rOk1 := kb.ULt(row1, rows)
	rSafe0 := kb.Select(rOk0, row0, kb.C0)
	rSafe1 := kb.Select(rOk1, row1, kb.C0)
	rb0 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe0), rowBytes))
	rb1 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe1), rowBytes))
	qsBase0 := kb.IAddU64(rb0, scaleBytes)
	qsBase1 := kb.IAddU64(rb1, scaleBytes)

	bLane := kb.Shr(lane, kb.C3)
	tileV4Total := kb.U32(uint32(batchT * 64))

	initAccs := make([]ir.Val, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}

	partials := kb.ForU32AccumN(kb.C0, nb, kb.C8, initAccs, func(b0 ir.Val, accs []ir.Val) []ir.Val {
		ba := kb.IAdd(b0, bLane)
		bb := kb.IAdd(ba, kb.C4)
		baOk := kb.ULt(ba, nb)
		bbOk := kb.ULt(bb, nb)
		baSafe := kb.Select(baOk, ba, kb.C0)
		bbSafe := kb.Select(bbOk, bb, kb.C0)
		qBase := kb.Shl(b0, kb.C3)
		qaIdx := kb.IAdd(qBase, lane)
		qbIdx := kb.IAdd(qaIdx, kb.C32)
		qaSafe := kb.Select(baOk, qaIdx, kb.C0)
		qbSafe := kb.Select(bbOk, qbIdx, kb.C0)

		kb.ForU32(lid, tileV4Total, c128, func(idx ir.Val) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gj := kb.IAdd(qBase, j)
			kb.If(kb.ULt(gj, colsV4), func() {
				kb.StoreShared(smemXV4, idx, kb.LoadVec4F32(xAddr, kb.IAdd(kb.IMul(t, colsV4), gj)))
			})
		})

		d0a := kb.Select(kb.LogAnd(rOk0, baOk), kb.UnpackFP16Low(kb.LoadU16(rb0, baSafe)), kb.CF0)
		q0a := kb.LoadU32NT(qsBase0, qaSafe)
		d1a := kb.Select(kb.LogAnd(rOk1, baOk), kb.UnpackFP16Low(kb.LoadU16(rb1, baSafe)), kb.CF0)
		q1a := kb.LoadU32NT(qsBase1, qaSafe)
		d0b := kb.Select(kb.LogAnd(rOk0, bbOk), kb.UnpackFP16Low(kb.LoadU16(rb0, bbSafe)), kb.CF0)
		q0b := kb.LoadU32NT(qsBase0, qbSafe)
		d1b := kb.Select(kb.LogAnd(rOk1, bbOk), kb.UnpackFP16Low(kb.LoadU16(rb1, bbSafe)), kb.CF0)
		q1b := kb.LoadU32NT(qsBase1, qbSafe)

		kb.WorkgroupBarrier()

		r0a0, r0a1, r0a2, r0a3 := kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0a, c24, kb.C8))
		r1a0, r1a1, r1a2, r1a3 := kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1a, c24, kb.C8))
		r0b0, r0b1, r0b2, r0b3 := kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q0b, c24, kb.C8))
		r1b0, r1b1, r1b2, r1b3 := kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C0, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C8, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, kb.C16, kb.C8)), kb.S32ToF32(kb.BitFieldSExtract(q1b, c24, kb.C8))

		outAccs := make([]ir.Val, 2*batchT)
		for t := 0; t < batchT; t++ {
			tOff := kb.U32(uint32(t * 64))
			xva := kb.LoadShared(smemXV4, kb.IAdd(tOff, lane))
			xvb := kb.LoadShared(smemXV4, kb.IAdd(tOff, kb.IAdd(lane, kb.C32)))

			xa0, xa1, xa2, xa3 := kb.Extract(xva, 0), kb.Extract(xva, 1), kb.Extract(xva, 2), kb.Extract(xva, 3)
			xb0, xb1, xb2, xb3 := kb.Extract(xvb, 0), kb.Extract(xvb, 1), kb.Extract(xvb, 2), kb.Extract(xvb, 3)

			s0a := kb.FMA(r0a3, xa3, kb.FMA(r0a2, xa2, kb.FMA(r0a1, xa1, kb.FMul(r0a0, xa0))))
			s0b := kb.FMA(r0b3, xb3, kb.FMA(r0b2, xb2, kb.FMA(r0b1, xb1, kb.FMul(r0b0, xb0))))
			outAccs[t] = kb.FMA(d0b, s0b, kb.FMA(d0a, s0a, accs[t]))

			s1a := kb.FMA(r1a3, xa3, kb.FMA(r1a2, xa2, kb.FMA(r1a1, xa1, kb.FMul(r1a0, xa0))))
			s1b := kb.FMA(r1b3, xb3, kb.FMA(r1b2, xb2, kb.FMA(r1b1, xb1, kb.FMul(r1b0, xb0))))
			outAccs[batchT+t] = kb.FMA(d1b, s1b, kb.FMA(d1a, s1a, accs[batchT+t]))
		}
		kb.WorkgroupBarrier()
		return outAccs
	})

	for r := 0; r < 2; r++ {
		rRow, rOk := row0, rOk0
		if r == 1 {
			rRow, rOk = row1, rOk1
		}
		kb.If(rOk, func() {
			for t := 0; t < batchT; t++ {
				sum := kb.SubgroupFAdd(partials[r*batchT+t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					yIdx := rRow
					if t > 0 {
						yIdx = kb.IAdd(rRow, kb.IMul(kb.U32(uint32(t)), rows))
					}
					scaled := kb.FMul(sum, scale)
					kb.IfElse(kb.INe(accum, kb.C0), func() {
						kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
					}, func() {
						kb.StoreF32(yAddr, yIdx, scaled)
					})
				})
			}
		})
	}
	return kb.Build()
}

// MatVecQ8_0_SoA_SmallRowsBatchSpec uses 1 WG (256 threads = 8 Wave32s) per output row for small-row Q8_0 SoA matrices.
// Grid = (Rows, 1, 1), localX = 256.
func MatVecQ8_0_SoA_SmallRowsBatchSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 256
	kb := NewKB(fmt.Sprintf("MatVecQ8SoASmall_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)
	smem := kb.DeclareSharedF32(uint32(8 * batchT))

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		c24 := kb.U32(24)
		nb := kb.Shr(cols, kb.C5)
		colsV4 := kb.Shr(cols, kb.C2)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(34))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
		qsBase := kb.IAddU64(rowBase, scaleBytes)

		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		bInit := kb.Shr(lid, kb.C3)
		wInBlk := kb.BitAnd(lid, kb.C7)

		partials := kb.ForU32AccumN(bInit, nb, kb.C32, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
			d := kb.UnpackFP16Low(kb.LoadU16(rowBase, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			qWord := kb.LoadU32(qsBase, idx)
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

			out := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx)
				bs := kb.FMul(q0, kb.Extract(xv, 0))
				bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
				out[t] = kb.FMA(d, bs, accs[t])
			}
			return out
		})

		for t := 0; t < batchT; t++ {
			subS := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smem, kb.IAdd(kb.U32(uint32(t*8)), subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				base := uint32(t * 8)
				tot := kb.LoadShared(smem, kb.U32(base))
				for s := uint32(1); s < 8; s++ {
					tot = kb.FAdd(tot, kb.LoadShared(smem, kb.U32(base+s)))
				}
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
				}
				scaled := kb.FMul(tot, scale)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
				}, func() {
					kb.StoreF32(yAddr, yIdx, scaled)
				})
			}
		})
	})
	return kb.Build()
}

// MatVecQ6_K_BatchSpec computes Y[t, row] = scale * (W_q6k[row] . X[t]) for batchT tokens simultaneously
// with LDS-staged coalesced 2-block loads and 4-VGPR software-pipelined prefetch.
// Requires cols % 512 == 0 (even nb). Grid = (ceil(Rows/4), 1, 1), localX = 128.
func MatVecQ6_K_BatchSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MatVecQ6K_B%d", batchT), localX, matVecArgTypes, matVecArgOffs)
	smemW := kb.DeclareSharedU32(4 * 108)

	vW0 := kb.DeclareLocal(ir.TU32, kb.C0)
	vW1 := kb.DeclareLocal(ir.TU32, kb.C0)
	vW2 := kb.DeclareLocal(ir.TU32, kb.C0)
	vW3 := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)
	rows := kb.ArgU32(5)

	kb.If(kb.ULt(row, rows), func() {
		wAddr := kb.ArgU64(0)
		xAddr := kb.ArgU64(1)
		yAddr := kb.ArgU64(2)
		cols := kb.ArgU32(6)
		scale := kb.ArgF32(7)
		accum := kb.ArgU32(8)

		c9 := kb.U32(9)
		c105 := kb.U32(105)
		c108 := kb.U32(108)
		c64 := kb.U32(64)
		c96 := kb.U32(96)
		c210 := kb.U32(210)
		c52 := kb.U32(52)
		c104 := kb.U32(104)
		c192 := kb.U32(192)
		c128 := kb.U32(128)
		c0F := kb.U32(0x0F)
		cFFFF := kb.U32(0xFFFF)
		cf32 := kb.F32(32.0)

		nb := kb.Shr(cols, kb.C8)
		nPairs := kb.Shr(nb, kb.C1)
		rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(210))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		colsV4 := kb.Shr(cols, kb.C2)

		subBase := kb.IMul(subID, c108)

		bLane := kb.Shr(lane, kb.C4)
		isOdd := kb.INe(bLane, kb.C0)
		half := kb.BitAnd(kb.Shr(lane, kb.C3), kb.C1)
		g4 := kb.BitAnd(lane, kb.C7)
		is := kb.Shr(g4, kb.C2)
		qlByteOff := kb.IAdd(kb.Shl(half, kb.C6), kb.Shl(g4, kb.C2))
		qhByteOff := kb.IAdd(c128, kb.IAdd(kb.Shl(half, kb.C5), kb.Shl(g4, kb.C2)))
		scByteOff := kb.IAdd(c192, kb.IAdd(kb.Shl(half, kb.C3), is))
		xV4Half := kb.IAdd(kb.Shl(half, kb.C5), g4)

		readPairU32 := func(byteOff ir.Val) ir.Val {
			effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
			wIdx := kb.IAdd(subBase, kb.Shr(effByte, kb.C2))
			w0 := kb.LoadShared(smemW, wIdx)
			w1 := kb.LoadShared(smemW, kb.IAdd(wIdx, kb.C1))
			oddVal := kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16))
			return kb.Select(isOdd, oddVal, w0)
		}
		readPairS8F32 := func(byteOff ir.Val) ir.Val {
			effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
			w := kb.LoadShared(smemW, kb.IAdd(subBase, kb.Shr(effByte, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(effByte, kb.C3), kb.C3)
			return kb.S32ToF32(kb.BitFieldSExtract(w, bitOff, kb.C8))
		}

		tColsOff := make([]ir.Val, batchT)
		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
			if t > 0 {
				tColsOff[t] = kb.IMul(kb.U32(uint32(t)), colsV4)
			}
		}

		kb.If(kb.UGt(nPairs, kb.C0), func() {
			kb.StoreLocal(vW0, kb.LoadU32NT(rowBase, lane))
			kb.StoreLocal(vW1, kb.LoadU32NT(rowBase, kb.IAdd(lane, kb.C32)))
			kb.StoreLocal(vW2, kb.LoadU32NT(rowBase, kb.IAdd(lane, c64)))
			kb.If(kb.ULt(lane, c9), func() {
				kb.StoreLocal(vW3, kb.LoadU32NT(rowBase, kb.IAdd(lane, c96)))
			})
		})

		partials := kb.ForU32AccumN(kb.C0, nPairs, kb.C1, initAccs, func(p ir.Val, accs []ir.Val) []ir.Val {
			kb.StoreShared(smemW, kb.IAdd(subBase, lane), kb.LoadLocal(vW0))
			kb.StoreShared(smemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadLocal(vW1))
			kb.StoreShared(smemW, kb.IAdd(subBase, kb.IAdd(lane, c64)), kb.LoadLocal(vW2))
			kb.If(kb.ULt(lane, c9), func() {
				kb.StoreShared(smemW, kb.IAdd(subBase, kb.IAdd(lane, c96)), kb.LoadLocal(vW3))
			})
			kb.SubgroupBarrier()

			nextP := kb.IAdd(p, kb.C1)
			kb.If(kb.ULt(nextP, nPairs), func() {
				pBase := kb.IMul(nextP, c105)
				kb.StoreLocal(vW0, kb.LoadU32NT(rowBase, kb.IAdd(pBase, lane)))
				kb.StoreLocal(vW1, kb.LoadU32NT(rowBase, kb.IAdd(pBase, kb.IAdd(lane, kb.C32))))
				kb.StoreLocal(vW2, kb.LoadU32NT(rowBase, kb.IAdd(pBase, kb.IAdd(lane, c64))))
				kb.If(kb.ULt(lane, c9), func() {
					kb.StoreLocal(vW3, kb.LoadU32NT(rowBase, kb.IAdd(pBase, kb.IAdd(lane, c96))))
				})
			})

			dEven := kb.BitAnd(kb.LoadShared(smemW, kb.IAdd(subBase, c52)), cFFFF)
			dOdd := kb.Shr(kb.LoadShared(smemW, kb.IAdd(subBase, c104)), kb.C16)
			d := kb.UnpackFP16Low(kb.Select(isOdd, dOdd, dEven))

			sc0 := kb.FMul(d, readPairS8F32(scByteOff))
			sc2 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C2)))
			sc4 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C4)))
			sc6 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C6)))

			ql0W := readPairU32(qlByteOff)
			ql32W := readPairU32(kb.IAdd(qlByteOff, kb.C32))
			qhW := readPairU32(qhByteOff)

			var q1, q2, q3, q4 [4]ir.Val
			for k := uint32(0); k < 4; k++ {
				sh := kb.U32(k * 8)
				ql0 := kb.BitFieldUExtract(ql0W, sh, kb.C8)
				ql32 := kb.BitFieldUExtract(ql32W, sh, kb.C8)
				qhB := kb.BitFieldUExtract(qhW, sh, kb.C8)
				q1[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4))), cf32)
				q2[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql32, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4))), cf32)
				q3[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4))), cf32)
				q4[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql32, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4))), cf32)
			}

			b := kb.IAdd(kb.Shl(p, kb.C1), bLane)
			xBlockV4 := kb.IAdd(kb.Shl(b, kb.C6), xV4Half)

			out := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xBaseV4 := xBlockV4
				if t > 0 {
					xBaseV4 = kb.IAdd(xBlockV4, tColsOff[t])
				}
				xv0 := kb.LoadVec4F32(xAddr, xBaseV4)
				xv2 := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C8))
				xv4 := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C16))
				xv6 := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(24)))

				s0, s2, s4, s6 := kb.CF0, kb.CF0, kb.CF0, kb.CF0
				for k := uint32(0); k < 4; k++ {
					s0 = kb.FMA(q1[k], kb.Extract(xv0, k), s0)
					s2 = kb.FMA(q2[k], kb.Extract(xv2, k), s2)
					s4 = kb.FMA(q3[k], kb.Extract(xv4, k), s4)
					s6 = kb.FMA(q4[k], kb.Extract(xv6, k), s6)
				}
				acc := kb.FMA(sc0, s0, accs[t])
				acc = kb.FMA(sc2, s2, acc)
				acc = kb.FMA(sc4, s4, acc)
				out[t] = kb.FMA(sc6, s6, acc)
			}
			return out
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
				}
				scaled := kb.FMul(sum, scale)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), scaled))
				}, func() {
					kb.StoreF32(yAddr, yIdx, scaled)
				})
			})
		}
	})
	return kb.Build()
}

// MatVecQ4_0_SoA_T1Spec computes y = scale * (W_q4_0_soa * x) for T=1 (used by MTP draftHead).
// Row layout: [nb*2 B fp16 scales] + [nb*16 B contiguous packed nibbles (q0=lo, q1=hi, value = q - 8)].
// Grid = (ceil(Rows/8), 1, 1), localX = 128.
func MatVecQ4_0_SoA_T1Spec() rdna4.KernelSpec {
	const localX = 128
	kb := NewKB("MatVecQ4_0_SoA_T1", localX, matVecArgTypes, matVecArgOffs)
	smemXV4 := kb.DeclareSharedVec4F32(64)

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(5)
	cols := kb.ArgU32(6)
	scale := kb.ArgF32(7)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c0F := kb.U32(0x0F)
	cf8 := kb.F32(8.0)
	c64 := kb.U32(64)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(18))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))

	row0 := kb.IAdd(kb.Shl(wgX, kb.C3), kb.Shl(subID, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	rOk0 := kb.ULt(row0, rows)
	rOk1 := kb.ULt(row1, rows)
	rSafe0 := kb.Select(rOk0, row0, kb.C0)
	rSafe1 := kb.Select(rOk1, row1, kb.C0)
	rb0 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe0), rowBytes))
	rb1 := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe1), rowBytes))
	qsBase0 := kb.IAddU64(rb0, scaleBytes)
	qsBase1 := kb.IAddU64(rb1, scaleBytes)

	bLane := kb.Shr(lane, kb.C2)
	lane2 := kb.Shl(lane, kb.C1)

	dotQ4 := func(qw, xv0, xv1 ir.Val) ir.Val {
		q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qw, c0F)), cf8)
		q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C4), c0F)), cf8)
		q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C8), c0F)), cf8)
		q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.U32(12)), c0F)), cf8)
		q4 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.C16), c0F)), cf8)
		q5 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.U32(20)), c0F)), cf8)
		q6 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qw, kb.U32(24)), c0F)), cf8)
		q7 := kb.FSub(kb.U32ToF32(kb.Shr(qw, kb.U32(28))), cf8)
		s := kb.FMul(q0, kb.Extract(xv0, 0))
		s = kb.FMA(q1, kb.Extract(xv0, 1), s)
		s = kb.FMA(q2, kb.Extract(xv0, 2), s)
		s = kb.FMA(q3, kb.Extract(xv0, 3), s)
		s = kb.FMA(q4, kb.Extract(xv1, 0), s)
		s = kb.FMA(q5, kb.Extract(xv1, 1), s)
		s = kb.FMA(q6, kb.Extract(xv1, 2), s)
		return kb.FMA(q7, kb.Extract(xv1, 3), s)
	}

	partials := kb.ForU32AccumN(kb.C0, nb, kb.C8, []ir.Val{kb.CF0, kb.CF0}, func(b0 ir.Val, accs []ir.Val) []ir.Val {
		b := kb.IAdd(b0, bLane)
		bOk := kb.ULt(b, nb)
		bSafe := kb.Select(bOk, b, kb.C0)
		qIdx := kb.IAdd(kb.Shl(b0, kb.C2), lane)
		qSafe := kb.Select(bOk, qIdx, kb.C0)
		xBase := kb.Shl(b0, kb.C3)

		kb.If(kb.ULt(lid, c64), func() {
			gx := kb.IAdd(xBase, lid)
			kb.If(kb.ULt(gx, colsV4), func() {
				kb.StoreShared(smemXV4, lid, kb.LoadVec4F32(xAddr, gx))
			})
		})

		d0 := kb.Select(kb.LogAnd(rOk0, bOk), kb.UnpackFP16Low(kb.LoadU16(rb0, bSafe)), kb.CF0)
		q0 := kb.LoadU32NT(qsBase0, qSafe)
		d1 := kb.Select(kb.LogAnd(rOk1, bOk), kb.UnpackFP16Low(kb.LoadU16(rb1, bSafe)), kb.CF0)
		q1 := kb.LoadU32NT(qsBase1, qSafe)

		kb.WorkgroupBarrier()

		xv0 := kb.LoadShared(smemXV4, lane2)
		xv1 := kb.LoadShared(smemXV4, kb.IAdd(lane2, kb.C1))
		a0 := kb.FMA(d0, dotQ4(q0, xv0, xv1), accs[0])
		a1 := kb.FMA(d1, dotQ4(q1, xv0, xv1), accs[1])

		kb.WorkgroupBarrier()
		return []ir.Val{a0, a1}
	})

	kb.If(rOk0, func() {
		s0 := kb.SubgroupFAdd(partials[0])
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(yAddr, row0, kb.FMul(s0, scale)) })
	})
	kb.If(rOk1, func() {
		s1 := kb.SubgroupFAdd(partials[1])
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(yAddr, row1, kb.FMul(s1, scale)) })
	})
	return kb.Build()
}
