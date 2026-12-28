package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QuantPushConst is the kernarg block for per-row / per-256-block INT8 and FP16 conversion/dequant kernels (32 bytes).
type QuantPushConst struct {
	SrcAddr   uint64
	DstAddr   uint64
	ScaleAddr uint64
	Rows      uint32
	Cols      uint32
}

// PrefillGemmPushConst is the kernarg block for 128x128 S8/FP16 WMMA Prefill GEMM kernels (60 bytes, 64-byte padded).
type PrefillGemmPushConst struct {
	XAddr      uint64
	WAddr      uint64
	YAddr      uint64
	XScaleAddr uint64
	WScaleAddr uint64
	M          uint32
	N          uint32
	K          uint32
	Scale      float32
	Flags      uint32 // bit 0: Y += out; bit 1: SiLU(out * 0.25); bit 2: FP16 output
}

// PrefillGemmF16XPushConst is the kernarg block for FP16-X x FP16-W 128x128 WMMA Prefill GEMM (64 bytes).
type PrefillGemmF16XPushConst struct {
	XAddr  uint64
	WAddr  uint64
	YAddr  uint64
	Y2Addr uint64
	M      uint32
	N      uint32
	K      uint32
	GScale float32
	Flags  uint32
	Pad0   uint32
	Pad1   uint32
	Pad2   uint32
}

func mustCompile(b *ir.Builder) rdna4.KernelSpec {
	sp, err := b.Compile()
	if err != nil {
		panic(fmt.Sprintf("isa.mustCompile(%s): %v", b.Name, err))
	}
	return sp
}

// Helper: clamp(rndne(val), -127, 127) -> s32
func f32ToClampedS8(b *ir.Builder, val, cfNeg127, cf127 ir.Val) ir.Val {
	return b.F32ToS32(b.FClamp(b.Rndne(val), cfNeg127, cf127))
}

// Helper: pack 4 signed ints (in [-127, 127]) into little-endian u32 of 4 int8s.
func pack4S32ToS8U32(b *ir.Builder, s0, s1, s2, s3 ir.Val) ir.Val {
	cFF := b.ConstU32(0xFF)
	b0 := b.BitAnd(b.BitcastU32(s0), cFF)
	b1 := b.Shl(b.BitAnd(b.BitcastU32(s1), cFF), b.ConstU32(8))
	b2 := b.Shl(b.BitAnd(b.BitcastU32(s2), cFF), b.ConstU32(16))
	b3 := b.Shl(b.BitAnd(b.BitcastU32(s3), cFF), b.ConstU32(24))
	return b.BitOr(b.BitOr(b0, b1), b.BitOr(b2, b3))
}

// =========================================================================
// 1. ConvertF32ToFP16
// Grid = (ceil(Rows*Cols/512), 1, 1), localX = 128 (4 F32 -> 2 packed u32 per thread)
// =========================================================================
func ConvertF32ToFP16Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("ConvertF32ToFP16", 128, 32)
	gid := b.GIdX()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)
	totalV4 := b.Shr(b.IMul(rows, cols), b.ConstU32(2))
	b.If(b.ULt(gid, totalV4), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		lo := b.ConstF32(-65000.0)
		hi := b.ConstF32(65000.0)
		v := b.LoadVec4F32(src, gid)
		p0 := b.PackHalf2x16(b.FClamp(b.Extract(v, 0), lo, hi), b.FClamp(b.Extract(v, 1), lo, hi))
		p1 := b.PackHalf2x16(b.FClamp(b.Extract(v, 2), lo, hi), b.FClamp(b.Extract(v, 3), lo, hi))
		outOff := b.Shl(gid, b.ConstU32(1))
		b.StoreU32(dst, outOff, p0)
		b.StoreU32(dst, b.IAdd(outOff, b.ConstU32(1)), p1)
	})
	return mustCompile(b)
}

// =========================================================================
// 2. QuantizePerRowFP16ToS8
// Grid = (min(Rows, 32768), ceil(Rows/32768), 1), localX = 128. Requires Cols % 8 == 0.
// =========================================================================
func QuantizePerRowFP16ToS8Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("QuantRowF16S8", 128, 32)
	smem := b.DeclareShared(ir.TF32, 4)

	row := b.IAdd(b.IMul(b.WGIdY(), b.ConstU32(32768)), b.WGIdX())
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	b.If(b.ULt(row, rows), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)

		colsV8 := b.Shr(cols, b.ConstU32(3))
		colsV4 := b.Shr(cols, b.ConstU32(2))
		rowBaseV8 := b.IMul(row, colsV8)
		rowBaseV4 := b.IMul(row, colsV4)

		maxPart := b.ForU32Accum(lid, colsV8, b.ConstU32(128), b.ConstF32(0), func(i8, curMax ir.Val) ir.Val {
			xv := b.LoadVec4U32(src, b.IAdd(rowBaseV8, i8))
			m := curMax
			for wi := uint32(0); wi < 4; wi++ {
				w := b.Extract(xv, wi)
				m = b.FMax(m, b.FMax(b.FAbs(b.UnpackFP16Low(w)), b.FAbs(b.UnpackFP16High(w))))
			}
			return m
		})
		subM := b.SubgroupFMax(maxPart)
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreShared(smem, subID, subM) })
		b.WorkgroupBarrier()
		m01 := b.FMax(b.LoadShared(smem, b.ConstU32(0)), b.LoadShared(smem, b.ConstU32(1)))
		m23 := b.FMax(b.LoadShared(smem, b.ConstU32(2)), b.LoadShared(smem, b.ConstU32(3)))
		maxAbs := b.FMax(m01, m23)

		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lid, b.ConstU32(0)), func() { b.StoreF32(scAddr, row, sc) })

		b.ForU32(lid, colsV8, b.ConstU32(128), func(i8 ir.Val) {
			xv := b.LoadVec4U32(src, b.IAdd(rowBaseV8, i8))
			var f [8]ir.Val
			for wi := uint32(0); wi < 4; wi++ {
				w := b.Extract(xv, wi)
				f[wi*2+0] = b.UnpackFP16Low(w)
				f[wi*2+1] = b.UnpackFP16High(w)
			}
			dstBase := b.IAdd(rowBaseV4, b.Shl(i8, b.ConstU32(1)))
			for h := uint32(0); h < 2; h++ {
				pk := pack4S32ToS8U32(b,
					f32ToClampedS8(b, b.FMul(f[h*4+0], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(f[h*4+1], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(f[h*4+2], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(f[h*4+3], invSc), cfNeg127, cf127),
				)
				b.StoreU32(dst, b.IAdd(dstBase, b.ConstU32(h)), pk)
			}
		})
	})
	return mustCompile(b)
}

// =========================================================================
// 3. QuantizePerBlock256S8 (F32 -> S8 per-256-block)
// Grid = (Cols/256, min(Rows, 32768), ceil(Rows/32768)), localX = 64.
// =========================================================================
func QuantizePerBlock256S8Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("QuantBlk256S8", 64, 32)
	smem := b.DeclareShared(ir.TF32, 2)

	blk := b.WGIdX()
	row := b.IAdd(b.IMul(b.WGIdZ(), b.ConstU32(32768)), b.WGIdY())
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	b.If(b.ULt(row, rows), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)

		nBlk := b.Shr(cols, b.ConstU32(8))
		colsV4 := b.Shr(cols, b.ConstU32(2))
		v4Idx := b.IAdd(b.IMul(row, colsV4), b.IAdd(b.Shl(blk, b.ConstU32(6)), lid))

		v := b.LoadVec4F32(src, v4Idx)
		e0, e1, e2, e3 := b.Extract(v, 0), b.Extract(v, 1), b.Extract(v, 2), b.Extract(v, 3)
		locMax := b.FMax(b.FMax(b.FAbs(e0), b.FAbs(e1)), b.FMax(b.FAbs(e2), b.FAbs(e3)))
		subM := b.SubgroupFMax(locMax)
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreShared(smem, subID, subM) })
		b.WorkgroupBarrier()
		maxAbs := b.FMax(b.LoadShared(smem, b.ConstU32(0)), b.LoadShared(smem, b.ConstU32(1)))

		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lid, b.ConstU32(0)), func() { b.StoreF32(scAddr, b.IAdd(b.IMul(row, nBlk), blk), sc) })

		pk := pack4S32ToS8U32(b,
			f32ToClampedS8(b, b.FMul(e0, invSc), cfNeg127, cf127),
			f32ToClampedS8(b, b.FMul(e1, invSc), cfNeg127, cf127),
			f32ToClampedS8(b, b.FMul(e2, invSc), cfNeg127, cf127),
			f32ToClampedS8(b, b.FMul(e3, invSc), cfNeg127, cf127),
		)
		b.StoreU32(dst, v4Idx, pk)
	})
	return mustCompile(b)
}

// =========================================================================
// 4. QuantizePerBlock256FP16ToS8 (zero-LDS Wave32)
// Grid = (Cols/256, min(Rows, 32768), ceil(Rows/32768)), localX = 32.
// =========================================================================
func QuantizePerBlock256FP16ToS8Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("QuantBlk256F16S8", 32, 32)

	blk := b.WGIdX()
	row := b.IAdd(b.IMul(b.WGIdZ(), b.ConstU32(32768)), b.WGIdY())
	lane := b.SubLane()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	b.If(b.ULt(row, rows), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)

		colsV8 := b.Shr(cols, b.ConstU32(3))
		colsV4 := b.Shr(cols, b.ConstU32(2))
		nBlk := b.Shr(cols, b.ConstU32(8))
		v8Off := b.IAdd(b.Shl(blk, b.ConstU32(5)), lane)
		xv := b.LoadVec4U32(src, b.IAdd(b.IMul(row, colsV8), v8Off))

		var f [8]ir.Val
		for wi := uint32(0); wi < 4; wi++ {
			w := b.Extract(xv, wi)
			f[wi*2+0] = b.UnpackFP16Low(w)
			f[wi*2+1] = b.UnpackFP16High(w)
		}
		m0 := b.FMax(b.FMax(b.FAbs(f[0]), b.FAbs(f[1])), b.FMax(b.FAbs(f[2]), b.FAbs(f[3])))
		m1 := b.FMax(b.FMax(b.FAbs(f[4]), b.FAbs(f[5])), b.FMax(b.FAbs(f[6]), b.FAbs(f[7])))
		maxAbs := b.SubgroupFMax(b.FMax(m0, m1))

		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreF32(scAddr, b.IAdd(b.IMul(row, nBlk), blk), sc) })

		dstBase := b.IAdd(b.IMul(row, colsV4), b.Shl(v8Off, b.ConstU32(1)))
		for h := uint32(0); h < 2; h++ {
			pk := pack4S32ToS8U32(b,
				f32ToClampedS8(b, b.FMul(f[h*4+0], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+1], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+2], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+3], invSc), cfNeg127, cf127),
			)
			b.StoreU32(dst, b.IAdd(dstBase, b.ConstU32(h)), pk)
		}
	})
	return mustCompile(b)
}

// =========================================================================
// 5. DequantBF16ToFP16
// Grid = (ceil(Rows*Cols/256), 1, 1), localX = 128.
// =========================================================================
func DequantBF16ToFP16Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("DequantBF16ToFP16", 128, 32)
	gid := b.GIdX()
	totalPairs := b.Shr(b.IMul(b.ArgU32(24), b.ArgU32(28)), b.ConstU32(1))
	b.If(b.ULt(gid, totalPairs), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		lo := b.ConstF32(-65000.0)
		hi := b.ConstF32(65000.0)
		pk := b.LoadU32(src, gid)
		f0 := b.FClamp(b.UnpackBF16Low(pk), lo, hi)
		f1 := b.FClamp(b.UnpackBF16High(pk), lo, hi)
		b.StoreU32(dst, gid, b.PackHalf2x16(f0, f1))
	})
	return mustCompile(b)
}

// =========================================================================
// 6. DequantBF16ToInt8 (per-row)
// Grid = (Rows, 1, 1), localX = 256.
// =========================================================================
func DequantBF16ToInt8Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("DequantBF16S8", 256, 32)
	smem := b.DeclareShared(ir.TF32, 8)
	row := b.WGIdX()
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	b.If(b.ULt(row, rows), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)
		rowOff := b.IMul(row, cols)

		maxPart := b.ForU32Accum(lid, cols, b.ConstU32(256), b.ConstF32(0), func(col, curMax ir.Val) ir.Val {
			vf := b.FAbs(b.UnpackBF16Low(b.LoadU16(src, b.IAdd(rowOff, col))))
			return b.FMax(curMax, vf)
		})
		subM := b.SubgroupFMax(maxPart)
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreShared(smem, subID, subM) })
		b.WorkgroupBarrier()
		maxAbs := b.LoadShared(smem, b.ConstU32(0))
		for s := uint32(1); s < 8; s++ {
			maxAbs = b.FMax(maxAbs, b.LoadShared(smem, b.ConstU32(s)))
		}
		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lid, b.ConstU32(0)), func() { b.StoreF32(scAddr, row, sc) })

		b.ForU32(lid, cols, b.ConstU32(256), func(col ir.Val) {
			idx := b.IAdd(rowOff, col)
			vf := b.UnpackBF16Low(b.LoadU16(src, idx))
			qs := f32ToClampedS8(b, b.FMul(vf, invSc), cfNeg127, cf127)
			b.StoreU8(dst, idx, b.BitcastU32(qs))
		})
	})
	return mustCompile(b)
}

// =========================================================================
// 7. DequantBF16ToInt8Block256 (zero-LDS Wave32)
// Grid = (Cols/256, Rows, 1), localX = 32.
// =========================================================================
func DequantBF16ToInt8Block256Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("DequantBF16S8256", 32, 32)
	blk := b.WGIdX()
	row := b.WGIdY()
	lane := b.SubLane()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	b.If(b.ULt(row, rows), func() {
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)

		colsV8 := b.Shr(cols, b.ConstU32(3))
		colsV4 := b.Shr(cols, b.ConstU32(2))
		nBlk := b.Shr(cols, b.ConstU32(8))
		v8Off := b.IAdd(b.Shl(blk, b.ConstU32(5)), lane)
		xv := b.LoadVec4U32(src, b.IAdd(b.IMul(row, colsV8), v8Off))

		var f [8]ir.Val
		for wi := uint32(0); wi < 4; wi++ {
			w := b.Extract(xv, wi)
			f[wi*2+0] = b.UnpackBF16Low(w)
			f[wi*2+1] = b.UnpackBF16High(w)
		}
		m0 := b.FMax(b.FMax(b.FAbs(f[0]), b.FAbs(f[1])), b.FMax(b.FAbs(f[2]), b.FAbs(f[3])))
		m1 := b.FMax(b.FMax(b.FAbs(f[4]), b.FAbs(f[5])), b.FMax(b.FAbs(f[6]), b.FAbs(f[7])))
		maxAbs := b.SubgroupFMax(b.FMax(m0, m1))

		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreF32(scAddr, b.IAdd(b.IMul(row, nBlk), blk), sc) })

		dstBase := b.IAdd(b.IMul(row, colsV4), b.Shl(v8Off, b.ConstU32(1)))
		for h := uint32(0); h < 2; h++ {
			pk := pack4S32ToS8U32(b,
				f32ToClampedS8(b, b.FMul(f[h*4+0], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+1], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+2], invSc), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(f[h*4+3], invSc), cfNeg127, cf127),
			)
			b.StoreU32(dst, b.IAdd(dstBase, b.ConstU32(h)), pk)
		}
	})
	return mustCompile(b)
}

// =========================================================================
// 8. DequantQ8_0SoAToFP16
// Grid = (Rows, 1, 1), localX = 256.
// =========================================================================
func DequantQ8_0SoAToFP16Spec() rdna4.KernelSpec {
	return BuildDequantQ8FP16RawSpec()
}

func dequantQ8_0SoAToFP16IRSpec() rdna4.KernelSpec {
	b := ir.NewBuilder("DequantQ8FP16", 256, 32)
	row := b.WGIdX()
	lid := b.LocalIdx()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	nb32 := b.Shr(cols, b.ConstU32(5))
	rowBytes := b.IMulU64(b.U32ToU64(nb32), b.ConstU64(34))
	scaleBytes := b.U32ToU64(b.Shl(nb32, b.ConstU32(1)))

	b.If(b.ULt(row, rows), func() {
		wAddr := b.ArgU64(0)
		dst := b.ArgU64(8)
		rowBase := b.IAddU64(wAddr, b.IMulU64(b.U32ToU64(row), rowBytes))
		qsBase := b.IAddU64(rowBase, scaleBytes)
		dstRowPairs := b.IMul(row, b.Shr(cols, b.ConstU32(1)))
		colsPairs := b.Shr(cols, b.ConstU32(1))

		b.ForU32(lid, colsPairs, b.ConstU32(256), func(pair ir.Val) {
			col0 := b.Shl(pair, b.ConstU32(1))
			b32 := b.Shr(col0, b.ConstU32(5))
			d := b.UnpackFP16Low(b.LoadU16(rowBase, b32))
			v0 := b.FMul(d, b.S32ToF32(b.LoadS8(qsBase, col0)))
			v1 := b.FMul(d, b.S32ToF32(b.LoadS8(qsBase, b.IAdd(col0, b.ConstU32(1)))))
			b.StoreU32(dst, b.IAdd(dstRowPairs, pair), b.PackHalf2x16(v0, v1))
		})
	})
	return mustCompile(b)
}

// =========================================================================
// 9. DequantQ8_0SoAToInt8 (per-row: localX=256, Grid=(Rows,1,1); per-256: localX=32, Grid=(Cols/256,Rows,1))
// =========================================================================
func DequantQ8_0SoAToInt8Spec(per256 bool) rdna4.KernelSpec {
	if per256 {
		return BuildDequantQ8S8256RawSpec()
	}
	return dequantQ8_0SoAToInt8IRSpec(false)
}

func dequantQ8_0SoAToInt8IRSpec(per256 bool) rdna4.KernelSpec {
	if per256 {
		b := ir.NewBuilder("DequantQ8S8256", 32, 32)
		blk := b.WGIdX()
		row := b.WGIdY()
		lane := b.SubLane()
		rows := b.ArgU32(24)
		cols := b.ArgU32(28)

		nb32 := b.Shr(cols, b.ConstU32(5))
		rowBytes := b.IMulU64(b.U32ToU64(nb32), b.ConstU64(34))
		scaleBytes := b.U32ToU64(b.Shl(nb32, b.ConstU32(1)))

		b.If(b.ULt(row, rows), func() {
			wAddr := b.ArgU64(0)
			dst := b.ArgU64(8)
			scAddr := b.ArgU64(16)
			rowBase := b.IAddU64(wAddr, b.IMulU64(b.U32ToU64(row), rowBytes))
			qsBase := b.IAddU64(rowBase, scaleBytes)

			u32Base := b.IAdd(b.Shl(blk, b.ConstU32(6)), lane)
			b32Base := b.IAdd(b.Shl(blk, b.ConstU32(3)), b.Shr(lane, b.ConstU32(3)))
			var fVals [8]ir.Val
			m := b.ConstF32(0)
			for wi := uint32(0); wi < 2; wi++ {
				w := b.LoadU32(qsBase, b.IAdd(u32Base, b.ConstU32(wi*32)))
				d := b.UnpackFP16Low(b.LoadU16(rowBase, b.IAdd(b32Base, b.ConstU32(wi*4))))
				f0 := b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(0), b.ConstU32(8))))
				f1 := b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(8), b.ConstU32(8))))
				f2 := b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(16), b.ConstU32(8))))
				f3 := b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(24), b.ConstU32(8))))
				fVals[wi*4+0], fVals[wi*4+1], fVals[wi*4+2], fVals[wi*4+3] = f0, f1, f2, f3
				m = b.FMax(m, b.FMax(b.FMax(b.FAbs(f0), b.FAbs(f1)), b.FMax(b.FAbs(f2), b.FAbs(f3))))
			}
			maxAbs := b.SubgroupFMax(m)
			cf127 := b.ConstF32(127.0)
			cfNeg127 := b.ConstF32(-127.0)
			sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
			invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
			b.If(b.IEq(lane, b.ConstU32(0)), func() {
				nb256 := b.Shr(cols, b.ConstU32(8))
				b.StoreF32(scAddr, b.IAdd(b.IMul(row, nb256), blk), sc)
			})
			dstOff := b.IAdd(b.IMul(row, b.Shr(cols, b.ConstU32(2))), u32Base)
			for wi := uint32(0); wi < 2; wi++ {
				pk := pack4S32ToS8U32(b,
					f32ToClampedS8(b, b.FMul(fVals[wi*4+0], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(fVals[wi*4+1], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(fVals[wi*4+2], invSc), cfNeg127, cf127),
					f32ToClampedS8(b, b.FMul(fVals[wi*4+3], invSc), cfNeg127, cf127),
				)
				b.StoreU32(dst, b.IAdd(dstOff, b.ConstU32(wi*32)), pk)
			}
		})
		return mustCompile(b)
	}

	b := ir.NewBuilder("DequantQ8S8Row", 256, 32)
	smem := b.DeclareShared(ir.TF32, 8)
	row := b.WGIdX()
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	nb32 := b.Shr(cols, b.ConstU32(5))
	rowBytes := b.IMulU64(b.U32ToU64(nb32), b.ConstU64(34))
	scaleBytes := b.U32ToU64(b.Shl(nb32, b.ConstU32(1)))

	b.If(b.ULt(row, rows), func() {
		wAddr := b.ArgU64(0)
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)
		rowBase := b.IAddU64(wAddr, b.IMulU64(b.U32ToU64(row), rowBytes))
		qsBase := b.IAddU64(rowBase, scaleBytes)
		colsU32 := b.Shr(cols, b.ConstU32(2))
		dstRowU32 := b.IMul(row, colsU32)

		maxPart := b.ForU32Accum(lid, colsU32, b.ConstU32(256), b.ConstF32(0), func(colU32, curMax ir.Val) ir.Val {
			w := b.LoadU32(qsBase, colU32)
			d := b.UnpackFP16Low(b.LoadU16(rowBase, b.Shr(colU32, b.ConstU32(3))))
			f0 := b.FAbs(b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(0), b.ConstU32(8)))))
			f1 := b.FAbs(b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(8), b.ConstU32(8)))))
			f2 := b.FAbs(b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(16), b.ConstU32(8)))))
			f3 := b.FAbs(b.FMul(d, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(24), b.ConstU32(8)))))
			return b.FMax(curMax, b.FMax(b.FMax(f0, f1), b.FMax(f2, f3)))
		})
		subM := b.SubgroupFMax(maxPart)
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreShared(smem, subID, subM) })
		b.WorkgroupBarrier()
		maxAbs := b.LoadShared(smem, b.ConstU32(0))
		for s := uint32(1); s < 8; s++ {
			maxAbs = b.FMax(maxAbs, b.LoadShared(smem, b.ConstU32(s)))
		}
		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lid, b.ConstU32(0)), func() { b.StoreF32(scAddr, row, sc) })

		b.ForU32(lid, colsU32, b.ConstU32(256), func(colU32 ir.Val) {
			w := b.LoadU32(qsBase, colU32)
			dInv := b.FMul(b.UnpackFP16Low(b.LoadU16(rowBase, b.Shr(colU32, b.ConstU32(3)))), invSc)
			pk := pack4S32ToS8U32(b,
				f32ToClampedS8(b, b.FMul(dInv, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(0), b.ConstU32(8)))), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(dInv, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(8), b.ConstU32(8)))), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(dInv, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(16), b.ConstU32(8)))), cfNeg127, cf127),
				f32ToClampedS8(b, b.FMul(dInv, b.S32ToF32(b.BitFieldSExtract(w, b.ConstU32(24), b.ConstU32(8)))), cfNeg127, cf127),
			)
			b.StoreU32(dst, b.IAdd(dstRowU32, colU32), pk)
		})
	})
	return mustCompile(b)
}

// =========================================================================
// 10. DequantQ6_KToFP16
// Grid = (Cols/256, Rows, 1), localX = 256.
// =========================================================================
func DequantQ6_KToFP16Spec() rdna4.KernelSpec {
	b := ir.NewBuilder("DequantQ6FP16", 256, 32)
	blk256 := b.WGIdX()
	row := b.WGIdY()
	lid := b.LocalIdx()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	nb256 := b.Shr(cols, b.ConstU32(8))
	rowBase := b.IMulU64(b.IMulU64(b.U32ToU64(row), b.U32ToU64(nb256)), b.ConstU64(210))
	blk64 := b.U32ToU64(blk256)
	nb64 := b.U32ToU64(nb256)

	half := b.Shr(lid, b.ConstU32(7))
	q := b.BitAnd(b.Shr(lid, b.ConstU32(5)), b.ConstU32(3))
	l := b.BitAnd(lid, b.ConstU32(31))
	is := b.Shr(l, b.ConstU32(4))
	qlSub := b.IAdd(b.Shl(b.Shr(l, b.ConstU32(2)), b.ConstU32(4)), b.IAdd(b.Shl(half, b.ConstU32(3)), b.IAdd(b.Shl(b.BitAnd(q, b.ConstU32(1)), b.ConstU32(2)), b.BitAnd(l, b.ConstU32(3)))))
	qhSub := b.IAdd(b.Shl(b.Shr(l, b.ConstU32(2)), b.ConstU32(3)), b.IAdd(b.Shl(half, b.ConstU32(2)), b.BitAnd(l, b.ConstU32(3))))
	scSub := b.IAdd(b.Shl(half, b.ConstU32(3)), b.IAdd(b.Shl(is, b.ConstU32(2)), q))
	isHiNib := b.INe(b.BitAnd(q, b.ConstU32(2)), b.ConstU32(0))
	qhShift := b.Shl(q, b.ConstU32(1))

	b.If(b.ULt(row, rows), func() {
		rowPtr := b.IAddU64(b.ArgU64(0), rowBase)
		dst := b.ArgU64(8)
		qlBase := b.IAddU64(rowPtr, b.ShlU64(blk64, b.ConstU32(7)))
		qhBase := b.IAddU64(rowPtr, b.IAddU64(b.ShlU64(nb64, b.ConstU32(7)), b.ShlU64(blk64, b.ConstU32(6))))
		scBase := b.IAddU64(rowPtr, b.IAddU64(b.IMulU64(nb64, b.ConstU64(192)), b.ShlU64(blk64, b.ConstU32(4))))
		dBase := b.IAddU64(rowPtr, b.IAddU64(b.IMulU64(nb64, b.ConstU64(208)), b.ShlU64(blk64, b.ConstU32(1))))

		d := b.UnpackFP16Low(b.LoadUnalignedU16(dBase, b.ConstU32(0)))
		qlB := b.LoadU8(qlBase, qlSub)
		loNib := b.Select(isHiNib, b.Shr(qlB, b.ConstU32(4)), b.BitAnd(qlB, b.ConstU32(0x0F)))
		qhB := b.LoadU8(qhBase, qhSub)
		qhBits := b.BitAnd(b.Shr(qhB, qhShift), b.ConstU32(3))
		qVal := b.FSub(b.U32ToF32(b.BitOr(loNib, b.Shl(qhBits, b.ConstU32(4)))), b.ConstF32(32.0))
		sc := b.S32ToF32(b.LoadS8(scBase, scSub))
		vf := b.FMul(b.FMul(d, sc), qVal)

		// Pack adjacent even/odd lanes into u32 or store u16 directly via PackHalf2x16 low 16 bits
		h16 := b.PackHalf2x16(vf, b.ConstF32(0))
		col := b.IAdd(b.Shl(blk256, b.ConstU32(8)), lid)
		b.StoreU16(dst, b.IAdd(b.IMul(row, cols), col), h16)
	})
	return mustCompile(b)
}

// =========================================================================
// 11. DequantQ6_KToInt8 (per256=true: zero-LDS Wave32, Grid=(Cols/256,Rows,1))
// =========================================================================
func DequantQ6_KToInt8Spec(per256 bool) rdna4.KernelSpec {
	if per256 {
		return BuildDequantQ6S8256RawSpec()
	}
	return dequantQ6_KToInt8IRSpec(false)
}

func dequantQ6_KToInt8IRSpec(per256 bool) rdna4.KernelSpec {
	if per256 {
		b := ir.NewBuilder("DequantQ6S8256", 32, 32)
		blk := b.WGIdX()
		row := b.WGIdY()
		lane := b.SubLane()
		rows := b.ArgU32(24)
		cols := b.ArgU32(28)

		nb256 := b.Shr(cols, b.ConstU32(8))
		rowBase := b.IMulU64(b.IMulU64(b.U32ToU64(row), b.U32ToU64(nb256)), b.ConstU64(210))
		blk64 := b.U32ToU64(blk)
		nb64 := b.U32ToU64(nb256)

		b.If(b.ULt(row, rows), func() {
			rowPtr := b.IAddU64(b.ArgU64(0), rowBase)
			dst := b.ArgU64(8)
			scAddr := b.ArgU64(16)
			qlBase := b.IAddU64(rowPtr, b.ShlU64(blk64, b.ConstU32(7)))
			qhBase := b.IAddU64(rowPtr, b.IAddU64(b.ShlU64(nb64, b.ConstU32(7)), b.ShlU64(blk64, b.ConstU32(6))))
			scBase := b.IAddU64(rowPtr, b.IAddU64(b.IMulU64(nb64, b.ConstU64(192)), b.ShlU64(blk64, b.ConstU32(4))))
			dBase := b.IAddU64(rowPtr, b.IAddU64(b.IMulU64(nb64, b.ConstU64(208)), b.ShlU64(blk64, b.ConstU32(1))))

			d := b.UnpackFP16Low(b.LoadUnalignedU16(dBase, b.ConstU32(0)))
			is := b.Shr(lane, b.ConstU32(4))
			qlOff := b.BitOr(b.Shl(b.BitAnd(lane, b.ConstU32(28)), b.ConstU32(2)), b.BitAnd(lane, b.ConstU32(3)))
			qhOff := b.BitOr(b.Shl(b.BitAnd(lane, b.ConstU32(28)), b.ConstU32(1)), b.BitAnd(lane, b.ConstU32(3)))

			var vf [8]ir.Val
			for half := uint32(0); half < 2; half++ {
				ql0 := b.LoadU8(qlBase, b.IAdd(b.ConstU32(half*8), qlOff))
				ql1 := b.LoadU8(qlBase, b.IAdd(b.ConstU32(half*8+4), qlOff))
				qhB := b.LoadU8(qhBase, b.IAdd(b.ConstU32(half*4), qhOff))
				for q := uint32(0); q < 4; q++ {
					qlB := ql0
					if (q & 1) == 1 {
						qlB = ql1
					}
					var loNib ir.Val
					if q >= 2 {
						loNib = b.Shr(qlB, b.ConstU32(4))
					} else {
						loNib = b.BitAnd(qlB, b.ConstU32(0x0F))
					}
					qhBits := b.BitAnd(b.Shr(qhB, b.ConstU32(q*2)), b.ConstU32(3))
					qVal := b.FSub(b.U32ToF32(b.BitOr(loNib, b.Shl(qhBits, b.ConstU32(4)))), b.ConstF32(32.0))
					scOff := b.IAdd(b.ConstU32(half*8+q), b.Shl(is, b.ConstU32(2)))
					sc := b.S32ToF32(b.LoadS8(scBase, scOff))
					vf[half*4+q] = b.FMul(b.FMul(d, sc), qVal)
				}
			}

			m0 := b.FMax(b.FMax(b.FAbs(vf[0]), b.FAbs(vf[1])), b.FMax(b.FAbs(vf[2]), b.FAbs(vf[3])))
			m1 := b.FMax(b.FMax(b.FAbs(vf[4]), b.FAbs(vf[5])), b.FMax(b.FAbs(vf[6]), b.FAbs(vf[7])))
			maxAbs := b.SubgroupFMax(b.FMax(m0, m1))

			cf127 := b.ConstF32(127.0)
			cfNeg127 := b.ConstF32(-127.0)
			scOut := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
			invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
			b.If(b.IEq(lane, b.ConstU32(0)), func() {
				b.StoreF32(scAddr, b.IAdd(b.IMul(row, nb256), blk), scOut)
			})

			dstBase := b.IAdd(b.IMul(row, b.Shr(cols, b.ConstU32(2))), b.Shl(blk, b.ConstU32(6)))
			isPackLeader := b.IEq(b.BitAnd(lane, b.ConstU32(3)), b.ConstU32(0))
			packCol := b.Shr(lane, b.ConstU32(2))
			cFF := b.ConstU32(0xFF)
			for idx := uint32(0); idx < 8; idx++ {
				q0 := b.BitAnd(b.BitcastU32(f32ToClampedS8(b, b.FMul(vf[idx], invSc), cfNeg127, cf127)), cFF)
				pk := b.BitOr(
					b.BitOr(q0, b.Shl(b.SubgroupShuffleXor(q0, b.ConstU32(1)), b.ConstU32(8))),
					b.BitOr(b.Shl(b.SubgroupShuffleXor(q0, b.ConstU32(2)), b.ConstU32(16)), b.Shl(b.SubgroupShuffleXor(q0, b.ConstU32(3)), b.ConstU32(24))),
				)
				b.If(isPackLeader, func() {
					b.StoreU32(dst, b.IAdd(dstBase, b.IAdd(b.ConstU32(idx*8), packCol)), pk)
				})
			}
		})
		return mustCompile(b)
	}

	b := ir.NewBuilder("DequantQ6S8Row", 256, 32)
	smem := b.DeclareShared(ir.TF32, 8)
	row := b.WGIdX()
	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	rows := b.ArgU32(24)
	cols := b.ArgU32(28)

	nb256 := b.Shr(cols, b.ConstU32(8))
	nb64 := b.U32ToU64(nb256)
	rowBase := b.IMulU64(b.IMulU64(b.U32ToU64(row), nb64), b.ConstU64(210))

	half := b.Shr(lid, b.ConstU32(7))
	q := b.BitAnd(b.Shr(lid, b.ConstU32(5)), b.ConstU32(3))
	l := b.BitAnd(lid, b.ConstU32(31))
	is := b.Shr(l, b.ConstU32(4))
	qlSub := b.IAdd(b.Shl(b.Shr(l, b.ConstU32(2)), b.ConstU32(4)), b.IAdd(b.Shl(half, b.ConstU32(3)), b.IAdd(b.Shl(b.BitAnd(q, b.ConstU32(1)), b.ConstU32(2)), b.BitAnd(l, b.ConstU32(3)))))
	qhSub := b.IAdd(b.Shl(b.Shr(l, b.ConstU32(2)), b.ConstU32(3)), b.IAdd(b.Shl(half, b.ConstU32(2)), b.BitAnd(l, b.ConstU32(3))))
	scSub := b.IAdd(b.Shl(half, b.ConstU32(3)), b.IAdd(b.Shl(is, b.ConstU32(2)), q))
	isHiNib := b.INe(b.BitAnd(q, b.ConstU32(2)), b.ConstU32(0))
	qhShift := b.Shl(q, b.ConstU32(1))

	b.If(b.ULt(row, rows), func() {
		wAddr := b.ArgU64(0)
		rowPtr := b.IAddU64(wAddr, rowBase)
		qhPlane := b.IAddU64(rowPtr, b.ShlU64(nb64, b.ConstU32(7)))
		scPlane := b.IAddU64(rowPtr, b.IMulU64(nb64, b.ConstU64(192)))
		dPlane := b.IAddU64(rowPtr, b.IMulU64(nb64, b.ConstU64(208)))
		dst := b.ArgU64(8)
		scAddr := b.ArgU64(16)
		dstRowOff := b.IMul(row, cols)

		decodeElem := func(blk ir.Val) ir.Val {
			blk64 := b.U32ToU64(blk)
			d := b.UnpackFP16Low(b.LoadUnalignedU16(b.IAddU64(dPlane, b.ShlU64(blk64, b.ConstU32(1))), b.ConstU32(0)))
			qlB := b.LoadU8(b.IAddU64(rowPtr, b.ShlU64(blk64, b.ConstU32(7))), qlSub)
			loNib := b.Select(isHiNib, b.Shr(qlB, b.ConstU32(4)), b.BitAnd(qlB, b.ConstU32(0x0F)))
			qhB := b.LoadU8(b.IAddU64(qhPlane, b.ShlU64(blk64, b.ConstU32(6))), qhSub)
			qhBits := b.BitAnd(b.Shr(qhB, qhShift), b.ConstU32(3))
			qVal := b.FSub(b.U32ToF32(b.BitOr(loNib, b.Shl(qhBits, b.ConstU32(4)))), b.ConstF32(32.0))
			sc := b.S32ToF32(b.LoadS8(b.IAddU64(scPlane, b.ShlU64(blk64, b.ConstU32(4))), scSub))
			return b.FMul(b.FMul(d, sc), qVal)
		}

		maxPart := b.ForU32Accum(b.ConstU32(0), nb256, b.ConstU32(1), b.ConstF32(0), func(blk, curMax ir.Val) ir.Val {
			return b.FMax(curMax, b.FAbs(decodeElem(blk)))
		})
		subM := b.SubgroupFMax(maxPart)
		b.If(b.IEq(lane, b.ConstU32(0)), func() { b.StoreShared(smem, subID, subM) })
		b.WorkgroupBarrier()
		maxAbs := b.LoadShared(smem, b.ConstU32(0))
		for s := uint32(1); s < 8; s++ {
			maxAbs = b.FMax(maxAbs, b.LoadShared(smem, b.ConstU32(s)))
		}
		cf127 := b.ConstF32(127.0)
		cfNeg127 := b.ConstF32(-127.0)
		sc := b.FMul(maxAbs, b.ConstF32(1.0/127.0))
		invSc := b.Select(b.FGt(maxAbs, b.ConstF32(1e-30)), b.FDiv(cf127, maxAbs), b.ConstF32(0))
		b.If(b.IEq(lid, b.ConstU32(0)), func() { b.StoreF32(scAddr, row, sc) })

		b.ForU32(b.ConstU32(0), nb256, b.ConstU32(1), func(blk ir.Val) {
			vf := decodeElem(blk)
			qs := f32ToClampedS8(b, b.FMul(vf, invSc), cfNeg127, cf127)
			col := b.IAdd(b.Shl(blk, b.ConstU32(8)), lid)
			b.StoreU8(dst, b.IAdd(dstRowOff, col), b.BitcastU32(qs))
		})
	})
	return mustCompile(b)
}

// =========================================================================
// 12. GemmS8Coop128x128Spec (per256=false -> per-row; per256=true -> per-256-block)
// Supports ALL PrefillGemmPushConst Flags (bit0=accum, bit1=SiLU(out*0.25), bit2=FP16 out).
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256 (8 Wave32s, 4M x 2N WMMA tiles each).
// Uses hand-scheduled pure-Go RDNA4 ISA (BuildGemmS8ProdSpec) for full hardware throughput.
// =========================================================================
func GemmS8Coop128x128Spec(per256 bool) rdna4.KernelSpec {
	return BuildGemmS8ProdSpec(per256)
}

// =========================================================================
// 13. GemmFP16Coop128x128Spec (F32 X x FP16/F32 W -> F32 Y, 128x128x32 WMMA FP16)
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256.
// =========================================================================
func GemmFP16Coop128x128Spec(wIsF32 bool) rdna4.KernelSpec {
	name := "GemmFP16_128x128"
	if wIsF32 {
		name = "GemmFP16_128x128_F32W"
	}
	b := ir.NewBuilder(name, 256, 64)
	// LDS: 128 rows x 20 u32 (= 40 FP16 = 80 B/row, bank-conflict free!) = 10,240 B each
	smemA := b.DeclareShared(ir.TU32, 128*20)
	smemB := b.DeclareShared(ir.TU32, 128*20)

	xAddr := b.ArgU64(0)
	wAddr := b.ArgU64(8)
	yAddr := b.ArgU64(16)
	M := b.ArgU32(40)
	N := b.ArgU32(44)
	K := b.ArgU32(48)
	gScale := b.ArgF32(52)
	flags := b.ArgU32(56)

	gridN := b.Shr(b.IAdd(N, b.ConstU32(127)), b.ConstU32(7))
	gridM := b.Shr(b.IAdd(M, b.ConstU32(127)), b.ConstU32(7))
	pid := b.IAdd(b.IMul(b.WGIdY(), gridN), b.WGIdX())
	numInGrp := b.Shl(gridN, b.ConstU32(3))
	grpID := b.UDiv(pid, numInGrp)
	firstM := b.Shl(grpID, b.ConstU32(3))
	remM := b.ISub(gridM, firstM)
	grpSizeM := b.Select(b.ULt(remM, b.ConstU32(8)), remM, b.ConstU32(8))
	inGrp := b.ISub(pid, b.IMul(grpID, numInGrp))
	wgM := b.IAdd(firstM, b.UMod(inGrp, grpSizeM))
	wgN := b.UDiv(inGrp, grpSizeM)

	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	subM := b.Shr(subID, b.ConstU32(2))
	subN := b.BitAnd(subID, b.ConstU32(3))
	subMInWG := b.Shl(subM, b.ConstU32(6))
	subNInWG := b.Shl(subN, b.ConstU32(5))
	tileMBase := b.Shl(wgM, b.ConstU32(7))
	tileNBase := b.Shl(wgN, b.ConstU32(7))

	var vC [8]ir.LocalVar
	for i := 0; i < 8; i++ {
		vC[i] = b.DeclareLocal(ir.TMatC_F32, b.WMMAZero(ir.TMatC_F32))
	}

	// Each of 256 threads loads 8 rows x 2 FP16s = 16 FP16s -> 128 x 32 tile = 4096 FP16s!
	// Better: 128 rows x 16 pairs (u32) = 2048 u32s -> 8 u32s per thread (256 * 8 = 2048)!
	// Map: ldColPair = lid & 15 (0..15 -> 32 FP16s), ldRowBase = lid >> 4 (0..15), step +16 (8 iters)
	ldColPair := b.BitAnd(lid, b.ConstU32(15)) // 0..15 (pair index within 32 K-elems)
	ldRowBase := b.Shr(lid, b.ConstU32(4))     // 0..15
	lo := b.ConstF32(-65000.0)
	hi := b.ConstF32(65000.0)
	s40 := b.ConstU32(40) // 40 FP16s per LDS row

	b.ForU32(b.ConstU32(0), K, b.ConstU32(32), func(kBase ir.Val) {
		kCol0 := b.IAdd(kBase, b.Shl(ldColPair, b.ConstU32(1)))
		kInBounds := b.ULt(kCol0, K)
		for ri := uint32(0); ri < 8; ri++ {
			lr := b.IAdd(ldRowBase, b.ConstU32(ri*16))
			smIdx := b.IAdd(b.IMul(lr, b.ConstU32(20)), ldColPair)

			// Load X[tileMBase+lr, kCol0..kCol0+1] F32 -> packed FP16
			mg := b.IAdd(tileMBase, lr)
			xPack := b.DeclareLocal(ir.TU32, b.ConstU32(0))
			b.If(b.LogAnd(b.ULt(mg, M), kInBounds), func() {
				idx0 := b.IAdd(b.IMul(mg, K), kCol0)
				f0 := b.FClamp(b.LoadF32(xAddr, idx0), lo, hi)
				f1 := b.FClamp(b.LoadF32(xAddr, b.IAdd(idx0, b.ConstU32(1))), lo, hi)
				b.StoreLocal(xPack, b.PackHalf2x16(f0, f1))
			})
			b.StoreShared(smemA, smIdx, b.LoadLocal(xPack))

			// Load W[tileNBase+lr, kCol0..kCol0+1] (FP16 or F32) -> packed FP16
			ng := b.IAdd(tileNBase, lr)
			wPack := b.DeclareLocal(ir.TU32, b.ConstU32(0))
			b.If(b.LogAnd(b.ULt(ng, N), kInBounds), func() {
				if wIsF32 {
					idx0 := b.IAdd(b.IMul(ng, K), kCol0)
					f0 := b.FClamp(b.LoadF32(wAddr, idx0), lo, hi)
					f1 := b.FClamp(b.LoadF32(wAddr, b.IAdd(idx0, b.ConstU32(1))), lo, hi)
					b.StoreLocal(wPack, b.PackHalf2x16(f0, f1))
				} else {
					pairIdx := b.IAdd(b.IMul(ng, b.Shr(K, b.ConstU32(1))), b.Shr(kCol0, b.ConstU32(1)))
					b.StoreLocal(wPack, b.LoadU32(wAddr, pairIdx))
				}
			})
			b.StoreShared(smemB, smIdx, b.LoadLocal(wPack))
		}
		b.WorkgroupBarrier()

		for ks := uint32(0); ks < 2; ks++ {
			kElemOff := b.ConstU32(ks * 16)
			var mB [2]ir.Val
			for hn := uint32(0); hn < 2; hn++ {
				bRow := b.IAdd(subNInWG, b.ConstU32(hn*16))
				mB[hn] = b.WMMALoadShared(ir.TMatB_F16, smemB, b.IAdd(b.IMul(bRow, s40), kElemOff), s40, ir.WMMAColMajor)
			}
			for hm := uint32(0); hm < 4; hm++ {
				aRow := b.IAdd(subMInWG, b.ConstU32(hm*16))
				mA := b.WMMALoadShared(ir.TMatA_F16, smemA, b.IAdd(b.IMul(aRow, s40), kElemOff), s40, ir.WMMARowMajor)
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					b.StoreLocal(vC[ci], b.WMMAMulAdd(mA, mB[hn], b.LoadLocal(vC[ci])))
				}
			}
		}
		b.WorkgroupBarrier()
	})

	rnLane := b.BitAnd(lane, b.ConstU32(15))
	rmBase := b.Shl(b.Shr(lane, b.ConstU32(4)), b.ConstU32(3))
	isAccum := b.INe(b.BitAnd(flags, b.ConstU32(1)), b.ConstU32(0))
	isSiLU := b.INe(b.BitAnd(flags, b.ConstU32(2)), b.ConstU32(0))
	isOutF16 := b.INe(b.BitAnd(flags, b.ConstU32(4)), b.ConstU32(0))

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			gCol := b.IAdd(tileNBase, b.IAdd(subNInWG, b.IAdd(b.ConstU32(hn*16), rnLane)))
			mat := b.LoadLocal(vC[ci])
			b.If(b.ULt(gCol, N), func() {
				for e := uint32(0); e < 8; e++ {
					gRow := b.IAdd(tileMBase, b.IAdd(subMInWG, b.IAdd(b.ConstU32(hm*16+e), rmBase)))
					b.If(b.ULt(gRow, M), func() {
						val := b.FMul(b.WMMAExtract(mat, e), gScale)
						val = b.Select(isSiLU, b.SiLU(b.FMul(val, b.ConstF32(0.25))), val)
						yIdx := b.IAdd(b.IMul(gRow, N), gCol)
						b.IfElse(isOutF16, func() {
							b.StoreU16(yAddr, yIdx, b.PackHalf2x16(val, b.ConstF32(0)))
						}, func() {
							b.IfElse(isAccum, func() {
								b.StoreF32(yAddr, yIdx, b.FAdd(b.LoadF32(yAddr, yIdx), val))
							}, func() {
								b.StoreF32(yAddr, yIdx, val, ir.MemNT)
							})
						})
					})
				}
			})
		}
	}
	return mustCompile(b)
}

// =========================================================================
// 14. GemmFP16F16XF32OutSpec (FP16 X x FP16 W -> F32 Y, PrefillGemmF16XPushConst)
// Grid = (ceil(N/128), ceil(M/128), 1), localX = 256.
// =========================================================================
func GemmFP16F16XF32OutSpec() rdna4.KernelSpec {
	return BuildGemmFP16F16X128x128RawSpec()
}

func gemmFP16F16XF32OutIRSpec() rdna4.KernelSpec {
	b := ir.NewBuilder("GemmFP16_F16X_128x128", 256, 64)
	smemA := b.DeclareShared(ir.TU32, 128*20)
	smemB := b.DeclareShared(ir.TU32, 128*20)

	xAddr := b.ArgU64(0)
	wAddr := b.ArgU64(8)
	yAddr := b.ArgU64(16)
	y2Addr := b.ArgU64(24)
	M := b.ArgU32(32)
	N := b.ArgU32(36)
	K := b.ArgU32(40)
	gScale := b.ArgF32(44)
	flags := b.ArgU32(48)

	gridN := b.Shr(b.IAdd(N, b.ConstU32(127)), b.ConstU32(7))
	gridM := b.Shr(b.IAdd(M, b.ConstU32(127)), b.ConstU32(7))
	pid := b.IAdd(b.IMul(b.WGIdY(), gridN), b.WGIdX())
	numInGrp := b.Shl(gridN, b.ConstU32(3))
	grpID := b.UDiv(pid, numInGrp)
	firstM := b.Shl(grpID, b.ConstU32(3))
	remM := b.ISub(gridM, firstM)
	grpSizeM := b.Select(b.ULt(remM, b.ConstU32(8)), remM, b.ConstU32(8))
	inGrp := b.ISub(pid, b.IMul(grpID, numInGrp))
	wgM := b.IAdd(firstM, b.UMod(inGrp, grpSizeM))
	wgN := b.UDiv(inGrp, grpSizeM)

	lid := b.LocalIdx()
	lane := b.SubLane()
	subID := b.WaveId()
	subM := b.Shr(subID, b.ConstU32(2))
	subN := b.BitAnd(subID, b.ConstU32(3))
	subMInWG := b.Shl(subM, b.ConstU32(6))
	subNInWG := b.Shl(subN, b.ConstU32(5))
	tileMBase := b.Shl(wgM, b.ConstU32(7))
	tileNBase := b.Shl(wgN, b.ConstU32(7))

	var vC [8]ir.LocalVar
	for i := 0; i < 8; i++ {
		vC[i] = b.DeclareLocal(ir.TMatC_F32, b.WMMAZero(ir.TMatC_F32))
	}

	// 128 rows x 32 FP16s = 128 x 4 uvec4 = 512 uvec4 -> 2 uvec4 per thread (256 threads)!
	ldRow0 := b.Shr(lid, b.ConstU32(2))         // 0..63
	ldColV4 := b.BitAnd(lid, b.ConstU32(3))     // 0..3 (each uvec4 = 8 FP16s = 4 u32)
	ldColU32 := b.Shl(ldColV4, b.ConstU32(2))   // 0, 4, 8, 12
	kV8 := b.Shr(K, b.ConstU32(3))
	s40 := b.ConstU32(40)

	storeV4 := func(arr ir.SharedArray, u32Off, v4 ir.Val) {
		for wi := uint32(0); wi < 4; wi++ {
			b.StoreShared(arr, b.IAdd(u32Off, b.ConstU32(wi)), b.Extract(v4, wi))
		}
	}

	b.ForU32(b.ConstU32(0), K, b.ConstU32(32), func(kBase ir.Val) {
		kOffV8 := b.IAdd(b.Shr(kBase, b.ConstU32(3)), ldColV4)
		for r := uint32(0); r < 2; r++ {
			lr := ldRow0
			if r == 1 {
				lr = b.IAdd(ldRow0, b.ConstU32(64))
			}
			smOff := b.IAdd(b.IMul(lr, b.ConstU32(20)), ldColU32)
			mg := b.IAdd(tileMBase, lr)
			ng := b.IAdd(tileNBase, lr)
			xv := b.DeclareLocal(ir.TVec4U32, b.ConstructVec4U32(b.ConstU32(0), b.ConstU32(0), b.ConstU32(0), b.ConstU32(0)))
			wv := b.DeclareLocal(ir.TVec4U32, b.ConstructVec4U32(b.ConstU32(0), b.ConstU32(0), b.ConstU32(0), b.ConstU32(0)))
			b.If(b.ULt(mg, M), func() {
				b.StoreLocal(xv, b.LoadVec4U32(xAddr, b.IAdd(b.IMul(mg, kV8), kOffV8)))
			})
			b.If(b.ULt(ng, N), func() {
				b.StoreLocal(wv, b.LoadVec4U32(wAddr, b.IAdd(b.IMul(ng, kV8), kOffV8)))
			})
			storeV4(smemA, smOff, b.LoadLocal(xv))
			storeV4(smemB, smOff, b.LoadLocal(wv))
		}
		b.WorkgroupBarrier()

		for ks := uint32(0); ks < 2; ks++ {
			kElemOff := b.ConstU32(ks * 16)
			var mB [2]ir.Val
			for hn := uint32(0); hn < 2; hn++ {
				bRow := b.IAdd(subNInWG, b.ConstU32(hn*16))
				mB[hn] = b.WMMALoadShared(ir.TMatB_F16, smemB, b.IAdd(b.IMul(bRow, s40), kElemOff), s40, ir.WMMAColMajor)
			}
			for hm := uint32(0); hm < 4; hm++ {
				aRow := b.IAdd(subMInWG, b.ConstU32(hm*16))
				mA := b.WMMALoadShared(ir.TMatA_F16, smemA, b.IAdd(b.IMul(aRow, s40), kElemOff), s40, ir.WMMARowMajor)
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					b.StoreLocal(vC[ci], b.WMMAMulAdd(mA, mB[hn], b.LoadLocal(vC[ci])))
				}
			}
		}
		b.WorkgroupBarrier()
	})

	rnLane := b.BitAnd(lane, b.ConstU32(15))
	rmBase := b.Shl(b.Shr(lane, b.ConstU32(4)), b.ConstU32(3))
	isAccum := b.INe(b.BitAnd(flags, b.ConstU32(1)), b.ConstU32(0))
	isSiLU := b.INe(b.BitAnd(flags, b.ConstU32(2)), b.ConstU32(0))
	isOutF16 := b.INe(b.BitAnd(flags, b.ConstU32(4)), b.ConstU32(0))
	hasRowSc := b.INe(b.BitAnd(flags, b.ConstU32(16)), b.ConstU32(0))
	isSplit48 := b.INe(b.BitAnd(flags, b.ConstU32(32)), b.ConstU32(0))
	c48 := b.ConstU32(48)

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			gCol := b.IAdd(tileNBase, b.IAdd(subNInWG, b.IAdd(b.ConstU32(hn*16), rnLane)))
			mat := b.LoadLocal(vC[ci])
			b.If(b.ULt(gCol, N), func() {
				isHi48 := b.UGe(gCol, c48)
				nHi := b.ISub(gCol, c48)
				for e := uint32(0); e < 8; e++ {
					gRow := b.IAdd(tileMBase, b.IAdd(subMInWG, b.IAdd(b.ConstU32(hm*16+e), rmBase)))
					b.If(b.ULt(gRow, M), func() {
						val := b.FMul(b.WMMAExtract(mat, e), gScale)
						val = b.Select(isSiLU, b.SiLU(b.FMul(val, b.ConstF32(0.25))), val)
						b.IfElse(isSplit48, func() {
							b.IfElse(isHi48, func() {
								b.StoreF32(y2Addr, b.IAdd(b.IMul(gRow, c48), nHi), val)
							}, func() {
								b.StoreF32(yAddr, b.IAdd(b.IMul(gRow, c48), gCol), val)
							})
						}, func() {
							yIdx := b.IAdd(b.IMul(gRow, N), gCol)
							b.IfElse(isOutF16, func() {
								b.StoreU16(yAddr, yIdx, b.PackHalf2x16(val, b.ConstF32(0)))
							}, func() {
								b.IfElse(hasRowSc, func() {
									b.StoreF32(yAddr, yIdx, b.FMul(val, b.LoadF32(y2Addr, gRow)), ir.MemNT)
								}, func() {
									b.IfElse(isAccum, func() {
										b.StoreF32(yAddr, yIdx, b.FAdd(b.LoadF32(yAddr, yIdx), val))
									}, func() {
										b.StoreF32(yAddr, yIdx, val, ir.MemNT)
									})
								})
							})
						})
					})
				}
			})
		}
	}
	return mustCompile(b)
}
