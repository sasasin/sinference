package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MatVecCoopPushConst is the 64-byte kernarg block for Wave32 16x16x16 WMMA FP16->FP32 MMVQ kernels (T=1..16).
type MatVecCoopPushConst struct {
	WAddr    uint64  // off 0
	XAddr    uint64  // off 8  ([BatchT, Cols] F32)
	YAddr    uint64  // off 16 ([BatchT, Rows] F32)
	LutAddr  uint64  // off 24
	Lut2Addr uint64  // off 32
	Rows     uint32  // off 40
	Cols     uint32  // off 44
	Scale    float32 // off 48
	Accum    uint32  // off 52
	BatchT   uint32  // off 56 (1..16)
	Pad      uint32  // off 60
}

var (
	matVecCoopArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	matVecCoopArgOffs = []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
)

// MatVecQ6_K_CoopFP16V2Spec computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q6k @ X^T) for T=1..16
// using RDNA4 16x16x16 FP16->FP32 WMMA. Grid = (ceil(Rows/64), 1, 1), localX = 128.
func MatVecQ6_K_CoopFP16V2Spec() rdna4.KernelSpec {
	return matVecQ6KCoopFP16V2Core(4)
}

// MatVecQ6_K_CoopFP16V2_32RSpec is the 2-wave (32 rows/WG) variant for medium-row Q6_K matrices.
// Grid = (ceil(Rows/32), 1, 1), localX = 64.
func MatVecQ6_K_CoopFP16V2_32RSpec() rdna4.KernelSpec {
	return matVecQ6KCoopFP16V2Core(2)
}

func matVecQ6KCoopFP16V2Core(numWaves uint32) rdna4.KernelSpec {
	localX := numWaves * 32
	rowsPerWG := numWaves * 16
	kb := NewKB(fmt.Sprintf("MatVecQ6K_CoopV2_%dW", numWaves), localX, matVecCoopArgTypes, matVecCoopArgOffs)

	smemX := kb.DeclareSharedU32(16 * 130)
	smemW := kb.DeclareSharedU32(numWaves * 16 * 18)

	vAccC := kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(5)
	cols := kb.ArgU32(6)
	scale := kb.ArgF32(7)
	accum := kb.ArgU32(8)
	batchT := kb.ArgU32(9)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c64 := kb.U32(64)
	c104 := kb.U32(104)
	c130 := kb.U32(130)
	c192 := kb.U32(192)
	c288 := kb.U32(288)
	c0F := kb.U32(0x0F)
	cf32 := kb.F32(32.0)

	nb := kb.Shr(cols, kb.C8)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(210))

	wgRowBase := kb.IMul(wgX, kb.U32(rowsPerWG))
	subRowBase := kb.IAdd(wgRowBase, kb.Shl(subID, kb.C4))
	subWBase := kb.IMul(subID, c288)
	subWBase1 := kb.IAdd(subWBase, kb.C8)

	var tLd, kLd, xLdBaseV4, sxLdBase ir.Val
	var nVec4PerThread uint32
	if numWaves == 4 {
		tLd = kb.Shr(lid, kb.C3)
		kLd = kb.BitAnd(lid, kb.C7)
		nVec4PerThread = 8
		xLdBaseV4 = kb.IAdd(kb.IMul(tLd, colsV4), kb.Shl(kLd, kb.C3))
		sxLdBase = kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C4))
	} else {
		tLd = kb.Shr(lid, kb.C2)
		kLd = kb.BitAnd(lid, kb.C3)
		nVec4PerThread = 16
		xLdBaseV4 = kb.IAdd(kb.IMul(tLd, colsV4), kb.Shl(kLd, kb.C4))
		sxLdBase = kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C5))
	}
	tOk := kb.ULt(tLd, batchT)

	rLocal := kb.Shr(lane, kb.C1)
	gHalf := kb.BitAnd(lane, kb.C1)
	row := kb.IAdd(subRowBase, rLocal)
	rowIn := kb.ULt(row, rows)
	rowSafe := kb.Select(rowIn, row, kb.C0)
	rowBaseAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rowSafe), rowBytes))
	lStartU16 := kb.Shl(gHalf, kb.C3)
	dstRowBase := kb.IAdd(subWBase, kb.IAdd(kb.IMul(rLocal, c18), kb.Shl(gHalf, kb.C3)))

	kb.ForU32(kb.C0, nb, kb.C1, func(b ir.Val) {
		kb.IfElse(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b, kb.C6))
			for j := uint32(0); j < nVec4PerThread; j++ {
				v := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(j)))
				p0 := kb.PackHalf2x16(kb.Extract(v, 0), kb.Extract(v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(v, 2), kb.Extract(v, 3))
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2)), p0)
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2+1)), p1)
			}
		}, func() {
			for j := uint32(0); j < nVec4PerThread*2; j++ {
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j)), kb.C0)
			}
		})
		kb.WorkgroupBarrier()

		blkAddr := kb.IAddU64(rowBaseAddr, kb.IMulU64(kb.U32ToU64(b), kb.U64(210)))
		d := kb.Select(rowIn, kb.UnpackFP16Low(kb.LoadU16(blkAddr, c104)), kb.CF0)

		kb.ForU32(kb.C0, kb.C2, kb.C1, func(half ir.Val) {
			qlHalfU16 := kb.Shl(half, kb.C5)
			qhHalfU16 := kb.IAdd(c64, kb.Shl(half, kb.C4))
			scHalfOff := kb.IAdd(c192, kb.Shl(half, kb.C3))
			xHalfU32 := kb.Shl(half, kb.C6)

			for quad := uint32(0); quad < 4; quad++ {
				qlOffU16 := qlHalfU16
				if quad == 1 || quad == 3 {
					qlOffU16 = kb.IAdd(qlHalfU16, kb.C16)
				}
				scIdx := kb.IAdd(scHalfOff, kb.IAdd(kb.U32(quad*2), gHalf))
				dsc := kb.FMul(d, kb.LoadS8AsF32(blkAddr, scIdx))
				qhShift := kb.U32(quad * 2)
				hiNib := quad >= 2

				for p := uint32(0); p < 8; p++ {
					u16Idx := kb.IAdd(lStartU16, kb.U32(p))
					qlPair := kb.LoadU16(blkAddr, kb.IAdd(qlOffU16, u16Idx))
					qhPair := kb.LoadU16(blkAddr, kb.IAdd(qhHalfU16, u16Idx))

					ql0 := kb.BitFieldUExtract(qlPair, kb.C0, kb.C8)
					ql1 := kb.BitFieldUExtract(qlPair, kb.C8, kb.C8)
					qh0 := kb.BitFieldUExtract(qhPair, kb.C0, kb.C8)
					qh1 := kb.BitFieldUExtract(qhPair, kb.C8, kb.C8)

					var lo0, lo1 ir.Val
					if hiNib {
						lo0 = kb.Shr(ql0, kb.C4)
						lo1 = kb.Shr(ql1, kb.C4)
					} else {
						lo0 = kb.BitAnd(ql0, c0F)
						lo1 = kb.BitAnd(ql1, c0F)
					}
					hi0 := kb.Shl(kb.BitAnd(kb.Shr(qh0, qhShift), kb.C3), kb.C4)
					hi1 := kb.Shl(kb.BitAnd(kb.Shr(qh1, qhShift), kb.C3), kb.C4)
					q0 := kb.FSub(kb.U32ToF32(kb.BitOr(lo0, hi0)), cf32)
					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(lo1, hi1)), cf32)

					kb.StoreShared(smemW, kb.IAdd(dstRowBase, kb.U32(p)), kb.PackHalf2x16(kb.FMul(dsc, q0), kb.FMul(dsc, q1)))
				}
				kb.SubgroupBarrier()

				kU32Off0 := kb.IAdd(xHalfU32, kb.U32(quad*16))
				kU32Off1 := kb.IAdd(kU32Off0, kb.C8)

				matA0 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemW, subWBase, c18, ir.WMMARowMajor)
				matB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemX, kU32Off0, c130, ir.WMMAColMajor)
				midC := kb.WMMAMulAdd(matA0, matB0, kb.LoadLocal(vAccC))

				matA1 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemW, subWBase1, c18, ir.WMMARowMajor)
				matB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemX, kU32Off1, c130, ir.WMMAColMajor)
				kb.StoreLocal(vAccC, kb.WMMAMulAdd(matA1, matB1, midC))
				kb.SubgroupBarrier()
			}
		})
		kb.WorkgroupBarrier()
	})

	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(subRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	finalC := kb.LoadLocal(vAccC)
	kb.If(kb.ULt(tCol, batchT), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			rOut := kb.IAdd(rmBase, kb.U32(eIdx))
			kb.If(kb.ULt(rOut, rows), func() {
				val := kb.FMul(kb.WMMAExtract(finalC, eIdx), scale)
				yIdx := kb.IAdd(tOff, rOut)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), val))
				}, func() {
					kb.StoreF32(yAddr, yIdx, val)
				})
			})
		}
	})
	return kb.Build()
}

// MatVecQ8_0_SoA_CoopFP16V3Spec is a 4-way In-WG Split-K Wave32 16x16x16 FP16->FP32 WMMA MMVQ
// for Q8_0 Row-SoA weights across BatchT in 1..16 (128-col K-tiling).
// Grid = (ceil(Rows/16), 1, 1), localX = 128.
func MatVecQ8_0_SoA_CoopFP16V3Spec() rdna4.KernelSpec {
	const localX = 128
	kb := NewKB("MatVecQ8SoA_CoopV3", localX, matVecCoopArgTypes, matVecCoopArgOffs)

	smemX := kb.DeclareSharedU32(16 * 66)
	smemW := kb.DeclareSharedU32(16 * 66)

	vAccC := kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(5)
	cols := kb.ArgU32(6)
	scale := kb.ArgF32(7)
	accum := kb.ArgU32(8)
	batchT := kb.ArgU32(9)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c15 := kb.U32(15)
	c24 := kb.U32(24)
	c66 := kb.U32(66)
	c256 := kb.U32(256)
	c512 := kb.U32(512)

	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	wgRowBase := kb.Shl(wgX, kb.C4)

	tLd := kb.Shr(lid, kb.C3)
	kLd := kb.BitAnd(lid, kb.C7)
	tOk := kb.ULt(tLd, batchT)
	tSafe := kb.Select(tOk, tLd, kb.C0)
	xLdBaseV4 := kb.IAdd(kb.IMul(tSafe, colsV4), kb.Shl(kLd, kb.C2))
	sxLdBase := kb.IAdd(kb.IMul(tLd, c66), kb.Shl(kLd, kb.C3))

	bOff := kb.Shr(lane, kb.C3)
	lane2 := kb.Shl(lane, kb.C1)
	waveRowLocal0 := kb.Shl(subID, kb.C2)
	waveRow0 := kb.IAdd(wgRowBase, waveRowLocal0)
	dstW0 := kb.IAdd(kb.IMul(waveRowLocal0, c66), lane2)

	var rowIn [4]ir.Val
	var scBase [4]ir.Val
	var qsBase [4]ir.Val
	for u := uint32(0); u < 4; u++ {
		row := kb.IAdd(waveRow0, kb.U32(u))
		rowIn[u] = kb.ULt(row, rows)
		rSafe := kb.Select(rowIn[u], row, kb.C0)
		rAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe), rowBytes))
		scBase[u] = rAddr
		qsBase[u] = kb.IAddU64(rAddr, scaleBytes)
	}

	kSubOff := kb.Shl(subID, kb.C4)
	kSubOff1 := kb.IAdd(kSubOff, kb.C8)

	kb.ForU32(kb.C0, nb, kb.C4, func(b0 ir.Val) {
		kb.IfElse(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b0, kb.C3))
			for j := uint32(0); j < 4; j++ {
				v := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(j)))
				p0 := kb.PackHalf2x16(kb.Extract(v, 0), kb.Extract(v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(v, 2), kb.Extract(v, 3))
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2)), p0)
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2+1)), p1)
			}
		}, func() {
			for j := uint32(0); j < 8; j++ {
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j)), kb.C0)
			}
		})

		qIdx := kb.IAdd(kb.Shl(b0, kb.C3), lane)
		scIdx := kb.IAdd(b0, bOff)
		var dVal [4]ir.Val
		var qVal [4]ir.Val
		for u := uint32(0); u < 4; u++ {
			dVal[u] = kb.Select(rowIn[u], kb.UnpackFP16Low(kb.LoadU16(scBase[u], scIdx)), kb.CF0)
			qVal[u] = kb.LoadU32NT(qsBase[u], qIdx)
		}
		for u := uint32(0); u < 4; u++ {
			d := dVal[u]
			qWord := qVal[u]
			w0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8)))
			w1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8)))
			w2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8)))
			w3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8)))
			dst := kb.IAdd(dstW0, kb.U32(u*66))
			kb.StoreShared(smemW, dst, kb.PackHalf2x16(w0, w1))
			kb.StoreShared(smemW, kb.IAdd(dst, kb.C1), kb.PackHalf2x16(w2, w3))
		}
		kb.WorkgroupBarrier()

		matA0 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemW, kSubOff, c66, ir.WMMARowMajor)
		matB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemX, kSubOff, c66, ir.WMMAColMajor)
		midC := kb.WMMAMulAdd(matA0, matB0, kb.LoadLocal(vAccC))

		matA1 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemW, kSubOff1, c66, ir.WMMARowMajor)
		matB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemX, kSubOff1, c66, ir.WMMAColMajor)
		kb.StoreLocal(vAccC, kb.WMMAMulAdd(matA1, matB1, midC))

		kb.WorkgroupBarrier()
	})

	finalC := kb.LoadLocal(vAccC)
	lane8 := kb.Shl(lane, kb.C3)
	kb.If(kb.INe(subID, kb.C0), func() {
		redBase := kb.IAdd(kb.IMul(kb.ISub(subID, kb.C1), c256), lane8)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			kb.StoreShared(smemX, kb.IAdd(redBase, kb.U32(eIdx)), kb.F32ToU32Bits(kb.WMMAExtract(finalC, eIdx)))
		}
	})
	kb.WorkgroupBarrier()

	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(wgRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	kb.If(kb.LogAnd(kb.IEq(subID, kb.C0), kb.ULt(tCol, batchT)), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			row := kb.IAdd(rmBase, kb.U32(eIdx))
			kb.If(kb.ULt(row, rows), func() {
				off0 := kb.IAdd(lane8, kb.U32(eIdx))
				s0 := kb.WMMAExtract(finalC, eIdx)
				s1 := kb.U32BitsToF32(kb.LoadShared(smemX, off0))
				s2 := kb.U32BitsToF32(kb.LoadShared(smemX, kb.IAdd(off0, c256)))
				s3 := kb.U32BitsToF32(kb.LoadShared(smemX, kb.IAdd(off0, c512)))
				val := kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), scale)
				yIdx := kb.IAdd(tOff, row)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), val))
				}, func() {
					kb.StoreF32(yAddr, yIdx, val)
				})
			})
		}
	})
	return kb.Build()
}

// MatVecQ8_0_SoA_CoopFP16V4Spec upgrades V3 with 256-col (8-block) K-tiling + 64-bit LoadVec2U32 NT
// + hoisted smemX zero-padding + 4x back-to-back WMMAs per barrier pair.
// Requires cols % 256 == 0. Grid = (ceil(Rows/16), 1, 1), localX = 128.
func MatVecQ8_0_SoA_CoopFP16V4Spec() rdna4.KernelSpec {
	const localX = 128
	kb := NewKB("MatVecQ8SoA_CoopV4", localX, matVecCoopArgTypes, matVecCoopArgOffs)

	smemX := kb.DeclareSharedU32(16 * 130)
	smemW := kb.DeclareSharedU32(16 * 130)

	vAccC := kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(5)
	cols := kb.ArgU32(6)
	scale := kb.ArgF32(7)
	accum := kb.ArgU32(8)
	batchT := kb.ArgU32(9)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c15 := kb.U32(15)
	c24 := kb.U32(24)
	c130 := kb.U32(130)
	c256 := kb.U32(256)
	c512 := kb.U32(512)

	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U64(34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	wgRowBase := kb.Shl(wgX, kb.C4)

	tLd := kb.Shr(lid, kb.C3)
	kLd := kb.BitAnd(lid, kb.C7)
	tOk := kb.ULt(tLd, batchT)
	tSafe := kb.Select(tOk, tLd, kb.C0)
	xLdBaseV4 := kb.IAdd(kb.IMul(tSafe, colsV4), kb.Shl(kLd, kb.C3))
	sxLdBase := kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C4))

	kb.If(kb.UGe(tLd, batchT), func() {
		for j := uint32(0); j < 16; j++ {
			kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j)), kb.C0)
		}
	})

	bOff := kb.Shr(lane, kb.C2)
	lane4 := kb.Shl(lane, kb.C2)
	waveRowLocal0 := kb.Shl(subID, kb.C2)
	waveRow0 := kb.IAdd(wgRowBase, waveRowLocal0)
	dstW0 := kb.IAdd(kb.IMul(waveRowLocal0, c130), lane4)

	var rowIn [4]ir.Val
	var scBase [4]ir.Val
	var qsBase [4]ir.Val
	for u := uint32(0); u < 4; u++ {
		row := kb.IAdd(waveRow0, kb.U32(u))
		rowIn[u] = kb.ULt(row, rows)
		rSafe := kb.Select(rowIn[u], row, kb.C0)
		rAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe), rowBytes))
		scBase[u] = rAddr
		qsBase[u] = kb.IAddU64(rAddr, scaleBytes)
	}

	kSubOff := kb.Shl(subID, kb.C5)

	kb.ForU32(kb.C0, nb, kb.C8, func(b0 ir.Val) {
		kb.If(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b0, kb.C3))
			for j := uint32(0); j < 8; j++ {
				v := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(j)))
				p0 := kb.PackHalf2x16(kb.Extract(v, 0), kb.Extract(v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(v, 2), kb.Extract(v, 3))
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2)), p0)
				kb.StoreShared(smemX, kb.IAdd(sxLdBase, kb.U32(j*2+1)), p1)
			}
		})

		qIdx := kb.IAdd(kb.Shl(b0, kb.C2), lane)
		scIdx := kb.IAdd(b0, bOff)
		var dVal [4]ir.Val
		var qVal [4]ir.Val
		for u := uint32(0); u < 4; u++ {
			dVal[u] = kb.Select(rowIn[u], kb.UnpackFP16Low(kb.LoadU16(scBase[u], scIdx)), kb.CF0)
			qVal[u] = kb.LoadVec2U32(qsBase[u], qIdx, ir.MemNT)
		}
		for u := uint32(0); u < 4; u++ {
			d := dVal[u]
			qw0 := kb.Extract(qVal[u], 0)
			qw1 := kb.Extract(qVal[u], 1)
			dst := kb.IAdd(dstW0, kb.U32(u*130))
			w0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C0, kb.C8)))
			w1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C8, kb.C8)))
			w2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C16, kb.C8)))
			w3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, c24, kb.C8)))
			kb.StoreShared(smemW, dst, kb.PackHalf2x16(w0, w1))
			kb.StoreShared(smemW, kb.IAdd(dst, kb.C1), kb.PackHalf2x16(w2, w3))
			w4 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C0, kb.C8)))
			w5 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C8, kb.C8)))
			w6 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C16, kb.C8)))
			w7 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, c24, kb.C8)))
			kb.StoreShared(smemW, kb.IAdd(dst, kb.C2), kb.PackHalf2x16(w4, w5))
			kb.StoreShared(smemW, kb.IAdd(dst, kb.C3), kb.PackHalf2x16(w6, w7))
		}
		kb.WorkgroupBarrier()

		curC := kb.LoadLocal(vAccC)
		for k := uint32(0); k < 4; k++ {
			off := kb.IAdd(kSubOff, kb.U32(k*8))
			matA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemW, off, c130, ir.WMMARowMajor)
			matB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemX, off, c130, ir.WMMAColMajor)
			curC = kb.WMMAMulAdd(matA, matB, curC)
		}
		kb.StoreLocal(vAccC, curC)
		kb.WorkgroupBarrier()
	})

	finalC := kb.LoadLocal(vAccC)
	lane8 := kb.Shl(lane, kb.C3)
	kb.If(kb.INe(subID, kb.C0), func() {
		redBase := kb.IAdd(kb.IMul(kb.ISub(subID, kb.C1), c256), lane8)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			kb.StoreShared(smemX, kb.IAdd(redBase, kb.U32(eIdx)), kb.F32ToU32Bits(kb.WMMAExtract(finalC, eIdx)))
		}
	})
	kb.WorkgroupBarrier()

	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(wgRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	kb.If(kb.LogAnd(kb.IEq(subID, kb.C0), kb.ULt(tCol, batchT)), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			row := kb.IAdd(rmBase, kb.U32(eIdx))
			kb.If(kb.ULt(row, rows), func() {
				off0 := kb.IAdd(lane8, kb.U32(eIdx))
				s0 := kb.WMMAExtract(finalC, eIdx)
				s1 := kb.U32BitsToF32(kb.LoadShared(smemX, off0))
				s2 := kb.U32BitsToF32(kb.LoadShared(smemX, kb.IAdd(off0, c256)))
				s3 := kb.U32BitsToF32(kb.LoadShared(smemX, kb.IAdd(off0, c512)))
				val := kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), scale)
				yIdx := kb.IAdd(tOff, row)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yAddr, yIdx, kb.FAdd(kb.LoadF32(yAddr, yIdx), val))
				}, func() {
					kb.StoreF32(yAddr, yIdx, val)
				})
			})
		}
	})
	return kb.Build()
}
