package spirv

import (
	"math"

	"github.com/sasasin/sinference/internal/gguf"
)

// BatchHitPlanEntry is a 32-byte GPU-readable descriptor for one VRAM-hit MoE expert in a batched T=1..16 verify window.
type BatchHitPlanEntry struct {
	BDAGate  uint64
	BDAUp    uint64
	BDADown  uint64
	Weight   float32
	TokenIdx uint32
}

// BatchTokenRange holds the [StartHit, EndHit) slice in the flat BatchHitPlanEntry array + SharedScale for one token t.
type BatchTokenRange struct {
	StartHit    uint32
	EndHit      uint32
	SharedScale float32
	Pad         uint32
}

// BatchMultiExpertPushConst is the push constant block for BatchMultiExpertGateUpSwiGLU & BatchMultiExpertDownAccum.
type BatchMultiExpertPushConst struct {
	PlanAddr   uint64 // array of BatchHitPlanEntry (32 bytes each)
	RangesAddr uint64 // array of BatchTokenRange (16 bytes each, indexed by t)
	XAddr      uint64 // GateUp: x[T, 2560]; DownAccum: expHid[totalHits, 640]
	OutAddr    uint64 // GateUp: expHid[totalHits, 640]; DownAccum: prevOut[T, 2560]
	LutAddr    uint64 // iq2xxs_grid, iq2s_grid, or kvalues_iq4nl
	Lut2Addr   uint64 // ksigns_iq2xs (for IQ2_XXS)
	TotalHits  uint32 // GateUp: totalHits; DownAccum: T (batch size)
	Rows       uint32 // GateUp: 640; DownAccum: 2560
	Cols       uint32 // GateUp: 2560; DownAccum: 640
	Pad        uint32
}

// MatVecBF16_BatchShader computes Y[t, row] = scale * (W_bf16[row] . X[t]) for batchT in 1..4 tokens simultaneously
// using coalesced 32-bit loads (2 BF16s per u32) + vec4 x loads + FMA!
func MatVecBF16_BatchShader(batchT int) []uint32 {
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

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U32ToU64(kb.C2))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wU32 := kb.U64ToBuf(kb.PtrBufU32, rowBase)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
		colsV4 := kb.Shr(cols, kb.C2)
		cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}

		// Each lane processes 4 elements (2 u32 BF16 words = 1 vec4 of x) per step, stride 32!
		partials := kb.ForU32AccumN(lane, colsV4, kb.C32, initAccs, func(v4Idx uint32, accs []uint32) []uint32 {
			wIdx := kb.Shl(v4Idx, kb.C1)
			w01 := kb.LoadU32(wU32, wIdx)
			w23 := kb.LoadU32(wU32, kb.IAdd(wIdx, kb.C1))
			f0 := kb.UnpackBF16Low(kb.BitAnd(w01, cFFFF))
			f1 := kb.UnpackBF16Low(kb.Shr(w01, kb.C16))
			f2 := kb.UnpackBF16Low(kb.BitAnd(w23, cFFFF))
			f3 := kb.UnpackBF16Low(kb.Shr(w23, kb.C16))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xV4Buf, xIdx)
				a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
				a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
				outAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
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

// MatVecBF16_SmallRowsBatchShader uses 1 WG (256 threads = 8 Wave32s) per output row for small-row BF16 matrices
// (hc_*_inject [4x10240], ssmAlpha/Beta [48x2560]), eliminating the 1-WG/64-CU under-occupancy bottleneck!
// Grid = (Rows, 1, 1), local_size_x = 256.
func MatVecBF16_SmallRowsBatchShader(batchT int) []uint32 {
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

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U32ToU64(kb.C2))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wU32 := kb.U64ToBuf(kb.PtrBufU32, rowBase)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
		colsV4 := kb.Shr(cols, kb.C2)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(lid, colsV4, c256, initAccs, func(v4Idx uint32, accs []uint32) []uint32 {
			wIdx := kb.Shl(v4Idx, kb.C1)
			w01 := kb.LoadU32(wU32, wIdx)
			w23 := kb.LoadU32(wU32, kb.IAdd(wIdx, kb.C1))
			f0 := kb.UnpackBF16Low(kb.BitAnd(w01, cFFFF))
			f1 := kb.UnpackBF16Low(kb.Shr(w01, kb.C16))
			f2 := kb.UnpackBF16Low(kb.BitAnd(w23, cFFFF))
			f3 := kb.UnpackBF16Low(kb.Shr(w23, kb.C16))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xV4Buf, xIdx)
				a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
				a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
				outAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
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

// MatVecF32_BatchShader computes Y[t, row] = scale * (W_f32[row] . X[t]) for batchT in 1..4 tokens simultaneously
// using 128-bit vec4 loads for both W and X + FMA!
func MatVecF32_BatchShader(batchT int) []uint32 {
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

		rowBytes := kb.IMulU64(kb.U32ToU64(cols), kb.U32ToU64(kb.C4))
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, rowBase)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
		colsV4 := kb.Shr(cols, kb.C2)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}

		partials := kb.ForU32AccumN(lane, colsV4, kb.C32, initAccs, func(v4Idx uint32, accs []uint32) []uint32 {
			wv := kb.LoadVec4F32(wV4Buf, v4Idx)
			f0 := kb.Extract(kb.TF32, wv, 0)
			f1 := kb.Extract(kb.TF32, wv, 1)
			f2 := kb.Extract(kb.TF32, wv, 2)
			f3 := kb.Extract(kb.TF32, wv, 3)

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xV4Buf, xIdx)
				a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
				a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
				outAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), rows))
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

// BatchMultiExpertGateUpSwiGLUShader fuses gate + up + SwiGLU across ALL VRAM-hit experts for ALL T tokens in ONE dispatch!
// Grid = (Rows/4, TotalHits, 1), local_size_x = 128. Supports IQ2_XXS, IQ2_S, and Q2_0 (for MTP!).
func BatchMultiExpertGateUpSwiGLUShader(gateType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	// 4 Wave32s x 44 u32s = 704 bytes LDS (holds 2 blocks of IQ2_S [41 u32], IQ2_XXS [33 u32], or 4 blocks of Q2_0 [18 u32])
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 44)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vTot := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vTot, StorageFunction)

	wgX := kb.WGIdX()
	hitIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	totalHitsPC := kb.LoadPC(6, kb.TU32)
	kb.M.Op(OpStore, vTot, totalHitsPC)
	cIndirect := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	kb.If(kb.IEq(totalHitsPC, cIndirect), func() {
		kb.M.Op(OpStore, vTot, kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64)), kb.C0))
	})
	totalHits := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, totalHits, vTot)
	rows := kb.LoadPC(7, kb.TU32)
	cols := kb.LoadPC(8, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		kb.If(kb.ULt(hitIdx, totalHits), func() {
			planAddr := kb.LoadPC(0, kb.TU64)
			planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
			planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
			xBaseAddr := kb.LoadPC(2, kb.TU64)
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
			lutAddr := kb.LoadPC(4, kb.TU64)
			lut2Addr := kb.LoadPC(5, kb.TU64)

			pBase := kb.Shl(hitIdx, kb.C2)
			gBaseAddr := kb.LoadU64(planU64, pBase)
			uBaseAddr := kb.LoadU64(planU64, kb.IAdd(pBase, kb.C1))
			tokIdx := kb.LoadU32(planU32, kb.IAdd(kb.Shl(hitIdx, kb.C3), kb.C7)) // offset 28 bytes = u32 index hitIdx*8 + 7

			xTokAddr := kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tokIdx, cols)), kb.U32ToU64(kb.C4)))
			xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xTokAddr)

			row64 := kb.U32ToU64(row)
			c44 := kb.M.ConstantU32(kb.TU32, 44)
			subBase := kb.IMul(subID, c44)

			smemU8 := func(byteOff uint32) uint32 {
				w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
				bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
				return kb.BitFieldUExtract(w, bitOff, kb.C8)
			}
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

			var gSum, uSum uint32
			if gateType == gguf.TypeQ2_0 {
				// MTP Q2_0 (64 elems/block, 18 B/block; cols=2560 -> nb=40 blocks = 720 B = 180 u32s -> 5 chunks of 8 blocks = 36 u32s!)
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				c36 := kb.M.ConstantU32(kb.TU32, 36)
				nb := kb.Shr(cols, kb.C6)
				nChunks8 := kb.Shr(nb, kb.C3) // nb / 8 (40 / 8 = 5)
				rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
				gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
				uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))

				load8 := func(wBuf, cIdx uint32) {
					wOff := kb.IMul(cIdx, c36)
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), kb.LoadU32(wBuf, kb.IAdd(wOff, lane)))
					kb.If(kb.ULt(lane, kb.C4), func() {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadU32(wBuf, kb.IAdd(wOff, kb.IAdd(lane, kb.C32))))
					})
					kb.SubgroupBarrier()
				}
				// 32 lanes = 8 blocks x 4 chunks (4 qs-bytes = 16 elems = 4 vec4s each!)
				bLocal := kb.Shr(lane, kb.C2) // 0..7
				q4 := kb.BitAnd(lane, kb.C3)  // 0..3
				bOff := kb.IMul(bLocal, c18)
				qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))
				eval8 := func(xv [4]uint32) uint32 {
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(qsOff)
					bs := kb.CF0
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
						q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
						q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
						q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
						bs = kb.FMA(q0, kb.Extract(kb.TF32, xv[k], 0), bs)
						bs = kb.FMA(q1, kb.Extract(kb.TF32, xv[k], 1), bs)
						bs = kb.FMA(q2, kb.Extract(kb.TF32, xv[k], 2), bs)
						bs = kb.FMA(q3, kb.Extract(kb.TF32, xv[k], 3), bs)
					}
					return kb.FMul(d, bs)
				}

				accs := kb.ForU32AccumN(kb.C0, nChunks8, kb.C1, []uint32{kb.CF0, kb.CF0}, func(cIdx uint32, a []uint32) []uint32 {
					bGlob := kb.IAdd(kb.Shl(cIdx, kb.C3), bLocal)
					xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C4), kb.Shl(q4, kb.C2))
					var xv [4]uint32
					for k := uint32(0); k < 4; k++ {
						xv[k] = kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, k)))
					}
					load8(gU32, cIdx)
					gAcc := kb.FAdd(a[0], eval8(xv))
					load8(uU32, cIdx)
					uAcc := kb.FAdd(a[1], eval8(xv))
					return []uint32{gAcc, uAcc}
				})
				gSum = kb.SubgroupFAdd(accs[0])
				uSum = kb.SubgroupFAdd(accs[1])
			} else {
				nb := kb.Shr(cols, kb.C8)
				nPairs := kb.Shr(nb, kb.C1)
				ib32 := kb.Shr(lane, kb.C2)
				l := kb.BitAnd(lane, kb.C3)
				xLaneV4 := kb.Shl(lane, kb.C1)

				var pairWords, blkBytes uint32
				if gateType == gguf.TypeIQ2_XXS {
					pairWords, blkBytes = 33, 66
				} else {
					pairWords, blkBytes = 41, 82
				}
				cPairW := kb.M.ConstantU32(kb.TU32, pairWords)
				cRemW := kb.M.ConstantU32(kb.TU32, pairWords-32)
				cBlkB := kb.M.ConstantU32(kb.TU32, blkBytes)

				rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(cBlkB))
				gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
				uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))
				gridU32Buf := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
				signsBuf := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)
				cSignBit := kb.M.ConstantU32(kb.TU32, 0x80000000)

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
					// Pure 32-bit grid loads + IEEE754 sign-bit XOR (zero 64-bit shifts, zero Select/FNeg!)
					gIdx2 := kb.Shl(gIdx, kb.C1)
					gLo := kb.LoadU32(gridU32Buf, gIdx2)
					gHi := kb.LoadU32(gridU32Buf, kb.IAdd(gIdx2, kb.C1))
					s8 := kb.CF0
					for j := uint32(0); j < 8; j++ {
						gw := gLo
						xv := xv0
						if j >= 4 {
							gw = gHi
							xv = xv1
						}
						magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, (j&3)*8), kb.C8))
						// Sign bit j -> bit 31 via shift left by (31 - j) & 0x80000000
						sBit := kb.BitAnd(kb.Shl(sgn, kb.M.ConstantU32(kb.TU32, 31-j)), cSignBit)
						sm := kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit))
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
				gSum = kb.SubgroupFAdd(accs[0])
				uSum = kb.SubgroupFAdd(accs[1])
			}

			kb.If(kb.IEq(lane, kb.C0), func() {
				outIdx := kb.IAdd(kb.IMul(hitIdx, rows), row)
				kb.StoreF32(outBuf, outIdx, kb.FMul(kb.SiLU(gSum), uSum))
			})
		})
	})
	return kb.EndMain()
}

// BatchMultiExpertDownAccumShader computes for each token t = WGIdY:
//   prevOut[t, row] = ranges[t].SharedScale * prevOut[t, row] + sum_{h=start..end-1} weight[h] * (down_h @ expHid[h])[row]
// in ONE SINGLE DISPATCH across all T tokens! Grid = (Rows/4, T, 1), local_size_x = 128.
func BatchMultiExpertDownAccumShader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 112)
	smemLut, ptrSmemLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	wgX := kb.WGIdX()
	tokIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	batchT := kb.LoadPC(6, kb.TU32)
	rows := kb.LoadPC(7, kb.TU32)
	cols := kb.LoadPC(8, kb.TU32)

	if downType == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(4, kb.TU64))
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSmemLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(row, rows), func() {
		kb.If(kb.ULt(tokIdx, batchT), func() {
			planAddr := kb.LoadPC(0, kb.TU64)
			rangesAddr := kb.LoadPC(1, kb.TU64)
			planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
			planF32 := kb.U64ToBuf(kb.PtrBufF32, planAddr)
			rangesU32 := kb.U64ToBuf(kb.PtrBufU32, rangesAddr)
			rangesF32 := kb.U64ToBuf(kb.PtrBufF32, rangesAddr)
			hidBaseAddr := kb.LoadPC(2, kb.TU64)
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
			row64 := kb.U32ToU64(row)
			c112 := kb.M.ConstantU32(kb.TU32, 112)
			subBase := kb.IMul(subID, c112)

			rBase := kb.Shl(tokIdx, kb.C2) // 4 u32s per BatchTokenRange
			startHit := kb.LoadU32(rangesU32, rBase)
			endHit := kb.LoadU32(rangesU32, kb.IAdd(rBase, kb.C1))
			shScale := kb.LoadF32(rangesF32, kb.IAdd(rBase, kb.C2))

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

			totalAcc := kb.ForU32Accum(startHit, endHit, kb.C1, kb.CF0, func(h, accH uint32) uint32 {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)

				var dotPart uint32
				switch downType {
				case gguf.TypeIQ4_NL:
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

					nChunks := kb.Shl(nb, kb.C2)
					dotPart = kb.ForU32Accum(lane, nChunks, kb.C32, kb.CF0, func(c, acc uint32) uint32 {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IMul(b, c18)
						d := kb.UnpackFP16Low(smemU16(bOff))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
						xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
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
					c18 := kb.M.ConstantU32(kb.TU32, 18)
					nb := kb.Shr(cols, kb.C6)
					rowBytesU32 := kb.IMul(nb, c18)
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
						bOff := kb.IMul(b, c18)
						d := kb.UnpackFP16Low(smemU16(bOff))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
						xBaseV4 := kb.IAdd(kb.Shl(b, kb.C4), kb.Shl(q4, kb.C2))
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
				outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
				prev := kb.LoadF32(outBuf, outIdx)
				kb.StoreF32(outBuf, outIdx, kb.FMA(shScale, prev, sum))
			})
		})
	})
	return kb.EndMain()
}

// HCWriteNormBatchPushConst extends HCWriteNormPushConst with dynamic ESPFlagAddr (zero CB re-recording for ESP!).
type HCWriteNormBatchPushConst struct {
	RAddr       uint64 // [T, 4, 2560] F32
	XNAddr      uint64 // [T, 4, 2560] F32
	NormWAddr   uint64 // [4, 2560] F32
	PrevOutAddr uint64 // [T, 2560] F32
	PrevInjAddr uint64  // 32: [T, 4] F32
	ESPDirAddr  uint64  // 40: [2560] F32 unit vector
	ESPFlagAddr uint64  // 48: pointer to uint32 (0=off, 1=project, 2=add) in ReBAR
	D           uint32  // 56: 2560
	HasPrev     uint32  // 60: bit 0 = flush PrevOut, bit 1 (2) = add CPUMissAddr, bit 2 (4) = dynamic check MoEHdrAddr[3]!=0!
	DoNorm      uint32  // 64: 0 or 1
	ESPScale    float32 // 68
	CPUMissAddr uint64  // 72: optional [T, 2560] F32 CPU miss buffer in HOST_CACHED GTT
	MoEHdrAddr  uint64  // 80: optional [16] u32 MegaMoEHeader in VRAM (used when HasPrev & 4 != 0)
}

// HCWriteNormBatchShader runs Grid=(4, T, 1), local_size_x=256.
// Fuses optional CPUMiss add + residual writeback + dynamic in-register ESP ablation + RMSNorm across all T tokens!
func HCWriteNormBatchShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
		PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68, 72, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	kb.BeginMain(localX)

	vAddMiss := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vAddMiss, StorageFunction)
	kb.M.Op(OpStore, vAddMiss, kb.C0)

	c := kb.WGIdX()   // stream 0..3
	tok := kb.WGIdY() // token 0..T-1
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	xnV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	nwV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	prevOutV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	prevInjBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	espV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(5, kb.TU64))
	espFlagAddr := kb.LoadPC(6, kb.TU64)

	D := kb.LoadPC(7, kb.TU32)
	hasPrev := kb.LoadPC(8, kb.TU32)
	doNorm := kb.LoadPC(9, kb.TU32)
	espScale := kb.LoadPC(10, kb.TF32)
	cpuMissAddr := kb.LoadPC(11, kb.TU64)
	moeHdrAddr := kb.LoadPC(12, kb.TU64)

	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	dV4 := kb.Shr(D, kb.C2)      // 640
	hcdV4 := kb.Shl(dV4, kb.C2)  // 2560
	nwOffV4 := kb.IMul(c, dV4)
	tokROffV4 := kb.IAdd(kb.IMul(tok, hcdV4), nwOffV4)
	tokPOffV4 := kb.IMul(tok, dV4)
	tokInjIdx := kb.IAdd(kb.Shl(tok, kb.C2), c)

	wgSum := func(val uint32) uint32 {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	v4Comp := func(a, b, c, d uint32) uint32 {
		v := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v, a, b, c, d)
		return v
	}

	kb.If(kb.INe(kb.BitAnd(hasPrev, kb.C1), kb.C0), func() {
		inj := kb.LoadF32(prevInjBuf, tokInjIdx)
		sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
		kb.M.Op(OpStore, vAddMiss, kb.Select(kb.TU32, kb.INe(kb.BitAnd(hasPrev, kb.C2), kb.C0), kb.C1, kb.C0))
		kb.If(kb.INe(kb.BitAnd(hasPrev, kb.C4), kb.C0), func() {
			hdrU32 := kb.U64ToBuf(kb.PtrBufU32, moeHdrAddr)
			mc := kb.LoadU32(hdrU32, kb.C3)
			kb.M.Op(OpStore, vAddMiss, kb.Select(kb.TU32, kb.INe(mc, kb.C0), kb.C1, kb.C0))
		})
		addMissU := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, addMissU, vAddMiss)
		addMiss := kb.INe(addMissU, kb.C0)
		kb.IfElse(addMiss, func() {
			cpuMissV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, cpuMissAddr)
			cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
			kb.ForU32(lid, dV4, c256, func(d uint32) {
				idx := kb.IAdd(tokROffV4, d)
				pIdx := kb.IAdd(tokPOffV4, d)
				rv := kb.LoadVec4F32(rV4Buf, idx)
				pv0 := kb.LoadVec4F32(prevOutV4Buf, pIdx)
				mv := kb.LoadVec4F32MakeVis(cpuMissV4Buf, pIdx, cScopeDev)
				o0 := kb.FMA(kb.FAdd(kb.Extract(kb.TF32, pv0, 0), kb.Extract(kb.TF32, mv, 0)), sc, kb.Extract(kb.TF32, rv, 0))
				o1 := kb.FMA(kb.FAdd(kb.Extract(kb.TF32, pv0, 1), kb.Extract(kb.TF32, mv, 1)), sc, kb.Extract(kb.TF32, rv, 1))
				o2 := kb.FMA(kb.FAdd(kb.Extract(kb.TF32, pv0, 2), kb.Extract(kb.TF32, mv, 2)), sc, kb.Extract(kb.TF32, rv, 2))
				o3 := kb.FMA(kb.FAdd(kb.Extract(kb.TF32, pv0, 3), kb.Extract(kb.TF32, mv, 3)), sc, kb.Extract(kb.TF32, rv, 3))
				kb.StoreVec4F32(rV4Buf, idx, v4Comp(o0, o1, o2, o3))
			})
		}, func() {
			kb.ForU32(lid, dV4, c256, func(d uint32) {
				idx := kb.IAdd(tokROffV4, d)
				rv := kb.LoadVec4F32(rV4Buf, idx)
				pv := kb.LoadVec4F32(prevOutV4Buf, kb.IAdd(tokPOffV4, d))
				o0 := kb.FMA(kb.Extract(kb.TF32, pv, 0), sc, kb.Extract(kb.TF32, rv, 0))
				o1 := kb.FMA(kb.Extract(kb.TF32, pv, 1), sc, kb.Extract(kb.TF32, rv, 1))
				o2 := kb.FMA(kb.Extract(kb.TF32, pv, 2), sc, kb.Extract(kb.TF32, rv, 2))
				o3 := kb.FMA(kb.Extract(kb.TF32, pv, 3), sc, kb.Extract(kb.TF32, rv, 3))
				kb.StoreVec4F32(rV4Buf, idx, v4Comp(o0, o1, o2, o3))
			})
		})
	})

	kb.If(kb.INe(kb.F32ToU32Bits(espScale), kb.C0), func() {
		espFlag := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, espFlagAddr), kb.C0)
		kb.If(kb.INe(espFlag, kb.C0), func() {
			partDot := kb.ForU32Accum(lid, dV4, c256, kb.CF0, func(d, acc uint32) uint32 {
				rv := kb.LoadVec4F32(rV4Buf, kb.IAdd(tokROffV4, d))
				vv := kb.LoadVec4F32(espV4Buf, d)
				a := kb.FMA(kb.Extract(kb.TF32, rv, 0), kb.Extract(kb.TF32, vv, 0), acc)
				a = kb.FMA(kb.Extract(kb.TF32, rv, 1), kb.Extract(kb.TF32, vv, 1), a)
				a = kb.FMA(kb.Extract(kb.TF32, rv, 2), kb.Extract(kb.TF32, vv, 2), a)
				return kb.FMA(kb.Extract(kb.TF32, rv, 3), kb.Extract(kb.TF32, vv, 3), a)
			})
			dot := wgSum(partDot)
			projCoeff := kb.FMul(espScale, dot)
			addCoeff := kb.FSub(kb.CF0, espScale)
			coeff := kb.Select(kb.TF32, kb.IEq(espFlag, kb.C2), addCoeff, projCoeff)
			kb.ForU32(lid, dV4, c256, func(d uint32) {
				idx := kb.IAdd(tokROffV4, d)
				rv := kb.LoadVec4F32(rV4Buf, idx)
				vv := kb.LoadVec4F32(espV4Buf, d)
				o0 := kb.FSub(kb.Extract(kb.TF32, rv, 0), kb.FMul(coeff, kb.Extract(kb.TF32, vv, 0)))
				o1 := kb.FSub(kb.Extract(kb.TF32, rv, 1), kb.FMul(coeff, kb.Extract(kb.TF32, vv, 1)))
				o2 := kb.FSub(kb.Extract(kb.TF32, rv, 2), kb.FMul(coeff, kb.Extract(kb.TF32, vv, 2)))
				o3 := kb.FSub(kb.Extract(kb.TF32, rv, 3), kb.FMul(coeff, kb.Extract(kb.TF32, vv, 3)))
				kb.StoreVec4F32(rV4Buf, idx, v4Comp(o0, o1, o2, o3))
			})
		})
	})

	kb.If(kb.INe(doNorm, kb.C0), func() {
		partSq := kb.ForU32Accum(lid, dV4, c256, kb.CF0, func(d, acc uint32) uint32 {
			rv := kb.LoadVec4F32(rV4Buf, kb.IAdd(tokROffV4, d))
			x0 := kb.Extract(kb.TF32, rv, 0)
			x1 := kb.Extract(kb.TF32, rv, 1)
			x2 := kb.Extract(kb.TF32, rv, 2)
			x3 := kb.Extract(kb.TF32, rv, 3)
			a := kb.FMA(x0, x0, acc)
			a = kb.FMA(x1, x1, a)
			a = kb.FMA(x2, x2, a)
			return kb.FMA(x3, x3, a)
		})
		sumSq := wgSum(partSq)
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, kb.U32ToF32(D)), cfEps)))
		kb.ForU32(lid, dV4, c256, func(d uint32) {
			idx := kb.IAdd(tokROffV4, d)
			rv := kb.LoadVec4F32(rV4Buf, idx)
			wv := kb.LoadVec4F32(nwV4Buf, kb.IAdd(nwOffV4, d))
			o0 := kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, 0), kb.Extract(kb.TF32, wv, 0)), rs)
			o1 := kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, 1), kb.Extract(kb.TF32, wv, 1)), rs)
			o2 := kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, 2), kb.Extract(kb.TF32, wv, 2)), rs)
			o3 := kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, 3), kb.Extract(kb.TF32, wv, 3)), rs)
			kb.StoreVec4F32(xnV4Buf, idx, v4Comp(o0, o1, o2, o3))
		})
	})

	return kb.EndMain()
}

// HCMixUpBatchShader computes C[t, d] = 0.25 * sum_{c=0..3} A[t, c*D+d] * sigmoid(B[t, c*D+d]).
// Grid = (ceil(D/128), T, 1), local_size_x = 128.
func HCMixUpBatchShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	d := kb.GIdX()
	tok := kb.WGIdY()
	D := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(d, D), func() {
		xnBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		upBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		hcd := kb.Shl(D, kb.C2)
		tBase := kb.IMul(tok, hcd)
		acc := kb.CF0
		for c := uint32(0); c < 4; c++ {
			idx := kb.IAdd(tBase, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, c), D), d))
			acc = kb.FMA(kb.LoadF32(xnBuf, idx), kb.Sigmoid(kb.LoadF32(upBuf, idx)), acc)
		}
		kb.StoreF32(xBuf, kb.IAdd(kb.IMul(tok, D), d), kb.FMul(acc, kb.CFQuarter))
	})
	return kb.EndMain()
}

// GDNConvBatchPushConst is for GDNConvBatchShader & GDNConvCommitShader.
type GDNConvBatchPushConst struct {
	QKVInAddr  uint64 // [T, 10240] F32 raw qkv
	QKVOutAddr uint64 // [T, 10240] F32 conv+silu output
	HistAddr   uint64 // [3, 10240] F32 history [t-3, t-2, t-1]
	WeightAddr uint64 // [10240, 4] F32 ssm_conv1d
	Channels   uint32 // 10240
	BatchT     uint32 // number of tokens T (or acceptedK for Commit)
	UpdateHist uint32 // 1 = update HistAddr in-place (T==1 fast path), 0 = read-only HistAddr (deferred commit)
	Pad        uint32
}

// GDNConvBatchShader computes causal 4-tap depthwise Conv1D + SiLU for T tokens in 1 dispatch!
// Grid = (10240/128, 1, 1), local_size_x = 128.
func GDNConvBatchShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vH0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH0, StorageFunction)
	vH1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH1, StorageFunction)
	vH2 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH2, StorageFunction)

	ch := kb.GIdX()
	C := kb.LoadPC(4, kb.TU32)
	T := kb.LoadPC(5, kb.TU32)
	upd := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		kb.M.Op(OpStore, vH0, kb.LoadF32(histBuf, i0))
		kb.M.Op(OpStore, vH1, kb.LoadF32(histBuf, i1))
		kb.M.Op(OpStore, vH2, kb.LoadF32(histBuf, i2))

		wb := kb.Shl(ch, kb.C2)
		w0 := kb.LoadF32(wBuf, wb)
		w1 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1))
		w2 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2))
		w3 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3))

		kb.ForU32(kb.C0, T, kb.C1, func(t uint32) {
			idx := kb.IAdd(kb.IMul(t, C), ch)
			x := kb.LoadF32(inBuf, idx)
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)

			v := kb.FMul(w0, h0)
			v = kb.FMA(w1, h1, v)
			v = kb.FMA(w2, h2, v)
			v = kb.FMA(w3, x, v)
			kb.StoreF32(outBuf, idx, kb.SiLU(v))

			kb.M.Op(OpStore, vH0, h1)
			kb.M.Op(OpStore, vH1, h2)
			kb.M.Op(OpStore, vH2, x)
		})

		kb.If(kb.INe(upd, kb.C0), func() {
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)
			kb.StoreF32(histBuf, i0, h0)
			kb.StoreF32(histBuf, i1, h1)
			kb.StoreF32(histBuf, i2, h2)
		})
	})
	return kb.EndMain()
}

// GDNConvCommitShader shifts HistAddr by BatchT=acceptedK tokens from QKVInAddr[0..acceptedK-1].
// Grid = (10240/128, 1, 1), local_size_x = 128.
func GDNConvCommitShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vH0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH0, StorageFunction)
	vH1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH1, StorageFunction)
	vH2 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH2, StorageFunction)

	ch := kb.GIdX()
	C := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)

	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		kb.M.Op(OpStore, vH0, kb.LoadF32(histBuf, i0))
		kb.M.Op(OpStore, vH1, kb.LoadF32(histBuf, i1))
		kb.M.Op(OpStore, vH2, kb.LoadF32(histBuf, i2))

		kb.ForU32(kb.C0, K, kb.C1, func(t uint32) {
			x := kb.LoadF32(inBuf, kb.IAdd(kb.IMul(t, C), ch))
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)
			kb.M.Op(OpStore, vH0, h1)
			kb.M.Op(OpStore, vH1, h2)
			kb.M.Op(OpStore, vH2, x)
		})

		h0 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, h0, vH0)
		h1 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, h1, vH1)
		h2 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, h2, vH2)
		kb.StoreF32(histBuf, i0, h0)
		kb.StoreF32(histBuf, i1, h1)
		kb.StoreF32(histBuf, i2, h2)
	})
	return kb.EndMain()
}

// GDNL2NormBatchShader normalizes 32 heads x T tokens at QKVOutAddr[t*10240 + h*128 ..].
// Grid = (32, T, 1), local_size_x = 128.
func GDNL2NormBatchShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 12}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	h := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	idx := kb.IAdd(kb.IMul(tok, c10240), kb.IAdd(kb.Shl(h, kb.C7), lid))
	v := kb.LoadF32(buf, idx)
	sq := kb.SubgroupFAdd(kb.FMul(v, v))
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, sq) })
	kb.WorkgroupBarrier()
	tot := kb.FAdd(
		kb.FAdd(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1)),
		kb.FAdd(kb.LoadSharedF32(smem, ptrSmem, kb.C2), kb.LoadSharedF32(smem, ptrSmem, kb.C3)),
	)
	inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, kb.M.ConstantF32(kb.TF32, 1e-6))))
	kb.StoreF32(buf, idx, kb.FMul(v, inv))
	return kb.EndMain()
}

// GDNRecurrenceBatchPushConst is for GDNRecurrenceBatchShader & GDNStateCommitShader.
// When BatchT == 1 and CommitMode == 1, updates StateAddr in-place (zero overhead).
// When BatchT > 1 (speculative verify), reads StateAddr (read-only!), writes final S_T to WorkStateAddr,
// and logs per-step rank-1 updates (g_t, k_t[128], delta_t[128]) into LogAddr ([T, 48, 257] F32 = 49.3 KB/step/layer)!
// After verification knows exact acceptedK in [1..T], GDNStateCommitShader replays 0..acceptedK-1 onto StateAddr!
type GDNRecurrenceBatchPushConst struct {
	QKVAddr       uint64 // [T, 10240] F32
	ZAddr         uint64 // [T, 6144] F32
	AlphaAddr     uint64 // [T, 48] F32
	BetaAddr      uint64 // [T, 48] F32
	DtBiasAddr    uint64 // [48] F32
	SSMAAdr       uint64 // [48] F32
	NormWAddr     uint64 // [128] F32
	StateAddr     uint64 // [48, 128, 128] F32 committed state
	WorkStateAddr uint64 // [48, 128, 128] F32 scratch state (may == StateAddr when T==1)
	LogAddr       uint64 // [T, 48, 257] F32: [0]=gt, [1..128]=k, [129..256]=delta (unused when CommitMode==1)
	OutAddr       uint64 // [T, 6144] F32
	BatchT        uint32 // T (or acceptedK for CommitShader)
	CommitMode    uint32 // 1 = write directly into StateAddr (T==1), 0 = read StateAddr -> write WorkStateAddr + log
}

// GDNRecurrenceBatchShader executes all 48 value heads across T tokens causally in ONE dispatch!
// REGISTER-RESIDENT 512-THREAD DESIGN (48 WGs x 512 threads = 4 ki-strips x 128 vi):
// Each thread holds 32 floats of S[kStrip*32 + 0..31, vi] in 32 flat VGPRs!
// S is loaded from VRAM ONCE before the T-loop (3.0 MB total) and NEVER touches VRAM during t=0..T-1!
// On CommitMode==1 (T==1): writes S back ONCE. On CommitMode==0 (T>1 speculative): ZERO S writes, only 49 KB log!
func GDNRecurrenceBatchShader() []uint32 {
	const localX = 512 // 4 ki-strips x 128 vi
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemQ, ptrSQ := kb.DeclareWorkgroupF32(128)
	smemK, ptrSK := kb.DeclareWorkgroupF32(128)
	smemStrip, ptrSStrip := kb.DeclareWorkgroupF32(512) // 4 strips x 128 vi reduction
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4)       // 4 Wave32s for strip-0 RMSNorm
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	// 32 register-resident state variables per thread (promoted to 32 flat VGPRs by ACO!)
	var vS [32]uint32
	for j := 0; j < 32; j++ {
		vS[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vS[j], StorageFunction)
	}

	vh := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	vi := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127)) // 0..127
	kStrip := kb.Shr(lid, kb.C7)                         // 0..3
	subInStrip := kb.Shr(vi, kb.C5)                      // 0..3

	qkvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	zBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	alphaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	betaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	dtBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	normBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	stateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	logBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(9, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(10, kb.TU64))
	batchT := kb.LoadPC(11, kb.TU32)
	commitMode := kb.LoadPC(12, kb.TU32)

	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c129 := kb.M.ConstantU32(kb.TU32, 129)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c384 := kb.M.ConstantU32(kb.TU32, 384)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)
	c4096 := kb.M.ConstantU32(kb.TU32, 4096)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c16384 := kb.M.ConstantU32(kb.TU32, 16384)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cf20 := kb.M.ConstantF32(kb.TF32, 20.0)
	cfInvSqrt128 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(128.0)))
	cf128 := kb.M.ConstantF32(kb.TF32, 128.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

	qh := kb.BitAnd(vh, c15)
	qhBase := kb.Shl(qh, kb.C7)
	vhOff := kb.Shl(vh, kb.C7)
	sBase := kb.IMul(vh, c16384)
	kOff := kb.Shl(kStrip, kb.C5) // kStrip * 32
	dtBias := kb.LoadF32(dtBuf, vh)
	ssmA := kb.LoadF32(aBuf, vh)
	normW := kb.LoadF32(normBuf, vi)

	// Load 32 state elements into VGPRs ONCE for all T tokens!
	for j := uint32(0); j < 32; j++ {
		ki := kb.IAdd(kOff, kb.M.ConstantU32(kb.TU32, j))
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		kb.M.Op(OpStore, vS[j], kb.LoadF32(stateBuf, sIdx))
	}

	isStrip0 := kb.IEq(kStrip, kb.C0)

	kb.ForU32(kb.C0, batchT, kb.C1, func(t uint32) {
		qkvTBase := kb.IMul(t, c10240)
		zTBase := kb.IMul(t, c6144)
		abIdx := kb.IAdd(kb.IMul(t, c48), vh)

		kb.If(isStrip0, func() {
			kb.StoreSharedF32(smemQ, ptrSQ, vi, kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(qhBase, vi))))
			kb.StoreSharedF32(smemK, ptrSK, vi, kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(c2048, kb.IAdd(qhBase, vi)))))
		})
		kb.WorkgroupBarrier()

		u := kb.FAdd(kb.LoadF32(alphaBuf, abIdx), dtBias)
		sp := kb.Select(kb.TF32, kb.FGt(u, cf20), u, kb.Log(kb.FAdd(kb.CF1, kb.Exp(u))))
		gt := kb.Exp(kb.FMul(sp, ssmA))
		bt := kb.Sigmoid(kb.LoadF32(betaBuf, abIdx))
		vVal := kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(c4096, kb.IAdd(vhOff, vi))))

		// Pass 1 (in registers!): partial kv across 32 ki rows
		kvPart := kb.CF0
		for j := uint32(0); j < 32; j++ {
			sv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, sv, vS[j])
			ki := kb.IAdd(kOff, kb.M.ConstantU32(kb.TU32, j))
			kvPart = kb.FMA(sv, kb.LoadSharedF32(smemK, ptrSK, ki), kvPart)
		}
		kb.StoreSharedF32(smemStrip, ptrSStrip, lid, kvPart)
		kb.WorkgroupBarrier()

		kv0 := kb.LoadSharedF32(smemStrip, ptrSStrip, vi)
		kv1 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c128, vi))
		kv2 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c256, vi))
		kv3 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c384, vi))
		kv := kb.FAdd(kb.FAdd(kv0, kv1), kb.FAdd(kv2, kv3))
		delta := kb.FMul(kb.FSub(vVal, kb.FMul(gt, kv)), bt)

		// Log (gt, k[128], delta[128]) on strip 0 when deferred speculative verify
		kb.If(kb.IEq(commitMode, kb.C0), func() {
			kb.If(isStrip0, func() {
				logBase := kb.IMul(kb.IAdd(kb.IMul(t, c48), vh), c257)
				kb.If(kb.IEq(vi, kb.C0), func() {
					kb.StoreF32(logBuf, logBase, gt)
				})
				kb.StoreF32(logBuf, kb.IAdd(logBase, kb.IAdd(kb.C1, vi)), kb.LoadSharedF32(smemK, ptrSK, vi))
				kb.StoreF32(logBuf, kb.IAdd(logBase, kb.IAdd(c129, vi)), delta)
			})
		})

		// Pass 2 (in registers!): S_new = gt*S + k*delta; oPart = sum S_new * q
		oPart := kb.CF0
		for j := uint32(0); j < 32; j++ {
			sv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, sv, vS[j])
			ki := kb.IAdd(kOff, kb.M.ConstantU32(kb.TU32, j))
			kvElem := kb.LoadSharedF32(smemK, ptrSK, ki)
			qvElem := kb.LoadSharedF32(smemQ, ptrSQ, ki)
			nv := kb.FMA(kvElem, delta, kb.FMul(gt, sv))
			kb.M.Op(OpStore, vS[j], nv)
			oPart = kb.FMA(nv, qvElem, oPart)
		}
		kb.WorkgroupBarrier()
		kb.StoreSharedF32(smemStrip, ptrSStrip, lid, oPart)
		kb.WorkgroupBarrier()

		// Strip 0 reduces oRaw, computes 128-dim RMSNorm + sigmoid(z) gate, writes outBuf!
		kb.If(isStrip0, func() {
			o0 := kb.LoadSharedF32(smemStrip, ptrSStrip, vi)
			o1 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c128, vi))
			o2 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c256, vi))
			o3 := kb.LoadSharedF32(smemStrip, ptrSStrip, kb.IAdd(c384, vi))
			oScaled := kb.FMul(kb.FAdd(kb.FAdd(o0, o1), kb.FAdd(o2, o3)), cfInvSqrt128)
			sq := kb.SubgroupFAdd(kb.FMul(oScaled, oScaled))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subInStrip, sq) })
			kb.StoreSharedF32(smemStrip, ptrSStrip, vi, oScaled) // keep oScaled safe across barrier
		})
		kb.WorkgroupBarrier()
		kb.If(isStrip0, func() {
			totSq := kb.FAdd(
				kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1)),
				kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3)),
			)
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, cf128), cfEps)))
			oScaled := kb.LoadSharedF32(smemStrip, ptrSStrip, vi)
			oNorm := kb.FMul(kb.FMul(oScaled, normW), invRMS)
			outIdx := kb.IAdd(zTBase, kb.IAdd(vhOff, vi))
			kb.StoreF32(outBuf, outIdx, kb.FMul(oNorm, kb.Sigmoid(kb.LoadF32(zBuf, outIdx))))
		})
		kb.WorkgroupBarrier()
	})

	// Write 32 state elements back to VRAM ONCE only if CommitMode != 0!
	kb.If(kb.INe(commitMode, kb.C0), func() {
		for j := uint32(0); j < 32; j++ {
			sv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, sv, vS[j])
			ki := kb.IAdd(kOff, kb.M.ConstantU32(kb.TU32, j))
			sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
			kb.StoreF32(stateBuf, sIdx, sv)
		}
	})
	return kb.EndMain()
}

// GDNStateCommitShader replays exact acceptedK (1..16) rank-1 updates from LogAddr onto StateAddr!
// V2: Grid = (48, 4, 1), local_size_x = 128 (4 WGs/head x 32 ki rows/WG = 192 WGs saturating all 64 CUs!).
// Loads all acceptedK (g, k[wgY*32..+31], delta[0..127]) ONCE into 10.3 KB LDS, then reads & writes each
// global State[vh, ki, vi] element ONLY ONCE (12x less VRAM traffic for WideSuffix acceptedK=12!).
func GDNStateCommitShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	smemK, ptrSK := kb.DeclareWorkgroupF32(16 * 32)  // 2,048 B
	smemD, ptrSD := kb.DeclareWorkgroupF32(16 * 128) // 8,192 B
	smemG, ptrSG := kb.DeclareWorkgroupF32(16)       // 64 B (Total = 10,304 B LDS!)
	kb.BeginMain(localX)

	vh := kb.WGIdX()
	strip := kb.WGIdY() // 0..3 -> kiBase = strip * 32
	vi := kb.LocalIdx()
	stateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	logBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	acceptedK := kb.LoadPC(2, kb.TU32)

	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c129 := kb.M.ConstantU32(kb.TU32, 129)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c16384 := kb.M.ConstantU32(kb.TU32, 16384)
	sBase := kb.IMul(vh, c16384)
	kiBase := kb.Shl(strip, kb.C5) // strip * 32

	// 1. Load all acceptedK rank-1 update vectors into LDS ONCE!
	kb.ForU32DontUnroll(kb.C0, acceptedK, kb.C1, func(t uint32) {
		logBase := kb.IMul(kb.IAdd(kb.IMul(t, c48), vh), c257)
		kb.If(kb.IEq(vi, kb.C0), func() {
			kb.StoreSharedF32(smemG, ptrSG, t, kb.LoadF32(logBuf, logBase))
		})
		kb.If(kb.ULt(vi, kb.C32), func() {
			kVal := kb.LoadF32(logBuf, kb.IAdd(logBase, kb.IAdd(kb.C1, kb.IAdd(kiBase, vi))))
			kb.StoreSharedF32(smemK, ptrSK, kb.IAdd(kb.Shl(t, kb.C5), vi), kVal)
		})
		dVal := kb.LoadF32(logBuf, kb.IAdd(logBase, kb.IAdd(c129, vi)))
		kb.StoreSharedF32(smemD, ptrSD, kb.IAdd(kb.Shl(t, kb.C7), vi), dVal)
	})
	kb.WorkgroupBarrier()

	// 2. Stream each of our 32 state rows ONCE: load sv -> apply all acceptedK updates in register -> store sv!
	kb.ForU32DontUnroll(kb.C0, kb.C32, kb.C1, func(r uint32) {
		ki := kb.IAdd(kiBase, r)
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		sv0 := kb.LoadF32(stateBuf, sIdx)
		sv := kb.ForU32Accum(kb.C0, acceptedK, kb.C1, sv0, func(t, cur uint32) uint32 {
			gt := kb.LoadSharedF32(smemG, ptrSG, t)
			kt := kb.LoadSharedF32(smemK, ptrSK, kb.IAdd(kb.Shl(t, kb.C5), r))
			dt := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(kb.Shl(t, kb.C7), vi))
			return kb.FMA(kt, dt, kb.FMul(gt, cur))
		})
		kb.StoreF32(stateBuf, sIdx, sv)
	})
	return kb.EndMain()
}

// QSANormRoPEKVBatchPushConst is for QSANormRoPEKVBatchShader (Grid = (26, T, 1)).
type QSANormRoPEKVBatchPushConst struct {
	QFullAddr       uint64 // [T, 24 * 512] F32
	KInAddr         uint64 // [T, 2 * 256] F32
	VInAddr         uint64 // [T, 2 * 256] F32
	QNormWAddr      uint64 // [256] F32
	KNormWAddr      uint64 // [256] F32
	KCacheAddr      uint64 // [ResidentCells * 2 * 256] int8 (or Q4_0)
	VCacheAddr      uint64 // [ResidentCells * 2 * 256] int8 (or Q4_0)
	KScaleAddr      uint64 // [ResidentCells * 2] F32 (or Q4_0 packed FP16)
	VScaleAddr      uint64 // [ResidentCells * 2] F32 (or Q4_0 packed FP16)
	BasePos         uint32 // token position of t=0 (or 0xFFFFFFFF to load from BasePosPtr!)
	ResidentCells   uint32 // ring size for slot = (BasePos + t) % ResidentCells (fallback when PageToSlotAddr==0)
	BasePosPtr      uint64 // optional BDA to uint32 live BasePos (for pre-recorded SIMULTANEOUS_USE MTP CB!)
	PageToSlotAddr  uint64 // optional BDA to [maxPages] u32 logicalPage -> VRAM vPage slot (SysRAM KV Streaming!)
	RoPEInvFreqAddr uint64  // optional BDA to [32] F32 YaRN inv_freq table (0 = unscaled freq_base=1e7)
	RoPEMScale      float32 // optional YaRN mscale (0 = 1.0)
	KVFlags         uint32  // bit 0: paged [vPage][kvh][4][256] layout; bits 1..2: quant mode (0=INT8, 1=K8V4, 2=Q4_0)
	Pos3DAddr       uint64  // optional BDA to [T*3] u32 3D Interleaved M-RoPE (posT, posH, posW); 0 = 1D RoPE at BasePos+t
}

// QSANormRoPEKVBatchShader applies Norm + partial NEOX RoPE (+ optional YaRN / 3D M-RoPE) + INT8 KV write across all T tokens in 1 dispatch!
// Grid = (26, T, 1), local_size_x = 256.
func QSANormRoPEKVBatchShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemVal, ptrSVal := kb.DeclareWorkgroupF32(256)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	qNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	kNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	kCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(5, kb.TU64))
	vCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(6, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
	basePosPC := kb.LoadPC(9, kb.TU32)
	resCells := kb.LoadPC(10, kb.TU32)
	kb.M.Op(OpStore, vBasePos, basePosPC)
	kb.If(kb.IEq(basePosPC, kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)), func() {
		posBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(11, kb.TU64))
		kb.M.Op(OpStore, vBasePos, kb.LoadU32(posBuf, kb.C0))
	})
	basePos := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)

	pos := kb.IAdd(basePos, tok)
	slot := kb.UMod(pos, resCells)
	p2sAddr := kb.LoadPC(12, kb.TU64)
	invFreqAddr := kb.LoadPC(13, kb.TU64)
	mscalePC := kb.LoadPC(14, kb.TF32)
	kvFlags := kb.LoadPC(15, kb.TU32)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
	mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)

	kb.M.Op(OpStore, vVPage, kb.Shr(slot, kb.C2))
	kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
		p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
		kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, kb.Shr(pos, kb.C2)))
	})
	vPage := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, vPage, vVPage)
	subCell := kb.BitAnd(pos, kb.C3)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cf256 := kb.M.ConstantF32(kb.TF32, 256.0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-12)
	cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

	wgSum8 := func(val uint32) uint32 {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	wgMax8 := func(val uint32) uint32 {
		s := kb.SubgroupFMax(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FMax(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	quantToS8 := func(valF, invScale uint32) uint32 {
		scaled := kb.FMul(valF, invScale)
		adj := kb.Select(kb.TF32, kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
		adj = kb.FMax(adj, kb.M.ConstantF32(kb.TF32, -127.0))
		adj = kb.Select(kb.TF32, kb.FGt(adj, cf127), cf127, adj)
		s32 := kb.M.NewID()
		kb.M.Op(OpConvertFToS, kb.TS32, s32, adj)
		s8 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, s8, s32)
		return s8
	}

	isQ := kb.ULt(wg, c24)
	qIdx := kb.IAdd(kb.IMul(tok, c12288), kb.IAdd(kb.IMul(wg, c512), d))
	kvh := kb.ISub(wg, c24)
	kIdx := kb.IAdd(kb.IMul(tok, c512), kb.IAdd(kb.IMul(kvh, c256), d))

	kb.If(isQ, func() {
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.LoadF32(qFullBuf, qIdx))
	})
	kb.If(kb.IEq(kb.Select(kb.TU32, isQ, kb.C1, kb.C0), kb.C0), func() {
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.LoadF32(kInBuf, kIdx))
	})
	kb.WorkgroupBarrier()
	rawVal := kb.LoadSharedF32(smemVal, ptrSVal, d)
	normW := kb.Select(kb.TF32, isQ, kb.LoadF32(qNormBuf, d), kb.LoadF32(kNormBuf, d))

	sumSq := wgSum8(kb.FMul(rawVal, rawVal))
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cf256), cfEps)))
	normed := kb.FMul(kb.FMul(rawVal, normW), invRMS)
	kb.StoreSharedF32(smemVal, ptrSVal, d, normed)
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(d, c64), func() {
		isHi := kb.INe(kb.BitAnd(d, kb.C32), kb.C0)
		pairI := kb.BitAnd(d, kb.M.ConstantU32(kb.TU32, 31))
		x0 := kb.LoadSharedF32(smemVal, ptrSVal, pairI)
		x1 := kb.LoadSharedF32(smemVal, ptrSVal, kb.IAdd(pairI, kb.C32))
		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
			kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, pairI))
		}, func() {
			kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(pairI), cfLogFreqStep)))
		})
		freq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
		pos3DAddr := kb.LoadPC(16, kb.TU64)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, pairI, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)
		rot0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		rot1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.Select(kb.TF32, isHi, rot1, rot0))
	})
	kb.WorkgroupBarrier()
	finalVal := kb.LoadSharedF32(smemVal, ptrSVal, d)

	kb.If(isQ, func() {
		kb.StoreF32(qFullBuf, qIdx, finalVal)
	})
	kb.If(kb.IEq(kb.Select(kb.TU32, isQ, kb.C1, kb.C0), kb.C0), func() {
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cellHead := kb.Select(kb.TU32, isPaged, pagedCH, flatCH)
		cacheIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		kAbsMax := wgMax8(kb.FAbs(finalVal))
		kScale := kb.FMax(kb.FDiv(kAbsMax, cf127), cfMinSc)
		kb.StoreS8(kCacheS8, cacheIdx, quantToS8(finalVal, kb.FDiv(kb.CF1, kScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })

		vVal := kb.LoadF32(vInBuf, kIdx)
		vAbsMax := wgMax8(kb.FAbs(vVal))
		vScale := kb.FMax(kb.FDiv(vAbsMax, cf127), cfMinSc)
		kb.StoreS8(vCacheS8, cacheIdx, quantToS8(vVal, kb.FDiv(kb.CF1, vScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(vScBuf, cellHead, vScale) })
	})
	return kb.EndMain()
}

// QSAAttentionBatchPushConst is for QSAAttentionBatchShader / QSAPrefillAttnV5 / QSAAttentionQuant (128 bytes <= 128 B).
type QSAAttentionBatchPushConst struct {
	QFullAddr      uint64 // [T, 24 * 512] F32
	KCacheAddr     uint64 // [maxCells * 2 * 256] int8 (or Q4_0) in VRAM
	VCacheAddr     uint64 // [maxCells * 2 * 256] int8 (or Q4_0) in VRAM
	KScaleAddr     uint64 // [maxCells * 2] F32 (or Q4_0 packed FP16) in VRAM
	VScaleAddr     uint64 // [maxCells * 2] F32 (or Q4_0 packed FP16) in VRAM
	SelAddr        uint64 // [T, SelStride] uint32 selected KV cell slots (physical or logical when PageToSlotAddr!=0)
	WidthsAddr     uint64 // [T] uint32 width per token
	OutAddr        uint64 // [T, 24 * 256] F32 (Pad=0), FP16 (Pad=1), or per-256 S8 (Pad=2)
	SelStride      uint32 // stride in uint32 elements between token t and t+1 in SelAddr (e.g. 2064)
	Pad            uint32 // 0=F32, 1=packed FP16, 2=fused per-256 S8 + OutScaleAddr (Prefill QSA)
	PageToSlotAddr uint64 // optional BDA to [maxPages] u32 logicalPage -> VRAM vPage slot (0 = direct slot)
	KVFlags        uint32 // bit 0: paged [vPage][kvh][4][256] layout; bits 1..2: quant mode (0=INT8, 1=K8V4, 2=Q4_0)
	Pad2           uint32
	SysKCacheAddr  uint64 // optional SysRAM GTT backing store BDA (used seamlessly when pageToSlot[logPage]==0xFFFFFFFF!)
	SysVCacheAddr  uint64
	SysKScaleAddr  uint64
	SysVScaleAddr  uint64
	OutScaleAddr   uint64 // [T, 24] F32 per-256-block scales when Pad==2 (fused S8 output in QSAPrefillAttnV5)
}

// QSAAttentionBatchShader computes causal GQA attention across all T tokens in ONE dispatch!
// Grid = (24, T, 1), local_size_x = 256.
func QSAAttentionBatchShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vAcc, StorageFunction)
	kb.M.Op(OpStore, vMax, kb.M.ConstantF32(kb.TF32, -1e30))
	kb.M.Op(OpStore, vSum, kb.CF0)
	kb.M.Op(OpStore, vAcc, kb.CF0)

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
	vCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	selStride := kb.LoadPC(8, kb.TU32)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	qVal := kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
	gateVal := kb.LoadF32(qFullBuf, kb.IAdd(kb.IAdd(qBase, c256), d))

	kb.ForU32(kb.C0, width, kb.C1, func(si uint32) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		kSc := kb.LoadF32(kScBuf, cellHead)
		kVal := kb.FMul(kb.LoadS8AsF32(kCacheS8, cIdx), kSc)

		subS := kb.SubgroupFAdd(kb.FMul(qVal, kVal))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subS) })
		kb.WorkgroupBarrier()
		dot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			dot = kb.FAdd(dot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		logit := kb.FMul(dot, cfInvSqrt256)

		curM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curM, vMax)
		curL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curL, vSum)
		curA := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curA, vAcc)

		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		newL := kb.FMA(curL, alpha, p)

		vSc := kb.LoadF32(vScBuf, cellHead)
		vVal := kb.FMul(kb.LoadS8AsF32(vCacheS8, cIdx), vSc)
		newA := kb.FMA(p, vVal, kb.FMul(curA, alpha))

		kb.M.Op(OpStore, vMax, newM)
		kb.M.Op(OpStore, vSum, newL)
		kb.M.Op(OpStore, vAcc, newA)
	})

	finalL := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, finalL, vSum)
	finalA := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, finalA, vAcc)
	attn := kb.FDiv(finalA, finalL)
	gated := kb.FMul(attn, kb.Sigmoid(gateVal))
	kb.StoreF32(outBuf, kb.IAdd(kb.IMul(tok, c6144), kb.IAdd(kb.IMul(qh, c256), d)), gated)
	return kb.EndMain()
}

// QSAAttentionBatchV2Shader is an 8-wave in-WG Split-KV QSA Attention kernel with ZERO WorkgroupBarriers inside the KV loop!
// Drop-in replacement for QSAAttentionBatchShader (same Grid=(24, T, 1), local_size_x=256, same PushConst):
//   - 8 Wave32s independently stride across KV tokens (si = subID; si < width; si += 8) using 100% 128B-coalesced 32-bit K/V loads
//     and 1-instruction SubgroupFAdd (eliminates 2*width WorkgroupBarriers -> ONLY 1 barrier total!).
//   - All 256 threads collaboratively merge the 8 online-softmax partials at epilogue!
func QSAAttentionBatchV2Shader() []uint32 {
	const localX = 256 // 8 Wave32s
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// LDS: 8 waves x (m, l) + 8 waves x 256 f32 acc = 8,256 bytes!
	smemM, ptrSM := kb.DeclareWorkgroupF32(8)
	smemL, ptrSL := kb.DeclareWorkgroupF32(8)
	smemAcc, ptrSAcc := kb.DeclareWorkgroupF32(8 * 256)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffK := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffK, StorageFunction)
	vEffV := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffV, StorageFunction)
	vEffKSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffKSc, StorageFunction)
	vEffVSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffVSc, StorageFunction)
	var vAcc [8]uint32
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[j], StorageFunction)
	}
	for j := 0; j < 8; j++ {
		kb.M.Op(OpStore, vAcc[j], kb.CF0)
	}
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)
	kb.M.Op(OpStore, vMax, cNegHuge)
	kb.M.Op(OpStore, vSum, kb.CF0)

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qAddr := kb.LoadPC(0, kb.TU64)
	qFullV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qAddr)
	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, qAddr)
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	selStride := kb.LoadPC(8, kb.TU32)
	p2sAddr := kb.LoadPC(10, kb.TU64)
	kvFlags := kb.LoadPC(11, kb.TU32)
	sysKAddr := kb.LoadPC(13, kb.TU64)
	sysVAddr := kb.LoadPC(14, kb.TU64)
	sysKScAddr := kb.LoadPC(15, kb.TU64)
	sysVScAddr := kb.LoadPC(16, kb.TU64)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalidSlot := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	isSysSeg := kb.INe(kb.BitAnd(kvFlags, kb.C8), kb.C0)
	sysDirU64 := kb.U64ToBuf(kb.PtrBufU64, sysKAddr)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c3072 := kb.M.ConstantU32(kb.TU32, 24*128) // 12288 / 4 vec4s
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	kvh := kb.UDiv(qh, c12)
	// Load Q[0..255] via 2x 100%-coalesced 128-bit LoadVec4F32 per lane:
	//   half 0 = cols [lane*4 .. lane*4+3], half 1 = cols [(lane+32)*4 .. (lane+32)*4+3]!
	qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
	qv0 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, lane))
	qv1 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, kb.IAdd(lane, kb.C32)))
	var q8 [8]uint32
	for j := uint32(0); j < 4; j++ {
		q8[j] = kb.Extract(kb.TF32, qv0, j)
		q8[j+4] = kb.Extract(kb.TF32, qv1, j)
	}

	// 8-way Split-KV loop: ZERO WorkgroupBarriers inside the loop!
	kb.ForU32DontUnroll(subID, width, kb.C8, func(si uint32) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		logPage := kb.Shr(slot, kb.C2)
		kb.M.Op(OpStore, vVPage, logPage)
		kb.If(hasP2S, func() {
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, logPage))
		})
		vp := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vp, vVPage)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		kb.M.Op(OpStore, vEffPage, kb.Select(kb.TU32, isSys, logPage, vp))
		kb.M.Op(OpStore, vEffK, kb.Select(kb.TU64, isSys, sysKAddr, kCacheAddr))
		kb.M.Op(OpStore, vEffV, kb.Select(kb.TU64, isSys, sysVAddr, vCacheAddr))
		kb.M.Op(OpStore, vEffKSc, kb.Select(kb.TU64, isSys, sysKScAddr, kScAddr))
		kb.M.Op(OpStore, vEffVSc, kb.Select(kb.TU64, isSys, sysVScAddr, vScAddr))
		kb.If(kb.LogAnd(isSys, isSysSeg), func() {
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
			kb.M.Op(OpStore, vEffK, kb.LoadU64(sysDirU64, dirBase))
			kb.M.Op(OpStore, vEffV, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C1)))
			kb.M.Op(OpStore, vEffKSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C2)))
			kb.M.Op(OpStore, vEffVSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C3)))
		})
		effPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, effPage, vEffPage)
		effK := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effK, vEffK)
		effV := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effV, vEffV)
		effKSc := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effKSc, vEffKSc)
		effVSc := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effVSc, vEffVSc)
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cellHead := kb.Select(kb.TU32, isPaged, pagedCH, flatCH)
		cU32Base := kb.IMul(cellHead, c64) // 256 bytes / 4 = 64 u32s per head

		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effK)
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effV)
		kScBuf := kb.U64ToBuf(kb.PtrBufF32, effKSc)
		vScBuf := kb.U64ToBuf(kb.PtrBufF32, effVSc)

		// Issue K, V, and scale loads back-to-back (100% 128B cache-line coalesced!)
		kSc := kb.LoadF32(kScBuf, cellHead)
		vSc := kb.LoadF32(vScBuf, cellHead)
		idx0 := kb.IAdd(cU32Base, lane)
		idx1 := kb.IAdd(idx0, kb.C32)
		kW0 := kb.LoadU32(kCacheU32, idx0)
		kW1 := kb.LoadU32(kCacheU32, idx1)
		vW0 := kb.LoadU32(vCacheU32, idx0)
		vW1 := kb.LoadU32(vCacheU32, idx1)

		// Unpack 8 K S8 weights -> dot with Q -> 1-op SubgroupFAdd (ZERO LDS, ZERO barrier!)
		dotPart := kb.FMul(q8[0], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C0, kb.C8)))
		dotPart = kb.FMA(q8[1], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C8, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[2], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C16, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[3], kb.S32ToF32(kb.BitFieldSExtract(kW0, c24, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[4], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C0, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[5], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C8, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[6], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C16, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[7], kb.S32ToF32(kb.BitFieldSExtract(kW1, c24, kb.C8)), dotPart)
		logit := kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256)

		curM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curM, vMax)
		curL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curL, vSum)

		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		newL := kb.FMA(curL, alpha, p)
		kb.M.Op(OpStore, vMax, newM)
		kb.M.Op(OpStore, vSum, newL)

		pv := kb.FMul(p, vSc)
		vWords := [2]uint32{vW0, vW1}
		shifts := [4]uint32{kb.C0, kb.C8, kb.C16, c24}
		for h := 0; h < 2; h++ {
			for j := 0; j < 4; j++ {
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[h*4+j])
				vv := kb.S32ToF32(kb.BitFieldSExtract(vWords[h], shifts[j], kb.C8))
				kb.M.Op(OpStore, vAcc[h*4+j], kb.FMA(pv, vv, kb.FMul(curA, alpha)))
			}
		}
	})

	// Stage 8 wave partials into LDS -> ONE single WorkgroupBarrier!
	kb.If(kb.IEq(lane, kb.C0), func() {
		fM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fM, vMax)
		fL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fL, vSum)
		kb.StoreSharedF32(smemM, ptrSM, subID, fM)
		kb.StoreSharedF32(smemL, ptrSL, subID, fL)
	})
	subAccBase := kb.Shl(subID, kb.C8) // subID * 256
	d0Base := kb.Shl(lane, kb.C2)      // lane * 4
	d1Base := kb.IAdd(d0Base, c128)    // (lane + 32) * 4
	for j := uint32(0); j < 4; j++ {
		a0 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, a0, vAcc[j])
		kb.StoreSharedF32(smemAcc, ptrSAcc, kb.IAdd(subAccBase, kb.IAdd(d0Base, kb.M.ConstantU32(kb.TU32, j))), a0)
		a1 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, a1, vAcc[j+4])
		kb.StoreSharedF32(smemAcc, ptrSAcc, kb.IAdd(subAccBase, kb.IAdd(d1Base, kb.M.ConstantU32(kb.TU32, j))), a1)
	}
	kb.WorkgroupBarrier()

	// All 256 threads collaboratively merge the 8 partials for dim d = lid!
	mMax := kb.LoadSharedF32(smemM, ptrSM, kb.C0)
	for w := uint32(1); w < 8; w++ {
		mMax = kb.FMax(mMax, kb.LoadSharedF32(smemM, ptrSM, kb.M.ConstantU32(kb.TU32, w)))
	}
	totL := kb.CF0
	totA := kb.CF0
	for w := uint32(0); w < 8; w++ {
		cW := kb.M.ConstantU32(kb.TU32, w)
		lw := kb.LoadSharedF32(smemL, ptrSL, cW)
		mw := kb.LoadSharedF32(smemM, ptrSM, cW)
		ww := kb.Select(kb.TF32, kb.FGt(lw, kb.CF0), kb.Exp(kb.FSub(mw, mMax)), kb.CF0)
		totL = kb.FMA(lw, ww, totL)
		aw := kb.LoadSharedF32(smemAcc, ptrSAcc, kb.IAdd(kb.M.ConstantU32(kb.TU32, w*256), lid))
		totA = kb.FMA(aw, ww, totA)
	}
	qBaseF32 := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	gateVal := kb.LoadF32(qFullF32, kb.IAdd(kb.IAdd(qBaseF32, c256), lid))
	gated := kb.FMul(kb.FDiv(totA, totL), kb.Sigmoid(gateVal))
	kb.StoreF32(outBuf, kb.IAdd(kb.IMul(tok, c6144), kb.IAdd(kb.IMul(qh, c256), lid)), gated)
	return kb.EndMain()
}

// UniqueExpertPlanEntry is a 64-byte descriptor grouping up to 4 tokens in a batch that share the same VRAM-resident MoE expert!
// Allows loading each unique expert's gate/up/down weights from GDDR6 ONCE instead of 2..4x!
type UniqueExpertPlanEntry struct {
	BDAGate uint64    // off 0
	BDAUp   uint64    // off 8
	BDADown uint64    // off 16
	Count   uint32    // off 24 (1..4)
	Pad     uint32    // off 28
	TokIdx  [4]uint32 // off 32 (unused slots padded with TokIdx[0])
	HidSlot [4]uint32 // off 48
}

// HitReduceEntry is an 8-byte descriptor mapping one token's expert hit to its HidSlot in scExpDownTmp and router Weight.
type HitReduceEntry struct {
	HidSlot uint32
	Weight  float32
}

// BatchUniqueExpertGateUpSwiGLUShader loads each unique expert's gate & up weights ONCE from GDDR6 into LDS,
// computes SwiGLU for up to 4 tokens sharing that expert (uniform Count branching -> 0 overhead when Count==1!),
// and writes each token's hidden vector into OutAddr[HidSlot[k] * Rows + row].
// Grid = (Rows/4, NumUnique, 1), local_size_x = 128. Supports IQ2_XXS, IQ2_S, Q2_0.
func BatchUniqueExpertGateUpSwiGLUShader(gateType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 44)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vUniq, StorageFunction)
	var vG, vU [4]uint32
	for k := 0; k < 4; k++ {
		vG[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vG[k], StorageFunction)
		vU[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vU[k], StorageFunction)
	}
	for k := 0; k < 4; k++ {
		kb.M.Op(OpStore, vG[k], kb.CF0)
		kb.M.Op(OpStore, vU[k], kb.CF0)
	}

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	numUniqPC := kb.LoadPC(6, kb.TU32)
	kb.M.Op(OpStore, vUniq, numUniqPC)
	cIndirect := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	kb.If(kb.IEq(numUniqPC, cIndirect), func() {
		kb.M.Op(OpStore, vUniq, kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64)), kb.C1))
	})
	numUnique := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, numUnique, vUniq)
	rows := kb.LoadPC(7, kb.TU32)
	cols := kb.LoadPC(8, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		kb.If(kb.ULt(uIdx, numUnique), func() {
			planAddr := kb.LoadPC(0, kb.TU64)
			planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
			planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
			xBaseAddr := kb.LoadPC(2, kb.TU64)
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
			lutAddr := kb.LoadPC(4, kb.TU64)
			lut2Addr := kb.LoadPC(5, kb.TU64)

			pBase64 := kb.Shl(uIdx, kb.C3) // 8 u64s per UniqueExpertPlanEntry (64 bytes)
			pBase32 := kb.Shl(uIdx, kb.C4) // 16 u32s per UniqueExpertPlanEntry
			gBaseAddr := kb.LoadU64(planU64, pBase64)
			uBaseAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C1))
			count := kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 6)))

			var xV4Buf [4]uint32
			var hidSlot [4]uint32
			for k := uint32(0); k < 4; k++ {
				tok := kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 8+k)))
				hidSlot[k] = kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 12+k)))
				xTokAddr := kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf[k] = kb.U64ToBuf(kb.PtrBufVec4F32, xTokAddr)
			}

			row64 := kb.U32ToU64(row)
			c44 := kb.M.ConstantU32(kb.TU32, 44)
			subBase := kb.IMul(subID, c44)

			smemU8 := func(byteOff uint32) uint32 {
				w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
				bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
				return kb.BitFieldUExtract(w, bitOff, kb.C8)
			}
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
			addVar := func(vPtr, delta uint32) {
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vPtr)
				kb.M.Op(OpStore, vPtr, kb.FAdd(cur, delta))
			}

			if gateType == gguf.TypeQ2_0 {
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				c36 := kb.M.ConstantU32(kb.TU32, 36)
				nb := kb.Shr(cols, kb.C6)
				nChunks8 := kb.Shr(nb, kb.C3)
				rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
				gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
				uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))

				load8 := func(wBuf, cIdx uint32) {
					wOff := kb.IMul(cIdx, c36)
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), kb.LoadU32(wBuf, kb.IAdd(wOff, lane)))
					kb.If(kb.ULt(lane, kb.C4), func() {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadU32(wBuf, kb.IAdd(wOff, kb.IAdd(lane, kb.C32))))
					})
					kb.SubgroupBarrier()
				}
				bLocal := kb.Shr(lane, kb.C2)
				q4 := kb.BitAnd(lane, kb.C3)
				bOff := kb.IMul(bLocal, c18)
				qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))

				eval8Multi := func(dstVars [4]uint32, xBaseV4 uint32) {
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(qsOff)
					var wVals [16]uint32
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						wVals[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
						wVals[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
						wVals[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
						wVals[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
					}
					for t := uint32(0); t < 4; t++ {
						dotOne := func() {
							bs := kb.CF0
							for k := uint32(0); k < 4; k++ {
								xv := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, k)))
								bs = kb.FMA(wVals[k*4+0], kb.Extract(kb.TF32, xv, 0), bs)
								bs = kb.FMA(wVals[k*4+1], kb.Extract(kb.TF32, xv, 1), bs)
								bs = kb.FMA(wVals[k*4+2], kb.Extract(kb.TF32, xv, 2), bs)
								bs = kb.FMA(wVals[k*4+3], kb.Extract(kb.TF32, xv, 3), bs)
							}
							addVar(dstVars[t], kb.FMul(d, bs))
						}
						if t == 0 {
							dotOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), dotOne)
						}
					}
				}

				kb.ForU32(kb.C0, nChunks8, kb.C1, func(cIdx uint32) {
					bGlob := kb.IAdd(kb.Shl(cIdx, kb.C3), bLocal)
					xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C4), kb.Shl(q4, kb.C2))
					load8(gU32, cIdx)
					eval8Multi(vG, xBaseV4)
					load8(uU32, cIdx)
					eval8Multi(vU, xBaseV4)
				})
			} else {
				nb := kb.Shr(cols, kb.C8)
				nPairs := kb.Shr(nb, kb.C1)
				ib32 := kb.Shr(lane, kb.C2)
				l := kb.BitAnd(lane, kb.C3)
				xLaneV4 := kb.Shl(lane, kb.C1)

				var pairWords, blkBytes uint32
				if gateType == gguf.TypeIQ2_XXS {
					pairWords, blkBytes = 33, 66
				} else {
					pairWords, blkBytes = 41, 82
				}
				cPairW := kb.M.ConstantU32(kb.TU32, pairWords)
				cRemW := kb.M.ConstantU32(kb.TU32, pairWords-32)
				cBlkB := kb.M.ConstantU32(kb.TU32, blkBytes)
				c64 := kb.M.ConstantU32(kb.TU32, 64)

				rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(cBlkB))
				gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
				uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))
				gridU32Buf := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
				signsBuf := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)
				cSignBit := kb.M.ConstantU32(kb.TU32, 0x80000000)

				evalBlockMulti := func(bOff, xIdx uint32, dstVars [4]uint32) {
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
					// Decode 8 signed weights ONCE, reuse across all k=0..count-1 tokens!
					gIdx2 := kb.Shl(gIdx, kb.C1)
					gLo := kb.LoadU32(gridU32Buf, gIdx2)
					gHi := kb.LoadU32(gridU32Buf, kb.IAdd(gIdx2, kb.C1))
					var w8 [8]uint32
					for j := uint32(0); j < 8; j++ {
						gw := gLo
						if j >= 4 {
							gw = gHi
						}
						magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, (j&3)*8), kb.C8))
						sBit := kb.BitAnd(kb.Shl(sgn, kb.M.ConstantU32(kb.TU32, 31-j)), cSignBit)
						w8[j] = kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit))
					}
					for t := uint32(0); t < 4; t++ {
						dotOne := func() {
							xv0 := kb.LoadVec4F32(xV4Buf[t], xIdx)
							xv1 := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xIdx, kb.C1))
							s8 := kb.FMul(w8[0], kb.Extract(kb.TF32, xv0, 0))
							s8 = kb.FMA(w8[1], kb.Extract(kb.TF32, xv0, 1), s8)
							s8 = kb.FMA(w8[2], kb.Extract(kb.TF32, xv0, 2), s8)
							s8 = kb.FMA(w8[3], kb.Extract(kb.TF32, xv0, 3), s8)
							s8 = kb.FMA(w8[4], kb.Extract(kb.TF32, xv1, 0), s8)
							s8 = kb.FMA(w8[5], kb.Extract(kb.TF32, xv1, 1), s8)
							s8 = kb.FMA(w8[6], kb.Extract(kb.TF32, xv1, 2), s8)
							s8 = kb.FMA(w8[7], kb.Extract(kb.TF32, xv1, 3), s8)
							addVar(dstVars[t], kb.FMul(db, s8))
						}
						if t == 0 {
							dotOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), dotOne)
						}
					}
				}
				loadPair := func(wBuf, p uint32) {
					wOff := kb.IMul(p, cPairW)
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), kb.LoadU32(wBuf, kb.IAdd(wOff, lane)))
					kb.If(kb.ULt(lane, cRemW), func() {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadU32(wBuf, kb.IAdd(wOff, kb.IAdd(lane, kb.C32))))
					})
					kb.SubgroupBarrier()
				}

				kb.ForU32(kb.C0, nPairs, kb.C1, func(p uint32) {
					b0 := kb.Shl(p, kb.C1)
					x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
					x1Idx := kb.IAdd(x0Idx, c64)
					loadPair(gU32, p)
					evalBlockMulti(kb.C0, x0Idx, vG)
					evalBlockMulti(cBlkB, x1Idx, vG)
					loadPair(uU32, p)
					evalBlockMulti(kb.C0, x0Idx, vU)
					evalBlockMulti(cBlkB, x1Idx, vU)
				})
			}

			for k := uint32(0); k < 4; k++ {
				emitOne := func() {
					gv := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, gv, vG[k])
					uv := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, uv, vU[k])
					gSum := kb.SubgroupFAdd(gv)
					uSum := kb.SubgroupFAdd(uv)
					kb.If(kb.IEq(lane, kb.C0), func() {
						outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
						kb.StoreF32(outBuf, outIdx, kb.FMul(kb.SiLU(gSum), uSum))
					})
				}
				if k == 0 {
					emitOne()
				} else {
					kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, k)), emitOne)
				}
			}
		})
	})
	return kb.EndMain()
}

// BatchUniqueExpertDownShader loads each unique expert's down weights ONCE from GDDR6 into LDS,
// computes down @ expHid[HidSlot[k]] for up to 4 tokens sharing that expert, and writes results to OutAddr[HidSlot[k] * Rows + row]
// (which stays hot in the GPU 8 MB L2 cache for ReduceExpertDownShader!).
// Grid = (Rows/4, NumUnique, 1), local_size_x = 128. Supports IQ4_NL, Q2_0, Q5_0.
func BatchUniqueExpertDownShader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 112)
	smemLut, ptrSmemLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vUniq, StorageFunction)
	var vAcc [4]uint32
	for k := 0; k < 4; k++ {
		vAcc[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[k], StorageFunction)
	}
	for k := 0; k < 4; k++ {
		kb.M.Op(OpStore, vAcc[k], kb.CF0)
	}

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	row := kb.IAdd(kb.IMul(wgX, kb.C4), subID)

	numUniqPC := kb.LoadPC(6, kb.TU32)
	kb.M.Op(OpStore, vUniq, numUniqPC)
	cIndirect := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	kb.If(kb.IEq(numUniqPC, cIndirect), func() {
		kb.M.Op(OpStore, vUniq, kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64)), kb.C1))
	})
	numUnique := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, numUnique, vUniq)
	rows := kb.LoadPC(7, kb.TU32)
	cols := kb.LoadPC(8, kb.TU32)

	if downType == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(4, kb.TU64))
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSmemLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(row, rows), func() {
		kb.If(kb.ULt(uIdx, numUnique), func() {
			planAddr := kb.LoadPC(0, kb.TU64)
			planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
			planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
			hidBaseAddr := kb.LoadPC(2, kb.TU64)
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

			pBase64 := kb.Shl(uIdx, kb.C3)
			pBase32 := kb.Shl(uIdx, kb.C4)
			dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
			count := kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 6)))

			var hidSlot [4]uint32
			var xV4Buf [4]uint32
			for k := uint32(0); k < 4; k++ {
				hidSlot[k] = kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 12+k)))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(hidSlot[k], cols)), kb.U32ToU64(kb.C4)))
				xV4Buf[k] = kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
			}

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
			addAcc := func(t uint32, delta uint32) {
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vAcc[t])
				kb.M.Op(OpStore, vAcc[t], kb.FAdd(cur, delta))
			}

			switch downType {
			case gguf.TypeIQ4_NL:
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

				nChunks := kb.Shl(nb, kb.C2)
				kb.ForU32(lane, nChunks, kb.C32, func(c uint32) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c18)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					var vLo, vHi [4]uint32
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						vLo[k] = kb.LoadSharedF32(smemLut, ptrSmemLut, kb.BitAnd(qb, c0F))
						vHi[k] = kb.LoadSharedF32(smemLut, ptrSmemLut, kb.Shr(qb, kb.C4))
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xvLo := kb.LoadVec4F32(xV4Buf[t], xBaseV4)
							xvHi := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.C4))
							bs := kb.FMul(vLo[0], kb.Extract(kb.TF32, xvLo, 0))
							bs = kb.FMA(vHi[0], kb.Extract(kb.TF32, xvHi, 0), bs)
							bs = kb.FMA(vLo[1], kb.Extract(kb.TF32, xvLo, 1), bs)
							bs = kb.FMA(vHi[1], kb.Extract(kb.TF32, xvHi, 1), bs)
							bs = kb.FMA(vLo[2], kb.Extract(kb.TF32, xvLo, 2), bs)
							bs = kb.FMA(vHi[2], kb.Extract(kb.TF32, xvHi, 2), bs)
							bs = kb.FMA(vLo[3], kb.Extract(kb.TF32, xvLo, 3), bs)
							bs = kb.FMA(vHi[3], kb.Extract(kb.TF32, xvHi, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), doOne)
						}
					}
				})

			case gguf.TypeQ2_0:
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				nb := kb.Shr(cols, kb.C6)
				rowBytesU32 := kb.IMul(nb, c18)
				rowWords := kb.Shr(rowBytesU32, kb.C2)
				wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dAddr, kb.IMulU64(row64, kb.U32ToU64(rowBytesU32))))
				kb.ForU32(lane, rowWords, kb.C32, func(wi uint32) {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
				})
				kb.SubgroupBarrier()

				nChunks := kb.Shl(nb, kb.C2)
				kb.ForU32(lane, nChunks, kb.C32, func(c uint32) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c18)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					var wVals [16]uint32
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						wVals[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
						wVals[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
						wVals[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
						wVals[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C4), kb.Shl(q4, kb.C2))
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							bs := kb.CF0
							for k := uint32(0); k < 4; k++ {
								xv := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, k)))
								bs = kb.FMA(wVals[k*4+0], kb.Extract(kb.TF32, xv, 0), bs)
								bs = kb.FMA(wVals[k*4+1], kb.Extract(kb.TF32, xv, 1), bs)
								bs = kb.FMA(wVals[k*4+2], kb.Extract(kb.TF32, xv, 2), bs)
								bs = kb.FMA(wVals[k*4+3], kb.Extract(kb.TF32, xv, 3), bs)
							}
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), doOne)
						}
					}
				})

			case gguf.TypeQ5_0:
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
				kb.ForU32(lane, nChunks, kb.C32, func(c uint32) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IMul(b, c22)
					d := kb.UnpackFP16Low(smemU16(bOff))
					qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
					jBase := kb.Shl(q4, kb.C2)
					var qLo, qHi [4]uint32
					for k := uint32(0); k < 4; k++ {
						j := kb.IAdd(jBase, kb.M.ConstantU32(kb.TU32, k))
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, j), kb.C1), kb.C4)
						xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(j, kb.C16)), kb.C1), kb.C4)
						qLo[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
						qHi[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xvLo := kb.LoadVec4F32(xV4Buf[t], xBaseV4)
							xvHi := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.C4))
							bs := kb.FMul(qLo[0], kb.Extract(kb.TF32, xvLo, 0))
							bs = kb.FMA(qHi[0], kb.Extract(kb.TF32, xvHi, 0), bs)
							bs = kb.FMA(qLo[1], kb.Extract(kb.TF32, xvLo, 1), bs)
							bs = kb.FMA(qHi[1], kb.Extract(kb.TF32, xvHi, 1), bs)
							bs = kb.FMA(qLo[2], kb.Extract(kb.TF32, xvLo, 2), bs)
							bs = kb.FMA(qHi[2], kb.Extract(kb.TF32, xvHi, 2), bs)
							bs = kb.FMA(qLo[3], kb.Extract(kb.TF32, xvLo, 3), bs)
							bs = kb.FMA(qHi[3], kb.Extract(kb.TF32, xvHi, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), doOne)
						}
					}
				})
			}

			for k := uint32(0); k < 4; k++ {
				emitOne := func() {
					av := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, av, vAcc[k])
					sum := kb.SubgroupFAdd(av)
					kb.If(kb.IEq(lane, kb.C0), func() {
						outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
						kb.StoreF32(outBuf, outIdx, sum)
					})
				}
				if k == 0 {
					emitOne()
				} else {
					kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, k)), emitOne)
				}
			}
		})
	})
	return kb.EndMain()
}

// ReduceExpertDownShader deterministically reduces L2-resident per-hit Down outputs into prevOut[t, d]:
//   prevOut[t, d] = ranges[t].SharedScale * prevOut[t, d] + sum_{h=start..end-1} reducePlan[h].Weight * downTmp[reducePlan[h].HidSlot, d]
// Grid = (D/128, T, 1), local_size_x = 128. Uses BatchMultiExpertPushConst (PlanAddr=HitReduceEntry[], RangesAddr=BatchTokenRange[], XAddr=downTmp, OutAddr=prevOut, TotalHits=T, Rows=D).
func ReduceExpertDownShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	kb.BeginMain(localX)

	d := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	tokIdx := kb.WGIdY()
	batchT := kb.LoadPC(6, kb.TU32)
	D := kb.LoadPC(7, kb.TU32)

	kb.If(kb.ULt(d, D), func() {
		kb.If(kb.ULt(tokIdx, batchT), func() {
			redAddr := kb.LoadPC(0, kb.TU64)
			rangesAddr := kb.LoadPC(1, kb.TU64)
			tmpBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
			outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
			redU32 := kb.U64ToBuf(kb.PtrBufU32, redAddr)
			redF32 := kb.U64ToBuf(kb.PtrBufF32, redAddr)
			rangesU32 := kb.U64ToBuf(kb.PtrBufU32, rangesAddr)
			rangesF32 := kb.U64ToBuf(kb.PtrBufF32, rangesAddr)

			rBase := kb.Shl(tokIdx, kb.C2)
			startHit := kb.LoadU32(rangesU32, rBase)
			endHit := kb.LoadU32(rangesU32, kb.IAdd(rBase, kb.C1))
			shScale := kb.LoadF32(rangesF32, kb.IAdd(rBase, kb.C2))

			outIdx := kb.IAdd(kb.IMul(tokIdx, D), d)
			initAcc := kb.FMul(kb.LoadF32(outBuf, outIdx), shScale)
			tot := kb.ForU32Accum(startHit, endHit, kb.C1, initAcc, func(h, acc uint32) uint32 {
				h2 := kb.Shl(h, kb.C1)
				hidSlot := kb.LoadU32(redU32, h2)
				w := kb.LoadF32(redF32, kb.IAdd(h2, kb.C1))
				val := kb.LoadF32(tmpBuf, kb.IAdd(kb.IMul(hidSlot, D), d))
				return kb.FMA(w, val, acc)
			})
			kb.StoreF32(outBuf, outIdx, tot)
		})
	})
	return kb.EndMain()
}

// PLEBatchPushConst is the push constant block for PLEApplyBatchShader and PLECommitShader.
type PLEBatchPushConst struct {
	RAddr        uint64 // [T, 4, 2560] in/out residual R (pure DEVICE_LOCAL!)
	KeyAddr      uint64 // [T, 4, 2560] ple_key output
	ValAddr      uint64 // [T, 2560] ple_value output
	NormKeyAddr  uint64 // [4, 2560] ple_norm_key weights
	NormQAddr    uint64 // [4, 2560] ple_norm_query weights
	NormConvAddr uint64 // [4, 2560] ple_norm_conv weights
	ConvWAddr    uint64 // [10240, 4] ple_conv1d weights
	HistAddr     uint64 // [9, 10240] committed PLE conv history
	PendingAddr  uint64 // [MaxBatchT, 10240] tentative PLE normed outputs
	BatchT       uint32 // T (or acceptedK for PLECommitShader)
	Pad          uint32
}

// PLEApplyBatchShader runs Layer 1 Per-Layer Embedding gating + RMSNorms + dilated Conv1D + SiLU + residual update
// across all 4 HC streams x T tokens completely on GPU (eliminates 3.6 ms CPU loop + 2x scR PCIe round-trips!).
// Grid = (4, 1, 1), local_size_x = 256 (each WG handles 1 HC stream of D=2560 elements, 10 elems/thread!).
func PLEApplyBatchShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemR, ptrSR := kb.DeclareWorkgroupF32(2560)
	smemK, ptrSK := kb.DeclareWorkgroupF32(2560)
	smemG, ptrSG := kb.DeclareWorkgroupF32(2560)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	c := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	keyBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	valBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	nKeyBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	nQBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	nConvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	convWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	pendBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
	batchT := kb.LoadPC(9, kb.TU32)

	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c2560 := kb.M.ConstantU32(kb.TU32, 2560)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	cfInv2560 := kb.M.ConstantF32(kb.TF32, 1.0/2560.0)
	cfInvSqrt2560 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(2560.0)))
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	cOff := kb.IMul(c, c2560)

	wgSum := func(part uint32) uint32 {
		s := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}

	kb.ForU32(kb.C0, batchT, kb.C1, func(t uint32) {
		t10240 := kb.IMul(t, c10240)
		tcOff := kb.IAdd(t10240, cOff)
		t2560 := kb.IMul(t, c2560)

		// 1. Load R[t, c] & Key[t, c] into LDS and compute both sumSq in one pass
		sqs := kb.ForU32AccumN(lid, c2560, c256, []uint32{kb.CF0, kb.CF0}, func(d uint32, a []uint32) []uint32 {
			idx := kb.IAdd(tcOff, d)
			rv := kb.LoadF32(rBuf, idx)
			kv := kb.LoadF32(keyBuf, idx)
			kb.StoreSharedF32(smemR, ptrSR, d, rv)
			kb.StoreSharedF32(smemK, ptrSK, d, kv)
			return []uint32{kb.FMA(rv, rv, a[0]), kb.FMA(kv, kv, a[1])}
		})
		invR := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqs[0]), cfInv2560), cfEps)))
		invK := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqs[1]), cfInv2560), cfEps)))

		// 2. Dot product of RMSNorm(Key, pleNormKey) and RMSNorm(R, pleNormQuery)
		dotPart := kb.ForU32Accum(lid, c2560, c256, kb.CF0, func(d, acc uint32) uint32 {
			ch := kb.IAdd(cOff, d)
			kn := kb.FMul(kb.FMul(kb.LoadSharedF32(smemK, ptrSK, d), invK), kb.LoadF32(nKeyBuf, ch))
			qn := kb.FMul(kb.FMul(kb.LoadSharedF32(smemR, ptrSR, d), invR), kb.LoadF32(nQBuf, ch))
			return kb.FMA(kn, qn, acc)
		})
		dot := wgSum(dotPart)
		sc := kb.FMul(dot, cfInvSqrt2560)
		absSc := kb.FMax(kb.FAbs(sc), cfEps)
		ssAbs := kb.Sqrt(absSc)
		ss := kb.Select(kb.TF32, kb.FLt(sc, kb.CF0), kb.FNeg(ssAbs), ssAbs)
		g := kb.Sigmoid(ss)

		// 3. gated[d] = Val[t, d] * g, and compute sumSq(gated)
		sqGPart := kb.ForU32Accum(lid, c2560, c256, kb.CF0, func(d, acc uint32) uint32 {
			gv := kb.FMul(kb.LoadF32(valBuf, kb.IAdd(t2560, d)), g)
			kb.StoreSharedF32(smemG, ptrSG, d, gv)
			return kb.FMA(gv, gv, acc)
		})
		invG := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqGPart), cfInv2560), cfEps)))

		// 4. normed = RMSNorm(gated, pleNormConv), store pending[t, ch], dilated Conv1D (taps 0, 3, 6, 9), update R[t, ch]!
		loadTap := func(tapOff, ch uint32) uint32 {
			idx := kb.IAdd(t, tapOff)
			isHist := kb.ULt(idx, c9)
			// Clamp indices so both select paths are strictly in-bounds
			hIdx := kb.Select(kb.TU32, isHist, idx, kb.C0)
			pIdx := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendBuf, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			return kb.Select(kb.TF32, isHist, hVal, pVal)
		}
		kb.ForU32(lid, c2560, c256, func(d uint32) {
			ch := kb.IAdd(cOff, d)
			gv := kb.LoadSharedF32(smemG, ptrSG, d)
			normed := kb.FMul(kb.FMul(gv, invG), kb.LoadF32(nConvBuf, ch))
			kb.StoreF32(pendBuf, kb.IAdd(t10240, ch), normed)

			wb := kb.Shl(ch, kb.C2)
			conv := kb.FMul(kb.LoadF32(convWBuf, wb), loadTap(kb.C0, ch))
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C1)), loadTap(kb.C3, ch), conv)
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C2)), loadTap(kb.C6, ch), conv)
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C3)), normed, conv)

			newR := kb.FAdd(kb.LoadSharedF32(smemR, ptrSR, d), kb.FAdd(gv, kb.SiLU(conv)))
			kb.StoreF32(rBuf, kb.IAdd(t10240, ch), newR)
		})
		kb.WorkgroupBarrier()
	})
	return kb.EndMain()
}

// PLECommitShader shifts the 9-slot GPU PLE conv history forward by BatchT (= acceptedK) steps from PendingAddr.
// Grid = (10240/128, 1, 1), local_size_x = 128. Uses PLEBatchPushConst (HistAddr, PendingAddr, BatchT=acceptedK).
func PLECommitShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	kb.BeginMain(localX)

	ch := kb.GIdX()
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	kb.If(kb.ULt(ch, c10240), func() {
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
		pendBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
		accK := kb.LoadPC(9, kb.TU32)

		var newH [9]uint32
		for j := uint32(0); j < 9; j++ {
			idx := kb.IAdd(accK, kb.M.ConstantU32(kb.TU32, j))
			isHist := kb.ULt(idx, c9)
			hIdx := kb.Select(kb.TU32, isHist, idx, kb.C0)
			pIdx := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendBuf, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			newH[j] = kb.Select(kb.TF32, isHist, hVal, pVal)
		}
		for j := uint32(0); j < 9; j++ {
			kb.StoreF32(histBuf, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, j), c10240), ch), newH[j])
		}
	})
	return kb.EndMain()
}

// MTPEmbLookupNormPushConst is for MTPEmbLookupNormShader (80 bytes).
// Runs between consecutive MTP draft steps inside ONE single pre-recorded VkCommandBuffer:
// reads prevTop1Out[0] (narrowed vocab idx), dequantizes its IQ4_XS embedding row from SysRAM GTT,
// applies RMSNorm(emb, preFcNormEmb) -> EmbOutAddr, and advances PosBuf / WidthsBuf / SelBuf!
type MTPEmbLookupNormPushConst struct {
	EmbRawAddr   uint64 // [nDraftVocab, 10*136 B] raw IQ4_XS embedding rows (HOST_CACHED GTT, 0 VRAM!)
	LutAddr      uint64 // [16] int8 IQ4_NL LUT in VRAM
	NormWAddr    uint64 // [2560] F32 pre_fc_norm_embedding in VRAM
	EmbOutAddr   uint64 // [2560] F32 -> m.scEmbIn
	PrevTop1Addr uint64 // [2] u32 -> reads bestIdx at u32[0]
	PosBufAddr   uint64 // [1] u32 -> increments pos in place
	WidthsAddr   uint64 // [1] u32 -> increments width in place
	SelAddr      uint64 // [QSASelStride] u32 -> appends newPos % ResCells at sel[newWidth-1]
	D            uint32 // 2560
	ResCells     uint32 // MTP ring size
}

// MTPEmbLookupNormShader runs Grid=(1, 1, 1), local_size_x=320 (10 Wave32s = 1 wave per 256-elem IQ4_XS block).
func MTPEmbLookupNormShader() []uint32 {
	const localX = 320
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)
	smemSq, ptrSSq := kb.DeclareWorkgroupF32(10)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	blkIdx := kb.Shr(lid, kb.C5) // 0..9
	lane := kb.SubLane()         // 0..31

	rawU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
	normW := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	embOut := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	prevTop1 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	posBufAddr := kb.LoadPC(5, kb.TU64)
	widthsAddr := kb.LoadPC(6, kb.TU64)
	selAddr := kb.LoadPC(7, kb.TU64)
	D := kb.LoadPC(8, kb.TU32)
	resCells := kb.LoadPC(9, kb.TU32)
	cZero64 := kb.M.ConstantU64(kb.TU64, 0)

	kb.If(kb.ULt(lid, kb.C16), func() {
		kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
	})
	kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(posBufAddr, cZero64)), func() {
		posBuf := kb.U64ToBuf(kb.PtrBufU32, posBufAddr)
		widthsBuf := kb.U64ToBuf(kb.PtrBufU32, widthsAddr)
		newPos := kb.IAdd(kb.LoadU32(posBuf, kb.C0), kb.C1)
		kb.StoreU32(posBuf, kb.C0, newPos)
		newW := kb.IAdd(kb.LoadU32(widthsBuf, kb.C0), kb.C1)
		kb.StoreU32(widthsBuf, kb.C0, newW)
		kb.If(kb.INeU64(selAddr, cZero64), func() {
			selBuf := kb.U64ToBuf(kb.PtrBufU32, selAddr)
			kb.StoreU32(selBuf, kb.ISub(newW, kb.C1), kb.UMod(newPos, resCells))
		})
	})
	kb.WorkgroupBarrier()

	bestIdx := kb.LoadU32(prevTop1, kb.C0)
	nBlks := kb.Shr(D, kb.C8) // 10
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

	bU32Off := kb.IMul(kb.IAdd(kb.IMul(bestIdx, nBlks), blkIdx), c34)
	w0 := kb.LoadU32(rawU32, bU32Off)
	d := kb.UnpackFP16Low(w0)
	scalesH := kb.Shr(w0, kb.C16)
	w1 := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.C1))

	ib := kb.Shr(lane, kb.C2)    // 0..7
	j4 := kb.BitAnd(lane, kb.C3) // 0..3
	lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
	hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
	ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
	dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

	qWord := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
	var loVals [4]uint32
	var hiVals [4]uint32
	sq := kb.CF0
	for bi := uint32(0); bi < 4; bi++ {
		qByte := kb.Shr(qWord, kb.M.ConstantU32(kb.TU32, bi*8))
		lv := kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(qByte, c0F)))
		hv := kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
		loVals[bi] = lv
		hiVals[bi] = hv
		sq = kb.FMA(lv, lv, sq)
		sq = kb.FMA(hv, hv, sq)
	}
	wSq := kb.SubgroupFAdd(sq)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemSq, ptrSSq, blkIdx, wSq)
	})
	kb.WorkgroupBarrier()

	totSq := kb.LoadSharedF32(smemSq, ptrSSq, kb.C0)
	for i := uint32(1); i < 10; i++ {
		totSq = kb.FAdd(totSq, kb.LoadSharedF32(smemSq, ptrSSq, kb.M.ConstantU32(kb.TU32, i)))
	}
	rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.U32ToF32(D)), cfEps)))

	colLoBase := kb.IAdd(kb.Shl(blkIdx, kb.C8), kb.IAdd(kb.Shl(ib, kb.C5), kb.Shl(j4, kb.C2)))
	colHiBase := kb.IAdd(colLoBase, kb.C16)
	for bi := uint32(0); bi < 4; bi++ {
		cLo := kb.IAdd(colLoBase, kb.M.ConstantU32(kb.TU32, bi))
		cHi := kb.IAdd(colHiBase, kb.M.ConstantU32(kb.TU32, bi))
		kb.StoreF32(embOut, cLo, kb.FMul(kb.FMul(loVals[bi], kb.LoadF32(normW, cLo)), rs))
		kb.StoreF32(embOut, cHi, kb.FMul(kb.FMul(hiVals[bi], kb.LoadF32(normW, cHi)), rs))
	}
	return kb.EndMain()
}
