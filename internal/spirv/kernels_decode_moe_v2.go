package spirv

import "github.com/sasasin/sinference/internal/gguf"

// BatchUniqueExpertGateUpSwiGLUV2Shader is the Phase 11 high-bandwidth GPU MoE Gate+Up+SwiGLU kernel!
// Key upgrades over V1 (280 GB/s / 44% -> target 500+ GB/s / 80%+):
//   - Early uniform exit on uIdx >= numUnique BEFORE any LDS/barrier work (dead megakernel slots exit in ~2 ns!).
//   - Pre-converted FP16 LUTs (gridF16 + signMaskF16) with 128-bit LoadVec4U32 + BitXor + UnpackHalf2x16.
//   - Simultaneous Gate+Up smemW + 4-VGPR software-pipelined prefetch of next pair (100% overlaps GDDR6 loads with ALU!)
//   - Shared X loads: loads xv0, xv1 ONCE per block and dots against BOTH Gate & Up in registers (halves X traffic & branches!).
//
// Grid = (ceil(Rows/4), NumUnique or maxSlots, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func BatchUniqueExpertGateUpSwiGLUV2Shader(gateType gguf.TensorType) []uint32 {
	return batchGateUpV2Core(gateType, true)
}

// BatchMultiExpertGateUpSwiGLUV2Shader is the V2 Gate+Up+SwiGLU kernel for per-hit (T=1 & MTP) MoE execution:
// uses FP16 LUTs, simultaneous Gate+Up LDS, shared X loads, and 4-VGPR software-pipelined weight prefetch!
// Grid = (ceil(Rows/4), totalHits or maxSlots, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func BatchMultiExpertGateUpSwiGLUV2Shader(gateType gguf.TensorType) []uint32 {
	return batchGateUpV2Core(gateType, false)
}

func batchGateUpV2Core(gateType gguf.TensorType, uniqueMode bool) []uint32 {
	const localX = 128
	maxK := 1
	if uniqueMode {
		maxK = 4
	}
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// Phase 22: Full-4-row coalesced 128-bit LoadVec4U32NT burst into LDS (zero global weight loads & zero barriers in K-loop!):
	//   IQ2_S:   4 rows x 205 u32 = 820 u32 Gate + 820 u32 Up = 1,640 u32 (6,560 B LDS -> 16 W/SM!)
	//   IQ2_XXS: 4 rows x 165 u32 = 660 u32 Gate + 660 u32 Up = 1,320 u32 (5,280 B LDS -> 16 W/SM!)
	//   Q2_0:    4 rows x 180 u32 = 720 u32 Gate + 720 u32 Up = 1,440 u32 (5,760 B LDS -> 16 W/SM!)
	var halfWords uint32
	switch gateType {
	case gguf.TypeQ2_0:
		halfWords = 720
	case gguf.TypeIQ2_XXS:
		halfWords = 660
	case gguf.TypeIQ4_NL:
		halfWords = 720 // 2-pass K-split: 4 rows x 180 u32 (40 blocks x 18 B/half -> 5.76 KB LDS -> 16 W/SM!)
	case gguf.TypeQ8_0:
		halfWords = 1360 // 2-pass K-split: 4 rows x 340 u32 (40 blocks x 34 B/half -> 10.9 KB LDS -> 10+ W/SM, 0 LOW_OCC!)
	default:
		halfWords = 820
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(2 * halfWords)
	// Phase 22: Compact LDS signMask LUTs keeping FULL 16 W/SM occupancy (<= 8,192 B LDS!):
	//   - IQ2_S:   16 x uvec2 = 128 B LDS nibble table (computed in-register, 0 global loads, 7,168 B total -> 16 W/SM!)
	//   - IQ2_XXS: 128 x uvec4 = 2,048 B LDS signMaskV4 (8,192 B total -> 16 W/SM -> -20.2% faster!)
	var smemSign, ptrSSign uint32
	var smemSign16, ptrSSign16, tVec2U32 uint32
	var smemLutF32, ptrSLutF32 uint32
	if gateType == gguf.TypeIQ2_S {
		smemSign16, ptrSSign16, tVec2U32 = kb.DeclareWorkgroupVec2U32(16)
	} else if gateType == gguf.TypeIQ2_XXS {
		smemSign, ptrSSign = kb.DeclareWorkgroupVec4U32(128)
	} else if gateType == gguf.TypeIQ4_NL {
		smemLutF32, ptrSLutF32 = kb.DeclareWorkgroupF32(16)
	}

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vUniq, StorageFunction)
	var vG, vU [4]uint32
	for k := 0; k < maxK; k++ {
		vG[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vG[k], StorageFunction)
		vU[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vU[k], StorageFunction)
	}

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.LoadPC(6, kb.TU32)
	kb.M.Op(OpStore, vUniq, numUniqPC)
	cIndirect := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	kb.If(kb.IEq(numUniqPC, cIndirect), func() {
		cntIdx := kb.C0
		if uniqueMode {
			cntIdx = kb.C1
		}
		kb.M.Op(OpStore, vUniq, kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64)), cntIdx))
	})
	numUnique := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, numUnique, vUniq)

	// Uniform WG-level early exit for inactive slots (0 LDS loads, 0 barriers!)
	kb.If(kb.ULt(uIdx, numUnique), func() {
		rows := kb.LoadPC(7, kb.TU32)
		cols := kb.LoadPC(8, kb.TU32)

		planAddr := kb.LoadPC(0, kb.TU64)
		planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
		planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
		xBaseAddr := kb.LoadPC(2, kb.TU64)
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		gridF16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(4, kb.TU64))  // 16 KB IQ2_S or 4 KB IQ2_XXS FP16 grid
		signMaskV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(5, kb.TU64)) // 4 KB SignMaskF16 or 2 KB fused IQ2XXSSignMaskF16

		var gBaseAddr, uBaseAddr, count uint32
		var xV4Buf [4]uint32
		var hidSlot [4]uint32
		if uniqueMode {
			pBase64 := kb.Shl(uIdx, kb.C3)
			pBase32 := kb.Shl(uIdx, kb.C4)
			gBaseAddr = kb.LoadU64(planU64, pBase64)
			uBaseAddr = kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C1))
			count = kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 6)))
			for k := uint32(0); k < 4; k++ {
				tok := kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 8+k)))
				hidSlot[k] = kb.LoadU32(planU32, kb.IAdd(pBase32, kb.M.ConstantU32(kb.TU32, 12+k)))
				xTokAddr := kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf[k] = kb.U64ToBuf(kb.PtrBufVec4F32, xTokAddr)
			}
		} else {
			pBase64 := kb.Shl(uIdx, kb.C2)
			gBaseAddr = kb.LoadU64(planU64, pBase64)
			uBaseAddr = kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C1))
			tok := kb.LoadU32(planU32, kb.IAdd(kb.Shl(uIdx, kb.C3), kb.C7))
			hidSlot[0] = uIdx
			xTokAddr := kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U32ToU64(kb.C4)))
			xV4Buf[0] = kb.U64ToBuf(kb.PtrBufVec4F32, xTokAddr)
		}

		cHalfW := kb.M.ConstantU32(kb.TU32, halfWords)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		wgRow0 := kb.Shl(wgX, kb.C2)
		remR := kb.ISub(rows, wgRow0)
		remRows := kb.Select(kb.TU32, kb.UGt(remR, kb.C4), kb.C4, remR)

		c9 := kb.M.ConstantU32(kb.TU32, 9)
		var rowWords uint32
		switch gateType {
		case gguf.TypeQ2_0:
			c36 := kb.M.ConstantU32(kb.TU32, 36)
			rowWords = kb.IMul(kb.Shr(cols, c9), c36) // (cols/512)*36 = 180 for D=2560
		case gguf.TypeIQ2_XXS:
			c33 := kb.M.ConstantU32(kb.TU32, 33)
			rowWords = kb.IMul(kb.Shr(cols, c9), c33) // (cols/512)*33 = 165 for D=2560
		case gguf.TypeIQ4_NL:
			rowWords = kb.IMul(kb.Shr(cols, kb.C6), c9) // (cols/64)*9 = 360 for D=2560
		case gguf.TypeQ8_0:
			c17 := kb.M.ConstantU32(kb.TU32, 17)
			rowWords = kb.IMul(kb.Shr(cols, kb.C6), c17) // (cols/64)*17 = 680 for D=2560
		default:
			c41 := kb.M.ConstantU32(kb.TU32, 41)
			rowWords = kb.IMul(kb.Shr(cols, c9), c41) // (cols/512)*41 = 205 for D=2560
		}
		rowBytes := kb.IMulU64(kb.U32ToU64(rowWords), kb.U32ToU64(kb.C4))
		totalV4 := kb.Shr(kb.IMul(remRows, rowWords), kb.C2) // exact for remRows==4 (or even remRows)
		wgByteOff := kb.IMulU64(kb.U32ToU64(wgRow0), rowBytes)
		gV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(gBaseAddr, wgByteOff))
		uV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(uBaseAddr, wgByteOff))

		// Populate compact LDS LUT (0 global loads for IQ2_S!), then load all 4 rows of Gate+Up into LDS!
		if gateType == gguf.TypeIQ2_S {
			kb.If(kb.ULt(lid, kb.C16), func() {
				c13 := kb.M.ConstantU32(kb.TU32, 13)
				c15 := kb.M.ConstantU32(kb.TU32, 15)
				c28 := kb.M.ConstantU32(kb.TU32, 28)
				c30 := kb.M.ConstantU32(kb.TU32, 30)
				w0 := kb.BitOr(kb.Shl(kb.BitAnd(lid, kb.C1), c15), kb.Shl(kb.BitAnd(lid, kb.C2), c30))
				w1 := kb.BitOr(kb.Shl(kb.BitAnd(lid, kb.C4), c13), kb.Shl(kb.BitAnd(lid, kb.C8), c28))
				v2 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, tVec2U32, v2, w0, w1)
				kb.StoreSharedVec2U32(smemSign16, ptrSSign16, lid, v2)
			})
		} else if gateType == gguf.TypeIQ2_XXS {
			kb.StoreSharedVec4U32(smemSign, ptrSSign, lid, kb.LoadVec4U32(signMaskV4, lid))
		} else if gateType == gguf.TypeIQ4_NL {
			lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(4, kb.TU64))
			kb.If(kb.ULt(lid, kb.C16), func() {
				kb.StoreSharedF32(smemLutF32, ptrSLutF32, lid, kb.LoadS8AsF32(lutS8, lid))
			})
			kb.WorkgroupBarrier()
		}

		storeV4ToSmem := func(base, vIdx, v4 uint32) {
			wBase := kb.IAdd(base, kb.Shl(vIdx, kb.C2))
			kb.StoreSharedU32(smemW, ptrSmemW, wBase, kb.Extract(kb.TU32, v4, 0))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(wBase, kb.C1), kb.Extract(kb.TU32, v4, 1))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(wBase, kb.C2), kb.Extract(kb.TU32, v4, 2))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(wBase, kb.C3), kb.Extract(kb.TU32, v4, 3))
		}
		if gateType != gguf.TypeQ8_0 && gateType != gguf.TypeIQ4_NL {
			iv1 := kb.IAdd(lid, c128)
			ok0 := kb.ULt(lid, totalV4)
			ok1 := kb.ULt(iv1, totalV4)
			s0 := kb.Select(kb.TU32, ok0, lid, kb.C0)
			s1 := kb.Select(kb.TU32, ok1, iv1, kb.C0)
			g0 := kb.LoadVec4U32NT(gV4, s0)
			u0 := kb.LoadVec4U32NT(uV4, s0)
			g1 := kb.LoadVec4U32NT(gV4, s1)
			u1 := kb.LoadVec4U32NT(uV4, s1)
			kb.If(ok0, func() {
				storeV4ToSmem(kb.C0, lid, g0)
				storeV4ToSmem(cHalfW, lid, u0)
			})
			kb.If(ok1, func() {
				storeV4ToSmem(kb.C0, iv1, g1)
				storeV4ToSmem(cHalfW, iv1, u1)
			})
			kb.WorkgroupBarrier()
		}

		subBaseG := kb.IMul(subID, rowWords)
		subBaseU := kb.IAdd(cHalfW, subBaseG)

		smemU8At := func(base, byteOff uint32) uint32 {
			w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C8)
		}
		smemU16At := func(base, byteOff uint32) uint32 {
			w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C16)
		}
		smemU32Unaligned2At := func(base, byteOff uint32) uint32 {
			wIdx := kb.IAdd(base, kb.Shr(byteOff, kb.C2))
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

		// 1 row per Wave32 = 4 rows/WG (GridX = Rows/4 = 160 -> maximizes latency hiding!)
		row := kb.IAdd(wgRow0, subID)
		kb.If(kb.ULt(row, rows), func() {
			for k := 0; k < maxK; k++ {
				kb.M.Op(OpStore, vG[k], kb.CF0)
				kb.M.Op(OpStore, vU[k], kb.CF0)
			}

			if gateType == gguf.TypeQ2_0 {
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				c36 := kb.M.ConstantU32(kb.TU32, 36)
				nb := kb.Shr(cols, kb.C6)
				nChunks8 := kb.Shr(nb, kb.C3)

				bLocal := kb.Shr(lane, kb.C2)
				q4 := kb.BitAnd(lane, kb.C3)
				bOff := kb.IMul(bLocal, c18)
				qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))

				kb.ForU32DontUnroll(kb.C0, nChunks8, kb.C1, func(cIdx uint32) {
					cOffW := kb.IMul(cIdx, c36)
					gC := kb.IAdd(subBaseG, cOffW)
					uC := kb.IAdd(subBaseU, cOffW)

					dG := kb.UnpackFP16Low(smemU16At(gC, bOff))
					dU := kb.UnpackFP16Low(smemU16At(uC, bOff))
					qsG := smemU32Unaligned2At(gC, qsOff)
					qsU := smemU32Unaligned2At(uC, qsOff)
					var wG, wU [16]uint32
					for k := uint32(0); k < 4; k++ {
						sh := kb.M.ConstantU32(kb.TU32, k*8)
						qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
						qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
						wG[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbG, kb.C3)), kb.CF1)
						wG[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C2), kb.C3)), kb.CF1)
						wG[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C4), kb.C3)), kb.CF1)
						wG[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C6), kb.C3)), kb.CF1)
						wU[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbU, kb.C3)), kb.CF1)
						wU[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C2), kb.C3)), kb.CF1)
						wU[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C4), kb.C3)), kb.CF1)
						wU[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C6), kb.C3)), kb.CF1)
					}
					bGlob := kb.IAdd(kb.Shl(cIdx, kb.C3), bLocal)
					xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C4), kb.Shl(q4, kb.C2))
					for t := uint32(0); t < uint32(maxK); t++ {
						dotOne := func() {
							bsG := kb.CF0
							bsU := kb.CF0
							for k := uint32(0); k < 4; k++ {
								xv := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, k)))
								x0 := kb.Extract(kb.TF32, xv, 0)
								x1 := kb.Extract(kb.TF32, xv, 1)
								x2 := kb.Extract(kb.TF32, xv, 2)
								x3 := kb.Extract(kb.TF32, xv, 3)
								bsG = kb.FMA(wG[k*4+0], x0, bsG)
								bsG = kb.FMA(wG[k*4+1], x1, bsG)
								bsG = kb.FMA(wG[k*4+2], x2, bsG)
								bsG = kb.FMA(wG[k*4+3], x3, bsG)
								bsU = kb.FMA(wU[k*4+0], x0, bsU)
								bsU = kb.FMA(wU[k*4+1], x1, bsU)
								bsU = kb.FMA(wU[k*4+2], x2, bsU)
								bsU = kb.FMA(wU[k*4+3], x3, bsU)
							}
							addVar(vG[t], kb.FMul(dG, bsG))
							addVar(vU[t], kb.FMul(dU, bsU))
						}
						if t == 0 {
							dotOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), dotOne)
						}
					}
				})
			} else if gateType == gguf.TypeIQ4_NL {
				// 2-pass K-split: 40 blocks/half = 180 u32 = 45 vec4/row (5.76 KB LDS -> 16 W/SM, SubgroupBarrier only!).
				c18 := kb.M.ConstantU32(kb.TU32, 18)
				c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
				nbHalf := kb.Shr(cols, kb.C6)        // 40 blocks/half
				halfRowW := kb.Shr(rowWords, kb.C1)  // 180 u32s/row/half
				halfRowV4 := kb.Shr(halfRowW, kb.C2) // 45 vec4s/row/half
				rowV4 := kb.Shr(rowWords, kb.C2)     // 90 vec4s/row
				nChunksHalf := kb.Shl(nbHalf, kb.C2) // 160 chunks/half / 32 lanes = 5 exact iters
				subBaseGH := kb.IMul(subID, halfRowW)
				subBaseUH := kb.IAdd(cHalfW, subBaseGH)
				laneRow := kb.Shr(lid, kb.C5) // 0..3
				laneInRow := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))

				kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(pass uint32) {
					passV4Off := kb.IMul(pass, halfRowV4)
					// 45 vec4s = 32 (all lanes) + 13 (lanes 0..12) -> 2 unrolled LoadVec4U32NT bursts per wave!
					src0 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, laneInRow))
					dst0 := kb.IAdd(kb.IMul(laneRow, halfRowV4), laneInRow)
					storeV4ToSmem(kb.C0, dst0, kb.LoadVec4U32NT(gV4, src0))
					storeV4ToSmem(cHalfW, dst0, kb.LoadVec4U32NT(uV4, src0))
					j1 := kb.IAdd(laneInRow, kb.C32)
					kb.If(kb.ULt(j1, halfRowV4), func() {
						src1 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, j1))
						dst1 := kb.IAdd(kb.IMul(laneRow, halfRowV4), j1)
						storeV4ToSmem(kb.C0, dst1, kb.LoadVec4U32NT(gV4, src1))
						storeV4ToSmem(cHalfW, dst1, kb.LoadVec4U32NT(uV4, src1))
					})
					kb.SubgroupBarrier()

					bPassOff := kb.IMul(pass, nbHalf)
					kb.ForU32DontUnroll(lane, nChunksHalf, kb.C32, func(c uint32) {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IMul(b, c18)
						qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))
						dG := kb.UnpackFP16Low(smemU16At(subBaseGH, bOff))
						dU := kb.UnpackFP16Low(smemU16At(subBaseUH, bOff))
						qsG := smemU32Unaligned2At(subBaseGH, qsOff)
						qsU := smemU32Unaligned2At(subBaseUH, qsOff)
						bGlob := kb.IAdd(bPassOff, b)
						xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C3), q4)
						xvLo := kb.LoadVec4F32(xV4Buf[0], xBaseV4)
						xvHi := kb.LoadVec4F32(xV4Buf[0], kb.IAdd(xBaseV4, kb.C4))
						bsG := kb.CF0
						bsU := kb.CF0
						for k := uint32(0); k < 4; k++ {
							sh := kb.M.ConstantU32(kb.TU32, k*8)
							qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
							qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
							xLo := kb.Extract(kb.TF32, xvLo, k)
							xHi := kb.Extract(kb.TF32, xvHi, k)
							bsG = kb.FMA(kb.LoadSharedF32(smemLutF32, ptrSLutF32, kb.BitAnd(qbG, c0F)), xLo, bsG)
							bsG = kb.FMA(kb.LoadSharedF32(smemLutF32, ptrSLutF32, kb.Shr(qbG, kb.C4)), xHi, bsG)
							bsU = kb.FMA(kb.LoadSharedF32(smemLutF32, ptrSLutF32, kb.BitAnd(qbU, c0F)), xLo, bsU)
							bsU = kb.FMA(kb.LoadSharedF32(smemLutF32, ptrSLutF32, kb.Shr(qbU, kb.C4)), xHi, bsU)
						}
						addVar(vG[0], kb.FMul(dG, bsG))
						addVar(vU[0], kb.FMul(dU, bsU))
					})
					kb.SubgroupBarrier()
				})
			} else if gateType == gguf.TypeQ8_0 {
				// 2-pass K-split: each pass loads 40 blocks/row (340 u32s = 85 vec4s/row, 10.9 KB LDS -> 10+ W/SM!).
				// Uniform WG loop so WorkgroupBarrier() is reached by all 128 threads even at tail WGs.
				c34 := kb.M.ConstantU32(kb.TU32, 34)
				nbHalf := kb.Shr(cols, kb.C6)        // 40 blocks/half
				halfRowW := kb.Shr(rowWords, kb.C1)  // 340 u32s/row/half
				halfRowV4 := kb.Shr(halfRowW, kb.C2) // 85 vec4s/row/half
				rowV4 := kb.Shr(rowWords, kb.C2)     // 170 vec4s/row
				nChunksHalf := kb.Shl(nbHalf, kb.C3) // 320 chunks/half / 32 lanes = 10 exact iters
				subBaseGH := kb.IMul(subID, halfRowW)
				subBaseUH := kb.IAdd(cHalfW, subBaseGH)
				laneRow := kb.Shr(lid, kb.C5) // 0..3
				laneInRow := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))

				kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(pass uint32) {
					passV4Off := kb.IMul(pass, halfRowV4)
					kb.ForU32DontUnroll(laneInRow, halfRowV4, kb.C32, func(jv uint32) {
						kb.If(kb.ULt(laneRow, remRows), func() {
							srcV4 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, jv))
							dstV4 := kb.IAdd(kb.IMul(laneRow, halfRowV4), jv)
							storeV4ToSmem(kb.C0, dstV4, kb.LoadVec4U32NT(gV4, srcV4))
							storeV4ToSmem(cHalfW, dstV4, kb.LoadVec4U32NT(uV4, srcV4))
						})
					})
					kb.SubgroupBarrier()

					bPassOff := kb.IMul(pass, nbHalf)
					kb.ForU32DontUnroll(lane, nChunksHalf, kb.C32, func(c uint32) {
						b := kb.Shr(c, kb.C3)
						q8 := kb.BitAnd(c, kb.C7)
						bOff := kb.IMul(b, c34)
						qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2)))
						dG := kb.UnpackFP16Low(smemU16At(subBaseGH, bOff))
						dU := kb.UnpackFP16Low(smemU16At(subBaseUH, bOff))
						qsG := smemU32Unaligned2At(subBaseGH, qsOff)
						qsU := smemU32Unaligned2At(subBaseUH, qsOff)
						bGlob := kb.IAdd(bPassOff, b)
						xv := kb.LoadVec4F32(xV4Buf[0], kb.IAdd(kb.Shl(bGlob, kb.C3), q8))
						bsG := kb.CF0
						bsU := kb.CF0
						for k := uint32(0); k < 4; k++ {
							sh := kb.M.ConstantU32(kb.TU32, k*8)
							xk := kb.Extract(kb.TF32, xv, k)
							wG := kb.S32ToF32(kb.BitFieldSExtract(qsG, sh, kb.C8))
							wU := kb.S32ToF32(kb.BitFieldSExtract(qsU, sh, kb.C8))
							bsG = kb.FMA(wG, xk, bsG)
							bsU = kb.FMA(wU, xk, bsU)
						}
						addVar(vG[0], kb.FMul(dG, bsG))
						addVar(vU[0], kb.FMul(dU, bsU))
					})
					kb.SubgroupBarrier()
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
				cBlkB := kb.M.ConstantU32(kb.TU32, blkBytes)
				c64 := kb.M.ConstantU32(kb.TU32, 64)

				// Precompute minimal loop-invariant IQ2_S smem offsets (eliminates redundant sSnW/sSnB/sScW/sScB/sDW/sDB
				// VGPRs -> drops VGPRs from 144 -> 96 and restores FULL 16 W/SM occupancy with LDS signMaskV4!)
				// Layout of 82-byte block_iq2_s (2 blocks = 164 B = 41 u32):
				//   b0 (off 0):  d@0(u16), qs@2(32B), signs@34(32B = qs+8u32!), qh@66(8B), scales@74(8B = qh+2u32!)
				//   b1 (off 82): d@82(w=20,bit16), qs@84, signs@116(=qs+8u32!), qh@148, scales@156(=qh+2u32!)
				var sQsW [2]uint32
				var sQsB [2]uint32
				var sQhW [2]uint32
				var sQhB [2]uint32
				var sQhShift, sIsHiHalf, sC0F, sC300, c20 uint32
				if gateType == gguf.TypeIQ2_S {
					sC0F = kb.M.ConstantU32(kb.TU32, 0x0F)
					sC300 = kb.M.ConstantU32(kb.TU32, 0x300)
					c20 = kb.M.ConstantU32(kb.TU32, 20)
					sIsHiHalf = kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
					sQhShift = kb.ISub(kb.C8, kb.Shl(l, kb.C1))
					for bi, bo := range [2]uint32{0, 82} {
						qsOff := kb.IAdd(kb.M.ConstantU32(kb.TU32, bo+2), lane)
						sQsW[bi] = kb.Shr(qsOff, kb.C2)
						sQsB[bi] = kb.Shl(kb.BitAnd(qsOff, kb.C3), kb.C3)
						qhOff := kb.IAdd(kb.M.ConstantU32(kb.TU32, bo+66), ib32)
						sQhW[bi] = kb.Shr(qhOff, kb.C2)
						sQhB[bi] = kb.Shl(kb.BitAnd(qhOff, kb.C3), kb.C3)
					}
				}

				decodeMeta := func(smemBase, bOff uint32, bi int) (uint32, uint32, uint32) {
					var db, gIdx, sIdx uint32
					if gateType == gguf.TypeIQ2_XXS {
						d := kb.UnpackFP16Low(smemU16At(smemBase, bOff))
						c28 := kb.M.ConstantU32(kb.TU32, 28)
						c127 := kb.M.ConstantU32(kb.TU32, 127)
						subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
						gIdx = smemU8At(smemBase, kb.IAdd(subOff, l))
						aux1 := smemU32Unaligned2At(smemBase, kb.IAdd(subOff, kb.C4))
						db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, c28)))), kb.CFQuarter)
						sIdx = kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), c127)
					} else {
						var d uint32
						if bi == 0 {
							d = kb.UnpackFP16Low(kb.LoadSharedU32(smemW, ptrSmemW, smemBase))
						} else {
							dW := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(smemBase, c20))
							d = kb.UnpackFP16Low(kb.Shr(dW, kb.C16))
						}
						qsIdx := kb.IAdd(smemBase, sQsW[bi])
						qsB := kb.BitFieldUExtract(kb.LoadSharedU32(smemW, ptrSmemW, qsIdx), sQsB[bi], kb.C8)
						sIdx = kb.BitFieldUExtract(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(qsIdx, kb.C8)), sQsB[bi], kb.C8)
						qhIdx := kb.IAdd(smemBase, sQhW[bi])
						qhB := kb.BitFieldUExtract(kb.LoadSharedU32(smemW, ptrSmemW, qhIdx), sQhB[bi], kb.C8)
						scB := kb.BitFieldUExtract(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(qhIdx, kb.C2)), sQhB[bi], kb.C8)
						scNib := kb.Select(kb.TU32, sIsHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, sC0F))
						db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
						gIdx = kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, sQhShift), sC300))
					}
					return db, gIdx, sIdx
				}

				// Shared-X fused Gate+Up block evaluation: reads pre-loaded LDS weights & compact LDS signMask LUT!
				evalPairBlock := func(gBase, uBase, bOff, xIdx uint32, bi int) {
					dbG, gIdxG, sIdxG := decodeMeta(gBase, bOff, bi)
					dbU, gIdxU, sIdxU := decodeMeta(uBase, bOff, bi)
					g4G := kb.LoadVec4U32(gridF16V4, gIdxG)
					g4U := kb.LoadVec4U32(gridF16V4, gIdxU)
					xv0_0 := kb.LoadVec4F32(xV4Buf[0], xIdx)
					xv1_0 := kb.LoadVec4F32(xV4Buf[0], kb.IAdd(xIdx, kb.C1))

					var smG, smU [4]uint32
					if gateType == gguf.TypeIQ2_S {
						loG := kb.LoadSharedVec2U32(smemSign16, ptrSSign16, tVec2U32, kb.BitAnd(sIdxG, sC0F))
						hiG := kb.LoadSharedVec2U32(smemSign16, ptrSSign16, tVec2U32, kb.Shr(sIdxG, kb.C4))
						loU := kb.LoadSharedVec2U32(smemSign16, ptrSSign16, tVec2U32, kb.BitAnd(sIdxU, sC0F))
						hiU := kb.LoadSharedVec2U32(smemSign16, ptrSSign16, tVec2U32, kb.Shr(sIdxU, kb.C4))
						smG = [4]uint32{kb.Extract(kb.TU32, loG, 0), kb.Extract(kb.TU32, loG, 1), kb.Extract(kb.TU32, hiG, 0), kb.Extract(kb.TU32, hiG, 1)}
						smU = [4]uint32{kb.Extract(kb.TU32, loU, 0), kb.Extract(kb.TU32, loU, 1), kb.Extract(kb.TU32, hiU, 0), kb.Extract(kb.TU32, hiU, 1)}
					} else {
						sm4G := kb.LoadSharedVec4U32(smemSign, ptrSSign, sIdxG)
						sm4U := kb.LoadSharedVec4U32(smemSign, ptrSSign, sIdxU)
						for wi := uint32(0); wi < 4; wi++ {
							smG[wi] = kb.Extract(kb.TU32, sm4G, wi)
							smU[wi] = kb.Extract(kb.TU32, sm4U, wi)
						}
					}

					var wG, wU [8]uint32
					for wi := uint32(0); wi < 4; wi++ {
						pG := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, pG, kb.GLSL, GLSLUnpackHalf2x16, kb.BitXor(kb.Extract(kb.TU32, g4G, wi), smG[wi]))
						wG[wi*2+0] = kb.Extract(kb.TF32, pG, 0)
						wG[wi*2+1] = kb.Extract(kb.TF32, pG, 1)
						pU := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, pU, kb.GLSL, GLSLUnpackHalf2x16, kb.BitXor(kb.Extract(kb.TU32, g4U, wi), smU[wi]))
						wU[wi*2+0] = kb.Extract(kb.TF32, pU, 0)
						wU[wi*2+1] = kb.Extract(kb.TF32, pU, 1)
					}
					dotPair := func(t uint32, xv0, xv1 uint32) {
						x0 := kb.Extract(kb.TF32, xv0, 0)
						x1 := kb.Extract(kb.TF32, xv0, 1)
						x2 := kb.Extract(kb.TF32, xv0, 2)
						x3 := kb.Extract(kb.TF32, xv0, 3)
						x4 := kb.Extract(kb.TF32, xv1, 0)
						x5 := kb.Extract(kb.TF32, xv1, 1)
						x6 := kb.Extract(kb.TF32, xv1, 2)
						x7 := kb.Extract(kb.TF32, xv1, 3)
						sG := kb.FMul(wG[0], x0)
						sG = kb.FMA(wG[1], x1, sG)
						sG = kb.FMA(wG[2], x2, sG)
						sG = kb.FMA(wG[3], x3, sG)
						sG = kb.FMA(wG[4], x4, sG)
						sG = kb.FMA(wG[5], x5, sG)
						sG = kb.FMA(wG[6], x6, sG)
						sG = kb.FMA(wG[7], x7, sG)
						sU := kb.FMul(wU[0], x0)
						sU = kb.FMA(wU[1], x1, sU)
						sU = kb.FMA(wU[2], x2, sU)
						sU = kb.FMA(wU[3], x3, sU)
						sU = kb.FMA(wU[4], x4, sU)
						sU = kb.FMA(wU[5], x5, sU)
						sU = kb.FMA(wU[6], x6, sU)
						sU = kb.FMA(wU[7], x7, sU)
						addVar(vG[t], kb.FMul(dbG, sG))
						addVar(vU[t], kb.FMul(dbU, sU))
					}
					dotPair(0, xv0_0, xv1_0)
					for t := uint32(1); t < uint32(maxK); t++ {
						kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), func() {
							xv0 := kb.LoadVec4F32(xV4Buf[t], xIdx)
							xv1 := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xIdx, kb.C1))
							dotPair(t, xv0, xv1)
						})
					}
				}

				// All 5 pairs (full 4-row Gate+Up tile) are ALREADY hot in LDS -> ZERO global weight loads & ZERO barriers!
				kb.ForU32DontUnroll(kb.C0, nPairs, kb.C1, func(p uint32) {
					pOffW := kb.IMul(p, cPairW)
					gP := kb.IAdd(subBaseG, pOffW)
					uP := kb.IAdd(subBaseU, pOffW)
					b0 := kb.Shl(p, kb.C1)
					x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
					x1Idx := kb.IAdd(x0Idx, c64)
					evalPairBlock(gP, uP, kb.C0, x0Idx, 0)
					evalPairBlock(gP, uP, cBlkB, x1Idx, 1)
				})
			}

			for k := uint32(0); k < uint32(maxK); k++ {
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

// BatchUniqueExpertDownV2Shader is the Phase 11 high-bandwidth GPU MoE Down projection kernel!
// Key upgrades over V1 (184 GB/s / 29% -> target 500+ GB/s / 80%+):
//   - Uniform WG-level early exit on uIdx >= numUnique BEFORE smemLut load & WorkgroupBarrier!
//   - 16 rows/WG (4 rows/Wave32 x 4 waves -> 4x fewer WGs: 25,600 -> 6,400 WGs!).
//   - ZERO IDLE SIMD LANES for Cols=640:
//   - IQ4_NL (80 chunks/row = 16 lanes x 5 exact iters): 2 rows/wave simultaneously (720 B = 180 u32s coalesced!), 2 pairs = 4 rows/wave!
//   - Q2_0   (40 chunks/row =  8 lanes x 5 exact iters): 4 rows/wave simultaneously (720 B = 180 u32s coalesced!), 1 burst = 4 rows/wave!
//   - Q5_0   (80 chunks/row = 16 lanes x 5 exact iters): 2 rows/wave simultaneously (880 B = 220 u32s coalesced!), 2 pairs = 4 rows/wave!
//   - Software-pipelined 2nd-pair prefetch for IQ4_NL & Q5_0 + butterfly SubgroupShuffleXorF32 reduction!
//
// Grid = (ceil(Rows/16), NumUnique or maxSlots, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func BatchUniqueExpertDownV2Shader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// Per-wave LDS holds 2 rows (IQ4_NL: 180 u32, Q5_0: 220 u32) or 4 rows (Q2_0: 180 u32)!
	var waveWords uint32 = 184
	if downType == gguf.TypeQ5_0 {
		waveWords = 224
	} else if downType == gguf.TypeQ8_0 {
		waveWords = 344 // 2 rows x 170 u32 (20 blocks x 34 B = 680 B/row -> 5.5 KB LDS = 16 W/SM!)
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * waveWords)
	var smemLut, ptrSmemLut uint32
	if downType == gguf.TypeIQ4_NL {
		smemLut, ptrSmemLut = kb.DeclareWorkgroupF32(16)
	} else if downType == gguf.TypeQ2_0 {
		// 64-byte packed FP16 LUT for Q2_0: 16 nibbles -> exact FP16 pair (q0-1, q1-1) -> UnpackHalf2x16!
		smemLut, ptrSmemLut = kb.DeclareWorkgroupU32(16)
	}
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

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.LoadPC(6, kb.TU32)
	kb.M.Op(OpStore, vUniq, numUniqPC)
	cIndirect := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	kb.If(kb.IEq(numUniqPC, cIndirect), func() {
		kb.M.Op(OpStore, vUniq, kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64)), kb.C1))
	})
	numUnique := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, numUnique, vUniq)

	// Uniform WG-level early exit BEFORE smemLut load & WorkgroupBarrier!
	kb.If(kb.ULt(uIdx, numUnique), func() {
		if downType == gguf.TypeIQ4_NL {
			lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(4, kb.TU64))
			kb.If(kb.ULt(lid, kb.C16), func() {
				kb.StoreSharedF32(smemLut, ptrSmemLut, lid, kb.LoadS8AsF32(lutS8, lid))
			})
			kb.WorkgroupBarrier()
		} else if downType == gguf.TypeQ2_0 {
			kb.If(kb.ULt(lid, kb.C16), func() {
				// Map 2-bit code {0,1,2,3} -> exact FP16 {-1.0=0xBC00, 0.0=0x0000, 1.0=0x3C00, 2.0=0x4000}
				cBC00 := kb.M.ConstantU32(kb.TU32, 0xBC00)
				c3C00 := kb.M.ConstantU32(kb.TU32, 0x3C00)
				c4000 := kb.M.ConstantU32(kb.TU32, 0x4000)
				q2f16 := func(q uint32) uint32 {
					v01 := kb.Select(kb.TU32, kb.IEq(q, kb.C0), cBC00, kb.C0)
					v23 := kb.Select(kb.TU32, kb.IEq(q, kb.C2), c3C00, c4000)
					return kb.Select(kb.TU32, kb.ULt(q, kb.C2), v01, v23)
				}
				lo := q2f16(kb.BitAnd(lid, kb.C3))
				hi := q2f16(kb.Shr(lid, kb.C2))
				kb.StoreSharedU32(smemLut, ptrSmemLut, lid, kb.BitOr(lo, kb.Shl(hi, kb.C16)))
			})
			kb.WorkgroupBarrier()
		}

		rows := kb.LoadPC(7, kb.TU32)
		cols := kb.LoadPC(8, kb.TU32)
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

		cWaveW := kb.M.ConstantU32(kb.TU32, waveWords)
		subBase := kb.IMul(subID, cWaveW)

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

		rowWaveBase := kb.IAdd(kb.Shl(wgX, kb.C4), kb.Shl(subID, kb.C2)) // wgX*16 + subID*4

		switch downType {
		case gguf.TypeIQ4_NL:
			// 2 rows simultaneously per Wave32 (16 lanes/row, 80 chunks / 16 = 5 EXACT iters -> 0% idle lanes!), 2 pairs = 4 rows/wave!
			c15 := kb.M.ConstantU32(kb.TU32, 15)
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			nb := kb.Shr(cols, kb.C5)               // 20 for cols=640
			rowBytesU32 := kb.IMul(nb, c18)         // 360 B
			pairWords := kb.Shr(rowBytesU32, kb.C1) // 2*360/4 = 180 u32s
			nChunks := kb.Shl(nb, kb.C2)            // 80 chunks/row

			rHalf := kb.Shr(lane, kb.C4)   // 0..1
			lane16 := kb.BitAnd(lane, c15) // 0..15
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			// Preload pair 0 (rows 0..1 = 720 B = 45 vec4u32!) using ONLY 2 x 128-bit LoadVec4U32 bursts,
			// then pipeline pair 1 (rows 2..3) while computing pair 0!
			pair0Addr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			pair1Addr := kb.IAddU64(pair0Addr, kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1)))
			w0V4 := kb.U64ToBuf(kb.PtrBufVec4U32, pair0Addr)
			w1V4 := kb.U64ToBuf(kb.PtrBufVec4U32, pair1Addr)
			pairV4 := kb.Shr(pairWords, kb.C2) // 45 for cols=640
			remV4 := kb.ISub(pairV4, kb.C32)   // 13
			tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
			vLast0 := kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnV4U32, vLast0, StorageFunction)

			p0V4 := kb.LoadVec4U32NT(w0V4, lane)
			kb.If(kb.ULt(lane, remV4), func() {
				kb.M.Op(OpStore, vLast0, kb.LoadVec4U32NT(w0V4, kb.IAdd(lane, kb.C32)))
			})

			storeV4Burst := func(v0, vLastPtr uint32) {
				b0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
				kb.StoreSharedU32(smemW, ptrSmemW, b0, kb.Extract(kb.TU32, v0, 0))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C1), kb.Extract(kb.TU32, v0, 1))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C2), kb.Extract(kb.TU32, v0, 2))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C3), kb.Extract(kb.TU32, v0, 3))
				kb.If(kb.ULt(lane, remV4), func() {
					vl := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TVec4U32, vl, vLastPtr)
					b1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
					kb.StoreSharedU32(smemW, ptrSmemW, b1, kb.Extract(kb.TU32, vl, 0))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C1), kb.Extract(kb.TU32, vl, 1))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C2), kb.Extract(kb.TU32, vl, 2))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C3), kb.Extract(kb.TU32, vl, 3))
				})
				kb.SubgroupBarrier()
			}

			evalPair := func(pairIdx uint32, doPrefetchNext bool) {
				for k := 0; k < 4; k++ {
					kb.M.Op(OpStore, vAcc[k], kb.CF0)
				}
				var p1V4 uint32
				vLast1 := kb.M.NewID()
				if doPrefetchNext {
					kb.M.Op(OpVariable, tPtrFnV4U32, vLast1, StorageFunction)
					p1V4 = kb.LoadVec4U32NT(w1V4, lane)
					kb.If(kb.ULt(lane, remV4), func() {
						kb.M.Op(OpStore, vLast1, kb.LoadVec4U32NT(w1V4, kb.IAdd(lane, kb.C32)))
					})
				}

				kb.ForU32DontUnroll(lane16, nChunks, kb.C16, func(c uint32) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c18))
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

				// 16-lane butterfly reduction (4 instructions, ZERO LDS!)
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, pairIdx*2), rHalf))
				for k := uint32(0); k < 4; k++ {
					emitOne := func() {
						av := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, av, vAcc[k])
						s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C8))
						kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
							outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
							kb.StoreF32(outBuf, outIdx, s)
						})
					}
					if k == 0 {
						emitOne()
					} else {
						kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, k)), emitOne)
					}
				}

				// Store prefetched pair 1 into smemW for the second half!
				if doPrefetchNext {
					storeV4Burst(p1V4, vLast1)
				}
			}

			// Store pair 0 into smemW -> compute pair 0 (overlapping pair 1 prefetch!) -> compute pair 1!
			storeV4Burst(p0V4, vLast0)
			evalPair(0, true)
			evalPair(1, false)

		case gguf.TypeQ2_0:
			// 4 rows simultaneously per Wave32 (8 lanes/row, 40 chunks / 8 = 5 EXACT iters -> 0% idle lanes!), 1 burst = 720 B!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)       // 10 for cols=640
			rowBytesU32 := kb.IMul(nb, c18) // 180 B
			quadWords := rowBytesU32        // 4 * 180 / 4 = 180 u32s = 45 vec4u32!
			nChunks := kb.Shl(nb, kb.C2)    // 40 chunks/row

			rQuad := kb.Shr(lane, kb.C3)    // 0..3
			lane8 := kb.BitAnd(lane, kb.C7) // 0..7
			isQuadLeader := kb.IEq(lane8, kb.C0)
			rQuadByteOff := kb.IMul(rQuad, rowBytesU32)

			quadAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			wV4 := kb.U64ToBuf(kb.PtrBufVec4U32, quadAddr)
			quadV4 := kb.Shr(quadWords, kb.C2) // 45
			remQ4 := kb.ISub(quadV4, kb.C32)   // 13

			// 2 x 128-bit Nontemporal LoadVec4U32NT bursts (512B + 208B = 720B) -> keeps X pinned in L0$!
			qv0 := kb.LoadVec4U32NT(wV4, lane)
			qb0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
			kb.StoreSharedU32(smemW, ptrSmemW, qb0, kb.Extract(kb.TU32, qv0, 0))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb0, kb.C1), kb.Extract(kb.TU32, qv0, 1))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb0, kb.C2), kb.Extract(kb.TU32, qv0, 2))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb0, kb.C3), kb.Extract(kb.TU32, qv0, 3))
			kb.If(kb.ULt(lane, remQ4), func() {
				qv1 := kb.LoadVec4U32NT(wV4, kb.IAdd(lane, kb.C32))
				qb1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
				kb.StoreSharedU32(smemW, ptrSmemW, qb1, kb.Extract(kb.TU32, qv1, 0))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb1, kb.C1), kb.Extract(kb.TU32, qv1, 1))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb1, kb.C2), kb.Extract(kb.TU32, qv1, 2))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(qb1, kb.C3), kb.Extract(kb.TU32, qv1, 3))
			})
			kb.SubgroupBarrier()

			for k := 0; k < 4; k++ {
				kb.M.Op(OpStore, vAcc[k], kb.CF0)
			}
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			kb.ForU32DontUnroll(lane8, nChunks, kb.C8, func(c uint32) {
				b := kb.Shr(c, kb.C2)
				q4 := kb.BitAnd(c, kb.C3)
				bOff := kb.IAdd(rQuadByteOff, kb.IMul(b, c18))
				d := kb.UnpackFP16Low(smemU16(bOff))
				qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
				// Decode 16 Q2_0 weights via 64B packed FP16 LDS LUT (8 UnpackHalf2x16 instead of 64 ALU ops!)
				var wVals [16]uint32
				for k := uint32(0); k < 8; k++ {
					nib := kb.BitAnd(kb.Shr(qsW, kb.M.ConstantU32(kb.TU32, k*4)), c0F)
					p2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.LoadSharedU32(smemLut, ptrSmemLut, nib))
					wVals[k*2+0] = kb.Extract(kb.TF32, p2, 0)
					wVals[k*2+1] = kb.Extract(kb.TF32, p2, 1)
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

			// 8-lane butterfly reduction (3 instructions!) -> 4 rows written in parallel!
			row := kb.IAdd(rowWaveBase, rQuad)
			for k := uint32(0); k < 4; k++ {
				emitOne := func() {
					av := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, av, vAcc[k])
					s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
					s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
					s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
					kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, rows)), func() {
						outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
						kb.StoreF32(outBuf, outIdx, s)
					})
				}
				if k == 0 {
					emitOne()
				} else {
					kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, k)), emitOne)
				}
			}

		case gguf.TypeQ5_0:
			// 2 rows simultaneously per Wave32 (16 lanes/row, 80 chunks / 16 = 5 EXACT iters -> 0% idle!), 2 pairs = 4 rows/wave!
			c15 := kb.M.ConstantU32(kb.TU32, 15)
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)               // 20
			rowBytesU32 := kb.IMul(nb, c22)         // 440 B
			pairWords := kb.Shr(rowBytesU32, kb.C1) // 220 u32s
			nChunks := kb.Shl(nb, kb.C2)            // 80 chunks/row

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(pairIdx uint32) {
				rowPairBase := kb.IAdd(rowWaveBase, kb.Shl(pairIdx, kb.C1))
				pairAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowPairBase), kb.U32ToU64(rowBytesU32)))
				wU32 := kb.U64ToBuf(kb.PtrBufU32, pairAddr)
				kb.ForU32(lane, pairWords, kb.C32, func(wi uint32) {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
				})
				kb.SubgroupBarrier()

				for k := 0; k < 4; k++ {
					kb.M.Op(OpStore, vAcc[k], kb.CF0)
				}
				kb.ForU32DontUnroll(lane16, nChunks, kb.C16, func(c uint32) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c22))
					d := kb.UnpackFP16Low(smemU16(bOff))
					qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
					jBase := kb.Shl(q4, kb.C2)
					var wLo, wHi [4]uint32
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
						jk := kb.IAdd(jBase, kb.M.ConstantU32(kb.TU32, k))
						xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
						xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
						wLo[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
						wHi[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xvLo := kb.LoadVec4F32(xV4Buf[t], xBaseV4)
							xvHi := kb.LoadVec4F32(xV4Buf[t], kb.IAdd(xBaseV4, kb.C4))
							bs := kb.FMul(wLo[0], kb.Extract(kb.TF32, xvLo, 0))
							bs = kb.FMA(wHi[0], kb.Extract(kb.TF32, xvHi, 0), bs)
							bs = kb.FMA(wLo[1], kb.Extract(kb.TF32, xvLo, 1), bs)
							bs = kb.FMA(wHi[1], kb.Extract(kb.TF32, xvHi, 1), bs)
							bs = kb.FMA(wLo[2], kb.Extract(kb.TF32, xvLo, 2), bs)
							bs = kb.FMA(wHi[2], kb.Extract(kb.TF32, xvHi, 2), bs)
							bs = kb.FMA(wLo[3], kb.Extract(kb.TF32, xvLo, 3), bs)
							bs = kb.FMA(wHi[3], kb.Extract(kb.TF32, xvHi, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, t)), doOne)
						}
					}
				})

				row := kb.IAdd(rowPairBase, rHalf)
				for k := uint32(0); k < 4; k++ {
					emitOne := func() {
						av := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, av, vAcc[k])
						s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
						s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C8))
						kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
							outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
							kb.StoreF32(outBuf, outIdx, s)
						})
					}
					if k == 0 {
						emitOne()
					} else {
						kb.If(kb.UGt(count, kb.M.ConstantU32(kb.TU32, k)), emitOne)
					}
				}
			})
		}
	})
	return kb.EndMain()
}

// BatchMultiExpertDownAccumV2Shader is the V2 high-bandwidth Down+Accum kernel for per-hit (T=1 & MTP) MoE!
// Key upgrades over V1 (BatchMultiExpertDownAccumShader):
//   - 16 rows/WG (4 rows/Wave32 x 4 waves -> 4x fewer WGs: 640 -> 160 WGs!).
//   - ZERO IDLE SIMD LANES for Cols=640:
//   - Q2_0   (40 chunks/row =  8 lanes x 5 exact iters): 4 rows/wave simultaneously (180 u32s = 720 B coalesced burst!).
//   - IQ4_NL (80 chunks/row = 16 lanes x 5 exact iters): 2 software-pipelined pairs of 2 rows (180 u32s = 720 B/pair!).
//   - Q5_0   (80 chunks/row = 16 lanes x 5 exact iters): 2 pairs of 2 rows (220 u32s = 880 B/pair!).
//   - Accumulates weighted partial sums across all hits h BEFORE a single butterfly reduction (10x fewer shuffles!).
//
// Grid = (ceil(Rows/16), T, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func BatchMultiExpertDownAccumV2Shader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	var waveWords uint32 = 184
	if downType == gguf.TypeQ5_0 {
		waveWords = 224
	} else if downType == gguf.TypeQ8_0 {
		waveWords = 344 // 2 rows x 170 u32 (20 blocks x 34 B = 680 B/row -> 5.5 KB LDS = 16 W/SM!)
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * waveWords)
	var smemLut, ptrSmemLut uint32
	if downType == gguf.TypeIQ4_NL {
		smemLut, ptrSmemLut = kb.DeclareWorkgroupF32(16)
	} else if downType == gguf.TypeQ2_0 {
		// 64-byte packed FP16 LUT for Q2_0: 16 nibbles -> exact FP16 pair (q0-1, q1-1) -> UnpackHalf2x16!
		smemLut, ptrSmemLut = kb.DeclareWorkgroupU32(16)
	}
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnV4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
	vTot0 := kb.M.NewID()
	vTot1 := kb.M.NewID()
	vLast0 := kb.M.NewID()
	vLast1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vTot0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vTot1, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnV4U32, vLast0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnV4U32, vLast1, StorageFunction)
	_ = tPtrFnU32
	kb.M.Op(OpStore, vTot0, kb.CF0)
	kb.M.Op(OpStore, vTot1, kb.CF0)

	wgX := kb.WGIdX()
	tokIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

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

	kb.If(kb.ULt(tokIdx, batchT), func() {
		rowWaveBase := kb.IAdd(kb.Shl(wgX, kb.C4), kb.Shl(subID, kb.C2)) // wgX*16 + subID*4
		planAddr := kb.LoadPC(0, kb.TU64)
		rangesAddr := kb.LoadPC(1, kb.TU64)
		planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
		planF32 := kb.U64ToBuf(kb.PtrBufF32, planAddr)
		rangesU32 := kb.U64ToBuf(kb.PtrBufU32, rangesAddr)
		rangesF32 := kb.U64ToBuf(kb.PtrBufF32, rangesAddr)
		hidBaseAddr := kb.LoadPC(2, kb.TU64)
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		cWaveW := kb.M.ConstantU32(kb.TU32, waveWords)
		subBase := kb.IMul(subID, cWaveW)

		rBase := kb.Shl(tokIdx, kb.C2)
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
		addTot := func(vPtr, delta uint32) {
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vPtr)
			kb.M.Op(OpStore, vPtr, kb.FAdd(cur, delta))
		}

		switch downType {
		case gguf.TypeQ2_0:
			// 4 rows simultaneously per Wave32 (8 lanes/row, 40 chunks / 8 = 5 exact iters -> 0% idle lanes!), 1 burst = 720 B!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBytesU32 := kb.IMul(nb, c18) // 180 B
			quadWords := rowBytesU32        // 4 * 180 / 4 = 180 u32s!
			nChunks := kb.Shl(nb, kb.C2)    // 40 chunks/row

			rQuad := kb.Shr(lane, kb.C3)    // 0..3
			lane8 := kb.BitAnd(lane, kb.C7) // 0..7
			isQuadLeader := kb.IEq(lane8, kb.C0)
			rQuadByteOff := kb.IMul(rQuad, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))

			kb.ForU32DontUnroll(startHit, endHit, kb.C1, func(h uint32) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
				wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dAddr, rowOff64))

				// 1 coalesced 180-u32 (720 B) burst for all 4 rows!
				for wi := uint32(0); wi < 5; wi++ {
					idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(wU32, idx))
				}
				kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), quadWords), func() {
					idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(wU32, idx))
				})
				kb.SubgroupBarrier()

				dot := kb.ForU32AccumNDontUnroll(lane8, nChunks, kb.C8, []uint32{kb.CF0}, func(c uint32, accs []uint32) []uint32 {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rQuadByteOff, kb.IMul(b, c18))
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
					return []uint32{kb.FMA(d, bs, accs[0])}
				})
				addTot(vTot0, kb.FMul(wF32, dot[0]))
			})

			av := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, av, vTot0)
			s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
			s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
			s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
			row := kb.IAdd(rowWaveBase, rQuad)
			kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, rows)), func() {
				outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
				prev := kb.LoadF32(outBuf, outIdx)
				kb.StoreF32(outBuf, outIdx, kb.FMA(shScale, prev, s))
			})

		case gguf.TypeIQ4_NL:
			// 2 rows simultaneously per Wave32 (16 lanes/row, 80 chunks / 16 = 5 exact iters -> 0% idle!), 2 pipelined pairs!
			c15 := kb.M.ConstantU32(kb.TU32, 15)
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			nb := kb.Shr(cols, kb.C5)               // 20
			rowBytesU32 := kb.IMul(nb, c18)         // 360 B
			pairWords := kb.Shr(rowBytesU32, kb.C1) // 180 u32s
			nChunks := kb.Shl(nb, kb.C2)            // 80 chunks/row

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

			kb.ForU32DontUnroll(startHit, endHit, kb.C1, func(h uint32) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)

				pair0Addr := kb.IAddU64(dAddr, rowOff64)
				pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)
				w0V4 := kb.U64ToBuf(kb.PtrBufVec4U32, pair0Addr)
				w1V4 := kb.U64ToBuf(kb.PtrBufVec4U32, pair1Addr)
				pairV4 := kb.Shr(pairWords, kb.C2) // 45 vec4u32 = 720 B
				remV4 := kb.ISub(pairV4, kb.C32)   // 13

				// 2 x 128-bit nontemporal LoadVec4U32NT bursts for pair 0 -> smemW!
				p0V4 := kb.LoadVec4U32NT(w0V4, lane)
				kb.If(kb.ULt(lane, remV4), func() {
					kb.M.Op(OpStore, vLast0, kb.LoadVec4U32NT(w0V4, kb.IAdd(lane, kb.C32)))
				})
				storeV4 := func(v0, vLPtr uint32) {
					b0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
					kb.StoreSharedU32(smemW, ptrSmemW, b0, kb.Extract(kb.TU32, v0, 0))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C1), kb.Extract(kb.TU32, v0, 1))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C2), kb.Extract(kb.TU32, v0, 2))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b0, kb.C3), kb.Extract(kb.TU32, v0, 3))
					kb.If(kb.ULt(lane, remV4), func() {
						vl := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TVec4U32, vl, vLPtr)
						b1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
						kb.StoreSharedU32(smemW, ptrSmemW, b1, kb.Extract(kb.TU32, vl, 0))
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C1), kb.Extract(kb.TU32, vl, 1))
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C2), kb.Extract(kb.TU32, vl, 2))
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(b1, kb.C3), kb.Extract(kb.TU32, vl, 3))
					})
					kb.SubgroupBarrier()
				}
				storeV4(p0V4, vLast0)

				// Start prefetching pair 1 via 128-bit LoadVec4U32NT BEFORE ALU of pair 0!
				p1V4 := kb.LoadVec4U32NT(w1V4, lane)
				kb.If(kb.ULt(lane, remV4), func() {
					kb.M.Op(OpStore, vLast1, kb.LoadVec4U32NT(w1V4, kb.IAdd(lane, kb.C32)))
				})

				evalHalf := func() uint32 {
					res := kb.ForU32AccumNDontUnroll(lane16, nChunks, kb.C16, []uint32{kb.CF0}, func(c uint32, accs []uint32) []uint32 {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c18))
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
						return []uint32{kb.FMA(d, bs, accs[0])}
					})
					return res[0]
				}

				addTot(vTot0, kb.FMul(wF32, evalHalf()))
				storeV4(p1V4, vLast1)
				addTot(vTot1, kb.FMul(wF32, evalHalf()))
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				vPtr := vTot0
				if pairIdx == 1 {
					vPtr = vTot1
				}
				av := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, av, vPtr)
				s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outBuf, outIdx)
					kb.StoreF32(outBuf, outIdx, kb.FMA(shScale, prev, s))
				})
			}

		case gguf.TypeQ5_0:
			// 2 rows simultaneously per Wave32 (16 lanes/row, 80 chunks / 16 = 5 exact iters -> 0% idle!), 2 pairs = 4 rows/wave!
			c15 := kb.M.ConstantU32(kb.TU32, 15)
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)               // 20
			rowBytesU32 := kb.IMul(nb, c22)         // 440 B
			pairWords := kb.Shr(rowBytesU32, kb.C1) // 220 u32s
			nChunks := kb.Shl(nb, kb.C2)            // 80 chunks/row

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

			kb.ForU32DontUnroll(startHit, endHit, kb.C1, func(h uint32) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)

				for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
					pAddr := kb.IAddU64(dAddr, rowOff64)
					vPtr := vTot0
					if pairIdx == 1 {
						pAddr = kb.IAddU64(pAddr, pair2Off64)
						vPtr = vTot1
					}
					wU32 := kb.U64ToBuf(kb.PtrBufU32, pAddr)
					kb.ForU32(lane, pairWords, kb.C32, func(wi uint32) {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, wi), kb.LoadU32(wU32, wi))
					})
					kb.SubgroupBarrier()

					res := kb.ForU32AccumNDontUnroll(lane16, nChunks, kb.C16, []uint32{kb.CF0}, func(c uint32, accs []uint32) []uint32 {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c22))
						d := kb.UnpackFP16Low(smemU16(bOff))
						qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
						jBase := kb.Shl(q4, kb.C2)
						xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
						xvLo := kb.LoadVec4F32(xV4Buf, xBaseV4)
						xvHi := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.C4))
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							qb := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, k*8), kb.C8)
							jk := kb.IAdd(jBase, kb.M.ConstantU32(kb.TU32, k))
							xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
							xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
							w0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
							w1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
							bs = kb.FMA(w0, kb.Extract(kb.TF32, xvLo, k), bs)
							bs = kb.FMA(w1, kb.Extract(kb.TF32, xvHi, k), bs)
						}
						return []uint32{kb.FMA(d, bs, accs[0])}
					})
					addTot(vPtr, kb.FMul(wF32, res[0]))
				}
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				vPtr := vTot0
				if pairIdx == 1 {
					vPtr = vTot1
				}
				av := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, av, vPtr)
				s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outBuf, outIdx)
					kb.StoreF32(outBuf, outIdx, kb.FMA(shScale, prev, s))
				})
			}

		case gguf.TypeQ8_0:
			// 2 rows simultaneously per Wave32 (16 lanes/row, 160 chunks / 16 = 10 exact iters -> 0% idle!), 2 pairs = 4 rows/wave!
			c15 := kb.M.ConstantU32(kb.TU32, 15)
			c34 := kb.M.ConstantU32(kb.TU32, 34)
			nb := kb.Shr(cols, kb.C5)               // 20
			rowBytesU32 := kb.IMul(nb, c34)         // 680 B
			pairWords := kb.Shr(rowBytesU32, kb.C1) // 340 u32s
			nChunks := kb.Shl(nb, kb.C3)            // 160 chunks/row

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

			kb.ForU32DontUnroll(startHit, endHit, kb.C1, func(h uint32) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planU64, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planF32, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U32ToU64(kb.C4)))
				xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)

				pair0Addr := kb.IAddU64(dAddr, rowOff64)
				pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)

				for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
					pAddr := pair0Addr
					vPtr := vTot0
					if pairIdx == 1 {
						pAddr = pair1Addr
						vPtr = vTot1
					}
					wU32 := kb.U64ToBuf(kb.PtrBufU32, pAddr)
					kb.ForU32DontUnroll(lane, pairWords, kb.C32, func(idx uint32) {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(wU32, idx))
					})
					kb.SubgroupBarrier()

					res := kb.ForU32AccumNDontUnroll(lane16, nChunks, kb.C16, []uint32{kb.CF0}, func(c uint32, accs []uint32) []uint32 {
						b := kb.Shr(c, kb.C3)
						q8 := kb.BitAnd(c, kb.C7)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c34))
						d := kb.UnpackFP16Low(smemU16(bOff))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2))))
						xv := kb.LoadVec4F32(xV4Buf, kb.IAdd(kb.Shl(b, kb.C3), q8))
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							sh := kb.M.ConstantU32(kb.TU32, k*8)
							w := kb.S32ToF32(kb.BitFieldSExtract(qsW, sh, kb.C8))
							bs = kb.FMA(w, kb.Extract(kb.TF32, xv, k), bs)
						}
						return []uint32{kb.FMA(d, bs, accs[0])}
					})
					addTot(vPtr, kb.FMul(wF32, res[0]))
				}
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				vPtr := vTot0
				if pairIdx == 1 {
					vPtr = vTot1
				}
				av := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, av, vPtr)
				s := kb.FAdd(av, kb.SubgroupShuffleXorF32(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXorF32(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outBuf, outIdx)
					kb.StoreF32(outBuf, outIdx, kb.FMA(shScale, prev, s))
				})
			}
		}
	})
	return kb.EndMain()
}
