package spirv

import "github.com/sasasin/sinference/internal/gguf"

// BatchUniqueExpertGateUpSwiGLUV2Shader is the Phase 11 high-bandwidth GPU MoE Gate+Up+SwiGLU kernel!
// Key upgrades over V1 (280 GB/s / 44% -> target 500+ GB/s / 80%+):
//   - Early uniform exit on uIdx >= numUnique BEFORE any LDS/barrier work (dead megakernel slots exit in ~2 ns!).
//   - Pre-converted FP16 LUTs (gridF16 + signMaskF16) with 128-bit LoadVec4U32 + BitXor + UnpackHalf2x16.
//   - Simultaneous Gate+Up smemW + 4-VGPR software-pipelined prefetch of next pair (100% overlaps GDDR6 loads with ALU!)
//   - Shared X loads: loads xv0, xv1 ONCE per block and dots against BOTH Gate & Up in registers (halves X traffic & branches!).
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

	// Per-wave LDS for Gate+Up weight pair:
	//   IQ2_S: 2 x 42 = 84 u32s/wave (4 x 84 = 336 u32s = 1,344 B)
	//   IQ2_XXS: 2 x 34 = 68 u32s/wave (4 x 68 = 272 u32s = 1,088 B)
	//   Q2_0: 2 x 36 = 72 u32s/wave (4 x 72 = 288 u32s = 1,152 B)
	var halfWords, waveWords uint32
	switch gateType {
	case gguf.TypeQ2_0:
		halfWords, waveWords = 36, 72
	case gguf.TypeIQ2_XXS:
		halfWords, waveWords = 34, 68
	default:
		halfWords, waveWords = 42, 84
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * waveWords)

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
		gridF16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(4, kb.TU64)) // 16 KB IQ2_S or 4 KB IQ2_XXS FP16 grid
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

		cWaveW := kb.M.ConstantU32(kb.TU32, waveWords)
		cHalfW := kb.M.ConstantU32(kb.TU32, halfWords)
		subBaseG := kb.IMul(subID, cWaveW)
		subBaseU := kb.IAdd(subBaseG, cHalfW)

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
		row := kb.IAdd(kb.Shl(wgX, kb.C2), subID)
		kb.If(kb.ULt(row, rows), func() {
				for k := 0; k < maxK; k++ {
					kb.M.Op(OpStore, vG[k], kb.CF0)
					kb.M.Op(OpStore, vU[k], kb.CF0)
				}
				row64 := kb.U32ToU64(row)

				if gateType == gguf.TypeQ2_0 {
					c18 := kb.M.ConstantU32(kb.TU32, 18)
					c36 := kb.M.ConstantU32(kb.TU32, 36)
					nb := kb.Shr(cols, kb.C6)
					nChunks8 := kb.Shr(nb, kb.C3)
					rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))
					gU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBaseAddr, kb.IMulU64(row64, rowBytes)))
					uU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBaseAddr, kb.IMulU64(row64, rowBytes)))

					bLocal := kb.Shr(lane, kb.C2)
					q4 := kb.BitAnd(lane, kb.C3)
					bOff := kb.IMul(bLocal, c18)
					qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))

					// Preload chunk 0
					vGLo := kb.M.NewID()
					vGHi := kb.M.NewID()
					vULo := kb.M.NewID()
					vUHi := kb.M.NewID()
					kb.M.Op(OpVariable, tPtrFnU32, vGLo, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vGHi, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vULo, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vUHi, StorageFunction)

					prefetchGU := func(cIdx uint32) {
						wOff := kb.IMul(cIdx, c36)
						kb.M.Op(OpStore, vGLo, kb.LoadU32(gU32, kb.IAdd(wOff, lane)))
						kb.M.Op(OpStore, vULo, kb.LoadU32(uU32, kb.IAdd(wOff, lane)))
						kb.If(kb.ULt(lane, kb.C4), func() {
							hi := kb.IAdd(wOff, kb.IAdd(lane, kb.C32))
							kb.M.Op(OpStore, vGHi, kb.LoadU32(gU32, hi))
							kb.M.Op(OpStore, vUHi, kb.LoadU32(uU32, hi))
						})
					}
					storePrefetched := func() {
						gl := kb.M.NewID()
						ul := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, gl, vGLo)
						kb.M.Op(OpLoad, kb.TU32, ul, vULo)
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseG, lane), gl)
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseU, lane), ul)
						kb.If(kb.ULt(lane, kb.C4), func() {
							gh := kb.M.NewID()
							uh := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, gh, vGHi)
							kb.M.Op(OpLoad, kb.TU32, uh, vUHi)
							kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseG, kb.IAdd(lane, kb.C32)), gh)
							kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseU, kb.IAdd(lane, kb.C32)), uh)
						})
						kb.SubgroupBarrier()
					}

					prefetchGU(kb.C0)
					kb.ForU32DontUnroll(kb.C0, nChunks8, kb.C1, func(cIdx uint32) {
						storePrefetched()
						nextC := kb.IAdd(cIdx, kb.C1)
						kb.If(kb.ULt(nextC, nChunks8), func() {
							prefetchGU(nextC)
						})

						dG := kb.UnpackFP16Low(smemU16At(subBaseG, bOff))
						dU := kb.UnpackFP16Low(smemU16At(subBaseU, bOff))
						qsG := smemU32Unaligned2At(subBaseG, qsOff)
						qsU := smemU32Unaligned2At(subBaseU, qsOff)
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

					decodeMeta := func(smemBase, bOff uint32) (uint32, uint32, uint32) {
						d := kb.UnpackFP16Low(smemU16At(smemBase, bOff))
						var db, gIdx, sIdx uint32
						if gateType == gguf.TypeIQ2_XXS {
							c28 := kb.M.ConstantU32(kb.TU32, 28)
							c127 := kb.M.ConstantU32(kb.TU32, 127)
							subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
							gIdx = smemU8At(smemBase, kb.IAdd(subOff, l))
							aux1 := smemU32Unaligned2At(smemBase, kb.IAdd(subOff, kb.C4))
							db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, c28)))), kb.CFQuarter)
							sIdx = kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), c127)
						} else {
							c34 := kb.M.ConstantU32(kb.TU32, 34)
							c66 := kb.M.ConstantU32(kb.TU32, 66)
							c74 := kb.M.ConstantU32(kb.TU32, 74)
							c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
							c300 := kb.M.ConstantU32(kb.TU32, 0x300)
							qsB := smemU8At(smemBase, kb.IAdd(bOff, kb.IAdd(kb.C2, lane)))
							sIdx = smemU8At(smemBase, kb.IAdd(bOff, kb.IAdd(c34, lane)))
							qhB := smemU8At(smemBase, kb.IAdd(bOff, kb.IAdd(c66, ib32)))
							scB := smemU8At(smemBase, kb.IAdd(bOff, kb.IAdd(c74, ib32)))
							isHiHalf := kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
							scNib := kb.Select(kb.TU32, isHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, c0F))
							db = kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
							qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
							gIdx = kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), c300))
						}
						return db, gIdx, sIdx
					}

					// Shared-X fused Gate+Up block evaluation: issue ALL 4 LUT loads + X[0] loads in parallel!
					evalPairBlock := func(bOff, xIdx uint32) {
						dbG, gIdxG, sIdxG := decodeMeta(subBaseG, bOff)
						dbU, gIdxU, sIdxU := decodeMeta(subBaseU, bOff)
						// Issue all 6 128-bit loads back-to-back for maximum L0/L1 memory parallelism!
						g4G := kb.LoadVec4U32(gridF16V4, gIdxG)
						sm4G := kb.LoadVec4U32(signMaskV4, sIdxG)
						g4U := kb.LoadVec4U32(gridF16V4, gIdxU)
						sm4U := kb.LoadVec4U32(signMaskV4, sIdxU)
						xv0_0 := kb.LoadVec4F32(xV4Buf[0], xIdx)
						xv1_0 := kb.LoadVec4F32(xV4Buf[0], kb.IAdd(xIdx, kb.C1))

						var wG, wU [8]uint32
						for wi := uint32(0); wi < 4; wi++ {
							pG := kb.M.NewID()
							kb.M.Op(OpExtInst, kb.TVec2F32, pG, kb.GLSL, GLSLUnpackHalf2x16, kb.BitXor(kb.Extract(kb.TU32, g4G, wi), kb.Extract(kb.TU32, sm4G, wi)))
							wG[wi*2+0] = kb.Extract(kb.TF32, pG, 0)
							wG[wi*2+1] = kb.Extract(kb.TF32, pG, 1)
							pU := kb.M.NewID()
							kb.M.Op(OpExtInst, kb.TVec2F32, pU, kb.GLSL, GLSLUnpackHalf2x16, kb.BitXor(kb.Extract(kb.TU32, g4U, wi), kb.Extract(kb.TU32, sm4U, wi)))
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

					// 4-VGPR software-pipelined prefetch: overlaps GDDR6 load of pair p+1 with evaluation of pair p!
					vGLo := kb.M.NewID()
					vGHi := kb.M.NewID()
					vULo := kb.M.NewID()
					vUHi := kb.M.NewID()
					kb.M.Op(OpVariable, tPtrFnU32, vGLo, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vGHi, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vULo, StorageFunction)
					kb.M.Op(OpVariable, tPtrFnU32, vUHi, StorageFunction)

					prefetchPair := func(p uint32) {
						wOff := kb.IMul(p, cPairW)
						kb.M.Op(OpStore, vGLo, kb.LoadU32(gU32, kb.IAdd(wOff, lane)))
						kb.M.Op(OpStore, vULo, kb.LoadU32(uU32, kb.IAdd(wOff, lane)))
						kb.If(kb.ULt(lane, cRemW), func() {
							hi := kb.IAdd(wOff, kb.IAdd(lane, kb.C32))
							kb.M.Op(OpStore, vGHi, kb.LoadU32(gU32, hi))
							kb.M.Op(OpStore, vUHi, kb.LoadU32(uU32, hi))
						})
					}
					storePrefetched := func() {
						gl := kb.M.NewID()
						ul := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, gl, vGLo)
						kb.M.Op(OpLoad, kb.TU32, ul, vULo)
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseG, lane), gl)
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseU, lane), ul)
						kb.If(kb.ULt(lane, cRemW), func() {
							gh := kb.M.NewID()
							uh := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, gh, vGHi)
							kb.M.Op(OpLoad, kb.TU32, uh, vUHi)
							kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseG, kb.IAdd(lane, kb.C32)), gh)
							kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBaseU, kb.IAdd(lane, kb.C32)), uh)
						})
						kb.SubgroupBarrier()
					}

					prefetchPair(kb.C0)
					kb.ForU32DontUnroll(kb.C0, nPairs, kb.C1, func(p uint32) {
						storePrefetched()
						nextP := kb.IAdd(p, kb.C1)
						kb.If(kb.ULt(nextP, nPairs), func() {
							prefetchPair(nextP)
						})
						b0 := kb.Shl(p, kb.C1)
						x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
						x1Idx := kb.IAdd(x0Idx, c64)
						evalPairBlock(kb.C0, x0Idx)
						evalPairBlock(cBlkB, x1Idx)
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
//       * IQ4_NL (80 chunks/row = 16 lanes x 5 exact iters): 2 rows/wave simultaneously (720 B = 180 u32s coalesced!), 2 pairs = 4 rows/wave!
//       * Q2_0   (40 chunks/row =  8 lanes x 5 exact iters): 4 rows/wave simultaneously (720 B = 180 u32s coalesced!), 1 burst = 4 rows/wave!
//       * Q5_0   (80 chunks/row = 16 lanes x 5 exact iters): 2 rows/wave simultaneously (880 B = 220 u32s coalesced!), 2 pairs = 4 rows/wave!
//   - Software-pipelined 2nd-pair prefetch for IQ4_NL & Q5_0 + butterfly SubgroupShuffleXorF32 reduction!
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
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * waveWords)
	var smemLut, ptrSmemLut uint32
	if downType == gguf.TypeIQ4_NL {
		smemLut, ptrSmemLut = kb.DeclareWorkgroupF32(16)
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

			rHalf := kb.Shr(lane, kb.C4)        // 0..1
			lane16 := kb.BitAnd(lane, c15)      // 0..15
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			// Preload pair 0 (rows 0..1) into 6 VGPRs, then pipeline pair 1 (rows 2..3) while computing pair 0!
			pair0Addr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			pair1Addr := kb.IAddU64(pair0Addr, kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1)))
			w0U32 := kb.U64ToBuf(kb.PtrBufU32, pair0Addr)
			w1U32 := kb.U64ToBuf(kb.PtrBufU32, pair1Addr)

			// Issue pair 0 coalesced burst (180 u32s = 5*32 + 20)
			var p0W [6]uint32
			for wi := uint32(0); wi < 5; wi++ {
				p0W[wi] = kb.LoadU32(w0U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32)))
			}
			p0W[5] = kb.CF0
			vLast0 := kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnU32, vLast0, StorageFunction)
			kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
				kb.M.Op(OpStore, vLast0, kb.LoadU32(w0U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))))
			})

			evalPair := func(pairIdx uint32, doPrefetchNext bool) {
				for k := 0; k < 4; k++ {
					kb.M.Op(OpStore, vAcc[k], kb.CF0)
				}
				// Start prefetching pair 1 BEFORE ALU if pairIdx==0 (overlaps 720B GDDR6 load with pair 0 compute!)
				var p1W [5]uint32
				vLast1 := kb.M.NewID()
				if doPrefetchNext {
					kb.M.Op(OpVariable, tPtrFnU32, vLast1, StorageFunction)
					for wi := uint32(0); wi < 5; wi++ {
						p1W[wi] = kb.LoadU32(w1U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32)))
					}
					kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
						kb.M.Op(OpStore, vLast1, kb.LoadU32(w1U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))))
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
					for wi := uint32(0); wi < 5; wi++ {
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))), p1W[wi])
					}
					kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
						v1 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, v1, vLast1)
						kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))), v1)
					})
					kb.SubgroupBarrier()
				}
			}

			// Store pair 0 into smemW -> compute pair 0 (overlapping pair 1 prefetch!) -> compute pair 1!
			for wi := uint32(0); wi < 5; wi++ {
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))), p0W[wi])
			}
			kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
				v0 := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, v0, vLast0)
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))), v0)
			})
			kb.SubgroupBarrier()
			evalPair(0, true)
			evalPair(1, false)

		case gguf.TypeQ2_0:
			// 4 rows simultaneously per Wave32 (8 lanes/row, 40 chunks / 8 = 5 EXACT iters -> 0% idle lanes!), 1 burst = 720 B!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)             // 10 for cols=640
			rowBytesU32 := kb.IMul(nb, c18)       // 180 B
			quadWords := rowBytesU32              // 4 * 180 / 4 = 180 u32s!
			nChunks := kb.Shl(nb, kb.C2)          // 40 chunks/row

			rQuad := kb.Shr(lane, kb.C3)        // 0..3
			lane8 := kb.BitAnd(lane, kb.C7)     // 0..7
			isQuadLeader := kb.IEq(lane8, kb.C0)
			rQuadByteOff := kb.IMul(rQuad, rowBytesU32)

			quadAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			wU32 := kb.U64ToBuf(kb.PtrBufU32, quadAddr)

			// Coalesced 180-u32 (720 B) load of all 4 rows in ONE burst!
			for wi := uint32(0); wi < 5; wi++ {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(wU32, idx))
			}
			kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), quadWords), func() {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(wU32, idx))
			})
			kb.SubgroupBarrier()

			for k := 0; k < 4; k++ {
				kb.M.Op(OpStore, vAcc[k], kb.CF0)
			}
			kb.ForU32DontUnroll(lane8, nChunks, kb.C8, func(c uint32) {
				b := kb.Shr(c, kb.C2)
				q4 := kb.BitAnd(c, kb.C3)
				bOff := kb.IAdd(rQuadByteOff, kb.IMul(b, c18))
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
//       * Q2_0   (40 chunks/row =  8 lanes x 5 exact iters): 4 rows/wave simultaneously (180 u32s = 720 B coalesced burst!).
//       * IQ4_NL (80 chunks/row = 16 lanes x 5 exact iters): 2 software-pipelined pairs of 2 rows (180 u32s = 720 B/pair!).
//       * Q5_0   (80 chunks/row = 16 lanes x 5 exact iters): 2 pairs of 2 rows (220 u32s = 880 B/pair!).
//   - Accumulates weighted partial sums across all hits h BEFORE a single butterfly reduction (10x fewer shuffles!).
// Grid = (ceil(Rows/16), T, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func BatchMultiExpertDownAccumV2Shader(downType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	var waveWords uint32 = 184
	if downType == gguf.TypeQ5_0 {
		waveWords = 224
	}
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * waveWords)
	var smemLut, ptrSmemLut uint32
	if downType == gguf.TypeIQ4_NL {
		smemLut, ptrSmemLut = kb.DeclareWorkgroupF32(16)
	}
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vTot0 := kb.M.NewID()
	vTot1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vTot0, StorageFunction)
	kb.M.Op(OpVariable, tPtrFnF32, vTot1, StorageFunction)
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
				w0U32 := kb.U64ToBuf(kb.PtrBufU32, pair0Addr)
				w1U32 := kb.U64ToBuf(kb.PtrBufU32, pair1Addr)

				// Load pair 0 -> smemW, prefetch pair 1 into VGPRs while computing pair 0!
				for wi := uint32(0); wi < 5; wi++ {
					idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(w0U32, idx))
				}
				kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
					idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, idx), kb.LoadU32(w0U32, idx))
				})
				kb.SubgroupBarrier()

				// Start prefetching pair 1 BEFORE ALU of pair 0!
				var p1W [5]uint32
				vLast1 := kb.M.NewID()
				kb.M.Op(OpVariable, tPtrFnU32, vLast1, StorageFunction)
				for wi := uint32(0); wi < 5; wi++ {
					p1W[wi] = kb.LoadU32(w1U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32)))
				}
				kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
					kb.M.Op(OpStore, vLast1, kb.LoadU32(w1U32, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))))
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

				// Commit prefetched pair 1 into smemW -> compute pair 1!
				for wi := uint32(0); wi < 5; wi++ {
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, wi*32))), p1W[wi])
				}
				kb.If(kb.ULt(kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160)), pairWords), func() {
					v1 := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, v1, vLast1)
					kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 160))), v1)
				})
				kb.SubgroupBarrier()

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
		}
	})
	return kb.EndMain()
}
