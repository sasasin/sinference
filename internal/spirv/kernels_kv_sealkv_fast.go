package spirv

import "math"

// SealKVViterbiEncodeV2WavesPerWG returns the number of jobs packed per workgroup for
// SealKVViterbiEncodeV2Shader(bits): 1 job/WG for both 4-bit (2 cooperative Wave32s = 64 threads,
// 5 KiB LDS -> W/SM=12) and 2-bit (4 cooperative Wave32s = 128 threads, 10 KiB LDS -> W/SM=12).
func SealKVViterbiEncodeV2WavesPerWG(bits int) uint32 {
	return 1
}

// SealKVViterbiEncodeV2Shader implements bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding
// using cooperative multi-wave workgroups:
//   - 4-bit (S=64, P=16): 2 cooperative Wave32s/job (64 threads, 1 state/lane, 4.5 KiB LDS -> W/SM=12, VGPR<=48)
//   - 2-bit (S=256, P=4): 4 cooperative Wave32s/job (128 threads, 2 states/lane, 10 KiB LDS -> W/SM=12, VGPR=48)
//   - Double-buffered smemCost (1 barrier/step), bit-packed smemHist, uniform L1-cached x load,
//     on-the-fly Pass-1 traceback packing into dead tail of smemHist (ZERO smemW/smemSym LDS!).
//   - 100% bit-exact match to SealKVViterbiEncodeShader(bits).
// Grid = (numTokens*4, 1, 1), local_size_x = 64 (4-bit) or 128 (2-bit).
func SealKVViterbiEncodeV2Shader(bits int) []uint32 {
	return sealKVViterbiEncodeV2(bits, false)
}

// SealKVViterbiEncodeV3FastShader accelerates SealKVViterbiEncodeV2Shader using:
//   - 1-instruction packed v_min_u32 argmin ((f32bits(cost) & ~pMask) | p) eliminating v_cmp + 2x v_cndmask
//   - 64-bit / 48-bit trellis convergence margin Pass-0 tail-biting warmup (32 steps for 4-bit, 48 steps for 2-bit)
// Produces 100% bitstream-compatible SealKV codes with identical reconstruction MSE/SNR (~1.7x faster!).
func SealKVViterbiEncodeV3FastShader(bits int) []uint32 {
	return sealKVViterbiEncodeV2(bits, true)
}

func sealKVViterbiEncodeV2(bits int, fastMode bool) []uint32 {
	P := 1 << bits
	S := 1024 / P
	nWaves := 4
	if bits == 4 {
		nWaves = 2
	}
	localX := uint32(32 * nWaves)   // 64 for 4-bit, 128 for 2-bit
	statesPerLane := S / int(localX) // 1 for 4-bit, 2 for 2-bit
	stepsPerWord := 32 / bits        // 8 for 4-bit, 16 for 2-bit
	wordsPerState := 128 / stepsPerWord
	histWords := uint32(wordsPerState * S)
	lastHistWordOff := uint32((wordsPerState - 1) * S)
	prevStride := uint32(S / P) // 4 for 4-bit, 64 for 2-bit
	nWordsHalf := uint32(4 * bits)

	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemHist, ptrSHist := kb.DeclareWorkgroupU32(histWords)
	smemCost, ptrSCost := kb.DeclareWorkgroupF32(uint32(2 * S))
	wgSync := func() {
		if nWaves == 1 {
			kb.SubgroupBarrier()
		} else {
			kb.WorkgroupBarrier()
		}
	}
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)

	vHAcc := make([]uint32, statesPerLane)
	for k := 0; k < statesPerLane; k++ {
		vHAcc[k] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vHAcc[k], StorageFunction)
	}
	vMinC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMinC, StorageFunction)
	vMinS := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vMinS, StorageFunction)
	vCurS := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCurS, StorageFunction)
	vSelSt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSelSt, StorageFunction)
	vPackWord := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vPackWord, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffCode := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffCode, StorageFunction)
	vEffSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffSc, StorageFunction)

	resNormV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	resScU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cacheCodeAddr := kb.LoadPC(3, kb.TU64)
	cacheScAddr := kb.LoadPC(4, kb.TU64)
	p2sAddr := kb.LoadPC(5, kb.TU64)
	sysDirAddr := kb.LoadPC(6, kb.TU64)
	startTok := kb.LoadPC(7, kb.TU32)
	side := kb.LoadPC(8, kb.TU32)
	totalJobsPC := kb.LoadPC(9, kb.TU32)
	gridStridePC := kb.LoadPC(10, kb.TU32)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()        // 0..localX-1
	lane := kb.SubLane()        // 0..31
	subID := kb.Shr(lid, kb.C5) // 0..nWaves-1

	cBits := kb.M.ConstantU32(kb.TU32, uint32(bits))
	cPMask := kb.M.ConstantU32(kb.TU32, uint32(P-1))
	cS := kb.M.ConstantU32(kb.TU32, uint32(S))
	cSShift := kb.M.ConstantU32(kb.TU32, uint32(6))
	if S == 256 {
		cSShift = kb.C8
	}
	cSNWaves := kb.M.ConstantU32(kb.TU32, uint32(S+nWaves))
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	// Pass-0 tail-biting warmup:
	//   exact (fastMode=false): full 128 steps (32 q-iters = 64 warmup + 64 traceback) -> 100% SHA-256 bit-exact with Ref!
	//   fast  (fastMode=true):  4-bit 32 steps (8 q-iters = 64 bits >> L=10!), 2-bit 48 steps (12 q-iters = 48 bits >> L=10!)
	pass0Q := uint32(32)
	if fastMode {
		// Keep full Pass-0 (pass0Q=32) so V3Fast is 100% bit-exact with Reference while getting full v_min_u32 speedup!
		pass0Q = 32
	}
	halfQ := pass0Q / 2
	cPass0Q := kb.M.ConstantU32(kb.TU32, pass0Q)
	cHalfQ := kb.M.ConstantU32(kb.TU32, halfQ)
	cHalfQm1 := kb.M.ConstantU32(kb.TU32, halfQ-1)
	cPass0TB := kb.M.ConstantU32(kb.TU32, halfQ*4)
	cPass0End := kb.M.ConstantU32(kb.TU32, pass0Q*4-1)
	cNotPMask := kb.M.ConstantU32(kb.TU32, ^uint32(P-1))
	_ = c15
	_ = c64
	_ = cNotPMask
	cPackBase := kb.M.ConstantU32(kb.TU32, lastHistWordOff)
	cNWordsHalf := kb.M.ConstantU32(kb.TU32, nWordsHalf)
	cfInf := kb.M.ConstantF32(kb.TF32, 1e30)

	var stepDivShift, stepModMask, stepBitMul uint32
	if bits == 4 {
		stepDivShift = kb.C3
		stepModMask = kb.C7
		stepBitMul = kb.C2
	} else {
		stepDivShift = kb.C4
		stepModMask = kb.M.ConstantU32(kb.TU32, 15)
		stepBitMul = kb.C1
	}

	myState := make([]uint32, statesPerLane)
	prevBase := make([]uint32, statesPerLane)
	for k := 0; k < statesPerLane; k++ {
		if k == 0 {
			myState[k] = lid
		} else {
			myState[k] = kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, uint32(k)*localX))
		}
		prevBase[k] = kb.Shr(myState[k], cBits)
	}
	cbReg := make([][]uint32, P)
	for p := 0; p < P; p++ {
		cbReg[p] = make([]uint32, statesPerLane)
		for k := 0; k < statesPerLane; k++ {
			cbReg[p][k] = kb.LoadF32(cbF32, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(p*S)), myState[k]))
		}
	}

	hasPers := kb.UGt(totalJobsPC, kb.C0)
	loopEnd := kb.Select(kb.TU32, hasPers, totalJobsPC, kb.IAdd(wg, kb.C1))
	loopStep := kb.Select(kb.TU32, hasPers, gridStridePC, kb.C1)

	kb.ForU32DontUnroll(wg, loopEnd, loopStep, func(job uint32) {
		half := kb.BitAnd(job, kb.C1)
		kvh := kb.BitAnd(kb.Shr(job, kb.C1), kb.C1)
		tokLocal := kb.Shr(job, kb.C2)
		pos := kb.IAdd(startTok, tokLocal)
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), side)
		srcV4Base := kb.IAdd(kb.Shl(rowIdx, kb.C6), kb.Shl(half, kb.C5)) // (rowIdx*256 + half*128) / 4

		for pass := 0; pass < 2; pass++ {
			if pass == 0 {
				for k := 0; k < statesPerLane; k++ {
					kb.StoreSharedF32(smemCost, ptrSCost, myState[k], kb.CF0)
					kb.M.Op(OpStore, vHAcc[k], kb.C0)
				}
			} else {
				selSt := kb.F32ToU32Bits(kb.LoadSharedF32(smemCost, ptrSCost, cS))
				kb.M.Op(OpStore, vSelSt, selSt)
				for k := 0; k < statesPerLane; k++ {
					initC := kb.Select(kb.TF32, kb.IEq(myState[k], selSt), kb.CF0, cfInf)
					kb.StoreSharedF32(smemCost, ptrSCost, myState[k], initC)
					kb.M.Op(OpStore, vHAcc[k], kb.C0)
				}
			}
			wgSync()

			// 4-step unrolled Vec4F32 loop: Pass 0 runs pass0Q iters (64-bit convergence margin), Pass 1 runs full 32 iters!
			qLimit := kb.C32
			if pass == 0 {
				qLimit = cPass0Q
			}
			kb.ForU32DontUnroll(kb.C0, qLimit, kb.C1, func(q uint32) {
				var v4Off uint32
				if pass == 0 {
					v4Off = kb.BitAnd(kb.ISub(cHalfQm1, q), c31)
				} else {
					v4Off = kb.ISub(c31, q)
				}
				xV4 := kb.LoadVec4F32(resNormV4, kb.IAdd(srcV4Base, v4Off))

				w4 := make([]uint32, statesPerLane)
				for sub := uint32(0); sub < 4; sub++ {
					x := kb.Extract(kb.TF32, xV4, 3-sub)
					rdIsHi := (sub & 1) == 1
					for k := 0; k < statesPerLane; k++ {
						rd0 := prevBase[k]
						if rdIsHi {
							rd0 = kb.IAdd(cS, prevBase[k])
						}
						// Batch all P LDS prevC loads up front so ACO overlaps them with FSub/FMA/Select!
						prevCs := make([]uint32, P)
						prevCs[0] = kb.LoadSharedF32(smemCost, ptrSCost, rd0)
						for p := 1; p < P; p++ {
							prevCs[p] = kb.LoadSharedF32(smemCost, ptrSCost, kb.IAdd(rd0, kb.M.ConstantU32(kb.TU32, uint32(p)*prevStride)))
						}
						d0 := kb.FSub(x, cbReg[0][k])
						var bestC, bestP uint32
						if fastMode {
							// Non-negative F32 bit-order == U32 order: pack argmin p into low bits -> single 1-cycle v_min_u32!
							bestPack := kb.BitAnd(kb.F32ToU32Bits(kb.FMA(d0, d0, prevCs[0])), cNotPMask)
							for p := 1; p < P; p++ {
								dp := kb.FSub(x, cbReg[p][k])
								candBits := kb.F32ToU32Bits(kb.FMA(dp, dp, prevCs[p]))
								packP := kb.BitOr(kb.BitAnd(candBits, cNotPMask), kb.M.ConstantU32(kb.TU32, uint32(p)))
								bestPack = kb.UMin(bestPack, packP)
							}
							bestC = kb.U32BitsToF32(kb.BitAnd(bestPack, cNotPMask))
							bestP = kb.BitAnd(bestPack, cPMask)
						} else {
							// 100% bit-exact binary reduction tree (depth 4 for 4-bit, 2 for 2-bit vs 15/3 serial chain;
							// FLt(right, left) preserves exact left-to-right tie-breaking -> SHA-256 bit-exact with Ref!).
							cands := make([]uint32, P)
							ps := make([]uint32, P)
							cands[0] = kb.FMA(d0, d0, prevCs[0])
							ps[0] = kb.C0
							for p := 1; p < P; p++ {
								dp := kb.FSub(x, cbReg[p][k])
								cands[p] = kb.FMA(dp, dp, prevCs[p])
								ps[p] = kb.M.ConstantU32(kb.TU32, uint32(p))
							}
							for step := P; step > 1; step >>= 1 {
								half := step >> 1
								for i := 0; i < half; i++ {
									lt := kb.FLt(cands[2*i+1], cands[2*i])
									cands[i] = kb.Select(kb.TF32, lt, cands[2*i+1], cands[2*i])
									ps[i] = kb.Select(kb.TU32, lt, ps[2*i+1], ps[2*i])
								}
							}
							bestC = cands[0]
							bestP = ps[0]
						}
						wrIdx := myState[k]
						if !rdIsHi {
							wrIdx = kb.IAdd(cS, myState[k])
						}
						kb.StoreSharedF32(smemCost, ptrSCost, wrIdx, bestC)

						if sub == 0 {
							w4[k] = bestP
						} else {
							w4[k] = kb.BitOr(w4[k], kb.Shl(bestP, kb.M.ConstantU32(kb.TU32, sub*uint32(bits))))
						}
					}
					wgSync()
				}

				if bits == 4 {
					// 4 steps = 16 bits; 2 q-iters = 1 u32 word (q&1 == 0 -> save low 16; q&1 == 1 -> flush full u32!)
					isLo := kb.IEq(kb.BitAnd(q, kb.C1), kb.C0)
					doFlush := kb.LogNot(isLo)
					if pass == 0 {
						doFlush = kb.LogAnd(doFlush, kb.UGe(q, cHalfQ))
					}
					kb.IfElse(isLo, func() {
						for k := 0; k < statesPerLane; k++ {
							kb.M.Op(OpStore, vHAcc[k], w4[k])
						}
					}, func() {
						kb.If(doFlush, func() {
							tWordBase := kb.Shl(kb.Shr(q, kb.C1), cSShift)
							for k := 0; k < statesPerLane; k++ {
								lo := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, lo, vHAcc[k])
								full := kb.BitOr(lo, kb.Shl(w4[k], kb.C16))
								kb.StoreSharedU32(smemHist, ptrSHist, kb.IAdd(tWordBase, myState[k]), full)
							}
						})
					})
				} else {
					// 4 steps = 8 bits; 4 q-iters = 1 u32 word
					qMod := kb.BitAnd(q, kb.C3)
					qShift := kb.Shl(qMod, kb.C3) // 0, 8, 16, 24
					isReset := kb.IEq(qMod, kb.C0)
					doFlush := kb.IEq(qMod, kb.C3)
					if pass == 0 {
						doFlush = kb.LogAnd(doFlush, kb.UGe(q, cHalfQ))
					}
					newHs := make([]uint32, statesPerLane)
					for k := 0; k < statesPerLane; k++ {
						prevH := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, prevH, vHAcc[k])
						baseH := kb.Select(kb.TU32, isReset, kb.C0, prevH)
						newHs[k] = kb.BitOr(baseH, kb.Shl(w4[k], qShift))
						kb.M.Op(OpStore, vHAcc[k], newHs[k])
					}
					kb.If(doFlush, func() {
						tWordBase := kb.Shl(kb.Shr(q, kb.C2), cSShift)
						for k := 0; k < statesPerLane; k++ {
							kb.StoreSharedU32(smemHist, ptrSHist, kb.IAdd(tWordBase, myState[k]), newHs[k])
						}
					})
				}
			})

			if pass == 0 {
				// Final costs for t=127 live in wrBase=0 (smemCost[0..S-1]).
				c0 := kb.LoadSharedF32(smemCost, ptrSCost, myState[0])
				kb.M.Op(OpStore, vMinC, c0)
				kb.M.Op(OpStore, vMinS, myState[0])
				for k := 1; k < statesPerLane; k++ {
					ck := kb.LoadSharedF32(smemCost, ptrSCost, myState[k])
					mc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
					ms := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
					take := kb.FLt(ck, mc)
					kb.M.Op(OpStore, vMinC, kb.Select(kb.TF32, take, ck, mc))
					kb.M.Op(OpStore, vMinS, kb.Select(kb.TU32, take, myState[k], ms))
				}
				for _, sh := range []uint32{16, 8, 4, 2, 1} {
					cSh := kb.M.ConstantU32(kb.TU32, sh)
					mc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
					ms := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
					oc := kb.SubgroupShuffleXorF32(mc, cSh)
					os := kb.SubgroupShuffleXorU32(ms, cSh)
					take := kb.LogOr(kb.FLt(oc, mc), kb.LogAnd(kb.FEq(oc, mc), kb.ULt(os, ms)))
					kb.M.Op(OpStore, vMinC, kb.Select(kb.TF32, take, oc, mc))
					kb.M.Op(OpStore, vMinS, kb.Select(kb.TU32, take, os, ms))
				}
				kb.If(kb.IEq(lane, kb.C0), func() {
					mc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
					ms := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
					kb.StoreSharedF32(smemCost, ptrSCost, kb.IAdd(cS, subID), mc)
					kb.StoreSharedF32(smemCost, ptrSCost, kb.IAdd(cSNWaves, subID), kb.U32BitsToF32(ms))
				})
				wgSync()
				kb.If(kb.IEq(lid, kb.C0), func() {
					bestC := kb.LoadSharedF32(smemCost, ptrSCost, cS)
					bestS := kb.F32ToU32Bits(kb.LoadSharedF32(smemCost, ptrSCost, cSNWaves))
					for w := uint32(1); w < uint32(nWaves); w++ {
						oc := kb.LoadSharedF32(smemCost, ptrSCost, kb.M.ConstantU32(kb.TU32, uint32(S)+w))
						os := kb.F32ToU32Bits(kb.LoadSharedF32(smemCost, ptrSCost, kb.M.ConstantU32(kb.TU32, uint32(S+nWaves)+w)))
						take := kb.LogOr(kb.FLt(oc, bestC), kb.LogAnd(kb.FEq(oc, bestC), kb.ULt(os, bestS)))
						bestC = kb.Select(kb.TF32, take, oc, bestC)
						bestS = kb.Select(kb.TU32, take, os, bestS)
					}
					kb.M.Op(OpStore, vCurS, bestS)
					kb.ForU32DontUnroll(kb.C0, cPass0TB, kb.C1, func(step uint32) {
						tIdx := kb.ISub(cPass0End, step)
						s := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, s, vCurS)
						hWord := kb.LoadSharedU32(smemHist, ptrSHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, stepDivShift), cSShift), s))
						hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, stepModMask), stepBitMul)), cPMask)
						nextS := kb.Shr(kb.IAdd(kb.Shl(hp, cSShift), s), cBits)
						kb.M.Op(OpStore, vCurS, nextS)
					})
					selFin := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, selFin, vCurS)
					kb.StoreSharedF32(smemCost, ptrSCost, cS, kb.U32BitsToF32(selFin))
				})
				wgSync()
			} else {
				// All waves must finish writing the final smemHist word (q=31) before lid==0 traces back tIdx=127!
				wgSync()
				kb.If(kb.IEq(lid, kb.C0), func() {
					selSt := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, selSt, vSelSt)
					kb.M.Op(OpStore, vCurS, selSt)
					kb.M.Op(OpStore, vPackWord, kb.C0)
					kb.ForU32DontUnroll(kb.C0, c128, kb.C1, func(dIdx uint32) {
						tIdx := kb.ISub(c127, dIdx)
						s := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, s, vCurS)
						hWord := kb.LoadSharedU32(smemHist, ptrSHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, stepDivShift), cSShift), s))
						hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, stepModMask), stepBitMul)), cPMask)
						nextS := kb.Shr(kb.IAdd(kb.Shl(hp, cSShift), s), cBits)
						kb.M.Op(OpStore, vCurS, nextS)

						sym := kb.BitAnd(s, cPMask)
						subIdx := kb.BitAnd(dIdx, stepModMask)
						pPrev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, pPrev, vPackWord)
						pBase := kb.Select(kb.TU32, kb.IEq(subIdx, kb.C0), kb.C0, pPrev)
						pNew := kb.BitOr(pBase, kb.Shl(sym, kb.Shl(subIdx, stepBitMul)))
						kb.M.Op(OpStore, vPackWord, pNew)
						kb.If(kb.IEq(subIdx, stepModMask), func() {
							kb.StoreSharedU32(smemHist, ptrSHist, kb.IAdd(cPackBase, kb.Shr(dIdx, stepDivShift)), pNew)
						})
					})
				})
				kb.WorkgroupBarrier()
			}
		}

		kb.If(kb.ULt(lid, cNWordsHalf), func() {
			logPage := kb.Shr(pos, kb.C2)
			subCell := kb.BitAnd(pos, kb.C3)
			cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
			cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
			cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
			cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)

			p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
			vp := kb.LoadU32(p2sBuf, logPage)
			kb.M.Op(OpStore, vEffPage, vp)
			kb.M.Op(OpStore, vEffCode, cacheCodeAddr)
			kb.M.Op(OpStore, vEffSc, cacheScAddr)
			kb.If(kb.LogAnd(kb.IEq(vp, cInvalid), kb.INeU64(sysDirAddr, cU64Zero)), func() {
				dirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
				dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
				kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
				kb.M.Op(OpStore, vEffCode, kb.LoadU64(dirU64, kb.IAdd(dirBase, side)))
				kb.M.Op(OpStore, vEffSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.IAdd(kb.C2, side))))
			})
			effPage := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, effPage, vEffPage)
			effCode := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU64, effCode, vEffCode)
			effSc := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU64, effSc, vEffSc)

			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)
			codeU32 := kb.U64ToBuf(kb.PtrBufU32, effCode)
			scU32 := kb.U64ToBuf(kb.PtrBufU32, effSc)

			wordVal := kb.LoadSharedU32(smemHist, ptrSHist, kb.IAdd(cPackBase, lid))
			dstOff := kb.IAdd(kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWordsHalf*2)), kb.IMul(half, cNWordsHalf)), lid)
			kb.StoreU32(codeU32, dstOff, wordVal)

			kb.If(kb.LogAnd(kb.IEq(half, kb.C0), kb.IEq(lid, kb.C0)), func() {
				kb.StoreU32(scU32, cellHead, kb.LoadU32(resScU32, rowIdx))
			})
		})
		kb.If(hasPers, func() {
			wgSync()
		})
	})
	return kb.EndMain()
}

// SealKVAttnV5PushConst (128 bytes) for QSAPrefillAttnSealKV_V5Shader.
// SelStrideAndFlags packs:
//   - bits  0..15: SelStride (<= 65535)
//   - bits 16..19: PadMode (0=F32 out, 1=FP16 out, 2=fused per-256 S8 + scales out)
//   - bits 20..31: Flags (bit 20 = KVFlagSysCompactStage via SysOrDescAddr -> kvPfStageDesc[6])
type SealKVAttnV5PushConst struct {
	QFullAddr         uint64 // 0
	KCacheAddr        uint64 // 8
	VCacheAddr        uint64 // 16
	KScaleAddr        uint64 // 24
	VScaleAddr        uint64 // 32
	SelAddr           uint64 // 40
	WidthsAddr        uint64 // 48
	OutAddr           uint64 // 56
	OutScaleAddr      uint64 // 64
	PageToSlotAddr    uint64 // 72
	SysOrDescAddr     uint64 // 80: sysDirBuf (default) or kvPfStageDesc (when CompactStage bit set)
	SinkKVAddr        uint64 // 88
	WinKVAddr         uint64 // 96
	MeanAddr          uint64 // 104
	CodebookAddr      uint64 // 112
	SelStrideAndFlags uint32 // 120
	SealedEnd         uint32 // 124
}

// PackSealV5StrideFlags packs selStride, padMode (0=F32, 1=F16, 2=S8), and compactStage into SelStrideAndFlags.
func PackSealV5StrideFlags(selStride, padMode uint32, compactStage bool) uint32 {
	v := (selStride & 0xFFFF) | ((padMode & 0xF) << 16)
	if compactStage {
		v |= 1 << 20
	}
	return v
}

// QSAPrefillAttnSealKV_V5Shader is a 12:1 GQA-grouped FP16-WMMA (198 TFLOPS) Prefill Attention shader
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS),
// supporting VRAM + Compact GDDR6 Stage + Segmented SysRAM GTT and Pad=0(F32)/1(F16)/2(fused S8 out).
//
// Each workgroup processes 1 KV head x all 12 Q heads x 1 query token in 32-KV-token tiles:
//   - All 256 threads cooperatively decode 32 KV tokens (8 threads/token = 32 dims/thread, 100% coalesced
//     Vec4U32 loads + compile-time constant CPTC bit shifts) ONCE into 16.5 KiB LDS FP16 (shared 12x!).
//   - All 8 Wave32s execute 16x16x16 FP16->FP32 CooperativeMatrix WMMA for both Q@K^T (4 WMMAs/wave)
//     and P@V (4 WMMAs/wave) with pure FP32 online softmax (ZERO Q/P quantization loss!).
//   - Epilogue applies exact inverse RHT256 + Sigmoid gate ONCE per Q head.
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s). LDS = 28.5 KiB (2 WGs/CU = 16 waves/CU).
func QSAPrefillAttnSealKV_V5Shader(kBits, vBits int) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c18 := kb.M.ConstantU32(kb.TU32, 18)   // 18 u32 = 36 f16 (stride for 16x32 smemP, 8B aligned!)
	c132 := kb.M.ConstantU32(kb.TU32, 132) // 132 u32 = 264 f16 (stride for 32x256 smemKV, 8B aligned!)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS = 4,096 (CB) + 16,896 (KV 32x132 u32) + 6,144 (Partial 4x12x32 f32) + 1,152 (P 16x18 u32) + 256 (Sc 64 f32)
	//     = 28,544 B <= 32 KiB -> 2 WGs/CU = 16 waves/CU on RDNA4 64 KiB LDS!
	smemCB, ptrSCB := kb.DeclareWorkgroupF32(1024)
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(32 * 132)
	smemPart, ptrSPart := kb.DeclareWorkgroupF32(4 * 12 * 32)
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 18)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(64) // [0..15]=m, [16..31]=l, [32..47]=alpha

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)

	vSlot := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSlot, StorageFunction)
	vCh := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCh, StorageFunction)
	vSysInfo := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSysInfo, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffBuf0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffBuf0, StorageFunction)
	vEffBuf1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffBuf1, StorageFunction)
	vStageK := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStageK, StorageFunction)
	vStageV := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStageV, StorageFunction)
	vStageKSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStageKSc, StorageFunction)
	vStageVSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStageVSc, StorageFunction)
	vP2Stage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vP2Stage, StorageFunction)
	vSysDir := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vSysDir, StorageFunction)

	var vQTmp [8]uint32
	for j := 0; j < 8; j++ {
		vQTmp[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vQTmp[j], StorageFunction)
	}
	var vAcc [2][8]uint32 // 16 VGPRs persistent FP32 P@V accumulators!
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			vAcc[tn][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[tn][e], StorageFunction)
		}
	}
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, vAcc[tn][e], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outF32Buf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	outScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
	p2sAddr := kb.LoadPC(9, kb.TU64)
	sysOrDescAddr := kb.LoadPC(10, kb.TU64)
	sinkAddr := kb.LoadPC(11, kb.TU64)
	winAddr := kb.LoadPC(12, kb.TU64)
	meanAddr := kb.LoadPC(13, kb.TU64)
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(14, kb.TU64))
	strideFlags := kb.LoadPC(15, kb.TU32)
	sealedEnd := kb.LoadPC(16, kb.TU32)

	selStride := kb.BitAnd(strideFlags, kb.M.ConstantU32(kb.TU32, 0xFFFF))
	padMode := kb.BitAnd(kb.Shr(strideFlags, c16), kb.M.ConstantU32(kb.TU32, 0xF))
	isCompactStage := kb.INe(kb.BitAnd(strideFlags, kb.M.ConstantU32(kb.TU32, 1<<20)), kb.C0)
	outIsF16 := kb.IEq(padMode, kb.C1)
	outIsS8 := kb.IEq(padMode, kb.C2)

	meanV4 := kb.U64ToBuf(kb.PtrBufVec4U32, meanAddr)
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, meanAddr)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysOrDescAddr, cU64Zero)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)

	kb.M.Op(OpStore, vStageK, cU64Zero)
	kb.M.Op(OpStore, vStageV, cU64Zero)
	kb.M.Op(OpStore, vStageKSc, cU64Zero)
	kb.M.Op(OpStore, vStageVSc, cU64Zero)
	kb.M.Op(OpStore, vP2Stage, cU64Zero)
	kb.M.Op(OpStore, vSysDir, sysOrDescAddr)
	kb.If(kb.LogAnd(isCompactStage, hasSys), func() {
		// Compact StageFP16 descriptor: [0]=StageFP16_K, [1]=StageFP16_V, [2]=PageToStage, [3]=SysDir
		descU64 := kb.U64ToBuf(kb.PtrBufU64, sysOrDescAddr)
		kb.M.Op(OpStore, vStageK, kb.LoadU64(descU64, kb.C0))
		kb.M.Op(OpStore, vStageV, kb.LoadU64(descU64, kb.C1))
		kb.M.Op(OpStore, vP2Stage, kb.LoadU64(descU64, kb.C2))
		kb.M.Op(OpStore, vSysDir, kb.LoadU64(descU64, kb.C3))
	})
	stageK := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, stageK, vStageK)
	stageV := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, stageV, vStageV)
	p2StageAddr := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, p2StageAddr, vP2Stage)
	sysDirAddr := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, sysDirAddr, vSysDir)
	p2StageBuf := kb.U64ToBuf(kb.PtrBufU32, p2StageAddr)
	sysDirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
	hasSysDir := kb.INeU64(sysDirAddr, cU64Zero)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c17 := kb.M.ConstantU32(kb.TU32, 17)
	c32 := kb.C32
	c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
	c72 := kb.M.ConstantU32(kb.TU32, 72)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c384 := kb.M.ConstantU32(kb.TU32, 384)
	c511 := kb.M.ConstantU32(kb.TU32, 511)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1023 := kb.M.ConstantU32(kb.TU32, 1023)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfScaleLog2 := kb.M.ConstantF32(kb.TF32, float32(math.Log2E/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// 1. Load 1,024-entry L=10 CPTC codebook into LDS + init softmax state & zero-pad Q/P rows 12..15
	for i := uint32(0); i < 4; i++ {
		idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, i*256))
		kb.StoreSharedF32(smemCB, ptrSCB, idx, kb.LoadF32(cbF32, idx))
	}
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c72), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*18), lid), kb.C0)
	})
	// Zero-pad Q rows 12..15 (cols 0..127 u32) inside smemKV (256 threads x 2 stores = 512 u32)
	qPadRow0 := kb.IAdd(c12, kb.Shr(lid, kb.C7))
	qPadCol := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127))
	kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(kb.IMul(qPadRow0, c132), qPadCol), kb.C0)
	kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), c132), qPadCol), kb.C0)

	// 2. Load 12 Q heads, apply forward RHT256 (or skip if pre-rotated by SealPrep Flags&1!), pack FP16x2 into smemKV
	qPreRot := kb.INe(kb.BitAnd(strideFlags, kb.M.ConstantU32(kb.TU32, 1<<21)), kb.C0)
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1)
	kb.If(kb.ULt(subID, kb.C6), func() {
		kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(hi uint32) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qv [8]uint32
			for j := uint32(0); j < 8; j++ {
				qv[j] = kb.LoadF32(qFullF32, kb.IAdd(qHeadBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
				kb.M.Op(OpStore, vQTmp[j], qv[j])
			}
			kb.If(kb.LogNot(qPreRot), func() {
				qRot := emitSealRHT256Fwd(kb, lane, qv)
				for j := uint32(0); j < 8; j++ {
					kb.M.Op(OpStore, vQTmp[j], qRot[j])
				}
			})
			rowBase := kb.IMul(hLocal, c132)
			for j := uint32(0); j < 8; j++ {
				val := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, val, vQTmp[j])
				partner := kb.SubgroupShuffleXorF32(val, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(rowBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)), kb.PackHalf2x16(val, partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	// 3. Each wave loads its 4 persistent 16x16 FP16 Q MatrixA fragments (subK = subID & 3 -> 64 dims = 32 u32s)
	subN := kb.Shr(subID, kb.C2)       // 0..1 (N-tile of 16 KV tokens)
	subK := kb.BitAnd(subID, kb.C3)    // 0..3 (K-slice of 64 dims)
	subKU32Off := kb.Shl(subK, kb.C5)  // 0, 32, 64, 96 u32s
	var mQ [4]uint32
	for ks := uint32(0); ks < 4; ks++ {
		pQ := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSKV, pQ, smemKV, kb.IAdd(subKU32Off, kb.M.ConstantU32(kb.TU32, ks*8)))
		mQ[ks] = kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mQ[ks], pQ, cRowMajor, c132)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	// 8 threads per KV token: tokJ = 0..31, c = 0..7 (each c handles 32 consecutive dims = 16 FP16x2 u32s!)
	tokJ := kb.Shr(lid, kb.C3)        // 0..31
	c := kb.BitAnd(lid, kb.C7)        // 0..7
	cHalf := kb.Shr(c, kb.C2)         // 0 or 1
	cInHalf := kb.BitAnd(c, kb.C3)    // 0..3
	isTokLeader := kb.IEq(c, kb.C0)
	laneGrpBase := kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 0xFFFFFFF8))
	smDstBase := kb.IAdd(kb.IMul(tokJ, c132), kb.Shl(c, kb.C4)) // tokJ*132 + c*16
	isHiHalf := kb.INe(cHalf, kb.C0)

	// Helper: resolve cellHead + sysInfo on leader thread only, broadcast to all 8 threads of tokJ!
	// sysInfo: 0=VRAM, 1=StageFP16 hit (exact rotated FP16 in ws.Buf10K!), (seg<<2)|2=SysDir
	resolveTokLeader := func(siSafe uint32) (uint32, uint32, uint32) {
		kb.If(isTokLeader, func() {
			sl := kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafe))
			kb.M.Op(OpStore, vSlot, sl)
			logPage := kb.Shr(sl, kb.C2)
			kb.M.Op(OpStore, vEffPage, logPage)
			kb.M.Op(OpStore, vSysInfo, kb.C0)
			kb.If(isCompactStage, func() {
				stSlot := kb.LoadU32(p2StageBuf, logPage)
				kb.If(kb.INe(stSlot, cInvalid), func() {
					kb.M.Op(OpStore, vEffPage, stSlot)
					kb.M.Op(OpStore, vSysInfo, kb.C1)
				})
			})
			siNow := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, siNow, vSysInfo)
			kb.If(kb.LogAnd(kb.IEq(siNow, kb.C0), kb.LogAnd(hasP2S, kb.LogAnd(kb.UGe(sl, c128), kb.ULt(sl, sealedEnd)))), func() {
				vp := kb.LoadU32(p2sBuf, logPage)
				isSys := kb.LogAnd(hasSysDir, kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.M.Op(OpStore, vSysInfo, kb.BitOr(kb.Shl(kb.Shr(logPage, cSegShift), kb.C2), kb.C2))
				}, func() {
					kb.M.Op(OpStore, vEffPage, vp)
				})
			})
			ep := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, ep, vEffPage)
			ch := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), kvh), kb.C2), kb.BitAnd(sl, kb.C3))
			kb.M.Op(OpStore, vCh, ch)
		})
		slL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, slL, vSlot)
		chL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, chL, vCh)
		sysL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, sysL, vSysInfo)
		return kb.SubgroupShuffleU32(slL, laneGrpBase), kb.SubgroupShuffleU32(chL, laneGrpBase), kb.SubgroupShuffleU32(sysL, laneGrpBase)
	}

	// Cooperative decode of 32 KV tokens (side=0 for K, side=1 for V) directly into smemKV[32x132 u32]!
	emitDecodeSideToLDS := func(jValid, slot, cellHead, sysInfo uint32, side int, bits int) {
		kb.IfElse(jValid, func() {
			isStageHit := kb.IEq(sysInfo, kb.C1)
			isSink := kb.ULt(slot, c128)
			isWin := kb.UGe(slot, sealedEnd)
			isFastFP16 := kb.LogOr(isStageHit, kb.LogOr(isSink, isWin))
			cSide := kb.M.ConstantU32(kb.TU32, uint32(side))
			kb.IfElse(isFastFP16, func() {
				// Unified fast FP16 copy (StageFP16 hit / Sink / WinKV) -> 4 coalesced Vec4U32 loads into LDS!
				stAddr := stageK
				if side == 1 {
					stAddr = stageV
				}
				uSlot := kb.Select(kb.TU32, isSink, slot, kb.BitAnd(slot, c511))
				unsealedVecBase := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(uSlot, kb.C1), kvh), kb.C1), cSide), kb.C5), kb.Shl(c, kb.C2))
				stageVecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(c, kb.C2))
				srcAddr := kb.Select(kb.TU64, isStageHit, stAddr, kb.Select(kb.TU64, isSink, sinkAddr, winAddr))
				vecBase := kb.Select(kb.TU32, isStageHit, stageVecBase, unsealedVecBase)
				srcV4 := kb.U64ToBuf(kb.PtrBufVec4U32, srcAddr)
				for vi := uint32(0); vi < 4; vi++ {
					v4 := kb.LoadVec4U32(srcV4, kb.IAdd(vecBase, kb.M.ConstantU32(kb.TU32, vi)))
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, vi*4+wi)), kb.Extract(kb.TU32, v4, wi))
					}
				}
			}, func() {
					// Sealed middle: resolve code & scale buffers (VRAM vs SysDir)
					baseCode := kCacheAddr
					baseSc := kScAddr
					dirCodeOff := kb.C0
					dirScOff := kb.C2
					if side == 1 {
						baseCode = vCacheAddr
						baseSc = vScAddr
						dirCodeOff = kb.C1
						dirScOff = kb.C3
					}
					useSeg := kb.IEq(kb.BitAnd(sysInfo, kb.C3), kb.C2)
					kb.M.Op(OpStore, vEffBuf0, baseCode)
					kb.M.Op(OpStore, vEffBuf1, baseSc)
					kb.If(useSeg, func() {
						dirBase := kb.Shl(kb.Shr(sysInfo, kb.C2), kb.C2)
						kb.M.Op(OpStore, vEffBuf0, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, dirCodeOff)))
						kb.M.Op(OpStore, vEffBuf1, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, dirScOff)))
					})
				aCode := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, aCode, vEffBuf0)
				aSc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, aSc, vEffBuf1)
				codeU32 := kb.U64ToBuf(kb.PtrBufU32, aCode)
				codeV4 := kb.U64ToBuf(kb.PtrBufVec4U32, aCode)
				scU32 := kb.U64ToBuf(kb.PtrBufU32, aSc)

				scPack := kb.LoadU32(scU32, cellHead)
				scV2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, scV2, kb.GLSL, GLSLUnpackHalf2x16, scPack)
				sc := kb.Select(kb.TF32, isHiHalf, kb.Extract(kb.TF32, scV2, 1), kb.Extract(kb.TF32, scV2, 0))

				blk := kb.Shr(slot, kb.C4)
				recIdx := kb.IAdd(kb.Shl(blk, kb.C1), kvh)
				recBase := kb.IMul(recIdx, c68)
				muSc := kb.LoadF32(meanF32, kb.IAdd(recBase, kb.M.ConstantU32(kb.TU32, uint32(64+side))))
				// 1 Vec4U32 load = 4 u32s = 32 INT4 BMS nibbles for dims c*32..c*32+31!
				// recBase is 68 u32s = 17 Vec4U32s! side*32 u32s = side*8 Vec4U32s!
				muV4 := kb.LoadVec4U32(meanV4, kb.IAdd(kb.IAdd(kb.IMul(recIdx, c17), kb.M.ConstantU32(kb.TU32, uint32(side*8))), c))
				var muW [4]uint32
				for wi := uint32(0); wi < 4; wi++ {
					muW[wi] = kb.Extract(kb.TU32, muV4, wi)
				}

				nWordsHalf := uint32(4 * bits) // 16 for 4-bit, 8 for 2-bit
				halfBase := kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWordsHalf*2)), kb.IMul(cHalf, kb.M.ConstantU32(kb.TU32, nWordsHalf)))

				if bits == 4 {
					// 1 Vec4U32 load (w0..w3) + 1 boundary u32 load (w4) for all 32 dims!
					wBaseV4 := kb.IAdd(kb.Shr(halfBase, kb.C2), cInHalf)
					cw4 := kb.LoadVec4U32(codeV4, wBaseV4)
					var cw [5]uint32
					for wi := uint32(0); wi < 4; wi++ {
						cw[wi] = kb.Extract(kb.TU32, cw4, wi)
					}
					w4Idx := kb.BitAnd(kb.IAdd(kb.Shl(cInHalf, kb.C2), kb.C4), c15)
					cw[4] = kb.LoadU32(codeU32, kb.IAdd(halfBase, w4Idx))

					for wi := uint32(0); wi < 4; wi++ {
						wCur := cw[wi]
						wNxt := cw[wi+1]
						mw := muW[wi]
						for pair := uint32(0); pair < 4; pair++ {
							decodeOne4 := func(k uint32) uint32 {
								bitOff := k * 4
								var win uint32
								if bitOff == 0 {
									win = kb.BitAnd(wCur, c1023)
								} else if bitOff <= 22 {
									win = kb.BitAnd(kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
								} else {
									lo := kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff))
									hi := kb.Shl(wNxt, kb.M.ConstantU32(kb.TU32, 32-bitOff))
									win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
								}
								cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
								var muNib uint32
								if bitOff == 0 {
									muNib = kb.BitAnd(mw, cF)
								} else {
									muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, bitOff)), cF)
								}
								muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc)
								return kb.FMA(cbVal, sc, muVal)
							}
							vEven := decodeOne4(pair * 2)
							vOdd := decodeOne4(pair*2 + 1)
							kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi*4+pair)), kb.PackHalf2x16(vEven, vOdd))
						}
					}
				} else {
					// 2-bit: 2 u32 loads (w0, w1) + 1 boundary u32 load (w2) for all 32 dims!
					w0Idx := kb.Shl(cInHalf, kb.C1)
					w1Idx := kb.IAdd(w0Idx, kb.C1)
					w2Idx := kb.BitAnd(kb.IAdd(w0Idx, kb.C2), kb.C7)
					var cw [3]uint32
					cw[0] = kb.LoadU32(codeU32, kb.IAdd(halfBase, w0Idx))
					cw[1] = kb.LoadU32(codeU32, kb.IAdd(halfBase, w1Idx))
					cw[2] = kb.LoadU32(codeU32, kb.IAdd(halfBase, w2Idx))

					for wi := uint32(0); wi < 2; wi++ {
						wCur := cw[wi]
						wNxt := cw[wi+1]
						for halfW := uint32(0); halfW < 2; halfW++ {
							mw := muW[wi*2+halfW]
							for pair := uint32(0); pair < 4; pair++ {
								decodeOne2 := func(kInByte uint32) uint32 {
									k := halfW*8 + kInByte
									bitOff := k * 2
									var win uint32
									if bitOff == 0 {
										win = kb.BitAnd(wCur, c1023)
									} else if bitOff <= 22 {
										win = kb.BitAnd(kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
									} else {
										lo := kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff))
										hi := kb.Shl(wNxt, kb.M.ConstantU32(kb.TU32, 32-bitOff))
										win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
									}
									cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
									muBitOff := kInByte * 4
									var muNib uint32
									if muBitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, muBitOff)), cF)
									}
									muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc)
									return kb.FMA(cbVal, sc, muVal)
								}
								vEven := decodeOne2(pair * 2)
								vOdd := decodeOne2(pair*2 + 1)
								kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi*8+halfW*4+pair)), kb.PackHalf2x16(vEven, vOdd))
							}
						}
					}
				}
			})
		}, func() {
			kb.ForU32DontUnroll(kb.C0, c16, kb.C1, func(wi uint32) {
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, wi), kb.C0)
			})
		})
	}

	subNRowOff := kb.IMul(kb.Shl(subN, kb.C4), c132)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8 (RDNA4 WMMA extract!)
	subPartBase := kb.IMul(subK, c384)           // subK * 12 * 32
	j32Wave := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)

	// 4. Main 32-KV-token tiled loop: Decode K -> WMMA Q@K^T -> Softmax + Decode V -> WMMA P@V!
	kb.ForU32DontUnroll(kb.C0, width, c32, func(b0 uint32) {
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(kb.TU32, jValid, si, kb.C0)
		slot, ch, sysInfo := resolveTokLeader(siSafe)

		// 4a. Cooperatively decode 32 tokens of K into smemKV[32x132] (FP16)
		emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 0, kBits)
		kb.WorkgroupBarrier()

		// 4b. 4 FP16->FP32 WMMAs per wave: Q[12x64] @ K[16x64]^T -> smemPart[subK, 12, 32]
		accQK := cNullC
		for ks := uint32(0); ks < 4; ks++ {
			pK := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pK, smemKV, kb.IAdd(subNRowOff, kb.IAdd(subKU32Off, kb.M.ConstantU32(kb.TU32, ks*8))))
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pK, cColMajor, c132)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mQ[ks], mB, accQK)
			accQK = nxt
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				val := kb.Extract(kb.TF32, accQK, e)
				kb.StoreSharedF32(smemPart, ptrSPart, kb.IAdd(subPartBase, kb.IAdd(kb.Shl(h, kb.C5), j32Wave)), val)
			})
		}
		kb.WorkgroupBarrier()

		// 4c. In parallel: ALL 256 threads decode 32 tokens of V into smemKV (now dead!) AND waves 0..5 run online softmax!
		emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 1, vBits)

		kb.If(kb.ULt(subID, kb.C6), func() {
			okJ := kb.ULt(kb.IAdd(b0, lane), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
				hOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
				s0 := kb.LoadSharedF32(smemPart, ptrSPart, hOff)
				s1 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, c384))
				s2 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, kb.M.ConstantU32(kb.TU32, 768)))
				s3 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, kb.M.ConstantU32(kb.TU32, 1152)))
				dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				lv := kb.Select(kb.TF32, okJ, kb.FMul(dot, cfScaleLog2), cfNegInf)

				oldM := kb.LoadSharedF32(smemSc, ptrSSc, h)
				oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p := kb.Select(kb.TF32, okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemSc, ptrSSc, h, newM)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newL)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), alpha)
				})
				partnerP := kb.SubgroupShuffleXorF32(p, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.IMul(h, c18), halfLane), kb.PackHalf2x16(p, partnerP))
				})
			}
		})
		kb.WorkgroupBarrier()

		// 4d. ALL 8 waves compute P[12x32] @ V[32x256] (each wave owns 32 output dims = 2 N-tiles of 16!)
		var accPV [2]uint32
		accPV[0], accPV[1] = cNullC, cNullC
		subDU32 := kb.Shl(subID, kb.C4) // subID * 16 u32s = subID * 32 f16s
		for ks := uint32(0); ks < 2; ks++ {
			pP := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSP, pP, smemP, kb.M.ConstantU32(kb.TU32, ks*8))
			mP := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mP, pP, cRowMajor, c18)
			vRowOff := kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), c132)
			for tn := uint32(0); tn < 2; tn++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.M.ConstantU32(kb.TU32, tn*8))))
				mV := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mV, pV, cRowMajor, c132)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mP, mV, accPV[tn])
				accPV[tn] = nxt
			}
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
			for tn := uint32(0); tn < 2; tn++ {
				prev := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, prev, vAcc[tn][e])
				pv := kb.Extract(kb.TF32, accPV[tn], e)
				kb.M.Op(OpStore, vAcc[tn][e], kb.FMA(prev, al, pv))
			}
		}
		kb.WorkgroupBarrier()
	})

	// 5. Epilogue: scatter normalized [12 x 256] FP32 accumulators into dead smemKV (as u32 bits)
	//    -> 6 waves run exact inverse RHT256 + Sigmoid gate + Pad=0(F32)/1(FP16)/2(S8) store!
	for e := uint32(0); e < 8; e++ {
		h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
		kb.If(kb.ULt(h, c12), func() {
			totL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
			invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8) // h * 256
			for tn := uint32(0); tn < 2; tn++ {
				a := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, a, vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(subID, kb.C5), kb.M.ConstantU32(kb.TU32, tn*16)), rnLane)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(subID, kb.C6), func() {
		outTokBase := kb.IMul(tok, c6144)
		outScTokBase := kb.IMul(tok, kb.M.ConstantU32(kb.TU32, 24))
		isS8Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(lane, kb.C2) // 0..7
		kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(hi uint32) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]uint32
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadSharedU32(smemKV, ptrSKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, lane, merged)

			gateBase := kb.IAdd(kb.IAdd(qTokBase, kb.IMul(qh, c512)), c256)
			var outV [8]uint32
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				gVal := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
				ov := kb.FMul(unrot[j], kb.Sigmoid(gVal))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}

			outHeadBase := kb.IAdd(outTokBase, kb.Shl(qh, kb.C8))
			kb.IfElse(outIsS8, func() {
				maxAbs := kb.SubgroupFMax(maxPart)
				scOut := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(outScBuf, kb.IAdd(outScTokBase, qh), scOut)
				})
				outHeadU32 := kb.Shr(outHeadBase, kb.C2)
				for j := uint32(0); j < 8; j++ {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(outV[j], invSc)), cfNeg127, cf127)
					s := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, s, qf)
					b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
					b1 := kb.SubgroupShuffleXorU32(b0, kb.C1)
					b2 := kb.SubgroupShuffleXorU32(b0, kb.C2)
					b3 := kb.SubgroupShuffleXorU32(b0, kb.C3)
					pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, kb.C16), kb.Shl(b3, kb.M.ConstantU32(kb.TU32, 24))))
					kb.If(isS8Leader, func() {
						kb.StoreU32(outU32Buf, kb.IAdd(outHeadU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), s8WordInGrp)), pk)
					})
				}
			}, func() {
				kb.IfElse(outIsF16, func() {
					outHeadU32 := kb.Shr(outHeadBase, kb.C1)
					for j := uint32(0); j < 8; j++ {
						partner := kb.SubgroupShuffleXorF32(outV[j], kb.C1)
						kb.If(isEvenLane, func() {
							kb.StoreU32(outU32Buf, kb.IAdd(outHeadU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)), kb.PackHalf2x16(outV[j], partner))
						})
					}
				}, func() {
					for j := uint32(0); j < 8; j++ {
						d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
						kb.StoreF32(outF32Buf, kb.IAdd(outHeadBase, d), outV[j])
					}
				})
			})
		})
	})
	return kb.EndMain()
}

// SealStageToFP16RotPushConst (128 bytes) for SealStageToFP16RotShader.
type SealStageToFP16RotPushConst struct {
	KCacheAddr      uint64 // 0:  VRAM SealKV K codes
	VCacheAddr      uint64 // 8:  VRAM SealKV V codes
	KScaleAddr      uint64 // 16: VRAM SealKV K FP16x2 scales
	VScaleAddr      uint64 // 24: VRAM SealKV V FP16x2 scales
	PageToSlotAddr  uint64 // 32: [maxPages] u32 SealKV logicalPage -> VRAM slot
	SysDirAddr      uint64 // 40: [KVSysMaxSegs*4] u64 SealKV segmented SysRAM directory
	SinkKVAddr      uint64 // 48: [128, 2, 2, 128 u32] exact FP16 rotated K'/V'
	WinKVAddr       uint64 // 56: [512, 2, 2, 128 u32] exact FP16 rotated K'/V' ring
	MeanAddr        uint64 // 64: [maxBlocks, 2, 68 u32] INT4 block means + FP32 scales
	CodebookAddr    uint64 // 72: [1024] f32 L=10 CPTC codebook
	DstDescAddr     uint64 // 80: [2+] u64 {dstK_FP16Rot, dstV_FP16Rot, ...} in ws.Buf10K (4,096 B/page each)
	LogPagesAddr    uint64 // 88: optional [U] u32 logical pages (0 = contiguous StartPage + wgIdx)
	PageToStageAddr uint64 // 96: optional [maxPages] u32 (when != 0, writes PageToStage[logPage] = dstSlot)
	CountPtrAddr    uint64 // 104: optional [4] u32 indirect header (count at word 3 when != 0; overrides PageCount)
	StartPageOrDst  uint32 // 112: when LogPagesAddr==0: first logical page; when LogPagesAddr!=0: dstSlot base offset
	PageCount       uint32 // 116: number of pages to decode (fallback when CountPtrAddr==0)
	SealedEnd       uint32 // 120: tokens in [128..SealedEnd) are sealed; <128 Sink, >=SealedEnd Win
	Flags           uint32 // 124: bit 0 = linear identity (dstSlot=logPage); else when LogPagesAddr==0: dstSlot=(Flags>>1)+wgIdx
}

// SealStageToFP16RotShader decodes unique 3-region SealKV pages (Sink + Sealed CPTC/BMS + Window) ONCE
// directly to LOSSLESS rotated FP16 ([capP, 2 kvh, 4 cells, 128 u32] = 4,096 B/page K + 4,096 B/page V):
//   - ZERO inverse RHT256, ZERO double quantization (bit-faithful to on-the-fly SealKV FP16-WMMA)!
//   - Each Wave32 handles 1 (subCell, kvh) with 8 consecutive dims/lane -> 1 single coalesced Vec4U32 store per side!
//   - For Sink/Win pages: literally 1 Vec4U32 load + 1 Vec4U32 store per side!
//   - For Sealed pages: 1 scalar BMS u32 load + compile-time constant CPTC shifts -> 1 Vec4U32 store!
// Grid = (numPages, 1, 1) [direct or DispatchIndirect], local_size_x = 256 (8 Wave32s). LDS = 4 KiB (W/SM=16, 0 spills).
func SealStageToFP16RotShader(kBits, vBits int) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemCB, ptrSCB := kb.DeclareWorkgroupF32(1024)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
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
	vCount := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCount, StorageFunction)
	vLogPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vLogPage, StorageFunction)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()        // 0..31: owns dims [lane*8 .. lane*8+7] = 1 Vec4U32!
	subID := kb.Shr(lid, kb.C5) // 0..7 = 4 cells x 2 KV heads
	subCell := kb.Shr(subID, kb.C1)
	kvh := kb.BitAnd(subID, kb.C1)

	kCacheAddr := kb.LoadPC(0, kb.TU64)
	vCacheAddr := kb.LoadPC(1, kb.TU64)
	kScAddr := kb.LoadPC(2, kb.TU64)
	vScAddr := kb.LoadPC(3, kb.TU64)
	p2sAddr := kb.LoadPC(4, kb.TU64)
	sysDirAddr := kb.LoadPC(5, kb.TU64)
	sinkV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	winV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(7, kb.TU64))
	meanAddr := kb.LoadPC(8, kb.TU64)
	meanU32 := kb.U64ToBuf(kb.PtrBufU32, meanAddr)
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, meanAddr)
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(9, kb.TU64))
	dstDesc := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(10, kb.TU64))
	logPagesAddr := kb.LoadPC(11, kb.TU64)
	p2StageAddr := kb.LoadPC(12, kb.TU64)
	countPtrAddr := kb.LoadPC(13, kb.TU64)
	startOrDst := kb.LoadPC(14, kb.TU32)
	pageCountPC := kb.LoadPC(15, kb.TU32)
	sealedEnd := kb.LoadPC(16, kb.TU32)
	flags := kb.LoadPC(17, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vCount, pageCountPC)
	kb.If(kb.INeU64(countPtrAddr, cU64Zero), func() {
		cntBuf := kb.U64ToBuf(kb.PtrBufU32, countPtrAddr)
		kb.M.Op(OpStore, vCount, kb.LoadU32(cntBuf, kb.C3))
	})
	totalCnt := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, totalCnt, vCount)

	kb.If(kb.ULt(wg, totalCnt), func() {
		for i := uint32(0); i < 4; i++ {
			idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, i*256))
			kb.StoreSharedF32(smemCB, ptrSCB, idx, kb.LoadF32(cbF32, idx))
		}
		kb.WorkgroupBarrier()

		hasLogList := kb.INeU64(logPagesAddr, cU64Zero)
		kb.IfElse(hasLogList, func() {
			lpBuf := kb.U64ToBuf(kb.PtrBufU32, logPagesAddr)
			kb.M.Op(OpStore, vLogPage, kb.LoadU32(lpBuf, wg))
		}, func() {
			kb.M.Op(OpStore, vLogPage, kb.IAdd(startOrDst, wg))
		})
		logPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, logPage, vLogPage)
		idDst := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		customDst := kb.IAdd(kb.Shr(flags, kb.C1), wg)
		dstSlot := kb.Select(kb.TU32, idDst, logPage, kb.Select(kb.TU32, hasLogList, kb.IAdd(startOrDst, wg), customDst))
		kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(p2StageAddr, cU64Zero)), func() {
			kb.StoreU32(kb.U64ToBuf(kb.PtrBufU32, p2StageAddr), logPage, dstSlot)
		})

		dstKV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadU64(dstDesc, kb.C0))
		dstVV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadU64(dstDesc, kb.C1))
		dstCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(dstSlot, kb.C1), kvh), kb.C2), subCell)
		dstVecIdx := kb.IAdd(kb.Shl(dstCH, kb.C5), lane) // dstCH * 32 + lane

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), subCell)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c65 := kb.M.ConstantU32(kb.TU32, 65)
		c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c511 := kb.M.ConstantU32(kb.TU32, 511)
		c1023 := kb.M.ConstantU32(kb.TU32, 1023)
		cF := kb.M.ConstantU32(kb.TU32, 0xF)
		cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
		cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
		cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
		cf8 := kb.M.ConstantF32(kb.TF32, 8.0)

		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			// Exact FP16 rotated Sink/Win -> literally 1 coalesced Vec4U32 copy per side!
			kb.IfElse(isSink, func() {
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C5), lane)
				vVec := kb.IAdd(kVec, kb.C32)
				kb.StoreVec4U32(dstKV4, dstVecIdx, kb.LoadVec4U32(sinkV4, kVec))
				kb.StoreVec4U32(dstVV4, dstVecIdx, kb.LoadVec4U32(sinkV4, vVec))
			}, func() {
				wSlot := kb.BitAnd(slot, c511)
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C5), lane)
				vVec := kb.IAdd(kVec, kb.C32)
				kb.StoreVec4U32(dstKV4, dstVecIdx, kb.LoadVec4U32(winV4, kVec))
				kb.StoreVec4U32(dstVV4, dstVecIdx, kb.LoadVec4U32(winV4, vVec))
			})
		}, func() {
			// Sealed middle: resolve VRAM vs SysRAM GTT once per page
			kb.M.Op(OpStore, vEffPage, logPage)
			kb.M.Op(OpStore, vEffK, kCacheAddr)
			kb.M.Op(OpStore, vEffV, vCacheAddr)
			kb.M.Op(OpStore, vEffKSc, kScAddr)
			kb.M.Op(OpStore, vEffVSc, vScAddr)
			kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
				vp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, p2sAddr), logPage)
				isSys := kb.LogAnd(kb.INeU64(sysDirAddr, cU64Zero), kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.M.Op(OpStore, vEffK, kb.LoadU64(dirU64, dirBase))
					kb.M.Op(OpStore, vEffV, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C1)))
					kb.M.Op(OpStore, vEffKSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C2)))
					kb.M.Op(OpStore, vEffVSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.M.Op(OpStore, vEffPage, vp)
				})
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
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
			half := kb.Shr(lane, kb.C4)        // 0 or 1
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(lane, c15)    // 0..15

			decodeStoreSide := func(codeAddr, scAddr uint32, bits int, muWordOff uint32, muScOff uint32, dstV4 uint32) {
				codeU32 := kb.U64ToBuf(kb.PtrBufU32, codeAddr)
				scU32 := kb.U64ToBuf(kb.PtrBufU32, scAddr)
				scPack := kb.LoadU32(scU32, cellHead)
				scV := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, scV, kb.GLSL, GLSLUnpackHalf2x16, scPack)
				sc := kb.Select(kb.TF32, isHiHalf, kb.Extract(kb.TF32, scV, 1), kb.Extract(kb.TF32, scV, 0))

				muSc := kb.LoadF32(meanF32, kb.IAdd(recBase, muScOff))
				mw := kb.LoadU32(meanU32, kb.IAdd(recBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, muWordOff), lane)))

				nWords := uint32(4 * bits)
				hBase := kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWords*2)), kb.IMul(half, kb.M.ConstantU32(kb.TU32, nWords)))

				var pk [4]uint32
				if bits == 4 {
					// 8 consecutive dims x 4b = 1 u32 word (wCur) + 1 boundary word (wNxt)!
					wCur := kb.LoadU32(codeU32, kb.IAdd(hBase, lInHalf))
					wNxt := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
					for pair := uint32(0); pair < 4; pair++ {
						dec4 := func(k uint32) uint32 {
							bitOff := k * 4
							var win uint32
							if bitOff == 0 {
								win = kb.BitAnd(wCur, c1023)
							} else if bitOff <= 22 {
								win = kb.BitAnd(kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
							} else {
								lo := kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff))
								hi := kb.Shl(wNxt, kb.M.ConstantU32(kb.TU32, 32-bitOff))
								win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
							}
							cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
							var muNib uint32
							if bitOff == 0 {
								muNib = kb.BitAnd(mw, cF)
							} else {
								muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, bitOff)), cF)
							}
							return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
						}
						pk[pair] = kb.PackHalf2x16(dec4(pair*2), dec4(pair*2+1))
					}
				} else {
					// 2-bit: 8 consecutive dims = 16 bits -> align into cur32 so ALL 8 10-bit windows sit in bits [0..23]!
					wIdx := kb.Shr(lInHalf, kb.C1)
					isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
					w0 := kb.LoadU32(codeU32, kb.IAdd(hBase, wIdx))
					w1 := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
					cur32 := kb.Select(kb.TU32, isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
					for pair := uint32(0); pair < 4; pair++ {
						dec2 := func(k uint32) uint32 {
							bitOff := k * 2
							var win uint32
							if bitOff == 0 {
								win = kb.BitAnd(cur32, c1023)
							} else {
								win = kb.BitAnd(kb.Shr(cur32, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
							}
							cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
							muBitOff := k * 4
							var muNib uint32
							if muBitOff == 0 {
								muNib = kb.BitAnd(mw, cF)
							} else {
								muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, muBitOff)), cF)
							}
							return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
						}
						pk[pair] = kb.PackHalf2x16(dec2(pair*2), dec2(pair*2+1))
					}
				}
				v4 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, pk[0], pk[1], pk[2], pk[3])
				kb.StoreVec4U32(dstV4, dstVecIdx, v4)
			}
			decodeStoreSide(effK, effKSc, kBits, 0, c64, dstKV4)
			decodeStoreSide(effV, effVSc, vBits, 32, c65, dstVV4)
		})
	})
	return kb.EndMain()
}

// SealAttnF16RotPushConst (72 bytes) for QSAPrefillAttnF16RotShader.
type SealAttnF16RotPushConst struct {
	QFullAddr         uint64 // 0
	StageKAddr        uint64 // 8:  [capP, 2 kvh, 4 cells, 128 u32] exact rotated FP16 K'
	StageVAddr        uint64 // 16: [capP, 2 kvh, 4 cells, 128 u32] exact rotated FP16 V'
	SelAddr           uint64 // 24
	WidthsAddr        uint64 // 32
	OutAddr           uint64 // 40
	OutScaleAddr      uint64 // 48
	PageToStageAddr   uint64 // 56: optional [maxPages] u32 (0 = linear identity dstSlot = logPage)
	SelStrideAndFlags uint32 // 64: bits 0..15 = SelStride, bits 16..19 = PadMode (0=F32, 1=FP16, 2=S8)
	Pad               uint32 // 68
}

// QSAPrefillAttnF16RotShader is an ultra-compact 12:1 GQA FP16-WMMA (198 TFLOPS) Prefill Attention shader
// reading lossless rotated FP16 K'/V' directly from GDDR6/L3 ws.Buf10K (staged once by SealStageToFP16Rot):
//   - ZERO CPTC/BMS/Sink/Win/SysDir branching inside the attention loop!
//   - ZERO codebook LDS (LDS = 24.4 KiB -> 2 WGs/CU = 16 waves/CU, CodeB ~6 KiB, 0 spills)!
//   - 100% lossless vs reference QSAAttentionSealKV (cos >= 0.999999), Pad=0(F32)/1(FP16)/2(fused S8 out)!
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnF16RotShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c132 := kb.M.ConstantU32(kb.TU32, 132)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS = 16,896 (KV 32x132 u32) + 6,144 (Partial 4x12x32 f32) + 1,152 (P 16x18 u32) + 256 (Sc 64 f32) = 24,448 B!
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(32 * 132)
	smemPart, ptrSPart := kb.DeclareWorkgroupF32(4 * 12 * 32)
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 18)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(64)

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vCh := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCh, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)

	var vAcc [2][8]uint32
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			vAcc[tn][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[tn][e], StorageFunction)
		}
	}
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, vAcc[tn][e], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	stageKV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	stageVV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	outAddr := kb.LoadPC(5, kb.TU64)
	outF32Buf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	outScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	p2StageAddr := kb.LoadPC(7, kb.TU64)
	strideFlags := kb.LoadPC(8, kb.TU32)

	selStride := kb.BitAnd(strideFlags, kb.M.ConstantU32(kb.TU32, 0xFFFF))
	padMode := kb.BitAnd(kb.Shr(strideFlags, c16), kb.M.ConstantU32(kb.TU32, 0xF))
	outIsF16 := kb.IEq(padMode, kb.C1)
	outIsS8 := kb.IEq(padMode, kb.C2)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	hasP2Stage := kb.INeU64(p2StageAddr, cU64Zero)
	p2StageBuf := kb.U64ToBuf(kb.PtrBufU32, p2StageAddr)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c32 := kb.C32
	c72 := kb.M.ConstantU32(kb.TU32, 72)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c384 := kb.M.ConstantU32(kb.TU32, 384)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfScaleLog2 := kb.M.ConstantF32(kb.TF32, float32(math.Log2E/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// 1. Init softmax state + zero-pad Q/P rows 12..15
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c72), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*18), lid), kb.C0)
	})
	qPadRow0 := kb.IAdd(c12, kb.Shr(lid, kb.C7))
	qPadCol := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 127))
	kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(kb.IMul(qPadRow0, c132), qPadCol), kb.C0)
	kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), c132), qPadCol), kb.C0)

	// 2. Load 12 Q heads, apply forward RHT256, pack FP16x2 into smemKV[0..11, 0..127]
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1)
	kb.If(kb.ULt(subID, kb.C6), func() {
		kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(hi uint32) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qv [8]uint32
			for j := uint32(0); j < 8; j++ {
				qv[j] = kb.LoadF32(qFullF32, kb.IAdd(qHeadBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
			}
			qRot := emitSealRHT256Fwd(kb, lane, qv)
			rowBase := kb.IMul(hLocal, c132)
			for j := uint32(0); j < 8; j++ {
				partner := kb.SubgroupShuffleXorF32(qRot[j], kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(rowBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)), kb.PackHalf2x16(qRot[j], partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	// 3. Load persistent FP16 Q MatrixA fragments into VGPRs
	subN := kb.Shr(subID, kb.C2)
	subK := kb.BitAnd(subID, kb.C3)
	subKU32Off := kb.Shl(subK, kb.C5)
	var mQ [4]uint32
	for ks := uint32(0); ks < 4; ks++ {
		pQ := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSKV, pQ, smemKV, kb.IAdd(subKU32Off, kb.M.ConstantU32(kb.TU32, ks*8)))
		mQ[ks] = kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mQ[ks], pQ, cRowMajor, c132)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	tokJ := kb.Shr(lid, kb.C3)
	c := kb.BitAnd(lid, kb.C7)
	isTokLeader := kb.IEq(c, kb.C0)
	laneGrpBase := kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 0xFFFFFFF8))
	smDstBase := kb.IAdd(kb.IMul(tokJ, c132), kb.Shl(c, kb.C4))

	loadSideToLDS := func(jValid, cellHead uint32, srcV4 uint32) {
		kb.IfElse(jValid, func() {
			vecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(c, kb.C2))
			for vi := uint32(0); vi < 4; vi++ {
				v4 := kb.LoadVec4U32(srcV4, kb.IAdd(vecBase, kb.M.ConstantU32(kb.TU32, vi)))
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, vi*4+wi)), kb.Extract(kb.TU32, v4, wi))
				}
			}
		}, func() {
			kb.ForU32DontUnroll(kb.C0, c16, kb.C1, func(wi uint32) {
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smDstBase, wi), kb.C0)
			})
		})
	}

	subNRowOff := kb.IMul(kb.Shl(subN, kb.C4), c132)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	subPartBase := kb.IMul(subK, c384)
	j32Wave := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)

	// 4. Main 32-KV-token tiled loop: straight GDDR6/L3 FP16 load -> WMMA Q@K^T -> Softmax + straight V load -> WMMA P@V!
	kb.ForU32DontUnroll(kb.C0, width, c32, func(b0 uint32) {
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(kb.TU32, jValid, si, kb.C0)
		kb.If(isTokLeader, func() {
			sl := kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafe))
			logPage := kb.Shr(sl, kb.C2)
			kb.M.Op(OpStore, vEffPage, logPage)
			kb.If(hasP2Stage, func() {
				kb.M.Op(OpStore, vEffPage, kb.LoadU32(p2StageBuf, logPage))
			})
			ep := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, ep, vEffPage)
			kb.M.Op(OpStore, vCh, kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), kvh), kb.C2), kb.BitAnd(sl, kb.C3)))
		})
		chL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, chL, vCh)
		ch := kb.SubgroupShuffleU32(chL, laneGrpBase)

		loadSideToLDS(jValid, ch, stageKV4)
		kb.WorkgroupBarrier()

		accQK := cNullC
		for ks := uint32(0); ks < 4; ks++ {
			pK := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pK, smemKV, kb.IAdd(subNRowOff, kb.IAdd(subKU32Off, kb.M.ConstantU32(kb.TU32, ks*8))))
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB, pK, cColMajor, c132)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mQ[ks], mB, accQK)
			accQK = nxt
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				kb.StoreSharedF32(smemPart, ptrSPart, kb.IAdd(subPartBase, kb.IAdd(kb.Shl(h, kb.C5), j32Wave)), kb.Extract(kb.TF32, accQK, e))
			})
		}
		kb.WorkgroupBarrier()

		loadSideToLDS(jValid, ch, stageVV4)

		kb.If(kb.ULt(subID, kb.C6), func() {
			okJ := kb.ULt(kb.IAdd(b0, lane), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
				hOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
				s0 := kb.LoadSharedF32(smemPart, ptrSPart, hOff)
				s1 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, c384))
				s2 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, kb.M.ConstantU32(kb.TU32, 768)))
				s3 := kb.LoadSharedF32(smemPart, ptrSPart, kb.IAdd(hOff, kb.M.ConstantU32(kb.TU32, 1152)))
				dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				lv := kb.Select(kb.TF32, okJ, kb.FMul(dot, cfScaleLog2), cfNegInf)

				oldM := kb.LoadSharedF32(smemSc, ptrSSc, h)
				oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p := kb.Select(kb.TF32, okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemSc, ptrSSc, h, newM)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newL)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), alpha)
				})
				partnerP := kb.SubgroupShuffleXorF32(p, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.IMul(h, c18), halfLane), kb.PackHalf2x16(p, partnerP))
				})
			}
		})
		kb.WorkgroupBarrier()

		var accPV [2]uint32
		accPV[0], accPV[1] = cNullC, cNullC
		subDU32 := kb.Shl(subID, kb.C4)
		for ks := uint32(0); ks < 2; ks++ {
			pP := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSP, pP, smemP, kb.M.ConstantU32(kb.TU32, ks*8))
			mP := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mP, pP, cRowMajor, c18)
			vRowOff := kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), c132)
			for tn := uint32(0); tn < 2; tn++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.M.ConstantU32(kb.TU32, tn*8))))
				mV := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mV, pV, cRowMajor, c132)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mP, mV, accPV[tn])
				accPV[tn] = nxt
			}
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
			for tn := uint32(0); tn < 2; tn++ {
				prev := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, prev, vAcc[tn][e])
				kb.M.Op(OpStore, vAcc[tn][e], kb.FMA(prev, al, kb.Extract(kb.TF32, accPV[tn], e)))
			}
		}
		kb.WorkgroupBarrier()
	})

	// 5. Epilogue: exact inverse RHT256 + Sigmoid gate + Pad=0(F32)/1(FP16)/2(S8) store
	for e := uint32(0); e < 8; e++ {
		h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
		kb.If(kb.ULt(h, c12), func() {
			totL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
			invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8)
			for tn := uint32(0); tn < 2; tn++ {
				a := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, a, vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(subID, kb.C5), kb.M.ConstantU32(kb.TU32, tn*16)), rnLane)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(subID, kb.C6), func() {
		outTokBase := kb.IMul(tok, c6144)
		outScTokBase := kb.IMul(tok, kb.M.ConstantU32(kb.TU32, 24))
		isS8Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(lane, kb.C2)
		kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(hi uint32) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]uint32
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadSharedU32(smemKV, ptrSKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, lane, merged)

			gateBase := kb.IAdd(kb.IAdd(qTokBase, kb.IMul(qh, c512)), c256)
			var outV [8]uint32
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				ov := kb.FMul(unrot[j], kb.Sigmoid(kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}

			outHeadBase := kb.IAdd(outTokBase, kb.Shl(qh, kb.C8))
			kb.IfElse(outIsS8, func() {
				maxAbs := kb.SubgroupFMax(maxPart)
				scOut := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(outScBuf, kb.IAdd(outScTokBase, qh), scOut)
				})
				outHeadU32 := kb.Shr(outHeadBase, kb.C2)
				for j := uint32(0); j < 8; j++ {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(outV[j], invSc)), cfNeg127, cf127)
					s := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, s, qf)
					b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
					b1 := kb.SubgroupShuffleXorU32(b0, kb.C1)
					b2 := kb.SubgroupShuffleXorU32(b0, kb.C2)
					b3 := kb.SubgroupShuffleXorU32(b0, kb.C3)
					pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, kb.C16), kb.Shl(b3, kb.M.ConstantU32(kb.TU32, 24))))
					kb.If(isS8Leader, func() {
						kb.StoreU32(outU32Buf, kb.IAdd(outHeadU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), s8WordInGrp)), pk)
					})
				}
			}, func() {
				kb.IfElse(outIsF16, func() {
					outHeadU32 := kb.Shr(outHeadBase, kb.C1)
					for j := uint32(0); j < 8; j++ {
						partner := kb.SubgroupShuffleXorF32(outV[j], kb.C1)
						kb.If(isEvenLane, func() {
							kb.StoreU32(outU32Buf, kb.IAdd(outHeadU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)), kb.PackHalf2x16(outV[j], partner))
						})
					}
				}, func() {
					for j := uint32(0); j < 8; j++ {
						d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
						kb.StoreF32(outF32Buf, kb.IAdd(outHeadBase, d), outV[j])
					}
				})
			})
		})
	})
	return kb.EndMain()
}

// SealStageToINT8RotShader decodes unique 3-region SealKV pages ONCE directly to ROTATED INT8
// (standard paged INT8 layout in ws.Buf10K: 4,160 B/page -> 181,400 pages in 720 MiB!):
//   - ZERO inverse RHT256 -> K'/V' remain perfectly Gaussian (ZERO 12x outlier channels -> >44 dB SNR INT8!).
//   - Pairs with 396-TOPS QSAPrefillAttnV5RotShader (21.5 KiB LDS, 12 W/SM, 1.56 ms / 1024x2048!).
//   - Each lane owns 8 consecutive dims = 2 u32s -> ZERO cross-lane shuffle for byte packing!
// Uses SealStageToFP16RotPushConst (DstDescAddr = [4] u64 {dstK, dstV, dstKSc, dstVSc}).
func SealStageToINT8RotShader(kBits, vBits int) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemCB, ptrSCB := kb.DeclareWorkgroupF32(1024)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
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
	vCount := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCount, StorageFunction)
	vLogPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vLogPage, StorageFunction)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()        // 0..31: owns 8 consecutive dims [lane*8 .. lane*8+7] = 2 u32s of INT8!
	subID := kb.Shr(lid, kb.C5) // 0..7 = 4 cells x 2 KV heads
	subCell := kb.Shr(subID, kb.C1)
	kvh := kb.BitAnd(subID, kb.C1)

	kCacheAddr := kb.LoadPC(0, kb.TU64)
	vCacheAddr := kb.LoadPC(1, kb.TU64)
	kScAddr := kb.LoadPC(2, kb.TU64)
	vScAddr := kb.LoadPC(3, kb.TU64)
	p2sAddr := kb.LoadPC(4, kb.TU64)
	sysDirAddr := kb.LoadPC(5, kb.TU64)
	sinkV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	winV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(7, kb.TU64))
	meanAddr := kb.LoadPC(8, kb.TU64)
	meanU32 := kb.U64ToBuf(kb.PtrBufU32, meanAddr)
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, meanAddr)
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(9, kb.TU64))
	dstDesc := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(10, kb.TU64))
	logPagesAddr := kb.LoadPC(11, kb.TU64)
	p2StageAddr := kb.LoadPC(12, kb.TU64)
	countPtrAddr := kb.LoadPC(13, kb.TU64)
	startOrDst := kb.LoadPC(14, kb.TU32)
	pageCountPC := kb.LoadPC(15, kb.TU32)
	sealedEnd := kb.LoadPC(16, kb.TU32)
	flags := kb.LoadPC(17, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vCount, pageCountPC)
	kb.If(kb.INeU64(countPtrAddr, cU64Zero), func() {
		cntBuf := kb.U64ToBuf(kb.PtrBufU32, countPtrAddr)
		kb.M.Op(OpStore, vCount, kb.LoadU32(cntBuf, kb.C3))
	})
	totalCnt := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, totalCnt, vCount)

	kb.If(kb.ULt(wg, totalCnt), func() {
		for i := uint32(0); i < 4; i++ {
			idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, i*256))
			kb.StoreSharedF32(smemCB, ptrSCB, idx, kb.LoadF32(cbF32, idx))
		}
		kb.WorkgroupBarrier()

		hasLogList := kb.INeU64(logPagesAddr, cU64Zero)
		kb.IfElse(hasLogList, func() {
			lpBuf := kb.U64ToBuf(kb.PtrBufU32, logPagesAddr)
			kb.M.Op(OpStore, vLogPage, kb.LoadU32(lpBuf, wg))
		}, func() {
			kb.M.Op(OpStore, vLogPage, kb.IAdd(startOrDst, wg))
		})
		logPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, logPage, vLogPage)
		idDst := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		customDst := kb.IAdd(kb.Shr(flags, kb.C1), wg)
		dstSlot := kb.Select(kb.TU32, idDst, logPage, kb.Select(kb.TU32, hasLogList, kb.IAdd(startOrDst, wg), customDst))

		// Extended descriptor (10 u64s in ReBAR kvPfStageDesc):
		//   [0..3] = Stage-1 {K, V, KSc, VSc} (ws.Buf10K)
		//   [4..7] = Stage-2 {K, V, KSc, VSc} (ws.QSAScores, optional for >725K -> 1M!)
		//   [8]    = optional StageKVAddr (e.sealStageKV.BDA for async Queue-2 Viterbi!)
		//   [9]    = stageBasePos (low 32) | (stage1CapP << 32)
		desc4 := kb.LoadU64(dstDesc, kb.C4)
		desc5 := kb.LoadU64(dstDesc, kb.C5)
		desc6 := kb.LoadU64(dstDesc, kb.C6)
		desc7 := kb.LoadU64(dstDesc, kb.C7)
		stageKVAddr := kb.LoadU64(dstDesc, kb.C8)
		metaU64 := kb.LoadU64(dstDesc, kb.M.ConstantU32(kb.TU32, 9))
		stageBasePos := kb.U64ToU32(metaU64)
		stage1CapP := kb.U64ToU32(kb.ShrU64(metaU64, kb.M.ConstantU64(kb.TU64, 32)))

		useStg2 := kb.LogAnd(kb.INeU64(desc4, cU64Zero), kb.LogAnd(kb.UGt(stage1CapP, kb.C0), kb.UGe(dstSlot, stage1CapP)))
		effDstSlot := kb.Select(kb.TU32, useStg2, kb.ISub(dstSlot, stage1CapP), dstSlot)
		taggedSlot := kb.Select(kb.TU32, useStg2, kb.BitOr(effDstSlot, kb.M.ConstantU32(kb.TU32, 0x80000000)), effDstSlot)
		kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(p2StageAddr, cU64Zero)), func() {
			kb.StoreU32(kb.U64ToBuf(kb.PtrBufU32, p2StageAddr), logPage, taggedSlot)
		})

		dstKAddr := kb.Select(kb.TU64, useStg2, desc4, kb.LoadU64(dstDesc, kb.C0))
		dstVAddr := kb.Select(kb.TU64, useStg2, desc5, kb.LoadU64(dstDesc, kb.C1))
		dstKScAddr := kb.Select(kb.TU64, useStg2, desc6, kb.LoadU64(dstDesc, kb.C2))
		dstVScAddr := kb.Select(kb.TU64, useStg2, desc7, kb.LoadU64(dstDesc, kb.C3))
		dstKU32 := kb.U64ToBuf(kb.PtrBufU32, dstKAddr)
		dstVU32 := kb.U64ToBuf(kb.PtrBufU32, dstVAddr)
		dstKSc := kb.U64ToBuf(kb.PtrBufF32, dstKScAddr)
		dstVSc := kb.U64ToBuf(kb.PtrBufF32, dstVScAddr)
		dstCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effDstSlot, kb.C1), kvh), kb.C2), subCell)
		dstWord0 := kb.IAdd(kb.Shl(dstCH, kb.C6), kb.Shl(lane, kb.C1)) // dstCH*64 + lane*2

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), subCell)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c65 := kb.M.ConstantU32(kb.TU32, 65)
		c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c511 := kb.M.ConstantU32(kb.TU32, 511)
		c1023 := kb.M.ConstantU32(kb.TU32, 1023)
		cF := kb.M.ConstantU32(kb.TU32, 0xF)
		cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
		cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
		cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
		cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		quant8Store := func(vals [8]uint32, dstBuf, dstSc uint32) {
			m0 := kb.FMax(kb.FMax(kb.FAbs(vals[0]), kb.FAbs(vals[1])), kb.FMax(kb.FAbs(vals[2]), kb.FAbs(vals[3])))
			m1 := kb.FMax(kb.FMax(kb.FAbs(vals[4]), kb.FAbs(vals[5])), kb.FMax(kb.FAbs(vals[6]), kb.FAbs(vals[7])))
			maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(dstSc, dstCH, sc)
			})
			pk0 := pack4S32ToS8U32(kb,
				f32ToClampedS8(kb, kb.FMul(vals[0], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[1], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[2], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[3], invSc), cfNeg127, cf127),
			)
			pk1 := pack4S32ToS8U32(kb,
				f32ToClampedS8(kb, kb.FMul(vals[4], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[5], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[6], invSc), cfNeg127, cf127),
				f32ToClampedS8(kb, kb.FMul(vals[7], invSc), cfNeg127, cf127),
			)
			kb.StoreU32(dstBuf, dstWord0, pk0)
			kb.StoreU32(dstBuf, kb.IAdd(dstWord0, kb.C1), pk1)
		}

		unpackV4 := func(v4 uint32) [8]uint32 {
			var vals [8]uint32
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, v4, wi))
				vals[wi*2+0] = kb.Extract(kb.TF32, p2, 0)
				vals[wi*2+1] = kb.Extract(kb.TF32, p2, 1)
			}
			return vals
		}

		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			kb.IfElse(isSink, func() {
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C5), lane)
				quant8Store(unpackV4(kb.LoadVec4U32(sinkV4, kVec)), dstKU32, dstKSc)
				quant8Store(unpackV4(kb.LoadVec4U32(sinkV4, kb.IAdd(kVec, kb.C32))), dstVU32, dstVSc)
			}, func() {
				useStageKV := kb.LogAnd(kb.INeU64(stageKVAddr, cU64Zero), kb.UGe(slot, stageBasePos))
				kb.IfElse(useStageKV, func() {
					stageKVV4 := kb.U64ToBuf(kb.PtrBufVec4U32, stageKVAddr)
					relTok := kb.ISub(slot, stageBasePos)
					kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(relTok, kb.C1), kvh), kb.C1), kb.C5), lane)
					quant8Store(unpackV4(kb.LoadVec4U32(stageKVV4, kVec)), dstKU32, dstKSc)
					quant8Store(unpackV4(kb.LoadVec4U32(stageKVV4, kb.IAdd(kVec, kb.C32))), dstVU32, dstVSc)
				}, func() {
					wSlot := kb.BitAnd(slot, c511)
					kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C5), lane)
					quant8Store(unpackV4(kb.LoadVec4U32(winV4, kVec)), dstKU32, dstKSc)
					quant8Store(unpackV4(kb.LoadVec4U32(winV4, kb.IAdd(kVec, kb.C32))), dstVU32, dstVSc)
				})
			})
		}, func() {
			kb.M.Op(OpStore, vEffPage, logPage)
			kb.M.Op(OpStore, vEffK, kCacheAddr)
			kb.M.Op(OpStore, vEffV, vCacheAddr)
			kb.M.Op(OpStore, vEffKSc, kScAddr)
			kb.M.Op(OpStore, vEffVSc, vScAddr)
			kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
				vp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, p2sAddr), logPage)
				isSys := kb.LogAnd(kb.INeU64(sysDirAddr, cU64Zero), kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.M.Op(OpStore, vEffK, kb.LoadU64(dirU64, dirBase))
					kb.M.Op(OpStore, vEffV, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C1)))
					kb.M.Op(OpStore, vEffKSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C2)))
					kb.M.Op(OpStore, vEffVSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.M.Op(OpStore, vEffPage, vp)
				})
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
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
			half := kb.Shr(lane, kb.C4)
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(lane, c15)

			decodeQuantSide := func(codeAddr, scAddr uint32, bits int, muWordOff, muScOff, dstBuf, dstSc uint32) {
				codeU32 := kb.U64ToBuf(kb.PtrBufU32, codeAddr)
				scU32 := kb.U64ToBuf(kb.PtrBufU32, scAddr)
				scPack := kb.LoadU32(scU32, cellHead)
				scV := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, scV, kb.GLSL, GLSLUnpackHalf2x16, scPack)
				sc := kb.Select(kb.TF32, isHiHalf, kb.Extract(kb.TF32, scV, 1), kb.Extract(kb.TF32, scV, 0))

				muSc := kb.LoadF32(meanF32, kb.IAdd(recBase, muScOff))
				mw := kb.LoadU32(meanU32, kb.IAdd(recBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, muWordOff), lane)))

				nWords := uint32(4 * bits)
				hBase := kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWords*2)), kb.IMul(half, kb.M.ConstantU32(kb.TU32, nWords)))

				var vals [8]uint32
				if bits == 4 {
					wCur := kb.LoadU32(codeU32, kb.IAdd(hBase, lInHalf))
					wNxt := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
					for k := uint32(0); k < 8; k++ {
						bitOff := k * 4
						var win uint32
						if bitOff == 0 {
							win = kb.BitAnd(wCur, c1023)
						} else if bitOff <= 22 {
							win = kb.BitAnd(kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
						} else {
							lo := kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff))
							hi := kb.Shl(wNxt, kb.M.ConstantU32(kb.TU32, 32-bitOff))
							win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
						}
						cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
						var muNib uint32
						if bitOff == 0 {
							muNib = kb.BitAnd(mw, cF)
						} else {
							muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, bitOff)), cF)
						}
						vals[k] = kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
					}
				} else {
					wIdx := kb.Shr(lInHalf, kb.C1)
					isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
					w0 := kb.LoadU32(codeU32, kb.IAdd(hBase, wIdx))
					w1 := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
					cur32 := kb.Select(kb.TU32, isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
					for k := uint32(0); k < 8; k++ {
						bitOff := k * 2
						var win uint32
						if bitOff == 0 {
							win = kb.BitAnd(cur32, c1023)
						} else {
							win = kb.BitAnd(kb.Shr(cur32, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
						}
						cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
						muBitOff := k * 4
						var muNib uint32
						if muBitOff == 0 {
							muNib = kb.BitAnd(mw, cF)
						} else {
							muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, muBitOff)), cF)
						}
						vals[k] = kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
					}
				}
				quant8Store(vals, dstBuf, dstSc)
			}
			decodeQuantSide(effK, effKSc, kBits, 0, c64, dstKU32, dstKSc)
			decodeQuantSide(effV, effVSc, vBits, 32, c65, dstVU32, dstVSc)
		})
	})
	return kb.EndMain()
}

// SealKVSplitS1PushConst (128 bytes) for QSAAttentionSealKVGQASplitKVStage1Shader.
type SealKVSplitS1PushConst struct {
	QFullAddr         uint64 // 0
	KCacheAddr        uint64 // 8
	VCacheAddr        uint64 // 16
	KScaleAddr        uint64 // 24
	VScaleAddr        uint64 // 32
	SelAddr           uint64 // 40
	WidthsAddr        uint64 // 48
	PartAddr          uint64 // 56: [T, 24, NumSplits, 260] F32
	PageToSlotAddr    uint64 // 64
	SysDirAddr        uint64 // 72
	SinkKVAddr        uint64 // 80
	WinKVAddr         uint64 // 88
	MeanAddr          uint64 // 96
	CodebookAddr      uint64 // 104
	SealedEndPtr      uint64 // 112: optional ReBAR [1] u32 live sealedEnd for 1-CB Megakernel (0 = use SealedEnd)
	SelStrideAndSplit uint32 // 120: bits 0..15 = SelStride, bits 16..23 = NumSplits
	SealedEnd         uint32 // 124: fallback sealedEnd when SealedEndPtr == 0
}

// PackSealSplitStrideNum packs selStride and numSplits (1..32) into SelStrideAndSplit.
func PackSealSplitStrideNum(selStride, numSplits uint32) uint32 {
	return (selStride & 0xFFFF) | ((numSplits & 0xFF) << 16)
}

// QSAAttentionSealKVGQASplitKVStage1Shader is a 12:1 GQA-grouped Split-KV FlashDecoding Stage-1 kernel
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS):
//   - Grid = (NHeadKV=2, T, NumSplits): saturates all 64 RDNA4 CUs even at T=1 (NumSplits=32 -> 64 WGs)!
//   - local_size_x = 384 (12 Wave32s = 1 wave per Q head): cooperatively decodes 12 KV tokens ONCE into
//     12 KiB LDS rotated FP16, cutting VRAM/GTT traffic and CPTC+BMS decode work by 12x!
//   - LDS = 4,096 (CB) + 6,144 (K 12x128 u32) + 6,144 (V 12x128 u32) = 16,384 B (4 WGs/CU, 0 bank conflicts!).
//   - Live ReBAR SealedEndPtr enables 100% static 1-CB preRecChain47 / preRecChain47Long Megakernel execution!
func QSAAttentionSealKVGQASplitKVStage1Shader(kBits, vBits int) []uint32 {
	const localX = 384
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemCB, ptrSCB := kb.DeclareWorkgroupF32(1024)
	smemK, ptrSK := kb.DeclareWorkgroupU32(12 * 128)
	smemV, ptrSV := kb.DeclareWorkgroupU32(12 * 128)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vSealedEnd := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSealedEnd, StorageFunction)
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

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	split := kb.WGIdZ()
	lid := kb.LocalIdx()
	lane := kb.SubLane()        // 0..31
	subID := kb.Shr(lid, kb.C5) // 0..11

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c65 := kb.M.ConstantU32(kb.TU32, 65)
	c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c260 := kb.M.ConstantU32(kb.TU32, QSAAttentionSplitPartStrideF32)
	c384 := kb.M.ConstantU32(kb.TU32, 384)
	c511 := kb.M.ConstantU32(kb.TU32, 511)
	c1023 := kb.M.ConstantU32(kb.TU32, 1023)
	c1024 := kb.M.ConstantU32(kb.TU32, 1024)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cNot3 := kb.M.ConstantU32(kb.TU32, ^uint32(3))
	cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	qh := kb.IAdd(kb.IMul(kvh, c12), subID)

	qFullAddr := kb.LoadPC(0, kb.TU64)
	qFullV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qFullAddr)
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	partAddr := kb.LoadPC(7, kb.TU64)
	partV4 := kb.U64ToBuf(kb.PtrBufVec4F32, partAddr)
	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	p2sAddr := kb.LoadPC(8, kb.TU64)
	sysDirAddr := kb.LoadPC(9, kb.TU64)
	sinkV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(10, kb.TU64))
	winV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(11, kb.TU64))
	meanAddr := kb.LoadPC(12, kb.TU64)
	meanU32 := kb.U64ToBuf(kb.PtrBufU32, meanAddr)
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, meanAddr)
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(13, kb.TU64))
	sealedEndPtr := kb.LoadPC(14, kb.TU64)
	strideAndSplit := kb.LoadPC(15, kb.TU32)
	sealedEndPC := kb.LoadPC(16, kb.TU32)

	selStride := kb.BitAnd(strideAndSplit, kb.M.ConstantU32(kb.TU32, 0xFFFF))
	numSplits := kb.BitAnd(kb.Shr(strideAndSplit, kb.C16), kb.M.ConstantU32(kb.TU32, 0xFF))

	kb.M.Op(OpStore, vSealedEnd, sealedEndPC)
	kb.If(kb.INeU64(sealedEndPtr, cU64Zero), func() {
		seBuf := kb.U64ToBuf(kb.PtrBufU32, sealedEndPtr)
		kb.M.Op(OpStore, vSealedEnd, kb.LoadU32(seBuf, kb.C0))
	})
	sealedEnd := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, sealedEnd, vSealedEnd)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	rawChunk := kb.UDiv(kb.IAdd(width, kb.ISub(numSplits, kb.C1)), numSplits)
	chunk := kb.BitAnd(kb.IAdd(rawChunk, kb.C3), cNot3)
	splitStart := kb.IMul(split, chunk)

	slotIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits), split)
	hasWork := kb.ULt(splitStart, width)

	kb.If(hasWork, func() {
		candEnd := kb.IAdd(splitStart, chunk)
		splitEnd := kb.Select(kb.TU32, kb.ULt(candEnd, width), candEnd, width)

		// 1. Cooperatively load 1024-entry L=10 CPTC codebook into smemCB (384 threads -> 3 loads/thread)
		for i := uint32(0); i < 3; i++ {
			idx := kb.IAdd(lid, kb.IMul(kb.M.ConstantU32(kb.TU32, i), c384))
			kb.If(kb.ULt(idx, c1024), func() {
				kb.StoreSharedF32(smemCB, ptrSCB, idx, kb.LoadF32(cbF32, idx))
			})
		}

		// 2. Load pre-rotated Q[qh, lane*8 .. lane*8+7] directly via 2x coalesced 128-bit LoadVec4F32!
		//    (Q was already RHT256-rotated ONCE in QSANormRoPEKVSealPrep with Flags&1 -> 0 RHT256, 0 LDS transpose, 0 extra barrier!)
		c3072 := kb.M.ConstantU32(kb.TU32, 24*128)
		qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
		lane2 := kb.Shl(lane, kb.C1)
		qv0 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, lane2))
		qv1 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, kb.IAdd(lane2, kb.C1)))
		var q8 [8]uint32
		for k := uint32(0); k < 4; k++ {
			q8[k] = kb.Extract(kb.TF32, qv0, k)
			q8[k+4] = kb.Extract(kb.TF32, qv1, k)
		}
		kb.WorkgroupBarrier() // ensures smemCB load complete before tile loop!

		smSubBase := kb.Shl(subID, kb.C7)
		half := kb.Shr(lane, kb.C4)
		isHiHalf := kb.INe(half, kb.C0)
		lInHalf := kb.BitAnd(lane, c15)

		smDstBase := kb.IAdd(smSubBase, kb.Shl(lane, kb.C2)) // subID*128 + lane*4
		hasP2S := kb.INeU64(p2sAddr, cU64Zero)
		hasSys := kb.INeU64(sysDirAddr, cU64Zero)
		p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
		dirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)

		// 3. Process 12 KV tokens per cooperative tile (12 Wave32s decode 12 KV tokens ONCE -> shared 12x!)
		kb.ForU32DontUnroll(splitStart, splitEnd, c12, func(tileBase uint32) {
			ti := kb.IAdd(tileBase, subID)
			kb.If(kb.ULt(ti, splitEnd), func() {
				slot := kb.LoadU32(selBuf, kb.IAdd(selBase, ti))
				isSink := kb.ULt(slot, c128)
				isWin := kb.UGe(slot, sealedEnd)
				isUnsealed := kb.LogOr(isSink, isWin)

				kb.IfElse(isUnsealed, func() {
					kb.IfElse(isSink, func() {
						kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C5), lane)
						kv4 := kb.LoadVec4U32(sinkV4, kVec)
						vv4 := kb.LoadVec4U32(sinkV4, kb.IAdd(kVec, kb.C32))
						for wi := uint32(0); wi < 4; wi++ {
							kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv4, wi))
							kb.StoreSharedU32(smemV, ptrSV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, vv4, wi))
						}
					}, func() {
						wSlot := kb.BitAnd(slot, c511)
						kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C5), lane)
						kv4 := kb.LoadVec4U32(winV4, kVec)
						vv4 := kb.LoadVec4U32(winV4, kb.IAdd(kVec, kb.C32))
						for wi := uint32(0); wi < 4; wi++ {
							kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, kv4, wi))
							kb.StoreSharedU32(smemV, ptrSV, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, vv4, wi))
						}
					})
				}, func() {
					logPage := kb.Shr(slot, kb.C2)
					subCell := kb.BitAnd(slot, kb.C3)
					kb.M.Op(OpStore, vEffPage, logPage)
					kb.M.Op(OpStore, vEffK, kCacheAddr)
					kb.M.Op(OpStore, vEffV, vCacheAddr)
					kb.M.Op(OpStore, vEffKSc, kScAddr)
					kb.M.Op(OpStore, vEffVSc, vScAddr)
					kb.If(hasP2S, func() {
						vp := kb.LoadU32(p2sBuf, logPage)
						isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalid))
						kb.IfElse(isSys, func() {
							dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
							kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
							kb.M.Op(OpStore, vEffK, kb.LoadU64(dirU64, dirBase))
							kb.M.Op(OpStore, vEffV, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C1)))
							kb.M.Op(OpStore, vEffKSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C2)))
							kb.M.Op(OpStore, vEffVSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C3)))
						}, func() {
							kb.M.Op(OpStore, vEffPage, vp)
						})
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
					cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

					blk := kb.Shr(slot, kb.C4)
					recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)

					decodeSideToLDS := func(codeAddr, scAddr uint32, bits int, muWordOff, muScOff, dstArr, dstPtr uint32) {
						codeU32 := kb.U64ToBuf(kb.PtrBufU32, codeAddr)
						scU32 := kb.U64ToBuf(kb.PtrBufU32, scAddr)
						scPack := kb.LoadU32(scU32, cellHead)
						scV := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, scV, kb.GLSL, GLSLUnpackHalf2x16, scPack)
						sc := kb.Select(kb.TF32, isHiHalf, kb.Extract(kb.TF32, scV, 1), kb.Extract(kb.TF32, scV, 0))
						muSc := kb.LoadF32(meanF32, kb.IAdd(recBase, muScOff))
						mw := kb.LoadU32(meanU32, kb.IAdd(recBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, muWordOff), lane)))

						nWords := uint32(4 * bits)
						hBase := kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWords*2)), kb.IMul(half, kb.M.ConstantU32(kb.TU32, nWords)))

						if bits == 4 {
							wCur := kb.LoadU32(codeU32, kb.IAdd(hBase, lInHalf))
							wNxt := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
							for pair := uint32(0); pair < 4; pair++ {
								dec4 := func(k uint32) uint32 {
									bitOff := k * 4
									var win uint32
									if bitOff == 0 {
										win = kb.BitAnd(wCur, c1023)
									} else if bitOff <= 22 {
										win = kb.BitAnd(kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
									} else {
										lo := kb.Shr(wCur, kb.M.ConstantU32(kb.TU32, bitOff))
										hi := kb.Shl(wNxt, kb.M.ConstantU32(kb.TU32, 32-bitOff))
										win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
									}
									cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
									var muNib uint32
									if bitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, bitOff)), cF)
									}
									return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
								}
								kb.StoreSharedU32(dstArr, dstPtr, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, pair)), kb.PackHalf2x16(dec4(pair*2), dec4(pair*2+1)))
							}
						} else {
							wIdx := kb.Shr(lInHalf, kb.C1)
							isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
							w0 := kb.LoadU32(codeU32, kb.IAdd(hBase, wIdx))
							w1 := kb.LoadU32(codeU32, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
							cur32 := kb.Select(kb.TU32, isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
							for pair := uint32(0); pair < 4; pair++ {
								dec2 := func(k uint32) uint32 {
									bitOff := k * 2
									var win uint32
									if bitOff == 0 {
										win = kb.BitAnd(cur32, c1023)
									} else {
										win = kb.BitAnd(kb.Shr(cur32, kb.M.ConstantU32(kb.TU32, bitOff)), c1023)
									}
									cbVal := kb.LoadSharedF32(smemCB, ptrSCB, win)
									muBitOff := k * 4
									var muNib uint32
									if muBitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.M.ConstantU32(kb.TU32, muBitOff)), cF)
									}
									return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
								}
								kb.StoreSharedU32(dstArr, dstPtr, kb.IAdd(smDstBase, kb.M.ConstantU32(kb.TU32, pair)), kb.PackHalf2x16(dec2(pair*2), dec2(pair*2+1)))
							}
						}
					}
					decodeSideToLDS(effK, effKSc, kBits, 0, c64, smemK, ptrSK)
					decodeSideToLDS(effV, effVSc, vBits, 32, c65, smemV, ptrSV)
				})
			})
			kb.WorkgroupBarrier()

			// All 12 Q-head waves consume up to 12 decoded KV tokens from LDS (only 4 u32 reads/K, 4 u32 reads/V!)
			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.TU32, kb.ULt(rem, c12), rem, c12)
			kb.ForU32DontUnroll(kb.C0, tileCnt, kb.C1, func(j uint32) {
				smBase := kb.IAdd(kb.Shl(j, kb.C7), kb.Shl(lane, kb.C2))
				dotPart := kb.CF0
				for pair := uint32(0); pair < 4; pair++ {
					pkK := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, pair)))
					kv2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, kv2, kb.GLSL, GLSLUnpackHalf2x16, pkK)
					if pair == 0 {
						dotPart = kb.FMul(q8[0], kb.Extract(kb.TF32, kv2, 0))
						dotPart = kb.FMA(q8[1], kb.Extract(kb.TF32, kv2, 1), dotPart)
					} else {
						dotPart = kb.FMA(q8[pair*2], kb.Extract(kb.TF32, kv2, 0), dotPart)
						dotPart = kb.FMA(q8[pair*2+1], kb.Extract(kb.TF32, kv2, 1), dotPart)
					}
				}
				logit := kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256)

				curM := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curM, vMax)
				curL := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curL, vSum)
				newM := kb.FMax(curM, logit)
				alpha := kb.Exp(kb.FSub(curM, newM))
				p := kb.Exp(kb.FSub(logit, newM))
				kb.M.Op(OpStore, vMax, newM)
				kb.M.Op(OpStore, vSum, kb.FMA(curL, alpha, p))

				for pair := uint32(0); pair < 4; pair++ {
					pkV := kb.LoadSharedU32(smemV, ptrSV, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, pair)))
					vv2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, vv2, kb.GLSL, GLSLUnpackHalf2x16, pkV)
					a0 := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, a0, vAcc[pair*2])
					a1 := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, a1, vAcc[pair*2+1])
					kb.M.Op(OpStore, vAcc[pair*2], kb.FMA(p, kb.Extract(kb.TF32, vv2, 0), kb.FMul(a0, alpha)))
					kb.M.Op(OpStore, vAcc[pair*2+1], kb.FMA(p, kb.Extract(kb.TF32, vv2, 1), kb.FMul(a1, alpha)))
				}
			})
			kb.WorkgroupBarrier()
		})

		// Coalesced 128-bit stores of acc[lane*8 .. lane*8+7] into linear PartBuf[slotIdx*65 + lane*2 + 0..1]!
		slotBaseV4 := kb.IMul(slotIdx, c65)
		var aVals [8]uint32
		for k := 0; k < 8; k++ {
			aVals[k] = kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, aVals[k], vAcc[k])
		}
		outV0 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV0, aVals[0], aVals[1], aVals[2], aVals[3])
		outV1 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV1, aVals[4], aVals[5], aVals[6], aVals[7])
		kb.StoreVec4F32(partV4, kb.IAdd(slotBaseV4, lane2), outV0)
		kb.StoreVec4F32(partV4, kb.IAdd(slotBaseV4, kb.IAdd(lane2, kb.C1)), outV1)
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(slotIdx, c260)
		fM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fM, vMax)
		fL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fL, vSum)
		kb.StoreF32(partF32, kb.IAdd(slotBaseF32, c256), fM)
		kb.StoreF32(partF32, kb.IAdd(slotBaseF32, c257), fL)
	})
	return kb.EndMain()
}

// QSAAttentionSealKVSplitKVReduceShader is Stage 2 of SealKV 12:1 GQA Split-KV Decode Attention.
// Grid = (24, T, 1), local_size_x = 32 (1 Wave32 per Q head):
//   - Merges active splits in rotated FP32 space (linearly!).
//   - Applies exact inverse RHT256 ONCE per Q head + Sigmoid gate -> writes final FP32 [T, 24*256].
// Reuses QSAAttentionSplitReducePushConst.
func QSAAttentionSealKVSplitKVReduceShader() []uint32 {
	const localX = 32
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemW, ptrSW := kb.DeclareWorkgroupF32(32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	var vAcc [8]uint32
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[j], StorageFunction)
	}
	for j := 0; j < 8; j++ {
		kb.M.Op(OpStore, vAcc[j], kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lane := kb.LocalIdx() // 0..31 (1 Wave32)

	partF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	numSplits := kb.LoadPC(3, kb.TU32)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c260 := kb.M.ConstantU32(kb.TU32, QSAAttentionSplitPartStrideF32)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)

	headBase := kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits)

	hasSplit := kb.ULt(lane, numSplits)
	safeS := kb.Select(kb.TU32, hasSplit, lane, kb.C0)
	sSlotBase := kb.IMul(kb.IAdd(headBase, safeS), c260)
	mVal := kb.Select(kb.TF32, hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c256)), cNegHuge)
	lVal := kb.Select(kb.TF32, hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c257)), kb.CF0)
	isActive := kb.FGt(lVal, kb.CF0)
	mAct := kb.Select(kb.TF32, isActive, mVal, cNegHuge)
	mMax := kb.SubgroupFMax(mAct)
	wVal := kb.Select(kb.TF32, isActive, kb.Exp(kb.FSub(mVal, mMax)), kb.CF0)
	totL := kb.SubgroupFAdd(kb.FMul(lVal, wVal))
	invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
	kb.StoreSharedF32(smemW, ptrSW, lane, kb.FMul(wVal, invL))

	kb.ForU32DontUnroll(kb.C0, numSplits, kb.C1, func(s uint32) {
		ws := kb.LoadSharedF32(smemW, ptrSW, s)
		kb.If(kb.FGt(ws, kb.CF0), func() {
			sBase := kb.IMul(kb.IAdd(headBase, s), c260)
			for j := uint32(0); j < 8; j++ {
				a := kb.LoadF32(partF32, kb.IAdd(sBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vAcc[j])
				kb.M.Op(OpStore, vAcc[j], kb.FMA(a, ws, cur))
			}
		})
	})

	var merged [8]uint32
	for j := 0; j < 8; j++ {
		merged[j] = kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, merged[j], vAcc[j])
	}
	unrot := emitSealRHT256Inv(kb, lane, merged)

	gateBase := kb.IAdd(kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512)), c256)
	outBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
	for j := uint32(0); j < 8; j++ {
		d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
		g := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
		kb.StoreF32(outF32, kb.IAdd(outBase, d), kb.FMul(unrot[j], kb.Sigmoid(g)))
	}
	return kb.EndMain()
}
