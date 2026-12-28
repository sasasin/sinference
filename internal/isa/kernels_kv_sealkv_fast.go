package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealKVViterbiEncodeV2WavesPerWG returns the number of jobs packed per workgroup for
// SealKVViterbiEncodeV2Spec(bits): 1 job/WG for both 4-bit (2 cooperative Wave32s = 64 threads)
// and 2-bit (4 cooperative Wave32s = 128 threads).
func SealKVViterbiEncodeV2WavesPerWG(bits int) uint32 {
	return 1
}

// SealKVViterbiEncodeV2Spec implements bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding
// using cooperative multi-wave workgroups:
//   - 4-bit (S=64, P=16): 2 cooperative Wave32s/job (64 threads, 1 state/lane)
//   - 2-bit (S=256, P=4): 4 cooperative Wave32s/job (128 threads, 2 states/lane)
// Grid = (numTokens*4, 1, 1), local_size_x = 64 (4-bit) or 128 (2-bit).
func SealKVViterbiEncodeV2Spec(bits int) rdna4.KernelSpec {
	return BuildSealKVViterbiEncodeV2MWRawSpec(bits)
}

// SealKVViterbiEncodeV3FastSpec accelerates SealKVViterbiEncodeV2Spec using VOPD dual-issue
// + packed v_min_u32 argmin on cooperative multi-wave workgroups (0 bit diff vs V2/1W).
func SealKVViterbiEncodeV3FastSpec(bits int) rdna4.KernelSpec {
	return BuildSealKVViterbiEncodeV3FastMWRawSpec(bits)
}

func sealKVViterbiEncodeV2(bits int, fastMode bool) rdna4.KernelSpec {
	P := 1 << bits
	S := 1024 / P
	nWaves := 4
	if bits == 4 {
		nWaves = 2
	}
	localX := uint32(32 * nWaves)
	statesPerLane := S / int(localX)
	stepsPerWord := 32 / bits
	wordsPerState := 128 / stepsPerWord
	histWords := uint32(wordsPerState * S)
	lastHistWordOff := uint32((wordsPerState - 1) * S)
	prevStride := uint32(S / P)
	nWordsHalf := uint32(4 * bits)

	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	name := fmt.Sprintf("sealkv_viterbi_v2_%db", bits)
	if fastMode {
		name = fmt.Sprintf("sealkv_viterbi_v3fast_%db", bits)
	}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	smemHist := kb.DeclareSharedU32(histWords)
	smemCost := kb.DeclareSharedF32(uint32(2 * S))
	wgSync := func() {
		if nWaves == 1 {
			kb.SubgroupBarrier()
		} else {
			kb.WorkgroupBarrier()
		}
	}

	vHAcc := make([]ir.LocalVar, statesPerLane)
	for k := 0; k < statesPerLane; k++ {
		vHAcc[k] = kb.DeclareLocal(ir.TU32, kb.C0)
	}
	vMinC := kb.DeclareLocal(ir.TF32, kb.CF0)
	vMinS := kb.DeclareLocal(ir.TU32, kb.C0)
	vCurS := kb.DeclareLocal(ir.TU32, kb.C0)
	vSelSt := kb.DeclareLocal(ir.TU32, kb.C0)
	vPackWord := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffCode := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffSc := kb.DeclareLocal(ir.TU64, kb.U64(0))

	resNormV4 := kb.ArgU64(0)
	resScU32 := kb.ArgU64(1)
	cbF32 := kb.ArgU64(2)
	cacheCodeAddr := kb.ArgU64(3)
	cacheScAddr := kb.ArgU64(4)
	p2sAddr := kb.ArgU64(5)
	sysDirAddr := kb.ArgU64(6)
	startTok := kb.ArgU32(7)
	side := kb.ArgU32(8)
	totalJobsPC := kb.ArgU32(9)
	gridStridePC := kb.ArgU32(10)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	cBits := kb.U32(uint32(bits))
	cPMask := kb.U32(uint32(P - 1))
	cS := kb.U32(uint32(S))
	cSShift := kb.U32(6)
	if S == 256 {
		cSShift = kb.C8
	}
	cSNWaves := kb.U32(uint32(S + nWaves))
	c31 := kb.U32(31)
	c127 := kb.U32(127)
	c128 := kb.U32(128)
	const pass0Q = uint32(32)
	const halfQ = pass0Q / 2
	cPass0Q := kb.U32(pass0Q)
	cHalfQ := kb.U32(halfQ)
	cHalfQm1 := kb.U32(halfQ - 1)
	cPass0TB := kb.U32(halfQ * 4)
	cPass0End := kb.U32(pass0Q*4 - 1)
	cNotPMask := kb.U32(^uint32(P - 1))
	cPackBase := kb.U32(lastHistWordOff)
	cNWordsHalf := kb.U32(nWordsHalf)
	cfInf := kb.F32(1e30)

	var stepDivShift, stepModMask, stepBitMul ir.Val
	if bits == 4 {
		stepDivShift = kb.C3
		stepModMask = kb.C7
		stepBitMul = kb.C2
	} else {
		stepDivShift = kb.C4
		stepModMask = kb.U32(15)
		stepBitMul = kb.C1
	}

	myState := make([]ir.Val, statesPerLane)
	prevBase := make([]ir.Val, statesPerLane)
	for k := 0; k < statesPerLane; k++ {
		if k == 0 {
			myState[k] = lid
		} else {
			myState[k] = kb.IAdd(lid, kb.U32(uint32(k)*localX))
		}
		prevBase[k] = kb.Shr(myState[k], cBits)
	}
	cbReg := make([][]ir.Val, P)
	for p := 0; p < P; p++ {
		cbReg[p] = make([]ir.Val, statesPerLane)
		for k := 0; k < statesPerLane; k++ {
			cbReg[p][k] = kb.LoadF32(cbF32, kb.IAdd(kb.U32(uint32(p*S)), myState[k]))
		}
	}

	hasPers := kb.UGt(totalJobsPC, kb.C0)
	loopEnd := kb.Select(hasPers, totalJobsPC, kb.IAdd(wg, kb.C1))
	loopStep := kb.Select(hasPers, gridStridePC, kb.C1)

	kb.ForU32(wg, loopEnd, loopStep, func(job ir.Val) {
		half := kb.BitAnd(job, kb.C1)
		kvh := kb.BitAnd(kb.Shr(job, kb.C1), kb.C1)
		tokLocal := kb.Shr(job, kb.C2)
		pos := kb.IAdd(startTok, tokLocal)
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), side)
		srcV4Base := kb.IAdd(kb.Shl(rowIdx, kb.C6), kb.Shl(half, kb.C5))

		for pass := 0; pass < 2; pass++ {
			if pass == 0 {
				for k := 0; k < statesPerLane; k++ {
					kb.StoreShared(smemCost, myState[k], kb.CF0)
					kb.StoreLocal(vHAcc[k], kb.C0)
				}
			} else {
				selSt := kb.F32ToU32Bits(kb.LoadShared(smemCost, cS))
				kb.StoreLocal(vSelSt, selSt)
				for k := 0; k < statesPerLane; k++ {
					initC := kb.Select(kb.IEq(myState[k], selSt), kb.CF0, cfInf)
					kb.StoreShared(smemCost, myState[k], initC)
					kb.StoreLocal(vHAcc[k], kb.C0)
				}
			}
			wgSync()

			qLimit := kb.C32
			if pass == 0 {
				qLimit = cPass0Q
			}
			kb.ForU32(kb.C0, qLimit, kb.C1, func(q ir.Val) {
				var v4Off ir.Val
				if pass == 0 {
					v4Off = kb.BitAnd(kb.ISub(cHalfQm1, q), c31)
				} else {
					v4Off = kb.ISub(c31, q)
				}
				xV4 := kb.LoadVec4F32(resNormV4, kb.IAdd(srcV4Base, v4Off))

				w4 := make([]ir.Val, statesPerLane)
				for sub := uint32(0); sub < 4; sub++ {
					x := kb.Extract(xV4, 3-sub)
					rdIsHi := (sub & 1) == 1
					for k := 0; k < statesPerLane; k++ {
						rd0 := prevBase[k]
						if rdIsHi {
							rd0 = kb.IAdd(cS, prevBase[k])
						}
						prevCs := make([]ir.Val, P)
						prevCs[0] = kb.LoadShared(smemCost, rd0)
						for p := 1; p < P; p++ {
							prevCs[p] = kb.LoadShared(smemCost, kb.IAdd(rd0, kb.U32(uint32(p)*prevStride)))
						}
						d0 := kb.FSub(x, cbReg[0][k])
						var bestC, bestP ir.Val
						if fastMode {
							bestPack := kb.BitAnd(kb.F32ToU32Bits(kb.FMA(d0, d0, prevCs[0])), cNotPMask)
							for p := 1; p < P; p++ {
								dp := kb.FSub(x, cbReg[p][k])
								candBits := kb.F32ToU32Bits(kb.FMA(dp, dp, prevCs[p]))
								packP := kb.BitOr(kb.BitAnd(candBits, cNotPMask), kb.U32(uint32(p)))
								bestPack = kb.UMin(bestPack, packP)
							}
							bestC = kb.U32BitsToF32(kb.BitAnd(bestPack, cNotPMask))
							bestP = kb.BitAnd(bestPack, cPMask)
						} else {
							cands := make([]ir.Val, P)
							ps := make([]ir.Val, P)
							cands[0] = kb.FMA(d0, d0, prevCs[0])
							ps[0] = kb.C0
							for p := 1; p < P; p++ {
								dp := kb.FSub(x, cbReg[p][k])
								cands[p] = kb.FMA(dp, dp, prevCs[p])
								ps[p] = kb.U32(uint32(p))
							}
							for step := P; step > 1; step >>= 1 {
								halfS := step >> 1
								for i := 0; i < halfS; i++ {
									lt := kb.FLt(cands[2*i+1], cands[2*i])
									cands[i] = kb.Select(lt, cands[2*i+1], cands[2*i])
									ps[i] = kb.Select(lt, ps[2*i+1], ps[2*i])
								}
							}
							bestC = cands[0]
							bestP = ps[0]
						}
						wrIdx := myState[k]
						if !rdIsHi {
							wrIdx = kb.IAdd(cS, myState[k])
						}
						kb.StoreShared(smemCost, wrIdx, bestC)

						if sub == 0 {
							w4[k] = bestP
						} else {
							w4[k] = kb.BitOr(w4[k], kb.Shl(bestP, kb.U32(sub*uint32(bits))))
						}
					}
					wgSync()
				}

				if bits == 4 {
					isLo := kb.IEq(kb.BitAnd(q, kb.C1), kb.C0)
					doFlush := kb.LogNot(isLo)
					if pass == 0 {
						doFlush = kb.LogAnd(doFlush, kb.UGe(q, cHalfQ))
					}
					kb.IfElse(isLo, func() {
						for k := 0; k < statesPerLane; k++ {
							kb.StoreLocal(vHAcc[k], w4[k])
						}
					}, func() {
						kb.If(doFlush, func() {
							tWordBase := kb.Shl(kb.Shr(q, kb.C1), cSShift)
							for k := 0; k < statesPerLane; k++ {
								lo := kb.LoadLocal(vHAcc[k])
								full := kb.BitOr(lo, kb.Shl(w4[k], kb.C16))
								kb.StoreShared(smemHist, kb.IAdd(tWordBase, myState[k]), full)
							}
						})
					})
				} else {
					qMod := kb.BitAnd(q, kb.C3)
					qShift := kb.Shl(qMod, kb.C3)
					isReset := kb.IEq(qMod, kb.C0)
					doFlush := kb.IEq(qMod, kb.C3)
					if pass == 0 {
						doFlush = kb.LogAnd(doFlush, kb.UGe(q, cHalfQ))
					}
					newHs := make([]ir.Val, statesPerLane)
					for k := 0; k < statesPerLane; k++ {
						prevH := kb.LoadLocal(vHAcc[k])
						baseH := kb.Select(isReset, kb.C0, prevH)
						newHs[k] = kb.BitOr(baseH, kb.Shl(w4[k], qShift))
						kb.StoreLocal(vHAcc[k], newHs[k])
					}
					kb.If(doFlush, func() {
						tWordBase := kb.Shl(kb.Shr(q, kb.C2), cSShift)
						for k := 0; k < statesPerLane; k++ {
							kb.StoreShared(smemHist, kb.IAdd(tWordBase, myState[k]), newHs[k])
						}
					})
				}
			})

			if pass == 0 {
				c0 := kb.LoadShared(smemCost, myState[0])
				kb.StoreLocal(vMinC, c0)
				kb.StoreLocal(vMinS, myState[0])
				for k := 1; k < statesPerLane; k++ {
					ck := kb.LoadShared(smemCost, myState[k])
					mc := kb.LoadLocal(vMinC)
					ms := kb.LoadLocal(vMinS)
					take := kb.FLt(ck, mc)
					kb.StoreLocal(vMinC, kb.Select(take, ck, mc))
					kb.StoreLocal(vMinS, kb.Select(take, myState[k], ms))
				}
				for _, sh := range []uint32{16, 8, 4, 2, 1} {
					cSh := kb.U32(sh)
					mc := kb.LoadLocal(vMinC)
					ms := kb.LoadLocal(vMinS)
					oc := kb.SubgroupShuffleXor(mc, cSh)
					os := kb.SubgroupShuffleXor(ms, cSh)
					take := kb.LogOr(kb.FLt(oc, mc), kb.LogAnd(kb.FEq(oc, mc), kb.ULt(os, ms)))
					kb.StoreLocal(vMinC, kb.Select(take, oc, mc))
					kb.StoreLocal(vMinS, kb.Select(take, os, ms))
				}
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemCost, kb.IAdd(cS, subID), kb.LoadLocal(vMinC))
					kb.StoreShared(smemCost, kb.IAdd(cSNWaves, subID), kb.U32BitsToF32(kb.LoadLocal(vMinS)))
				})
				wgSync()
				kb.If(kb.IEq(lid, kb.C0), func() {
					bestC := kb.LoadShared(smemCost, cS)
					bestS := kb.F32ToU32Bits(kb.LoadShared(smemCost, cSNWaves))
					for w := uint32(1); w < uint32(nWaves); w++ {
						oc := kb.LoadShared(smemCost, kb.U32(uint32(S)+w))
						os := kb.F32ToU32Bits(kb.LoadShared(smemCost, kb.U32(uint32(S+nWaves)+w)))
						take := kb.LogOr(kb.FLt(oc, bestC), kb.LogAnd(kb.FEq(oc, bestC), kb.ULt(os, bestS)))
						bestC = kb.Select(take, oc, bestC)
						bestS = kb.Select(take, os, bestS)
					}
					kb.StoreLocal(vCurS, bestS)
					kb.ForU32(kb.C0, cPass0TB, kb.C1, func(step ir.Val) {
						tIdx := kb.ISub(cPass0End, step)
						s := kb.LoadLocal(vCurS)
						hWord := kb.LoadShared(smemHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, stepDivShift), cSShift), s))
						hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, stepModMask), stepBitMul)), cPMask)
						nextS := kb.Shr(kb.IAdd(kb.Shl(hp, cSShift), s), cBits)
						kb.StoreLocal(vCurS, nextS)
					})
					kb.StoreShared(smemCost, cS, kb.U32BitsToF32(kb.LoadLocal(vCurS)))
				})
				wgSync()
			} else {
				wgSync()
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreLocal(vCurS, kb.LoadLocal(vSelSt))
					kb.StoreLocal(vPackWord, kb.C0)
					kb.ForU32(kb.C0, c128, kb.C1, func(dIdx ir.Val) {
						tIdx := kb.ISub(c127, dIdx)
						s := kb.LoadLocal(vCurS)
						hWord := kb.LoadShared(smemHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, stepDivShift), cSShift), s))
						hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, stepModMask), stepBitMul)), cPMask)
						nextS := kb.Shr(kb.IAdd(kb.Shl(hp, cSShift), s), cBits)
						kb.StoreLocal(vCurS, nextS)

						sym := kb.BitAnd(s, cPMask)
						subIdx := kb.BitAnd(dIdx, stepModMask)
						pBase := kb.Select(kb.IEq(subIdx, kb.C0), kb.C0, kb.LoadLocal(vPackWord))
						pNew := kb.BitOr(pBase, kb.Shl(sym, kb.Shl(subIdx, stepBitMul)))
						kb.StoreLocal(vPackWord, pNew)
						kb.If(kb.IEq(subIdx, stepModMask), func() {
							kb.StoreShared(smemHist, kb.IAdd(cPackBase, kb.Shr(dIdx, stepDivShift)), pNew)
						})
					})
				})
				kb.WorkgroupBarrier()
			}
		}

		kb.If(kb.ULt(lid, cNWordsHalf), func() {
			logPage := kb.Shr(pos, kb.C2)
			subCell := kb.BitAnd(pos, kb.C3)
			cInvalid := kb.U32(0xFFFFFFFF)
			cU64Zero := kb.U64(0)
			cSegShift := kb.U32(KVSysSegShift)
			cSegMask := kb.U32(KVSysSegMask)

			vp := kb.LoadU32(p2sAddr, logPage)
			kb.StoreLocal(vEffPage, vp)
			kb.StoreLocal(vEffCode, cacheCodeAddr)
			kb.StoreLocal(vEffSc, cacheScAddr)
			kb.If(kb.LogAnd(kb.IEq(vp, cInvalid), kb.INeU64(sysDirAddr, cU64Zero)), func() {
				dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
				kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
				kb.StoreLocal(vEffCode, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, side)))
				kb.StoreLocal(vEffSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.IAdd(kb.C2, side))))
			})
			effPage := kb.LoadLocal(vEffPage)
			effCode := kb.LoadLocal(vEffCode)
			effSc := kb.LoadLocal(vEffSc)

			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)
			wordVal := kb.LoadShared(smemHist, kb.IAdd(cPackBase, lid))
			dstOff := kb.IAdd(kb.IAdd(kb.IMul(cellHead, kb.U32(nWordsHalf*2)), kb.IMul(half, cNWordsHalf)), lid)
			kb.StoreU32(effCode, dstOff, wordVal)

			kb.If(kb.LogAnd(kb.IEq(half, kb.C0), kb.IEq(lid, kb.C0)), func() {
				kb.StoreU32(effSc, cellHead, kb.LoadU32(resScU32, rowIdx))
			})
		})
		kb.If(hasPers, func() {
			wgSync()
		})
	})
	return kb.Build()
}

// SealKVAttnV5PushConst (128 bytes) for QSAPrefillAttnSealKV_V5Spec.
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

// QSAPrefillAttnSealKV_V5Spec is a 12:1 GQA-grouped FP16-WMMA Prefill Attention kernel
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS).
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnSealKV_V5Spec(kBits, vBits int) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKB(fmt.Sprintf("qsa_prefill_attn_sealkv_v5_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	c16 := kb.C16
	c18 := kb.U32(18)
	c132 := kb.U32(132)

	smemCB := kb.DeclareSharedF32(1024)
	smemKV := kb.DeclareSharedU32(32 * 132)
	smemPart := kb.DeclareSharedF32(4 * 12 * 32)
	smemP := kb.DeclareSharedU32(16 * 18)
	smemSc := kb.DeclareSharedF32(64)

	vSlot := kb.DeclareLocal(ir.TU32, kb.C0)
	vCh := kb.DeclareLocal(ir.TU32, kb.C0)
	vSysInfo := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffBuf0 := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffBuf1 := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vStageK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vStageV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vP2Stage := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysDir := kb.DeclareLocal(ir.TU64, kb.U64(0))

	var vQTmp [8]ir.LocalVar
	for j := 0; j < 8; j++ {
		vQTmp[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	var vAcc [2][8]ir.LocalVar
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			vAcc[tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qFullF32 := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selBuf := kb.ArgU64(5)
	widthsBuf := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)
	outScBuf := kb.ArgU64(8)
	p2sAddr := kb.ArgU64(9)
	sysOrDescAddr := kb.ArgU64(10)
	sinkAddr := kb.ArgU64(11)
	winAddr := kb.ArgU64(12)
	meanAddr := kb.ArgU64(13)
	cbF32 := kb.ArgU64(14)
	strideFlags := kb.ArgU32(15)
	sealedEnd := kb.ArgU32(16)

	selStride := kb.BitAnd(strideFlags, kb.U32(0xFFFF))
	padMode := kb.BitAnd(kb.Shr(strideFlags, c16), kb.U32(0xF))
	isCompactStage := kb.INe(kb.BitAnd(strideFlags, kb.U32(1<<20)), kb.C0)
	outIsF16 := kb.IEq(padMode, kb.C1)
	outIsS8 := kb.IEq(padMode, kb.C2)

	cU64Zero := kb.U64(0)
	cInvalid := kb.U32(0xFFFFFFFF)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysOrDescAddr, cU64Zero)

	kb.StoreLocal(vSysDir, sysOrDescAddr)
	kb.If(kb.LogAnd(isCompactStage, hasSys), func() {
		kb.StoreLocal(vStageK, kb.LoadU64(sysOrDescAddr, kb.C0))
		kb.StoreLocal(vStageV, kb.LoadU64(sysOrDescAddr, kb.C1))
		kb.StoreLocal(vP2Stage, kb.LoadU64(sysOrDescAddr, kb.C2))
		kb.StoreLocal(vSysDir, kb.LoadU64(sysOrDescAddr, kb.C3))
	})
	stageK := kb.LoadLocal(vStageK)
	stageV := kb.LoadLocal(vStageV)
	p2StageAddr := kb.LoadLocal(vP2Stage)
	sysDirAddr := kb.LoadLocal(vSysDir)
	hasSysDir := kb.INeU64(sysDirAddr, cU64Zero)

	c12 := kb.U32(12)
	c15 := kb.U32(15)
	c17 := kb.U32(17)
	c32 := kb.C32
	c68 := kb.U32(SealKVMeanU32PerH)
	c72 := kb.U32(72)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c384 := kb.U32(384)
	c511 := kb.U32(511)
	c512 := kb.U32(512)
	c1023 := kb.U32(1023)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cF := kb.U32(0xF)
	cFF := kb.U32(0xFF)
	cf8 := kb.F32(8.0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cfTiny := kb.F32(1e-30)
	cfScaleLog2 := kb.F32(float32(math.Log2E / math.Sqrt(256.0)))
	cfNegInf := kb.F32(-3.4028234e38)

	// 1. Load 1,024-entry L=10 CPTC codebook into LDS + init softmax state & zero-pad Q/P rows 12..15
	for i := uint32(0); i < 4; i++ {
		idx := kb.IAdd(lid, kb.U32(i*256))
		kb.StoreShared(smemCB, idx, kb.LoadF32(cbF32, idx))
	}
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreShared(smemSc, lid, cfNegInf)
		kb.StoreShared(smemSc, kb.IAdd(c16, lid), kb.CF0)
		kb.StoreShared(smemSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c72), func() {
		kb.StoreShared(smemP, kb.IAdd(kb.U32(12*18), lid), kb.C0)
	})
	qPadRow0 := kb.IAdd(c12, kb.Shr(lid, kb.C7))
	qPadCol := kb.BitAnd(lid, kb.U32(127))
	kb.StoreShared(smemKV, kb.IAdd(kb.IMul(qPadRow0, c132), qPadCol), kb.C0)
	kb.StoreShared(smemKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), c132), qPadCol), kb.C0)

	// 2. Load 12 Q heads, apply forward RHT256 (or skip if pre-rotated), pack FP16x2 into smemKV
	qPreRot := kb.INe(kb.BitAnd(strideFlags, kb.U32(1<<21)), kb.C0)
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1)
	kb.If(kb.ULt(subID, kb.C6), func() {
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qv [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				qv[j] = kb.LoadF32(qFullF32, kb.IAdd(qHeadBase, kb.IAdd(lane, kb.U32(j*32))))
				kb.StoreLocal(vQTmp[j], qv[j])
			}
			kb.If(kb.LogNot(qPreRot), func() {
				qRot := emitSealRHT256Fwd(kb, lane, qv)
				for j := uint32(0); j < 8; j++ {
					kb.StoreLocal(vQTmp[j], qRot[j])
				}
			})
			rowBase := kb.IMul(hLocal, c132)
			for j := uint32(0); j < 8; j++ {
				val := kb.LoadLocal(vQTmp[j])
				partner := kb.SubgroupShuffleXor(val, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(smemKV, kb.IAdd(rowBase, kb.IAdd(kb.U32(j*16), halfLane)), kb.PackHalf2x16(val, partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	// 3. Each wave loads its 4 persistent 16x16 FP16 Q MatrixA fragments
	subN := kb.Shr(subID, kb.C2)
	subK := kb.BitAnd(subID, kb.C3)
	subKU32Off := kb.Shl(subK, kb.C5)
	var mQ [4]ir.Val
	for ks := uint32(0); ks < 4; ks++ {
		mQ[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemKV, kb.IAdd(subKU32Off, kb.U32(ks*8)), c132, ir.WMMARowMajor)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	tokJ := kb.Shr(lid, kb.C3)
	c := kb.BitAnd(lid, kb.C7)
	cHalf := kb.Shr(c, kb.C2)
	cInHalf := kb.BitAnd(c, kb.C3)
	isTokLeader := kb.IEq(c, kb.C0)
	laneGrpBase := kb.BitAnd(lane, kb.U32(0xFFFFFFF8))
	smDstBase := kb.IAdd(kb.IMul(tokJ, c132), kb.Shl(c, kb.C4))
	isHiHalf := kb.INe(cHalf, kb.C0)

	resolveTokLeader := func(siSafe ir.Val) (ir.Val, ir.Val, ir.Val) {
		kb.If(isTokLeader, func() {
			sl := kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafe))
			kb.StoreLocal(vSlot, sl)
			logPage := kb.Shr(sl, kb.C2)
			kb.StoreLocal(vEffPage, logPage)
			kb.StoreLocal(vSysInfo, kb.C0)
			kb.If(isCompactStage, func() {
				stSlot := kb.LoadU32(p2StageAddr, logPage)
				kb.If(kb.INe(stSlot, cInvalid), func() {
					kb.StoreLocal(vEffPage, stSlot)
					kb.StoreLocal(vSysInfo, kb.C1)
				})
			})
			siNow := kb.LoadLocal(vSysInfo)
			kb.If(kb.LogAnd(kb.IEq(siNow, kb.C0), kb.LogAnd(hasP2S, kb.LogAnd(kb.UGe(sl, c128), kb.ULt(sl, sealedEnd)))), func() {
				vp := kb.LoadU32(p2sAddr, logPage)
				isSys := kb.LogAnd(hasSysDir, kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.StoreLocal(vSysInfo, kb.BitOr(kb.Shl(kb.Shr(logPage, cSegShift), kb.C2), kb.C2))
				}, func() {
					kb.StoreLocal(vEffPage, vp)
				})
			})
			ep := kb.LoadLocal(vEffPage)
			ch := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), kvh), kb.C2), kb.BitAnd(sl, kb.C3))
			kb.StoreLocal(vCh, ch)
		})
		return kb.SubgroupShuffle(kb.LoadLocal(vSlot), laneGrpBase),
			kb.SubgroupShuffle(kb.LoadLocal(vCh), laneGrpBase),
			kb.SubgroupShuffle(kb.LoadLocal(vSysInfo), laneGrpBase)
	}

	emitDecodeSideToLDS := func(jValid, slot, cellHead, sysInfo ir.Val, side int, bits int) {
		kb.IfElse(jValid, func() {
			isStageHit := kb.IEq(sysInfo, kb.C1)
			isSink := kb.ULt(slot, c128)
			isWin := kb.UGe(slot, sealedEnd)
			isFastFP16 := kb.LogOr(isStageHit, kb.LogOr(isSink, isWin))
			cSide := kb.U32(uint32(side))
			kb.IfElse(isFastFP16, func() {
				stAddr := stageK
				if side == 1 {
					stAddr = stageV
				}
				uSlot := kb.Select(isSink, slot, kb.BitAnd(slot, c511))
				unsealedVecBase := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(uSlot, kb.C1), kvh), kb.C1), cSide), kb.C5), kb.Shl(c, kb.C2))
				stageVecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(c, kb.C2))
				srcAddr := kb.Select(isStageHit, stAddr, kb.Select(isSink, sinkAddr, winAddr))
				vecBase := kb.Select(isStageHit, stageVecBase, unsealedVecBase)
				for vi := uint32(0); vi < 4; vi++ {
					v4 := kb.LoadVec4U32(srcAddr, kb.IAdd(vecBase, kb.U32(vi)))
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreShared(smemKV, kb.IAdd(smDstBase, kb.U32(vi*4+wi)), kb.Extract(v4, wi))
					}
				}
			}, func() {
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
				kb.StoreLocal(vEffBuf0, baseCode)
				kb.StoreLocal(vEffBuf1, baseSc)
				kb.If(useSeg, func() {
					dirBase := kb.Shl(kb.Shr(sysInfo, kb.C2), kb.C2)
					kb.StoreLocal(vEffBuf0, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, dirCodeOff)))
					kb.StoreLocal(vEffBuf1, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, dirScOff)))
				})
				aCode := kb.LoadLocal(vEffBuf0)
				aSc := kb.LoadLocal(vEffBuf1)

				scPack := kb.LoadU32(aSc, cellHead)
				sc := kb.Select(isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))

				blk := kb.Shr(slot, kb.C4)
				recIdx := kb.IAdd(kb.Shl(blk, kb.C1), kvh)
				recBase := kb.IMul(recIdx, c68)
				muSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, kb.U32(uint32(64+side))))
				muV4 := kb.LoadVec4U32(meanAddr, kb.IAdd(kb.IAdd(kb.IMul(recIdx, c17), kb.U32(uint32(side*8))), c))
				var muW [4]ir.Val
				for wi := uint32(0); wi < 4; wi++ {
					muW[wi] = kb.Extract(muV4, wi)
				}

				nWordsHalf := uint32(4 * bits)
				halfBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWordsHalf*2)), kb.IMul(cHalf, kb.U32(nWordsHalf)))

				if bits == 4 {
					wBaseV4 := kb.IAdd(kb.Shr(halfBase, kb.C2), cInHalf)
					cw4 := kb.LoadVec4U32(aCode, wBaseV4)
					var cw [5]ir.Val
					for wi := uint32(0); wi < 4; wi++ {
						cw[wi] = kb.Extract(cw4, wi)
					}
					w4Idx := kb.BitAnd(kb.IAdd(kb.Shl(cInHalf, kb.C2), kb.C4), c15)
					cw[4] = kb.LoadU32(aCode, kb.IAdd(halfBase, w4Idx))

					for wi := uint32(0); wi < 4; wi++ {
						wCur := cw[wi]
						wNxt := cw[wi+1]
						mw := muW[wi]
						for pair := uint32(0); pair < 4; pair++ {
							decodeOne4 := func(k uint32) ir.Val {
								bitOff := k * 4
								var win ir.Val
								if bitOff == 0 {
									win = kb.BitAnd(wCur, c1023)
								} else if bitOff <= 22 {
									win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), c1023)
								} else {
									lo := kb.Shr(wCur, kb.U32(bitOff))
									hi := kb.Shl(wNxt, kb.U32(32-bitOff))
									win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
								}
								cbVal := kb.LoadShared(smemCB, win)
								var muNib ir.Val
								if bitOff == 0 {
									muNib = kb.BitAnd(mw, cF)
								} else {
									muNib = kb.BitAnd(kb.Shr(mw, kb.U32(bitOff)), cF)
								}
								muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc)
								return kb.FMA(cbVal, sc, muVal)
							}
							vEven := decodeOne4(pair * 2)
							vOdd := decodeOne4(pair*2 + 1)
							kb.StoreShared(smemKV, kb.IAdd(smDstBase, kb.U32(wi*4+pair)), kb.PackHalf2x16(vEven, vOdd))
						}
					}
				} else {
					w0Idx := kb.Shl(cInHalf, kb.C1)
					w1Idx := kb.IAdd(w0Idx, kb.C1)
					w2Idx := kb.BitAnd(kb.IAdd(w0Idx, kb.C2), kb.C7)
					var cw [3]ir.Val
					cw[0] = kb.LoadU32(aCode, kb.IAdd(halfBase, w0Idx))
					cw[1] = kb.LoadU32(aCode, kb.IAdd(halfBase, w1Idx))
					cw[2] = kb.LoadU32(aCode, kb.IAdd(halfBase, w2Idx))

					for wi := uint32(0); wi < 2; wi++ {
						wCur := cw[wi]
						wNxt := cw[wi+1]
						for halfW := uint32(0); halfW < 2; halfW++ {
							mw := muW[wi*2+halfW]
							for pair := uint32(0); pair < 4; pair++ {
								decodeOne2 := func(kInByte uint32) ir.Val {
									k := halfW*8 + kInByte
									bitOff := k * 2
									var win ir.Val
									if bitOff == 0 {
										win = kb.BitAnd(wCur, c1023)
									} else if bitOff <= 22 {
										win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), c1023)
									} else {
										lo := kb.Shr(wCur, kb.U32(bitOff))
										hi := kb.Shl(wNxt, kb.U32(32-bitOff))
										win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
									}
									cbVal := kb.LoadShared(smemCB, win)
									muBitOff := kInByte * 4
									var muNib ir.Val
									if muBitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.U32(muBitOff)), cF)
									}
									muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc)
									return kb.FMA(cbVal, sc, muVal)
								}
								vEven := decodeOne2(pair * 2)
								vOdd := decodeOne2(pair*2 + 1)
								kb.StoreShared(smemKV, kb.IAdd(smDstBase, kb.U32(wi*8+halfW*4+pair)), kb.PackHalf2x16(vEven, vOdd))
							}
						}
					}
				}
			})
		}, func() {
			kb.ForU32(kb.C0, c16, kb.C1, func(wi ir.Val) {
				kb.StoreShared(smemKV, kb.IAdd(smDstBase, wi), kb.C0)
			})
		})
	}

	subNRowOff := kb.IMul(kb.Shl(subN, kb.C4), c132)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	subPartBase := kb.IMul(subK, c384)
	j32Wave := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)

	// 4. Main 32-KV-token tiled loop
	kb.ForU32(kb.C0, width, c32, func(b0 ir.Val) {
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(jValid, si, kb.C0)
		slot, ch, sysInfo := resolveTokLeader(siSafe)

		emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 0, kBits)
		kb.WorkgroupBarrier()

		accQK := kb.WMMAZero(ir.TMatC_F32)
		for ks := uint32(0); ks < 4; ks++ {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(subNRowOff, kb.IAdd(subKU32Off, kb.U32(ks*8))), c132, ir.WMMAColMajor)
			accQK = kb.WMMAMulAdd(mQ[ks], mB, accQK)
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			kb.If(kb.ULt(h, c12), func() {
				kb.StoreShared(smemPart, kb.IAdd(subPartBase, kb.IAdd(kb.Shl(h, kb.C5), j32Wave)), kb.WMMAExtract(accQK, e))
			})
		}
		kb.WorkgroupBarrier()

		emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 1, vBits)

		kb.If(kb.ULt(subID, kb.C6), func() {
			okJ := kb.ULt(kb.IAdd(b0, lane), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.U32(hi))
				hOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
				s0 := kb.LoadShared(smemPart, hOff)
				s1 := kb.LoadShared(smemPart, kb.IAdd(hOff, c384))
				s2 := kb.LoadShared(smemPart, kb.IAdd(hOff, kb.U32(768)))
				s3 := kb.LoadShared(smemPart, kb.IAdd(hOff, kb.U32(1152)))
				dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				lv := kb.Select(okJ, kb.FMul(dot, cfScaleLog2), cfNegInf)

				oldM := kb.LoadShared(smemSc, h)
				oldL := kb.LoadShared(smemSc, kb.IAdd(c16, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p := kb.Select(okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemSc, h, newM)
					kb.StoreShared(smemSc, kb.IAdd(c16, h), newL)
					kb.StoreShared(smemSc, kb.IAdd(c32, h), alpha)
				})
				partnerP := kb.SubgroupShuffleXor(p, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(smemP, kb.IAdd(kb.IMul(h, c18), halfLane), kb.PackHalf2x16(p, partnerP))
				})
			}
		})
		kb.WorkgroupBarrier()

		var accPV [2]ir.Val
		accPV[0] = kb.WMMAZero(ir.TMatC_F32)
		accPV[1] = kb.WMMAZero(ir.TMatC_F32)
		subDU32 := kb.Shl(subID, kb.C4)
		for ks := uint32(0); ks < 2; ks++ {
			mP := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemP, kb.U32(ks*8), c18, ir.WMMARowMajor)
			vRowOff := kb.IMul(kb.U32(ks*16), c132)
			for tn := uint32(0); tn < 2; tn++ {
				mV := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.U32(tn*8))), c132, ir.WMMARowMajor)
				accPV[tn] = kb.WMMAMulAdd(mP, mV, accPV[tn])
			}
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			al := kb.LoadShared(smemSc, kb.IAdd(c32, h))
			for tn := uint32(0); tn < 2; tn++ {
				prev := kb.LoadLocal(vAcc[tn][e])
				kb.StoreLocal(vAcc[tn][e], kb.FMA(prev, al, kb.WMMAExtract(accPV[tn], e)))
			}
		}
		kb.WorkgroupBarrier()
	})

	// 5. Epilogue: exact inverse RHT256 + Sigmoid gate + Pad=0(F32)/1(FP16)/2(S8) store
	for e := uint32(0); e < 8; e++ {
		h := kb.IAdd(rmBase, kb.U32(e))
		kb.If(kb.ULt(h, c12), func() {
			totL := kb.LoadShared(smemSc, kb.IAdd(c16, h))
			invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8)
			for tn := uint32(0); tn < 2; tn++ {
				a := kb.LoadLocal(vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(subID, kb.C5), kb.U32(tn*16)), rnLane)
				kb.StoreShared(smemKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(subID, kb.C6), func() {
		outTokBase := kb.IMul(tok, c6144)
		outScTokBase := kb.IMul(tok, kb.U32(24))
		isS8Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(lane, kb.C2)
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, lane, merged)

			gateBase := kb.IAdd(kb.IAdd(qTokBase, kb.IMul(qh, c512)), c256)
			var outV [8]ir.Val
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				gVal := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
				ov := kb.FMul(unrot[j], kb.Sigmoid(gVal))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}

			outHeadBase := kb.IAdd(outTokBase, kb.Shl(qh, kb.C8))
			kb.IfElse(outIsS8, func() {
				maxAbs := kb.SubgroupFMax(maxPart)
				scOut := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(outScBuf, kb.IAdd(outScTokBase, qh), scOut)
				})
				outHeadU32 := kb.Shr(outHeadBase, kb.C2)
				for j := uint32(0); j < 8; j++ {
					s := kb.F32ToClampedS8(kb.FMul(outV[j], invSc), cfNeg127, cf127)
					b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
					b1 := kb.SubgroupShuffleXor(b0, kb.C1)
					b2 := kb.SubgroupShuffleXor(b0, kb.C2)
					b3 := kb.SubgroupShuffleXor(b0, kb.C3)
					pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, kb.C16), kb.Shl(b3, kb.U32(24))))
					kb.If(isS8Leader, func() {
						kb.StoreU32(outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*8), s8WordInGrp)), pk)
					})
				}
			}, func() {
				kb.IfElse(outIsF16, func() {
					outHeadU32 := kb.Shr(outHeadBase, kb.C1)
					for j := uint32(0); j < 8; j++ {
						partner := kb.SubgroupShuffleXor(outV[j], kb.C1)
						kb.If(isEvenLane, func() {
							kb.StoreU32(outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*16), halfLane)), kb.PackHalf2x16(outV[j], partner))
						})
					}
				}, func() {
					for j := uint32(0); j < 8; j++ {
						d := kb.IAdd(lane, kb.U32(j*32))
						kb.StoreF32(outAddr, kb.IAdd(outHeadBase, d), outV[j])
					}
				})
			})
		})
	})
	return kb.Build()
}

// SealStageToFP16RotPushConst (128 bytes) for SealStageToFP16RotSpec and SealStageToINT8RotSpec.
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
	DstDescAddr     uint64 // 80: [2+] u64 {dstK, dstV, ...}
	LogPagesAddr    uint64 // 88: optional [U] u32 logical pages (0 = contiguous StartPage + wgIdx)
	PageToStageAddr uint64 // 96: optional [maxPages] u32
	CountPtrAddr    uint64 // 104: optional [4] u32 indirect header (count at word 3)
	StartPageOrDst  uint32 // 112
	PageCount       uint32 // 116
	SealedEnd       uint32 // 120
	Flags           uint32 // 124
}

// SealStageToFP16RotSpec decodes unique 3-region SealKV pages ONCE directly to lossless rotated FP16.
// Grid = (numPages, 1, 1), local_size_x = 256 (8 Wave32s).
func SealStageToFP16RotSpec(kBits, vBits int) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKB(fmt.Sprintf("seal_stage_to_fp16_rot_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	smemCB := kb.DeclareSharedF32(1024)

	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vCount := kb.DeclareLocal(ir.TU32, kb.C0)
	vLogPage := kb.DeclareLocal(ir.TU32, kb.C0)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subCell := kb.Shr(subID, kb.C1)
	kvh := kb.BitAnd(subID, kb.C1)

	kCacheAddr := kb.ArgU64(0)
	vCacheAddr := kb.ArgU64(1)
	kScAddr := kb.ArgU64(2)
	vScAddr := kb.ArgU64(3)
	p2sAddr := kb.ArgU64(4)
	sysDirAddr := kb.ArgU64(5)
	sinkV4 := kb.ArgU64(6)
	winV4 := kb.ArgU64(7)
	meanAddr := kb.ArgU64(8)
	cbF32 := kb.ArgU64(9)
	dstDesc := kb.ArgU64(10)
	logPagesAddr := kb.ArgU64(11)
	p2StageAddr := kb.ArgU64(12)
	countPtrAddr := kb.ArgU64(13)
	startOrDst := kb.ArgU32(14)
	pageCountPC := kb.ArgU32(15)
	sealedEnd := kb.ArgU32(16)
	flags := kb.ArgU32(17)

	cU64Zero := kb.U64(0)
	kb.StoreLocal(vCount, pageCountPC)
	kb.If(kb.INeU64(countPtrAddr, cU64Zero), func() {
		kb.StoreLocal(vCount, kb.LoadU32(countPtrAddr, kb.C3))
	})
	totalCnt := kb.LoadLocal(vCount)

	kb.If(kb.ULt(wg, totalCnt), func() {
		for i := uint32(0); i < 4; i++ {
			idx := kb.IAdd(lid, kb.U32(i*256))
			kb.StoreShared(smemCB, idx, kb.LoadF32(cbF32, idx))
		}
		kb.WorkgroupBarrier()

		hasLogList := kb.INeU64(logPagesAddr, cU64Zero)
		kb.IfElse(hasLogList, func() {
			kb.StoreLocal(vLogPage, kb.LoadU32(logPagesAddr, wg))
		}, func() {
			kb.StoreLocal(vLogPage, kb.IAdd(startOrDst, wg))
		})
		logPage := kb.LoadLocal(vLogPage)
		idDst := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		customDst := kb.IAdd(kb.Shr(flags, kb.C1), wg)
		dstSlot := kb.Select(idDst, logPage, kb.Select(hasLogList, kb.IAdd(startOrDst, wg), customDst))
		kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(p2StageAddr, cU64Zero)), func() {
			kb.StoreU32(p2StageAddr, logPage, dstSlot)
		})

		dstKV4 := kb.LoadU64(dstDesc, kb.C0)
		dstVV4 := kb.LoadU64(dstDesc, kb.C1)
		dstCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(dstSlot, kb.C1), kvh), kb.C2), subCell)
		dstVecIdx := kb.IAdd(kb.Shl(dstCH, kb.C5), lane)

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), subCell)
		c15 := kb.U32(15)
		c64 := kb.U32(64)
		c65 := kb.U32(65)
		c68 := kb.U32(SealKVMeanU32PerH)
		c128 := kb.U32(128)
		c511 := kb.U32(511)
		c1023 := kb.U32(1023)
		cF := kb.U32(0xF)
		cInvalid := kb.U32(0xFFFFFFFF)
		cSegShift := kb.U32(KVSysSegShift)
		cSegMask := kb.U32(KVSysSegMask)
		cf8 := kb.F32(8.0)

		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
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
			kb.StoreLocal(vEffPage, logPage)
			kb.StoreLocal(vEffK, kCacheAddr)
			kb.StoreLocal(vEffV, vCacheAddr)
			kb.StoreLocal(vEffKSc, kScAddr)
			kb.StoreLocal(vEffVSc, vScAddr)
			kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
				vp := kb.LoadU32(p2sAddr, logPage)
				isSys := kb.LogAnd(kb.INeU64(sysDirAddr, cU64Zero), kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.StoreLocal(vEffK, kb.LoadU64(sysDirAddr, dirBase))
					kb.StoreLocal(vEffV, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C1)))
					kb.StoreLocal(vEffKSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C2)))
					kb.StoreLocal(vEffVSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.StoreLocal(vEffPage, vp)
				})
			})
			effPage := kb.LoadLocal(vEffPage)
			effK := kb.LoadLocal(vEffK)
			effV := kb.LoadLocal(vEffV)
			effKSc := kb.LoadLocal(vEffKSc)
			effVSc := kb.LoadLocal(vEffVSc)
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
			half := kb.Shr(lane, kb.C4)
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(lane, c15)

			decodeStoreSide := func(codeAddr, scAddr ir.Val, bits int, muWordOff uint32, muScOff ir.Val, dstV4 ir.Val) {
				scPack := kb.LoadU32(scAddr, cellHead)
				sc := kb.Select(isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))

				muSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, muScOff))
				mw := kb.LoadU32(meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(muWordOff), lane)))

				nWords := uint32(4 * bits)
				hBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWords*2)), kb.IMul(half, kb.U32(nWords)))

				var pk [4]ir.Val
				if bits == 4 {
					wCur := kb.LoadU32(codeAddr, kb.IAdd(hBase, lInHalf))
					wNxt := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
					for pair := uint32(0); pair < 4; pair++ {
						dec4 := func(k uint32) ir.Val {
							bitOff := k * 4
							var win ir.Val
							if bitOff == 0 {
								win = kb.BitAnd(wCur, c1023)
							} else if bitOff <= 22 {
								win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), c1023)
							} else {
								lo := kb.Shr(wCur, kb.U32(bitOff))
								hi := kb.Shl(wNxt, kb.U32(32-bitOff))
								win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
							}
							cbVal := kb.LoadShared(smemCB, win)
							var muNib ir.Val
							if bitOff == 0 {
								muNib = kb.BitAnd(mw, cF)
							} else {
								muNib = kb.BitAnd(kb.Shr(mw, kb.U32(bitOff)), cF)
							}
							return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
						}
						pk[pair] = kb.PackHalf2x16(dec4(pair*2), dec4(pair*2+1))
					}
				} else {
					wIdx := kb.Shr(lInHalf, kb.C1)
					isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
					w0 := kb.LoadU32(codeAddr, kb.IAdd(hBase, wIdx))
					w1 := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
					cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
					for pair := uint32(0); pair < 4; pair++ {
						dec2 := func(k uint32) ir.Val {
							bitOff := k * 2
							var win ir.Val
							if bitOff == 0 {
								win = kb.BitAnd(cur32, c1023)
							} else {
								win = kb.BitAnd(kb.Shr(cur32, kb.U32(bitOff)), c1023)
							}
							cbVal := kb.LoadShared(smemCB, win)
							muBitOff := k * 4
							var muNib ir.Val
							if muBitOff == 0 {
								muNib = kb.BitAnd(mw, cF)
							} else {
								muNib = kb.BitAnd(kb.Shr(mw, kb.U32(muBitOff)), cF)
							}
							return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
						}
						pk[pair] = kb.PackHalf2x16(dec2(pair*2), dec2(pair*2+1))
					}
				}
				v4 := kb.ConstructVec4U32(pk[0], pk[1], pk[2], pk[3])
				kb.StoreVec4U32(dstV4, dstVecIdx, v4)
			}
			decodeStoreSide(effK, effKSc, kBits, 0, c64, dstKV4)
			decodeStoreSide(effV, effVSc, vBits, 32, c65, dstVV4)
		})
	})
	return kb.Build()
}

// SealAttnF16RotPushConst (72 bytes) for QSAPrefillAttnF16RotSpec.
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

// QSAPrefillAttnF16RotSpec is an ultra-compact 12:1 GQA FP16-WMMA Prefill Attention kernel
// reading lossless rotated FP16 K'/V' directly from GDDR6/L3 staging (staged by SealStageToFP16Rot).
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnF16RotSpec() rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKB("qsa_prefill_attn_f16_rot", localX, pcTypes, pcOffs)

	c16 := kb.C16
	c18 := kb.U32(18)
	c132 := kb.U32(132)

	smemKV := kb.DeclareSharedU32(32 * 132)
	smemPart := kb.DeclareSharedF32(4 * 12 * 32)
	smemP := kb.DeclareSharedU32(16 * 18)
	smemSc := kb.DeclareSharedF32(64)

	vCh := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)

	var vAcc [2][8]ir.LocalVar
	for tn := 0; tn < 2; tn++ {
		for e := 0; e < 8; e++ {
			vAcc[tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qFullF32 := kb.ArgU64(0)
	stageKV4 := kb.ArgU64(1)
	stageVV4 := kb.ArgU64(2)
	selBuf := kb.ArgU64(3)
	widthsBuf := kb.ArgU64(4)
	outAddr := kb.ArgU64(5)
	outScBuf := kb.ArgU64(6)
	p2StageAddr := kb.ArgU64(7)
	strideFlags := kb.ArgU32(8)

	selStride := kb.BitAnd(strideFlags, kb.U32(0xFFFF))
	padMode := kb.BitAnd(kb.Shr(strideFlags, c16), kb.U32(0xF))
	outIsF16 := kb.IEq(padMode, kb.C1)
	outIsS8 := kb.IEq(padMode, kb.C2)

	hasP2Stage := kb.INeU64(p2StageAddr, kb.U64(0))

	c12 := kb.U32(12)
	c15 := kb.U32(15)
	c32 := kb.C32
	c72 := kb.U32(72)
	c256 := kb.U32(256)
	c384 := kb.U32(384)
	c512 := kb.U32(512)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cFF := kb.U32(0xFF)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cfTiny := kb.F32(1e-30)
	cfScaleLog2 := kb.F32(float32(math.Log2E / math.Sqrt(256.0)))
	cfNegInf := kb.F32(-3.4028234e38)

	// 1. Init softmax state + zero-pad Q/P rows 12..15
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreShared(smemSc, lid, cfNegInf)
		kb.StoreShared(smemSc, kb.IAdd(c16, lid), kb.CF0)
		kb.StoreShared(smemSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c72), func() {
		kb.StoreShared(smemP, kb.IAdd(kb.U32(12*18), lid), kb.C0)
	})
	qPadRow0 := kb.IAdd(c12, kb.Shr(lid, kb.C7))
	qPadCol := kb.BitAnd(lid, kb.U32(127))
	kb.StoreShared(smemKV, kb.IAdd(kb.IMul(qPadRow0, c132), qPadCol), kb.C0)
	kb.StoreShared(smemKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), c132), qPadCol), kb.C0)

	// 2. Load 12 Q heads, apply forward RHT256, pack FP16x2 into smemKV[0..11, 0..127]
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1)
	kb.If(kb.ULt(subID, kb.C6), func() {
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qv [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				qv[j] = kb.LoadF32(qFullF32, kb.IAdd(qHeadBase, kb.IAdd(lane, kb.U32(j*32))))
			}
			qRot := emitSealRHT256Fwd(kb, lane, qv)
			rowBase := kb.IMul(hLocal, c132)
			for j := uint32(0); j < 8; j++ {
				partner := kb.SubgroupShuffleXor(qRot[j], kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(smemKV, kb.IAdd(rowBase, kb.IAdd(kb.U32(j*16), halfLane)), kb.PackHalf2x16(qRot[j], partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	// 3. Load persistent FP16 Q MatrixA fragments into VGPRs
	subN := kb.Shr(subID, kb.C2)
	subK := kb.BitAnd(subID, kb.C3)
	subKU32Off := kb.Shl(subK, kb.C5)
	var mQ [4]ir.Val
	for ks := uint32(0); ks < 4; ks++ {
		mQ[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemKV, kb.IAdd(subKU32Off, kb.U32(ks*8)), c132, ir.WMMARowMajor)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	tokJ := kb.Shr(lid, kb.C3)
	c := kb.BitAnd(lid, kb.C7)
	isTokLeader := kb.IEq(c, kb.C0)
	laneGrpBase := kb.BitAnd(lane, kb.U32(0xFFFFFFF8))
	smDstBase := kb.IAdd(kb.IMul(tokJ, c132), kb.Shl(c, kb.C4))

	loadSideToLDS := func(jValid, cellHead, srcV4 ir.Val) {
		kb.IfElse(jValid, func() {
			vecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(c, kb.C2))
			for vi := uint32(0); vi < 4; vi++ {
				v4 := kb.LoadVec4U32(srcV4, kb.IAdd(vecBase, kb.U32(vi)))
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemKV, kb.IAdd(smDstBase, kb.U32(vi*4+wi)), kb.Extract(v4, wi))
				}
			}
		}, func() {
			kb.ForU32(kb.C0, c16, kb.C1, func(wi ir.Val) {
				kb.StoreShared(smemKV, kb.IAdd(smDstBase, wi), kb.C0)
			})
		})
	}

	subNRowOff := kb.IMul(kb.Shl(subN, kb.C4), c132)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	subPartBase := kb.IMul(subK, c384)
	j32Wave := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)

	// 4. Main 32-KV-token tiled loop
	kb.ForU32(kb.C0, width, c32, func(b0 ir.Val) {
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(jValid, si, kb.C0)
		kb.If(isTokLeader, func() {
			sl := kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafe))
			logPage := kb.Shr(sl, kb.C2)
			kb.StoreLocal(vEffPage, logPage)
			kb.If(hasP2Stage, func() {
				kb.StoreLocal(vEffPage, kb.LoadU32(p2StageAddr, logPage))
			})
			ep := kb.LoadLocal(vEffPage)
			kb.StoreLocal(vCh, kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), kvh), kb.C2), kb.BitAnd(sl, kb.C3)))
		})
		ch := kb.SubgroupShuffle(kb.LoadLocal(vCh), laneGrpBase)

		loadSideToLDS(jValid, ch, stageKV4)
		kb.WorkgroupBarrier()

		accQK := kb.WMMAZero(ir.TMatC_F32)
		for ks := uint32(0); ks < 4; ks++ {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(subNRowOff, kb.IAdd(subKU32Off, kb.U32(ks*8))), c132, ir.WMMAColMajor)
			accQK = kb.WMMAMulAdd(mQ[ks], mB, accQK)
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			kb.If(kb.ULt(h, c12), func() {
				kb.StoreShared(smemPart, kb.IAdd(subPartBase, kb.IAdd(kb.Shl(h, kb.C5), j32Wave)), kb.WMMAExtract(accQK, e))
			})
		}
		kb.WorkgroupBarrier()

		loadSideToLDS(jValid, ch, stageVV4)

		kb.If(kb.ULt(subID, kb.C6), func() {
			okJ := kb.ULt(kb.IAdd(b0, lane), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.U32(hi))
				hOff := kb.IAdd(kb.Shl(h, kb.C5), lane)
				s0 := kb.LoadShared(smemPart, hOff)
				s1 := kb.LoadShared(smemPart, kb.IAdd(hOff, c384))
				s2 := kb.LoadShared(smemPart, kb.IAdd(hOff, kb.U32(768)))
				s3 := kb.LoadShared(smemPart, kb.IAdd(hOff, kb.U32(1152)))
				dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				lv := kb.Select(okJ, kb.FMul(dot, cfScaleLog2), cfNegInf)

				oldM := kb.LoadShared(smemSc, h)
				oldL := kb.LoadShared(smemSc, kb.IAdd(c16, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p := kb.Select(okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemSc, h, newM)
					kb.StoreShared(smemSc, kb.IAdd(c16, h), newL)
					kb.StoreShared(smemSc, kb.IAdd(c32, h), alpha)
				})
				partnerP := kb.SubgroupShuffleXor(p, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(smemP, kb.IAdd(kb.IMul(h, c18), halfLane), kb.PackHalf2x16(p, partnerP))
				})
			}
		})
		kb.WorkgroupBarrier()

		var accPV [2]ir.Val
		accPV[0] = kb.WMMAZero(ir.TMatC_F32)
		accPV[1] = kb.WMMAZero(ir.TMatC_F32)
		subDU32 := kb.Shl(subID, kb.C4)
		for ks := uint32(0); ks < 2; ks++ {
			mP := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemP, kb.U32(ks*8), c18, ir.WMMARowMajor)
			vRowOff := kb.IMul(kb.U32(ks*16), c132)
			for tn := uint32(0); tn < 2; tn++ {
				mV := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.U32(tn*8))), c132, ir.WMMARowMajor)
				accPV[tn] = kb.WMMAMulAdd(mP, mV, accPV[tn])
			}
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			al := kb.LoadShared(smemSc, kb.IAdd(c32, h))
			for tn := uint32(0); tn < 2; tn++ {
				prev := kb.LoadLocal(vAcc[tn][e])
				kb.StoreLocal(vAcc[tn][e], kb.FMA(prev, al, kb.WMMAExtract(accPV[tn], e)))
			}
		}
		kb.WorkgroupBarrier()
	})

	// 5. Epilogue: exact inverse RHT256 + Sigmoid gate + Pad=0(F32)/1(FP16)/2(S8) store
	for e := uint32(0); e < 8; e++ {
		h := kb.IAdd(rmBase, kb.U32(e))
		kb.If(kb.ULt(h, c12), func() {
			totL := kb.LoadShared(smemSc, kb.IAdd(c16, h))
			invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8)
			for tn := uint32(0); tn < 2; tn++ {
				a := kb.LoadLocal(vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(subID, kb.C5), kb.U32(tn*16)), rnLane)
				kb.StoreShared(smemKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(subID, kb.C6), func() {
		outTokBase := kb.IMul(tok, c6144)
		outScTokBase := kb.IMul(tok, kb.U32(24))
		isS8Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(lane, kb.C2)
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
			qh := kb.IAdd(kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, lane, merged)

			gateBase := kb.IAdd(kb.IAdd(qTokBase, kb.IMul(qh, c512)), c256)
			var outV [8]ir.Val
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				ov := kb.FMul(unrot[j], kb.Sigmoid(kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}

			outHeadBase := kb.IAdd(outTokBase, kb.Shl(qh, kb.C8))
			kb.IfElse(outIsS8, func() {
				maxAbs := kb.SubgroupFMax(maxPart)
				scOut := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(outScBuf, kb.IAdd(outScTokBase, qh), scOut)
				})
				outHeadU32 := kb.Shr(outHeadBase, kb.C2)
				for j := uint32(0); j < 8; j++ {
					s := kb.F32ToClampedS8(kb.FMul(outV[j], invSc), cfNeg127, cf127)
					b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
					b1 := kb.SubgroupShuffleXor(b0, kb.C1)
					b2 := kb.SubgroupShuffleXor(b0, kb.C2)
					b3 := kb.SubgroupShuffleXor(b0, kb.C3)
					pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, kb.C16), kb.Shl(b3, kb.U32(24))))
					kb.If(isS8Leader, func() {
						kb.StoreU32(outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*8), s8WordInGrp)), pk)
					})
				}
			}, func() {
				kb.IfElse(outIsF16, func() {
					outHeadU32 := kb.Shr(outHeadBase, kb.C1)
					for j := uint32(0); j < 8; j++ {
						partner := kb.SubgroupShuffleXor(outV[j], kb.C1)
						kb.If(isEvenLane, func() {
							kb.StoreU32(outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*16), halfLane)), kb.PackHalf2x16(outV[j], partner))
						})
					}
				}, func() {
					for j := uint32(0); j < 8; j++ {
						d := kb.IAdd(lane, kb.U32(j*32))
						kb.StoreF32(outAddr, kb.IAdd(outHeadBase, d), outV[j])
					}
				})
			})
		})
	})
	return kb.Build()
}

// SealStageToINT8RotSpec decodes unique 3-region SealKV pages ONCE directly to rotated INT8.
// Uses SealStageToFP16RotPushConst (DstDescAddr = [4+] u64 {dstK, dstV, dstKSc, dstVSc, ...}).
func SealStageToINT8RotSpec(kBits, vBits int) rdna4.KernelSpec {
	return BuildSealStageToINT8RotRawSpec(kBits, vBits)
}

func sealStageToINT8RotIRSpec(kBits, vBits int) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKB(fmt.Sprintf("seal_stage_to_int8_rot_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	smemCB := kb.DeclareSharedF32(1024)

	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vCount := kb.DeclareLocal(ir.TU32, kb.C0)
	vLogPage := kb.DeclareLocal(ir.TU32, kb.C0)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subCell := kb.Shr(subID, kb.C1)
	kvh := kb.BitAnd(subID, kb.C1)

	kCacheAddr := kb.ArgU64(0)
	vCacheAddr := kb.ArgU64(1)
	kScAddr := kb.ArgU64(2)
	vScAddr := kb.ArgU64(3)
	p2sAddr := kb.ArgU64(4)
	sysDirAddr := kb.ArgU64(5)
	sinkV4 := kb.ArgU64(6)
	winV4 := kb.ArgU64(7)
	meanAddr := kb.ArgU64(8)
	cbF32 := kb.ArgU64(9)
	dstDesc := kb.ArgU64(10)
	logPagesAddr := kb.ArgU64(11)
	p2StageAddr := kb.ArgU64(12)
	countPtrAddr := kb.ArgU64(13)
	startOrDst := kb.ArgU32(14)
	pageCountPC := kb.ArgU32(15)
	sealedEnd := kb.ArgU32(16)
	flags := kb.ArgU32(17)

	cU64Zero := kb.U64(0)
	kb.StoreLocal(vCount, pageCountPC)
	kb.If(kb.INeU64(countPtrAddr, cU64Zero), func() {
		kb.StoreLocal(vCount, kb.LoadU32(countPtrAddr, kb.C3))
	})
	totalCnt := kb.LoadLocal(vCount)

	kb.If(kb.ULt(wg, totalCnt), func() {
		for i := uint32(0); i < 4; i++ {
			idx := kb.IAdd(lid, kb.U32(i*256))
			kb.StoreShared(smemCB, idx, kb.LoadF32(cbF32, idx))
		}
		kb.WorkgroupBarrier()

		hasLogList := kb.INeU64(logPagesAddr, cU64Zero)
		kb.IfElse(hasLogList, func() {
			kb.StoreLocal(vLogPage, kb.LoadU32(logPagesAddr, wg))
		}, func() {
			kb.StoreLocal(vLogPage, kb.IAdd(startOrDst, wg))
		})
		logPage := kb.LoadLocal(vLogPage)
		idDst := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		customDst := kb.IAdd(kb.Shr(flags, kb.C1), wg)
		dstSlot := kb.Select(idDst, logPage, kb.Select(hasLogList, kb.IAdd(startOrDst, wg), customDst))

		desc4 := kb.LoadU64(dstDesc, kb.C4)
		desc5 := kb.LoadU64(dstDesc, kb.C5)
		desc6 := kb.LoadU64(dstDesc, kb.C6)
		desc7 := kb.LoadU64(dstDesc, kb.C7)
		stageKVAddr := kb.LoadU64(dstDesc, kb.C8)
		metaU64 := kb.LoadU64(dstDesc, kb.U32(9))
		stageBasePos := kb.U64ToU32(metaU64)
		stage1CapP := kb.U64ToU32(kb.ShrU64(metaU64, kb.U64(32)))

		useStg2 := kb.LogAnd(kb.INeU64(desc4, cU64Zero), kb.LogAnd(kb.UGt(stage1CapP, kb.C0), kb.UGe(dstSlot, stage1CapP)))
		effDstSlot := kb.Select(useStg2, kb.ISub(dstSlot, stage1CapP), dstSlot)
		taggedSlot := kb.Select(useStg2, kb.BitOr(effDstSlot, kb.U32(0x80000000)), effDstSlot)
		kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(p2StageAddr, cU64Zero)), func() {
			kb.StoreU32(p2StageAddr, logPage, taggedSlot)
		})

		dstKAddr := kb.Select(useStg2, desc4, kb.LoadU64(dstDesc, kb.C0))
		dstVAddr := kb.Select(useStg2, desc5, kb.LoadU64(dstDesc, kb.C1))
		dstKScAddr := kb.Select(useStg2, desc6, kb.LoadU64(dstDesc, kb.C2))
		dstVScAddr := kb.Select(useStg2, desc7, kb.LoadU64(dstDesc, kb.C3))
		dstCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effDstSlot, kb.C1), kvh), kb.C2), subCell)
		dstWord0 := kb.IAdd(kb.Shl(dstCH, kb.C6), kb.Shl(lane, kb.C1))

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), subCell)
		c15 := kb.U32(15)
		c64 := kb.U32(64)
		c65 := kb.U32(65)
		c68 := kb.U32(SealKVMeanU32PerH)
		c128 := kb.U32(128)
		c511 := kb.U32(511)
		c1023 := kb.U32(1023)
		cF := kb.U32(0xF)
		cInvalid := kb.U32(0xFFFFFFFF)
		cSegShift := kb.U32(KVSysSegShift)
		cSegMask := kb.U32(KVSysSegMask)
		cf8 := kb.F32(8.0)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)

		quant8Store := func(vals [8]ir.Val, dstBuf, dstSc ir.Val) {
			m0 := kb.FMax(kb.FMax(kb.FAbs(vals[0]), kb.FAbs(vals[1])), kb.FMax(kb.FAbs(vals[2]), kb.FAbs(vals[3])))
			m1 := kb.FMax(kb.FMax(kb.FAbs(vals[4]), kb.FAbs(vals[5])), kb.FMax(kb.FAbs(vals[6]), kb.FAbs(vals[7])))
			maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))
			sc := kb.FMul(maxAbs, cfInv127)
			invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(dstSc, dstCH, sc)
			})
			pk0 := kb.Pack4S32ToS8U32(
				kb.F32ToClampedS8(kb.FMul(vals[0], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[1], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[2], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[3], invSc), cfNeg127, cf127),
			)
			pk1 := kb.Pack4S32ToS8U32(
				kb.F32ToClampedS8(kb.FMul(vals[4], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[5], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[6], invSc), cfNeg127, cf127),
				kb.F32ToClampedS8(kb.FMul(vals[7], invSc), cfNeg127, cf127),
			)
			kb.StoreU32(dstBuf, dstWord0, pk0)
			kb.StoreU32(dstBuf, kb.IAdd(dstWord0, kb.C1), pk1)
		}

		unpackV4 := func(v4 ir.Val) [8]ir.Val {
			var vals [8]ir.Val
			for wi := uint32(0); wi < 4; wi++ {
				w := kb.Extract(v4, wi)
				vals[wi*2+0] = kb.UnpackFP16Low(w)
				vals[wi*2+1] = kb.UnpackFP16High(w)
			}
			return vals
		}

		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			kb.IfElse(isSink, func() {
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C5), lane)
				quant8Store(unpackV4(kb.LoadVec4U32(sinkV4, kVec)), dstKAddr, dstKScAddr)
				quant8Store(unpackV4(kb.LoadVec4U32(sinkV4, kb.IAdd(kVec, kb.C32))), dstVAddr, dstVScAddr)
			}, func() {
				useStageKV := kb.LogAnd(kb.INeU64(stageKVAddr, cU64Zero), kb.UGe(slot, stageBasePos))
				kb.IfElse(useStageKV, func() {
					relTok := kb.ISub(slot, stageBasePos)
					kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(relTok, kb.C1), kvh), kb.C1), kb.C5), lane)
					quant8Store(unpackV4(kb.LoadVec4U32(stageKVAddr, kVec)), dstKAddr, dstKScAddr)
					quant8Store(unpackV4(kb.LoadVec4U32(stageKVAddr, kb.IAdd(kVec, kb.C32))), dstVAddr, dstVScAddr)
				}, func() {
					wSlot := kb.BitAnd(slot, c511)
					kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C5), lane)
					quant8Store(unpackV4(kb.LoadVec4U32(winV4, kVec)), dstKAddr, dstKScAddr)
					quant8Store(unpackV4(kb.LoadVec4U32(winV4, kb.IAdd(kVec, kb.C32))), dstVAddr, dstVScAddr)
				})
			})
		}, func() {
			kb.StoreLocal(vEffPage, logPage)
			kb.StoreLocal(vEffK, kCacheAddr)
			kb.StoreLocal(vEffV, vCacheAddr)
			kb.StoreLocal(vEffKSc, kScAddr)
			kb.StoreLocal(vEffVSc, vScAddr)
			kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
				vp := kb.LoadU32(p2sAddr, logPage)
				isSys := kb.LogAnd(kb.INeU64(sysDirAddr, cU64Zero), kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.StoreLocal(vEffK, kb.LoadU64(sysDirAddr, dirBase))
					kb.StoreLocal(vEffV, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C1)))
					kb.StoreLocal(vEffKSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C2)))
					kb.StoreLocal(vEffVSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.StoreLocal(vEffPage, vp)
				})
			})
			effPage := kb.LoadLocal(vEffPage)
			effK := kb.LoadLocal(vEffK)
			effV := kb.LoadLocal(vEffV)
			effKSc := kb.LoadLocal(vEffKSc)
			effVSc := kb.LoadLocal(vEffVSc)
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
			half := kb.Shr(lane, kb.C4)
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(lane, c15)

			decodeQuantSide := func(codeAddr, scAddr ir.Val, bits int, muWordOff uint32, muScOff, dstBuf, dstSc ir.Val) {
				scPack := kb.LoadU32(scAddr, cellHead)
				sc := kb.Select(isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))

				muSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, muScOff))
				mw := kb.LoadU32(meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(muWordOff), lane)))

				nWords := uint32(4 * bits)
				hBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWords*2)), kb.IMul(half, kb.U32(nWords)))

				var vals [8]ir.Val
				if bits == 4 {
					wCur := kb.LoadU32(codeAddr, kb.IAdd(hBase, lInHalf))
					wNxt := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
					for k := uint32(0); k < 8; k++ {
						bitOff := k * 4
						var win ir.Val
						if bitOff == 0 {
							win = kb.BitAnd(wCur, c1023)
						} else if bitOff <= 22 {
							win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), c1023)
						} else {
							lo := kb.Shr(wCur, kb.U32(bitOff))
							hi := kb.Shl(wNxt, kb.U32(32-bitOff))
							win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
						}
						cbVal := kb.LoadShared(smemCB, win)
						var muNib ir.Val
						if bitOff == 0 {
							muNib = kb.BitAnd(mw, cF)
						} else {
							muNib = kb.BitAnd(kb.Shr(mw, kb.U32(bitOff)), cF)
						}
						vals[k] = kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
					}
				} else {
					wIdx := kb.Shr(lInHalf, kb.C1)
					isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
					w0 := kb.LoadU32(codeAddr, kb.IAdd(hBase, wIdx))
					w1 := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
					cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
					for k := uint32(0); k < 8; k++ {
						bitOff := k * 2
						var win ir.Val
						if bitOff == 0 {
							win = kb.BitAnd(cur32, c1023)
						} else {
							win = kb.BitAnd(kb.Shr(cur32, kb.U32(bitOff)), c1023)
						}
						cbVal := kb.LoadShared(smemCB, win)
						muBitOff := k * 4
						var muNib ir.Val
						if muBitOff == 0 {
							muNib = kb.BitAnd(mw, cF)
						} else {
							muNib = kb.BitAnd(kb.Shr(mw, kb.U32(muBitOff)), cF)
						}
						vals[k] = kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
					}
				}
				quant8Store(vals, dstBuf, dstSc)
			}
			decodeQuantSide(effK, effKSc, kBits, 0, c64, dstKAddr, dstKScAddr)
			decodeQuantSide(effV, effVSc, vBits, 32, c65, dstVAddr, dstVScAddr)
		})
	})
	return kb.Build()
}

// SealKVSplitS1PushConst (128 bytes) for QSAAttentionSealKVGQASplitKVStage1Spec.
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
	SealedEndPtr      uint64 // 112: optional ReBAR [1] u32 live sealedEnd (0 = use SealedEnd)
	SelStrideAndSplit uint32 // 120: bits 0..15 = SelStride, bits 16..23 = NumSplits
	SealedEnd         uint32 // 124: fallback sealedEnd when SealedEndPtr == 0
}

// PackSealSplitStrideNum packs selStride and numSplits (1..32) into SelStrideAndSplit.
func PackSealSplitStrideNum(selStride, numSplits uint32) uint32 {
	return (selStride & 0xFFFF) | ((numSplits & 0xFF) << 16)
}

// QSAAttentionSealKVGQASplitKVStage1Spec returns the hand-scheduled raw RDNA4 ISA kernel.
func QSAAttentionSealKVGQASplitKVStage1Spec(kBits, vBits int) rdna4.KernelSpec {
	return BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(kBits, vBits)
}

// QSAAttentionSealKVGQASplitKVStage1IRSpec is a 12:1 GQA-grouped Split-KV FlashDecoding Stage-1 kernel
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS).
// Grid = (NHeadKV=2, T, NumSplits), local_size_x = 384 (12 Wave32s).
func QSAAttentionSealKVGQASplitKVStage1IRSpec(kBits, vBits int) rdna4.KernelSpec {
	const localX = 384
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKB(fmt.Sprintf("qsa_attn_sealkv_splitkv_s1_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	smemCB := kb.DeclareSharedF32(1024)
	smemK := kb.DeclareSharedU32(12 * 128)
	smemV := kb.DeclareSharedU32(12 * 128)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vSealedEnd := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	var vAcc [8]ir.LocalVar
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	split := kb.WGIdZ()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c12 := kb.U32(12)
	c15 := kb.U32(15)
	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c65 := kb.U32(65)
	c68 := kb.U32(SealKVMeanU32PerH)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c257 := kb.U32(257)
	c260 := kb.U32(QSAAttentionSplitPartStrideF32)
	c384 := kb.U32(384)
	c511 := kb.U32(511)
	c1023 := kb.U32(1023)
	c1024 := kb.U32(1024)
	cF := kb.U32(0xF)
	cNot3 := kb.U32(^uint32(3))
	cInvalid := kb.U32(0xFFFFFFFF)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	cU64Zero := kb.U64(0)
	cf8 := kb.F32(8.0)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	qh := kb.IAdd(kb.IMul(kvh, c12), subID)

	qFullAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selBuf := kb.ArgU64(5)
	widthsBuf := kb.ArgU64(6)
	partAddr := kb.ArgU64(7)
	p2sAddr := kb.ArgU64(8)
	sysDirAddr := kb.ArgU64(9)
	sinkV4 := kb.ArgU64(10)
	winV4 := kb.ArgU64(11)
	meanAddr := kb.ArgU64(12)
	cbF32 := kb.ArgU64(13)
	sealedEndPtr := kb.ArgU64(14)
	strideAndSplit := kb.ArgU32(15)
	sealedEndPC := kb.ArgU32(16)

	selStride := kb.BitAnd(strideAndSplit, kb.U32(0xFFFF))
	numSplits := kb.BitAnd(kb.Shr(strideAndSplit, kb.C16), kb.U32(0xFF))

	kb.StoreLocal(vSealedEnd, sealedEndPC)
	kb.If(kb.INeU64(sealedEndPtr, cU64Zero), func() {
		kb.StoreLocal(vSealedEnd, kb.LoadU32(sealedEndPtr, kb.C0))
	})
	sealedEnd := kb.LoadLocal(vSealedEnd)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	rawChunk := kb.UDiv(kb.IAdd(width, kb.ISub(numSplits, kb.C1)), numSplits)
	chunk := kb.BitAnd(kb.IAdd(rawChunk, kb.C3), cNot3)
	splitStart := kb.IMul(split, chunk)

	slotIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits), split)
	hasWork := kb.ULt(splitStart, width)

	kb.If(hasWork, func() {
		candEnd := kb.IAdd(splitStart, chunk)
		splitEnd := kb.Select(kb.ULt(candEnd, width), candEnd, width)

		for i := uint32(0); i < 3; i++ {
			idx := kb.IAdd(lid, kb.IMul(kb.U32(i), c384))
			kb.If(kb.ULt(idx, c1024), func() {
				kb.StoreShared(smemCB, idx, kb.LoadF32(cbF32, idx))
			})
		}

		c3072 := kb.U32(24 * 128)
		qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
		lane2 := kb.Shl(lane, kb.C1)
		qv0 := kb.LoadVec4F32(qFullAddr, kb.IAdd(qBaseV4, lane2))
		qv1 := kb.LoadVec4F32(qFullAddr, kb.IAdd(qBaseV4, kb.IAdd(lane2, kb.C1)))
		var q8 [8]ir.Val
		for k := uint32(0); k < 4; k++ {
			q8[k] = kb.Extract(qv0, k)
			q8[k+4] = kb.Extract(qv1, k)
		}
		kb.WorkgroupBarrier()

		smSubBase := kb.Shl(subID, kb.C7)
		half := kb.Shr(lane, kb.C4)
		isHiHalf := kb.INe(half, kb.C0)
		lInHalf := kb.BitAnd(lane, c15)

		smDstBase := kb.IAdd(smSubBase, kb.Shl(lane, kb.C2))
		hasP2S := kb.INeU64(p2sAddr, cU64Zero)
		hasSys := kb.INeU64(sysDirAddr, cU64Zero)

		kb.ForU32(splitStart, splitEnd, c12, func(tileBase ir.Val) {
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
							kb.StoreShared(smemK, kb.IAdd(smDstBase, kb.U32(wi)), kb.Extract(kv4, wi))
							kb.StoreShared(smemV, kb.IAdd(smDstBase, kb.U32(wi)), kb.Extract(vv4, wi))
						}
					}, func() {
						wSlot := kb.BitAnd(slot, c511)
						kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C5), lane)
						kv4 := kb.LoadVec4U32(winV4, kVec)
						vv4 := kb.LoadVec4U32(winV4, kb.IAdd(kVec, kb.C32))
						for wi := uint32(0); wi < 4; wi++ {
							kb.StoreShared(smemK, kb.IAdd(smDstBase, kb.U32(wi)), kb.Extract(kv4, wi))
							kb.StoreShared(smemV, kb.IAdd(smDstBase, kb.U32(wi)), kb.Extract(vv4, wi))
						}
					})
				}, func() {
					logPage := kb.Shr(slot, kb.C2)
					subCell := kb.BitAnd(slot, kb.C3)
					kb.StoreLocal(vEffPage, logPage)
					kb.StoreLocal(vEffK, kCacheAddr)
					kb.StoreLocal(vEffV, vCacheAddr)
					kb.StoreLocal(vEffKSc, kScAddr)
					kb.StoreLocal(vEffVSc, vScAddr)
					kb.If(hasP2S, func() {
						vp := kb.LoadU32(p2sAddr, logPage)
						isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalid))
						kb.IfElse(isSys, func() {
							dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
							kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
							kb.StoreLocal(vEffK, kb.LoadU64(sysDirAddr, dirBase))
							kb.StoreLocal(vEffV, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C1)))
							kb.StoreLocal(vEffKSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C2)))
							kb.StoreLocal(vEffVSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C3)))
						}, func() {
							kb.StoreLocal(vEffPage, vp)
						})
					})
					effPage := kb.LoadLocal(vEffPage)
					effK := kb.LoadLocal(vEffK)
					effV := kb.LoadLocal(vEffV)
					effKSc := kb.LoadLocal(vEffKSc)
					effVSc := kb.LoadLocal(vEffVSc)
					cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)

					blk := kb.Shr(slot, kb.C4)
					recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)

					decodeSideToLDS := func(codeAddr, scAddr ir.Val, bits int, muWordOff uint32, muScOff ir.Val, dstArr ir.SharedArray) {
						scPack := kb.LoadU32(scAddr, cellHead)
						sc := kb.Select(isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))
						muSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, muScOff))
						mw := kb.LoadU32(meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(muWordOff), lane)))

						nWords := uint32(4 * bits)
						hBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWords*2)), kb.IMul(half, kb.U32(nWords)))

						if bits == 4 {
							wCur := kb.LoadU32(codeAddr, kb.IAdd(hBase, lInHalf))
							wNxt := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(lInHalf, kb.C1), c15)))
							for pair := uint32(0); pair < 4; pair++ {
								dec4 := func(k uint32) ir.Val {
									bitOff := k * 4
									var win ir.Val
									if bitOff == 0 {
										win = kb.BitAnd(wCur, c1023)
									} else if bitOff <= 22 {
										win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), c1023)
									} else {
										lo := kb.Shr(wCur, kb.U32(bitOff))
										hi := kb.Shl(wNxt, kb.U32(32-bitOff))
										win = kb.BitAnd(kb.BitOr(lo, hi), c1023)
									}
									cbVal := kb.LoadShared(smemCB, win)
									var muNib ir.Val
									if bitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.U32(bitOff)), cF)
									}
									return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
								}
								kb.StoreShared(dstArr, kb.IAdd(smDstBase, kb.U32(pair)), kb.PackHalf2x16(dec4(pair*2), dec4(pair*2+1)))
							}
						} else {
							wIdx := kb.Shr(lInHalf, kb.C1)
							isHi16 := kb.INe(kb.BitAnd(lInHalf, kb.C1), kb.C0)
							w0 := kb.LoadU32(codeAddr, kb.IAdd(hBase, wIdx))
							w1 := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
							cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
							for pair := uint32(0); pair < 4; pair++ {
								dec2 := func(k uint32) ir.Val {
									bitOff := k * 2
									var win ir.Val
									if bitOff == 0 {
										win = kb.BitAnd(cur32, c1023)
									} else {
										win = kb.BitAnd(kb.Shr(cur32, kb.U32(bitOff)), c1023)
									}
									cbVal := kb.LoadShared(smemCB, win)
									muBitOff := k * 4
									var muNib ir.Val
									if muBitOff == 0 {
										muNib = kb.BitAnd(mw, cF)
									} else {
										muNib = kb.BitAnd(kb.Shr(mw, kb.U32(muBitOff)), cF)
									}
									return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), muSc))
								}
								kb.StoreShared(dstArr, kb.IAdd(smDstBase, kb.U32(pair)), kb.PackHalf2x16(dec2(pair*2), dec2(pair*2+1)))
							}
						}
					}
					decodeSideToLDS(effK, effKSc, kBits, 0, c64, smemK)
					decodeSideToLDS(effV, effVSc, vBits, 32, c65, smemV)
				})
			})
			kb.WorkgroupBarrier()

			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.ULt(rem, c12), rem, c12)
			kb.ForU32(kb.C0, tileCnt, kb.C1, func(j ir.Val) {
				smBase := kb.IAdd(kb.Shl(j, kb.C7), kb.Shl(lane, kb.C2))
				dotPart := kb.CF0
				for pair := uint32(0); pair < 4; pair++ {
					pkK := kb.LoadShared(smemK, kb.IAdd(smBase, kb.U32(pair)))
					kLo := kb.UnpackFP16Low(pkK)
					kHi := kb.UnpackFP16High(pkK)
					if pair == 0 {
						dotPart = kb.FMul(q8[0], kLo)
						dotPart = kb.FMA(q8[1], kHi, dotPart)
					} else {
						dotPart = kb.FMA(q8[pair*2], kLo, dotPart)
						dotPart = kb.FMA(q8[pair*2+1], kHi, dotPart)
					}
				}
				logit := kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256)

				curM := kb.LoadLocal(vMax)
				curL := kb.LoadLocal(vSum)
				newM := kb.FMax(curM, logit)
				alpha := kb.Exp(kb.FSub(curM, newM))
				p := kb.Exp(kb.FSub(logit, newM))
				kb.StoreLocal(vMax, newM)
				kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

				for pair := uint32(0); pair < 4; pair++ {
					pkV := kb.LoadShared(smemV, kb.IAdd(smBase, kb.U32(pair)))
					vLo := kb.UnpackFP16Low(pkV)
					vHi := kb.UnpackFP16High(pkV)
					a0 := kb.LoadLocal(vAcc[pair*2])
					a1 := kb.LoadLocal(vAcc[pair*2+1])
					kb.StoreLocal(vAcc[pair*2], kb.FMA(p, vLo, kb.FMul(a0, alpha)))
					kb.StoreLocal(vAcc[pair*2+1], kb.FMA(p, vHi, kb.FMul(a1, alpha)))
				}
			})
			kb.WorkgroupBarrier()
		})

		slotBaseV4 := kb.IMul(slotIdx, c65)
		var aVals [8]ir.Val
		for k := 0; k < 8; k++ {
			aVals[k] = kb.LoadLocal(vAcc[k])
		}
		outV0 := kb.ConstructVec4F32(aVals[0], aVals[1], aVals[2], aVals[3])
		outV1 := kb.ConstructVec4F32(aVals[4], aVals[5], aVals[6], aVals[7])
		kb.StoreVec4F32(partAddr, kb.IAdd(slotBaseV4, lane2), outV0)
		kb.StoreVec4F32(partAddr, kb.IAdd(slotBaseV4, kb.IAdd(lane2, kb.C1)), outV1)
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(slotIdx, c260)
		kb.StoreF32(partAddr, kb.IAdd(slotBaseF32, c256), kb.LoadLocal(vMax))
		kb.StoreF32(partAddr, kb.IAdd(slotBaseF32, c257), kb.LoadLocal(vSum))
	})
	return kb.Build()
}

// QSAAttentionSealKVSplitKVReduceSpec returns the hand-scheduled raw RDNA4 ISA kernel.
func QSAAttentionSealKVSplitKVReduceSpec() rdna4.KernelSpec {
	return BuildQSAAttentionSealKVSplitKVReduceRawSpec()
}

// QSAAttentionSealKVSplitKVReduceIRSpec is Stage 2 of SealKV 12:1 GQA Split-KV Decode Attention.
// Grid = (24, T, 1), local_size_x = 32 (1 Wave32 per Q head).
// Reuses QSAAttentionSplitReducePushConst.
func QSAAttentionSealKVSplitKVReduceIRSpec() rdna4.KernelSpec {
	const localX = 32
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKB("qsa_attn_sealkv_splitkv_reduce", localX, pcTypes, pcOffs)

	smemW := kb.DeclareSharedF32(32)
	var vAcc [8]ir.LocalVar
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lane := kb.LocalIdx()

	partF32 := kb.ArgU64(0)
	qFullF32 := kb.ArgU64(1)
	outF32 := kb.ArgU64(2)
	numSplits := kb.ArgU32(3)

	c24 := kb.U32(24)
	c256 := kb.U32(256)
	c257 := kb.U32(257)
	c260 := kb.U32(QSAAttentionSplitPartStrideF32)
	c512 := kb.U32(512)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cNegHuge := kb.F32(-1e30)

	headBase := kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits)

	hasSplit := kb.ULt(lane, numSplits)
	safeS := kb.Select(hasSplit, lane, kb.C0)
	sSlotBase := kb.IMul(kb.IAdd(headBase, safeS), c260)
	mVal := kb.Select(hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c256)), cNegHuge)
	lVal := kb.Select(hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c257)), kb.CF0)
	isActive := kb.FGt(lVal, kb.CF0)
	mAct := kb.Select(isActive, mVal, cNegHuge)
	mMax := kb.SubgroupFMax(mAct)
	wVal := kb.Select(isActive, kb.Exp(kb.FSub(mVal, mMax)), kb.CF0)
	totL := kb.SubgroupFAdd(kb.FMul(lVal, wVal))
	invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
	kb.StoreShared(smemW, lane, kb.FMul(wVal, invL))

	kb.ForU32(kb.C0, numSplits, kb.C1, func(s ir.Val) {
		ws := kb.LoadShared(smemW, s)
		kb.If(kb.FGt(ws, kb.CF0), func() {
			sBase := kb.IMul(kb.IAdd(headBase, s), c260)
			for j := uint32(0); j < 8; j++ {
				a := kb.LoadF32(partF32, kb.IAdd(sBase, kb.IAdd(lane, kb.U32(j*32))))
				cur := kb.LoadLocal(vAcc[j])
				kb.StoreLocal(vAcc[j], kb.FMA(a, ws, cur))
			}
		})
	})

	var merged [8]ir.Val
	for j := 0; j < 8; j++ {
		merged[j] = kb.LoadLocal(vAcc[j])
	}
	unrot := emitSealRHT256Inv(kb, lane, merged)

	gateBase := kb.IAdd(kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512)), c256)
	outBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
	for j := uint32(0); j < 8; j++ {
		d := kb.IAdd(lane, kb.U32(j*32))
		g := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
		kb.StoreF32(outF32, kb.IAdd(outBase, d), kb.FMul(unrot[j], kb.Sigmoid(g)))
	}
	return kb.Build()
}
