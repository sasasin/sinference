package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealKVViterbiEncodeV2WavesPerWG returns the number of jobs packed per workgroup for
// SealKVViterbiEncodeV2Spec(bits): 1 job/WG for both 4-bit (2 cooperative Wave32s = 64 threads)
// and 2-bit (4 cooperative Wave32s = 128 threads).
func SealKVViterbiEncodeV2WavesPerWG(bits int) uint32 {
	return 1
}

// SealKVViterbiEncodeV3FastSpec implements bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding
// using VOPD dual-issue + packed v_min_u32 argmin on cooperative multi-wave workgroups:
//   - 4-bit (S=64, P=16): 2 cooperative Wave32s/job (64 threads, 1 state/lane)
//   - 2-bit (S=256, P=4): 4 cooperative Wave32s/job (128 threads, 2 states/lane)
//
// Grid = (numTokens*4, 1, 1), local_size_x = 64 (4-bit) or 128 (2-bit).
func SealKVViterbiEncodeV3FastSpec(bits int) rdna4.KernelSpec {
	return BuildSealKVViterbiEncodeV3FastMWRawSpec(bits)
}

type viterbiV2Builder struct {
	kb            *KB
	bits          int
	fastMode      bool
	p             int
	s             int
	nWaves        int
	localX        uint32
	statesPerLane int
	prevStride    uint32
	nWordsHalf    uint32

	smemHist ir.SharedArray
	smemCost ir.SharedArray

	vHAcc     []ir.LocalVar
	vMinC     ir.LocalVar
	vMinS     ir.LocalVar
	vCurS     ir.LocalVar
	vSelSt    ir.LocalVar
	vPackWord ir.LocalVar
	vEffPage  ir.LocalVar
	vEffCode  ir.LocalVar
	vEffSc    ir.LocalVar

	resNormV4     ir.Val
	resScU32      ir.Val
	cbF32         ir.Val
	cacheCodeAddr ir.Val
	cacheScAddr   ir.Val
	p2sAddr       ir.Val
	sysDirAddr    ir.Val
	startTok      ir.Val
	side          ir.Val
	totalJobsPC   ir.Val
	gridStridePC  ir.Val

	wg    ir.Val
	lid   ir.Val
	lane  ir.Val
	subID ir.Val

	cBits       ir.Val
	cPMask      ir.Val
	cS          ir.Val
	cSShift     ir.Val
	cSNWaves    ir.Val
	c31         ir.Val
	c127        ir.Val
	c128        ir.Val
	cPass0Q     ir.Val
	cHalfQ      ir.Val
	cHalfQm1    ir.Val
	cPass0TB    ir.Val
	cPass0End   ir.Val
	cNotPMask   ir.Val
	cPackBase   ir.Val
	cNWordsHalf ir.Val
	cfInf       ir.Val

	stepDivShift ir.Val
	stepModMask  ir.Val
	stepBitMul   ir.Val

	myState  []ir.Val
	prevBase []ir.Val
	cbReg    [][]ir.Val
}

func (b *viterbiV2Builder) wgSync() {
	if b.nWaves == 1 {
		b.kb.SubgroupBarrier()
	} else {
		b.kb.WorkgroupBarrier()
	}
}

func (b *viterbiV2Builder) initBuilder(bits int, fastMode bool) {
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

	b.kb = kb
	b.bits = bits
	b.fastMode = fastMode
	b.p = P
	b.s = S
	b.nWaves = nWaves
	b.localX = localX
	b.statesPerLane = statesPerLane
	b.prevStride = uint32(S / P)
	b.nWordsHalf = uint32(4 * bits)

	b.smemHist = kb.DeclareSharedU32(histWords)
	b.smemCost = kb.DeclareSharedF32(uint32(2 * S))

	b.vHAcc = make([]ir.LocalVar, statesPerLane)
	for k := range statesPerLane {
		b.vHAcc[k] = kb.DeclareLocal(ir.TU32, kb.C0)
	}
	b.vMinC = kb.DeclareLocal(ir.TF32, kb.CF0)
	b.vMinS = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vCurS = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vSelSt = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vPackWord = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffPage = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffCode = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffSc = kb.DeclareLocal(ir.TU64, kb.U64(0))

	b.resNormV4 = kb.ArgU64(0)
	b.resScU32 = kb.ArgU64(1)
	b.cbF32 = kb.ArgU64(2)
	b.cacheCodeAddr = kb.ArgU64(3)
	b.cacheScAddr = kb.ArgU64(4)
	b.p2sAddr = kb.ArgU64(5)
	b.sysDirAddr = kb.ArgU64(6)
	b.startTok = kb.ArgU32(7)
	b.side = kb.ArgU32(8)
	b.totalJobsPC = kb.ArgU32(9)
	b.gridStridePC = kb.ArgU32(10)

	b.wg = kb.WGIdX()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)

	b.initConstants(lastHistWordOff)
	b.initStateRegs()
}

func (b *viterbiV2Builder) initConstants(lastHistWordOff uint32) {
	kb := b.kb
	b.cBits = kb.U32(uint32(b.bits))
	b.cPMask = kb.U32(uint32(b.p - 1))
	b.cS = kb.U32(uint32(b.s))
	b.cSShift = kb.U32(6)
	if b.s == 256 {
		b.cSShift = kb.C8
	}
	b.cSNWaves = kb.U32(uint32(b.s + b.nWaves))
	b.c31 = kb.U32(31)
	b.c127 = kb.U32(127)
	b.c128 = kb.U32(128)
	const pass0Q = uint32(32)
	const halfQ = pass0Q / 2
	b.cPass0Q = kb.U32(pass0Q)
	b.cHalfQ = kb.U32(halfQ)
	b.cHalfQm1 = kb.U32(halfQ - 1)
	b.cPass0TB = kb.U32(halfQ * 4)
	b.cPass0End = kb.U32(pass0Q*4 - 1)
	b.cNotPMask = kb.U32(^uint32(b.p - 1))
	b.cPackBase = kb.U32(lastHistWordOff)
	b.cNWordsHalf = kb.U32(b.nWordsHalf)
	b.cfInf = kb.F32(1e30)

	if b.bits == 4 {
		b.stepDivShift = kb.C3
		b.stepModMask = kb.C7
		b.stepBitMul = kb.C2
	} else {
		b.stepDivShift = kb.C4
		b.stepModMask = kb.U32(15)
		b.stepBitMul = kb.C1
	}
}

func (b *viterbiV2Builder) initStateRegs() {
	kb := b.kb
	b.myState = make([]ir.Val, b.statesPerLane)
	b.prevBase = make([]ir.Val, b.statesPerLane)
	for k := range b.statesPerLane {
		if k == 0 {
			b.myState[k] = b.lid
		} else {
			b.myState[k] = kb.IAdd(b.lid, kb.U32(uint32(k)*b.localX))
		}
		b.prevBase[k] = kb.Shr(b.myState[k], b.cBits)
	}
	b.cbReg = make([][]ir.Val, b.p)
	for p := range b.p {
		b.cbReg[p] = make([]ir.Val, b.statesPerLane)
		for k := range b.statesPerLane {
			b.cbReg[p][k] = kb.LoadF32(b.cbF32, kb.IAdd(kb.U32(uint32(p*b.s)), b.myState[k]))
		}
	}
}

func (b *viterbiV2Builder) initPass(pass int) {
	kb := b.kb
	if pass == 0 {
		for k := range b.statesPerLane {
			kb.StoreShared(b.smemCost, b.myState[k], kb.CF0)
			kb.StoreLocal(b.vHAcc[k], kb.C0)
		}
	} else {
		selSt := kb.F32ToU32Bits(kb.LoadShared(b.smemCost, b.cS))
		kb.StoreLocal(b.vSelSt, selSt)
		for k := range b.statesPerLane {
			initC := kb.Select(kb.IEq(b.myState[k], selSt), kb.CF0, b.cfInf)
			kb.StoreShared(b.smemCost, b.myState[k], initC)
			kb.StoreLocal(b.vHAcc[k], kb.C0)
		}
	}
	b.wgSync()
}

func (b *viterbiV2Builder) selectBestFast(k int, x ir.Val, prevCs []ir.Val, d0 ir.Val) (ir.Val, ir.Val) {
	kb := b.kb
	bestPack := kb.BitAnd(kb.F32ToU32Bits(kb.FMA(d0, d0, prevCs[0])), b.cNotPMask)
	for p := 1; p < b.p; p++ {
		dp := kb.FSub(x, b.cbReg[p][k])
		candBits := kb.F32ToU32Bits(kb.FMA(dp, dp, prevCs[p]))
		packP := kb.BitOr(kb.BitAnd(candBits, b.cNotPMask), kb.U32(uint32(p)))
		bestPack = kb.UMin(bestPack, packP)
	}
	return kb.U32BitsToF32(kb.BitAnd(bestPack, b.cNotPMask)), kb.BitAnd(bestPack, b.cPMask)
}

func (b *viterbiV2Builder) selectBestTree(k int, x ir.Val, prevCs []ir.Val, d0 ir.Val) (ir.Val, ir.Val) {
	kb := b.kb
	cands := make([]ir.Val, b.p)
	ps := make([]ir.Val, b.p)
	cands[0] = kb.FMA(d0, d0, prevCs[0])
	ps[0] = kb.C0
	for p := 1; p < b.p; p++ {
		dp := kb.FSub(x, b.cbReg[p][k])
		cands[p] = kb.FMA(dp, dp, prevCs[p])
		ps[p] = kb.U32(uint32(p))
	}
	for step := b.p; step > 1; step >>= 1 {
		halfS := step >> 1
		for i := range halfS {
			lt := kb.FLt(cands[2*i+1], cands[2*i])
			cands[i] = kb.Select(lt, cands[2*i+1], cands[2*i])
			ps[i] = kb.Select(lt, ps[2*i+1], ps[2*i])
		}
	}
	return cands[0], ps[0]
}

func (b *viterbiV2Builder) emitForwardSub(sub uint32, x ir.Val, w4 []ir.Val) {
	kb := b.kb
	rdIsHi := (sub & 1) == 1
	for k := range b.statesPerLane {
		rd0 := b.prevBase[k]
		if rdIsHi {
			rd0 = kb.IAdd(b.cS, b.prevBase[k])
		}
		prevCs := make([]ir.Val, b.p)
		prevCs[0] = kb.LoadShared(b.smemCost, rd0)
		for p := 1; p < b.p; p++ {
			prevCs[p] = kb.LoadShared(b.smemCost, kb.IAdd(rd0, kb.U32(uint32(p)*b.prevStride)))
		}
		d0 := kb.FSub(x, b.cbReg[0][k])
		var bestC, bestP ir.Val
		if b.fastMode {
			bestC, bestP = b.selectBestFast(k, x, prevCs, d0)
		} else {
			bestC, bestP = b.selectBestTree(k, x, prevCs, d0)
		}
		wrIdx := b.myState[k]
		if !rdIsHi {
			wrIdx = kb.IAdd(b.cS, b.myState[k])
		}
		kb.StoreShared(b.smemCost, wrIdx, bestC)
		if sub == 0 {
			w4[k] = bestP
		} else {
			w4[k] = kb.BitOr(w4[k], kb.Shl(bestP, kb.U32(sub*uint32(b.bits))))
		}
	}
	b.wgSync()
}

func (b *viterbiV2Builder) emitFlushHist(pass int, q ir.Val, w4 []ir.Val) {
	kb := b.kb
	if b.bits == 4 {
		isLo := kb.IEq(kb.BitAnd(q, kb.C1), kb.C0)
		doFlush := kb.LogNot(isLo)
		if pass == 0 {
			doFlush = kb.LogAnd(doFlush, kb.UGe(q, b.cHalfQ))
		}
		kb.IfElse(isLo, func() {
			for k := range b.statesPerLane {
				kb.StoreLocal(b.vHAcc[k], w4[k])
			}
		}, func() {
			kb.If(doFlush, func() {
				tWordBase := kb.Shl(kb.Shr(q, kb.C1), b.cSShift)
				for k := range b.statesPerLane {
					lo := kb.LoadLocal(b.vHAcc[k])
					full := kb.BitOr(lo, kb.Shl(w4[k], kb.C16))
					kb.StoreShared(b.smemHist, kb.IAdd(tWordBase, b.myState[k]), full)
				}
			})
		})
		return
	}
	qMod := kb.BitAnd(q, kb.C3)
	qShift := kb.Shl(qMod, kb.C3)
	isReset := kb.IEq(qMod, kb.C0)
	doFlush := kb.IEq(qMod, kb.C3)
	if pass == 0 {
		doFlush = kb.LogAnd(doFlush, kb.UGe(q, b.cHalfQ))
	}
	newHs := make([]ir.Val, b.statesPerLane)
	for k := range b.statesPerLane {
		prevH := kb.LoadLocal(b.vHAcc[k])
		baseH := kb.Select(isReset, kb.C0, prevH)
		newHs[k] = kb.BitOr(baseH, kb.Shl(w4[k], qShift))
		kb.StoreLocal(b.vHAcc[k], newHs[k])
	}
	kb.If(doFlush, func() {
		tWordBase := kb.Shl(kb.Shr(q, kb.C2), b.cSShift)
		for k := range b.statesPerLane {
			kb.StoreShared(b.smemHist, kb.IAdd(tWordBase, b.myState[k]), newHs[k])
		}
	})
}

func (b *viterbiV2Builder) emitPass0MinReduce() {
	kb := b.kb
	c0 := kb.LoadShared(b.smemCost, b.myState[0])
	kb.StoreLocal(b.vMinC, c0)
	kb.StoreLocal(b.vMinS, b.myState[0])
	for k := 1; k < b.statesPerLane; k++ {
		ck := kb.LoadShared(b.smemCost, b.myState[k])
		mc := kb.LoadLocal(b.vMinC)
		ms := kb.LoadLocal(b.vMinS)
		take := kb.FLt(ck, mc)
		kb.StoreLocal(b.vMinC, kb.Select(take, ck, mc))
		kb.StoreLocal(b.vMinS, kb.Select(take, b.myState[k], ms))
	}
	for _, sh := range []uint32{16, 8, 4, 2, 1} {
		cSh := kb.U32(sh)
		mc := kb.LoadLocal(b.vMinC)
		ms := kb.LoadLocal(b.vMinS)
		oc := kb.SubgroupShuffleXor(mc, cSh)
		os := kb.SubgroupShuffleXor(ms, cSh)
		take := kb.LogOr(kb.FLt(oc, mc), kb.LogAnd(kb.FEq(oc, mc), kb.ULt(os, ms)))
		kb.StoreLocal(b.vMinC, kb.Select(take, oc, mc))
		kb.StoreLocal(b.vMinS, kb.Select(take, os, ms))
	}
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreShared(b.smemCost, kb.IAdd(b.cS, b.subID), kb.LoadLocal(b.vMinC))
		kb.StoreShared(b.smemCost, kb.IAdd(b.cSNWaves, b.subID), kb.U32BitsToF32(kb.LoadLocal(b.vMinS)))
	})
	b.wgSync()
}

func (b *viterbiV2Builder) emitPass0Traceback() {
	kb := b.kb
	b.emitPass0MinReduce()
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		bestC := kb.LoadShared(b.smemCost, b.cS)
		bestS := kb.F32ToU32Bits(kb.LoadShared(b.smemCost, b.cSNWaves))
		for w := uint32(1); w < uint32(b.nWaves); w++ {
			oc := kb.LoadShared(b.smemCost, kb.U32(uint32(b.s)+w))
			os := kb.F32ToU32Bits(kb.LoadShared(b.smemCost, kb.U32(uint32(b.s+b.nWaves)+w)))
			take := kb.LogOr(kb.FLt(oc, bestC), kb.LogAnd(kb.FEq(oc, bestC), kb.ULt(os, bestS)))
			bestC = kb.Select(take, oc, bestC)
			bestS = kb.Select(take, os, bestS)
		}
		kb.StoreLocal(b.vCurS, bestS)
		kb.ForU32(kb.C0, b.cPass0TB, kb.C1, func(step ir.Val) {
			tIdx := kb.ISub(b.cPass0End, step)
			s := kb.LoadLocal(b.vCurS)
			hWord := kb.LoadShared(b.smemHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, b.stepDivShift), b.cSShift), s))
			hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, b.stepModMask), b.stepBitMul)), b.cPMask)
			nextS := kb.Shr(kb.IAdd(kb.Shl(hp, b.cSShift), s), b.cBits)
			kb.StoreLocal(b.vCurS, nextS)
		})
		kb.StoreShared(b.smemCost, b.cS, kb.U32BitsToF32(kb.LoadLocal(b.vCurS)))
	})
	b.wgSync()
}

func (b *viterbiV2Builder) emitPass1Traceback() {
	kb := b.kb
	b.wgSync()
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreLocal(b.vCurS, kb.LoadLocal(b.vSelSt))
		kb.StoreLocal(b.vPackWord, kb.C0)
		kb.ForU32(kb.C0, b.c128, kb.C1, func(dIdx ir.Val) {
			tIdx := kb.ISub(b.c127, dIdx)
			s := kb.LoadLocal(b.vCurS)
			hWord := kb.LoadShared(b.smemHist, kb.IAdd(kb.Shl(kb.Shr(tIdx, b.stepDivShift), b.cSShift), s))
			hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, b.stepModMask), b.stepBitMul)), b.cPMask)
			nextS := kb.Shr(kb.IAdd(kb.Shl(hp, b.cSShift), s), b.cBits)
			kb.StoreLocal(b.vCurS, nextS)

			sym := kb.BitAnd(s, b.cPMask)
			subIdx := kb.BitAnd(dIdx, b.stepModMask)
			pBase := kb.Select(kb.IEq(subIdx, kb.C0), kb.C0, kb.LoadLocal(b.vPackWord))
			pNew := kb.BitOr(pBase, kb.Shl(sym, kb.Shl(subIdx, b.stepBitMul)))
			kb.StoreLocal(b.vPackWord, pNew)
			kb.If(kb.IEq(subIdx, b.stepModMask), func() {
				kb.StoreShared(b.smemHist, kb.IAdd(b.cPackBase, kb.Shr(dIdx, b.stepDivShift)), pNew)
			})
		})
	})
	kb.WorkgroupBarrier()
}

func (b *viterbiV2Builder) emitWriteBack(pos, kvh, half, rowIdx ir.Val) {
	kb := b.kb
	kb.If(kb.ULt(b.lid, b.cNWordsHalf), func() {
		logPage := kb.Shr(pos, kb.C2)
		subCell := kb.BitAnd(pos, kb.C3)
		cInvalid := kb.U32(0xFFFFFFFF)
		cU64Zero := kb.U64(0)
		cSegShift := kb.U32(KVSysSegShift)
		cSegMask := kb.U32(KVSysSegMask)

		vp := kb.LoadU32(b.p2sAddr, logPage)
		kb.StoreLocal(b.vEffPage, vp)
		kb.StoreLocal(b.vEffCode, b.cacheCodeAddr)
		kb.StoreLocal(b.vEffSc, b.cacheScAddr)
		kb.If(kb.LogAnd(kb.IEq(vp, cInvalid), kb.INeU64(b.sysDirAddr, cU64Zero)), func() {
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.StoreLocal(b.vEffPage, kb.BitAnd(logPage, cSegMask))
			kb.StoreLocal(b.vEffCode, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, b.side)))
			kb.StoreLocal(b.vEffSc, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, kb.IAdd(kb.C2, b.side))))
		})
		effPage := kb.LoadLocal(b.vEffPage)
		effCode := kb.LoadLocal(b.vEffCode)
		effSc := kb.LoadLocal(b.vEffSc)

		cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)
		wordVal := kb.LoadShared(b.smemHist, kb.IAdd(b.cPackBase, b.lid))
		dstOff := kb.IAdd(kb.IAdd(kb.IMul(cellHead, kb.U32(b.nWordsHalf*2)), kb.IMul(half, b.cNWordsHalf)), b.lid)
		kb.StoreU32(effCode, dstOff, wordVal)

		kb.If(kb.LogAnd(kb.IEq(half, kb.C0), kb.IEq(b.lid, kb.C0)), func() {
			kb.StoreU32(effSc, cellHead, kb.LoadU32(b.resScU32, rowIdx))
		})
	})
}

func sealKVViterbiEncodeV2(bits int, fastMode bool) rdna4.KernelSpec {
	var b viterbiV2Builder
	b.initBuilder(bits, fastMode)
	kb := b.kb

	hasPers := kb.UGt(b.totalJobsPC, kb.C0)
	loopEnd := kb.Select(hasPers, b.totalJobsPC, kb.IAdd(b.wg, kb.C1))
	loopStep := kb.Select(hasPers, b.gridStridePC, kb.C1)

	kb.ForU32(b.wg, loopEnd, loopStep, func(job ir.Val) {
		half := kb.BitAnd(job, kb.C1)
		kvh := kb.BitAnd(kb.Shr(job, kb.C1), kb.C1)
		tokLocal := kb.Shr(job, kb.C2)
		pos := kb.IAdd(b.startTok, tokLocal)
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), b.side)
		srcV4Base := kb.IAdd(kb.Shl(rowIdx, kb.C6), kb.Shl(half, kb.C5))

		for pass := range 2 {
			b.initPass(pass)
			qLimit := kb.C32
			if pass == 0 {
				qLimit = b.cPass0Q
			}
			kb.ForU32(kb.C0, qLimit, kb.C1, func(q ir.Val) {
				var v4Off ir.Val
				if pass == 0 {
					v4Off = kb.BitAnd(kb.ISub(b.cHalfQm1, q), b.c31)
				} else {
					v4Off = kb.ISub(b.c31, q)
				}
				xV4 := kb.LoadVec4F32(b.resNormV4, kb.IAdd(srcV4Base, v4Off))
				w4 := make([]ir.Val, b.statesPerLane)
				for sub := range uint32(4) {
					b.emitForwardSub(sub, kb.Extract(xV4, 3-sub), w4)
				}
				b.emitFlushHist(pass, q, w4)
			})
			if pass == 0 {
				b.emitPass0Traceback()
			} else {
				b.emitPass1Traceback()
			}
		}

		b.emitWriteBack(pos, kvh, half, rowIdx)
		kb.If(hasPers, func() {
			b.wgSync()
		})
	})
	return kb.Build()
}
