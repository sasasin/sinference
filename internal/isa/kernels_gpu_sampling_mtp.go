package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MTPSampleStage2GateSpec merges 64xTopK Stage-1 partials for one MTP step, samples draft d ~ q(x),
// writes DraftDistStep, and updates GPU early-stop indirect dispatch gates.
// Grid = (1, 1, 1), localX = 256.
func MTPSampleStage2GateSpec(useF64Exp bool) rdna4.KernelSpec {
	const localX = 256
	suffix := "f32exp"
	if useF64Exp {
		suffix = "f64exp"
	}
	kb := NewKB(fmt.Sprintf("mtp_sample_stage2_gate_%s", suffix), localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68})
	b := newMTPSampleStage2GateBuilder(kb, useF64Exp)
	b.mergePartials()
	b.emitProbsAndSample()
	b.emitDistAndGate()
	return kb.Build()
}

type mtpSampleStage2GateBuilder struct {
	kb                                         *KB
	useF64Exp                                  bool
	smemV, smemI, smemCtrl, smemProbs          ir.SharedArray
	smemMeta                                   ir.SharedArray
	vValidK, vCut, vFound, vChosenRank         ir.LocalVar
	vFullID, vStepConf, vSum, vCum             ir.LocalVar
	lid, partAddr, vocabMapAddr, outAddr       ir.Val
	outHdrAddr, distOutAddr, ctrlAddr, cfgAddr ir.Val
	stepIdx, isLast                            ir.Val
	c34, c256, cSent, cNegInf                  ir.Val
	cF64Zero, cF64One, cDraftSalt              ir.Val
	temp, thinkTemp, topP, seed, startPos      ir.Val
	topK, tokThinkStart, tokThinkEnd           ir.Val
	hasVocabMap, hasOutHdr, hasDistOut         ir.Val
	hasCtrl, hasCfg, isStep0                   ir.Val
	totalParts, partIters, lid2                ir.Val
}

func newMTPSampleStage2GateBuilder(kb *KB, useF64Exp bool) *mtpSampleStage2GateBuilder {
	smemV := kb.DeclareSharedF32(512)
	smemI := kb.DeclareSharedU32(512)
	smemCtrl := kb.DeclareSharedU32(4)
	smemProbs := kb.DeclareSharedF64(64)
	smemMeta := kb.DeclareSharedU32(4)

	vValidK := kb.DeclareLocal(ir.TU32, kb.C0)
	vCut := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vChosenRank := kb.DeclareLocal(ir.TU32, kb.C0)
	vFullID := kb.DeclareLocal(ir.TU32, kb.C0)
	vStepConf := kb.DeclareLocal(ir.TF32, kb.CF0)
	vSum := kb.DeclareLocal(ir.TF64, kb.F64(0))
	vCum := kb.DeclareLocal(ir.TF64, kb.F64(0))

	lid := kb.LocalIdx()
	partAddr := kb.ArgU64(0)
	paramAddr := kb.ArgU64(1)
	vocabMapAddr := kb.ArgU64(2)
	outAddr := kb.ArgU64(3)
	outHdrAddr := kb.ArgU64(4)
	distOutAddr := kb.ArgU64(5)
	ctrlAddr := kb.ArgU64(6)
	cfgAddr := kb.ArgU64(7)
	stepIdx := kb.ArgU32(8)
	isLast := kb.ArgU32(9)

	c18 := kb.U32(18)
	c19 := kb.U32(19)
	c21 := kb.U32(21)
	c22 := kb.U32(22)
	c34 := kb.U32(34)
	c255 := kb.U32(255)
	c256 := kb.U32(256)
	cSent := kb.U32(0xFFFFFFFF)
	cNegInf := kb.F32(-3.4028234e38)
	cF64Zero := kb.F64(0.0)
	cF64One := kb.F64(1.0)
	cZeroU64 := kb.U64(0)
	cDraftSalt := kb.U64(GPUSampleDraftSalt)

	temp := kb.LoadF64(paramAddr, kb.C0, ir.MemSystemScope)
	thinkTemp := kb.LoadF64(paramAddr, kb.C1, ir.MemSystemScope)
	topP := kb.LoadF64(paramAddr, kb.C2, ir.MemSystemScope)
	seed := kb.LoadU64(paramAddr, kb.C6, ir.MemSystemScope)
	startPos := kb.LoadU64(paramAddr, kb.C7, ir.MemSystemScope)

	topK := kb.LoadU32(paramAddr, c18, ir.MemSystemScope)
	flags := kb.LoadU32(paramAddr, c19, ir.MemSystemScope)
	tokThinkStart := kb.LoadU32(paramAddr, c21, ir.MemSystemScope)
	tokThinkEnd := kb.LoadU32(paramAddr, c22, ir.MemSystemScope)

	hasVocabMap := kb.INeU64(vocabMapAddr, cZeroU64)
	hasOutHdr := kb.INeU64(outHdrAddr, cZeroU64)
	hasDistOut := kb.INeU64(distOutAddr, cZeroU64)
	hasCtrl := kb.INeU64(ctrlAddr, cZeroU64)
	hasCfg := kb.INeU64(cfgAddr, cZeroU64)
	isStep0 := kb.IEq(stepIdx, kb.C0)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemCtrl, kb.C0, kb.C0)
		kb.StoreShared(smemCtrl, kb.C1, kb.C0)
		kb.StoreShared(smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(smemCtrl, kb.C3, cSent)
		kb.StoreShared(smemMeta, kb.C2, kb.BitAnd(flags, kb.C1))
		kb.If(kb.LogAnd(kb.LogNot(isStep0), hasCtrl), func() {
			kb.StoreShared(smemMeta, kb.C2, kb.LoadU32(ctrlAddr, kb.C3, ir.MemDeviceScope))
		})
	})
	kb.WorkgroupBarrier()

	totalParts := kb.Shl(topK, kb.C6)
	partIters := kb.Shr(kb.IAdd(totalParts, c255), kb.C8)
	lid2 := kb.IAdd(lid, c256)
	return &mtpSampleStage2GateBuilder{
		kb: kb, useF64Exp: useF64Exp,
		smemV: smemV, smemI: smemI, smemCtrl: smemCtrl, smemProbs: smemProbs, smemMeta: smemMeta,
		vValidK: vValidK, vCut: vCut, vFound: vFound, vChosenRank: vChosenRank,
		vFullID: vFullID, vStepConf: vStepConf, vSum: vSum, vCum: vCum,
		lid: lid, partAddr: partAddr, vocabMapAddr: vocabMapAddr, outAddr: outAddr,
		outHdrAddr: outHdrAddr, distOutAddr: distOutAddr, ctrlAddr: ctrlAddr, cfgAddr: cfgAddr,
		stepIdx: stepIdx, isLast: isLast,
		c34: c34, c256: c256, cSent: cSent, cNegInf: cNegInf,
		cF64Zero: cF64Zero, cF64One: cF64One, cDraftSalt: cDraftSalt,
		temp: temp, thinkTemp: thinkTemp, topP: topP, seed: seed, startPos: startPos,
		topK: topK, tokThinkStart: tokThinkStart, tokThinkEnd: tokThinkEnd,
		hasVocabMap: hasVocabMap, hasOutHdr: hasOutHdr, hasDistOut: hasDistOut,
		hasCtrl: hasCtrl, hasCfg: hasCfg, isStep0: isStep0,
		totalParts: totalParts, partIters: partIters, lid2: lid2,
	}
}

func (b *mtpSampleStage2GateBuilder) padAndSort(curCnt ir.Val) {
	kb := b.kb
	kb.If(kb.UGe(b.lid, curCnt), func() {
		kb.StoreShared(b.smemV, b.lid, b.cNegInf)
		kb.StoreShared(b.smemI, b.lid, b.cSent)
	})
	kb.If(kb.UGe(b.lid2, curCnt), func() {
		kb.StoreShared(b.smemV, b.lid2, b.cNegInf)
		kb.StoreShared(b.smemI, b.lid2, b.cSent)
	})
	kb.WorkgroupBarrier()
	emitBitonicSort512Desc(kb, b.lid, b.smemV, b.smemI)
}

func (b *mtpSampleStage2GateBuilder) mergePartials() {
	kb := b.kb
	kb.ForU32(kb.C0, b.partIters, kb.C1, func(pIter ir.Val) {
		idx := kb.IAdd(kb.Shl(pIter, kb.C8), b.lid)
		hasTh := kb.LoadShared(b.smemCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadShared(b.smemCtrl, kb.C2))
		thI := kb.LoadShared(b.smemCtrl, kb.C3)
		kb.If(kb.ULt(idx, b.totalParts), func() {
			pairOff := kb.Shl(idx, kb.C1)
			v := kb.LoadF32(b.partAddr, pairOff)
			id := kb.LoadU32(b.partAddr, kb.IAdd(pairOff, kb.C1))
			valid := kb.INe(id, b.cSent)
			passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(id, thI))))
			kb.If(kb.LogAnd(valid, passTh), func() {
				pos := kb.AtomicAddSharedU32(b.smemCtrl, kb.C0, kb.C1)
				kb.StoreShared(b.smemV, pos, v)
				kb.StoreShared(b.smemI, pos, id)
			})
		})
		kb.WorkgroupBarrier()
		curCnt := kb.LoadShared(b.smemCtrl, kb.C0)
		kb.If(kb.UGe(curCnt, b.c256), func() {
			b.padAndSort(curCnt)
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				kLast := kb.ISub(b.topK, kb.C1)
				lastI := kb.LoadShared(b.smemI, kLast)
				kb.StoreShared(b.smemCtrl, kb.C0, b.topK)
				kb.If(kb.INe(lastI, b.cSent), func() {
					kb.StoreShared(b.smemCtrl, kb.C1, kb.C1)
					kb.StoreShared(b.smemCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadShared(b.smemV, kLast)))
					kb.StoreShared(b.smemCtrl, kb.C3, lastI)
				})
			})
			kb.WorkgroupBarrier()
		})
	})
	b.padAndSort(kb.LoadShared(b.smemCtrl, kb.C0))
}

func (b *mtpSampleStage2GateBuilder) emitProbsAndSample() {
	kb := b.kb
	curThink := kb.LoadShared(b.smemMeta, kb.C2)
	useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(b.thinkTemp, b.cF64Zero))
	effTemp := kb.Select(useThinkT, b.thinkTemp, b.temp)
	tempPos := kb.FGt64(effTemp, b.cF64Zero)

	kb.If(tempPos, func() {
		maxV64 := kb.F32ToF64(kb.LoadShared(b.smemV, kb.C0))
		invT := kb.FDiv64(b.cF64One, effTemp)
		kb.If(kb.ULt(b.lid, b.topK), func() {
			id := kb.LoadShared(b.smemI, b.lid)
			kb.IfElse(kb.INe(id, b.cSent), func() {
				x := kb.FMul64(kb.FSub64(kb.F32ToF64(kb.LoadShared(b.smemV, b.lid)), maxV64), invT)
				var p ir.Val
				if b.useF64Exp {
					p = emitExpF64NonPos(kb, x)
				} else {
					p = kb.F32ToF64(kb.Exp(kb.F64ToF32(x)))
				}
				kb.StoreShared(b.smemProbs, b.lid, p)
			}, func() {
				kb.StoreShared(b.smemProbs, b.lid, b.cF64Zero)
			})
		})
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.IfElse(kb.FLe64(effTemp, b.cF64Zero), b.emitGreedyDraft, b.emitStochasticDraft)
		b.emitUpdateCtrl(curThink)
	})
	kb.WorkgroupBarrier()
}

func (b *mtpSampleStage2GateBuilder) emitGreedyDraft() {
	kb := b.kb
	bestDraftIdx := kb.LoadShared(b.smemI, kb.C0)
	kb.StoreLocal(b.vFullID, bestDraftIdx)
	kb.If(b.hasVocabMap, func() {
		kb.StoreLocal(b.vFullID, kb.LoadU32(b.vocabMapAddr, bestDraftIdx))
	})
	kb.StoreU32(b.outAddr, kb.C0, bestDraftIdx, ir.MemSystemScope)
	kb.StoreF32(b.outAddr, kb.C1, kb.CF1, ir.MemSystemScope)
	kb.If(b.hasDistOut, func() {
		kb.StoreU32(b.distOutAddr, kb.C0, kb.C0, ir.MemSystemScope)
		kb.StoreU32(b.distOutAddr, kb.C1, kb.LoadLocal(b.vFullID), ir.MemSystemScope)
		kb.StoreF64(b.distOutAddr, kb.C1, b.cF64One, ir.MemSystemScope)
	})
	kb.StoreShared(b.smemMeta, kb.C0, kb.C0)
	kb.StoreLocal(b.vStepConf, kb.CF1)
}

func (b *mtpSampleStage2GateBuilder) emitStochasticDraft() {
	kb := b.kb
	kb.StoreLocal(b.vValidK, kb.C0)
	kb.StoreLocal(b.vSum, b.cF64Zero)
	kb.ForU32(kb.C0, b.topK, kb.C1, func(j ir.Val) {
		idj := kb.LoadShared(b.smemI, j)
		kb.If(kb.INe(idj, b.cSent), func() {
			kb.StoreLocal(b.vValidK, kb.IAdd(j, kb.C1))
			kb.StoreLocal(b.vSum, kb.FAdd64(kb.LoadLocal(b.vSum), kb.LoadShared(b.smemProbs, j)))
		})
	})
	validK := kb.LoadLocal(b.vValidK)
	sumExp := kb.LoadLocal(b.vSum)
	kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
		kb.StoreShared(b.smemProbs, j, kb.FDiv64(kb.LoadShared(b.smemProbs, j), sumExp))
	})

	kb.StoreLocal(b.vCut, validK)
	applyP := kb.LogAnd(kb.FGt64(b.topP, b.cF64Zero), kb.FLt64(b.topP, b.cF64One))
	kb.If(applyP, func() {
		kb.StoreLocal(b.vCum, b.cF64Zero)
		kb.StoreLocal(b.vFound, kb.C0)
		kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
			kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
				nc := kb.FAdd64(kb.LoadLocal(b.vCum), kb.LoadShared(b.smemProbs, j))
				kb.StoreLocal(b.vCum, nc)
				kb.If(kb.FGe64(nc, b.topP), func() {
					kb.StoreLocal(b.vCut, kb.IAdd(j, kb.C1))
					kb.StoreLocal(b.vFound, kb.C1)
				})
			})
		})
		cutVal := kb.LoadLocal(b.vCut)
		kb.StoreLocal(b.vSum, b.cF64Zero)
		kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
			kb.StoreLocal(b.vSum, kb.FAdd64(kb.LoadLocal(b.vSum), kb.LoadShared(b.smemProbs, j)))
		})
		sumCut := kb.LoadLocal(b.vSum)
		kb.If(kb.FGt64(sumCut, b.cF64Zero), func() {
			kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
				kb.StoreShared(b.smemProbs, j, kb.FDiv64(kb.LoadShared(b.smemProbs, j), sumCut))
			})
		})
	})

	cutVal := kb.LoadLocal(b.vCut)
	posU64 := kb.IAddU64(b.startPos, kb.U32ToU64(b.stepIdx))
	uDraft := emitSplitMix64Uniform(kb, kb.BitXorU64(b.seed, b.cDraftSalt), posU64)
	kb.StoreLocal(b.vCum, b.cF64Zero)
	kb.StoreLocal(b.vFound, kb.C0)
	kb.StoreLocal(b.vChosenRank, kb.ISub(cutVal, kb.C1))
	kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
		kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
			na := kb.FAdd64(kb.LoadLocal(b.vCum), kb.LoadShared(b.smemProbs, j))
			kb.StoreLocal(b.vCum, na)
			kb.If(kb.FLt64(uDraft, na), func() {
				kb.StoreLocal(b.vChosenRank, j)
				kb.StoreLocal(b.vFound, kb.C1)
			})
		})
	})
	cRank := kb.LoadLocal(b.vChosenRank)
	cDraftIdx := kb.LoadShared(b.smemI, cRank)
	cProb := kb.LoadShared(b.smemProbs, cRank)
	kb.StoreLocal(b.vFullID, cDraftIdx)
	kb.If(b.hasVocabMap, func() {
		kb.StoreLocal(b.vFullID, kb.LoadU32(b.vocabMapAddr, cDraftIdx))
	})
	kb.StoreU32(b.outAddr, kb.C0, cDraftIdx, ir.MemSystemScope)
	kb.StoreF32(b.outAddr, kb.C1, kb.F64ToF32(cProb), ir.MemSystemScope)
	kb.If(b.hasDistOut, func() {
		kb.StoreU32(b.distOutAddr, kb.C0, cutVal, ir.MemSystemScope)
		kb.StoreU32(b.distOutAddr, kb.C1, kb.LoadLocal(b.vFullID), ir.MemSystemScope)
		kb.StoreF64(b.distOutAddr, kb.C1, cProb, ir.MemSystemScope)
	})
	kb.StoreShared(b.smemMeta, kb.C0, cutVal)
	kb.StoreLocal(b.vStepConf, kb.F64ToF32(kb.LoadShared(b.smemProbs, kb.C0)))
}

func (b *mtpSampleStage2GateBuilder) emitUpdateCtrl(curThink ir.Val) {
	kb := b.kb
	fullTok := kb.LoadLocal(b.vFullID)
	nextThink := kb.Select(kb.IEq(fullTok, b.tokThinkStart), kb.C1,
		kb.Select(kb.IEq(fullTok, b.tokThinkEnd), kb.C0, curThink))
	kb.StoreShared(b.smemMeta, kb.C1, kb.C0)
	kb.If(b.hasCtrl, func() {
		prevCum := kb.Select(b.isStep0, kb.CF1, kb.LoadF32(b.ctrlAddr, kb.C0, ir.MemDeviceScope))
		newCum := kb.FMul(prevCum, kb.LoadLocal(b.vStepConf))
		activeSteps := kb.IAdd(b.stepIdx, kb.C1)
		kb.StoreF32(b.ctrlAddr, kb.C0, newCum, ir.MemDeviceScope)
		kb.StoreU32(b.ctrlAddr, kb.C1, activeSteps, ir.MemDeviceScope)
		kb.StoreU32(b.ctrlAddr, kb.C3, nextThink, ir.MemDeviceScope)
		kb.StoreU32(b.ctrlAddr, kb.U32(255), kb.C1, ir.MemSystemScope)
		kb.If(b.hasCfg, func() {
			minCum := kb.LoadF32(b.cfgAddr, kb.C0, ir.MemSystemScope)
			stopU32 := kb.Select(kb.FLt(newCum, minCum), kb.C1, kb.C0)
			kb.StoreU32(b.ctrlAddr, kb.C2, stopU32, ir.MemDeviceScope)
			kb.StoreU32(b.ctrlAddr, kb.U32(255), kb.Select(kb.IEq(stopU32, kb.C0), kb.C1, kb.C0), ir.MemSystemScope)
			kb.StoreShared(b.smemMeta, kb.C1, stopU32)
		})
		kb.If(b.hasOutHdr, func() {
			kb.StoreU32(b.outHdrAddr, kb.C0, activeSteps, ir.MemSystemScope)
			kb.StoreF32(b.outHdrAddr, kb.C1, newCum, ir.MemSystemScope)
		})
	})
}

func (b *mtpSampleStage2GateBuilder) emitDistAndGate() {
	kb := b.kb
	cutVal := kb.LoadShared(b.smemMeta, kb.C0)
	kb.If(kb.LogAnd(b.hasDistOut, kb.ULt(b.lid, cutVal)), func() {
		dIdx := kb.LoadShared(b.smemI, b.lid)
		kb.StoreLocal(b.vFullID, dIdx)
		kb.If(b.hasVocabMap, func() {
			kb.StoreLocal(b.vFullID, kb.LoadU32(b.vocabMapAddr, dIdx))
		})
		kb.StoreU32(b.distOutAddr, kb.IAdd(kb.C4, b.lid), kb.LoadLocal(b.vFullID), ir.MemSystemScope)
		kb.StoreF64(b.distOutAddr, kb.IAdd(b.c34, b.lid), kb.LoadShared(b.smemProbs, b.lid), ir.MemSystemScope)
	})
	kb.If(kb.LogAnd(kb.IEq(b.isLast, kb.C0), kb.LogAnd(b.hasCtrl, b.hasCfg)), func() {
		numSlots := kb.LoadU32(b.cfgAddr, kb.C1, ir.MemSystemScope)
		stopFlag := kb.LoadShared(b.smemMeta, kb.C1)
		kb.If(kb.ULt(b.lid, numSlots), func() {
			slotOff := kb.IAdd(kb.C4, kb.IMul(b.lid, kb.C3))
			kb.If(kb.INe(stopFlag, kb.C0), func() {
				kb.StoreU32(b.ctrlAddr, slotOff, kb.C0, ir.MemDeviceScope)
				kb.StoreU32(b.ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.C0, ir.MemDeviceScope)
				kb.StoreU32(b.ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.C0, ir.MemDeviceScope)
			})
			kb.If(kb.LogAnd(b.isStep0, kb.IEq(stopFlag, kb.C0)), func() {
				kb.StoreU32(b.ctrlAddr, slotOff, kb.LoadU32(b.cfgAddr, slotOff, ir.MemSystemScope), ir.MemDeviceScope)
				kb.StoreU32(b.ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.LoadU32(b.cfgAddr, kb.IAdd(slotOff, kb.C1), ir.MemSystemScope), ir.MemDeviceScope)
				kb.StoreU32(b.ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.LoadU32(b.cfgAddr, kb.IAdd(slotOff, kb.C2), ir.MemSystemScope), ir.MemDeviceScope)
			})
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(b.lid, kb.C0), func() { kb.MemoryBarrier() })
}
