package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SampleVerifyStage2Spec merges Stage-1 Top-K partials per token, runs exact Temperature/Softmax/Top-p,
// SplitMix64 PRNG, Leviathan/Chen rejection sampling, and </think> temperature-split truncation on GPU.
// Grid = (1, 1, 1), localX = 256.
func SampleVerifyStage2Spec(useF64Exp bool) rdna4.KernelSpec {
	const localX = 256
	suffix := "f32exp"
	if useF64Exp {
		suffix = "f64exp"
	}
	kb := NewKB(fmt.Sprintf("sample_verify_stage2_%s", suffix), localX, gpuSampleArgTypes, gpuSampleArgOffs)
	b := newSampleVerifyStage2Builder(kb, useF64Exp)
	b.emitSteps()
	b.emitWriteOut()
	return kb.Build()
}

type sampleVerifyStage2Builder struct {
	kb                                        *KB
	useF64Exp                                 bool
	smemV, smemI, smemCtrl, smemProbs         ir.SharedArray
	smemQID, smemQProb, smemQMeta             ir.SharedArray
	smemQDraftP, smemState, smemEmit          ir.SharedArray
	vValidK, vCut, vFound, vChosen            ir.LocalVar
	vAccepted, vOutTok, vDraftIdx, vLastOther ir.LocalVar
	vSum, vCum, vPDraft, vQVal                ir.LocalVar
	lid, partAddr, paramAddr, outAddr         ir.Val
	c24, c34, c64, c10U64, cZeroU64           ir.Val
	c256, c4096, cSent, cNegInf               ir.Val
	cF64Zero, cF64One, cResSalt               ir.Val
	temp, thinkTemp, topP, seed, startPos     ir.Val
	draftDistAddr, batchT, topK               ir.Val
	tokThinkStart, tokThinkEnd, draftDistStp  ir.Val
	hasThinkSplit, isSpec                     ir.Val
	totalParts, partIters, lid2, lastStep     ir.Val
}

func newSampleVerifyStage2Builder(kb *KB, useF64Exp bool) *sampleVerifyStage2Builder {
	smemV := kb.DeclareSharedF32(512)
	smemI := kb.DeclareSharedU32(512)
	smemCtrl := kb.DeclareSharedU32(4)
	smemProbs := kb.DeclareSharedF64(64)
	smemQID := kb.DeclareSharedU32(64)
	smemQProb := kb.DeclareSharedF64(64)
	smemQMeta := kb.DeclareSharedU32(2)
	smemQDraftP := kb.DeclareSharedF64(1)
	smemState := kb.DeclareSharedU32(8)
	smemEmit := kb.DeclareSharedU32(16)

	vValidK := kb.DeclareLocal(ir.TU32, kb.C0)
	vCut := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vChosen := kb.DeclareLocal(ir.TU32, kb.C0)
	vAccepted := kb.DeclareLocal(ir.TU32, kb.C0)
	vOutTok := kb.DeclareLocal(ir.TU32, kb.C0)
	vDraftIdx := kb.DeclareLocal(ir.TU32, kb.C0)
	vLastOther := kb.DeclareLocal(ir.TU32, kb.C0)
	vSum := kb.DeclareLocal(ir.TF64, kb.F64(0))
	vCum := kb.DeclareLocal(ir.TF64, kb.F64(0))
	vPDraft := kb.DeclareLocal(ir.TF64, kb.F64(0))
	vQVal := kb.DeclareLocal(ir.TF64, kb.F64(0))

	lid := kb.LocalIdx()
	partAddr := kb.ArgU64(1)
	paramAddr := kb.ArgU64(2)
	outAddr := kb.ArgU64(4)

	c17 := kb.U32(17)
	c18 := kb.U32(18)
	c19 := kb.U32(19)
	c20 := kb.U32(20)
	c21 := kb.U32(21)
	c22 := kb.U32(22)
	c23 := kb.U32(23)
	c24 := kb.U32(24)
	c34 := kb.U32(34)
	c64 := kb.U32(GPUSampleMaxTopK)
	c10U64 := kb.U64(10)
	cZeroU64 := kb.U64(0)
	c255 := kb.U32(255)
	c256 := kb.U32(256)
	c4096 := kb.U32(GPUSamplePartStride)
	cSent := kb.U32(0xFFFFFFFF)
	cNegInf := kb.F32(-3.4028234e38)
	cF64Zero := kb.F64(0.0)
	cF64One := kb.F64(1.0)
	cResSalt := kb.U64(0x517CC1B727220A95)

	temp := kb.LoadF64(paramAddr, kb.C0, ir.MemSystemScope)
	thinkTemp := kb.LoadF64(paramAddr, kb.C1, ir.MemSystemScope)
	topP := kb.LoadF64(paramAddr, kb.C2, ir.MemSystemScope)
	seed := kb.LoadU64(paramAddr, kb.C6, ir.MemSystemScope)
	startPos := kb.LoadU64(paramAddr, kb.C7, ir.MemSystemScope)
	draftDistAddr := kb.LoadU64(paramAddr, c20, ir.MemSystemScope)

	batchT := kb.LoadU32(paramAddr, c17, ir.MemSystemScope)
	topK := kb.LoadU32(paramAddr, c18, ir.MemSystemScope)
	flags := kb.LoadU32(paramAddr, c19, ir.MemSystemScope)
	tokThinkStart := kb.LoadU32(paramAddr, c21, ir.MemSystemScope)
	tokThinkEnd := kb.LoadU32(paramAddr, c22, ir.MemSystemScope)
	draftDistSteps := kb.LoadU32(paramAddr, c23, ir.MemSystemScope)

	hasThinkSplit := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	isSpec := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemState, kb.C0, kb.BitAnd(flags, kb.C1))
		kb.StoreShared(smemState, kb.C1, kb.C0)
		kb.StoreShared(smemState, kb.C2, kb.C0)
		kb.StoreShared(smemState, kb.C3, kb.C0)
		kb.StoreShared(smemState, kb.C4, kb.C0)
		kb.StoreShared(smemState, kb.C5, kb.C0)
		kb.StoreShared(smemState, kb.C6, kb.C0)
	})
	kb.WorkgroupBarrier()

	totalParts := kb.Shl(topK, kb.C6)
	partIters := kb.Shr(kb.IAdd(totalParts, c255), kb.C8)
	lid2 := kb.IAdd(lid, c256)
	lastStep := kb.ISub(batchT, kb.C1)
	return &sampleVerifyStage2Builder{
		kb: kb, useF64Exp: useF64Exp,
		smemV: smemV, smemI: smemI, smemCtrl: smemCtrl, smemProbs: smemProbs,
		smemQID: smemQID, smemQProb: smemQProb, smemQMeta: smemQMeta,
		smemQDraftP: smemQDraftP, smemState: smemState, smemEmit: smemEmit,
		vValidK: vValidK, vCut: vCut, vFound: vFound, vChosen: vChosen,
		vAccepted: vAccepted, vOutTok: vOutTok, vDraftIdx: vDraftIdx, vLastOther: vLastOther,
		vSum: vSum, vCum: vCum, vPDraft: vPDraft, vQVal: vQVal,
		lid: lid, partAddr: partAddr, paramAddr: paramAddr, outAddr: outAddr,
		c24: c24, c34: c34, c64: c64, c10U64: c10U64, cZeroU64: cZeroU64,
		c256: c256, c4096: c4096, cSent: cSent, cNegInf: cNegInf,
		cF64Zero: cF64Zero, cF64One: cF64One, cResSalt: cResSalt,
		temp: temp, thinkTemp: thinkTemp, topP: topP, seed: seed, startPos: startPos,
		draftDistAddr: draftDistAddr, batchT: batchT, topK: topK,
		tokThinkStart: tokThinkStart, tokThinkEnd: tokThinkEnd, draftDistStp: draftDistSteps,
		hasThinkSplit: hasThinkSplit, isSpec: isSpec,
		totalParts: totalParts, partIters: partIters, lid2: lid2, lastStep: lastStep,
	}
}

func (b *sampleVerifyStage2Builder) emitSteps() {
	kb := b.kb
	kb.ForU32(kb.C0, b.batchT, kb.C1, func(step ir.Val) {
		isDone := kb.LoadShared(b.smemState, kb.C1)
		kb.If(kb.IEq(isDone, kb.C0), func() {
			b.mergeStepPartials(step)
			curThink := kb.LoadShared(b.smemState, kb.C0)
			useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(b.thinkTemp, b.cF64Zero))
			effTemp := kb.Select(useThinkT, b.thinkTemp, b.temp)
			tempPos := kb.FGt64(effTemp, b.cF64Zero)
			b.emitProbsAndLoadQ(step, effTemp, tempPos)
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				b.emitStepDecision(step, curThink, effTemp)
			})
			kb.WorkgroupBarrier()
		})
	})
}

func (b *sampleVerifyStage2Builder) mergeStepPartials(step ir.Val) {
	kb := b.kb
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreShared(b.smemCtrl, kb.C0, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C1, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C3, b.cSent)
	})
	kb.WorkgroupBarrier()

	stepBase := kb.IMul(step, b.c4096)
	kb.ForU32(kb.C0, b.partIters, kb.C1, func(pIter ir.Val) {
		idx := kb.IAdd(kb.Shl(pIter, kb.C8), b.lid)
		hasTh := kb.LoadShared(b.smemCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadShared(b.smemCtrl, kb.C2))
		thI := kb.LoadShared(b.smemCtrl, kb.C3)
		kb.If(kb.ULt(idx, b.totalParts), func() {
			pairOff := kb.Shl(kb.IAdd(stepBase, idx), kb.C1)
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

func (b *sampleVerifyStage2Builder) padAndSort(curCnt ir.Val) {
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

func (b *sampleVerifyStage2Builder) emitProbsAndLoadQ(step, effTemp, tempPos ir.Val) {
	kb := b.kb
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
		hasStepQ := kb.LogAnd(b.isSpec, kb.LogAnd(kb.ULt(step, b.draftDistStp), kb.INeU64(b.draftDistAddr, b.cZeroU64)))
		kb.IfElse(hasStepQ, func() {
			stepQAddr := kb.IAddU64(b.draftDistAddr, kb.ShlU64(kb.U32ToU64(step), b.c10U64))
			rawQCnt := kb.LoadU32(stepQAddr, kb.C0, ir.MemSystemScope)
			qCnt := kb.Select(kb.UGt(rawQCnt, b.c64), b.c64, rawQCnt)
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				kb.StoreShared(b.smemQMeta, kb.C0, qCnt)
				kb.StoreShared(b.smemQDraftP, kb.C0, kb.LoadF64(stepQAddr, kb.C1, ir.MemSystemScope))
			})
			kb.If(kb.ULt(b.lid, qCnt), func() {
				kb.StoreShared(b.smemQID, b.lid, kb.LoadU32(stepQAddr, kb.IAdd(kb.C4, b.lid), ir.MemSystemScope))
				kb.StoreShared(b.smemQProb, b.lid, kb.LoadF64(stepQAddr, kb.IAdd(b.c34, b.lid), ir.MemSystemScope))
			})
		}, func() {
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				kb.StoreShared(b.smemQMeta, kb.C0, kb.C0)
				kb.StoreShared(b.smemQDraftP, kb.C0, b.cF64Zero)
			})
		})
	})
	kb.WorkgroupBarrier()
}

func (b *sampleVerifyStage2Builder) emitStepDecision(step, curThink, effTemp ir.Val) {
	kb := b.kb
	truncFlag := kb.LoadShared(b.smemState, kb.C5)
	isBonus := kb.LogOr(kb.LogNot(b.isSpec), kb.LogOr(kb.IEq(step, b.lastStep), kb.INe(truncFlag, kb.C0)))
	posU64 := kb.IAddU64(b.startPos, kb.U32ToU64(step))

	kb.IfElse(kb.FLe64(effTemp, b.cF64Zero), func() {
		bestTok := kb.LoadShared(b.smemI, kb.C0)
		kb.StoreLocal(b.vOutTok, bestTok)
		kb.IfElse(isBonus, func() {
			kb.StoreLocal(b.vAccepted, kb.C1)
		}, func() {
			draftTok := kb.LoadU32(b.paramAddr, kb.IAdd(b.c24, step), ir.MemSystemScope)
			kb.StoreLocal(b.vAccepted, kb.Select(kb.IEq(bestTok, draftTok), kb.C1, kb.C0))
		})
	}, func() {
		b.emitStochasticDecision(step, isBonus, posU64)
	})

	outTok := kb.LoadLocal(b.vOutTok)
	acc := kb.LoadLocal(b.vAccepted)
	kb.StoreShared(b.smemEmit, step, outTok)
	kb.StoreShared(b.smemState, kb.C6, kb.IAdd(step, kb.C1))
	prevThink := curThink
	nextThink := kb.Select(kb.IEq(outTok, b.tokThinkStart), kb.C1,
		kb.Select(kb.IEq(outTok, b.tokThinkEnd), kb.C0, prevThink))
	kb.StoreShared(b.smemState, kb.C0, nextThink)

	finishNow := kb.LogOr(isBonus, kb.IEq(acc, kb.C0))
	kb.IfElse(finishNow, func() {
		kb.StoreShared(b.smemState, kb.C2, kb.IAdd(step, kb.C1))
		kb.StoreShared(b.smemState, kb.C3, step)
		kb.StoreShared(b.smemState, kb.C4, outTok)
		kb.StoreShared(b.smemState, kb.C1, kb.C1)
	}, func() {
		hitThinkBoundary := kb.LogAnd(b.hasThinkSplit, kb.LogAnd(kb.INe(prevThink, kb.C0), kb.IEq(outTok, b.tokThinkEnd)))
		kb.If(hitThinkBoundary, func() { kb.StoreShared(b.smemState, kb.C5, kb.C1) })
	})
}

func (b *sampleVerifyStage2Builder) emitStochasticDecision(step, isBonus, posU64 ir.Val) {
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
	u1 := emitSplitMix64Uniform(kb, b.seed, posU64)
	kb.IfElse(isBonus, func() {
		kb.StoreLocal(b.vCum, b.cF64Zero)
		kb.StoreLocal(b.vFound, kb.C0)
		kb.StoreLocal(b.vChosen, kb.LoadShared(b.smemI, kb.ISub(cutVal, kb.C1)))
		kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
			kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
				na := kb.FAdd64(kb.LoadLocal(b.vCum), kb.LoadShared(b.smemProbs, j))
				kb.StoreLocal(b.vCum, na)
				kb.If(kb.FLt64(u1, na), func() {
					kb.StoreLocal(b.vChosen, kb.LoadShared(b.smemI, j))
					kb.StoreLocal(b.vFound, kb.C1)
				})
			})
		})
		kb.StoreLocal(b.vAccepted, kb.C1)
		kb.StoreLocal(b.vOutTok, kb.LoadLocal(b.vChosen))
	}, func() {
		b.emitRejectSample(step, cutVal, u1, posU64)
	})
}

func (b *sampleVerifyStage2Builder) emitRejectSample(step, cutVal, u1, posU64 ir.Val) {
	kb := b.kb
	draftTok := kb.LoadU32(b.paramAddr, kb.IAdd(b.c24, step), ir.MemSystemScope)
	kb.StoreLocal(b.vPDraft, b.cF64Zero)
	kb.StoreLocal(b.vDraftIdx, b.cSent)
	kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
		kb.If(kb.IEq(kb.LoadShared(b.smemI, j), draftTok), func() {
			kb.StoreLocal(b.vPDraft, kb.LoadShared(b.smemProbs, j))
			kb.StoreLocal(b.vDraftIdx, j)
		})
	})
	pDraft := kb.LoadLocal(b.vPDraft)
	qCnt := kb.LoadShared(b.smemQMeta, kb.C0)
	qDraftP := kb.LoadShared(b.smemQDraftP, kb.C0)
	useFullDist := kb.LogAnd(kb.UGt(qCnt, kb.C0), kb.FGt64(qDraftP, b.cF64Zero))
	kb.IfElse(useFullDist, func() {
		b.emitRejectFullDist(verifyRejectArgs{cutVal, u1, posU64, draftTok, pDraft}, qCnt, qDraftP)
	}, func() {
		b.emitRejectSimple(cutVal, u1, posU64, draftTok, pDraft)
	})
}

type verifyRejectArgs struct {
	cutVal, u1, posU64, draftTok, pDraft ir.Val
}

func (b *sampleVerifyStage2Builder) emitRejectFullDist(a verifyRejectArgs, qCnt, qDraftP ir.Val) {
	kb := b.kb
	cutVal, u1, posU64, draftTok, pDraft := a.cutVal, a.u1, a.posU64, a.draftTok, a.pDraft
	accFull := kb.LogOr(kb.FGe64(pDraft, qDraftP), kb.FLt64(kb.FMul64(u1, qDraftP), pDraft))
	kb.IfElse(accFull, func() {
		kb.StoreLocal(b.vAccepted, kb.C1)
		kb.StoreLocal(b.vOutTok, draftTok)
	}, func() {
		kb.StoreLocal(b.vSum, b.cF64Zero)
		firstTok := kb.LoadShared(b.smemI, kb.C0)
		kb.StoreLocal(b.vLastOther, firstTok)
		kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
			idj := kb.LoadShared(b.smemI, j)
			pj := kb.LoadShared(b.smemProbs, j)
			kb.StoreLocal(b.vQVal, b.cF64Zero)
			kb.ForU32(kb.C0, qCnt, kb.C1, func(k ir.Val) {
				kb.If(kb.IEq(kb.LoadShared(b.smemQID, k), idj), func() {
					kb.StoreLocal(b.vQVal, kb.LoadShared(b.smemQProb, k))
				})
			})
			diff := kb.FSub64(pj, kb.LoadLocal(b.vQVal))
			rj := kb.Select(kb.FGt64(diff, b.cF64Zero), diff, b.cF64Zero)
			kb.StoreShared(b.smemProbs, j, rj)
			kb.If(kb.FGt64(rj, b.cF64Zero), func() {
				kb.StoreLocal(b.vSum, kb.FAdd64(kb.LoadLocal(b.vSum), rj))
				kb.StoreLocal(b.vLastOther, idj)
			})
		})
		remSum := kb.LoadLocal(b.vSum)
		kb.IfElse(kb.FLe64(remSum, b.cF64Zero), func() {
			kb.StoreLocal(b.vAccepted, kb.C1)
			kb.StoreLocal(b.vOutTok, draftTok)
		}, func() {
			uRes := emitSplitMix64Uniform(kb, kb.BitXorU64(b.seed, b.cResSalt), posU64)
			target := kb.FMul64(uRes, remSum)
			kb.StoreLocal(b.vCum, b.cF64Zero)
			kb.StoreLocal(b.vFound, kb.C0)
			kb.StoreLocal(b.vChosen, kb.LoadLocal(b.vLastOther))
			kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
				rj := kb.LoadShared(b.smemProbs, j)
				kb.If(kb.LogAnd(kb.FGt64(rj, b.cF64Zero), kb.IEq(kb.LoadLocal(b.vFound), kb.C0)), func() {
					na := kb.FAdd64(kb.LoadLocal(b.vCum), rj)
					kb.StoreLocal(b.vCum, na)
					kb.If(kb.FLt64(target, na), func() {
						kb.StoreLocal(b.vChosen, kb.LoadShared(b.smemI, j))
						kb.StoreLocal(b.vFound, kb.C1)
					})
				})
			})
			kb.StoreLocal(b.vAccepted, kb.C0)
			kb.StoreLocal(b.vOutTok, kb.LoadLocal(b.vChosen))
		})
	})
}

func (b *sampleVerifyStage2Builder) emitRejectSimple(cutVal, u1, posU64, draftTok, pDraft ir.Val) {
	kb := b.kb
	accCond := kb.LogOr(kb.FGe64(pDraft, b.cF64One), kb.FLt64(u1, pDraft))
	kb.IfElse(accCond, func() {
		kb.StoreLocal(b.vAccepted, kb.C1)
		kb.StoreLocal(b.vOutTok, draftTok)
	}, func() {
		remSum := kb.FSub64(b.cF64One, pDraft)
		kb.IfElse(kb.FLe64(remSum, b.cF64Zero), func() {
			kb.StoreLocal(b.vAccepted, kb.C1)
			kb.StoreLocal(b.vOutTok, draftTok)
		}, func() {
			uRes := emitSplitMix64Uniform(kb, kb.BitXorU64(b.seed, b.cResSalt), posU64)
			target := kb.FMul64(uRes, remSum)
			dIdx := kb.LoadLocal(b.vDraftIdx)
			firstTok := kb.LoadShared(b.smemI, kb.C0)
			kb.StoreLocal(b.vCum, b.cF64Zero)
			kb.StoreLocal(b.vFound, kb.C0)
			kb.StoreLocal(b.vLastOther, firstTok)
			kb.StoreLocal(b.vChosen, firstTok)
			kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
				kb.If(kb.INe(j, dIdx), func() {
					idj := kb.LoadShared(b.smemI, j)
					kb.StoreLocal(b.vLastOther, idj)
					kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
						na := kb.FAdd64(kb.LoadLocal(b.vCum), kb.LoadShared(b.smemProbs, j))
						kb.StoreLocal(b.vCum, na)
						kb.If(kb.FLt64(target, na), func() {
							kb.StoreLocal(b.vChosen, idj)
							kb.StoreLocal(b.vFound, kb.C1)
						})
					})
				})
			})
			kb.If(kb.IEq(kb.LoadLocal(b.vFound), kb.C0), func() {
				kb.StoreLocal(b.vChosen, kb.LoadLocal(b.vLastOther))
			})
			kb.StoreLocal(b.vAccepted, kb.C0)
			kb.StoreLocal(b.vOutTok, kb.LoadLocal(b.vChosen))
		})
	})
}

func (b *sampleVerifyStage2Builder) emitWriteOut() {
	kb := b.kb
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		commitCnt := kb.LoadShared(b.smemState, kb.C2)
		lastRIdx := kb.LoadShared(b.smemState, kb.C3)
		nextBase := kb.LoadShared(b.smemState, kb.C4)
		endThink := kb.BitAnd(kb.LoadShared(b.smemState, kb.C0), kb.C1)
		truncEnd := kb.BitAnd(kb.LoadShared(b.smemState, kb.C5), kb.C1)
		outFlags := kb.BitOr(endThink, kb.Shl(truncEnd, kb.C1))
		emitCnt := kb.LoadShared(b.smemState, kb.C6)

		kb.StoreU32(b.outAddr, kb.C0, commitCnt, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C1, lastRIdx, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C2, nextBase, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C3, outFlags, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C4, emitCnt, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C5, kb.C0, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C6, kb.C0, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C7, kb.C0, ir.MemSystemScope)
		kb.ForU32(kb.C0, emitCnt, kb.C1, func(j ir.Val) {
			kb.StoreU32(b.outAddr, kb.IAdd(kb.C8, j), kb.LoadShared(b.smemEmit, j), ir.MemSystemScope)
		})
		kb.MemoryBarrier()
	})
}
