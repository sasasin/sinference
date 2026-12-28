package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GPU sampling & stochastic speculative verification constants and ABI structs.
const (
	GPUSampleMaxTopK      = 64
	GPUSampleStage1WGs    = 64
	GPUSamplePartStride   = GPUSampleStage1WGs * GPUSampleMaxTopK // 4096 (val,id) pairs per batch token
	GPUSampleMaxPenalties = 16384

	GPUSampleFlagInThinking        uint32 = 1 << 0
	GPUSampleFlagHasThinkTempSplit uint32 = 1 << 1
	GPUSampleFlagHasPenalties      uint32 = 1 << 2
	GPUSampleFlagIsSpeculative     uint32 = 1 << 3

	GPUSampleOutFlagEndThinking         uint32 = 1 << 0
	GPUSampleOutFlagTruncatedAtThinkEnd uint32 = 1 << 1

	DraftDistStepBytes = 1024
	GPUSampleDraftSalt = uint64(0xD1B54A32D192ED03)
)

// DraftDistStep holds one speculative step's exact normalized draft distribution q(x) (1024 bytes).
type DraftDistStep struct {
	Count     uint32                    // off 0
	DraftTok  uint32                    // off 4
	DraftProb float64                   // off 8
	IDs       [GPUSampleMaxTopK]uint32  // off 16
	Probs     [GPUSampleMaxTopK]float64 // off 272
	Pad       [240]byte                 // off 784..1023
}

// MTPSampleGatePushConst is the 72-byte kernarg block for MTPSampleStage2GateSpec.
type MTPSampleGatePushConst struct {
	PartAddr     uint64 // off 0
	ParamAddr    uint64 // off 8
	VocabMapAddr uint64 // off 16
	OutAddr      uint64 // off 24
	OutHdrAddr   uint64 // off 32
	DistOutAddr  uint64 // off 40
	CtrlAddr     uint64 // off 48
	CfgAddr      uint64 // off 56
	StepIdx      uint32 // off 64
	IsLast       uint32 // off 68
}

// GPUSamplePushConst is the 40-byte kernarg block shared across SamplePenalty, SampleTopKStage1, and SampleVerifyStage2.
type GPUSamplePushConst struct {
	LogitsAddr  uint64 // off 0
	PartAddr    uint64 // off 8
	ParamAddr   uint64 // off 16
	PenaltyAddr uint64 // off 24
	OutAddr     uint64 // off 32
}

// GPUSampleParam holds all per-window dynamic sampling & verification parameters (168 bytes).
type GPUSampleParam struct {
	Temperature         float64    // off 0
	ThinkingTemperature float64    // off 8
	TopP                float64    // off 16
	PresencePenalty     float64    // off 24
	FrequencyPenalty    float64    // off 32
	RepetitionPenalty   float64    // off 40
	Seed                uint64     // off 48
	StartPos            uint64     // off 56
	VocabSize           uint32     // off 64
	BatchT              uint32     // off 68
	TopK                uint32     // off 72
	Flags               uint32     // off 76
	PenaltyCount        uint32     // off 80
	TokenThinkStart     uint32     // off 84
	TokenThinkEnd       uint32     // off 88
	DraftDistSteps      uint32     // off 92
	Drafts              [16]uint32 // off 96
	DraftDistAddr       uint64     // off 160
}

// GPUSampleOut is the 96-byte HOST_CACHED output written by SampleVerifyStage2Spec.
type GPUSampleOut struct {
	CommitCount   uint32     // off 0
	LastRIndex    uint32     // off 4
	NextBaseTok   uint32     // off 8
	Flags         uint32     // off 12
	EmittedCount  uint32     // off 16
	Pad0          uint32     // off 20
	Pad1          uint32     // off 24
	Pad2          uint32     // off 28
	EmittedTokens [16]uint32 // off 32
}

var (
	gpuSampleArgTypes = []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	gpuSampleArgOffs  = []uint32{0, 8, 16, 24, 32}
)

// SamplePenaltySpec applies presence/frequency/repetition penalties in-place on VRAM logits using exact float64 math.
// Grid = (64, T, 1), localX = 64.
func SamplePenaltySpec() rdna4.KernelSpec {
	const localX = 64
	const numWGs = 64
	kb := NewKB("sample_penalty", localX, gpuSampleArgTypes, gpuSampleArgOffs)

	smemDrafts := kb.DeclareSharedU32(16)
	vExtra := kb.DeclareLocal(ir.TU32, kb.C0)
	vVal64 := kb.DeclareLocal(ir.TF64, kb.F64(0))

	wg := kb.WGIdX()
	tRow := kb.WGIdY()
	lid := kb.LocalIdx()

	logitsAddr := kb.ArgU64(0)
	paramAddr := kb.ArgU64(2)
	penAddr := kb.ArgU64(3)

	c19 := kb.U32(19)
	c20 := kb.U32(20)
	c24 := kb.U32(24)
	cStride := kb.U32(numWGs * localX)
	cF64Zero := kb.F64(0.0)
	cF64One := kb.F64(1.0)

	flags := kb.LoadU32(paramAddr, c19, ir.MemSystemScope)
	penCount := kb.LoadU32(paramAddr, c20, ir.MemSystemScope)
	hasPenFlag := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	active := kb.LogAnd(hasPenFlag, kb.UGt(penCount, kb.C0))

	kb.If(active, func() {
		vocabSize := kb.LoadU32(paramAddr, kb.C16, ir.MemSystemScope)
		presPen := kb.LoadF64(paramAddr, kb.C3, ir.MemSystemScope)
		freqPen := kb.LoadF64(paramAddr, kb.C4, ir.MemSystemScope)
		repPen := kb.LoadF64(paramAddr, kb.C5, ir.MemSystemScope)

		hasRep := kb.LogAnd(kb.FGt64(repPen, cF64Zero), kb.FNe64(repPen, cF64One))
		hasFreq := kb.FNe64(freqPen, cF64Zero)
		hasPres := kb.FNe64(presPen, cF64Zero)

		kb.If(kb.ULt(lid, tRow), func() {
			kb.StoreShared(smemDrafts, lid, kb.LoadU32(paramAddr, kb.IAdd(c24, lid), ir.MemSystemScope))
		})
		kb.WorkgroupBarrier()

		rowBase := kb.IMul(tRow, vocabSize)
		startIdx := kb.IAdd(kb.Shl(wg, kb.C6), lid)

		kb.ForU32(startIdx, penCount, cStride, func(idx ir.Val) {
			pairOff := kb.Shl(idx, kb.C1)
			tokID := kb.LoadU32(penAddr, pairOff, ir.MemSystemScope)
			baseCnt := kb.LoadU32(penAddr, kb.IAdd(pairOff, kb.C1), ir.MemSystemScope)
			kb.If(kb.ULt(tokID, vocabSize), func() {
				kb.StoreLocal(vExtra, kb.C0)
				kb.ForU32(kb.C0, tRow, kb.C1, func(j ir.Val) {
					dj := kb.LoadShared(smemDrafts, j)
					kb.If(kb.IEq(dj, tokID), func() {
						kb.StoreLocal(vExtra, kb.IAdd(kb.LoadLocal(vExtra), kb.C1))
					})
				})
				cnt := kb.IAdd(baseCnt, kb.LoadLocal(vExtra))
				kb.If(kb.UGt(cnt, kb.C0), func() {
					logitIdx := kb.IAdd(rowBase, tokID)
					orig := kb.LoadF32(logitsAddr, logitIdx)
					kb.StoreLocal(vVal64, kb.F32ToF64(orig))
					kb.If(hasRep, func() {
						v := kb.LoadLocal(vVal64)
						kb.StoreLocal(vVal64, kb.Select(kb.FGt64(v, cF64Zero), kb.FDiv64(v, repPen), kb.FMul64(v, repPen)))
					})
					kb.If(hasFreq, func() {
						kb.StoreLocal(vVal64, kb.FSub64(kb.LoadLocal(vVal64), kb.FMul64(freqPen, kb.U32ToF64(cnt))))
					})
					kb.If(hasPres, func() {
						kb.StoreLocal(vVal64, kb.FSub64(kb.LoadLocal(vVal64), presPen))
					})
					kb.StoreF32(logitsAddr, logitIdx, kb.F64ToF32(kb.LoadLocal(vVal64)))
				})
			})
		})
	})

	return kb.Build()
}

func emitBitonicSort512Desc(kb *KB, lid ir.Val, smemV, smemI ir.SharedArray) {
	cSent := kb.U32(0xFFFFFFFF)
	c10 := kb.U32(10)

	kb.ForU32(kb.C1, c10, kb.C1, func(stage ir.Val) {
		k := kb.Shl(kb.C1, stage)
		kb.ForU32(kb.C0, stage, kb.C1, func(step ir.Val) {
			sub := kb.ISub(kb.ISub(stage, kb.C1), step)
			j := kb.Shl(kb.C1, sub)
			block := kb.Shr(lid, sub)
			off := kb.BitAnd(lid, kb.ISub(j, kb.C1))
			p := kb.IAdd(kb.Shl(block, kb.IAdd(sub, kb.C1)), off)
			q := kb.IAdd(p, j)

			aV := kb.LoadShared(smemV, p)
			aI := kb.LoadShared(smemI, p)
			bV := kb.LoadShared(smemV, q)
			bI := kb.LoadShared(smemI, q)

			aValid := kb.INe(aI, cSent)
			bValid := kb.INe(bI, cSent)

			aValBetter := kb.LogOr(kb.FGt(aV, bV), kb.LogAnd(kb.FEq(aV, bV), kb.ULt(aI, bI)))
			bValBetter := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))

			aBetter := kb.LogAnd(aValid, kb.LogOr(kb.LogNot(bValid), aValBetter))
			bBetter := kb.LogAnd(bValid, kb.LogOr(kb.LogNot(aValid), bValBetter))

			desc := kb.IEq(kb.BitAnd(p, k), kb.C0)
			doSwap := kb.Select(desc, bBetter, aBetter)

			kb.If(doSwap, func() {
				kb.StoreShared(smemV, p, bV)
				kb.StoreShared(smemI, p, bI)
				kb.StoreShared(smemV, q, aV)
				kb.StoreShared(smemI, q, aI)
			})
			kb.WorkgroupBarrier()
		})
	})
}

// SampleTopKStage1Spec extracts exact per-WG Top-K (1 <= K <= 64) from VRAM logits.
// Grid = (64, T, 1), localX = 256.
func SampleTopKStage1Spec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("sample_topk_stage1", localX, gpuSampleArgTypes, gpuSampleArgOffs)

	smemV := kb.DeclareSharedF32(512)
	smemI := kb.DeclareSharedU32(512)
	smemCtrl := kb.DeclareSharedU32(4)

	wg := kb.WGIdX()
	tRow := kb.WGIdY()
	lid := kb.LocalIdx()

	logitsAddr := kb.ArgU64(0)
	partAddr := kb.ArgU64(1)
	paramAddr := kb.ArgU64(2)

	c14 := kb.U32(14)
	c18 := kb.U32(18)
	c256 := kb.U32(256)
	c4096 := kb.U32(GPUSamplePartStride)
	cStrideMinus1 := kb.U32(16383)
	cSent := kb.U32(0xFFFFFFFF)
	cNegInf := kb.F32(-3.4028234e38)

	vocabSize := kb.LoadU32(paramAddr, kb.C16, ir.MemSystemScope)
	topK := kb.LoadU32(paramAddr, c18, ir.MemSystemScope)
	rowOff := kb.IMul(tRow, vocabSize)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemCtrl, kb.C0, kb.C0)
		kb.StoreShared(smemCtrl, kb.C1, kb.C0)
		kb.StoreShared(smemCtrl, kb.C2, kb.C0)
		kb.StoreShared(smemCtrl, kb.C3, cSent)
	})
	kb.WorkgroupBarrier()

	numIters := kb.Shr(kb.IAdd(vocabSize, cStrideMinus1), c14)
	wgLaneBase := kb.IAdd(kb.Shl(wg, kb.C8), lid)
	lid2 := kb.IAdd(lid, c256)

	kb.ForU32(kb.C0, numIters, kb.C1, func(iter ir.Val) {
		idx := kb.IAdd(kb.Shl(iter, c14), wgLaneBase)
		hasTh := kb.LoadShared(smemCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadShared(smemCtrl, kb.C2))
		thI := kb.LoadShared(smemCtrl, kb.C3)

		kb.If(kb.ULt(idx, vocabSize), func() {
			v := kb.LoadF32(logitsAddr, kb.IAdd(rowOff, idx))
			passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(idx, thI))))
			kb.If(passTh, func() {
				pos := kb.AtomicAddSharedU32(smemCtrl, kb.C0, kb.C1)
				kb.StoreShared(smemV, pos, v)
				kb.StoreShared(smemI, pos, idx)
			})
		})
		kb.WorkgroupBarrier()

		curCnt := kb.LoadShared(smemCtrl, kb.C0)
		kb.If(kb.UGe(curCnt, c256), func() {
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreShared(smemV, lid, cNegInf)
				kb.StoreShared(smemI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreShared(smemV, lid2, cNegInf)
				kb.StoreShared(smemI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, smemI)

			kb.If(kb.IEq(lid, kb.C0), func() {
				kLast := kb.ISub(topK, kb.C1)
				lastI := kb.LoadShared(smemI, kLast)
				kb.StoreShared(smemCtrl, kb.C0, topK)
				kb.If(kb.INe(lastI, cSent), func() {
					kb.StoreShared(smemCtrl, kb.C1, kb.C1)
					kb.StoreShared(smemCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadShared(smemV, kLast)))
					kb.StoreShared(smemCtrl, kb.C3, lastI)
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	curCnt := kb.LoadShared(smemCtrl, kb.C0)
	kb.If(kb.UGe(lid, curCnt), func() {
		kb.StoreShared(smemV, lid, cNegInf)
		kb.StoreShared(smemI, lid, cSent)
	})
	kb.If(kb.UGe(lid2, curCnt), func() {
		kb.StoreShared(smemV, lid2, cNegInf)
		kb.StoreShared(smemI, lid2, cSent)
	})
	kb.WorkgroupBarrier()

	emitBitonicSort512Desc(kb, lid, smemV, smemI)

	kb.If(kb.ULt(lid, topK), func() {
		slot := kb.IAdd(kb.IMul(tRow, c4096), kb.IAdd(kb.Shl(lid, kb.C6), wg))
		pairOff := kb.Shl(slot, kb.C1)
		kb.StoreF32(partAddr, pairOff, kb.LoadShared(smemV, lid))
		kb.StoreU32(partAddr, kb.IAdd(pairOff, kb.C1), kb.LoadShared(smemI, lid))
	})

	return kb.Build()
}

func emitSplitMix64Uniform(kb *KB, seedU64, posU64 ir.Val) ir.Val {
	z := kb.IAddU64(seedU64, kb.IMulU64(kb.IAddU64(posU64, kb.U64(1)), kb.U64(0x9E3779B97F4A7C15)))
	z = kb.IMulU64(kb.BitXorU64(z, kb.ShrU64(z, kb.U64(30))), kb.U64(0xBF58476D1CE4E5B9))
	z = kb.IMulU64(kb.BitXorU64(z, kb.ShrU64(z, kb.U64(27))), kb.U64(0x94D049BB133111EB))
	z = kb.BitXorU64(z, kb.ShrU64(z, kb.U64(31)))
	return kb.FMul64(kb.U64ToF64(kb.ShrU64(z, kb.U64(11))), kb.F64(1.0/float64(uint64(1)<<53)))
}

func emitExpF64NonPos(kb *KB, x ir.Val) ir.Val {
	cMinX := kb.F64(-708.0)
	cZero := kb.F64(0.0)
	ln2Hi := math.Float64frombits(0x3fe62e42fee00000)
	ln2Lo := math.Ln2 - ln2Hi

	underflow := kb.FLt64(x, cMinX)
	xc := kb.Select(underflow, cMinX, x)

	kS32 := kb.F64ToS32(kb.FSub64(kb.FMul64(xc, kb.F64(math.Log2E)), kb.F64(0.5)))
	kf := kb.S32ToF64(kS32)
	r := kb.FSub64(kb.FSub64(xc, kb.FMul64(kf, kb.F64(ln2Hi))), kb.FMul64(kf, kb.F64(ln2Lo)))

	coeffs := []float64{
		1.0 / 6227020800.0,
		1.0 / 479001600.0,
		1.0 / 39916800.0,
		1.0 / 3628800.0,
		1.0 / 362880.0,
		1.0 / 40320.0,
		1.0 / 5040.0,
		1.0 / 720.0,
		1.0 / 120.0,
		1.0 / 24.0,
		1.0 / 6.0,
		0.5,
		1.0,
		1.0,
	}
	p := kb.F64(coeffs[0])
	for i := 1; i < len(coeffs); i++ {
		p = kb.FAdd64(kb.FMul64(p, r), kb.F64(coeffs[i]))
	}
	expBias := kb.IAdd(kb.BitcastU32(kS32), kb.U32(1023))
	scale := kb.U64BitsToF64(kb.ShlU64(kb.U32ToU64(expBias), kb.U64(52)))
	return kb.Select(underflow, cZero, kb.FMul64(p, scale))
}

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

	kb.ForU32(kb.C0, batchT, kb.C1, func(step ir.Val) {
		isDone := kb.LoadShared(smemState, kb.C1)
		kb.If(kb.IEq(isDone, kb.C0), func() {
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreShared(smemCtrl, kb.C0, kb.C0)
				kb.StoreShared(smemCtrl, kb.C1, kb.C0)
				kb.StoreShared(smemCtrl, kb.C2, kb.C0)
				kb.StoreShared(smemCtrl, kb.C3, cSent)
			})
			kb.WorkgroupBarrier()

			stepBase := kb.IMul(step, c4096)
			kb.ForU32(kb.C0, partIters, kb.C1, func(pIter ir.Val) {
				idx := kb.IAdd(kb.Shl(pIter, kb.C8), lid)
				hasTh := kb.LoadShared(smemCtrl, kb.C1)
				thV := kb.U32BitsToF32(kb.LoadShared(smemCtrl, kb.C2))
				thI := kb.LoadShared(smemCtrl, kb.C3)

				kb.If(kb.ULt(idx, totalParts), func() {
					pairOff := kb.Shl(kb.IAdd(stepBase, idx), kb.C1)
					v := kb.LoadF32(partAddr, pairOff)
					id := kb.LoadU32(partAddr, kb.IAdd(pairOff, kb.C1))
					valid := kb.INe(id, cSent)
					passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(id, thI))))
					kb.If(kb.LogAnd(valid, passTh), func() {
						pos := kb.AtomicAddSharedU32(smemCtrl, kb.C0, kb.C1)
						kb.StoreShared(smemV, pos, v)
						kb.StoreShared(smemI, pos, id)
					})
				})
				kb.WorkgroupBarrier()

				curCnt := kb.LoadShared(smemCtrl, kb.C0)
				kb.If(kb.UGe(curCnt, c256), func() {
					kb.If(kb.UGe(lid, curCnt), func() {
						kb.StoreShared(smemV, lid, cNegInf)
						kb.StoreShared(smemI, lid, cSent)
					})
					kb.If(kb.UGe(lid2, curCnt), func() {
						kb.StoreShared(smemV, lid2, cNegInf)
						kb.StoreShared(smemI, lid2, cSent)
					})
					kb.WorkgroupBarrier()

					emitBitonicSort512Desc(kb, lid, smemV, smemI)

					kb.If(kb.IEq(lid, kb.C0), func() {
						kLast := kb.ISub(topK, kb.C1)
						lastI := kb.LoadShared(smemI, kLast)
						kb.StoreShared(smemCtrl, kb.C0, topK)
						kb.If(kb.INe(lastI, cSent), func() {
							kb.StoreShared(smemCtrl, kb.C1, kb.C1)
							kb.StoreShared(smemCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadShared(smemV, kLast)))
							kb.StoreShared(smemCtrl, kb.C3, lastI)
						})
					})
					kb.WorkgroupBarrier()
				})
			})

			curCnt := kb.LoadShared(smemCtrl, kb.C0)
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreShared(smemV, lid, cNegInf)
				kb.StoreShared(smemI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreShared(smemV, lid2, cNegInf)
				kb.StoreShared(smemI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, smemI)

			curThink := kb.LoadShared(smemState, kb.C0)
			useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(thinkTemp, cF64Zero))
			effTemp := kb.Select(useThinkT, thinkTemp, temp)
			tempPos := kb.FGt64(effTemp, cF64Zero)

			kb.If(tempPos, func() {
				maxV64 := kb.F32ToF64(kb.LoadShared(smemV, kb.C0))
				invT := kb.FDiv64(cF64One, effTemp)
				kb.If(kb.ULt(lid, topK), func() {
					id := kb.LoadShared(smemI, lid)
					kb.IfElse(kb.INe(id, cSent), func() {
						x := kb.FMul64(kb.FSub64(kb.F32ToF64(kb.LoadShared(smemV, lid)), maxV64), invT)
						var p ir.Val
						if useF64Exp {
							p = emitExpF64NonPos(kb, x)
						} else {
							p = kb.F32ToF64(kb.Exp(kb.F64ToF32(x)))
						}
						kb.StoreShared(smemProbs, lid, p)
					}, func() {
						kb.StoreShared(smemProbs, lid, cF64Zero)
					})
				})
				hasStepQ := kb.LogAnd(isSpec, kb.LogAnd(kb.ULt(step, draftDistSteps), kb.INeU64(draftDistAddr, cZeroU64)))
				kb.IfElse(hasStepQ, func() {
					stepQAddr := kb.IAddU64(draftDistAddr, kb.ShlU64(kb.U32ToU64(step), c10U64))
					rawQCnt := kb.LoadU32(stepQAddr, kb.C0, ir.MemSystemScope)
					qCnt := kb.Select(kb.UGt(rawQCnt, c64), c64, rawQCnt)
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreShared(smemQMeta, kb.C0, qCnt)
						kb.StoreShared(smemQDraftP, kb.C0, kb.LoadF64(stepQAddr, kb.C1, ir.MemSystemScope))
					})
					kb.If(kb.ULt(lid, qCnt), func() {
						kb.StoreShared(smemQID, lid, kb.LoadU32(stepQAddr, kb.IAdd(kb.C4, lid), ir.MemSystemScope))
						kb.StoreShared(smemQProb, lid, kb.LoadF64(stepQAddr, kb.IAdd(c34, lid), ir.MemSystemScope))
					})
				}, func() {
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreShared(smemQMeta, kb.C0, kb.C0)
						kb.StoreShared(smemQDraftP, kb.C0, cF64Zero)
					})
				})
			})
			kb.WorkgroupBarrier()

			kb.If(kb.IEq(lid, kb.C0), func() {
				truncFlag := kb.LoadShared(smemState, kb.C5)
				isBonus := kb.LogOr(kb.LogNot(isSpec), kb.LogOr(kb.IEq(step, lastStep), kb.INe(truncFlag, kb.C0)))
				posU64 := kb.IAddU64(startPos, kb.U32ToU64(step))

				kb.IfElse(kb.FLe64(effTemp, cF64Zero), func() {
					bestTok := kb.LoadShared(smemI, kb.C0)
					kb.StoreLocal(vOutTok, bestTok)
					kb.IfElse(isBonus, func() {
						kb.StoreLocal(vAccepted, kb.C1)
					}, func() {
						draftTok := kb.LoadU32(paramAddr, kb.IAdd(c24, step), ir.MemSystemScope)
						kb.StoreLocal(vAccepted, kb.Select(kb.IEq(bestTok, draftTok), kb.C1, kb.C0))
					})
				}, func() {
					kb.StoreLocal(vValidK, kb.C0)
					kb.StoreLocal(vSum, cF64Zero)
					kb.ForU32(kb.C0, topK, kb.C1, func(j ir.Val) {
						idj := kb.LoadShared(smemI, j)
						kb.If(kb.INe(idj, cSent), func() {
							kb.StoreLocal(vValidK, kb.IAdd(j, kb.C1))
							kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(vSum), kb.LoadShared(smemProbs, j)))
						})
					})
					validK := kb.LoadLocal(vValidK)
					sumExp := kb.LoadLocal(vSum)
					kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
						kb.StoreShared(smemProbs, j, kb.FDiv64(kb.LoadShared(smemProbs, j), sumExp))
					})

					kb.StoreLocal(vCut, validK)
					applyP := kb.LogAnd(kb.FGt64(topP, cF64Zero), kb.FLt64(topP, cF64One))
					kb.If(applyP, func() {
						kb.StoreLocal(vCum, cF64Zero)
						kb.StoreLocal(vFound, kb.C0)
						kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
							kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
								nc := kb.FAdd64(kb.LoadLocal(vCum), kb.LoadShared(smemProbs, j))
								kb.StoreLocal(vCum, nc)
								kb.If(kb.FGe64(nc, topP), func() {
									kb.StoreLocal(vCut, kb.IAdd(j, kb.C1))
									kb.StoreLocal(vFound, kb.C1)
								})
							})
						})
						cutVal := kb.LoadLocal(vCut)
						kb.StoreLocal(vSum, cF64Zero)
						kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
							kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(vSum), kb.LoadShared(smemProbs, j)))
						})
						sumCut := kb.LoadLocal(vSum)
						kb.If(kb.FGt64(sumCut, cF64Zero), func() {
							kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
								kb.StoreShared(smemProbs, j, kb.FDiv64(kb.LoadShared(smemProbs, j), sumCut))
							})
						})
					})

					cutVal := kb.LoadLocal(vCut)
					u1 := emitSplitMix64Uniform(kb, seed, posU64)

					kb.IfElse(isBonus, func() {
						kb.StoreLocal(vCum, cF64Zero)
						kb.StoreLocal(vFound, kb.C0)
						kb.StoreLocal(vChosen, kb.LoadShared(smemI, kb.ISub(cutVal, kb.C1)))
						kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
							kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
								na := kb.FAdd64(kb.LoadLocal(vCum), kb.LoadShared(smemProbs, j))
								kb.StoreLocal(vCum, na)
								kb.If(kb.FLt64(u1, na), func() {
									kb.StoreLocal(vChosen, kb.LoadShared(smemI, j))
									kb.StoreLocal(vFound, kb.C1)
								})
							})
						})
						kb.StoreLocal(vAccepted, kb.C1)
						kb.StoreLocal(vOutTok, kb.LoadLocal(vChosen))
					}, func() {
						draftTok := kb.LoadU32(paramAddr, kb.IAdd(c24, step), ir.MemSystemScope)
						kb.StoreLocal(vPDraft, cF64Zero)
						kb.StoreLocal(vDraftIdx, cSent)
						kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
							kb.If(kb.IEq(kb.LoadShared(smemI, j), draftTok), func() {
								kb.StoreLocal(vPDraft, kb.LoadShared(smemProbs, j))
								kb.StoreLocal(vDraftIdx, j)
							})
						})
						pDraft := kb.LoadLocal(vPDraft)
						qCnt := kb.LoadShared(smemQMeta, kb.C0)
						qDraftP := kb.LoadShared(smemQDraftP, kb.C0)
						useFullDist := kb.LogAnd(kb.UGt(qCnt, kb.C0), kb.FGt64(qDraftP, cF64Zero))

						kb.IfElse(useFullDist, func() {
							accFull := kb.LogOr(kb.FGe64(pDraft, qDraftP), kb.FLt64(kb.FMul64(u1, qDraftP), pDraft))
							kb.IfElse(accFull, func() {
								kb.StoreLocal(vAccepted, kb.C1)
								kb.StoreLocal(vOutTok, draftTok)
							}, func() {
								kb.StoreLocal(vSum, cF64Zero)
								firstTok := kb.LoadShared(smemI, kb.C0)
								kb.StoreLocal(vLastOther, firstTok)
								kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
									idj := kb.LoadShared(smemI, j)
									pj := kb.LoadShared(smemProbs, j)
									kb.StoreLocal(vQVal, cF64Zero)
									kb.ForU32(kb.C0, qCnt, kb.C1, func(k ir.Val) {
										kb.If(kb.IEq(kb.LoadShared(smemQID, k), idj), func() {
											kb.StoreLocal(vQVal, kb.LoadShared(smemQProb, k))
										})
									})
									diff := kb.FSub64(pj, kb.LoadLocal(vQVal))
									rj := kb.Select(kb.FGt64(diff, cF64Zero), diff, cF64Zero)
									kb.StoreShared(smemProbs, j, rj)
									kb.If(kb.FGt64(rj, cF64Zero), func() {
										kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(vSum), rj))
										kb.StoreLocal(vLastOther, idj)
									})
								})
								remSum := kb.LoadLocal(vSum)
								kb.IfElse(kb.FLe64(remSum, cF64Zero), func() {
									kb.StoreLocal(vAccepted, kb.C1)
									kb.StoreLocal(vOutTok, draftTok)
								}, func() {
									uRes := emitSplitMix64Uniform(kb, kb.BitXorU64(seed, cResSalt), posU64)
									target := kb.FMul64(uRes, remSum)
									kb.StoreLocal(vCum, cF64Zero)
									kb.StoreLocal(vFound, kb.C0)
									kb.StoreLocal(vChosen, kb.LoadLocal(vLastOther))
									kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
										rj := kb.LoadShared(smemProbs, j)
										kb.If(kb.LogAnd(kb.FGt64(rj, cF64Zero), kb.IEq(kb.LoadLocal(vFound), kb.C0)), func() {
											na := kb.FAdd64(kb.LoadLocal(vCum), rj)
											kb.StoreLocal(vCum, na)
											kb.If(kb.FLt64(target, na), func() {
												kb.StoreLocal(vChosen, kb.LoadShared(smemI, j))
												kb.StoreLocal(vFound, kb.C1)
											})
										})
									})
									kb.StoreLocal(vAccepted, kb.C0)
									kb.StoreLocal(vOutTok, kb.LoadLocal(vChosen))
								})
							})
						}, func() {
							accCond := kb.LogOr(kb.FGe64(pDraft, cF64One), kb.FLt64(u1, pDraft))
							kb.IfElse(accCond, func() {
								kb.StoreLocal(vAccepted, kb.C1)
								kb.StoreLocal(vOutTok, draftTok)
							}, func() {
								remSum := kb.FSub64(cF64One, pDraft)
								kb.IfElse(kb.FLe64(remSum, cF64Zero), func() {
									kb.StoreLocal(vAccepted, kb.C1)
									kb.StoreLocal(vOutTok, draftTok)
								}, func() {
									uRes := emitSplitMix64Uniform(kb, kb.BitXorU64(seed, cResSalt), posU64)
									target := kb.FMul64(uRes, remSum)
									dIdx := kb.LoadLocal(vDraftIdx)
									firstTok := kb.LoadShared(smemI, kb.C0)
									kb.StoreLocal(vCum, cF64Zero)
									kb.StoreLocal(vFound, kb.C0)
									kb.StoreLocal(vLastOther, firstTok)
									kb.StoreLocal(vChosen, firstTok)
									kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
										kb.If(kb.INe(j, dIdx), func() {
											idj := kb.LoadShared(smemI, j)
											kb.StoreLocal(vLastOther, idj)
											kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
												na := kb.FAdd64(kb.LoadLocal(vCum), kb.LoadShared(smemProbs, j))
												kb.StoreLocal(vCum, na)
												kb.If(kb.FLt64(target, na), func() {
													kb.StoreLocal(vChosen, idj)
													kb.StoreLocal(vFound, kb.C1)
												})
											})
										})
									})
									kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
										kb.StoreLocal(vChosen, kb.LoadLocal(vLastOther))
									})
									kb.StoreLocal(vAccepted, kb.C0)
									kb.StoreLocal(vOutTok, kb.LoadLocal(vChosen))
								})
							})
						})
					})
				})

				outTok := kb.LoadLocal(vOutTok)
				acc := kb.LoadLocal(vAccepted)
				kb.StoreShared(smemEmit, step, outTok)
				kb.StoreShared(smemState, kb.C6, kb.IAdd(step, kb.C1))

				prevThink := curThink
				nextThink := kb.Select(kb.IEq(outTok, tokThinkStart), kb.C1,
					kb.Select(kb.IEq(outTok, tokThinkEnd), kb.C0, prevThink))
				kb.StoreShared(smemState, kb.C0, nextThink)

				finishNow := kb.LogOr(isBonus, kb.IEq(acc, kb.C0))
				kb.IfElse(finishNow, func() {
					kb.StoreShared(smemState, kb.C2, kb.IAdd(step, kb.C1))
					kb.StoreShared(smemState, kb.C3, step)
					kb.StoreShared(smemState, kb.C4, outTok)
					kb.StoreShared(smemState, kb.C1, kb.C1)
				}, func() {
					hitThinkBoundary := kb.LogAnd(hasThinkSplit, kb.LogAnd(kb.INe(prevThink, kb.C0), kb.IEq(outTok, tokThinkEnd)))
					kb.If(hitThinkBoundary, func() {
						kb.StoreShared(smemState, kb.C5, kb.C1)
					})
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	kb.If(kb.IEq(lid, kb.C0), func() {
		commitCnt := kb.LoadShared(smemState, kb.C2)
		lastRIdx := kb.LoadShared(smemState, kb.C3)
		nextBase := kb.LoadShared(smemState, kb.C4)
		endThink := kb.BitAnd(kb.LoadShared(smemState, kb.C0), kb.C1)
		truncEnd := kb.BitAnd(kb.LoadShared(smemState, kb.C5), kb.C1)
		outFlags := kb.BitOr(endThink, kb.Shl(truncEnd, kb.C1))
		emitCnt := kb.LoadShared(smemState, kb.C6)

		kb.StoreU32(outAddr, kb.C0, commitCnt, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C1, lastRIdx, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C2, nextBase, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C3, outFlags, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C4, emitCnt, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C5, kb.C0, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C6, kb.C0, ir.MemSystemScope)
		kb.StoreU32(outAddr, kb.C7, kb.C0, ir.MemSystemScope)

		kb.ForU32(kb.C0, emitCnt, kb.C1, func(j ir.Val) {
			kb.StoreU32(outAddr, kb.IAdd(kb.C8, j), kb.LoadShared(smemEmit, j), ir.MemSystemScope)
		})
		kb.MemoryBarrier()
	})

	return kb.Build()
}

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

	kb.ForU32(kb.C0, partIters, kb.C1, func(pIter ir.Val) {
		idx := kb.IAdd(kb.Shl(pIter, kb.C8), lid)
		hasTh := kb.LoadShared(smemCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadShared(smemCtrl, kb.C2))
		thI := kb.LoadShared(smemCtrl, kb.C3)

		kb.If(kb.ULt(idx, totalParts), func() {
			pairOff := kb.Shl(idx, kb.C1)
			v := kb.LoadF32(partAddr, pairOff)
			id := kb.LoadU32(partAddr, kb.IAdd(pairOff, kb.C1))
			valid := kb.INe(id, cSent)
			passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(id, thI))))
			kb.If(kb.LogAnd(valid, passTh), func() {
				pos := kb.AtomicAddSharedU32(smemCtrl, kb.C0, kb.C1)
				kb.StoreShared(smemV, pos, v)
				kb.StoreShared(smemI, pos, id)
			})
		})
		kb.WorkgroupBarrier()

		curCnt := kb.LoadShared(smemCtrl, kb.C0)
		kb.If(kb.UGe(curCnt, c256), func() {
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreShared(smemV, lid, cNegInf)
				kb.StoreShared(smemI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreShared(smemV, lid2, cNegInf)
				kb.StoreShared(smemI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, smemI)

			kb.If(kb.IEq(lid, kb.C0), func() {
				kLast := kb.ISub(topK, kb.C1)
				lastI := kb.LoadShared(smemI, kLast)
				kb.StoreShared(smemCtrl, kb.C0, topK)
				kb.If(kb.INe(lastI, cSent), func() {
					kb.StoreShared(smemCtrl, kb.C1, kb.C1)
					kb.StoreShared(smemCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadShared(smemV, kLast)))
					kb.StoreShared(smemCtrl, kb.C3, lastI)
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	curCnt := kb.LoadShared(smemCtrl, kb.C0)
	kb.If(kb.UGe(lid, curCnt), func() {
		kb.StoreShared(smemV, lid, cNegInf)
		kb.StoreShared(smemI, lid, cSent)
	})
	kb.If(kb.UGe(lid2, curCnt), func() {
		kb.StoreShared(smemV, lid2, cNegInf)
		kb.StoreShared(smemI, lid2, cSent)
	})
	kb.WorkgroupBarrier()

	emitBitonicSort512Desc(kb, lid, smemV, smemI)

	curThink := kb.LoadShared(smemMeta, kb.C2)
	useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(thinkTemp, cF64Zero))
	effTemp := kb.Select(useThinkT, thinkTemp, temp)
	tempPos := kb.FGt64(effTemp, cF64Zero)

	kb.If(tempPos, func() {
		maxV64 := kb.F32ToF64(kb.LoadShared(smemV, kb.C0))
		invT := kb.FDiv64(cF64One, effTemp)
		kb.If(kb.ULt(lid, topK), func() {
			id := kb.LoadShared(smemI, lid)
			kb.IfElse(kb.INe(id, cSent), func() {
				x := kb.FMul64(kb.FSub64(kb.F32ToF64(kb.LoadShared(smemV, lid)), maxV64), invT)
				var p ir.Val
				if useF64Exp {
					p = emitExpF64NonPos(kb, x)
				} else {
					p = kb.F32ToF64(kb.Exp(kb.F64ToF32(x)))
				}
				kb.StoreShared(smemProbs, lid, p)
			}, func() {
				kb.StoreShared(smemProbs, lid, cF64Zero)
			})
		})
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.IfElse(kb.FLe64(effTemp, cF64Zero), func() {
			bestDraftIdx := kb.LoadShared(smemI, kb.C0)
			kb.StoreLocal(vFullID, bestDraftIdx)
			kb.If(hasVocabMap, func() {
				kb.StoreLocal(vFullID, kb.LoadU32(vocabMapAddr, bestDraftIdx))
			})
			kb.StoreU32(outAddr, kb.C0, bestDraftIdx, ir.MemSystemScope)
			kb.StoreF32(outAddr, kb.C1, kb.CF1, ir.MemSystemScope)
			kb.If(hasDistOut, func() {
				kb.StoreU32(distOutAddr, kb.C0, kb.C0, ir.MemSystemScope)
				kb.StoreU32(distOutAddr, kb.C1, kb.LoadLocal(vFullID), ir.MemSystemScope)
				kb.StoreF64(distOutAddr, kb.C1, cF64One, ir.MemSystemScope)
			})
			kb.StoreShared(smemMeta, kb.C0, kb.C0)
			kb.StoreLocal(vStepConf, kb.CF1)
		}, func() {
			kb.StoreLocal(vValidK, kb.C0)
			kb.StoreLocal(vSum, cF64Zero)
			kb.ForU32(kb.C0, topK, kb.C1, func(j ir.Val) {
				idj := kb.LoadShared(smemI, j)
				kb.If(kb.INe(idj, cSent), func() {
					kb.StoreLocal(vValidK, kb.IAdd(j, kb.C1))
					kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(vSum), kb.LoadShared(smemProbs, j)))
				})
			})
			validK := kb.LoadLocal(vValidK)
			sumExp := kb.LoadLocal(vSum)
			kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
				kb.StoreShared(smemProbs, j, kb.FDiv64(kb.LoadShared(smemProbs, j), sumExp))
			})

			kb.StoreLocal(vCut, validK)
			applyP := kb.LogAnd(kb.FGt64(topP, cF64Zero), kb.FLt64(topP, cF64One))
			kb.If(applyP, func() {
				kb.StoreLocal(vCum, cF64Zero)
				kb.StoreLocal(vFound, kb.C0)
				kb.ForU32(kb.C0, validK, kb.C1, func(j ir.Val) {
					kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
						nc := kb.FAdd64(kb.LoadLocal(vCum), kb.LoadShared(smemProbs, j))
						kb.StoreLocal(vCum, nc)
						kb.If(kb.FGe64(nc, topP), func() {
							kb.StoreLocal(vCut, kb.IAdd(j, kb.C1))
							kb.StoreLocal(vFound, kb.C1)
						})
					})
				})
				cutVal := kb.LoadLocal(vCut)
				kb.StoreLocal(vSum, cF64Zero)
				kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
					kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(vSum), kb.LoadShared(smemProbs, j)))
				})
				sumCut := kb.LoadLocal(vSum)
				kb.If(kb.FGt64(sumCut, cF64Zero), func() {
					kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
						kb.StoreShared(smemProbs, j, kb.FDiv64(kb.LoadShared(smemProbs, j), sumCut))
					})
				})
			})

			cutVal := kb.LoadLocal(vCut)
			posU64 := kb.IAddU64(startPos, kb.U32ToU64(stepIdx))
			uDraft := emitSplitMix64Uniform(kb, kb.BitXorU64(seed, cDraftSalt), posU64)

			kb.StoreLocal(vCum, cF64Zero)
			kb.StoreLocal(vFound, kb.C0)
			kb.StoreLocal(vChosenRank, kb.ISub(cutVal, kb.C1))
			kb.ForU32(kb.C0, cutVal, kb.C1, func(j ir.Val) {
				kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
					na := kb.FAdd64(kb.LoadLocal(vCum), kb.LoadShared(smemProbs, j))
					kb.StoreLocal(vCum, na)
					kb.If(kb.FLt64(uDraft, na), func() {
						kb.StoreLocal(vChosenRank, j)
						kb.StoreLocal(vFound, kb.C1)
					})
				})
			})
			cRank := kb.LoadLocal(vChosenRank)
			cDraftIdx := kb.LoadShared(smemI, cRank)
			cProb := kb.LoadShared(smemProbs, cRank)

			kb.StoreLocal(vFullID, cDraftIdx)
			kb.If(hasVocabMap, func() {
				kb.StoreLocal(vFullID, kb.LoadU32(vocabMapAddr, cDraftIdx))
			})
			kb.StoreU32(outAddr, kb.C0, cDraftIdx, ir.MemSystemScope)
			kb.StoreF32(outAddr, kb.C1, kb.F64ToF32(cProb), ir.MemSystemScope)
			kb.If(hasDistOut, func() {
				kb.StoreU32(distOutAddr, kb.C0, cutVal, ir.MemSystemScope)
				kb.StoreU32(distOutAddr, kb.C1, kb.LoadLocal(vFullID), ir.MemSystemScope)
				kb.StoreF64(distOutAddr, kb.C1, cProb, ir.MemSystemScope)
			})
			kb.StoreShared(smemMeta, kb.C0, cutVal)
			kb.StoreLocal(vStepConf, kb.F64ToF32(kb.LoadShared(smemProbs, kb.C0)))
		})

		fullTok := kb.LoadLocal(vFullID)
		nextThink := kb.Select(kb.IEq(fullTok, tokThinkStart), kb.C1,
			kb.Select(kb.IEq(fullTok, tokThinkEnd), kb.C0, curThink))

		kb.StoreShared(smemMeta, kb.C1, kb.C0)
		kb.If(hasCtrl, func() {
			prevCum := kb.Select(isStep0, kb.CF1, kb.LoadF32(ctrlAddr, kb.C0, ir.MemDeviceScope))
			newCum := kb.FMul(prevCum, kb.LoadLocal(vStepConf))
			activeSteps := kb.IAdd(stepIdx, kb.C1)
			kb.StoreF32(ctrlAddr, kb.C0, newCum, ir.MemDeviceScope)
			kb.StoreU32(ctrlAddr, kb.C1, activeSteps, ir.MemDeviceScope)
			kb.StoreU32(ctrlAddr, kb.C3, nextThink, ir.MemDeviceScope)
			kb.StoreU32(ctrlAddr, kb.U32(255), kb.C1, ir.MemSystemScope)
			kb.If(hasCfg, func() {
				minCum := kb.LoadF32(cfgAddr, kb.C0, ir.MemSystemScope)
				stopU32 := kb.Select(kb.FLt(newCum, minCum), kb.C1, kb.C0)
				kb.StoreU32(ctrlAddr, kb.C2, stopU32, ir.MemDeviceScope)
				kb.StoreU32(ctrlAddr, kb.U32(255), kb.Select(kb.IEq(stopU32, kb.C0), kb.C1, kb.C0), ir.MemSystemScope)
				kb.StoreShared(smemMeta, kb.C1, stopU32)
			})
			kb.If(hasOutHdr, func() {
				kb.StoreU32(outHdrAddr, kb.C0, activeSteps, ir.MemSystemScope)
				kb.StoreF32(outHdrAddr, kb.C1, newCum, ir.MemSystemScope)
			})
		})
	})
	kb.WorkgroupBarrier()

	cutVal := kb.LoadShared(smemMeta, kb.C0)
	kb.If(kb.LogAnd(hasDistOut, kb.ULt(lid, cutVal)), func() {
		dIdx := kb.LoadShared(smemI, lid)
		kb.StoreLocal(vFullID, dIdx)
		kb.If(hasVocabMap, func() {
			kb.StoreLocal(vFullID, kb.LoadU32(vocabMapAddr, dIdx))
		})
		kb.StoreU32(distOutAddr, kb.IAdd(kb.C4, lid), kb.LoadLocal(vFullID), ir.MemSystemScope)
		kb.StoreF64(distOutAddr, kb.IAdd(c34, lid), kb.LoadShared(smemProbs, lid), ir.MemSystemScope)
	})

	kb.If(kb.LogAnd(kb.IEq(isLast, kb.C0), kb.LogAnd(hasCtrl, hasCfg)), func() {
		numSlots := kb.LoadU32(cfgAddr, kb.C1, ir.MemSystemScope)
		stopFlag := kb.LoadShared(smemMeta, kb.C1)
		kb.If(kb.ULt(lid, numSlots), func() {
			slotOff := kb.IAdd(kb.C4, kb.IMul(lid, kb.C3))
			kb.If(kb.INe(stopFlag, kb.C0), func() {
				kb.StoreU32(ctrlAddr, slotOff, kb.C0, ir.MemDeviceScope)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.C0, ir.MemDeviceScope)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.C0, ir.MemDeviceScope)
			})
			kb.If(kb.LogAnd(isStep0, kb.IEq(stopFlag, kb.C0)), func() {
				kb.StoreU32(ctrlAddr, slotOff, kb.LoadU32(cfgAddr, slotOff, ir.MemSystemScope), ir.MemDeviceScope)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.LoadU32(cfgAddr, kb.IAdd(slotOff, kb.C1), ir.MemSystemScope), ir.MemDeviceScope)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.LoadU32(cfgAddr, kb.IAdd(slotOff, kb.C2), ir.MemSystemScope), ir.MemDeviceScope)
			})
		})
	})

	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.MemoryBarrier()
	})

	return kb.Build()
}
