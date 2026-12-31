package isa

import (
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
