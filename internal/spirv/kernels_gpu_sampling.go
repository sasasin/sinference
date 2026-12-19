package spirv

import "math"

// GPU sampling & stochastic speculative verification constants and ABI structs (Issue #22).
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

	// DraftDistStepBytes is the fixed 1024-byte stride per speculative step in DraftDistStep buffers.
	DraftDistStepBytes = 1024
	// GPUSampleDraftSalt is an independent SplitMix64 seed salt for MTP stochastic drafting,
	// statistically independent of acceptance (salt 0) and residual resampling (salt 0x517CC1B727220A95).
	GPUSampleDraftSalt = uint64(0xD1B54A32D192ED03)
)

// DraftDistStep holds one speculative step's exact normalized draft distribution q(x)
// over full vocabulary token IDs (1024 bytes, 8-byte aligned).
type DraftDistStep struct {
	Count     uint32                    // off 0:   u32[0] (0 = Dirac-delta fallback, 1..64 = full dist)
	DraftTok  uint32                    // off 4:   u32[1] full vocabulary token ID sampled from q
	DraftProb float64                   // off 8:   f64[1] exact q(DraftTok)
	IDs       [GPUSampleMaxTopK]uint32  // off 16:  u32[4..67] full vocabulary token IDs
	Probs     [GPUSampleMaxTopK]float64 // off 272: f64[34..97] exact q(IDs[k])
	Pad       [240]byte                 // off 784..1023 -> 1024 B total
}

// MTPSampleGatePushConst is the 72-byte push constant for MTPSampleStage2GateShader.
type MTPSampleGatePushConst struct {
	PartAddr     uint64 // off 0:  [64 * 64 * 8 B] Stage-1 Top-K partials (from SampleTopKStage1Shader)
	ParamAddr    uint64 // off 8:  GPUSampleParam (VocabSize=draftVocab, TopK, Temp, ThinkTemp, TopP, Seed, StartPos, Flags)
	VocabMapAddr uint64 // off 16: [draftVocab] u32 mapping draftIdx -> fullVocabID (0 = identity)
	OutAddr      uint64 // off 24: [2 u32] scTop1Out + step*8: [0]=draftIdx(u32), [1]=chosenProb(f32)
	OutHdrAddr   uint64 // off 32: [2 u32] scTop1Out + 56: [0]=activeSteps(u32), [1]=cumConf(f32) (0 = disabled)
	DistOutAddr  uint64 // off 40: DraftDistStep at scDraftDist + step*1024
	CtrlAddr     uint64 // off 48: scDraftCtrl (DEVICE_LOCAL, 0 = ungated single-step)
	CfgAddr      uint64 // off 56: scDraftCfg (HOST_CACHED, 0 = ungated single-step)
	StepIdx      uint32 // off 64: 0 .. 6
	IsLast       uint32 // off 68: 1 if final step in CB (no indirect slot update needed)
}

// GPUSamplePushConst is the 40-byte push constant shared across SamplePenalty, SampleTopKStage1, and SampleVerifyStage2.
type GPUSamplePushConst struct {
	LogitsAddr  uint64 // off 0:  DEVICE_LOCAL [T, VocabSize] F32 logits
	PartAddr    uint64 // off 8:  DEVICE_LOCAL [T, 64, 64] (val: f32, id: u32) partials (T * 4096 * 8 B)
	ParamAddr   uint64 // off 16: HOST_COHERENT GPUSampleParam (160 B)
	PenaltyAddr uint64 // off 24: HOST_COHERENT [PenaltyCount] (tokenID: u32, baseCount: u32)
	OutAddr     uint64 // off 32: HOST_CACHED GPUSampleOut (96 B)
}

// GPUSampleParam holds all per-window dynamic sampling & verification parameters for zero-rerecord pre-recorded CBs.
// Total size: 168 bytes (8-byte aligned; fits inside 256-byte scSampleParam).
type GPUSampleParam struct {
	Temperature         float64    // off 0:   paramF64[0]
	ThinkingTemperature float64    // off 8:   paramF64[1]
	TopP                float64    // off 16:  paramF64[2]
	PresencePenalty     float64    // off 24:  paramF64[3]
	FrequencyPenalty    float64    // off 32:  paramF64[4]
	RepetitionPenalty   float64    // off 40:  paramF64[5]
	Seed                uint64     // off 48:  paramU64[6]
	StartPos            uint64     // off 56:  paramU64[7] (position predicted by logits[0]; logits[i] predicts StartPos+i)
	VocabSize           uint32     // off 64:  paramU32[16]
	BatchT              uint32     // off 68:  paramU32[17] (1..16)
	TopK                uint32     // off 72:  paramU32[18] (1..64)
	Flags               uint32     // off 76:  paramU32[19]
	PenaltyCount        uint32     // off 80:  paramU32[20]
	TokenThinkStart     uint32     // off 84:  paramU32[21]
	TokenThinkEnd       uint32     // off 88:  paramU32[22]
	DraftDistSteps      uint32     // off 92:  paramU32[23] (0 = Dirac-delta; >0 = full draft dist for step < DraftDistSteps)
	Drafts              [16]uint32 // off 96:  paramU32[24..39] (drafts[0..BatchT-2])
	DraftDistAddr       uint64     // off 160: paramU64[20] BDA of [DraftDistSteps] DraftDistStep (1024 B stride)
}

// GPUSampleOut is the 96-byte HOST_CACHED output written by SampleVerifyStage2Shader.
type GPUSampleOut struct {
	CommitCount   uint32     // off 0:  outU32[0] (1..BatchT)
	LastRIndex    uint32     // off 4:  outU32[1] (0..BatchT-1)
	NextBaseTok   uint32     // off 8:  outU32[2]
	Flags         uint32     // off 12: outU32[3] (bit0=EndThinking, bit1=TruncatedAtThinkEnd)
	EmittedCount  uint32     // off 16: outU32[4] (1..BatchT)
	Pad0          uint32     // off 20: outU32[5]
	Pad1          uint32     // off 24: outU32[6]
	Pad2          uint32     // off 28: outU32[7]
	EmittedTokens [16]uint32 // off 32: outU32[8..23]
}

// SamplePenaltyShader applies presence/frequency/repetition penalties in-place on pure-VRAM scLogitsDev
// using exact float64 arithmetic matching engine.applyPenaltiesTemporarily bit-for-bit.
// For row t = WGIdY (0..BatchT-1), exact count is baseCount + #{j < t : Drafts[j] == tokID},
// which is mathematically exact because row t is only reached if drafts[0..t-1] were all accepted.
// Grid = (64, T, 1), local_size_x = 64.
func SamplePenaltyShader() []uint32 {
	const localX = 64
	const numWGs = 64
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64},
		[]uint32{0, 8, 16, 24, 32}, false)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	kb.EnableFloat64()

	smemDrafts, ptrDrafts := kb.DeclareWorkgroupU32(16)
	kb.BeginMain(localX)
	vExtra := kb.DeclareLocal(kb.TU32)
	vVal64 := kb.DeclareLocal(kb.TF64)

	wg := kb.WGIdX()
	tRow := kb.WGIdY()
	lid := kb.LocalIdx()

	logitsAddr := kb.LoadPC(0, kb.TU64)
	paramAddr := kb.LoadPC(2, kb.TU64)
	penAddr := kb.LoadPC(3, kb.TU64)

	paramU32 := kb.U64ToBuf(kb.PtrBufU32, paramAddr)
	paramF64 := kb.U64ToBuf(kb.PtrBufF64, paramAddr)

	c16 := kb.C16
	c19 := kb.M.ConstantU32(kb.TU32, 19)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	cStride := kb.M.ConstantU32(kb.TU32, numWGs*localX)
	cF64Zero := kb.M.ConstantF64(kb.TF64, 0.0)
	cF64One := kb.M.ConstantF64(kb.TF64, 1.0)

	flags := kb.LoadU32(paramU32, c19)
	penCount := kb.LoadU32(paramU32, c20)
	hasPenFlag := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	active := kb.LogAnd(hasPenFlag, kb.UGt(penCount, kb.C0))

	kb.If(active, func() {
		vocabSize := kb.LoadU32(paramU32, c16)
		presPen := kb.LoadF64(paramF64, kb.C3)
		freqPen := kb.LoadF64(paramF64, kb.C4)
		repPen := kb.LoadF64(paramF64, kb.C5)

		hasRep := kb.LogAnd(kb.FGt64(repPen, cF64Zero), kb.FNe64(repPen, cF64One))
		hasFreq := kb.FNe64(freqPen, cF64Zero)
		hasPres := kb.FNe64(presPen, cF64Zero)

		// Load drafts[0..tRow-1] into shared memory once per WG
		kb.If(kb.ULt(lid, tRow), func() {
			d := kb.LoadU32(paramU32, kb.IAdd(c24, lid))
			kb.StoreSharedU32(smemDrafts, ptrDrafts, lid, d)
		})
		kb.WorkgroupBarrier()

		logitsF32 := kb.U64ToBuf(kb.PtrBufF32, logitsAddr)
		penU32 := kb.U64ToBuf(kb.PtrBufU32, penAddr)
		rowBase := kb.IMul(tRow, vocabSize)
		startIdx := kb.IAdd(kb.Shl(wg, kb.C6), lid) // wg*64 + lid

		kb.ForU32DontUnroll(startIdx, penCount, cStride, func(idx uint32) {
			pairOff := kb.Shl(idx, kb.C1)
			tokID := kb.LoadU32(penU32, pairOff)
			baseCnt := kb.LoadU32(penU32, kb.IAdd(pairOff, kb.C1))
			kb.If(kb.ULt(tokID, vocabSize), func() {
				kb.StoreLocal(vExtra, kb.C0)
				kb.ForU32DontUnroll(kb.C0, tRow, kb.C1, func(j uint32) {
					dj := kb.LoadSharedU32(smemDrafts, ptrDrafts, j)
					kb.If(kb.IEq(dj, tokID), func() {
						kb.StoreLocal(vExtra, kb.IAdd(kb.LoadLocal(kb.TU32, vExtra), kb.C1))
					})
				})
				cnt := kb.IAdd(baseCnt, kb.LoadLocal(kb.TU32, vExtra))
				kb.If(kb.UGt(cnt, kb.C0), func() {
					logitIdx := kb.IAdd(rowBase, tokID)
					orig := kb.LoadF32(logitsF32, logitIdx)
					kb.StoreLocal(vVal64, kb.F32ToF64(orig))
					kb.If(hasRep, func() {
						v := kb.LoadLocal(kb.TF64, vVal64)
						vPos := kb.FDiv64(v, repPen)
						vNeg := kb.FMul64(v, repPen)
						kb.StoreLocal(vVal64, kb.Select(kb.TF64, kb.FGt64(v, cF64Zero), vPos, vNeg))
					})
					kb.If(hasFreq, func() {
						v := kb.LoadLocal(kb.TF64, vVal64)
						kb.StoreLocal(vVal64, kb.FSub64(v, kb.FMul64(freqPen, kb.U32ToF64(cnt))))
					})
					kb.If(hasPres, func() {
						v := kb.LoadLocal(kb.TF64, vVal64)
						kb.StoreLocal(vVal64, kb.FSub64(v, presPen))
					})
					kb.StoreF32(logitsF32, logitIdx, kb.F64ToF32(kb.LoadLocal(kb.TF64, vVal64)))
				})
			})
		})
	})

	return kb.EndMain()
}

// emitBitonicSort512Desc sorts 512 (val: f32, id: u32) entries in LDS in descending order
// with exact tie-breaking (larger val wins; on equal val, smaller id wins; sentinel id=0xFFFFFFFF always loses).
// Requires local_size_x = 256.
func emitBitonicSort512Desc(kb *KernelBuilder, lid, smemV, ptrV, smemI, ptrI uint32) {
	cSent := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	c10 := kb.M.ConstantU32(kb.TU32, 10)

	// stage = 1..9 -> k = 1 << stage (2, 4, ..., 512)
	kb.ForU32DontUnroll(kb.C1, c10, kb.C1, func(stage uint32) {
		k := kb.Shl(kb.C1, stage)
		// step = 0..stage-1 -> sub = stage - 1 - step, j = 1 << sub
		kb.ForU32DontUnroll(kb.C0, stage, kb.C1, func(step uint32) {
			sub := kb.ISub(kb.ISub(stage, kb.C1), step)
			j := kb.Shl(kb.C1, sub)
			block := kb.Shr(lid, sub)
			off := kb.BitAnd(lid, kb.ISub(j, kb.C1))
			p := kb.IAdd(kb.Shl(block, kb.IAdd(sub, kb.C1)), off)
			q := kb.IAdd(p, j)

			aV := kb.LoadSharedF32(smemV, ptrV, p)
			aI := kb.LoadSharedU32(smemI, ptrI, p)
			bV := kb.LoadSharedF32(smemV, ptrV, q)
			bI := kb.LoadSharedU32(smemI, ptrI, q)

			aValid := kb.INe(aI, cSent)
			bValid := kb.INe(bI, cSent)

			aValBetter := kb.LogOr(kb.FGt(aV, bV), kb.LogAnd(kb.FEq(aV, bV), kb.ULt(aI, bI)))
			bValBetter := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))

			aBetter := kb.LogAnd(aValid, kb.LogOr(kb.LogNot(bValid), aValBetter))
			bBetter := kb.LogAnd(bValid, kb.LogOr(kb.LogNot(aValid), bValBetter))

			desc := kb.IEq(kb.BitAnd(p, k), kb.C0)
			doSwap := kb.Select(kb.TBool, desc, bBetter, aBetter)

			kb.If(doSwap, func() {
				kb.StoreSharedF32(smemV, ptrV, p, bV)
				kb.StoreSharedU32(smemI, ptrI, p, bI)
				kb.StoreSharedF32(smemV, ptrV, q, aV)
				kb.StoreSharedU32(smemI, ptrI, q, aI)
			})
			kb.WorkgroupBarrier()
		})
	})
}

// SampleTopKStage1Shader extracts exact per-WG Top-K (1 <= K <= 64) from pure-VRAM scLogitsDev
// using 64 WGs x 256 threads per batch token with dynamic threshold filtering + 512-element LDS Bitonic Sort.
// Output layout in PartAddr: [t][rank][wg] as (val: f32, id: u32) pairs so Stage 2 reads rank-major coalesced.
// Grid = (64, T, 1), local_size_x = 256.
func SampleTopKStage1Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64},
		[]uint32{0, 8, 16, 24, 32}, false)

	smemV, ptrV := kb.DeclareWorkgroupF32(512)
	smemI, ptrI := kb.DeclareWorkgroupU32(512)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(4) // [0]=candCnt, [1]=hasThresh, [2]=threshV_bits, [3]=threshI

	kb.BeginMain(localX)

	wg := kb.WGIdX()
	tRow := kb.WGIdY()
	lid := kb.LocalIdx()

	logitsAddr := kb.LoadPC(0, kb.TU64)
	partAddr := kb.LoadPC(1, kb.TU64)
	paramAddr := kb.LoadPC(2, kb.TU64)

	logitsF32 := kb.U64ToBuf(kb.PtrBufF32, logitsAddr)
	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	partU32 := kb.U64ToBuf(kb.PtrBufU32, partAddr)
	paramU32 := kb.U64ToBuf(kb.PtrBufU32, paramAddr)

	c14 := kb.M.ConstantU32(kb.TU32, 14)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c4096 := kb.M.ConstantU32(kb.TU32, GPUSamplePartStride)
	cStrideMinus1 := kb.M.ConstantU32(kb.TU32, 16383)
	cSent := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	vocabSize := kb.LoadU32(paramU32, kb.C16)
	topK := kb.LoadU32(paramU32, c18)
	rowOff := kb.IMul(tRow, vocabSize)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, cSent)
	})
	kb.WorkgroupBarrier()

	numIters := kb.Shr(kb.IAdd(vocabSize, cStrideMinus1), c14)
	wgLaneBase := kb.IAdd(kb.Shl(wg, kb.C8), lid) // wg*256 + lid
	lid2 := kb.IAdd(lid, c256)

	kb.ForU32DontUnroll(kb.C0, numIters, kb.C1, func(iter uint32) {
		idx := kb.IAdd(kb.Shl(iter, c14), wgLaneBase)
		hasTh := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C2))
		thI := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)

		kb.If(kb.ULt(idx, vocabSize), func() {
			v := kb.LoadF32(logitsF32, kb.IAdd(rowOff, idx))
			passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(idx, thI))))
			kb.If(passTh, func() {
				pos := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C1)
				kb.StoreSharedF32(smemV, ptrV, pos, v)
				kb.StoreSharedU32(smemI, ptrI, pos, idx)
			})
		})
		kb.WorkgroupBarrier()

		curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
		kb.If(kb.UGe(curCnt, c256), func() {
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

			kb.If(kb.IEq(lid, kb.C0), func() {
				kLast := kb.ISub(topK, kb.C1)
				lastI := kb.LoadSharedU32(smemI, ptrI, kLast)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, topK)
				kb.If(kb.INe(lastI, cSent), func() {
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C1)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadSharedF32(smemV, ptrV, kLast)))
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, lastI)
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	// Final pad & sort
	curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
	kb.If(kb.UGe(lid, curCnt), func() {
		kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
		kb.StoreSharedU32(smemI, ptrI, lid, cSent)
	})
	kb.If(kb.UGe(lid2, curCnt), func() {
		kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
		kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
	})
	kb.WorkgroupBarrier()

	emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

	// Emit topK candidates at [tRow][rank=lid][wg]
	kb.If(kb.ULt(lid, topK), func() {
		slot := kb.IAdd(kb.IMul(tRow, c4096), kb.IAdd(kb.Shl(lid, kb.C6), wg))
		pairOff := kb.Shl(slot, kb.C1)
		kb.StoreF32(partF32, pairOff, kb.LoadSharedF32(smemV, ptrV, lid))
		kb.StoreU32(partU32, kb.IAdd(pairOff, kb.C1), kb.LoadSharedU32(smemI, ptrI, lid))
	})

	return kb.EndMain()
}

// emitSplitMix64Uniform emits exact SplitMix64 matching engine.deterministicRand(seed, pos) bit-for-bit.
func emitSplitMix64Uniform(kb *KernelBuilder, seedU64, posU64 uint32) uint32 {
	c1U64 := kb.M.ConstantU64(kb.TU64, 1)
	cGamma := kb.M.ConstantU64(kb.TU64, 0x9E3779B97F4A7C15)
	cMul1 := kb.M.ConstantU64(kb.TU64, 0xBF58476D1CE4E5B9)
	cMul2 := kb.M.ConstantU64(kb.TU64, 0x94D049BB133111EB)
	c30 := kb.M.ConstantU64(kb.TU64, 30)
	c27 := kb.M.ConstantU64(kb.TU64, 27)
	c31 := kb.M.ConstantU64(kb.TU64, 31)
	c11 := kb.M.ConstantU64(kb.TU64, 11)
	cScale := kb.M.ConstantF64(kb.TF64, 1.0/float64(uint64(1)<<53))

	z := kb.IAddU64(seedU64, kb.IMulU64(kb.IAddU64(posU64, c1U64), cGamma))
	z = kb.IMulU64(kb.BitXorU64(z, kb.ShrU64(z, c30)), cMul1)
	z = kb.IMulU64(kb.BitXorU64(z, kb.ShrU64(z, c27)), cMul2)
	z = kb.BitXorU64(z, kb.ShrU64(z, c31))
	return kb.FMul64(kb.U64ToF64(kb.ShrU64(z, c11)), cScale)
}

// emitExpF64NonPos computes IEEE-754 float64 exp(x) for x <= 0 with <= 1 ULP accuracy
// via Cody-Waite range reduction + degree-13 Horner polynomial + exact 2^k exponent scaling.
func emitExpF64NonPos(kb *KernelBuilder, x uint32) uint32 {
	cMinX := kb.M.ConstantF64(kb.TF64, -708.0)
	cZero := kb.M.ConstantF64(kb.TF64, 0.0)
	cHalf := kb.M.ConstantF64(kb.TF64, 0.5)
	cLog2E := kb.M.ConstantF64(kb.TF64, math.Log2E)
	ln2Hi := math.Float64frombits(0x3fe62e42fee00000)
	ln2Lo := math.Ln2 - ln2Hi
	cLn2Hi := kb.M.ConstantF64(kb.TF64, ln2Hi)
	cLn2Lo := kb.M.ConstantF64(kb.TF64, ln2Lo)
	c1023 := kb.M.ConstantU32(kb.TU32, 1023)
	c52U64 := kb.M.ConstantU64(kb.TU64, 52)

	underflow := kb.FLt64(x, cMinX)
	xc := kb.Select(kb.TF64, underflow, cMinX, x)

	// xc <= 0 -> round-to-nearest integer via trunc(xc*log2(e) - 0.5)
	kS32 := kb.F64ToS32(kb.FSub64(kb.FMul64(xc, cLog2E), cHalf))
	kf := kb.S32ToF64(kS32)
	r := kb.FSub64(kb.FSub64(xc, kb.FMul64(kf, cLn2Hi)), kb.FMul64(kf, cLn2Lo))

	// Degree-13 Taylor/Horner polynomial over |r| <= ln(2)/2 (~0.3466): max truncation err < 5e-18 < 2^-53
	coeffs := []float64{
		1.0 / 6227020800.0, // 1/13!
		1.0 / 479001600.0,  // 1/12!
		1.0 / 39916800.0,   // 1/11!
		1.0 / 3628800.0,    // 1/10!
		1.0 / 362880.0,     // 1/9!
		1.0 / 40320.0,      // 1/8!
		1.0 / 5040.0,       // 1/7!
		1.0 / 720.0,        // 1/6!
		1.0 / 120.0,        // 1/5!
		1.0 / 24.0,         // 1/4!
		1.0 / 6.0,          // 1/3!
		0.5,                // 1/2!
		1.0,                // 1/1!
		1.0,                // 1/0!
	}
	p := kb.M.ConstantF64(kb.TF64, coeffs[0])
	for i := 1; i < len(coeffs); i++ {
		p = kb.FAdd64(kb.FMul64(p, r), kb.M.ConstantF64(kb.TF64, coeffs[i]))
	}

	expBias := kb.IAdd(kb.BitcastU32(kS32), c1023)
	scale := kb.U64BitsToF64(kb.ShlU64(kb.U32ToU64(expBias), c52U64))
	return kb.Select(kb.TF64, underflow, cZero, kb.FMul64(p, scale))
}

// SampleVerifyStage2Shader is a single-WG GPU controller that merges Stage-1 Top-K partials per token,
// runs exact Temperature/Softmax/Top-p, SplitMix64 PRNG, Leviathan/Chen rejection sampling, and </think>
// temperature-split truncation entirely on GPU, writing the 96-byte GPUSampleOut to HOST_CACHED memory.
// useF64Exp=true uses IEEE-754 float64 Cody-Waite exp (<=1 ULP vs Go math.Exp);
// useF64Exp=false uses hardware float32 exp converted to float64 (for accuracy/speed comparison).
// Grid = (1, 1, 1), local_size_x = 256.
func SampleVerifyStage2Shader(useF64Exp bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64},
		[]uint32{0, 8, 16, 24, 32}, false)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	kb.EnableFloat64()

	smemV, ptrV := kb.DeclareWorkgroupF32(512)
	smemI, ptrI := kb.DeclareWorkgroupU32(512)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(4)
	smemProbs, ptrProbs := kb.DeclareWorkgroupF64(64)
	smemQID, ptrQID := kb.DeclareWorkgroupU32(64)
	smemQProb, ptrQProb := kb.DeclareWorkgroupF64(64)
	smemQMeta, ptrQMeta := kb.DeclareWorkgroupU32(2)     // [0]=qCount
	smemQDraftP, ptrQDraftP := kb.DeclareWorkgroupF64(1) // [0]=qDraftProb
	// state: [0]=curThinking, [1]=done, [2]=commitCount, [3]=lastRIndex, [4]=nextBaseTok, [5]=truncAtThinkEnd, [6]=emittedCount
	smemState, ptrState := kb.DeclareWorkgroupU32(8)
	smemEmit, ptrEmit := kb.DeclareWorkgroupU32(16)

	kb.BeginMain(localX)
	// All StorageFunction locals declared strictly at top of entry block
	vValidK := kb.DeclareLocal(kb.TU32)
	vCut := kb.DeclareLocal(kb.TU32)
	vFound := kb.DeclareLocal(kb.TU32)
	vChosen := kb.DeclareLocal(kb.TU32)
	vAccepted := kb.DeclareLocal(kb.TU32)
	vOutTok := kb.DeclareLocal(kb.TU32)
	vDraftIdx := kb.DeclareLocal(kb.TU32)
	vLastOther := kb.DeclareLocal(kb.TU32)
	vSum := kb.DeclareLocal(kb.TF64)
	vCum := kb.DeclareLocal(kb.TF64)
	vPDraft := kb.DeclareLocal(kb.TF64)
	vQVal := kb.DeclareLocal(kb.TF64)

	lid := kb.LocalIdx()
	partAddr := kb.LoadPC(1, kb.TU64)
	paramAddr := kb.LoadPC(2, kb.TU64)
	outAddr := kb.LoadPC(4, kb.TU64)

	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	partU32 := kb.U64ToBuf(kb.PtrBufU32, partAddr)
	paramU32 := kb.U64ToBuf(kb.PtrBufU32, paramAddr)
	paramU64 := kb.U64ToBuf(kb.PtrBufU64, paramAddr)
	paramF64 := kb.U64ToBuf(kb.PtrBufF64, paramAddr)
	outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)

	c17 := kb.M.ConstantU32(kb.TU32, 17)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c19 := kb.M.ConstantU32(kb.TU32, 19)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c21 := kb.M.ConstantU32(kb.TU32, 21)
	c22 := kb.M.ConstantU32(kb.TU32, 22)
	c23 := kb.M.ConstantU32(kb.TU32, 23)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c64 := kb.M.ConstantU32(kb.TU32, GPUSampleMaxTopK)
	c10U64 := kb.M.ConstantU64(kb.TU64, 10)
	cZeroU64 := kb.M.ConstantU64(kb.TU64, 0)
	c255 := kb.M.ConstantU32(kb.TU32, 255)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c4096 := kb.M.ConstantU32(kb.TU32, GPUSamplePartStride)
	cSent := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)
	cF64Zero := kb.M.ConstantF64(kb.TF64, 0.0)
	cF64One := kb.M.ConstantF64(kb.TF64, 1.0)
	cResSalt := kb.M.ConstantU64(kb.TU64, 0x517CC1B727220A95)

	temp := kb.LoadF64(paramF64, kb.C0)
	thinkTemp := kb.LoadF64(paramF64, kb.C1)
	topP := kb.LoadF64(paramF64, kb.C2)
	seed := kb.LoadU64(paramU64, kb.C6)
	startPos := kb.LoadU64(paramU64, kb.C7)
	draftDistAddr := kb.LoadU64(paramU64, c20)

	batchT := kb.LoadU32(paramU32, c17)
	topK := kb.LoadU32(paramU32, c18)
	flags := kb.LoadU32(paramU32, c19)
	tokThinkStart := kb.LoadU32(paramU32, c21)
	tokThinkEnd := kb.LoadU32(paramU32, c22)
	draftDistSteps := kb.LoadU32(paramU32, c23)

	hasThinkSplit := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	isSpec := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreSharedU32(smemState, ptrState, kb.C0, kb.BitAnd(flags, kb.C1)) // curThinking
		kb.StoreSharedU32(smemState, ptrState, kb.C1, kb.C0)                   // done
		kb.StoreSharedU32(smemState, ptrState, kb.C2, kb.C0)                   // commitCount
		kb.StoreSharedU32(smemState, ptrState, kb.C3, kb.C0)                   // lastRIndex
		kb.StoreSharedU32(smemState, ptrState, kb.C4, kb.C0)                   // nextBaseTok
		kb.StoreSharedU32(smemState, ptrState, kb.C5, kb.C0)                   // truncAtThinkEnd
		kb.StoreSharedU32(smemState, ptrState, kb.C6, kb.C0)                   // emittedCount
	})
	kb.WorkgroupBarrier()

	totalParts := kb.Shl(topK, kb.C6) // topK * 64
	partIters := kb.Shr(kb.IAdd(totalParts, c255), kb.C8)
	lid2 := kb.IAdd(lid, c256)
	lastStep := kb.ISub(batchT, kb.C1)

	kb.ForU32DontUnroll(kb.C0, batchT, kb.C1, func(step uint32) {
		isDone := kb.LoadSharedU32(smemState, ptrState, kb.C1)
		kb.If(kb.IEq(isDone, kb.C0), func() {
			// --- Phase A: Merge 64*topK partials for token row `step` into exact sorted Top-K ---
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, cSent)
			})
			kb.WorkgroupBarrier()

			stepBase := kb.IMul(step, c4096)
			kb.ForU32DontUnroll(kb.C0, partIters, kb.C1, func(pIter uint32) {
				idx := kb.IAdd(kb.Shl(pIter, kb.C8), lid)
				hasTh := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
				thV := kb.U32BitsToF32(kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C2))
				thI := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)

				kb.If(kb.ULt(idx, totalParts), func() {
					pairOff := kb.Shl(kb.IAdd(stepBase, idx), kb.C1)
					v := kb.LoadF32(partF32, pairOff)
					id := kb.LoadU32(partU32, kb.IAdd(pairOff, kb.C1))
					valid := kb.INe(id, cSent)
					passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(id, thI))))
					kb.If(kb.LogAnd(valid, passTh), func() {
						pos := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C1)
						kb.StoreSharedF32(smemV, ptrV, pos, v)
						kb.StoreSharedU32(smemI, ptrI, pos, id)
					})
				})
				kb.WorkgroupBarrier()

				curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
				kb.If(kb.UGe(curCnt, c256), func() {
					kb.If(kb.UGe(lid, curCnt), func() {
						kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
						kb.StoreSharedU32(smemI, ptrI, lid, cSent)
					})
					kb.If(kb.UGe(lid2, curCnt), func() {
						kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
						kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
					})
					kb.WorkgroupBarrier()

					emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

					kb.If(kb.IEq(lid, kb.C0), func() {
						kLast := kb.ISub(topK, kb.C1)
						lastI := kb.LoadSharedU32(smemI, ptrI, kLast)
						kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, topK)
						kb.If(kb.INe(lastI, cSent), func() {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C1)
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadSharedF32(smemV, ptrV, kLast)))
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, lastI)
						})
					})
					kb.WorkgroupBarrier()
				})
			})

			curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

			// --- Phase B: Parallel exp((v - maxV) / effTemp) across lanes 0..topK-1 ---
			curThink := kb.LoadSharedU32(smemState, ptrState, kb.C0)
			useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(thinkTemp, cF64Zero))
			effTemp := kb.Select(kb.TF64, useThinkT, thinkTemp, temp)
			tempPos := kb.FGt64(effTemp, cF64Zero)

			kb.If(tempPos, func() {
				maxV64 := kb.F32ToF64(kb.LoadSharedF32(smemV, ptrV, kb.C0))
				invT := kb.FDiv64(cF64One, effTemp)
				kb.If(kb.ULt(lid, topK), func() {
					id := kb.LoadSharedU32(smemI, ptrI, lid)
					kb.IfElse(kb.INe(id, cSent), func() {
						x := kb.FMul64(kb.FSub64(kb.F32ToF64(kb.LoadSharedF32(smemV, ptrV, lid)), maxV64), invT)
						var p uint32
						if useF64Exp {
							p = emitExpF64NonPos(kb, x)
						} else {
							p = kb.F32ToF64(kb.Exp(kb.F64ToF32(x)))
						}
						kb.StoreSharedF64(smemProbs, ptrProbs, lid, p)
					}, func() {
						kb.StoreSharedF64(smemProbs, ptrProbs, lid, cF64Zero)
					})
				})
				// Concurrently stage step's full draft distribution q(x) into LDS when present
				hasStepQ := kb.LogAnd(isSpec, kb.LogAnd(kb.ULt(step, draftDistSteps), kb.INeU64(draftDistAddr, cZeroU64)))
				kb.IfElse(hasStepQ, func() {
					stepQAddr := kb.IAddU64(draftDistAddr, kb.ShlU64(kb.U32ToU64(step), c10U64))
					stepQU32 := kb.U64ToBuf(kb.PtrBufU32, stepQAddr)
					stepQF64 := kb.U64ToBuf(kb.PtrBufF64, stepQAddr)
					rawQCnt := kb.LoadU32(stepQU32, kb.C0)
					qCnt := kb.Select(kb.TU32, kb.UGt(rawQCnt, c64), c64, rawQCnt)
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreSharedU32(smemQMeta, ptrQMeta, kb.C0, qCnt)
						kb.StoreSharedF64(smemQDraftP, ptrQDraftP, kb.C0, kb.LoadF64(stepQF64, kb.C1))
					})
					kb.If(kb.ULt(lid, qCnt), func() {
						kb.StoreSharedU32(smemQID, ptrQID, lid, kb.LoadU32(stepQU32, kb.IAdd(kb.C4, lid)))
						kb.StoreSharedF64(smemQProb, ptrQProb, lid, kb.LoadF64(stepQF64, kb.IAdd(c34, lid)))
					})
				}, func() {
					kb.If(kb.IEq(lid, kb.C0), func() {
						kb.StoreSharedU32(smemQMeta, ptrQMeta, kb.C0, kb.C0)
						kb.StoreSharedF64(smemQDraftP, ptrQDraftP, kb.C0, cF64Zero)
					})
				})
			})
			kb.WorkgroupBarrier()

			// --- Phase C: Thread 0 runs Softmax norm + Top-p + SplitMix64 + Sample/Verify + state update ---
			kb.If(kb.IEq(lid, kb.C0), func() {
				truncFlag := kb.LoadSharedU32(smemState, ptrState, kb.C5)
				isBonus := kb.LogOr(kb.LogNot(isSpec), kb.LogOr(kb.IEq(step, lastStep), kb.INe(truncFlag, kb.C0)))
				posU64 := kb.IAddU64(startPos, kb.U32ToU64(step))

				kb.IfElse(kb.FLe64(effTemp, cF64Zero), func() {
					// Greedy path (temp <= 0)
					bestTok := kb.LoadSharedU32(smemI, ptrI, kb.C0)
					kb.StoreLocal(vOutTok, bestTok)
					kb.IfElse(isBonus, func() {
						kb.StoreLocal(vAccepted, kb.C1)
					}, func() {
						draftTok := kb.LoadU32(paramU32, kb.IAdd(c24, step))
						kb.StoreLocal(vAccepted, kb.Select(kb.TU32, kb.IEq(bestTok, draftTok), kb.C1, kb.C0))
					})
				}, func() {
					// Stochastic path (effTemp > 0)
					// 1. Count validK and compute sum of exp
					kb.StoreLocal(vValidK, kb.C0)
					kb.StoreLocal(vSum, cF64Zero)
					kb.ForU32DontUnroll(kb.C0, topK, kb.C1, func(j uint32) {
						idj := kb.LoadSharedU32(smemI, ptrI, j)
						kb.If(kb.INe(idj, cSent), func() {
							kb.StoreLocal(vValidK, kb.IAdd(j, kb.C1))
							kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(kb.TF64, vSum), kb.LoadSharedF64(smemProbs, ptrProbs, j)))
						})
					})
					validK := kb.LoadLocal(kb.TU32, vValidK)
					sumExp := kb.LoadLocal(kb.TF64, vSum)
					kb.ForU32DontUnroll(kb.C0, validK, kb.C1, func(j uint32) {
						pj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
						kb.StoreSharedF64(smemProbs, ptrProbs, j, kb.FDiv64(pj, sumExp))
					})

					// 2. Apply Top-p cutoff & renormalize (exact match to sampler.applyTopP)
					kb.StoreLocal(vCut, validK)
					applyP := kb.LogAnd(kb.FGt64(topP, cF64Zero), kb.FLt64(topP, cF64One))
					kb.If(applyP, func() {
						kb.StoreLocal(vCum, cF64Zero)
						kb.StoreLocal(vFound, kb.C0)
						kb.ForU32DontUnroll(kb.C0, validK, kb.C1, func(j uint32) {
							kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
								nc := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), kb.LoadSharedF64(smemProbs, ptrProbs, j))
								kb.StoreLocal(vCum, nc)
								kb.If(kb.FGe64(nc, topP), func() {
									kb.StoreLocal(vCut, kb.IAdd(j, kb.C1))
									kb.StoreLocal(vFound, kb.C1)
								})
							})
						})
						cutVal := kb.LoadLocal(kb.TU32, vCut)
						kb.StoreLocal(vSum, cF64Zero)
						kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
							kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(kb.TF64, vSum), kb.LoadSharedF64(smemProbs, ptrProbs, j)))
						})
						sumCut := kb.LoadLocal(kb.TF64, vSum)
						kb.If(kb.FGt64(sumCut, cF64Zero), func() {
							kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
								pj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
								kb.StoreSharedF64(smemProbs, ptrProbs, j, kb.FDiv64(pj, sumCut))
							})
						})
					})

					cutVal := kb.LoadLocal(kb.TU32, vCut)
					u1 := emitSplitMix64Uniform(kb, seed, posU64)

					kb.IfElse(isBonus, func() {
						// Standard Sample from (cands[:cut], probs[:cut])
						kb.StoreLocal(vCum, cF64Zero)
						kb.StoreLocal(vFound, kb.C0)
						kb.StoreLocal(vChosen, kb.LoadSharedU32(smemI, ptrI, kb.ISub(cutVal, kb.C1)))
						kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
							kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
								na := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), kb.LoadSharedF64(smemProbs, ptrProbs, j))
								kb.StoreLocal(vCum, na)
								kb.If(kb.FLt64(u1, na), func() {
									kb.StoreLocal(vChosen, kb.LoadSharedU32(smemI, ptrI, j))
									kb.StoreLocal(vFound, kb.C1)
								})
							})
						})
						kb.StoreLocal(vAccepted, kb.C1)
						kb.StoreLocal(vOutTok, kb.LoadLocal(kb.TU32, vChosen))
					}, func() {
						// Leviathan/Chen rejection sampling against draftTok (full distribution q when present, else Dirac-delta)
						draftTok := kb.LoadU32(paramU32, kb.IAdd(c24, step))
						kb.StoreLocal(vPDraft, cF64Zero)
						kb.StoreLocal(vDraftIdx, cSent)
						kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
							kb.If(kb.IEq(kb.LoadSharedU32(smemI, ptrI, j), draftTok), func() {
								kb.StoreLocal(vPDraft, kb.LoadSharedF64(smemProbs, ptrProbs, j))
								kb.StoreLocal(vDraftIdx, j)
							})
						})
						pDraft := kb.LoadLocal(kb.TF64, vPDraft)
						qCnt := kb.LoadSharedU32(smemQMeta, ptrQMeta, kb.C0)
						qDraftP := kb.LoadSharedF64(smemQDraftP, ptrQDraftP, kb.C0)
						useFullDist := kb.LogAnd(kb.UGt(qCnt, kb.C0), kb.FGt64(qDraftP, cF64Zero))

						kb.IfElse(useFullDist, func() {
							// Full-distribution acceptance: accept with min(1, p(d)/q(d)), i.e. p(d) >= q(d) || u1*q(d) < p(d)
							accFull := kb.LogOr(kb.FGe64(pDraft, qDraftP), kb.FLt64(kb.FMul64(u1, qDraftP), pDraft))
							kb.IfElse(accFull, func() {
								kb.StoreLocal(vAccepted, kb.C1)
								kb.StoreLocal(vOutTok, draftTok)
							}, func() {
								// Compute residual r[j] = max(0, p[j] - q(id[j])) in-place in smemProbs[0..cutVal-1]
								kb.StoreLocal(vSum, cF64Zero)
								firstTok := kb.LoadSharedU32(smemI, ptrI, kb.C0)
								kb.StoreLocal(vLastOther, firstTok)
								kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
									idj := kb.LoadSharedU32(smemI, ptrI, j)
									pj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
									kb.StoreLocal(vQVal, cF64Zero)
									kb.ForU32DontUnroll(kb.C0, qCnt, kb.C1, func(k uint32) {
										kb.If(kb.IEq(kb.LoadSharedU32(smemQID, ptrQID, k), idj), func() {
											kb.StoreLocal(vQVal, kb.LoadSharedF64(smemQProb, ptrQProb, k))
										})
									})
									diff := kb.FSub64(pj, kb.LoadLocal(kb.TF64, vQVal))
									rj := kb.Select(kb.TF64, kb.FGt64(diff, cF64Zero), diff, cF64Zero)
									kb.StoreSharedF64(smemProbs, ptrProbs, j, rj)
									kb.If(kb.FGt64(rj, cF64Zero), func() {
										kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(kb.TF64, vSum), rj))
										kb.StoreLocal(vLastOther, idj)
									})
								})
								remSum := kb.LoadLocal(kb.TF64, vSum)
								kb.IfElse(kb.FLe64(remSum, cF64Zero), func() {
									kb.StoreLocal(vAccepted, kb.C1)
									kb.StoreLocal(vOutTok, draftTok)
								}, func() {
									uRes := emitSplitMix64Uniform(kb, kb.BitXorU64(seed, cResSalt), posU64)
									target := kb.FMul64(uRes, remSum)
									kb.StoreLocal(vCum, cF64Zero)
									kb.StoreLocal(vFound, kb.C0)
									kb.StoreLocal(vChosen, kb.LoadLocal(kb.TU32, vLastOther))
									kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
										rj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
										kb.If(kb.LogAnd(kb.FGt64(rj, cF64Zero), kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0)), func() {
											na := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), rj)
											kb.StoreLocal(vCum, na)
											kb.If(kb.FLt64(target, na), func() {
												kb.StoreLocal(vChosen, kb.LoadSharedU32(smemI, ptrI, j))
												kb.StoreLocal(vFound, kb.C1)
											})
										})
									})
									kb.StoreLocal(vAccepted, kb.C0)
									kb.StoreLocal(vOutTok, kb.LoadLocal(kb.TU32, vChosen))
								})
							})
						}, func() {
							// Dirac-delta fallback (Suffix/Shadow or no full draft dist)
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
									dIdx := kb.LoadLocal(kb.TU32, vDraftIdx)
									firstTok := kb.LoadSharedU32(smemI, ptrI, kb.C0)
									kb.StoreLocal(vCum, cF64Zero)
									kb.StoreLocal(vFound, kb.C0)
									kb.StoreLocal(vLastOther, firstTok)
									kb.StoreLocal(vChosen, firstTok)
									kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
										kb.If(kb.INe(j, dIdx), func() {
											idj := kb.LoadSharedU32(smemI, ptrI, j)
											kb.StoreLocal(vLastOther, idj)
											kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
												na := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), kb.LoadSharedF64(smemProbs, ptrProbs, j))
												kb.StoreLocal(vCum, na)
												kb.If(kb.FLt64(target, na), func() {
													kb.StoreLocal(vChosen, idj)
													kb.StoreLocal(vFound, kb.C1)
												})
											})
										})
									})
									kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
										kb.StoreLocal(vChosen, kb.LoadLocal(kb.TU32, vLastOther))
									})
									kb.StoreLocal(vAccepted, kb.C0)
									kb.StoreLocal(vOutTok, kb.LoadLocal(kb.TU32, vChosen))
								})
							})
						})
					})
				})

				// Update emitted tokens, thinking state, and loop termination
				outTok := kb.LoadLocal(kb.TU32, vOutTok)
				acc := kb.LoadLocal(kb.TU32, vAccepted)
				kb.StoreSharedU32(smemEmit, ptrEmit, step, outTok)
				kb.StoreSharedU32(smemState, ptrState, kb.C6, kb.IAdd(step, kb.C1))

				prevThink := curThink
				nextThink := kb.Select(kb.TU32, kb.IEq(outTok, tokThinkStart), kb.C1,
					kb.Select(kb.TU32, kb.IEq(outTok, tokThinkEnd), kb.C0, prevThink))
				kb.StoreSharedU32(smemState, ptrState, kb.C0, nextThink)

				finishNow := kb.LogOr(isBonus, kb.IEq(acc, kb.C0))
				kb.IfElse(finishNow, func() {
					kb.StoreSharedU32(smemState, ptrState, kb.C2, kb.IAdd(step, kb.C1)) // commitCount
					kb.StoreSharedU32(smemState, ptrState, kb.C3, step)                 // lastRIndex
					kb.StoreSharedU32(smemState, ptrState, kb.C4, outTok)               // nextBaseTok
					kb.StoreSharedU32(smemState, ptrState, kb.C1, kb.C1)                // done = 1
				}, func() {
					// Accepted non-bonus draft: check </think> temperature-split boundary!
					hitThinkBoundary := kb.LogAnd(hasThinkSplit, kb.LogAnd(kb.INe(prevThink, kb.C0), kb.IEq(outTok, tokThinkEnd)))
					kb.If(hitThinkBoundary, func() {
						kb.StoreSharedU32(smemState, ptrState, kb.C5, kb.C1) // next step runs as bonus in answer temp & finishes!
					})
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	// Thread 0 writes 96-byte GPUSampleOut to HOST_CACHED OutAddr with Device Release|MakeAvailable barrier
	kb.If(kb.IEq(lid, kb.C0), func() {
		commitCnt := kb.LoadSharedU32(smemState, ptrState, kb.C2)
		lastRIdx := kb.LoadSharedU32(smemState, ptrState, kb.C3)
		nextBase := kb.LoadSharedU32(smemState, ptrState, kb.C4)
		endThink := kb.BitAnd(kb.LoadSharedU32(smemState, ptrState, kb.C0), kb.C1)
		truncEnd := kb.BitAnd(kb.LoadSharedU32(smemState, ptrState, kb.C5), kb.C1)
		outFlags := kb.BitOr(endThink, kb.Shl(truncEnd, kb.C1))
		emitCnt := kb.LoadSharedU32(smemState, ptrState, kb.C6)

		kb.StoreU32(outU32, kb.C0, commitCnt)
		kb.StoreU32(outU32, kb.C1, lastRIdx)
		kb.StoreU32(outU32, kb.C2, nextBase)
		kb.StoreU32(outU32, kb.C3, outFlags)
		kb.StoreU32(outU32, kb.C4, emitCnt)
		kb.StoreU32(outU32, kb.C5, kb.C0)
		kb.StoreU32(outU32, kb.C6, kb.C0)
		kb.StoreU32(outU32, kb.C7, kb.C0)

		kb.ForU32DontUnroll(kb.C0, emitCnt, kb.C1, func(j uint32) {
			kb.StoreU32(outU32, kb.IAdd(kb.C8, j), kb.LoadSharedU32(smemEmit, ptrEmit, j))
		})

		cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
		cSemRel := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable)
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRel)
	})

	return kb.EndMain()
}

// MTPSampleStage2GateShader merges 64xTopK Stage-1 partials from SampleTopKStage1Shader for one MTP step,
// samples a draft token d ~ q(x) from the exact (temp, top_k, top_p) MTP distribution using an independent
// SplitMix64 stream (GPUSampleDraftSalt), writes (draftIdx, q(d)) to OutAddr for GPU loopback, writes the
// full normalized distribution DraftDistStep (mapped to full vocab IDs) to DistOutAddr, and updates the
// GPU early-stop indirect dispatch gate in CtrlAddr.
// Grid = (1, 1, 1) (direct for Step 0, indirect-gated for Step >= 1), local_size_x = 256.
func MTPSampleStage2GateShader(useF64Exp bool) []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}, false)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	kb.EnableFloat64()

	smemV, ptrV := kb.DeclareWorkgroupF32(512)
	smemI, ptrI := kb.DeclareWorkgroupU32(512)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(4)
	smemProbs, ptrProbs := kb.DeclareWorkgroupF64(64)
	smemMeta, ptrMeta := kb.DeclareWorkgroupU32(4) // [0]=cutVal, [1]=stopU32, [2]=curThink

	kb.BeginMain(localX)
	vValidK := kb.DeclareLocal(kb.TU32)
	vCut := kb.DeclareLocal(kb.TU32)
	vFound := kb.DeclareLocal(kb.TU32)
	vChosenRank := kb.DeclareLocal(kb.TU32)
	vFullID := kb.DeclareLocal(kb.TU32)
	vStepConf := kb.DeclareLocal(kb.TF32)
	vSum := kb.DeclareLocal(kb.TF64)
	vCum := kb.DeclareLocal(kb.TF64)

	lid := kb.LocalIdx()
	partAddr := kb.LoadPC(0, kb.TU64)
	paramAddr := kb.LoadPC(1, kb.TU64)
	vocabMapAddr := kb.LoadPC(2, kb.TU64)
	outAddr := kb.LoadPC(3, kb.TU64)
	outHdrAddr := kb.LoadPC(4, kb.TU64)
	distOutAddr := kb.LoadPC(5, kb.TU64)
	ctrlAddr := kb.LoadPC(6, kb.TU64)
	cfgAddr := kb.LoadPC(7, kb.TU64)
	stepIdx := kb.LoadPC(8, kb.TU32)
	isLast := kb.LoadPC(9, kb.TU32)

	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	partU32 := kb.U64ToBuf(kb.PtrBufU32, partAddr)
	paramU32 := kb.U64ToBuf(kb.PtrBufU32, paramAddr)
	paramU64 := kb.U64ToBuf(kb.PtrBufU64, paramAddr)
	paramF64 := kb.U64ToBuf(kb.PtrBufF64, paramAddr)

	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c19 := kb.M.ConstantU32(kb.TU32, 19)
	c21 := kb.M.ConstantU32(kb.TU32, 21)
	c22 := kb.M.ConstantU32(kb.TU32, 22)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c255 := kb.M.ConstantU32(kb.TU32, 255)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cSent := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)
	cF64Zero := kb.M.ConstantF64(kb.TF64, 0.0)
	cF64One := kb.M.ConstantF64(kb.TF64, 1.0)
	cZeroU64 := kb.M.ConstantU64(kb.TU64, 0)
	cDraftSalt := kb.M.ConstantU64(kb.TU64, GPUSampleDraftSalt)

	temp := kb.LoadF64(paramF64, kb.C0)
	thinkTemp := kb.LoadF64(paramF64, kb.C1)
	topP := kb.LoadF64(paramF64, kb.C2)
	seed := kb.LoadU64(paramU64, kb.C6)
	startPos := kb.LoadU64(paramU64, kb.C7)

	topK := kb.LoadU32(paramU32, c18)
	flags := kb.LoadU32(paramU32, c19)
	tokThinkStart := kb.LoadU32(paramU32, c21)
	tokThinkEnd := kb.LoadU32(paramU32, c22)

	hasVocabMap := kb.INeU64(vocabMapAddr, cZeroU64)
	hasOutHdr := kb.INeU64(outHdrAddr, cZeroU64)
	hasDistOut := kb.INeU64(distOutAddr, cZeroU64)
	hasCtrl := kb.INeU64(ctrlAddr, cZeroU64)
	hasCfg := kb.INeU64(cfgAddr, cZeroU64)
	isStep0 := kb.IEq(stepIdx, kb.C0)

	// --- Phase A: Merge 64*topK partials into exact sorted Top-K ---
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, cSent)
		initThink := kb.BitAnd(flags, kb.C1)
		kb.StoreSharedU32(smemMeta, ptrMeta, kb.C2, initThink)
		kb.If(kb.LogAnd(kb.LogNot(isStep0), hasCtrl), func() {
			ctrlU32 := kb.U64ToBuf(kb.PtrBufU32, ctrlAddr)
			kb.StoreSharedU32(smemMeta, ptrMeta, kb.C2, kb.LoadU32(ctrlU32, kb.C3))
		})
	})
	kb.WorkgroupBarrier()

	totalParts := kb.Shl(topK, kb.C6)
	partIters := kb.Shr(kb.IAdd(totalParts, c255), kb.C8)
	lid2 := kb.IAdd(lid, c256)

	kb.ForU32DontUnroll(kb.C0, partIters, kb.C1, func(pIter uint32) {
		idx := kb.IAdd(kb.Shl(pIter, kb.C8), lid)
		hasTh := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
		thV := kb.U32BitsToF32(kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C2))
		thI := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)

		kb.If(kb.ULt(idx, totalParts), func() {
			pairOff := kb.Shl(idx, kb.C1)
			v := kb.LoadF32(partF32, pairOff)
			id := kb.LoadU32(partU32, kb.IAdd(pairOff, kb.C1))
			valid := kb.INe(id, cSent)
			passTh := kb.LogOr(kb.IEq(hasTh, kb.C0), kb.LogOr(kb.FGt(v, thV), kb.LogAnd(kb.FEq(v, thV), kb.ULt(id, thI))))
			kb.If(kb.LogAnd(valid, passTh), func() {
				pos := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C1)
				kb.StoreSharedF32(smemV, ptrV, pos, v)
				kb.StoreSharedU32(smemI, ptrI, pos, id)
			})
		})
		kb.WorkgroupBarrier()

		curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
		kb.If(kb.UGe(curCnt, c256), func() {
			kb.If(kb.UGe(lid, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid, cSent)
			})
			kb.If(kb.UGe(lid2, curCnt), func() {
				kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
				kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
			})
			kb.WorkgroupBarrier()

			emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

			kb.If(kb.IEq(lid, kb.C0), func() {
				kLast := kb.ISub(topK, kb.C1)
				lastI := kb.LoadSharedU32(smemI, ptrI, kLast)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, topK)
				kb.If(kb.INe(lastI, cSent), func() {
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C1)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.F32ToU32Bits(kb.LoadSharedF32(smemV, ptrV, kLast)))
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, lastI)
				})
			})
			kb.WorkgroupBarrier()
		})
	})

	curCnt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
	kb.If(kb.UGe(lid, curCnt), func() {
		kb.StoreSharedF32(smemV, ptrV, lid, cNegInf)
		kb.StoreSharedU32(smemI, ptrI, lid, cSent)
	})
	kb.If(kb.UGe(lid2, curCnt), func() {
		kb.StoreSharedF32(smemV, ptrV, lid2, cNegInf)
		kb.StoreSharedU32(smemI, ptrI, lid2, cSent)
	})
	kb.WorkgroupBarrier()

	emitBitonicSort512Desc(kb, lid, smemV, ptrV, smemI, ptrI)

	// --- Phase B: Parallel exp((v - maxV) / effTemp) ---
	curThink := kb.LoadSharedU32(smemMeta, ptrMeta, kb.C2)
	useThinkT := kb.LogAnd(kb.INe(curThink, kb.C0), kb.FGe64(thinkTemp, cF64Zero))
	effTemp := kb.Select(kb.TF64, useThinkT, thinkTemp, temp)
	tempPos := kb.FGt64(effTemp, cF64Zero)

	kb.If(tempPos, func() {
		maxV64 := kb.F32ToF64(kb.LoadSharedF32(smemV, ptrV, kb.C0))
		invT := kb.FDiv64(cF64One, effTemp)
		kb.If(kb.ULt(lid, topK), func() {
			id := kb.LoadSharedU32(smemI, ptrI, lid)
			kb.IfElse(kb.INe(id, cSent), func() {
				x := kb.FMul64(kb.FSub64(kb.F32ToF64(kb.LoadSharedF32(smemV, ptrV, lid)), maxV64), invT)
				var p uint32
				if useF64Exp {
					p = emitExpF64NonPos(kb, x)
				} else {
					p = kb.F32ToF64(kb.Exp(kb.F64ToF32(x)))
				}
				kb.StoreSharedF64(smemProbs, ptrProbs, lid, p)
			}, func() {
				kb.StoreSharedF64(smemProbs, ptrProbs, lid, cF64Zero)
			})
		})
	})
	kb.WorkgroupBarrier()

	// --- Phase C: Thread 0 runs Softmax + Top-p + SplitMix64 sample + DraftDist header + Gate update ---
	kb.If(kb.IEq(lid, kb.C0), func() {
		outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)
		outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)

		kb.IfElse(kb.FLe64(effTemp, cF64Zero), func() {
			bestDraftIdx := kb.LoadSharedU32(smemI, ptrI, kb.C0)
			kb.StoreLocal(vFullID, bestDraftIdx)
			kb.If(hasVocabMap, func() {
				vmapU32 := kb.U64ToBuf(kb.PtrBufU32, vocabMapAddr)
				kb.StoreLocal(vFullID, kb.LoadU32(vmapU32, bestDraftIdx))
			})
			kb.StoreU32(outU32, kb.C0, bestDraftIdx)
			kb.StoreF32(outF32, kb.C1, kb.CF1)
			kb.If(hasDistOut, func() {
				distU32 := kb.U64ToBuf(kb.PtrBufU32, distOutAddr)
				distF64 := kb.U64ToBuf(kb.PtrBufF64, distOutAddr)
				kb.StoreU32(distU32, kb.C0, kb.C0) // Count = 0 -> Dirac-delta
				kb.StoreU32(distU32, kb.C1, kb.LoadLocal(kb.TU32, vFullID))
				kb.StoreF64(distF64, kb.C1, cF64One)
			})
			kb.StoreSharedU32(smemMeta, ptrMeta, kb.C0, kb.C0)
			kb.StoreLocal(vStepConf, kb.CF1)
		}, func() {
			kb.StoreLocal(vValidK, kb.C0)
			kb.StoreLocal(vSum, cF64Zero)
			kb.ForU32DontUnroll(kb.C0, topK, kb.C1, func(j uint32) {
				idj := kb.LoadSharedU32(smemI, ptrI, j)
				kb.If(kb.INe(idj, cSent), func() {
					kb.StoreLocal(vValidK, kb.IAdd(j, kb.C1))
					kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(kb.TF64, vSum), kb.LoadSharedF64(smemProbs, ptrProbs, j)))
				})
			})
			validK := kb.LoadLocal(kb.TU32, vValidK)
			sumExp := kb.LoadLocal(kb.TF64, vSum)
			kb.ForU32DontUnroll(kb.C0, validK, kb.C1, func(j uint32) {
				pj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
				kb.StoreSharedF64(smemProbs, ptrProbs, j, kb.FDiv64(pj, sumExp))
			})

			kb.StoreLocal(vCut, validK)
			applyP := kb.LogAnd(kb.FGt64(topP, cF64Zero), kb.FLt64(topP, cF64One))
			kb.If(applyP, func() {
				kb.StoreLocal(vCum, cF64Zero)
				kb.StoreLocal(vFound, kb.C0)
				kb.ForU32DontUnroll(kb.C0, validK, kb.C1, func(j uint32) {
					kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
						nc := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), kb.LoadSharedF64(smemProbs, ptrProbs, j))
						kb.StoreLocal(vCum, nc)
						kb.If(kb.FGe64(nc, topP), func() {
							kb.StoreLocal(vCut, kb.IAdd(j, kb.C1))
							kb.StoreLocal(vFound, kb.C1)
						})
					})
				})
				cutVal := kb.LoadLocal(kb.TU32, vCut)
				kb.StoreLocal(vSum, cF64Zero)
				kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
					kb.StoreLocal(vSum, kb.FAdd64(kb.LoadLocal(kb.TF64, vSum), kb.LoadSharedF64(smemProbs, ptrProbs, j)))
				})
				sumCut := kb.LoadLocal(kb.TF64, vSum)
				kb.If(kb.FGt64(sumCut, cF64Zero), func() {
					kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
						pj := kb.LoadSharedF64(smemProbs, ptrProbs, j)
						kb.StoreSharedF64(smemProbs, ptrProbs, j, kb.FDiv64(pj, sumCut))
					})
				})
			})

			cutVal := kb.LoadLocal(kb.TU32, vCut)
			posU64 := kb.IAddU64(startPos, kb.U32ToU64(stepIdx))
			uDraft := emitSplitMix64Uniform(kb, kb.BitXorU64(seed, cDraftSalt), posU64)

			kb.StoreLocal(vCum, cF64Zero)
			kb.StoreLocal(vFound, kb.C0)
			kb.StoreLocal(vChosenRank, kb.ISub(cutVal, kb.C1))
			kb.ForU32DontUnroll(kb.C0, cutVal, kb.C1, func(j uint32) {
				kb.If(kb.IEq(kb.LoadLocal(kb.TU32, vFound), kb.C0), func() {
					na := kb.FAdd64(kb.LoadLocal(kb.TF64, vCum), kb.LoadSharedF64(smemProbs, ptrProbs, j))
					kb.StoreLocal(vCum, na)
					kb.If(kb.FLt64(uDraft, na), func() {
						kb.StoreLocal(vChosenRank, j)
						kb.StoreLocal(vFound, kb.C1)
					})
				})
			})
			cRank := kb.LoadLocal(kb.TU32, vChosenRank)
			cDraftIdx := kb.LoadSharedU32(smemI, ptrI, cRank)
			cProb := kb.LoadSharedF64(smemProbs, ptrProbs, cRank)

			kb.StoreLocal(vFullID, cDraftIdx)
			kb.If(hasVocabMap, func() {
				vmapU32 := kb.U64ToBuf(kb.PtrBufU32, vocabMapAddr)
				kb.StoreLocal(vFullID, kb.LoadU32(vmapU32, cDraftIdx))
			})
			kb.StoreU32(outU32, kb.C0, cDraftIdx)
			kb.StoreF32(outF32, kb.C1, kb.F64ToF32(cProb))
			kb.If(hasDistOut, func() {
				distU32 := kb.U64ToBuf(kb.PtrBufU32, distOutAddr)
				distF64 := kb.U64ToBuf(kb.PtrBufF64, distOutAddr)
				kb.StoreU32(distU32, kb.C0, cutVal)
				kb.StoreU32(distU32, kb.C1, kb.LoadLocal(kb.TU32, vFullID))
				kb.StoreF64(distF64, kb.C1, cProb)
			})
			kb.StoreSharedU32(smemMeta, ptrMeta, kb.C0, cutVal)
			kb.StoreLocal(vStepConf, kb.F64ToF32(kb.LoadSharedF64(smemProbs, ptrProbs, kb.C0)))
		})

		fullTok := kb.LoadLocal(kb.TU32, vFullID)
		nextThink := kb.Select(kb.TU32, kb.IEq(fullTok, tokThinkStart), kb.C1,
			kb.Select(kb.TU32, kb.IEq(fullTok, tokThinkEnd), kb.C0, curThink))

		kb.StoreSharedU32(smemMeta, ptrMeta, kb.C1, kb.C0)
		kb.If(hasCtrl, func() {
			ctrlU32 := kb.U64ToBuf(kb.PtrBufU32, ctrlAddr)
			ctrlF32 := kb.U64ToBuf(kb.PtrBufF32, ctrlAddr)
			prevCum := kb.Select(kb.TF32, isStep0, kb.CF1, kb.LoadF32(ctrlF32, kb.C0))
			newCum := kb.FMul(prevCum, kb.LoadLocal(kb.TF32, vStepConf))
			activeSteps := kb.IAdd(stepIdx, kb.C1)
			kb.StoreF32(ctrlF32, kb.C0, newCum)
			kb.StoreU32(ctrlU32, kb.C1, activeSteps)
			kb.StoreU32(ctrlU32, kb.C3, nextThink)
			kb.If(hasCfg, func() {
				cfgF32 := kb.U64ToBuf(kb.PtrBufF32, cfgAddr)
				minCum := kb.LoadF32(cfgF32, kb.C0)
				stopU32 := kb.Select(kb.TU32, kb.FLt(newCum, minCum), kb.C1, kb.C0)
				kb.StoreU32(ctrlU32, kb.C2, stopU32)
				kb.StoreSharedU32(smemMeta, ptrMeta, kb.C1, stopU32)
			})
			kb.If(hasOutHdr, func() {
				outHdrU32 := kb.U64ToBuf(kb.PtrBufU32, outHdrAddr)
				outHdrF32 := kb.U64ToBuf(kb.PtrBufF32, outHdrAddr)
				kb.StoreU32(outHdrU32, kb.C0, activeSteps)
				kb.StoreF32(outHdrF32, kb.C1, newCum)
			})
		})
	})
	kb.WorkgroupBarrier()

	// --- Phase D: Parallel write of DraftDistStep IDs/Probs + GPU indirect gate slot update ---
	cutVal := kb.LoadSharedU32(smemMeta, ptrMeta, kb.C0)
	kb.If(kb.LogAnd(hasDistOut, kb.ULt(lid, cutVal)), func() {
		dIdx := kb.LoadSharedU32(smemI, ptrI, lid)
		kb.StoreLocal(vFullID, dIdx)
		kb.If(hasVocabMap, func() {
			vmapU32 := kb.U64ToBuf(kb.PtrBufU32, vocabMapAddr)
			kb.StoreLocal(vFullID, kb.LoadU32(vmapU32, dIdx))
		})
		distU32 := kb.U64ToBuf(kb.PtrBufU32, distOutAddr)
		distF64 := kb.U64ToBuf(kb.PtrBufF64, distOutAddr)
		kb.StoreU32(distU32, kb.IAdd(kb.C4, lid), kb.LoadLocal(kb.TU32, vFullID))
		kb.StoreF64(distF64, kb.IAdd(c34, lid), kb.LoadSharedF64(smemProbs, ptrProbs, lid))
	})

	kb.If(kb.LogAnd(kb.IEq(isLast, kb.C0), kb.LogAnd(hasCtrl, hasCfg)), func() {
		ctrlU32 := kb.U64ToBuf(kb.PtrBufU32, ctrlAddr)
		cfgU32 := kb.U64ToBuf(kb.PtrBufU32, cfgAddr)
		numSlots := kb.LoadU32(cfgU32, kb.C1)
		stopFlag := kb.LoadSharedU32(smemMeta, ptrMeta, kb.C1)
		kb.If(kb.ULt(lid, numSlots), func() {
			slotOff := kb.IAdd(kb.C4, kb.IMul(lid, kb.C3))
			doZero := kb.INe(stopFlag, kb.C0)
			kb.If(doZero, func() {
				kb.StoreU32(ctrlU32, slotOff, kb.C0)
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C1), kb.C0)
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C2), kb.C0)
			})
			kb.If(kb.LogAnd(isStep0, kb.IEq(stopFlag, kb.C0)), func() {
				kb.StoreU32(ctrlU32, slotOff, kb.LoadU32(cfgU32, slotOff))
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C1), kb.LoadU32(cfgU32, kb.IAdd(slotOff, kb.C1)))
				kb.StoreU32(ctrlU32, kb.IAdd(slotOff, kb.C2), kb.LoadU32(cfgU32, kb.IAdd(slotOff, kb.C2)))
			})
		})
	})

	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
		cSemRel := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable)
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRel)
	})

	return kb.EndMain()
}
