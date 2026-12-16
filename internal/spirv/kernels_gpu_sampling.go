package spirv

import "math"

// GPU sampling & stochastic speculative verification constants and ABI structs (Issue #22).
const (
	GPUSampleMaxTopK     = 64
	GPUSampleStage1WGs   = 64
	GPUSamplePartStride  = GPUSampleStage1WGs * GPUSampleMaxTopK // 4096 (val,id) pairs per batch token
	GPUSampleMaxPenalties = 16384

	GPUSampleFlagInThinking        uint32 = 1 << 0
	GPUSampleFlagHasThinkTempSplit uint32 = 1 << 1
	GPUSampleFlagHasPenalties      uint32 = 1 << 2
	GPUSampleFlagIsSpeculative     uint32 = 1 << 3

	GPUSampleOutFlagEndThinking        uint32 = 1 << 0
	GPUSampleOutFlagTruncatedAtThinkEnd uint32 = 1 << 1
)

// GPUSamplePushConst is the 40-byte push constant shared across SamplePenalty, SampleTopKStage1, and SampleVerifyStage2.
type GPUSamplePushConst struct {
	LogitsAddr  uint64 // off 0:  DEVICE_LOCAL [T, VocabSize] F32 logits
	PartAddr    uint64 // off 8:  DEVICE_LOCAL [T, 64, 64] (val: f32, id: u32) partials (T * 4096 * 8 B)
	ParamAddr   uint64 // off 16: HOST_COHERENT GPUSampleParam (160 B)
	PenaltyAddr uint64 // off 24: HOST_COHERENT [PenaltyCount] (tokenID: u32, baseCount: u32)
	OutAddr     uint64 // off 32: HOST_CACHED GPUSampleOut (96 B)
}

// GPUSampleParam holds all per-window dynamic sampling & verification parameters for zero-rerecord pre-recorded CBs.
// Total size: 160 bytes (8-byte aligned).
type GPUSampleParam struct {
	Temperature         float64    // off 0:  paramF64[0]
	ThinkingTemperature float64    // off 8:  paramF64[1]
	TopP                float64    // off 16: paramF64[2]
	PresencePenalty     float64    // off 24: paramF64[3]
	FrequencyPenalty    float64    // off 32: paramF64[4]
	RepetitionPenalty   float64    // off 40: paramF64[5]
	Seed                uint64     // off 48: paramU64[6]
	StartPos            uint64     // off 56: paramU64[7] (position predicted by logits[0]; logits[i] predicts StartPos+i)
	VocabSize           uint32     // off 64: paramU32[16]
	BatchT              uint32     // off 68: paramU32[17] (1..16)
	TopK                uint32     // off 72: paramU32[18] (1..64)
	Flags               uint32     // off 76: paramU32[19]
	PenaltyCount        uint32     // off 80: paramU32[20]
	TokenThinkStart     uint32     // off 84: paramU32[21]
	TokenThinkEnd       uint32     // off 88: paramU32[22]
	Pad0                uint32     // off 92: paramU32[23]
	Drafts              [16]uint32 // off 96: paramU32[24..39] (drafts[0..BatchT-2])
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
	c21 := kb.M.ConstantU32(kb.TU32, 21)
	c22 := kb.M.ConstantU32(kb.TU32, 22)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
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

	batchT := kb.LoadU32(paramU32, c17)
	topK := kb.LoadU32(paramU32, c18)
	flags := kb.LoadU32(paramU32, c19)
	tokThinkStart := kb.LoadU32(paramU32, c21)
	tokThinkEnd := kb.LoadU32(paramU32, c22)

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
						// Leviathan/Chen rejection sampling against draftTok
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
