package engine

import (
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/speculative"
	"github.com/sasasin/sinference/internal/tokenizer"
)

// canUseGPUSampling reports whether the current sampling parameters and penalty cardinality
// are eligible for the zero-PCIe GPU sampling & stochastic verification path (mode == 2).
// Unsupported configurations (e.g. top_k <= 0 or top_k > 64 when temperature > 0, or penalty count
// exceeding GPUSampleMaxPenalties) transparently fall back to the exact CPU path (mode == 1).
func (e *Engine) canUseGPUSampling(sp SamplingParams, penCount int) bool {
	if e.disableGPUSampling {
		return false
	}
	if e.scLogitsDev == nil || e.scTopKPart == nil || e.scSampleParam == nil || e.scPenaltyEntries == nil || e.scSampleOut == nil {
		return false
	}
	if e.pipeSamplePenalty == nil || e.pipeSampleTopKS1 == nil || e.pipeSampleVerifyS2 == nil {
		return false
	}
	if e.hSampleParam == nil || e.hSampleOut == nil || e.hPenaltyEntries == nil {
		return false
	}
	needsTopK := sp.Temperature > 0 || sp.ThinkingTemperature > 0
	if needsTopK && (sp.TopK <= 0 || sp.TopK > isa.GPUSampleMaxTopK) {
		return false
	}
	if sp.HasPenalties() && penCount+MaxBatchT > isa.GPUSampleMaxPenalties {
		return false
	}
	return true
}

// prepareGPUSampleParam populates the HOST_COHERENT GPUSampleParam struct (and appends up to T-1
// zero-base unique draft tokens to hPenaltyEntries when penalties are active) before submitting
// a zero-rerecord mode==2 command buffer.
func (e *Engine) prepareGPUSampleParam(
	sp SamplingParams,
	T int,
	drafts []int32,
	startPos uint64,
	inThinking bool,
	hasThinkTempSplit bool,
	isSpeculative bool,
	basePenCount int,
	penIdx map[int32]int,
	draftDistSteps int,
	draftDistAddr uint64,
) {
	topK := uint32(1)
	if sp.Temperature > 0 || sp.ThinkingTemperature > 0 {
		topK = uint32(sp.TopK)
	}
	var flags uint32
	if inThinking {
		flags |= isa.GPUSampleFlagInThinking
	}
	if hasThinkTempSplit {
		flags |= isa.GPUSampleFlagHasThinkTempSplit
	}
	hasPen := sp.HasPenalties()
	if hasPen {
		flags |= isa.GPUSampleFlagHasPenalties
	}
	if isSpeculative {
		flags |= isa.GPUSampleFlagIsSpeculative
	}

	totalPen := basePenCount
	if hasPen && len(drafts) > 0 {
		var seenZero [MaxBatchT]int32
		nSeen := 0
		for _, d := range drafts {
			if _, exists := penIdx[d]; exists {
				continue
			}
			dup := false
			for j := 0; j < nSeen; j++ {
				if seenZero[j] == d {
					dup = true
					break
				}
			}
			if dup {
				continue
			}
			seenZero[nSeen] = d
			nSeen++
			e.hPenaltyEntries[totalPen*2] = uint32(d)
			e.hPenaltyEntries[totalPen*2+1] = 0
			totalPen++
		}
	}

	p := isa.GPUSampleParam{
		Temperature:         sp.Temperature,
		ThinkingTemperature: sp.ThinkingTemperature,
		TopP:                sp.TopP,
		PresencePenalty:     sp.PresencePenalty,
		FrequencyPenalty:    sp.FrequencyPenalty,
		RepetitionPenalty:   sp.RepetitionPenalty,
		Seed:                sp.Seed,
		StartPos:            startPos,
		VocabSize:           uint32(e.Cfg.VocabSize),
		BatchT:              uint32(T),
		TopK:                topK,
		Flags:               flags,
		PenaltyCount:        uint32(totalPen),
		TokenThinkStart:     uint32(tokenizer.TokenThinkStart),
		TokenThinkEnd:       uint32(tokenizer.TokenThinkEnd),
		DraftDistSteps:      uint32(draftDistSteps),
		DraftDistAddr:       draftDistAddr,
	}
	for i := 0; i < len(drafts) && i < len(p.Drafts); i++ {
		p.Drafts[i] = uint32(drafts[i])
	}
	*e.hSampleParam = p
}

// readGPUSampleResult decodes the 96-byte HOST_CACHED GPUSampleOut into a speculative.VerifyResult.
func (e *Engine) readGPUSampleResult() speculative.VerifyResult {
	out := e.hSampleOut
	n := min(int(out.EmittedCount), MaxBatchT)
	emitted := make([]int32, n)
	for i := 0; i < n; i++ {
		emitted[i] = int32(out.EmittedTokens[i])
	}
	return speculative.VerifyResult{
		EmittedTokens:       emitted,
		CommitCount:         int(out.CommitCount),
		LastRIndex:          int(out.LastRIndex),
		NextBaseTok:         int32(out.NextBaseTok),
		EndThinking:         (out.Flags & isa.GPUSampleOutFlagEndThinking) != 0,
		TruncatedAtThinkEnd: (out.Flags & isa.GPUSampleOutFlagTruncatedAtThinkEnd) != 0,
	}
}

// cmdGPUSampleVerify records pure-VRAM LMHead + SamplePenalty + SampleTopKStage1 + SampleVerifyStage2
// using constant grids and live GPUSampleParam BDA so pre-recorded CBs require zero re-recording.
func (e *Engine) cmdGPUSampleVerify(cb *hsa.PM4Recorder, bt int) {
	e.cmdMatVecBatch(cb, e.outputWeight, e.scX.Addr, e.scLogitsDev.Addr, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	pc := isa.GPUSamplePushConst{
		LogitsAddr:  e.scLogitsDev.Addr,
		PartAddr:    e.scTopKPart.Addr,
		ParamAddr:   e.scSampleParam.Addr,
		PenaltyAddr: e.scPenaltyEntries.Addr,
		OutAddr:     e.scSampleOut.Addr,
	}
	pcSz := uint32(unsafe.Sizeof(pc))
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSamplePenalty, unsafe.Pointer(&pc), uint64(pcSz), hsa.D3(isa.GPUSampleStage1WGs, uint32(bt), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSampleTopKS1, unsafe.Pointer(&pc), uint64(pcSz), hsa.D3(isa.GPUSampleStage1WGs, uint32(bt), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSampleVerifyS2, unsafe.Pointer(&pc), uint64(pcSz), hsa.D3(1, 1, 1))
}
