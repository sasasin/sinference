package engine

import (
	"fmt"
	"math"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/prefill"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// PPLResult holds exact next-token cross-entropy metrics over a token sequence.
type PPLResult struct {
	NLLSum    float64
	Tokens    int
	PPL       float64
	ElapsedMS float64
}

// logSoftmaxNLL computes -log(softmax(logits)[target]) in FP64 for numerical precision.
func logSoftmaxNLL(logits []float32, target int32) float64 {
	if target < 0 || int(target) >= len(logits) {
		return math.NaN()
	}
	maxV := float64(logits[0])
	for i := 1; i < len(logits); i++ {
		if v := float64(logits[i]); v > maxV {
			maxV = v
		}
	}
	var sumExp float64
	for i := 0; i < len(logits); i++ {
		sumExp += math.Exp(float64(logits[i]) - maxV)
	}
	return (maxV + math.Log(sumExp)) - float64(logits[target])
}

// EvalPerplexity resets st and computes exact next-token cross-entropy (NLLSum and Perplexity)
// over all len(tokens)-1 transitions tokens[i] -> tokens[i+1] using the GPU Prefill pipeline
// and batched Q6_K LMHead (16 tokens/dispatch) with FP64 log-softmax accumulation.
func (e *Engine) EvalPerplexity(st *SessionState, tokens []int32, espOn bool) (PPLResult, error) {
	if len(tokens) < 2 {
		return PPLResult{}, fmt.Errorf("EvalPerplexity requires at least 2 tokens (got %d)", len(tokens))
	}
	if err := e.waitPendingCommit(); err != nil {
		return PPLResult{}, err
	}
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	e.ResetSession(st, espOn)

	ps, err := e.ensurePrefillReady(len(tokens))
	if err != nil {
		return PPLResult{}, err
	}
	maxChunk := ps.ws.MaxTokens()
	if st.residentCells >= 512 && maxChunk > st.residentCells-4 {
		maxChunk = ((st.residentCells - 4) / 4) * 4
		if maxChunk < 256 {
			maxChunk = 256
		}
	}

	// Disable MTP population during pure PPL evaluation so ws.RFull/PrevOut/PrevInj remain intact after Layer 47.
	savedDisableSpec := e.disableSpeculative
	e.disableSpeculative = true
	defer func() { e.disableSpeculative = savedDisableSpec }()

	t0 := time.Now()
	spans := prefill.PlanChunks(len(tokens), maxChunk)
	var totalNLL float64
	totalCnt := 0

	for _, sp := range spans {
		chunkToks := tokens[sp.Start:sp.End]
		if _, err := e.prefillSingleChunk(ps, st, chunkToks, false, espOn, nil, nil); err != nil {
			return PPLResult{}, fmt.Errorf("EvalPerplexity chunk[%d:%d]: %w", sp.Start, sp.End, err)
		}
		// Each position t in [sp.Start, sp.End) predicts tokens[t+1] if t+1 < len(tokens).
		nextStart := sp.Start + 1
		nextEnd := sp.End + 1
		if nextEnd > len(tokens) {
			nextEnd = len(tokens)
		}
		if nextEnd <= nextStart {
			continue
		}
		nll, cnt, err := e.evalChunkNLL(ps, len(chunkToks), tokens[nextStart:nextEnd], espOn)
		if err != nil {
			return PPLResult{}, fmt.Errorf("EvalPerplexity NLL[%d:%d]: %w", sp.Start, sp.End, err)
		}
		totalNLL += nll
		totalCnt += cnt
	}
	if err := e.waitKVPrefetch(); err != nil {
		return PPLResult{}, err
	}

	elapsed := float64(time.Since(t0).Microseconds()) / 1000.0
	return PPLResult{
		NLLSum:    totalNLL,
		Tokens:    totalCnt,
		PPL:       math.Exp(totalNLL / float64(totalCnt)),
		ElapsedMS: elapsed,
	}, nil
}

// evalChunkNLL flushes Layer 47 PrevOut (+ optional ESP) into ws.RFull for all T tokens,
// runs output_hc + output.weight in batches of MaxBatchT (16), and accumulates FP64 log-softmax NLL.
func (e *Engine) evalChunkNLL(ps *prefillState, T int, nextTargets []int32, espOn bool) (float64, int, error) {
	ws := ps.ws
	cfg := &e.Cfg
	nPred := len(nextTargets)
	if nPred > T {
		nPred = T
	}
	if nPred <= 0 {
		return 0, 0, nil
	}

	// 1. Flush Layer 47 PrevOut + optional ESP(47) into ws.RFull for all T tokens in one dispatch.
	var fl uint32 = 1 // HasPrev=1, DoNorm=0, F32
	var espAddr uint64
	var espSc float32
	if espOn && e.espLoaded && e.espDirs[cfg.BlockCount-1] != 0 {
		espAddr = e.espDirs[cfg.BlockCount-1]
		espSc = e.espScales[cfg.BlockCount-1]
		fl |= 32
		if e.espModeAdd {
			fl |= 128
		}
	}
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return 0, 0, err
	}
	pcFl := spirv.PrefillHCWriteNormPushConst{
		RFullAddr: ws.RFull.BDA, PrevOutAddr: ws.PrevOut.BDA, PrevInjAddr: ws.PrevInj.BDA,
		ESPDirAddr: espAddr, ESPScale: espSc, T: uint32(T), Flags: fl,
	}
	e.vkCtx.CmdBindDispatch(e.cbA, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFl), uint32(unsafe.Sizeof(pcFl)), uint32(T), 1, 1)
	if err := e.vkCtx.EndCmd(e.cbA); err != nil {
		return 0, 0, err
	}
	if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
		return 0, 0, err
	}

	// 2. Evaluate LMHead in batches of MaxBatchT (16) and accumulate FP64 log-softmax NLL in parallel on CPU.
	var nllSum float64
	vocab := cfg.VocabSize
	rRowBytes := uint64(cfg.HCD) * 4

	for base := 0; base < nPred; base += MaxBatchT {
		bt := nPred - base
		if bt > MaxBatchT {
			bt = MaxBatchT
		}
		if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
			return 0, 0, err
		}
		e.cmdCopyBytes(e.cbA, ws.RFull.BDA+uint64(base)*rRowBytes, e.scR.BDA, uint64(bt)*rRowBytes)
		e.vkCtx.CmdBarrierCompute(e.cbA)
		e.recordHCReadBatch(e.cbA, bt, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 0, false, -1)
		e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.BDA, e.scLogits.BDA, bt, 1.0, 0)
		if err := e.vkCtx.EndCmd(e.cbA); err != nil {
			return 0, 0, err
		}
		if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
			return 0, 0, err
		}

		var batchNLL [MaxBatchT]float64
		var wg sync.WaitGroup
		for j := 0; j < bt; j++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				logits := e.hLogits[idx*vocab : (idx+1)*vocab]
				batchNLL[idx] = logSoftmaxNLL(logits, nextTargets[base+idx])
			}(j)
		}
		wg.Wait()
		for j := 0; j < bt; j++ {
			nllSum += batchNLL[j]
		}
	}
	return nllSum, nPred, nil
}
