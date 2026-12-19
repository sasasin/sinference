package engine

import (
	"math"
	"sort"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
)

// SamplingParams controls token sampling, including phase-aware thinking_temperature and repetition/presence/frequency penalties.
type SamplingParams struct {
	Temperature         float64 // default 1.0 (0 = greedy)
	ThinkingTemperature float64 // if >= 0, overrides Temperature while inside <think>...</think>
	TopK                int     // default 20 (<= 0 = disabled / full vocab!)
	TopP                float64 // default 0.95 (1.0 = disabled)
	Seed                uint64  // deterministic per-(seed, pos) PRNG
	PresencePenalty     float64 // default 0.0 (OpenAI/vLLM additive penalty for any seen token)
	FrequencyPenalty    float64 // default 0.0 (OpenAI/vLLM additive penalty * count)
	RepetitionPenalty   float64 // default 1.0 (multiplicative penalty; 0 or 1.0 = disabled)
}

// HasPenalties reports whether any repetition, presence, or frequency penalty is active.
func (p SamplingParams) HasPenalties() bool {
	return p.PresencePenalty != 0 || p.FrequencyPenalty != 0 || (p.RepetitionPenalty > 0 && p.RepetitionPenalty != 1.0)
}

func DefaultSamplingParams() SamplingParams {
	return SamplingParams{
		Temperature:         1.0,
		ThinkingTemperature: -1.0,
		TopK:                20,
		TopP:                0.95,
		Seed:                42,
		RepetitionPenalty:   1.0,
	}
}

type savedLogit struct {
	id  int32
	val float32
}

// applyPenaltiesTemporarily mutates only the logits present in counts and returns a restore closure (zero 1MB buffer copy!).
func applyPenaltiesTemporarily(logits []float32, counts map[int32]int, params SamplingParams) func() {
	if !params.HasPenalties() || len(counts) == 0 {
		return func() {}
	}
	saved := make([]savedLogit, 0, len(counts))
	rep := params.RepetitionPenalty
	hasRep := rep > 0 && rep != 1.0
	for id, cnt := range counts {
		if cnt <= 0 || id < 0 || int(id) >= len(logits) {
			continue
		}
		orig := logits[id]
		saved = append(saved, savedLogit{id: id, val: orig})
		v := float64(orig)
		if hasRep {
			if v > 0 {
				v /= rep
			} else {
				v *= rep
			}
		}
		if params.FrequencyPenalty != 0 {
			v -= params.FrequencyPenalty * float64(cnt)
		}
		if params.PresencePenalty != 0 {
			v -= params.PresencePenalty
		}
		logits[id] = float32(v)
	}
	return func() {
		for _, s := range saved {
			logits[s.id] = s.val
		}
	}
}

// SampleWithPenalties applies presence/frequency/repetition penalties (if active) without copying the logits slice,
// samples the next token, and restores the original logits before returning.
func SampleWithPenalties(logits []float32, counts map[int32]int, params SamplingParams, inThinking bool, pos uint64) int32 {
	restore := applyPenaltiesTemporarily(logits, counts, params)
	defer restore()
	return Sample(logits, params, inThinking, pos)
}

// VerifyDraftTokenStochasticWithPenalties runs Leviathan/Chen rejection sampling with active penalties.
func VerifyDraftTokenStochasticWithPenalties(logits []float32, counts map[int32]int, draftTok int32, params SamplingParams, inThinking bool, pos uint64) (bool, int32) {
	restore := applyPenaltiesTemporarily(logits, counts, params)
	defer restore()
	return VerifyDraftTokenStochastic(logits, draftTok, params, inThinking, pos)
}

// VerifyDraftTokenStochasticFullDistWithPenalties runs full-distribution Leviathan/Chen rejection sampling
// against draft distribution qDist (or Dirac-delta when qDist == nil || qDist.Count == 0) with active penalties.
func VerifyDraftTokenStochasticFullDistWithPenalties(logits []float32, counts map[int32]int, draftTok int32, qDist *spirv.DraftDistStep, params SamplingParams, inThinking bool, pos uint64) (bool, int32) {
	restore := applyPenaltiesTemporarily(logits, counts, params)
	defer restore()
	return VerifyDraftTokenStochasticFullDist(logits, draftTok, qDist, params, inThinking, pos)
}

// splitMix64 returns a deterministic uniform float64 in [0, 1) for (seed, pos).
func deterministicRand(seed, pos uint64) float64 {
	z := seed + (pos+1)*0x9E3779B97F4A7C15
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	z = z ^ (z >> 31)
	return float64(z>>11) * (1.0 / float64(uint64(1)<<53))
}

type sampleCand struct {
	id int32
	v  float32
}

// filteredDistribution computes the exact normalized (temp, top_k, top_p) target probability distribution
// over logits. When params.TopK <= 0 (or >= len(logits)), considers the FULL vocabulary without artificial truncation!
func filteredDistribution(logits []float32, temp float64, topK int, topP float64) ([]sampleCand, []float64) {
	n := len(logits)
	if n == 0 {
		return nil, nil
	}
	var cands []sampleCand
	if topK > 0 && topK < n {
		if topK <= 64 {
			// Fast linear top-K scan (zero heap overhead for common K=20..64)
			cands = make([]sampleCand, 0, topK)
			minIdx := 0
			for i, v := range logits {
				if len(cands) < topK {
					cands = append(cands, sampleCand{id: int32(i), v: v})
					if len(cands) == topK {
						minIdx = 0
						for j := 1; j < topK; j++ {
							if cands[j].v < cands[minIdx].v || (cands[j].v == cands[minIdx].v && cands[j].id > cands[minIdx].id) {
								minIdx = j
							}
						}
					}
				} else if v > cands[minIdx].v || (v == cands[minIdx].v && int32(i) < cands[minIdx].id) {
					cands[minIdx] = sampleCand{id: int32(i), v: v}
					minIdx = 0
					for j := 1; j < topK; j++ {
						if cands[j].v < cands[minIdx].v || (cands[j].v == cands[minIdx].v && cands[j].id > cands[minIdx].id) {
							minIdx = j
						}
					}
				}
			}
		} else {
			// Min-heap of size topK: O(V log K) for larger TopK
			cands = make([]sampleCand, topK)
			lessMin := func(a, b sampleCand) bool {
				if a.v != b.v {
					return a.v < b.v
				}
				return a.id > b.id
			}
			siftDown := func(i int) {
				for {
					l := 2*i + 1
					if l >= topK {
						break
					}
					best := l
					if r := l + 1; r < topK && lessMin(cands[r], cands[l]) {
						best = r
					}
					if !lessMin(cands[best], cands[i]) {
						break
					}
					cands[i], cands[best] = cands[best], cands[i]
					i = best
				}
			}
			for i := 0; i < topK; i++ {
				cands[i] = sampleCand{id: int32(i), v: logits[i]}
			}
			for i := topK/2 - 1; i >= 0; i-- {
				siftDown(i)
			}
			for i := topK; i < n; i++ {
				c := sampleCand{id: int32(i), v: logits[i]}
				if lessMin(cands[0], c) {
					cands[0] = c
					siftDown(0)
				}
			}
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].v != cands[j].v {
				return cands[i].v > cands[j].v
			}
			return cands[i].id < cands[j].id
		})
	} else {
		// TopK <= 0 (disabled) or TopK >= vocabSize: full vocabulary!
		// Fast path: prune logits with exp((v - maxV)/temp) < 1e-12 (exact to float64 precision) unless topP needs all.
		maxV32 := logits[0]
		for i := 1; i < n; i++ {
			if logits[i] > maxV32 {
				maxV32 = logits[i]
			}
		}
		// Compute full-vocab denominator in float64 for exact probabilities
		invT := 1.0 / temp
		maxV := float64(maxV32)
		var sumAll float64
		for i := 0; i < n; i++ {
			sumAll += math.Exp((float64(logits[i]) - maxV) * invT)
		}
		// Keep all entries whose probability >= 1e-12 (or all if small vocab)
		thresh := maxV + temp*math.Log(1e-12*sumAll)
		cands = make([]sampleCand, 0, 1024)
		for i, v := range logits {
			if float64(v) >= thresh {
				cands = append(cands, sampleCand{id: int32(i), v: v})
			}
		}
		if len(cands) == 0 {
			cands = make([]sampleCand, n)
			for i, v := range logits {
				cands[i] = sampleCand{id: int32(i), v: v}
			}
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].v != cands[j].v {
				return cands[i].v > cands[j].v
			}
			return cands[i].id < cands[j].id
		})
		probs := make([]float64, len(cands))
		var keptSum float64
		for i, c := range cands {
			p := math.Exp((float64(c.v)-maxV)*invT) / sumAll
			probs[i] = p
			keptSum += p
		}
		if keptSum > 0 {
			for i := range probs {
				probs[i] /= keptSum
			}
		}
		return applyTopP(cands, probs, topP)
	}

	maxV := float64(cands[0].v)
	invT := 1.0 / temp
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		p := math.Exp((float64(c.v) - maxV) * invT)
		probs[i] = p
		sum += p
	}
	for i := range probs {
		probs[i] /= sum
	}
	return applyTopP(cands, probs, topP)
}

func applyTopP(cands []sampleCand, probs []float64, topP float64) ([]sampleCand, []float64) {
	if topP > 0 && topP < 1.0 {
		var cum float64
		cut := len(probs)
		for i, p := range probs {
			cum += p
			if cum >= topP {
				cut = i + 1
				break
			}
		}
		cands = cands[:cut]
		probs = probs[:cut]
		var sum float64
		for _, p := range probs {
			sum += p
		}
		if sum > 0 {
			for i := range probs {
				probs[i] /= sum
			}
		}
	}
	return cands, probs
}

func effectiveTemperature(params SamplingParams, inThinking bool) float64 {
	temp := params.Temperature
	if inThinking && params.ThinkingTemperature >= 0 {
		temp = params.ThinkingTemperature
	}
	return temp
}

// Sample selects the next token ID from logits using greedy or (temp, top_k, top_p) sampling.
func Sample(logits []float32, params SamplingParams, inThinking bool, pos uint64) int32 {
	temp := effectiveTemperature(params, inThinking)
	if temp <= 0 {
		bestID := 0
		bestVal := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = i
			}
		}
		return int32(bestID)
	}

	cands, probs := filteredDistribution(logits, temp, params.TopK, params.TopP)
	u := deterministicRand(params.Seed, pos)
	var acc float64
	for i, p := range probs {
		acc += p
		if u < acc {
			return cands[i].id
		}
	}
	return cands[len(cands)-1].id
}

// VerifyDraftTokenStochastic performs mathematically lossless Leviathan/Chen rejection sampling
// for a deterministic draft token d (draft distribution q(x) = 1[x==d]):
//   - Accepts d with probability p(d) (exact target probability after temp/top_k/top_p).
//   - On rejection, resamples from exact normalized residual p(x)/(1-p(d)) for x != d.
//
// Marginal distribution is mathematically 100% identical to Sample(logits, params, inThinking, pos)!
func VerifyDraftTokenStochastic(logits []float32, draftTok int32, params SamplingParams, inThinking bool, pos uint64) (accepted bool, tok int32) {
	temp := effectiveTemperature(params, inThinking)
	if temp <= 0 {
		bestID := int32(0)
		bestVal := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestVal {
				bestVal = logits[i]
				bestID = int32(i)
			}
		}
		return bestID == draftTok, bestID
	}

	cands, probs := filteredDistribution(logits, temp, params.TopK, params.TopP)
	pDraft := 0.0
	draftIdx := -1
	for i, c := range cands {
		if c.id == draftTok {
			pDraft = probs[i]
			draftIdx = i
			break
		}
	}
	// Accept with probability min(1, p(d)/1) = p(d) using deterministic stream 1
	uAccept := deterministicRand(params.Seed, pos)
	if pDraft >= 1.0 || uAccept < pDraft {
		return true, draftTok
	}
	// Resample from residual (p(x) - 1[x==d])_+ = p(x)/(1 - p(d)) for x != d using independent stream 2
	uRes := deterministicRand(params.Seed^0x517CC1B727220A95, pos)
	remSum := 1.0 - pDraft
	if remSum <= 0 {
		return true, draftTok
	}
	target := uRes * remSum
	var acc float64
	lastOther := cands[0].id
	for i, p := range probs {
		if i == draftIdx {
			continue
		}
		lastOther = cands[i].id
		acc += p
		if target < acc {
			return false, cands[i].id
		}
	}
	return false, lastOther
}

// VerifyDraftTokenStochasticFullDist performs mathematically lossless full-distribution Leviathan/Chen
// rejection sampling for a draft token d ~ q:
//   - Accepts d with probability min(1, p(d)/q(d)).
//   - On rejection, resamples from exact normalized residual norm(max(0, p(x) - q(x))).
//
// Falls back to Dirac-delta VerifyDraftTokenStochastic when qDist is nil or empty.
func VerifyDraftTokenStochasticFullDist(logits []float32, draftTok int32, qDist *spirv.DraftDistStep, params SamplingParams, inThinking bool, pos uint64) (accepted bool, tok int32) {
	if qDist == nil || qDist.Count == 0 || qDist.DraftProb <= 0 {
		return VerifyDraftTokenStochastic(logits, draftTok, params, inThinking, pos)
	}
	temp := effectiveTemperature(params, inThinking)
	if temp <= 0 {
		return VerifyDraftTokenStochastic(logits, draftTok, params, inThinking, pos)
	}

	cands, probs := filteredDistribution(logits, temp, params.TopK, params.TopP)
	pDraft := 0.0
	for i, c := range cands {
		if c.id == draftTok {
			pDraft = probs[i]
			break
		}
	}
	qDraft := qDist.DraftProb
	uAccept := deterministicRand(params.Seed, pos)
	if pDraft >= qDraft || uAccept*qDraft < pDraft {
		return true, draftTok
	}

	qCnt := int(qDist.Count)
	if qCnt > spirv.GPUSampleMaxTopK {
		qCnt = spirv.GPUSampleMaxTopK
	}
	remSum := 0.0
	lastPos := cands[0].id
	for i, c := range cands {
		qVal := 0.0
		for k := 0; k < qCnt; k++ {
			if int32(qDist.IDs[k]) == c.id {
				qVal = qDist.Probs[k]
				break
			}
		}
		r := probs[i] - qVal
		if r > 0 {
			probs[i] = r
			remSum += r
			lastPos = c.id
		} else {
			probs[i] = 0
		}
	}
	if remSum <= 0 {
		return true, draftTok
	}
	uRes := deterministicRand(params.Seed^0x517CC1B727220A95, pos)
	target := uRes * remSum
	var acc float64
	for i, r := range probs {
		if r <= 0 {
			continue
		}
		acc += r
		if target < acc {
			return false, cands[i].id
		}
	}
	return false, lastPos
}

// UpdateThinkingState tracks whether the token stream is currently inside <think>...</think>.
func UpdateThinkingState(inThinking bool, tok int32) bool {
	if tok == tokenizer.TokenThinkStart {
		return true
	}
	if tok == tokenizer.TokenThinkEnd {
		return false
	}
	return inThinking
}
