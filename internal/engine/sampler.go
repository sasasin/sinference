package engine

import (
	"math"
	"sort"

	"github.com/sasasin/sinference/internal/tokenizer"
)

// SamplingParams controls token sampling, including phase-aware thinking_temperature.
type SamplingParams struct {
	Temperature         float64 // default 1.0 (0 = greedy)
	ThinkingTemperature float64 // if >= 0, overrides Temperature while inside <think>...</think>
	TopK                int     // default 20 (0 = disabled)
	TopP                float64 // default 0.95 (1.0 = disabled)
	Seed                uint64  // deterministic per-(seed, pos) PRNG
}

func DefaultSamplingParams() SamplingParams {
	return SamplingParams{
		Temperature:         1.0,
		ThinkingTemperature: -1.0,
		TopK:                20,
		TopP:                0.95,
		Seed:                42,
	}
}

// splitMix64 returns a deterministic uniform float64 in [0, 1) for (seed, pos).
func deterministicRand(seed, pos uint64) float64 {
	z := seed + (pos+1)*0x9E3779B97F4A7C15
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	z = z ^ (z >> 31)
	return float64(z>>11) * (1.0 / float64(uint64(1)<<53))
}

// Sample selects the next token ID from logits using greedy or (temp, top_k, top_p) sampling.
func Sample(logits []float32, params SamplingParams, inThinking bool, pos uint64) int32 {
	temp := params.Temperature
	if inThinking && params.ThinkingTemperature >= 0 {
		temp = params.ThinkingTemperature
	}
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

	type cand struct {
		id int32
		v  float32
	}
	// Pre-filter top-K candidates if TopK > 0 (fast partial scan)
	k := params.TopK
	if k <= 0 || k > len(logits) {
		k = 256
	}
	if k > len(logits) {
		k = len(logits)
	}

	// Keep top-k in a small slice (k is typically 20)
	top := make([]cand, 0, k)
	minIdx := 0
	for i, v := range logits {
		if len(top) < k {
			top = append(top, cand{id: int32(i), v: v})
			if len(top) == k {
				minIdx = 0
				for j := 1; j < k; j++ {
					if top[j].v < top[minIdx].v {
						minIdx = j
					}
				}
			}
		} else if v > top[minIdx].v {
			top[minIdx] = cand{id: int32(i), v: v}
			minIdx = 0
			for j := 1; j < k; j++ {
				if top[j].v < top[minIdx].v {
					minIdx = j
				}
			}
		}
	}

	sort.Slice(top, func(i, j int) bool {
		if top[i].v != top[j].v {
			return top[i].v > top[j].v
		}
		return top[i].id < top[j].id
	})

	maxV := float64(top[0].v)
	invT := 1.0 / temp
	probs := make([]float64, len(top))
	var sum float64
	for i, c := range top {
		p := math.Exp((float64(c.v) - maxV) * invT)
		probs[i] = p
		sum += p
	}
	for i := range probs {
		probs[i] /= sum
	}

	// Top-P nucleus truncation
	topP := params.TopP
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
		top = top[:cut]
		probs = probs[:cut]
		sum = 0
		for _, p := range probs {
			sum += p
		}
		for i := range probs {
			probs[i] /= sum
		}
	}

	u := deterministicRand(params.Seed, pos)
	var acc float64
	for i, p := range probs {
		acc += p
		if u <= acc {
			return top[i].id
		}
	}
	return top[len(top)-1].id
}

// UpdateThinkingState tracks whether the model is currently inside a <think>...</think> block.
func UpdateThinkingState(inThinking bool, tok int32) bool {
	if tok == tokenizer.TokenThinkStart {
		return true
	}
	if tok == tokenizer.TokenThinkEnd {
		return false
	}
	return inThinking
}
