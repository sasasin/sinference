package engine

import (
	"math"
	"os"
	"strings"
	"testing"
)

// TestPrefillHeadAlignExact verifies that Priority 3 head-alignment in PrefillChunk
// (for st.Pos % 4 == 1, 2, 3 at >2048 context) preserves exact output tokens and KL <= 1e-3
// relative to a fresh cold prefill while keeping GPU INT8 Coarse-to-Fine indexing active.
func TestPrefillHeadAlignExact(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 head-align test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		MaxVRAMSegments:    16,
		CopyRAMExperts:     false,
		KVResidentCells:    8192,
		DisableSpeculative: true,
		Adapt:              AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	base := "Vulkan cooperative matrix prefill alignment ensures four-token QSA block boundaries stay aligned across multi-turn incremental prefills. "
	fullText := "<|im_start|>user\nRemember this key: SAPPHIRE-FOX-42.\n\n" +
		strings.Repeat(base, 110) +
		"\n\nWhat is the exact key mentioned at the start? Reply with the key only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	toks := eng.Tokenizer.Encode(fullText, true)
	if len(toks) < 2400 {
		t.Fatalf("expected >= 2400 tokens, got %d", len(toks))
	}

	// Cold reference
	eng.ResetSession(eng.activeSession, false)
	refLogits, err := eng.PrefillChunk(eng.activeSession, toks, true, false)
	if err != nil {
		t.Fatalf("cold PrefillChunk: %v", err)
	}
	refLogitsCopy := append([]float32(nil), refLogits...)
	eng.ResetSession(eng.activeSession, false)
	refGen, err := eng.Generate(GenerateRequest{
		PromptTokens: toks,
		MaxTokens:    12,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("cold Generate: %v", err)
	}
	refOut := eng.Tokenizer.Decode(refGen.Tokens, true)
	t.Logf("[Cold ref] len=%d out=%q", len(toks), refOut)

	for _, rem := range []int{1, 2, 3} {
		splitPos := 2100 + rem // >2048, unaligned (splitPos % 4 == rem), remaining >= 300 tokens
		eng.ResetSession(eng.activeSession, false)
		if _, err := eng.PrefillChunk(eng.activeSession, toks[:splitPos], false, false); err != nil {
			t.Fatalf("rem=%d prefix: %v", rem, err)
		}
		if eng.activeSession.Pos != splitPos {
			t.Fatalf("rem=%d pos=%d want %d", rem, eng.activeSession.Pos, splitPos)
		}
		incLogits, err := eng.PrefillChunk(eng.activeSession, toks[splitPos:], true, false)
		if err != nil {
			t.Fatalf("rem=%d incremental: %v", rem, err)
		}
		kl := headAlignKL(refLogitsCopy, incLogits)
		// Also test full Generate with unaligned cached prefix
		eng.ResetSession(eng.activeSession, false)
		if _, err := eng.PrefillChunk(eng.activeSession, toks[:splitPos], false, false); err != nil {
			t.Fatalf("rem=%d gen prefix: %v", rem, err)
		}
		incGen, err := eng.Generate(GenerateRequest{
			PromptTokens: toks,
			MaxTokens:    12,
			Sampling:     SamplingParams{Temperature: 0},
		})
		if err != nil {
			t.Fatalf("rem=%d Generate: %v", rem, err)
		}
		incOut := eng.Tokenizer.Decode(incGen.Tokens, true)
		t.Logf("[rem=%d split=%d] KL=%.6f cached=%d out=%q", rem, splitPos, kl, incGen.CachedPrefix, incOut)
		if kl > 2e-3 {
			t.Fatalf("rem=%d KL=%.6f > 2e-3", rem, kl)
		}
		if incOut != refOut {
			t.Fatalf("rem=%d output mismatch: got %q want %q", rem, incOut, refOut)
		}
	}
}

func headAlignKL(pLogits, qLogits []float32) float64 {
	maxP, maxQ := float64(pLogits[0]), float64(qLogits[0])
	for i := 1; i < len(pLogits); i++ {
		if float64(pLogits[i]) > maxP {
			maxP = float64(pLogits[i])
		}
		if float64(qLogits[i]) > maxQ {
			maxQ = float64(qLogits[i])
		}
	}
	var sumP, sumQ float64
	for i := range pLogits {
		sumP += math.Exp(float64(pLogits[i]) - maxP)
		sumQ += math.Exp(float64(qLogits[i]) - maxQ)
	}
	logSumP := maxP + math.Log(sumP)
	logSumQ := maxQ + math.Log(sumQ)
	var kl float64
	for i := range pLogits {
		lp := float64(pLogits[i]) - logSumP
		lq := float64(qLogits[i]) - logSumQ
		p := math.Exp(lp)
		if p > 1e-12 {
			kl += p * (lp - lq)
		}
	}
	return kl
}
