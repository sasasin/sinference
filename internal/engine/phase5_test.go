package engine

import (
	"math"
	"os"
	"strings"
	"testing"
	"time"
)

func argmaxF32(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func softmaxKL(pLogits, qLogits []float32) (kl float64, top1P, top1Q int, cosSim float64) {
	n := len(pLogits)
	maxP, maxQ := pLogits[0], qLogits[0]
	for i := 1; i < n; i++ {
		if pLogits[i] > maxP {
			maxP = pLogits[i]
			top1P = i
		}
		if qLogits[i] > maxQ {
			maxQ = qLogits[i]
			top1Q = i
		}
	}
	var sumP, sumQ float64
	pExp := make([]float64, n)
	qExp := make([]float64, n)
	var dot, nP, nQ float64
	for i := 0; i < n; i++ {
		ep := math.Exp(float64(pLogits[i] - maxP))
		eq := math.Exp(float64(qLogits[i] - maxQ))
		pExp[i] = ep
		qExp[i] = eq
		sumP += ep
		sumQ += eq
		fp, fq := float64(pLogits[i]), float64(qLogits[i])
		dot += fp * fq
		nP += fp * fp
		nQ += fq * fq
	}
	cosSim = dot / (math.Sqrt(nP) * math.Sqrt(nQ))
	for i := 0; i < n; i++ {
		p := pExp[i] / sumP
		q := qExp[i] / sumQ
		if p > 1e-12 {
			if q < 1e-30 {
				q = 1e-30
			}
			kl += p * math.Log(p/q)
		}
	}
	return kl, top1P, top1Q, cosSim
}

// TestPhase5GateBQualityAndESP verifies Phase 5 PrefillChunk against exact T=1 Decode reference
// across 8 diverse prompts (EN/JA/Code/JSON/Math/ESP=ON), verifying top-1 match & mean KL <= 0.0025!
func TestPhase5GateBQualityAndESP(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Phase 5 Gate B in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:         testPLE,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		MaxVRAMSegments:    16, // fast load while exercising both Tier 1 VRAM hits & Tier 2 ReBAR streaming ring overlap!
		CopyRAMExperts:     false,
		KVResidentCells:    4096,
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	prompts := []struct {
		name  string
		text  string
		espOn bool
	}{
		{"EN_Capital", "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital city of France? Please answer in one word only.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", false},
		{"JA_Chat", "<|im_start|>system\nあなたは親切で簡潔な日本語AIアシスタントです。<|im_end|>\n<|im_start|>user\n日本で最も標高が高い山の名前を漢字で答えてください。<|im_end|>\n<|im_start|>assistant\n", false},
		{"Go_Code", "<|im_start|>system\nYou are a senior Go systems engineer.<|im_end|>\n<|im_start|>user\nWrite a clean Go function `add(a, b int) int` that returns the sum of two integers.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", false},
		{"Math_Chat", "<|im_start|>system\nYou are a careful mathematics tutor.<|im_end|>\n<|im_start|>user\nWhat is 17 multiplied by 19? Give the exact integer answer.<|im_end|>\n<|im_start|>assistant\n", false},
		{"JSON_Cont", "<|im_start|>system\nRespond only with valid JSON.<|im_end|>\n<|im_start|>user\nReturn a valid JSON object with keys \"name\" set to \"sinference\" and \"version\" set to 5.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{\"name\": \"sinference\", \"version\":", false},
		{"Vulkan_Tech", "<|im_start|>system\nYou are an expert GPU graphics and compute engineer.<|im_end|>\n<|im_start|>user\nSummarize the role of Vulkan 1.4 Cooperative Matrix in GPU matrix multiplication.<|im_end|>\n<|im_start|>assistant\n", false},
		{"JA_ESP_On", "<|im_start|>system\nあなたは親切で簡潔な日本語AIアシスタントです。<|im_end|>\n<|im_start|>user\n日本で最も標高が高い山の名前を漢字で答えてください。<|im_end|>\n<|im_start|>assistant\n", true},
		{"EN_ESP_On", "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital city of France? Please answer in one word only.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", true},
	}

	st := eng.activeSession
	var sumKL, sumContKL float64
	top1Matches := 0
	contMatches := 0

	for _, tc := range prompts {
		toks := eng.Tokenizer.Encode(tc.text, true)
		// 1. Exact T=1 Decode reference (pure FP32 MatVec path!)
		eng.ResetSession(st, tc.espOn)
		var refLogits []float32
		for i, tid := range toks {
			lg, err := eng.ForwardToken(st, tid, i == len(toks)-1, tc.espOn)
			if err != nil {
				t.Fatal(err)
			}
			if i == len(toks)-1 {
				refLogits = lg
			}
		}
		nextTok := int32(argmaxF32(refLogits))
		refCont, err := eng.ForwardToken(st, nextTok, true, tc.espOn)
		if err != nil {
			t.Fatal(err)
		}

		// 2. Phase 5 PrefillChunk
		eng.ResetSession(st, tc.espOn)
		pfLogits, err := eng.PrefillChunk(st, toks, true, tc.espOn)
		if err != nil {
			t.Fatal(err)
		}
		pfCont, err := eng.ForwardToken(st, nextTok, true, tc.espOn)
		if err != nil {
			t.Fatal(err)
		}

		kl, topP, topQ, cos := softmaxKL(refLogits, pfLogits)
		klC, topPC, topQC, cosC := softmaxKL(refCont, pfCont)
		sumKL += kl
		sumContKL += klC
		if topP == topQ {
			top1Matches++
		}
		if topPC == topQC {
			contMatches++
		}
		t.Logf("[%-12s T=%2d esp=%-5v] prefill KL=%.6f cos=%.6f top1=%d/%d (%q) | +1tok KL=%.6f cos=%.6f top1=%d/%d",
			tc.name, len(toks), tc.espOn, kl, cos, topP, topQ,
			eng.Tokenizer.Decode([]int32{int32(topQ)}, false), klC, cosC, topPC, topQC)
	}

	meanKL := sumKL / float64(len(prompts))
	meanContKL := sumContKL / float64(len(prompts))
	t.Logf("=== Gate B Summary (%d prompts): prefill top1=%d/%d meanKL=%.6f | +1tok top1=%d/%d meanKL=%.6f ===",
		len(prompts), top1Matches, len(prompts), meanKL, contMatches, len(prompts), meanContKL)
	if top1Matches != len(prompts) {
		t.Errorf("Gate B top-1 mismatch: %d/%d", top1Matches, len(prompts))
	}
	if meanKL > 0.0025 {
		t.Errorf("Gate B mean KL=%.6f exceeds 0.0025", meanKL)
	}

	// Long-context QSA Block Scorer + 2-Pass Top-K (> 2051 tokens) smoke test
	t.Run("LongContext_QSA_TopK_2150tok", func(t *testing.T) {
		base := "The quick brown fox jumps over the lazy dog while Vulkan Cooperative Matrix computes sparse attention across long contexts. "
		toks := eng.Tokenizer.Encode(strings.Repeat(base, 110), true)
		if len(toks) > 2150 {
			toks = toks[:2150]
		}
		eng.ResetSession(st, false)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		pfLogits, err := eng.PrefillChunk(st, toks, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatal(err)
		}
		topPF := argmaxF32(pfLogits)
		for i, v := range pfLogits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("NaN/Inf at %d", i)
			}
		}
		t.Logf("2150-tok Prefill: %.1f ms (%.1f tok/s) top1=%d (%q) | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			float64(dt.Microseconds())/1000.0, float64(len(toks))/dt.Seconds(),
			topPF, eng.Tokenizer.Decode([]int32{int32(topPF)}, false),
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	})
}

// TestPhase5PrefillBenchmark measures full-VRAM Phase 5 Prefill throughput across 2K / 4K / 18K prompts on R9700.
func TestPhase5PrefillBenchmark(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Phase 5 prefill benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:         testPLE,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		KeepVRAMMiB:        5120,
		CopyRAMExperts:     false,
		KVResidentCells:    32768,
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	t.Logf("Loaded: VRAMExperts=%d (%d segs) RAMExperts=%d", eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount)

	// Verify Phase 5 Prefill -> Phase 4 Generate() E2E continuity!
	t.Run("GenerateE2E_AfterPhase5Prefill", func(t *testing.T) {
		pToks := eng.Tokenizer.Encode("<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital city of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", true)
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: pToks,
			MaxTokens:    16,
			Sampling:     SamplingParams{Temperature: 0.0},
		})
		if err != nil {
			t.Fatalf("Generate E2E failed: %v", err)
		}
		txt := eng.Tokenizer.Decode(res.Tokens, false)
		t.Logf("Generate E2E: prompt=%d gen=%d text=%q (prefill=%.1f ms, decode=%.1f ms)",
			res.PromptTokens, len(res.Tokens), txt, res.PrefillMS, res.DecodeMS)
		if !strings.Contains(txt, "Paris") {
			t.Errorf("expected 'Paris' in output, got %q", txt)
		}
	})

	base := "In modern large language model inference engines, Mixture-of-Experts architectures combine sparse routing with dense state-space and grouped-query attention layers. "
	allToks := eng.Tokenizer.Encode(strings.Repeat(base, 800), true)

	st := eng.activeSession
	for _, nTok := range []int{2048, 4096, 18432} {
		toks := allToks
		for len(toks) < nTok {
			toks = append(toks, allToks...)
		}
		toks = toks[:nTok]
		eng.ResetSession(st, false)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		lg, err := eng.PrefillChunk(st, toks, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("Prefill(%d): %v", nTok, err)
		}
		top1 := argmaxF32(lg)
		t.Logf("Prefill %5d tok: %7.1f ms -> %7.1f tok/s (chunks=%d top1=%d %q) | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			nTok, float64(dt.Microseconds())/1000.0, float64(nTok)/dt.Seconds(), prof.Chunks,
			top1, eng.Tokenizer.Decode([]int32{int32(top1)}, false),
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	}
}
