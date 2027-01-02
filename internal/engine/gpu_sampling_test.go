package engine

import (
	"os"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// TestIssue22SamplingDecodeProfile measures Decode throughput, DecodeProfile breakdown, and 10ns GPUProfiler stats
// for Greedy and Non-Greedy (temp=1.0, top_k=20, top_p=0.95, presence_penalty=0 and 1.5) paths.
func TestIssue22SamplingDecodeProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		KeepVRAMMiB:     1536,
		MaxVRAMSegments: 0,
		CopyRAMExperts:  true,
		KVResidentCells: 16384,
		Adapt:           DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	t.Logf("Env: VRAM=%d experts (%d segs), RAM=%d experts (%d segs)",
		eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount, eng.Metrics.RAMExpertSegs)

	greedy := SamplingParams{Temperature: 0, RepetitionPenalty: 1.0}
	samp0 := SamplingParams{
		Temperature:         1.0,
		ThinkingTemperature: -1.0,
		TopK:                20,
		TopP:                0.95,
		Seed:                42,
		PresencePenalty:     0.0,
		RepetitionPenalty:   1.0,
	}
	sampPres := SamplingParams{
		Temperature:         1.0,
		ThinkingTemperature: -1.0,
		TopK:                20,
		TopP:                0.95,
		Seed:                42,
		PresencePenalty:     1.5,
		RepetitionPenalty:   1.0,
	}

	warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy})
	_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: samp0})

	pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
	pEdit := tokenizer.FormatChatPrompt("", "Repeat the following JSON configuration verbatim, changing only \"version\" from \"1.0\" to \"2.0\":\n```json\n{\"engine\": \"sinference\", \"architecture\": \"qwen4exp\", \"quantization\": \"UD-IQ2_XS\", \"backend\": \"vulkan-1.4\", \"gpu\": \"AMD Radeon AI PRO R9700\", \"features\": [\"wave32\", \"bda\", \"q8_0_soa\", \"mtp\", \"wide_suffix\", \"adaptive_cache\"], \"version\": \"1.0\"}\n```", false)

	runClean := func(label, prompt string, maxTok int, disableSpec bool, sp SamplingParams) {
		eng.disableSpeculative = disableSpec
		eng.ResetSession(eng.activeSession, false)
		w0 := eng.Metrics.SpecWindows.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		prof := &DecodeProfile{}
		eng.ProfileDecode = prof
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: eng.Tokenizer.Encode(prompt, true),
			MaxTokens:    maxTok,
			Sampling:     sp,
		})
		eng.ProfileDecode = nil
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		toks := len(res.Tokens)
		tps := float64(toks) / (res.DecodeMS / 1000.0)
		w := eng.Metrics.SpecWindows.Load() - w0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		hitRate := 0.0
		if h+mi > 0 {
			hitRate = 100.0 * float64(h) / float64(h+mi)
		}
		tpw := 0.0
		if w > 0 {
			tpw = float64(toks-1) / float64(w)
		}
		n := float64(prof.Steps)
		if n < 1 {
			n = 1
		}
		msPerWin := res.DecodeMS / n
		t.Logf("[CLEAN] %-28s | %3d tok in %6.1f ms -> %6.2f tok/s | %5.2f ms/win | hit=%5.1f%% | %.2f tok/win | LM=%.2f Copy=%.2f Ver=%.2f Com=%.2f MTP=%.2f",
			label, toks, res.DecodeMS, tps, msPerWin, hitRate, tpw,
			prof.LMHeadMS/n, prof.LogitsCopyMS/n, prof.VerifyMS/n, prof.CommitMS/n, prof.MTPDraftMS/n)
	}

	runClean("Greedy Prose MTP (p1)", pProse, 96, false, greedy)
	runClean("Greedy Prose MTP (p2)", pProse, 96, false, greedy)
	runClean("Samp(p=0) Prose T=1", pProse, 96, true, samp0)
	runClean("Samp(p=0) Prose MTP (p1)", pProse, 96, false, samp0)
	runClean("Samp(p=0) Prose MTP (p2)", pProse, 96, false, samp0)
	runClean("Samp(p=1.5) Prose MTP (p1)", pProse, 96, false, sampPres)
	runClean("Samp(p=1.5) Prose MTP (p2)", pProse, 96, false, sampPres)
	runClean("Samp(p=0) JSON Edit", pEdit, 96, false, samp0)
	runClean("Samp(p=1.5) JSON Edit", pEdit, 96, false, sampPres)

	// Instrumented 10ns GPU dispatch profiling for Non-Greedy Decode
	gp, err := NewGPUProfiler(eng.hsaCtx, 32768)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()
	eng.AttachGPUProfiler(gp)
	defer eng.AttachGPUProfiler(nil)

	runProf := func(label, prompt string, maxTok int, sp SamplingParams) {
		eng.disableSpeculative = false
		eng.ResetSession(eng.activeSession, false)
		gp.Reset()
		pToks := eng.Tokenizer.Encode(prompt, true)
		t0 := time.Now()
		_, err := eng.Generate(GenerateRequest{
			PromptTokens: pToks,
			MaxTokens:    maxTok,
			Sampling:     sp,
		})
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("Generate %s: %v", label, err)
		}
		gp.SetWallMS(wallMS)
		t.Logf("\n%s", gp.FormatSummary(label, 20))
	}

	runProf("NonGreedy Samp(p=0) Prose 32tok", pProse, 32, samp0)
	runProf("NonGreedy Samp(p=1.5) Prose 32tok", pProse, 32, sampPres)
}

// TestIssue22GPUSamplingExactMatch verifies end-to-end token-for-token equivalence between the GPU
// sampling/verification path (mode==2) and the reference CPU path (mode==1) across real model decode,
// covering temp/top_k/top_p combinations, presence/frequency/repetition penalties, thinking_temperature
// split, and top_k<=0 CPU fallback.
func TestIssue22GPUSamplingExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		KeepVRAMMiB:     1536,
		MaxVRAMSegments: 0,
		CopyRAMExperts:  true,
		KVResidentCells: 16384,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	// Verify fallback predicate directly
	if eng.canUseGPUSampling(SamplingParams{Temperature: 1.0, TopK: 0, TopP: 0.95, RepetitionPenalty: 1.0}, 0) {
		t.Fatalf("top_k=0 with temp>0 must fall back to CPU")
	}
	if eng.canUseGPUSampling(SamplingParams{Temperature: 1.0, TopK: 65, TopP: 0.95, RepetitionPenalty: 1.0}, 0) {
		t.Fatalf("top_k=65 with temp>0 must fall back to CPU")
	}
	if !eng.canUseGPUSampling(SamplingParams{Temperature: 1.0, TopK: 64, TopP: 0.95, RepetitionPenalty: 1.0}, 0) {
		t.Fatalf("top_k=64 with temp>0 should use GPU path")
	}
	if !eng.canUseGPUSampling(SamplingParams{Temperature: 0, ThinkingTemperature: -1, PresencePenalty: 1.5, RepetitionPenalty: 1.0}, 0) {
		t.Fatalf("penalty-only greedy should use GPU path")
	}

	pShort := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Explain Vulkan compute shaders briefly.", false), true)
	pThink := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "What is 17 * 23? Answer briefly.", true), true)

	// Warmup prefill & decode once so lazy one-time init (ensurePrefillReady / preRec) is identical across GPU vs CPU runs.
	eng.ResetSession(eng.activeSession, false)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: pShort, MaxTokens: 4, Sampling: SamplingParams{Temperature: 0, RepetitionPenalty: 1.0}})

	cases := []struct {
		name        string
		prompt      []int32
		maxTok      int
		disableSpec bool
		sp          SamplingParams
	}{
		{
			name:   "Temp1.0_K20_P0.95_Spec",
			prompt: pShort, maxTok: 24, disableSpec: false,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: -1, TopK: 20, TopP: 0.95, Seed: 42, RepetitionPenalty: 1.0},
		},
		{
			name:   "Temp0.7_K20_P0.80_Spec",
			prompt: pShort, maxTok: 24, disableSpec: false,
			sp: SamplingParams{Temperature: 0.7, ThinkingTemperature: -1, TopK: 20, TopP: 0.80, Seed: 123, RepetitionPenalty: 1.0},
		},
		{
			name:   "Temp1.0_K1_P1.0_Spec",
			prompt: pShort, maxTok: 20, disableSpec: false,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: -1, TopK: 1, TopP: 1.0, Seed: 7, RepetitionPenalty: 1.0},
		},
		{
			name:   "Temp1.0_K64_P0.95_T1",
			prompt: pShort, maxTok: 20, disableSpec: true,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: -1, TopK: 64, TopP: 0.95, Seed: 99, RepetitionPenalty: 1.0},
		},
		{
			name:   "PenaltyGreedy_Presence1.5",
			prompt: pShort, maxTok: 24, disableSpec: false,
			sp: SamplingParams{Temperature: 0.0, ThinkingTemperature: -1, TopK: 0, TopP: 1.0, Seed: 1, PresencePenalty: 1.5, RepetitionPenalty: 1.0},
		},
		{
			name:   "PenaltyCombined_Spec",
			prompt: pShort, maxTok: 24, disableSpec: false,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: -1, TopK: 20, TopP: 0.95, Seed: 55, PresencePenalty: 1.2, FrequencyPenalty: 0.3, RepetitionPenalty: 1.1},
		},
		{
			name:   "ThinkingTempSplit_Spec",
			prompt: pThink, maxTok: 32, disableSpec: false,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: 0.6, TopK: 20, TopP: 0.95, Seed: 77, RepetitionPenalty: 1.0},
		},
		{
			name:   "TopK0_CPUFallback",
			prompt: pShort, maxTok: 12, disableSpec: false,
			sp: SamplingParams{Temperature: 1.0, ThinkingTemperature: -1, TopK: 0, TopP: 0.95, Seed: 42, RepetitionPenalty: 1.0},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			eng.disableSpeculative = tc.disableSpec

			// Run GPU path (or automatic fallback for TopK=0)
			eng.disableGPUSampling = false
			eng.ResetSession(eng.activeSession, false)
			resGPU, err := eng.Generate(GenerateRequest{PromptTokens: tc.prompt, MaxTokens: tc.maxTok, Sampling: tc.sp})
			if err != nil {
				t.Fatalf("GPU Generate: %v", err)
			}

			// Run reference CPU path
			eng.disableGPUSampling = true
			eng.ResetSession(eng.activeSession, false)
			resCPU, err := eng.Generate(GenerateRequest{PromptTokens: tc.prompt, MaxTokens: tc.maxTok, Sampling: tc.sp})
			if err != nil {
				t.Fatalf("CPU Generate: %v", err)
			}
			eng.disableGPUSampling = false

			if len(resGPU.Tokens) != len(resCPU.Tokens) {
				t.Fatalf("token count mismatch: GPU=%d CPU=%d\nGPU=%v\nCPU=%v",
					len(resGPU.Tokens), len(resCPU.Tokens), resGPU.Tokens, resCPU.Tokens)
			}
			for i := range resGPU.Tokens {
				if resGPU.Tokens[i] != resCPU.Tokens[i] {
					t.Fatalf("token[%d] mismatch: GPU=%d CPU=%d\nGPU=%v\nCPU=%v",
						i, resGPU.Tokens[i], resCPU.Tokens[i], resGPU.Tokens, resCPU.Tokens)
				}
			}
			t.Logf("%-26s: %d/%d tokens 100%% identical (GPU=%.1fms CPU=%.1fms)",
				tc.name, len(resGPU.Tokens), len(resCPU.Tokens), resGPU.DecodeMS, resCPU.DecodeMS)
		})
	}
}
