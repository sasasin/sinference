package engine

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// TestPhase8PipelineStaticStats dumps RADV ACO compiler statistics (SGPR, VGPR, Spills, CodeSize, LDS, Waves/SIMD)
// for all Decode, Megakernel, and Prefill pipelines via VK_KHR_pipeline_executable_properties.
func TestPhase8PipelineStaticStats(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 pipeline static stats in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	kvQuant := testutil.BenchKVQuant()
	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              testPLE,
		ProfilePath:          testProfile,
		ESPPath:              testESP,
		MaxVRAMSegments:      2,
		CopyRAMExperts:       false,
		KVResidentCells:      2048,
		KVQuant:              kvQuant,
		DisableSpeculative:   true,
		CapturePipelineStats: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Also compile all Prefill pipelines so they appear in the static stats table!
	if _, err := eng.ensurePrefillReady(2048); err != nil {
		t.Fatalf("ensurePrefillReady: %v", err)
	}

	stats, err := eng.CollectPipelineStats()
	if err != nil {
		t.Fatalf("CollectPipelineStats: %v", err)
	}
	if len(stats) < 20 {
		t.Fatalf("expected >= 20 pipeline stats, got %d", len(stats))
	}
	t.Logf("Collected RADV compiler stats for %d pipelines:\n%s", len(stats), FormatPipelineStatsTable(stats))
}

// TestPhase8PrefillProfile runs full-VRAM 4K & 18K Prefill with both clean wall-time measurement
// and (when SINFERENCE_GPUPROF=1) 10ns-precision GPU dispatch timestamp + CPU/ReBAR overlap profiling.
func TestPhase8PrefillProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Phase 8 prefill profile in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		KeepVRAMMiB:        5120,
		CopyRAMExperts:     os.Getenv("SINFERENCE_BENCH_COPY_RAM") == "1",
		KVResidentCells:    32768,
		KVQuant:            testutil.BenchKVQuant(),
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	t.Logf("Prefill Profile Env: VRAM=%d experts (%d segs), RAM=%d experts",
		eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount)

	base := "In modern large language model inference engines, Mixture-of-Experts architectures combine sparse routing with dense state-space and grouped-query attention layers. "
	allToks := eng.Tokenizer.Encode(strings.Repeat(base, 800), true)
	makeToks := func(n int) []int32 {
		out := make([]int32, 0, n)
		for len(out) < n {
			out = append(out, allToks...)
		}
		return out[:n]
	}

	st := eng.activeSession
	// Warmup clocks & lazy Prefill state at 18K
	eng.ResetSession(st, false)
	if _, err := eng.PrefillChunk(st, makeToks(2048), true, false); err != nil {
		t.Fatalf("warmup prefill: %v", err)
	}

	// 1. Clean (uninstrumented) baseline wall-time at 4K and 18K
	for _, nTok := range []int{4096, 18432} {
		toks := makeToks(nTok)
		eng.ResetSession(st, false)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("clean Prefill(%d): %v", nTok, err)
		}
		t.Logf("[CLEAN] Prefill %5d tok: %7.1f ms -> %7.1f tok/s | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			nTok, float64(dt.Microseconds())/1000.0, float64(nTok)/dt.Seconds(),
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	}

	// 2. Instrumented 10ns GPU dispatch profiling at 4K and 18K (SINFERENCE_GPUPROF=1)
	if !testutil.BenchGPUProf() {
		return
	}
	gp, err := NewGPUProfiler(eng.hsaCtx, 32768)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()
	eng.AttachGPUProfiler(gp)
	defer eng.AttachGPUProfiler(nil)

	for _, nTok := range []int{4096, 18432} {
		toks := makeToks(nTok)
		eng.ResetSession(st, false)
		gp.Reset()
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks, true, false)
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("profiled Prefill(%d): %v", nTok, err)
		}
		gp.SetWallMS(wallMS)
		t.Logf("\n%s", gp.FormatSummary(strings.TrimSpace(
			func() string {
				if nTok == 4096 {
					return "Prefill 4K (4096 tok)"
				}
				return "Prefill 18K (18432 tok)"
			}()), 25))
	}
}

// TestPhase8DecodeProfile runs full-VRAM Decode benchmarks (clean + warm-cache, and when SINFERENCE_GPUPROF=1,
// 10ns GPU dispatch profiling + Doorbell/CPU-miss overlap + MTP 3-step draft breakdown).
func TestPhase8DecodeProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Phase 8 decode profile in -short")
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
		KVQuant:         testutil.BenchKVQuant(),
		Adapt:           DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	t.Logf("Decode Profile Env: VRAM=%d experts (%d segs), RAM=%d experts (%d segs)",
		eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount, eng.Metrics.RAMExpertSegs)

	greedy := SamplingParams{Temperature: 0}
	warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy})

	pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
	pEdit := tokenizer.FormatChatPrompt("", "Repeat the following JSON configuration verbatim, changing only \"version\" from \"1.0\" to \"2.0\":\n```json\n{\"engine\": \"sinference\", \"architecture\": \"qwen4exp\", \"quantization\": \"UD-IQ2_XS\", \"backend\": \"vulkan-1.4\", \"gpu\": \"AMD Radeon AI PRO R9700\", \"features\": [\"wave32\", \"bda\", \"q8_0_soa\", \"mtp\", \"wide_suffix\", \"adaptive_cache\"], \"version\": \"1.0\"}\n```", false)

	runClean := func(label, prompt string, maxTok int, disableSpec bool) {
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
			Sampling:     greedy,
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
		t.Logf("[CLEAN] %-24s | %3d tok in %6.1f ms -> %6.2f tok/s | hit=%5.1f%% | %.2f tok/win | ms/win: GDN=%.2f QSA1=%.2f MoE=%.2f(CPU=%.2f) LM=%.2f Copy=%.2f Ver=%.2f Com=%.2f Adp=%.2f MTP=%.2f Pop=%.2f DH=%.2f",
			label, toks, res.DecodeMS, tps, hitRate, tpw,
			prof.GDNPartAMS/n, prof.QSAPart1MS/n,
			prof.MoEWallMS/n, prof.CPUMissMS/n, prof.LMHeadMS/n,
			prof.LogitsCopyMS/n, prof.VerifyMS/n, prof.CommitMS/n, prof.AdaptSwapMS/n,
			prof.MTPDraftMS/n, prof.MTPPopKVMS/n, prof.DraftHostMS/n)
	}

	// 1. Clean baselines (including 2nd warm pass to see AdaptiveCache impact!)
	runClean("Prose T=1 (pass1)", pProse, 96, true)
	runClean("Prose MTP+Suffix (p1)", pProse, 96, false)
	runClean("Prose MTP+Suffix (p2)", pProse, 96, false)
	runClean("JSON Edit T=1", pEdit, 96, true)
	runClean("JSON WideSuffix (p1)", pEdit, 96, false)
	runClean("JSON WideSuffix (p2)", pEdit, 96, false)

	// 2. Instrumented 10ns GPU dispatch profiling (SINFERENCE_GPUPROF=1)
	if !testutil.BenchGPUProf() {
		return
	}
	gp, err := NewGPUProfiler(eng.hsaCtx, 32768)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()
	eng.AttachGPUProfiler(gp)
	defer eng.AttachGPUProfiler(nil)

	runProf := func(label, prompt string, maxTok int, disableSpec bool) {
		eng.disableSpeculative = disableSpec
		eng.ResetSession(eng.activeSession, false)
		// Prefill prompt without GPUProf so profile captures pure Decode!
		eng.AttachGPUProfiler(nil)
		pToks := eng.Tokenizer.Encode(prompt, true)
		lg, err := eng.PrefillChunk(eng.activeSession, pToks, true, false)
		if err != nil {
			t.Fatalf("prefill %s: %v", label, err)
		}
		firstTok := int32(argmaxF32(lg))

		eng.AttachGPUProfiler(gp)
		gp.Reset()
		t0 := time.Now()
		// Drive decode loop for maxTok-1 tokens using Generate-equivalent steps
		if disableSpec {
			tok := firstTok
			for step := 1; step < maxTok; step++ {
				lg2, err := eng.ForwardBatch(eng.activeSession, []int32{tok}, true, true, false)
				if err != nil {
					t.Fatalf("ForwardBatch T=1: %v", err)
				}
				tok = int32(argmaxF32(lg2))
				if tok == tokenizer.TokenEOS || tok == tokenizer.TokenBOS {
					break
				}
			}
		} else {
			// Run full Generate with GPUProf attached only after prefill by resetting right before Generate
			eng.ResetSession(eng.activeSession, false)
			gp.Reset()
			t0 = time.Now()
			_, err := eng.Generate(GenerateRequest{
				PromptTokens: pToks,
				MaxTokens:    maxTok,
				Sampling:     greedy,
			})
			if err != nil {
				t.Fatalf("Generate %s: %v", label, err)
			}
		}
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		gp.SetWallMS(wallMS)
		t.Logf("\n%s", gp.FormatSummary(label, 25))
	}

	runProf("Decode Prose T=1 (16 tok)", pProse, 16, true)
	runProf("Decode Prose MTP+Suffix (32 tok)", pProse, 32, false)
	runProf("Decode JSON WideSuffix (32 tok)", pEdit, 32, false)

	// 3. Dedicated MTP 3-step Draft GPU Profile
	gp.Reset()
	tMTP := time.Now()
	const nMTP = 10
	for range nMTP {
		_, _ = eng.mtp.Draft(100, eng.activeSession.LastR[:eng.Cfg.HCD], eng.activeSession.Pos-1, 3, 0.2)
	}
	mtpWall := float64(time.Since(tMTP).Microseconds()) / 1000.0
	gp.SetWallMS(mtpWall)
	t.Logf("\n%s", gp.FormatSummary("MTP 3-step Draft (x10 runs)", 20))
}
