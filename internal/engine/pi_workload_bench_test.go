package engine

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// TestPiAgentWorkloadProfile benchmarks and profiles the realistic pi-agent workflow under
// production elastic settings (-elastic-vram-keep-mib 1280, -elastic-sysram-keep-mib 4096,
// mtp-iq4_nl, draft-vocab, expert-profile, AdaptiveCache, 32K KV resident window):
//  1. Decode Prose MTP+Suffix (p1 -> p2 warm)  [target: > 125 tok/s on p2]
//  2. Standalone Prefill 16K / 18K / 32K       [target: > 6,150 tok/s]
//  3. Multi-turn pi-agent session 0 -> 190K context (thinking + tool-call JSON + delta tool outputs)
//     with per-turn Prefill/Decode/QSA/MTP telemetry (+ 10ns GPUProf when SINFERENCE_GPUPROF=1).
func TestPiAgentWorkloadProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 pi-agent workload benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}

	kvQuant := testutil.BenchKVQuant()
	enableGPUProf := testutil.BenchGPUProf()
	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              testPLE,
		ProfilePath:          testProfile,
		MTPPath:              testMTP,
		DraftVocabPath:       testDraftVocab,
		KeepVRAMMiB:          1280,
		ElasticSysRAMKeepMiB: 4096,
		CopyRAMExperts:       true,
		KVResidentCells:      32768,
		KVQuant:              kvQuant,
		MaxContextLength:     262144,
		Adapt:                DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	snap0 := eng.ElasticSnapshot()
	t.Logf("[Env] VRAM=%d experts (%d/%d segs, free=%dMiB) RAM=%d experts (%d segs, avail=%dMiB) MTP=%s",
		snap0.VRAMExperts, snap0.VRAMSegs, snap0.VRAMMaxSegs, snap0.VRAMFreeBytes>>20,
		snap0.RAMExperts, snap0.RAMLoadedSegs, snap0.RAMAvailBytes>>20, testMTP)

	greedy := SamplingParams{Temperature: 0}

	// Warmup GPU clocks + decode pipelines
	warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
	if _, err := eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy}); err != nil {
		t.Fatalf("warmup: %v", err)
	}

	suiteFilter := os.Getenv("SINFERENCE_PI_SUITE") // "", "1", "2", "3", "1,2", etc.
	wantSuite := func(id string) bool {
		return suiteFilter == "" || strings.Contains(suiteFilter, id)
	}

	// =========================================================================
	// Suite 1: Decode Prose MTP+Suffix (p1 -> p2) — target > 125 tok/s on p2
	// =========================================================================
	pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
	proseToks := eng.Tokenizer.Encode(pProse, true)

	runProse := func(label string) float64 {
		eng.ResetSession(eng.activeSession, false)
		w0 := eng.Metrics.SpecWindows.Load()
		d0 := eng.Metrics.SpecDraftTokens.Load()
		a0 := eng.Metrics.SpecAcceptedTokens.Load()
		s0 := eng.Metrics.SuffixHits.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		prof := &DecodeProfile{}
		eng.ProfileDecode = prof
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: proseToks,
			MaxTokens:    128,
			Sampling:     greedy,
		})
		eng.ProfileDecode = nil
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		toks := len(res.Tokens)
		tps := float64(toks) / (res.DecodeMS / 1000.0)
		w := eng.Metrics.SpecWindows.Load() - w0
		dr := eng.Metrics.SpecDraftTokens.Load() - d0
		ac := eng.Metrics.SpecAcceptedTokens.Load() - a0
		sf := eng.Metrics.SuffixHits.Load() - s0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		hitPct := 0.0
		if h+mi > 0 {
			hitPct = 100.0 * float64(h) / float64(h+mi)
		}
		accPct := 0.0
		if dr > 0 {
			accPct = 100.0 * float64(ac) / float64(dr)
		}
		tpw := 0.0
		if w > 0 {
			tpw = float64(toks-1) / float64(w)
		}
		n := float64(max(prof.Steps, 1))
		t.Logf("[Suite1 %-22s] %3d tok in %6.1f ms -> %6.2f tok/s | hit=%5.1f%% | %.2f tok/win (acc=%4.1f%% suf=%d/%d) | ms/win: GDN=%.2f QSA1=%.2f QIdx=%.2f QSA2=%.2f CPU=%.2f LM=%.2f Com=%.2f Adp=%.2f MTP=%.2f DH=%.2f Ver=%.2f",
			label, toks, res.DecodeMS, tps, hitPct, tpw, accPct, sf, w,
			prof.GDNPartAMS/n, prof.QSAPart1MS/n, prof.QSAIdxMS/n, prof.QSAPart2MS/n,
			prof.CPUMissMS/n, prof.LMHeadMS/n, prof.CommitMS/n, prof.AdaptSwapMS/n,
			prof.MTPDraftMS/n, prof.DraftHostMS/n, prof.VerifyMS/n)
		return tps
	}

	var gp *GPUProfiler
	if enableGPUProf {
		var err error
		gp, err = NewGPUProfiler(eng.hsaCtx, 65536)
		if err != nil {
			t.Fatalf("NewGPUProfiler: %v", err)
		}
		defer gp.Close()
	}

	var proseP2TPS float64
	if wantSuite("1") {
		runProse("Prose MTP+Suffix (p1)")
		proseP2TPS = runProse("Prose MTP+Suffix (p2)")

		// GPUProf on Prose MTP+Suffix (p2-like warm pass)
		if enableGPUProf {
			eng.ResetSession(eng.activeSession, false)
			eng.AttachGPUProfiler(gp)
			gp.Reset()
			tGP := time.Now()
			_, err = eng.Generate(GenerateRequest{PromptTokens: proseToks, MaxTokens: 48, Sampling: greedy})
			if err != nil {
				t.Fatalf("GPUProf Prose: %v", err)
			}
			gp.SetWallMS(float64(time.Since(tGP).Microseconds()) / 1000.0)
			eng.AttachGPUProfiler(nil)
			t.Logf("\n%s", gp.FormatSummary("Suite1: Decode Prose MTP+Suffix (48 tok)", 25))
		}
	}

	if !wantSuite("2") && !wantSuite("3") {
		return
	}

	// =========================================================================
	// Suite 2: Standalone Prefill 16K / 18K / 32K (warm own_region) — target > 6,150 tok/s
	// =========================================================================
	var prosePostPF float64
	if wantSuite("2") {
		baseText := "In modern Vulkan 1.4 inference engines, sparse Mixture-of-Experts routing overlaps GDDR6 resident expert matmuls with ReBAR staged off-VRAM experts and chunked GDN state-space recurrences. "
		repToks := eng.Tokenizer.Encode(strings.Repeat(baseText, 1200), true)
		makeToks := func(n int) []int32 {
			out := make([]int32, 0, n)
			for len(out) < n {
				out = append(out, repToks...)
			}
			return out[:n]
		}

		// Warm Prefill shader compilation & own_region sizing at 16K once
		eng.ResetSession(eng.activeSession, false)
		if _, err := eng.PrefillChunk(eng.activeSession, makeToks(16384), true, false); err != nil {
			t.Fatalf("warmup prefill 16K: %v", err)
		}
		snapPF := eng.ElasticSnapshot()
		wsMaxT, ringSlots := 0, 0
		if eng.pf != nil {
			if eng.pf.ws != nil {
				wsMaxT = eng.pf.ws.MaxTokens()
			}
			if eng.pf.ring != nil {
				ringSlots = eng.pf.ring.NumSlots()
			}
		}
		t.Logf("[Suite2 Env] vramSegs=%d/%d vramFree=%dMiB ownRegion=%dMiB (wsMaxT=%d ringSlots=%d) spillSegs=%d ssd=%d",
			snapPF.VRAMSegs, snapPF.VRAMMaxSegs, snapPF.VRAMFreeBytes>>20, snapPF.OwnRegionBytes>>20,
			wsMaxT, ringSlots, snapPF.SpillSegs, snapPF.SSDExperts)

		for _, nTok := range []int{16384, 18432, 32768} {
			toks := makeToks(nTok)
			eng.ResetSession(eng.activeSession, false)
			prof := &PrefillProfile{}
			eng.ProfilePrefill = prof
			t0 := time.Now()
			_, err := eng.PrefillChunk(eng.activeSession, toks, true, false)
			dt := time.Since(t0)
			eng.ProfilePrefill = nil
			if err != nil {
				t.Fatalf("Prefill(%d): %v", nTok, err)
			}
			t.Logf("[Suite2 Prefill %5d tok] %7.1f ms -> %7.1f tok/s (chunks=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QIdx=%.1f Rtr=%.1f MoE=%.1f LM=%.1f ms)",
				nTok, float64(dt.Microseconds())/1000.0, float64(nTok)/dt.Seconds(), prof.Chunks,
				prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
		}

		// GPUProf on 16K Prefill
		if enableGPUProf {
			eng.ResetSession(eng.activeSession, false)
			eng.AttachGPUProfiler(gp)
			gp.Reset()
			tPFGP := time.Now()
			if _, err := eng.PrefillChunk(eng.activeSession, makeToks(16384), true, false); err != nil {
				t.Fatalf("GPUProf Prefill 16K: %v", err)
			}
			gp.SetWallMS(float64(time.Since(tPFGP).Microseconds()) / 1000.0)
			eng.AttachGPUProfiler(nil)
			t.Logf("\n%s", gp.FormatSummary("Suite2: Prefill 16K (16384 tok, with MTP)", 22))
		}

		// Re-check Prose p2 AFTER own_region is allocated (real pi state after first big prefill!)
		prosePostPF = runProse("Prose (post-PF ownReg)")
	}

	if !wantSuite("3") {
		return
	}

	// =========================================================================
	// Suite 3: Realistic Multi-Turn pi Agent Session (0 -> ~190K context!)
	// Simulates user question -> dozens of thinking + tool-call + tool-output turns growing to ~190K.
	// =========================================================================
	eng.ResetSession(eng.activeSession, false)
	sysPrompt := "You are pi, an autonomous coding agent. Think step by step inside <think>...</think>, invoke tools using JSON when needed, and synthesize concise accurate answers."
	var convo strings.Builder
	convo.WriteString("<|im_start|>system\n")
	convo.WriteString(sysPrompt)
	convo.WriteString("<|im_end|>\n<|im_start|>user\nInvestigate the Vulkan memory allocator, KV cache streaming, and speculative decoder across the repository and produce a performance audit.<|im_end|>\n")

	makeToolResult := func(step int, approxTokens int) string {
		var b strings.Builder
		fmt.Fprintf(&b, "<|im_start|>user\n<tool_response name=\"read_file\" step=\"%d\">\n", step)
		// Generate realistic varied Go/Vulkan/log-like code blocks (~2.8 chars/tok for code identifiers)
		lineIdx := 0
		for b.Len() < approxTokens*28/10 {
			fmt.Fprintf(&b, "// module_%02d_fn_%04d: dispatch compute pipeline stage=%d slot=%d offset=0x%x\n",
				step, lineIdx, (step+lineIdx)%48, lineIdx%512, (step*4096+lineIdx*64)&0xFFFFFF)
			fmt.Fprintf(&b, "func handleStage_%02d_%04d(ctx *vkContext, bufAddr uint64, count uint32) error { if count == 0 { return nil }; return ctx.submit(bufAddr, count) }\n",
				step, lineIdx)
			lineIdx++
		}
		b.WriteString("</tool_response>\nContinue your investigation: think briefly and either inspect the next subsystem or summarize findings.<|im_end|>\n")
		return b.String()
	}

	// Target cumulative context progression: ~1K -> 8K -> 24K -> 48K -> 96K -> 144K -> 190K
	turnDeltaTargets := []int{0, 7000, 16000, 24000, 48000, 48000, 46000}
	var totalPiPrefillMS, totalPiDecodeMS float64
	var totalPiPrefillTok, totalPiDecodeTok int

	for turnIdx, deltaTok := range turnDeltaTargets {
		if deltaTok > 0 {
			convo.WriteString(makeToolResult(turnIdx, deltaTok))
		}
		convo.WriteString("<|im_start|>assistant\n<think>\n")
		promptToks := eng.Tokenizer.Encode(convo.String(), true)

		w0 := eng.Metrics.SpecWindows.Load()
		d0 := eng.Metrics.SpecDraftTokens.Load()
		a0 := eng.Metrics.SpecAcceptedTokens.Load()
		s0 := eng.Metrics.SuffixHits.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		pfProf := &PrefillProfile{}
		decProf := &DecodeProfile{}
		eng.ProfilePrefill = pfProf
		eng.ProfileDecode = decProf

		maxGen := 96
		if turnIdx == len(turnDeltaTargets)-1 {
			maxGen = 128
		}
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: promptToks,
			MaxTokens:    maxGen,
			Sampling:     greedy,
		})
		eng.ProfilePrefill = nil
		eng.ProfileDecode = nil
		if err != nil {
			t.Fatalf("pi turn %d (ctx=%d): %v", turnIdx, len(promptToks), err)
		}

		// Append assistant output back into conversation so next turn hits exact Prefix Cache!
		outText := eng.Tokenizer.Decode(res.Tokens, true)
		convo.WriteString(outText)
		if !strings.HasSuffix(outText, "<|im_end|>") {
			convo.WriteString("<|im_end|>\n")
		}

		newPF := len(promptToks) - res.CachedPrefix
		pfTPS := 0.0
		if res.PrefillMS > 0 && newPF > 0 {
			pfTPS = float64(newPF) / (res.PrefillMS / 1000.0)
		}
		decTPS := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
		w := eng.Metrics.SpecWindows.Load() - w0
		dr := eng.Metrics.SpecDraftTokens.Load() - d0
		ac := eng.Metrics.SpecAcceptedTokens.Load() - a0
		sf := eng.Metrics.SuffixHits.Load() - s0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		hitPct := 0.0
		if h+mi > 0 {
			hitPct = 100.0 * float64(h) / float64(h+mi)
		}
		accPct := 0.0
		if dr > 0 {
			accPct = 100.0 * float64(ac) / float64(dr)
		}
		n := float64(max(decProf.Steps, 1))
		snapT := eng.ElasticSnapshot()

		totalPiPrefillMS += res.PrefillMS
		totalPiDecodeMS += res.DecodeMS
		totalPiPrefillTok += newPF
		totalPiDecodeTok += len(res.Tokens)

		t.Logf("[pi Turn %d | ctx=%6d cached=%6d new=%5d] PF=%6.1fms (%6.0f t/s | GDN=%.0f QSA=%.0f MoE=%.0f LM=%.0f) | DEC=%3d tok %6.1fms (%5.1f t/s | acc=%4.1f%% suf=%d/%d hit=%4.1f%% | ms/w: GDN=%.1f Q1=%.1f QIdx=%.1f[s=%.1f tk=%.1f] Q2=%.1f CPU=%.1f MTP=%.1f) | vFree=%dMiB rAvail=%dMiB ssd=%d",
			turnIdx, len(promptToks), res.CachedPrefix, newPF,
			res.PrefillMS, pfTPS, pfProf.GDNMS, pfProf.QSAMS, pfProf.MoEMS, pfProf.LMHeadMS,
			len(res.Tokens), res.DecodeMS, decTPS, accPct, sf, w, hitPct,
			decProf.GDNPartAMS/n, decProf.QSAPart1MS/n, decProf.QSAIdxMS/n,
			decProf.QSAIdxScoMS/n, decProf.QSAIdxTopKMS/n, decProf.QSAPart2MS/n,
			decProf.CPUMissMS/n, decProf.MTPDraftMS/n,
			snapT.VRAMFreeBytes>>20, snapT.RAMAvailBytes>>20, snapT.SSDExperts)
	}

	// GPUProf on 190K Decode (24 tokens) when SINFERENCE_GPUPROF=1
	if enableGPUProf {
		convo.WriteString("<|im_start|>user\nGive a 2-sentence final conclusion.<|im_end|>\n<|im_start|>assistant\n<think>\n")
		toks190K := eng.Tokenizer.Encode(convo.String(), true)
		eng.AttachGPUProfiler(gp)
		gp.Reset()
		t190 := time.Now()
		_, err = eng.Generate(GenerateRequest{PromptTokens: toks190K, MaxTokens: 24, Sampling: greedy})
		if err != nil {
			t.Fatalf("GPUProf 190K decode: %v", err)
		}
		gp.SetWallMS(float64(time.Since(t190).Microseconds()) / 1000.0)
		eng.AttachGPUProfiler(nil)
		t.Logf("\n%s", gp.FormatSummary(fmt.Sprintf("Suite3: 190K Context Turn (%d tok ctx, 24 gen)", len(toks190K)), 22))
	}

	t.Logf("[SUMMARY] Prose_p2=%.2f tok/s | Prose_postPF=%.2f tok/s | pi_0_to_190K: Prefill=%d new tok in %.1fs (%.0f tok/s), Decode=%d tok in %.1fs (%.1f tok/s)",
		proseP2TPS, prosePostPF,
		totalPiPrefillTok, totalPiPrefillMS/1000.0, float64(totalPiPrefillTok)/(totalPiPrefillMS/1000.0),
		totalPiDecodeTok, totalPiDecodeMS/1000.0, float64(totalPiDecodeTok)/(totalPiDecodeMS/1000.0))
}
