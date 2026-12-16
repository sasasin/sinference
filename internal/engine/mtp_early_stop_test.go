package engine

import (
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/tokenizer"
)

// TestIssue23MTPEarlyStopExactMatch verifies on the real Qwen3.8-Flash-Next + MTP model that:
//  1. GPU 0-WG indirect early-stop (both Draft and DraftFromGPUR) matches CPU sequential MTPDrafter.Step 100%
//     across minCumProb = {0.0, 0.08, 0.20, 0.50, 0.99} and maxSpec = {3, 5}.
//  2. Skipped steps do not increment scPosBuf or scWidths.
//  3. Crossing the 2051-token boundary into the long-context MTP Block Indexer fallback remains 100% lossless.
func TestIssue23MTPEarlyStopExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 MTP exact-match test in -short")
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
		Adapt:           AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	m := eng.mtp
	t.Logf("MTP indirect grid table: %d unique slots (cap 64)", len(m.indirectGrids))
	if len(m.indirectGrids) == 0 || len(m.indirectGrids) > 32 {
		t.Fatalf("unexpected indirectGrids count: %d", len(m.indirectGrids))
	}

	greedy := SamplingParams{Temperature: 0}
	prompt := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses.", false)
	eng.ResetSession(eng.activeSession, false)
	res, err := eng.Generate(GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(prompt, true),
		MaxTokens:    24,
		Sampling:     greedy,
	})
	if err != nil {
		t.Fatalf("seed Generate: %v", err)
	}
	if len(res.Tokens) == 0 {
		t.Fatal("seed Generate returned 0 tokens")
	}

	// Flush any pending MTP KV so mtp.kvPos aligns with activeSession.Pos - 1.
	if err := m.FlushPendingKV(); err != nil {
		t.Fatalf("FlushPendingKV: %v", err)
	}
	baseTok := res.Tokens[len(res.Tokens)-1]
	baseR := append([]float32(nil), eng.activeSession.LastR[:eng.Cfg.HCD]...)
	mtpPos := eng.activeSession.Pos - 1
	if mtpPos < 10 {
		t.Fatalf("unexpected mtpPos=%d", mtpPos)
	}

	// Reference CPU sequential MTPDrafter.Step loop.
	runSeqRef := func(maxSpec int, minCum float32) ([]int32, []float32) {
		m.kvPos = mtpPos
		m.lastSelLen = 0
		m.pendToks = m.pendToks[:0]
		m.pendR = m.pendR[:0]
		var out []int32
		var probs []float32
		curTok := baseTok
		curR := baseR
		cum := float32(1.0)
		for s := 0; s < maxSpec; s++ {
			pred, prob, nextR, err := m.Step(curTok, curR, mtpPos+s, s == 0)
			if err != nil {
				t.Fatalf("Step(%d): %v", s, err)
			}
			cum *= prob
			out = append(out, pred)
			probs = append(probs, prob)
			if cum < minCum {
				break
			}
			curTok = pred
			curR = nextR
		}
		return out, probs
	}

	// Helper to load baseR into GPU e.scR[0] so DraftFromGPUR exercises the fused cbPrepAndPop + cbDraftGPU path.
	stageBaseRToGPU := func() {
		copy(eng.hR[:eng.Cfg.HCD], baseR)
		if err := eng.vkCtx.BeginCmd(eng.cbA, 0x00000001); err != nil { // CmdUsageOneTime
			t.Fatalf("BeginCmd stageBaseR: %v", err)
		}
		eng.cmdCopyF32(eng.cbA, eng.scRHost.BDA, eng.scR.BDA, eng.Cfg.HCD)
		if err := eng.vkCtx.EndCmd(eng.cbA); err != nil {
			t.Fatalf("EndCmd stageBaseR: %v", err)
		}
		if err := eng.vkCtx.SubmitAndWait(0, eng.cbA); err != nil {
			t.Fatalf("SubmitAndWait stageBaseR: %v", err)
		}
	}

	thresholds := []float32{0.0, 0.08, 0.20, 0.50, 0.99}
	specs := []int{3, 5}
	for _, spec := range specs {
		for _, minCum := range thresholds {
			wantDrafts, probs := runSeqRef(spec, minCum)

			// 1. Test Draft() (cbDraft GPU early-stop)
			m.kvPos = mtpPos
			m.lastSelLen = 0
			m.pendToks = m.pendToks[:0]
			m.pendR = m.pendR[:0]
			gotDraft, err := m.Draft(baseTok, baseR, mtpPos, spec, minCum)
			if err != nil {
				t.Fatalf("Draft(spec=%d, cum=%.2f): %v", spec, minCum, err)
			}
			if !reflect.DeepEqual(gotDraft, wantDrafts) {
				t.Fatalf("Draft(spec=%d, cum=%.2f) mismatch: got=%v want=%v (probs=%v)", spec, minCum, gotDraft, wantDrafts, probs)
			}
			if m.lastActiveSteps != len(wantDrafts) {
				t.Fatalf("Draft(spec=%d, cum=%.2f) activeSteps=%d want %d", spec, minCum, m.lastActiveSteps, len(wantDrafts))
			}
			wantPos := uint32(mtpPos + len(wantDrafts) - 1)
			wantWidth := uint32(mtpPos + len(wantDrafts))
			if m.hPosU32[0] != wantPos || eng.hWidths[0] != wantWidth {
				t.Fatalf("Draft(spec=%d, cum=%.2f) pos/width drift: pos=%d(want %d) width=%d(want %d)",
					spec, minCum, m.hPosU32[0], wantPos, eng.hWidths[0], wantWidth)
			}

			// 2. Test DraftFromGPUR() (cbPrepAndPop + cbDraftGPU GPU early-stop)
			stageBaseRToGPU()
			m.kvPos = mtpPos
			m.lastSelLen = 0
			m.pendToks = m.pendToks[:0]
			m.pendR = m.pendR[:0]
			gotGPUR, err := m.DraftFromGPUR(baseTok, baseR, mtpPos, spec, minCum)
			if err != nil {
				t.Fatalf("DraftFromGPUR(spec=%d, cum=%.2f): %v", spec, minCum, err)
			}
			if !reflect.DeepEqual(gotGPUR, wantDrafts) {
				t.Fatalf("DraftFromGPUR(spec=%d, cum=%.2f) mismatch: got=%v want=%v (probs=%v)", spec, minCum, gotGPUR, wantDrafts, probs)
			}
			if m.lastActiveSteps != len(wantDrafts) {
				t.Fatalf("DraftFromGPUR(spec=%d, cum=%.2f) activeSteps=%d want %d", spec, minCum, m.lastActiveSteps, len(wantDrafts))
			}
			if m.hPosU32[0] != wantPos || eng.hWidths[0] != wantWidth {
				t.Fatalf("DraftFromGPUR(spec=%d, cum=%.2f) pos/width drift: pos=%d(want %d) width=%d(want %d)",
					spec, minCum, m.hPosU32[0], wantPos, eng.hWidths[0], wantWidth)
			}
			t.Logf("spec=%d minCum=%.2f -> active=%d/%d drafts=%v probs=%v (pos=%d width=%d EXACT MATCH)",
				spec, minCum, len(gotDraft), spec, gotDraft, probs, m.hPosU32[0], eng.hWidths[0])
		}
	}

	// 3. Verify 2051-token boundary transition (GPU early-stop fast path -> long-context Block Indexer fallback).
	var sb strings.Builder
	for i := 0; i < 120; i++ {
		sb.WriteString(fmt.Sprintf("Entry %03d: Vulkan compute pipelines dispatch Wave32 subgroups across GDDR6 memory banks. ", i))
	}
	filler := eng.Tokenizer.Encode(sb.String(), false)
	if len(filler) > 2020 {
		filler = filler[:2020]
	}
	suffixPrompt := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Summarize the entries above in three detailed sentences.", false), true)
	// Build a properly terminated chat prompt whose length lands at ~2044 tokens (straddling 2051 during decode).
	rawToks := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", eng.Tokenizer.Decode(filler, true)+"\nSummarize the entries above in three detailed sentences.", false), true)
	if len(rawToks) > 2046 {
		// Trim filler tokens from the middle while preserving the chat suffix.
		trim := len(rawToks) - 2046
		rawToks = append(append([]int32(nil), rawToks[:100]...), rawToks[100+trim:]...)
	}
	_ = suffixPrompt
	if len(rawToks) < 2035 {
		t.Fatalf("boundary prompt too short: %d tokens", len(rawToks))
	}

	eng.disableSpeculative = true
	eng.ResetSession(eng.activeSession, false)
	eng.mtp.Reset()
	baseRes, err := eng.Generate(GenerateRequest{PromptTokens: rawToks, MaxTokens: 24, Sampling: greedy})
	if err != nil {
		t.Fatalf("boundary baseline: %v", err)
	}
	if len(baseRes.Tokens) < 16 {
		t.Fatalf("boundary baseline generated too few tokens (%d) to cross 2051", len(baseRes.Tokens))
	}

	eng.disableSpeculative = false
	eng.mtpSpecOverride = 4
	eng.mtpCumOverride = 0.20
	defer func() {
		eng.mtpSpecOverride = 0
		eng.mtpCumOverride = 0
	}()
	// Legacy 1-CB vs GPU-ES across the 2051-token boundary: both must match 100% (tokens, windows, drafted, accepted)!
	t.Setenv("SINFERENCE_MTP_1CB", "1")
	eng.ResetSession(eng.activeSession, false)
	eng.mtp.Reset()
	wL0 := eng.Metrics.SpecWindows.Load()
	dL0 := eng.Metrics.SpecDraftTokens.Load()
	aL0 := eng.Metrics.SpecAcceptedTokens.Load()
	legRes, err := eng.Generate(GenerateRequest{PromptTokens: rawToks, MaxTokens: 24, Sampling: greedy})
	if err != nil {
		t.Fatalf("boundary legacy-1cb: %v", err)
	}
	wL := eng.Metrics.SpecWindows.Load() - wL0
	dL := eng.Metrics.SpecDraftTokens.Load() - dL0
	aL := eng.Metrics.SpecAcceptedTokens.Load() - aL0

	t.Setenv("SINFERENCE_MTP_1CB", "0")
	eng.ResetSession(eng.activeSession, false)
	eng.mtp.Reset()
	wG0 := eng.Metrics.SpecWindows.Load()
	dG0 := eng.Metrics.SpecDraftTokens.Load()
	aG0 := eng.Metrics.SpecAcceptedTokens.Load()
	specRes, err := eng.Generate(GenerateRequest{PromptTokens: rawToks, MaxTokens: 24, Sampling: greedy})
	if err != nil {
		t.Fatalf("boundary gpu-es: %v", err)
	}
	wG := eng.Metrics.SpecWindows.Load() - wG0
	dG := eng.Metrics.SpecDraftTokens.Load() - dG0
	aG := eng.Metrics.SpecAcceptedTokens.Load() - aG0

	if !reflect.DeepEqual(specRes.Tokens, legRes.Tokens) {
		t.Fatalf("2051-boundary GPU-ES vs Legacy-1CB mismatch:\n  leg=%v\n  gpu=%v", legRes.Tokens, specRes.Tokens)
	}
	if wG != wL || dG != dL || aG != aL {
		t.Fatalf("2051-boundary spec stats mismatch: GPU-ES(w=%d d=%d a=%d) != Legacy-1CB(w=%d d=%d a=%d)",
			wG, dG, aG, wL, dL, aL)
	}
	if eng.activeSession.Pos <= eng.Cfg.IdxTopK {
		t.Fatalf("expected endPos > %d to cross boundary, got %d", eng.Cfg.IdxTopK, eng.activeSession.Pos)
	}
	t.Logf("2051-boundary crossing (%d -> %d pos): GPU-ES == Legacy-1CB %d/%d tok EXACT MATCH (w=%d d=%d a=%d, idxPool=%d blocks; baseMatch=%v)",
		len(rawToks), eng.activeSession.Pos, len(specRes.Tokens), len(legRes.Tokens), wG, dG, aG,
		len(m.idxPool)/eng.Cfg.IdxKeyDim, reflect.DeepEqual(specRes.Tokens, baseRes.Tokens))
}

// TestIssue23MTPEarlyStopProfile benchmarks Prose / Code / JSON across spec=3..5 and multiple minCumProb values.
// Run with SINFERENCE_MTP_BENCH=1 to execute the full matrix.
func TestIssue23MTPEarlyStopProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 MTP early-stop profile in -short")
	}
	if os.Getenv("SINFERENCE_MTP_BENCH") != "1" {
		t.Skip("set SINFERENCE_MTP_BENCH=1 to run full MTP early-stop profile matrix")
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

	greedy := SamplingParams{Temperature: 0}
	warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy})

	prompts := []struct {
		name   string
		prompt string
		maxTok int
	}{
		{"Prose", tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false), 96},
		{"Code", tokenizer.FormatChatPrompt("", "Write a clean, idiomatic Go implementation of a thread-safe LRU cache with generics, supporting Get, Put, Delete, and Len methods, with brief inline comments.", false), 96},
		{"JSON", tokenizer.FormatChatPrompt("", "Generate a detailed JSON specification for a distributed build system with 5 services, each having endpoints, retry policies, timeouts, health checks, and resource limits.", false), 96},
	}

	// Warm AdaptiveCache on each prompt once so measurements reflect steady-state decode.
	for _, tc := range prompts {
		eng.ResetSession(eng.activeSession, false)
		_, _ = eng.Generate(GenerateRequest{
			PromptTokens: eng.Tokenizer.Encode(tc.prompt, true),
			MaxTokens:    tc.maxTok,
			Sampling:     greedy,
		})
	}

	runMode := func(modeName string, env map[string]string, specs []int, cums []float32) {
		for k, v := range env {
			t.Setenv(k, v)
		}
		t.Logf("=== MODE: %s ===", modeName)
		for _, spec := range specs {
			for _, cum := range cums {
				eng.mtpSpecOverride = spec
				eng.mtpCumOverride = cum
				var totToks int
				var totMS, totMTPMS float64
				var totWins, totDrafted, totAccepted int64
				var totSteps, totMTPCalls, totMTPAct, totMTPExec int
				for _, tc := range prompts {
					eng.ResetSession(eng.activeSession, false)
					w0 := eng.Metrics.SpecWindows.Load()
					d0 := eng.Metrics.SpecDraftTokens.Load()
					a0 := eng.Metrics.SpecAcceptedTokens.Load()
					prof := &DecodeProfile{}
					eng.ProfileDecode = prof
					res, err := eng.Generate(GenerateRequest{
						PromptTokens: eng.Tokenizer.Encode(tc.prompt, true),
						MaxTokens:    tc.maxTok,
						Sampling:     greedy,
					})
					eng.ProfileDecode = nil
					if err != nil {
						t.Fatalf("%s spec=%d cum=%.2f %s: %v", modeName, spec, cum, tc.name, err)
					}
					nTok := len(res.Tokens)
					w := eng.Metrics.SpecWindows.Load() - w0
					d := eng.Metrics.SpecDraftTokens.Load() - d0
					a := eng.Metrics.SpecAcceptedTokens.Load() - a0
					n := float64(max(prof.Steps, 1))
					tps := float64(nTok) / (res.DecodeMS / 1000.0)
					msWin := res.DecodeMS / n
					tpw := float64(nTok-1) / float64(max(w, 1))
					avgAct := float64(prof.MTPActiveSteps) / float64(max(prof.MTPDraftCalls, 1))
					avgExec := float64(prof.MTPGPUExecSteps) / float64(max(prof.MTPDraftCalls, 1))
					t.Logf("  %-6s spec=%d cum=%.2f | %5s | %6.2f tok/s | %5.2f ms/win | %.2f tok/win | MTP=%4.2f ms/win | act=%.2f exec=%.2f (acc=%d/%d)",
						modeName, spec, cum, tc.name, tps, msWin, tpw, prof.MTPDraftMS/n, avgAct, avgExec, a, d)
					totToks += nTok
					totMS += res.DecodeMS
					totMTPMS += prof.MTPDraftMS
					totWins += w
					totDrafted += d
					totAccepted += a
					totSteps += prof.Steps
					totMTPCalls += prof.MTPDraftCalls
					totMTPAct += prof.MTPActiveSteps
					totMTPExec += prof.MTPGPUExecSteps
				}
				aggTPS := float64(totToks) / (totMS / 1000.0)
				aggMSWin := totMS / float64(max(totSteps, 1))
				aggTPW := float64(totToks-len(prompts)) / float64(max(totWins, 1))
				aggMTP := totMTPMS / float64(max(totSteps, 1))
				aggAct := float64(totMTPAct) / float64(max(totMTPCalls, 1))
				aggExec := float64(totMTPExec) / float64(max(totMTPCalls, 1))
				t.Logf("  %-6s spec=%d cum=%.2f | %-5s | %6.2f tok/s | %5.2f ms/win | %.2f tok/win | MTP=%4.2f ms/win | act=%.2f exec=%.2f (acc=%d/%d)",
					modeName, spec, cum, "ALL", aggTPS, aggMSWin, aggTPW, aggMTP, aggAct, aggExec, totAccepted, totDrafted)
			}
		}
		eng.mtpSpecOverride = 0
		eng.mtpCumOverride = 0
	}

	mode := os.Getenv("SINFERENCE_MTP_BENCH_MODE")
	specs := []int{3, 4, 5}
	cums := []float32{0.08, 0.15, 0.20, 0.25}
	switch mode {
	case "before":
		runMode("1CB", map[string]string{"SINFERENCE_MTP_1CB": "1", "SINFERENCE_MTP_2STAGE": "0"}, specs, cums)
		runMode("2STAGE", map[string]string{"SINFERENCE_MTP_1CB": "0", "SINFERENCE_MTP_2STAGE": "1"}, []int{4, 5}, cums)
	case "tune":
		runMode("GPU-ES", map[string]string{"SINFERENCE_MTP_1CB": "0", "SINFERENCE_MTP_2STAGE": "0"}, []int{3, 4, 5, 6}, []float32{0.08, 0.12, 0.15, 0.20, 0.25})
	default:
		runMode("GPU-ES", map[string]string{"SINFERENCE_MTP_1CB": "0", "SINFERENCE_MTP_2STAGE": "0"}, specs, cums)
		runMode("1CB", map[string]string{"SINFERENCE_MTP_1CB": "1", "SINFERENCE_MTP_2STAGE": "0"}, specs, cums)
		runMode("2STAGE", map[string]string{"SINFERENCE_MTP_1CB": "0", "SINFERENCE_MTP_2STAGE": "1"}, []int{4, 5}, cums)
	}
	_ = fmt.Sprintf("")
}
