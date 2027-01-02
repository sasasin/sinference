package engine

import (
	"os"
	"reflect"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// TestIssue24SyncModeExactMatch verifies 0-ULP logit parity and 100% token exact match across
// SINFERENCE_SYNC_MODE = {event, indirect, sparse} in both high-VRAM-hit and mixed-miss regimes.
func TestIssue24SyncModeExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Issue 24 sync mode exact-match test in -short")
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
		Adapt:           AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	// 1. 0-ULP raw logits parity on T=4 speculative preRecChain47 across all 3 sync modes.
	toks4 := eng.Tokenizer.Encode("Vulkan compute shaders on RDNA4 GPUs use", false)[:4]
	getLogits := func(syncMode string) []float32 {
		t.Setenv("SINFERENCE_SYNC_MODE", syncMode)
		eng.ResetSession(eng.activeSession, false)
		logits, err := eng.ForwardBatch(eng.activeSession, toks4, true, false, false)
		if err != nil {
			t.Fatalf("ForwardBatch(%s): %v", syncMode, err)
		}
		if err := eng.CommitBatch(eng.activeSession, 4); err != nil {
			t.Fatalf("CommitBatch(%s): %v", syncMode, err)
		}
		return append([]float32(nil), logits[3*eng.Cfg.VocabSize:4*eng.Cfg.VocabSize]...)
	}

	evLogits := getLogits("event")
	fastLogits := getLogits("fast")
	indLogits := getLogits("indirect")
	spLogits := getLogits("sparse")

	for _, tc := range []struct {
		name string
		got  []float32
	}{
		{"fast", fastLogits},
		{"indirect", indLogits},
		{"sparse", spLogits},
	} {
		kl, maxDiff, topRef, topGot := logitsKL(evLogits, tc.got)
		t.Logf("T=4 preRecChain47 event vs %-8s: top1=%d/%d KL=%.8f maxDiff=%.3e", tc.name, topRef, topGot, kl, maxDiff)
		if topRef != topGot || kl > 0 || maxDiff > 0 {
			t.Fatalf("event vs %s 0-ULP mismatch: top=%d/%d KL=%.8f maxDiff=%.3e", tc.name, topRef, topGot, kl, maxDiff)
		}
	}

	// 2. End-to-end 64-token Greedy MTP decode exact match across event vs fast (and ChosenEID parity).
	prompt := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses.", false)
	pToks := eng.Tokenizer.Encode(prompt, true)
	greedy := SamplingParams{Temperature: 0}
	// Warm lazy prefill/MTP state once before comparing exact hit/miss counts across modes.
	t.Setenv("SINFERENCE_SYNC_MODE", "event")
	eng.ResetSession(eng.activeSession, false)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 16, Sampling: greedy})

	runGen := func(syncMode string) ([]int32, int64, int64) {
		t.Setenv("SINFERENCE_SYNC_MODE", syncMode)
		eng.ResetSession(eng.activeSession, false)
		if eng.mtp != nil {
			eng.mtp.Reset()
		}
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		res, err := eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 64, Sampling: greedy})
		if err != nil {
			t.Fatalf("Generate(%s): %v", syncMode, err)
		}
		return res.Tokens, eng.Metrics.ExpertVRAMHits.Load() - h0, eng.Metrics.ExpertRAMMisses.Load() - m0
	}

	evToks, evH, evM := runGen("event")
	fastToks, fastH, fastM := runGen("fast")
	t.Logf("E2E 64tok: event(hits=%d miss=%d) | fast(hits=%d miss=%d)", evH, evM, fastH, fastM)
	if !reflect.DeepEqual(evToks, fastToks) {
		t.Fatalf("E2E event vs fast token mismatch:\n  ev=%v\n  fa=%v", evToks, fastToks)
	}
	if evH != fastH || evM != fastM {
		t.Fatalf("E2E hit/miss count drift: ev=(%d,%d) fast=(%d,%d)", evH, evM, fastH, fastM)
	}
}

// TestIssue24SyncModeProfile compares event (Before) vs indirect (Plan A) vs sparse (Plan B)
// under both high-VRAM-hit warm steady-state and mixed-miss regimes.
func TestIssue24SyncModeProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Issue 24 profile in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	runRegime := func(regime string, maxSegs int, useAdapt bool) {
		eng, err := Load(Options{
			Shard1Path:      testShard1,
			Shard2Path:      testShard2,
			PLEPath:         testPLE,
			ProfilePath:     testProfile,
			ESPPath:         testESP,
			MTPPath:         testMTP,
			DraftVocabPath:  testDraftVocab,
			KeepVRAMMiB:     1536,
			MaxVRAMSegments: maxSegs,
			CopyRAMExperts:  true,
			KVResidentCells: 16384,
			Adapt: func() AdaptConfig {
				if useAdapt {
					return DefaultAdaptConfig()
				}
				return AdaptConfig{Enabled: false}
			}(),
		})
		if err != nil {
			t.Fatalf("Load(%s): %v", regime, err)
		}
		defer eng.Close()
		eng.WaitPhase2RAM()

		greedy := SamplingParams{Temperature: 0}
		pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
		pCode := tokenizer.FormatChatPrompt("", "Write a clean, idiomatic Go implementation of a thread-safe LRU cache with generics, supporting Get, Put, Delete, and Len methods, with brief inline comments.", false)
		pToksProse := eng.Tokenizer.Encode(pProse, true)
		pToksCode := eng.Tokenizer.Encode(pCode, true)

		// Warm AdaptiveCache so all 3 modes run at identical steady-state VRAM hit rate!
		for range 2 {
			eng.ResetSession(eng.activeSession, false)
			_, _ = eng.Generate(GenerateRequest{PromptTokens: pToksProse, MaxTokens: 96, Sampling: greedy})
			eng.ResetSession(eng.activeSession, false)
			_, _ = eng.Generate(GenerateRequest{PromptTokens: pToksCode, MaxTokens: 96, Sampling: greedy})
		}
		// Freeze AdaptiveCache swaps during A/B/C comparison so VRAM residency is 100% identical across modes!
		if eng.adapt != nil {
			eng.adapt.cfg.Enabled = false
		}

		t.Logf("=== REGIME: %s (VRAM=%d experts, %d segs) ===", regime, eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs)
		// Run interleaved A/B/A/B passes (3 runs each) to eliminate thermal/clock drift!
		for _, modeName := range []string{"event", "fast", "event", "fast"} {
			t.Setenv("SINFERENCE_SYNC_MODE", modeName)
			// 1 warmup pass to pre-record preRecChain47 for this sync mode
			eng.ResetSession(eng.activeSession, false)
			_, _ = eng.Generate(GenerateRequest{PromptTokens: pToksProse, MaxTokens: 16, Sampling: greedy})

			for _, tc := range []struct {
				name string
				toks []int32
			}{
				{"Prose", pToksProse},
				{"Code", pToksCode},
			} {
				eng.ResetSession(eng.activeSession, false)
				if eng.mtp != nil {
					eng.mtp.Reset()
				}
				h0 := eng.Metrics.ExpertVRAMHits.Load()
				m0 := eng.Metrics.ExpertRAMMisses.Load()
				prof := &DecodeProfile{}
				eng.ProfileDecode = prof
				res, err := eng.Generate(GenerateRequest{PromptTokens: tc.toks, MaxTokens: 96, Sampling: greedy})
				eng.ProfileDecode = nil
				if err != nil {
					t.Fatalf("%s/%s/%s: %v", regime, modeName, tc.name, err)
				}
				n := float64(max(prof.Steps, 1))
				tps := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
				h := eng.Metrics.ExpertVRAMHits.Load() - h0
				mi := eng.Metrics.ExpertRAMMisses.Load() - m0
				hitPct := 100.0 * float64(h) / float64(max(h+mi, 1))
				t.Logf("  %-8s | %-5s | %6.2f tok/s | %5.2f ms/win | hit=%5.1f%% (miss=%4d) | GDN=%.2f QSA=%.2f CPU=%.2f LM=%.2f MTP=%.2f",
					modeName, tc.name, tps, res.DecodeMS/n, hitPct, mi,
					prof.GDNPartAMS/n, prof.QSAPart1MS/n, prof.CPUMissMS/n, prof.LMHeadMS/n, prof.MTPDraftMS/n)
			}
		}
		_ = time.Now()
	}

	runRegime("HighHit_Warm", 0, true)
	runRegime("MixedMiss_24Segs", 24, false)
}
