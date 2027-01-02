package engine

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// TestMTPQuantComparison benchmarks multiple MTP expert quantization formats (Q2_0, Mixed, IQ4_NL, Q8_0)
// on 4 diverse 128-token prompts (EN tech prose, JA prose, Go code, EN essay = 512 tokens total)
// measuring real full-VRAM segment allocation, acceptance rate, tok/win, MTP ms/win, and net tok/s.
// Guarded by SINFERENCE_MTP_BENCH_DIR (directory containing mtp-*.gguf files).
func TestMTPQuantComparison(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	dir := os.Getenv("SINFERENCE_MTP_BENCH_DIR")
	if dir == "" {
		t.Skip("set SINFERENCE_MTP_BENCH_DIR to run multi-format MTP benchmark")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	candidates := []struct {
		name string
		file string
	}{
		{"Q2_0", "mtp-q2_0.gguf"},
		{"Q2_0+IQ4_NL", "mtp-q2gu-iq4dn.gguf"},
		{"IQ4_NL", "mtp-iq4_nl.gguf"},
		{"Q8_0", "mtp-q8_0.gguf"},
	}

	prompts := []struct {
		name   string
		prompt string
		maxTok int
	}{
		{"EN_Tech", tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false), 128},
		{"JA_Prose", tokenizer.FormatChatPrompt("", "大規模言語モデルの推論高速化において、投機的デコーディングとKVキャッシュ量子化がそれぞれどのような仕組みで効果を発揮し、どのようなトレードオフがあるか、日本語で分かりやすく説明してください。", false), 128},
		{"Go_Code", tokenizer.FormatChatPrompt("", "Write a clean, idiomatic Go implementation of a thread-safe LRU cache with generics, supporting Get, Put, Delete, and Len methods, with brief inline comments.", false), 128},
		{"EN_Essay", tokenizer.FormatChatPrompt("", "Explain the historical evolution of modern relational database storage engines from B-trees to LSM-trees, focusing on write amplification, read amplification, and compaction strategies.", false), 128},
	}

	greedy := SamplingParams{Temperature: 0}

	for _, cand := range candidates {
		mtpPath := filepath.Join(dir, cand.file)
		if _, err := os.Stat(mtpPath); err != nil {
			t.Logf("skip %s (%s not found)", cand.name, mtpPath)
			continue
		}

		eng, err := Load(Options{
			Shard1Path:      testShard1,
			Shard2Path:      testShard2,
			PLEPath:         testPLE,
			ProfilePath:     testProfile,
			ESPPath:         testESP,
			MTPPath:         mtpPath,
			DraftVocabPath:  testDraftVocab,
			KeepVRAMMiB:     1536,
			MaxVRAMSegments: 0,
			CopyRAMExperts:  true,
			KVResidentCells: 16384,
			Adapt:           DefaultAdaptConfig(),
		})
		if err != nil {
			t.Fatalf("Load(%s): %v", cand.name, err)
		}
		eng.WaitPhase2RAM()

		// Warmup
		warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
		_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy})

		var totToks int
		var totMS float64
		var totWins, totDrafted, totAccepted, totSufHits int64
		var totHits, totMisses int64
		var totMTPMS float64
		var totSteps int

		t.Logf("=== %-12s | VRAM=%d experts (%d segs) ===", cand.name, eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs)
		for _, tc := range prompts {
			toks := eng.Tokenizer.Encode(tc.prompt, true)
			// Run 2 passes: pass 1 warms AdaptiveCache for this domain, pass 2 measures steady-state warm speed & acceptance.
			for pass := 1; pass <= 2; pass++ {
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
					PromptTokens: toks,
					MaxTokens:    tc.maxTok,
					Sampling:     greedy,
				})
				eng.ProfileDecode = nil
				if err != nil {
					eng.Close()
					t.Fatalf("%s %s p%d: %v", cand.name, tc.name, pass, err)
				}
				if pass == 2 {
					nTok := len(res.Tokens)
					w := eng.Metrics.SpecWindows.Load() - w0
					d := eng.Metrics.SpecDraftTokens.Load() - d0
					a := eng.Metrics.SpecAcceptedTokens.Load() - a0
					s := eng.Metrics.SuffixHits.Load() - s0
					h := eng.Metrics.ExpertVRAMHits.Load() - h0
					mi := eng.Metrics.ExpertRAMMisses.Load() - m0
					tps := float64(nTok) / (res.DecodeMS / 1000.0)
					tpw := float64(nTok-1) / float64(w)
					acc := 0.0
					if d > 0 {
						acc = 100.0 * float64(a) / float64(d)
					}
					hitPct := 100.0 * float64(h) / float64(h+mi)
					mtpWin := prof.MTPDraftMS / float64(max(prof.Steps, 1))
					t.Logf("  %-10s | %3d tok in %6.1f ms -> %6.2f tok/s | acc=%5.1f%% (%3d/%3d) | %.2f tok/win | hit=%5.1f%% | MTP=%.2fms | suf=%d",
						tc.name, nTok, res.DecodeMS, tps, acc, a, d, tpw, hitPct, mtpWin, s)

					totToks += nTok
					totMS += res.DecodeMS
					totWins += w
					totDrafted += d
					totAccepted += a
					totSufHits += s
					totHits += h
					totMisses += mi
					totMTPMS += prof.MTPDraftMS
					totSteps += prof.Steps
				}
			}
		}

		aggTPS := float64(totToks) / (totMS / 1000.0)
		aggAcc := 100.0 * float64(totAccepted) / float64(totDrafted)
		aggTPW := float64(totToks-len(prompts)) / float64(totWins)
		aggHit := 100.0 * float64(totHits) / float64(totHits+totMisses)
		aggMTP := totMTPMS / float64(max(totSteps, 1))
		t.Logf("  %-10s | %3d tok in %6.1f ms -> %6.2f tok/s | acc=%5.1f%% (%3d/%3d) | %.2f tok/win | hit=%5.1f%% | MTP=%.2fms | suf=%d",
			"TOTAL(4p)", totToks, totMS, aggTPS, aggAcc, totAccepted, totDrafted, aggTPW, aggHit, aggMTP, totSufHits)
		eng.Close()
	}
}
