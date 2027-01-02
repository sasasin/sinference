package engine

import (
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

var (
	testShard1  = testutil.Shard1()
	testShard2  = testutil.Shard2()
	testPLE     = testutil.PLE()
	testProfile = testutil.Profile()
	testESP     = testutil.ESP()
)

func TestVulkan3TierEngineE2E(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	// Cap to 8 segments (4 GiB) in unit test for fast ~1.5s load while still exercising VRAM hits + AVX2 CPU misses!
	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		KeepVRAMMiB:     2048,
		MaxVRAMSegments: 8,
		CopyRAMExperts:  false, // fast dev test; server uses full complement RAM pool
		KVResidentCells: 4096,
	})
	if err != nil {
		t.Fatalf("engine.Load: %v", err)
	}
	defer eng.Close()

	t.Logf("Engine loaded in %.2fs: VRAM=%d experts (%d x 512MiB segs), RAM=%d experts",
		eng.Metrics.LoadDurationSec, eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount)

	greedy := SamplingParams{Temperature: 0}

	// 1. English test (must match Phase 1 Oracle!)
	pEN := tokenizer.FormatChatPrompt("", "What is the capital of Japan? Answer in one short sentence.", false)
	resEN, err := eng.Generate(GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(pEN, true),
		MaxTokens:    24,
		Sampling:     greedy,
	})
	if err != nil {
		t.Fatalf("Generate EN: %v", err)
	}
	outEN := eng.Tokenizer.Decode(resEN.Tokens, true)
	t.Logf("EN (%d tok, prefill=%.1fms, decode=%.1fms -> %.2f tok/s): %q",
		len(resEN.Tokens), resEN.PrefillMS, resEN.DecodeMS,
		float64(len(resEN.Tokens))/(resEN.DecodeMS/1000.0), outEN)
	if !strings.Contains(outEN, "Tokyo") {
		t.Fatalf("expected 'Tokyo' in EN output, got %q", outEN)
	}

	// 2. Japanese test (must match Phase 1 Oracle!)
	pJA := tokenizer.FormatChatPrompt("", "日本の首都はどこですか？一文で簡潔に答えてください。", false)
	resJA, err := eng.Generate(GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(pJA, true),
		MaxTokens:    24,
		Sampling:     greedy,
	})
	if err != nil {
		t.Fatalf("Generate JA: %v", err)
	}
	outJA := eng.Tokenizer.Decode(resJA.Tokens, true)
	t.Logf("JA (%d tok, prefill=%.1fms, decode=%.1fms -> %.2f tok/s): %q",
		len(resJA.Tokens), resJA.PrefillMS, resJA.DecodeMS,
		float64(len(resJA.Tokens))/(resJA.DecodeMS/1000.0), outJA)
	if !strings.Contains(outJA, "東京") {
		t.Fatalf("expected '東京' in JA output, got %q", outJA)
	}

	// 3. ESP test
	pESP := tokenizer.FormatChatPrompt("", "2+3=", false)
	resESP, err := eng.Generate(GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(pESP, true),
		MaxTokens:    16,
		Sampling:     greedy,
		ESPOn:        true,
	})
	if err != nil {
		t.Fatalf("Generate ESP: %v", err)
	}
	outESP := eng.Tokenizer.Decode(resESP.Tokens, true)
	t.Logf("ESP (%d tok, decode=%.1fms -> %.2f tok/s): %q",
		len(resESP.Tokens), resESP.DecodeMS,
		float64(len(resESP.Tokens))/(resESP.DecodeMS/1000.0), outESP)
	if !strings.Contains(outESP, "5") {
		t.Fatalf("expected '5' in ESP output, got %q", outESP)
	}

	hits := eng.Metrics.ExpertVRAMHits.Load()
	misses := eng.Metrics.ExpertRAMMisses.Load()
	t.Logf("3-Tier MoE stats (with 8 segs / 4 GiB cap): VRAM hits=%d (%.1f%%), CPU AVX2 misses=%d",
		hits, 100.0*float64(hits)/float64(hits+misses), misses)
}
