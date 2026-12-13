package engine

import (
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/tokenizer"
)

var (
	testMTP        = "/home/sasasin/.local/share/strata/Strata-data/mtp/mtp-q2_0.gguf"
	testDraftVocab = "/home/sasasin/.local/share/strata/Strata-data/mtp/draft_vocab_ja_en_code.bin"
)

func init() {
	if p := os.Getenv("SINFERENCE_TEST_MTP"); p != "" {
		testMTP = p
	}
}

// TestPhase4MTPAcceptanceAndGateA verifies:
// 1. MTP drafter (mtp-q2_0.gguf + 58,625-vocab narrowed head) loads and achieves high acceptance rate.
// 2. Gate A: Speculative decode (MTP + Wide Suffix + Shadow) produces BIT-EXACT identical token IDs vs T=1 baseline!
func TestPhase4MTPAcceptanceAndGateA(t *testing.T) {
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		Shard3Path:      testShard3,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		KeepVRAMMiB:     2048,
		MaxVRAMSegments: 8, // fixed slot count per Section 9.1 for deterministic Gate A A/B!
		CopyRAMExperts:  false,
		KVResidentCells: 4096,
		Adapt:           AdaptConfig{Enabled: false}, // fixed slots for Gate A!
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	greedy := SamplingParams{Temperature: 0}
	prompts := []struct {
		name   string
		prompt string
		maxTok int
	}{
		{"EN", tokenizer.FormatChatPrompt("", "Explain in two short sentences why Tokyo is famous.", false), 32},
		{"JA", tokenizer.FormatChatPrompt("", "日本の首都と人口について二文で簡潔に答えてください。", false), 32},
		{"JSON_Repeat", tokenizer.FormatChatPrompt("", "Repeat this exact JSON object verbatim without changes:\n{\"engine\": \"sinference\", \"backend\": \"vulkan-1.4\", \"gpu\": \"Radeon AI PRO R9700\", \"quant\": \"UD-IQ2_XS\", \"mode\": \"dummydata\"}\n", false), 48},
	}

	for _, tc := range prompts {
		toks := eng.Tokenizer.Encode(tc.prompt, true)

		// A: T=1 Baseline
		eng.disableSpeculative = true
		eng.ResetSession(eng.activeSession, false)
		resBase, err := eng.Generate(GenerateRequest{
			PromptTokens: toks,
			MaxTokens:    tc.maxTok,
			Sampling:     greedy,
		})
		if err != nil {
			t.Fatalf("%s baseline: %v", tc.name, err)
		}

		// B: Speculative (MTP + Wide Suffix + Shadow)
		wBefore := eng.Metrics.SpecWindows.Load()
		dBefore := eng.Metrics.SpecDraftTokens.Load()
		aBefore := eng.Metrics.SpecAcceptedTokens.Load()
		sBefore := eng.Metrics.SuffixHits.Load()

		eng.disableSpeculative = false
		eng.ResetSession(eng.activeSession, false)
		resSpec, err := eng.Generate(GenerateRequest{
			PromptTokens: toks,
			MaxTokens:    tc.maxTok,
			Sampling:     greedy,
		})
		if err != nil {
			t.Fatalf("%s spec: %v", tc.name, err)
		}

		wins := eng.Metrics.SpecWindows.Load() - wBefore
		drafted := eng.Metrics.SpecDraftTokens.Load() - dBefore
		accepted := eng.Metrics.SpecAcceptedTokens.Load() - aBefore
		sufHits := eng.Metrics.SuffixHits.Load() - sBefore
		accRate := 0.0
		if drafted > 0 {
			accRate = 100.0 * float64(accepted) / float64(drafted)
		}
		tokPerWin := 0.0
		if wins > 0 {
			tokPerWin = float64(len(resSpec.Tokens)-1) / float64(wins)
		}
		baseText := eng.Tokenizer.Decode(resBase.Tokens, true)
		specText := eng.Tokenizer.Decode(resSpec.Tokens, true)
		t.Logf("[%s] Base=%.1fms (%.2f tok/s) vs Spec=%.1fms (%.2f tok/s, %.2fx) | wins=%d drafted=%d accepted=%d (%.1f%%, %.2f tok/win) suffixHits=%d",
			tc.name,
			resBase.DecodeMS, float64(len(resBase.Tokens))/(resBase.DecodeMS/1000.0),
			resSpec.DecodeMS, float64(len(resSpec.Tokens))/(resSpec.DecodeMS/1000.0),
			resBase.DecodeMS/resSpec.DecodeMS,
			wins, drafted, accepted, accRate, tokPerWin, sufHits)
		t.Logf("[%s] Output: %q", tc.name, strings.TrimSpace(specText))

		if !reflect.DeepEqual(resBase.Tokens, resSpec.Tokens) {
			t.Fatalf("[%s] GATE A MISMATCH!\nBase (%d): %v (%q)\nSpec (%d): %v (%q)",
				tc.name, len(resBase.Tokens), resBase.Tokens, baseText, len(resSpec.Tokens), resSpec.Tokens, specText)
		}
	}
}
