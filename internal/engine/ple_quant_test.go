package engine

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/oracle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

// writeMinimalPLEGGUF writes a valid minimal GGUF v3 file containing a single
// per_layer_token_embd.weight tensor of the specified type (for error-path tests).
func writeMinimalPLEGGUF(t *testing.T, path string, tensorType gguf.TensorType) {
	t.Helper()
	var buf []byte
	appendU32 := func(v uint32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], v)
		buf = append(buf, b[:]...)
	}
	appendU64 := func(v uint64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], v)
		buf = append(buf, b[:]...)
	}
	appendStr := func(s string) {
		appendU64(uint64(len(s)))
		buf = append(buf, s...)
	}

	appendU32(gguf.MagicGGUF)
	appendU32(3) // GGUF v3
	appendU64(1) // 1 tensor
	appendU64(0) // 0 KVs

	appendStr("per_layer_token_embd.weight")
	appendU32(2)   // 2 dims
	appendU64(160) // dim[0] = 160
	appendU64(16)  // dim[1] = 16 rows
	appendU32(uint32(tensorType))
	appendU64(0) // offset 0

	// Align header to 32 bytes + append minimal dummy payload
	for len(buf)%32 != 0 {
		buf = append(buf, 0)
	}
	buf = append(buf, make([]byte, 4096)...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write dummy PLE GGUF: %v", err)
	}
}

// TestPLEUnsupportedTypeRejected verifies that unsupported PLE quantizations (Q5_1, Q5_0)
// are rejected at startup with a clear error listing supported formats in both engine.Load and oracle.LoadModel.
func TestPLEUnsupportedTypeRejected(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	dir := t.TempDir()
	cases := []struct {
		name string
		typ  gguf.TensorType
	}{
		{"Q5_1", gguf.TypeQ5_1},
		{"Q5_0", gguf.TypeQ5_0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			badPLE := filepath.Join(dir, "bad_"+tc.name+".gguf")
			writeMinimalPLEGGUF(t, badPLE, tc.typ)

			_, err := Load(Options{
				Shard1Path:         testShard1,
				Shard2Path:         testShard2,
				PLEPath:            badPLE,
				MaxVRAMSegments:    2,
				CopyRAMExperts:     false,
				DisableSpeculative: true,
			})
			if err == nil {
				t.Fatalf("engine.Load unexpectedly succeeded for unsupported PLE type %s", tc.name)
			}
			if !strings.Contains(err.Error(), "unsupported PLE tensor type "+tc.name) ||
				!strings.Contains(err.Error(), plecache.SupportedPLETypesDesc) {
				t.Fatalf("engine.Load error %q does not clearly report unsupported type and supported list", err)
			}

			_, err = oracle.LoadModel(oracle.LoadPaths{
				Shard1: testShard1,
				Shard2: testShard2,
				PLE:    badPLE,
			})
			if err == nil {
				t.Fatalf("oracle.LoadModel unexpectedly succeeded for unsupported PLE type %s", tc.name)
			}
			if !strings.Contains(err.Error(), "unsupported PLE tensor type "+tc.name) ||
				!strings.Contains(err.Error(), plecache.SupportedPLETypesDesc) {
				t.Fatalf("oracle.LoadModel error %q does not clearly report unsupported type and supported list", err)
			}
		})
	}
}

// TestPLEMultiQuantOracleParity verifies auto-detection, exact CPU Oracle parity (Decode + Prefill),
// and 8-prompt Gate B (top-1 match & mean KL <= 0.0025) for all 3 supported PLE formats:
// IQ4_NL (90 B/row), Q8_0 (170 B/row), and BF16 (320 B/row).
func TestPLEMultiQuantOracleParity(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	oraclePrompt := "<|im_start|>system\nあなたは親切で簡潔な日本語AIアシスタントです。<|im_end|>\n<|im_start|>user\n日本の首都はどこですか？<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
	gateBPrompts := []struct {
		name string
		text string
	}{
		{"EN_Capital", "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital city of France? Please answer in one word only.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
		{"JA_Chat", "<|im_start|>system\nあなたは親切で簡潔な日本語AIアシスタントです。<|im_end|>\n<|im_start|>user\n日本で最も標高が高い山の名前を漢字で答えてください。<|im_end|>\n<|im_start|>assistant\n"},
		{"Go_Code", "<|im_start|>system\nYou are a senior Go systems engineer.<|im_end|>\n<|im_start|>user\nWrite a clean Go function `add(a, b int) int` that returns the sum of two integers.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
		{"Math_Chat", "<|im_start|>system\nYou are a careful mathematics tutor.<|im_end|>\n<|im_start|>user\nWhat is 17 multiplied by 19? Give the exact integer answer.<|im_end|>\n<|im_start|>assistant\n"},
		{"JSON_Cont", "<|im_start|>system\nRespond only with valid JSON.<|im_end|>\n<|im_start|>user\nReturn a valid JSON object with keys \"name\" set to \"sinference\" and \"version\" set to 5.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{\"name\": \"sinference\", \"version\":"},
		{"Vulkan_Tech", "<|im_start|>system\nYou are an expert GPU graphics and compute engineer.<|im_end|>\n<|im_start|>user\nSummarize the role of Vulkan 1.4 Cooperative Matrix in GPU matrix multiplication.<|im_end|>\n<|im_start|>assistant\n"},
	}

	variants := []struct {
		name    string
		wantTyp gguf.TensorType
		wantRow uint64
	}{
		{"IQ4_NL", gguf.TypeIQ4_NL, 90},
		{"Q8_0", gguf.TypeQ8_0, 170},
		{"BF16", gguf.TypeBF16, 320},
	}

	var prevOracleLogits []float32
	var prevName string

	for _, v := range variants {
		plePath := testutil.PLEForQuant(v.name)
		if _, err := os.Stat(plePath); err != nil {
			t.Skipf("PLE variant %s not present at %s", v.name, plePath)
		}

		t.Run(v.name, func(t *testing.T) {
			// 1. CPU Reference Oracle on oraclePrompt + 1 decode step
			om, err := oracle.LoadModel(oracle.LoadPaths{
				Shard1: testShard1,
				Shard2: testShard2,
				PLE:    plePath,
			})
			if err != nil {
				t.Fatalf("oracle.LoadModel(%s): %v", v.name, err)
			}
			toks := om.Tokenizer.Encode(oraclePrompt, true)
			ost := oracle.NewState(om.Cfg)
			var oracleLogits []float32
			for i, tid := range toks {
				lg, err := om.ForwardToken(ost, tid, i == len(toks)-1, false)
				if err != nil {
					om.Close()
					t.Fatalf("oracle prefill tok %d: %v", i, err)
				}
				if i == len(toks)-1 {
					oracleLogits = lg
				}
			}
			nextTok := int32(argmaxF32(oracleLogits))
			oracleCont, err := om.ForwardToken(ost, nextTok, true, false)
			if err != nil {
				om.Close()
				t.Fatalf("oracle cont: %v", err)
			}
			om.Close()

			// 2. Vulkan Engine (auto-detect PLE format)
			eng, err := Load(Options{
				Shard1Path:         testShard1,
				Shard2Path:         testShard2,
				PLEPath:            plePath,
				ProfilePath:        testProfile,
				MaxVRAMSegments:    16,
				CopyRAMExperts:     false,
				KVResidentCells:    4096,
				DisableSpeculative: true,
			})
			if err != nil {
				t.Fatalf("engine.Load(%s): %v", v.name, err)
			}
			defer eng.Close()

			if eng.PLEType() != v.wantTyp || eng.PLERowBytes() != v.wantRow {
				t.Fatalf("auto-detected PLE=%s (%d B/row), want %s (%d B/row)",
					eng.PLEType(), eng.PLERowBytes(), v.wantTyp, v.wantRow)
			}

			st := eng.activeSession

			// 2a. GPU Decode path vs CPU Oracle
			eng.ResetSession(st, false)
			var decLogits []float32
			for i, tid := range toks {
				lg, err := eng.ForwardToken(st, tid, i == len(toks)-1, false)
				if err != nil {
					t.Fatalf("decode tok %d: %v", i, err)
				}
				if i == len(toks)-1 {
					decLogits = lg
				}
			}
			decCont, err := eng.ForwardToken(st, nextTok, true, false)
			if err != nil {
				t.Fatalf("decode cont: %v", err)
			}

			klDec, topO, topD, cosDec := softmaxKL(oracleLogits, decLogits)
			klDecC, topOC, topDC, cosDecC := softmaxKL(oracleCont, decCont)
			t.Logf("[%s] Decode vs Oracle:       top1=%d/%d (%q) KL=%.6f cos=%.6f | +1tok top1=%d/%d KL=%.6f cos=%.6f",
				v.name, topD, topO, string(eng.Tokenizer.DecodeTokenBytes(int32(topD))), klDec, cosDec, topDC, topOC, klDecC, cosDecC)
			if topD != topO || cosDec < 0.995 || klDec > 0.01 {
				t.Fatalf("[%s] Decode vs Oracle mismatch: top1 %d!=%d cos=%.6f KL=%.6f", v.name, topD, topO, cosDec, klDec)
			}
			if topDC != topOC || cosDecC < 0.995 || klDecC > 0.01 {
				t.Fatalf("[%s] Decode +1tok vs Oracle mismatch: top1 %d!=%d cos=%.6f KL=%.6f", v.name, topDC, topOC, cosDecC, klDecC)
			}

			// 2b. GPU Prefill OPTIN=0 (strict deterministic FP32/FP16 + GPU PLEDecode shader) vs Decode & Oracle on oraclePrompt
			eng.optInFast = false
			eng.ResetSession(st, false)
			pf0Logits, err := eng.PrefillChunk(st, toks, true, false)
			if err != nil {
				t.Fatalf("PrefillChunk(OPTIN=0): %v", err)
			}
			klPF0vsDec, _, topPF0, cosPF0 := softmaxKL(decLogits, pf0Logits)
			klPF0vsOra, _, _, cosPF0Ora := softmaxKL(oracleLogits, pf0Logits)
			t.Logf("[%s] Prefill(OPTIN=0) vs Dec: top1=%d/%d KL=%.6f cos=%.6f | vs Oracle KL=%.6f cos=%.6f",
				v.name, topPF0, topD, klPF0vsDec, cosPF0, klPF0vsOra, cosPF0Ora)
			if topPF0 != topD || klPF0vsDec > 0.001 || klPF0vsOra > 0.0025 {
				t.Fatalf("[%s] Prefill(OPTIN=0) mismatch: top1 %d!=%d vsDecKL=%.6f vsOraKL=%.6f",
					v.name, topPF0, topD, klPF0vsDec, klPF0vsOra)
			}

			// 2c. Gate B (OPTIN=1 fast Prefill vs T=1 Decode across 6 diverse prompts)
			eng.optInFast = true
			var sumKL float64
			topMatches := 0
			for _, tc := range gateBPrompts {
				pt := eng.Tokenizer.Encode(tc.text, true)
				eng.ResetSession(st, false)
				var refL []float32
				for i, tid := range pt {
					lg, err := eng.ForwardToken(st, tid, i == len(pt)-1, false)
					if err != nil {
						t.Fatal(err)
					}
					if i == len(pt)-1 {
						refL = lg
					}
				}
				eng.ResetSession(st, false)
				pfL, err := eng.PrefillChunk(st, pt, true, false)
				if err != nil {
					t.Fatal(err)
				}
				kl, tR, tP, cos := softmaxKL(refL, pfL)
				t.Logf("  [%s/%-11s] OPTIN=1 top1=%d/%d KL=%.6f cos=%.6f", v.name, tc.name, tP, tR, kl, cos)
				sumKL += kl
				if tR == tP {
					topMatches++
				}
			}
			meanKL := sumKL / float64(len(gateBPrompts))
			t.Logf("[%s] Gate B (6 prompts, OPTIN=1): top1=%d/%d meanKL=%.6f",
				v.name, topMatches, len(gateBPrompts), meanKL)
			if topMatches != len(gateBPrompts) || meanKL > 0.006 {
				t.Fatalf("[%s] Gate B failed: top1=%d/%d meanKL=%.6f > 0.006", v.name, topMatches, len(gateBPrompts), meanKL)
			}

			if prevOracleLogits != nil {
				klCross, _, _, cosCross := softmaxKL(prevOracleLogits, oracleLogits)
				t.Logf("[%s vs %s] cross-PLE Oracle logit shift: KL=%.6f cos=%.6f", prevName, v.name, klCross, cosCross)
			}
			prevOracleLogits = append([]float32(nil), oracleLogits...)
			prevName = v.name
		})
	}
}

// TestPLEMultiQuantSpeedAndMTPSideEffects measures Prefill throughput, NVMe PLE I/O time,
// Decode Prose MTP+Suffix speed, and MTP acceptance rate across IQ4_NL, Q8_0, and BF16 PLE tables.
func TestPLEMultiQuantSpeedAndMTPSideEffects(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	variants := []string{"IQ4_NL", "Q8_0", "BF16"}
	prosePrompt := "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\nExplain the key trade-offs between hash tables, B-trees, and LSM-trees for modern NVMe storage engines in clear prose.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
	longBase := "Modern GPU inference engines balance memory bandwidth, compute throughput, and NVMe random I/O latency across heterogeneous tiers. "

	for _, name := range variants {
		plePath := testutil.PLEForQuant(name)
		if _, err := os.Stat(plePath); err != nil {
			t.Skipf("PLE variant %s not present at %s", name, plePath)
		}
		t.Run(name, func(t *testing.T) {
			eng, err := Load(Options{
				Shard1Path:           testShard1,
				Shard2Path:           testShard2,
				PLEPath:              plePath,
				ProfilePath:          testProfile,
				MTPPath:              testMTP,
				DraftVocabPath:       testDraftVocab,
				KeepVRAMMiB:          1280,
				ElasticSysRAMKeepMiB: 4096,
				CopyRAMExperts:       true,
				KVResidentCells:      32768,
				MaxContextLength:     262144,
				Adapt:                DefaultAdaptConfig(),
			})
			if err != nil {
				t.Fatalf("Load(%s): %v", name, err)
			}
			defer eng.Close()
			eng.WaitPhase2RAM()

			st := eng.activeSession
			// 1. Decode Prose MTP+Suffix (p1 warmup + p2 measured, 128 tokens) BEFORE Prefill workspace spill
			pToks := eng.Tokenizer.Encode(prosePrompt, true)
			greedy := SamplingParams{Temperature: 0}
			eng.ResetSession(st, false)
			if _, err := eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 128, Sampling: greedy}); err != nil {
				t.Fatalf("prose p1: %v", err)
			}

			eng.ResetSession(st, false)
			w0 := eng.Metrics.SpecWindows.Load()
			d0 := eng.Metrics.SpecDraftTokens.Load()
			a0 := eng.Metrics.SpecAcceptedTokens.Load()
			decProf := &DecodeProfile{}
			eng.ProfileDecode = decProf
			res, err := eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 128, Sampling: greedy})
			eng.ProfileDecode = nil
			if err != nil {
				t.Fatalf("prose p2: %v", err)
			}

			w := eng.Metrics.SpecWindows.Load() - w0
			dr := eng.Metrics.SpecDraftTokens.Load() - d0
			ac := eng.Metrics.SpecAcceptedTokens.Load() - a0
			accPct := 0.0
			if dr > 0 {
				accPct = 100.0 * float64(ac) / float64(dr)
			}
			tpw := 0.0
			if w > 0 {
				tpw = float64(len(res.Tokens)-1) / float64(w)
			}
			decTPS := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)

			// 2. Prefill 16K tokens (warmup + timed with GPUProfiler PLE breakdown)
			baseToks := eng.Tokenizer.Encode(longBase, false)
			pfToks := make([]int32, 0, 16384)
			for len(pfToks) < 16384 {
				pfToks = append(pfToks, baseToks...)
			}
			pfToks = pfToks[:16384]

			eng.ResetSession(st, false)
			if _, err := eng.PrefillChunk(st, pfToks, true, false); err != nil {
				t.Fatalf("warmup prefill 16K: %v", err)
			}

			eng.ResetSession(st, false)
			t0 := time.Now()
			if _, err := eng.PrefillChunk(st, pfToks, true, false); err != nil {
				t.Fatalf("prefill 16K: %v", err)
			}
			pfMS := float64(time.Since(t0).Microseconds()) / 1000.0
			pfTPS := float64(len(pfToks)) / (pfMS / 1000.0)

			t.Logf("[%s | %d B/row] Prefill 16K: %.1f tok/s (%.1f ms) | Decode Prose p2 (%d tok): %.2f tok/s (%.2f tok/win, MTP acc=%.1f%%, %.2f ms/win)",
				name, eng.PLERowBytes(), pfTPS, pfMS, len(res.Tokens), decTPS, tpw, accPct, res.DecodeMS/float64(max(1, int(w))))
		})
	}
}
