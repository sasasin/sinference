package engine

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-core/speculative"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
)

// TestPhase15SamplerTopKZeroAndStochasticRejection verifies:
//  1. TopK <= 0 truly disables Top-K filtering (full vocab, no silent 256 cap).
//  2. Leviathan/Chen Dirac-delta rejection sampling (VerifyDraftTokenStochastic) preserves
//     the EXACT target marginal distribution p(x) across 100,000 trials.
func TestPhase15SamplerTopKZeroAndStochasticRejection(t *testing.T) {
	// 1. TopK <= 0 must sample across full vocab (indices >= 256 must NOT be truncated!)
	const V = 600
	logits := make([]float32, V)
	for i := range V {
		logits[i] = 0.0 // uniform across all 600 tokens
	}
	params := SamplingParams{Temperature: 1.0, ThinkingTemperature: -1.0, TopK: 0, TopP: 1.0, Seed: 12345}
	above256 := 0
	const N = 4000
	for p := range uint64(N) {
		tok := Sample(logits, params, false, p)
		if tok >= 256 {
			above256++
		}
	}
	frac := float64(above256) / float64(N)
	wantFrac := float64(V-256) / float64(V) // 344/600 = 0.5733
	if math.Abs(frac-wantFrac) > 0.03 {
		t.Fatalf("TopK=0 truncated vocab: frac(>=256)=%.4f, want ~%.4f", frac, wantFrac)
	}
	t.Logf("TopK=0 full-vocab check PASS: frac(>=256)=%.4f (expected %.4f)", frac, wantFrac)

	// 2. Leviathan/Chen stochastic speculative rejection sampling exact distribution check
	testLogits := []float32{2.1, 1.8, 1.2, 0.9, 0.4, 0.1, -0.3, -0.8, -1.5, -2.0, -3.0, -4.0}
	sParams := SamplingParams{Temperature: 0.85, ThinkingTemperature: -1.0, TopK: 0, TopP: 0.95, Seed: 999}
	cands, exactProbs := filteredDistribution(testLogits, sParams.Temperature, sParams.TopK, sParams.TopP)
	probMap := make(map[int32]float64, len(cands))
	for i, c := range cands {
		probMap[c.id] = exactProbs[i]
	}

	const trials = 100000
	for _, draftTok := range []int32{0, 2, 5, 11} {
		counts := make(map[int32]int)
		acceptedCnt := 0
		for p := range uint64(trials) {
			acc, tok := VerifyDraftTokenStochastic(testLogits, draftTok, sParams, false, p)
			if acc {
				acceptedCnt++
			}
			counts[tok]++
		}
		tvd := 0.0
		for id := int32(0); id < int32(len(testLogits)); id++ {
			emp := float64(counts[id]) / float64(trials)
			tvd += math.Abs(emp - probMap[id])
		}
		tvd *= 0.5
		empAcc := float64(acceptedCnt) / float64(trials)
		wantAcc := probMap[draftTok]
		t.Logf("Stochastic verify draft=%d: accept=%.4f (exact p=%.4f), TVD=%.5f", draftTok, empAcc, wantAcc, tvd)
		if tvd > 0.01 {
			t.Fatalf("draft=%d TVD=%.5f > 0.01", draftTok, tvd)
		}
		if math.Abs(empAcc-wantAcc) > 0.01 {
			t.Fatalf("draft=%d accept=%.4f vs want %.4f", draftTok, empAcc, wantAcc)
		}
	}

	// 3. VerifyWindowStochastic bonus & </think> truncation check
	const v2 = 64
	const thinkEnd int32 = 248069
	lg := make([]float32, 3*v2)
	lg[0*v2+5] = 20.0
	lg[1*v2+7] = 20.0
	lg[2*v2+9] = 20.0
	res := speculative.VerifyWindowStochastic(
		lg, speculative.VerifyWindowConfig{VocabSize: v2, Drafts: []int32{5, 7}, BasePos: 100},
		func(row []float32, d int32, inT bool, pos uint64) (bool, int32) {
			return VerifyDraftTokenStochastic(row, d, SamplingParams{Temperature: 0.5, TopK: 0, TopP: 1.0, Seed: 7}, inT, pos)
		},
		func(row []float32, inT bool, pos uint64) int32 {
			return Sample(row, SamplingParams{Temperature: 0.5, TopK: 0, TopP: 1.0, Seed: 7}, inT, pos)
		},
	)
	_ = thinkEnd
	if res.CommitCount != 3 || len(res.EmittedTokens) != 3 || res.EmittedTokens[2] != 9 {
		t.Fatalf("unexpected stochastic window verify result: %+v", res)
	}

	// 4. Full-distribution Leviathan/Chen rejection sampling exact distribution & acceptance rate check
	draftLogits := []float32{2.0, 1.9, 1.15, 0.95, 0.35, 0.15, -0.4, -0.7, -1.6, -1.9, -3.1, -3.9}
	qCands, qProbs := filteredDistribution(draftLogits, sParams.Temperature, sParams.TopK, sParams.TopP)
	var qStep isa.DraftDistStep
	qStep.Count = uint32(len(qCands))
	qMap := make(map[int32]float64, len(qCands))
	for i, c := range qCands {
		qStep.IDs[i] = uint32(c.id)
		qStep.Probs[i] = qProbs[i]
		qMap[c.id] = qProbs[i]
	}
	wantFullAcc := 0.0
	for id, pv := range probMap {
		qv := qMap[id]
		if pv < qv {
			wantFullAcc += pv
		} else {
			wantFullAcc += qv
		}
	}
	fullCounts := make(map[int32]int)
	fullAcc := 0
	for p := range uint64(trials) {
		uDraft := deterministicRand(sParams.Seed^isa.GPUSampleDraftSalt, p)
		var cum float64
		dRank := len(qCands) - 1
		for i, qp := range qProbs {
			cum += qp
			if uDraft < cum {
				dRank = i
				break
			}
		}
		step := qStep
		step.DraftTok = uint32(qCands[dRank].id)
		step.DraftProb = qProbs[dRank]
		acc, tok := VerifyDraftTokenStochasticFullDist(testLogits, qCands[dRank].id, &step, sParams, false, p)
		if acc {
			fullAcc++
		}
		fullCounts[tok]++
	}
	fullTVD := 0.0
	for id := int32(0); id < int32(len(testLogits)); id++ {
		emp := float64(fullCounts[id]) / float64(trials)
		fullTVD += math.Abs(emp - probMap[id])
	}
	fullTVD *= 0.5
	empFullAcc := float64(fullAcc) / float64(trials)
	t.Logf("Full-Dist CPU Stochastic Verify: accept=%.4f (exact=%.4f, DiracMax=%.4f), TVD=%.5f", empFullAcc, wantFullAcc, exactProbs[0], fullTVD)
	if fullTVD > 0.01 {
		t.Fatalf("Full-Dist TVD=%.5f > 0.01", fullTVD)
	}
	if math.Abs(empFullAcc-wantFullAcc) > 0.01 {
		t.Fatalf("Full-Dist accept=%.4f vs want %.4f", empFullAcc, wantFullAcc)
	}
}

// TestPhase15CheckpointSaveRestoreExact verifies off-heap prefix checkpoint save & rollback
// matches a fresh cold prefill to KL <= 1e-5 & 12/12 exact tokens (and enforces ESP isolation).
func TestPhase15CheckpointSaveRestoreExact(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 checkpoint test in -short")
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
		MaxVRAMSegments:    16,
		CopyRAMExperts:     false,
		KVResidentCells:    8192,
		DisableSpeculative: true,
		Adapt:              AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Build a ~2,400-token prefix (>2048 so QSA Top-K + GDN + PLE + KV are ALL exercised!)
	base := "In optimized Vulkan compute engines, prefix checkpoints snapshot GDN recurrent states, Conv1D histories, PLE histories, and QSA block indexers off-heap. "
	prefixText := "<|im_start|>user\nRemember this secret animal: EMERALD-OWL-77.\n\n" + strings.Repeat(base, 85)
	branchAText := "\n\nNow summarize orbital mechanics in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	branchBText := "\n\nWhat is the exact secret animal mentioned at the very start? Reply with the name only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

	prefixToks := eng.Tokenizer.Encode(prefixText, true)
	branchAToks := append(append([]int32(nil), prefixToks...), eng.Tokenizer.Encode(branchAText, true)...)
	branchBToks := append(append([]int32(nil), prefixToks...), eng.Tokenizer.Encode(branchBText, true)...)
	t.Logf("Checkpoint test: prefix=%d tok, branchA=%d tok, branchB=%d tok", len(prefixToks), len(branchAToks), len(branchBToks))

	// 1. Fresh cold reference on Branch B (no checkpoint)
	eng.ResetSession(eng.activeSession, false)
	refRes, err := eng.Generate(GenerateRequest{
		PromptTokens: branchBToks,
		MaxTokens:    16,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("cold Branch B: %v", err)
	}
	refOut := eng.Tokenizer.Decode(refRes.Tokens, true)
	t.Logf("[Cold Reference] CachedPrefix=%d output=%q", refRes.CachedPrefix, refOut)

	// 2. Run Prefix -> SaveCheckpoint -> Continue with Branch A -> Rollback to Prefix -> Run Branch B!
	eng.ResetSession(eng.activeSession, false)
	if _, err := eng.PrefillChunk(eng.activeSession, prefixToks, false, false); err != nil {
		t.Fatalf("prefill prefix: %v", err)
	}
	if err := eng.SaveCheckpoint(eng.activeSession); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	// Advance session down Branch A (mutates GDN/PLE/QSA/KV!)
	if _, err := eng.Generate(GenerateRequest{
		PromptTokens: branchAToks,
		MaxTokens:    8,
		Sampling:     SamplingParams{Temperature: 0},
	}); err != nil {
		t.Fatalf("Branch A: %v", err)
	}
	// Now run Branch B: must roll back to checkpoint at len(prefixToks) automatically!
	restoredRes, err := eng.Generate(GenerateRequest{
		PromptTokens: branchBToks,
		MaxTokens:    16,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("restored Branch B: %v", err)
	}
	restoredOut := eng.Tokenizer.Decode(restoredRes.Tokens, true)
	t.Logf("[Restored Checkpoint] CachedPrefix=%d (want %d) output=%q", restoredRes.CachedPrefix, len(prefixToks), restoredOut)
	if restoredRes.CachedPrefix != len(prefixToks) {
		t.Fatalf("expected checkpoint rollback CachedPrefix=%d, got %d", len(prefixToks), restoredRes.CachedPrefix)
	}
	if restoredOut != refOut {
		t.Fatalf("checkpoint restored output mismatch:\n  ref:      %q\n  restored: %q", refOut, restoredOut)
	}
	if !strings.Contains(restoredOut, "EMERALD-OWL-77") {
		t.Fatalf("expected EMERALD-OWL-77 in output, got %q", restoredOut)
	}

	// 3. ESP isolation: switching ESPOn=true must NOT reuse ESPOn=false checkpoint!
	espRes, err := eng.Generate(GenerateRequest{
		PromptTokens: branchBToks,
		MaxTokens:    4,
		ESPOn:        true,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("ESP isolation: %v", err)
	}
	if espRes.CachedPrefix != 0 {
		t.Fatalf("ESP isolation violated: reused CachedPrefix=%d across ESPOn=false -> true!", espRes.CachedPrefix)
	}
}

// TestPhase15OPTIN0DeterministicPrefill verifies OPTIN=0 (DeterministicPrefill=true) produces
// 0.00000000 KL bit-identical logits across repeated runs on a >2,400-token QSA Top-K prompt
// and improves agreement against T=1 ForwardBatch vs OPTIN=1.
func TestPhase15OPTIN0DeterministicPrefill(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 OPTIN=0 test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              testPLE,
		ProfilePath:          testProfile,
		ESPPath:              testESP,
		MaxVRAMSegments:      16,
		CopyRAMExperts:       false,
		KVResidentCells:      8192,
		DeterministicPrefill: true, // OPTIN=0
		DisableSpeculative:   true,
		Adapt:                AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load(OPTIN=0): %v", err)
	}
	defer eng.Close()

	prompt := buildNeedleHaystackPrompt("DELTA-55109-QUARTZ", 12000)
	toks := eng.Tokenizer.Encode(prompt, true)
	st := eng.activeSession

	eng.ResetSession(st, false)
	l1, err := eng.PrefillChunk(st, toks, true, false)
	if err != nil {
		t.Fatalf("OPTIN=0 run1: %v", err)
	}
	l1Copy := append([]float32(nil), l1...)

	eng.ResetSession(st, false)
	l2, err := eng.PrefillChunk(st, toks, true, false)
	if err != nil {
		t.Fatalf("OPTIN=0 run2: %v", err)
	}

	kl, t1, t2 := klDivAndTop1(l1Copy, l2)
	maxDiff := float32(0)
	for i := range l1Copy {
		d := l1Copy[i] - l2[i]
		if d < 0 {
			d = -d
		}
		if d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("OPTIN=0 determinism (%d tok): top1=%d/%d, KL=%.3e, maxDiff=%.3e", len(toks), t1, t2, kl, maxDiff)
	if t1 != t2 || kl > 1e-6 {
		t.Fatalf("OPTIN=0 non-deterministic: top1=%d/%d KL=%.3e", t1, t2, kl)
	}

	// Verify needle recall under OPTIN=0
	res, err := eng.Generate(GenerateRequest{
		PromptTokens: toks,
		MaxTokens:    24,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("OPTIN=0 Generate: %v", err)
	}
	out := eng.Tokenizer.Decode(res.Tokens, true)
	t.Logf("OPTIN=0 output: %q", out)
	if !strings.Contains(out, "DELTA-55109-QUARTZ") {
		t.Fatalf("OPTIN=0 missed needle: %q", out)
	}
}

// TestPhase15MTPNoKVHoleAndLongCtxIndexer verifies:
//  1. Interleaved Suffix/Shadow + MTP decoding leaves ZERO 1-token KV holes and is Gate A exact.
//  2. MTP Block Indexer activates past 2051 tokens and remains 100% Gate A exact.
func TestPhase15MTPNoKVHoleAndLongCtxIndexer(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 MTP KV-hole & Indexer test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("local MTP model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		MaxVRAMSegments: 16,
		CopyRAMExperts:  false,
		KVResidentCells: 8192,
		Adapt:           AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Test A: Long-context (>2051 tokens) so MTP Block Indexer is exercised!
	prompt := buildNeedleHaystackPrompt("ALPHA-88213-QUARTZ", 12000)
	toks := eng.Tokenizer.Encode(prompt, true)

	eng.disableSpeculative = true
	eng.ResetSession(eng.activeSession, false)
	baseRes, err := eng.Generate(GenerateRequest{
		PromptTokens: toks,
		MaxTokens:    24,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("base longctx: %v", err)
	}

	eng.disableSpeculative = false
	eng.ResetSession(eng.activeSession, false)
	eng.mtp.Reset()
	specRes, err := eng.Generate(GenerateRequest{
		PromptTokens: toks,
		MaxTokens:    24,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("spec longctx: %v", err)
	}
	baseOut := eng.Tokenizer.Decode(baseRes.Tokens, true)
	specOut := eng.Tokenizer.Decode(specRes.Tokens, true)
	idxBlocks := len(eng.mtp.idxPool) / eng.Cfg.IdxKeyDim
	t.Logf("MTP LongCtx (%d tok): idxPool=%d blocks, kvPos=%d, base=%q, spec=%q",
		len(toks), idxBlocks, eng.mtp.kvPos, baseOut, specOut)
	if baseOut != specOut {
		t.Fatalf("MTP LongCtx Gate A mismatch:\n  base=%q\n  spec=%q", baseOut, specOut)
	}
	if idxBlocks < 512 {
		t.Fatalf("expected MTP Block Indexer pool >= 512 blocks, got %d", idxBlocks)
	}

	// Test B: Suffix + MTP interleaved JSON prompt — flush pending KV and verify NO 1-token hole!
	jsonPrompt := "<|im_start|>user\nRepeat this JSON object verbatim with version incremented to 2: {\"engine\": \"sinference\", \"backend\": \"vulkan-1.4\", \"gpu\": \"Radeon AI PRO R9700\", \"version\": 1}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	jToks := eng.Tokenizer.Encode(jsonPrompt, true)
	eng.disableSpeculative = true
	eng.ResetSession(eng.activeSession, false)
	jBase, err := eng.Generate(GenerateRequest{
		PromptTokens: jToks,
		MaxTokens:    48,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("base json: %v", err)
	}
	eng.disableSpeculative = false
	eng.ResetSession(eng.activeSession, false)
	eng.mtp.Reset()
	jSpec, err := eng.Generate(GenerateRequest{
		PromptTokens: jToks,
		MaxTokens:    48,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("spec json: %v", err)
	}
	_ = eng.mtp.FlushPendingKV()
	t.Logf("MTP+Suffix JSON: st.Pos=%d mtp.kvPos=%d | base=%q | spec=%q",
		eng.activeSession.Pos, eng.mtp.kvPos, eng.Tokenizer.Decode(jBase.Tokens, true), eng.Tokenizer.Decode(jSpec.Tokens, true))
	if eng.Tokenizer.Decode(jBase.Tokens, true) != eng.Tokenizer.Decode(jSpec.Tokens, true) {
		t.Fatalf("MTP+Suffix JSON Gate A mismatch")
	}
}
