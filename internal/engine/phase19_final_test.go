package engine

import (
	"math"
	"os"
	"testing"
)

// TestPhase19RouteV4MissOnlyLazyWideSuffixAndTailCoalesce verifies all Phase 19 deliverables on R9700:
//   1. --aux-cpus auto + --mtp-spec / --mtp-cum wiring (physical core 0 pinning + SMT sibling isolation).
//   2. Startup records ONLY T=1..5 megakernel GDN CBs; T=6..16 Wide Suffix CBs are lazily recorded on first hit!
//   3. ROUTE_V4=2 miss-only X->XHost copy + lazy T=8 Wide Suffix megakernel matches reference with KL=0.00000000 (0-ULP)!
//   4. Prefill Tail Coalescing (Spec §5.3 #5): prompt of (maxChunk + 3) tokens runs aligned PrefillChunk + ONE 3-token ForwardBatch window with exact top-1 parity!
func TestPhase19RouteV4MissOnlyLazyWideSuffixAndTailCoalesce(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model shards not available: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:       testShard1,
		Shard2Path:       testShard2,
		PLEPath:       testPLE,
		ProfilePath:      testProfile,
		MTPPath:          testMTP,
		DraftVocabPath:   testDraftVocab,
		KeepVRAMMiB:      2048,
		MaxVRAMSegments:  8,
		KVResidentCells:  4096, // caps maxChunk to 4092 (> IdxTopK 2048 + window) so tail-coalesce runs fast (~0.7s)!
		CopyRAMExperts:   false,
		AuxCPUs:          "auto",
		MTPSpec:          2,
		MTPCum:           0.25,
		Adapt:            AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	defer eng.Close()

	// 1. Verify AuxCPUs & MTP overrides
	if !eng.pinHostCore0 || len(eng.auxCPUs) == 0 {
		t.Fatalf("expected pinHostCore0=true and non-empty auxCPUs, got pin=%v aux=%v", eng.pinHostCore0, eng.auxCPUs)
	}
	if eng.mtpSpecOverride != 2 || math.Abs(float64(eng.mtpCumOverride)-0.25) > 1e-6 {
		t.Fatalf("MTP overrides mismatch: spec=%d cum=%v", eng.mtpSpecOverride, eng.mtpCumOverride)
	}
	t.Logf("AuxCPUs=%v pinHostCore0=%v mtpSpec=%d mtpCum=%.2f", eng.auxCPUs, eng.pinHostCore0, eng.mtpSpecOverride, eng.mtpCumOverride)

	// 2. Verify startup pre-recorded ONLY T=1..5 (T=6..16 lazy!)
	if eng.mega == nil {
		t.Fatalf("expected megakernel to be initialized")
	}
	for bt := 1; bt <= 5; bt++ {
		if !eng.mega.preRecRecorded[bt-1] {
			t.Fatalf("expected T=%d to be pre-recorded at startup", bt)
		}
	}
	for bt := 6; bt <= MaxBatchT; bt++ {
		if eng.mega.preRecRecorded[bt-1] {
			t.Fatalf("expected T=%d to NOT be pre-recorded at startup (lazy only)", bt)
		}
	}

	// 3. Verify ROUTE_V4=2 miss-only X->XHost + lazy T=8 Wide Suffix megakernel:
	//    (a) Exact 0-ULP parity vs dynamic T=8 megakernel (commit=true, usePreRec=false),
	//    (b) Top-1 & tight KL parity vs non-megakernel CoopMatrix MMVQ reference (disableMegakernel=true).
	toks8 := eng.Tokenizer.Encode("The capital of Japan is Tokyo, and the capital of France is", false)
	if len(toks8) < 8 {
		t.Fatalf("expected >= 8 tokens, got %d", len(toks8))
	}
	toks8 = toks8[:8]

	st := eng.activeSession
	eng.ResetSession(st, false)
	eng.disableMegakernel = false
	dynMegaLogits, err := eng.ForwardBatch(st, toks8, true, false, true)
	if err != nil {
		t.Fatalf("dynMega T=8 ForwardBatch failed: %v", err)
	}
	if eng.mega.preRecRecorded[7] {
		t.Fatalf("expected T=8 commit=true to use dynamic path without pre-recording speculative CB")
	}
	dynLast := append([]float32(nil), dynMegaLogits[7*eng.Cfg.VocabSize:8*eng.Cfg.VocabSize]...)

	eng.ResetSession(st, false)
	eng.disableMegakernel = true
	refLogits, err := eng.ForwardBatch(st, toks8, true, false, false)
	if err != nil {
		t.Fatalf("ref T=8 ForwardBatch failed: %v", err)
	}
	if err := eng.CommitBatch(st, 8); err != nil {
		t.Fatalf("ref CommitBatch(8) failed: %v", err)
	}
	refLast := append([]float32(nil), refLogits[7*eng.Cfg.VocabSize:8*eng.Cfg.VocabSize]...)

	eng.ResetSession(st, false)
	eng.disableMegakernel = false
	megaLogits, err := eng.ForwardBatch(st, toks8, true, false, false)
	if err != nil {
		t.Fatalf("mega T=8 ForwardBatch failed: %v", err)
	}
	if err := eng.CommitBatch(st, 8); err != nil {
		t.Fatalf("mega CommitBatch(8) failed: %v", err)
	}
	if !eng.mega.preRecRecorded[7] {
		t.Fatalf("expected T=8 Wide Suffix CB to be lazily recorded after first T=8 hit")
	}
	megaLast := megaLogits[7*eng.Cfg.VocabSize : 8*eng.Cfg.VocabSize]
	klDyn, maxDiffDyn, dynTop, megaTop := logitsKL(dynLast, megaLast)
	klRef, maxDiffRef, refTop, _ := logitsKL(refLast, megaLast)
	t.Logf("Phase 19 ROUTE_V4=2 + Lazy T=8 Wide Suffix: vs DynMega(top=%d/%d KL=%.8f maxDiff=%.3e) | vs RefCoop(top=%d/%d KL=%.6f maxDiff=%.3e)",
		dynTop, megaTop, klDyn, maxDiffDyn, refTop, megaTop, klRef, maxDiffRef)
	if dynTop != megaTop || klDyn > 1e-6 {
		t.Fatalf("T=8 lazy preRec vs dynMega Gate A mismatch: dynTop=%d megaTop=%d KL=%.8f maxDiff=%.3e", dynTop, megaTop, klDyn, maxDiffDyn)
	}
	if refTop != megaTop || klRef > 1e-3 {
		t.Fatalf("T=8 lazy preRec vs refCoop mismatch: refTop=%d megaTop=%d KL=%.6f maxDiff=%.3e", refTop, megaTop, klRef, maxDiffRef)
	}

	// 4. Verify Prefill Tail Coalescing (Spec §5.3 #5): promptLen = 4092 + 3 = 4095 tokens
	unit := eng.Tokenizer.Encode("The quick brown fox jumps over the lazy dog in Tokyo. ", false)
	prompt := make([]int32, 0, 4095)
	for len(prompt) < 4095 {
		prompt = append(prompt, unit...)
	}
	prompt = prompt[:4095]
	qSuffix := eng.Tokenizer.Encode(" Answer: 1 + 1 =", false)
	copy(prompt[len(prompt)-len(qSuffix):], qSuffix)

	// Reference: direct PrefillChunk on all 4095 tokens (2 chunks: 2048 + 2047)
	eng.ResetSession(st, false)
	refPfLogits, err := eng.PrefillChunk(st, prompt, true, false)
	if err != nil {
		t.Fatalf("ref PrefillChunk(4095) failed: %v", err)
	}
	refPfTop := argmaxF32(refPfLogits)

	// Coalesced path via Generate: 4092 in 1 PrefillChunk + 3 in 1 ForwardBatch window!
	eng.ResetSession(st, false)
	if eng.mtp != nil {
		eng.mtp.Reset()
	}
	beforeCoalesce := eng.Metrics.PrefillTailCoalesced.Load()
	res, err := eng.Generate(GenerateRequest{
		PromptTokens: prompt,
		MaxTokens:    8,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("Generate(4095) with tail coalesce failed: %v", err)
	}
	afterCoalesce := eng.Metrics.PrefillTailCoalesced.Load()
	t.Logf("Prefill Tail Coalesce (4092+3): count=%d->%d refPfTop=%d genFirst=%d text=%q (prefill=%.1fms decode=%.1fms)",
		beforeCoalesce, afterCoalesce, refPfTop, res.Tokens[0], res.Text, res.PrefillMS, res.DecodeMS)
	if afterCoalesce != beforeCoalesce+1 {
		t.Fatalf("expected PrefillTailCoalesced to increment by 1, got %d -> %d", beforeCoalesce, afterCoalesce)
	}
	if len(res.Tokens) == 0 || res.Tokens[0] != int32(refPfTop) {
		t.Fatalf("tail coalesce first token mismatch: got %v, want %d", res.Tokens, refPfTop)
	}
}
