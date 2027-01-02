package engine

import (
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

func TestLongContext32KElasticPrefillAndDecode(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}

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
		Adapt:                DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	snap0 := eng.ElasticSnapshot()
	t.Logf("[Init] vramSegs=%d/%d vramFree=%dMiB ownRegion=%dMiB spillSegs=%d ssd=%d",
		snap0.VRAMSegs, snap0.VRAMMaxSegs, snap0.VRAMFreeBytes>>20, snap0.OwnRegionBytes>>20, snap0.SpillSegs, snap0.SSDExperts)

	// Build a realistic ~31,500-token coding/conversation prompt with a needle near the start.
	var sb strings.Builder
	sb.WriteString("System architecture note: The secret deployment codename for cluster alpha is COBALT-7492.\n\n")
	paragraph := "In distributed systems and GPU compute engines, careful memory layout across VRAM, ReBAR staging buffers, and host SysRAM ensures predictable latency under long conversation histories. Each layer processes attention heads and sparse experts while maintaining numerical stability across quantized weights and rotary position embeddings.\n"
	for sb.Len() < 198000 {
		sb.WriteString(paragraph)
	}
	sb.WriteString("\nQuestion: Based on the system architecture note at the very beginning, what is the exact secret deployment codename for cluster alpha? Then briefly explain in 3 sentences why memory layout matters for long-context GPU inference.")

	prompt := tokenizer.FormatChatPrompt("You are a concise, accurate systems engineering assistant.", sb.String(), false)
	toks := eng.Tokenizer.Encode(prompt, true)
	t.Logf("[Prompt] tokens=%d", len(toks))
	if len(toks) < 28000 {
		t.Fatalf("expected >= 28000 prompt tokens, got %d", len(toks))
	}

	pfProf := &PrefillProfile{}
	decProf := &DecodeProfile{}
	eng.ProfilePrefill = pfProf
	eng.ProfileDecode = decProf
	defer func() {
		eng.ProfilePrefill = nil
		eng.ProfileDecode = nil
	}()

	res, err := eng.Generate(GenerateRequest{
		PromptTokens: toks,
		MaxTokens:    128,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	out := eng.Tokenizer.Decode(res.Tokens, true)

	snap1 := eng.ElasticSnapshot()
	wsMaxT := 0
	ringSlots := 0
	if eng.pf != nil {
		if eng.pf.ws != nil {
			wsMaxT = eng.pf.ws.MaxTokens()
		}
		if eng.pf.ring != nil {
			ringSlots = eng.pf.ring.NumSlots()
		}
	}
	prefillTPS := float64(res.PromptTokens) / (res.PrefillMS / 1000.0)
	decodeTPS := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
	t.Logf("[Post-32K] vramSegs=%d/%d vramFree=%dMiB ownRegion=%dMiB (wsMaxT=%d ringSlots=%d) spillSegs=%d ssd=%d swaps=%d",
		snap1.VRAMSegs, snap1.VRAMMaxSegs, snap1.VRAMFreeBytes>>20, snap1.OwnRegionBytes>>20,
		wsMaxT, ringSlots, snap1.SpillSegs, snap1.SSDExperts, eng.Metrics.AdaptSwaps.Load())
	t.Logf("[Prefill] %d tokens in %.1f ms = %.1f tok/s (chunks=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f)",
		res.PromptTokens, res.PrefillMS, prefillTPS, pfProf.Chunks,
		pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.QSAIdxMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS)
	t.Logf("[Decode] %d tokens in %.1f ms = %.1f tok/s (steps=%d batchTok=%d specWin=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSAP1=%.1f QSAIdx=%.1f[prep=%.1f sco=%.1f topk=%.1f sel=%.1f] QSAP2=%.1f MoE=%.1f CPUMiss=%.1f LM=%.1f Commit=%.1f Swap=%.1f)",
		len(res.Tokens), res.DecodeMS, decodeTPS, decProf.Steps, decProf.Tokens, eng.Metrics.SpecWindows.Load(),
		decProf.EmbMS, decProf.PLEMS, decProf.GDNPartAMS, decProf.QSAPart1MS, decProf.QSAIdxMS,
		decProf.QSAIdxPrepMS, decProf.QSAIdxScoMS, decProf.QSAIdxTopKMS, decProf.QSAIdxSelMS,
		decProf.QSAPart2MS, decProf.MoEWallMS, decProf.CPUMissMS, decProf.LMHeadMS, decProf.CommitMS, decProf.AdaptSwapMS)
	t.Logf("[Output] %s", out)

	if snap1.SSDExperts != 0 {
		t.Fatalf("expected ssd_experts == 0, got %d", snap1.SSDExperts)
	}
	if !strings.Contains(out, "COBALT-7492") {
		t.Fatalf("needle COBALT-7492 missing from 32K output: %q", out)
	}
	if wsMaxT < 8192 {
		t.Fatalf("expected auto-headroom wsMaxT >= 8192, got %d", wsMaxT)
	}
	if prefillTPS < 2500 {
		t.Fatalf("32K prefill too slow: %.1f tok/s (want >= 2500)", prefillTPS)
	}
	if decodeTPS < 30 {
		t.Fatalf("32K decode too slow: %.1f tok/s (want >= 30)", decodeTPS)
	}

	// Turn 2: Append ~10K diverse coding/markdown tokens to cross KVResidentCells (32,768 -> ~42,000 tokens!)
	// and verify >32K KV-streaming decode with context-aware Suffix guard keeps MTP acceptance high & fast!
	var sb2 strings.Builder
	sb2.WriteString(sb.String())
	sb2.WriteString("\n\n---\nAdditional code review log:\n")
	for i := range 190 {
		sb2.WriteString("- Checked module worker pool, Vulkan command buffer submission, and ring buffer index alignment for batch step ")
		sb2.WriteString(strings.Repeat("x", i%5))
		sb2.WriteString(".\n")
	}
	sb2.WriteString("\nNow write a fresh 5-sentence explanation of how speculative decoding interacts with KV cache streaming in long conversations, without copying earlier sentences.")
	prompt2 := tokenizer.FormatChatPrompt("You are a concise, accurate systems engineering assistant.", sb2.String(), false)
	toks2 := eng.Tokenizer.Encode(prompt2, true)

	winBefore := eng.Metrics.SpecWindows.Load()
	draftBefore := eng.Metrics.SpecDraftTokens.Load()
	accBefore := eng.Metrics.SpecAcceptedTokens.Load()
	sufBefore := eng.Metrics.SuffixHits.Load()
	decProf2 := &DecodeProfile{}
	eng.ProfileDecode = decProf2

	res2, err := eng.Generate(GenerateRequest{
		PromptTokens: toks2,
		MaxTokens:    160,
		Sampling:     SamplingParams{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("Generate 42K: %v", err)
	}
	wins2 := eng.Metrics.SpecWindows.Load() - winBefore
	draft2 := eng.Metrics.SpecDraftTokens.Load() - draftBefore
	acc2 := eng.Metrics.SpecAcceptedTokens.Load() - accBefore
	suf2 := eng.Metrics.SuffixHits.Load() - sufBefore
	accRatio2 := 0.0
	if draft2 > 0 {
		accRatio2 = float64(acc2) / float64(draft2) * 100.0
	}
	decodeTPS2 := float64(len(res2.Tokens)) / (res2.DecodeMS / 1000.0)
	t.Logf("[42K Streaming] promptTok=%d genTok=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) | wins=%d drafted=%d accepted=%d (%.1f%%, %.2f tok/win) suffixHits=%d | QSAIdx=%.1f QSAP2=%.1f",
		len(toks2), len(res2.Tokens), res2.PrefillMS, res2.DecodeMS, decodeTPS2,
		wins2, draft2, acc2, accRatio2, float64(len(res2.Tokens))/float64(max(wins2, 1)), suf2,
		decProf2.QSAIdxMS, decProf2.QSAPart2MS)
	if len(toks2) <= 32768 {
		t.Fatalf("expected > 32768 tokens for streaming test, got %d", len(toks2))
	}
	if decodeTPS2 < 40 {
		t.Fatalf("42K streaming decode too slow: %.1f tok/s (want >= 40)", decodeTPS2)
	}
	if wins2 > 0 && float64(suf2)/float64(wins2) > 0.30 {
		t.Fatalf("excessive false-positive suffix hits at 42K: %d/%d (%.1f%%)", suf2, wins2, float64(suf2)/float64(wins2)*100)
	}
}
