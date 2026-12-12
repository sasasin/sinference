package engine

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

func logitsKL(ref, cand []float32) (kl float64, maxDiff float64, refTop1, candTop1 int) {
	n := len(ref)
	maxR, maxC := float64(ref[0]), float64(cand[0])
	for i := 0; i < n; i++ {
		r, c := float64(ref[i]), float64(cand[i])
		if d := math.Abs(r - c); d > maxDiff {
			maxDiff = d
		}
		if r > maxR {
			maxR = r
			refTop1 = i
		}
		if c > maxC {
			maxC = c
			candTop1 = i
		}
	}
	var sumR, sumC float64
	for i := 0; i < n; i++ {
		sumR += math.Exp(float64(ref[i]) - maxR)
		sumC += math.Exp(float64(cand[i]) - maxC)
	}
	logSumR := math.Log(sumR)
	logSumC := math.Log(sumC)
	for i := 0; i < n; i++ {
		logP := (float64(ref[i]) - maxR) - logSumR
		logQ := (float64(cand[i]) - maxC) - logSumC
		p := math.Exp(logP)
		if p > 1e-12 {
			kl += p * (logP - logQ)
		}
	}
	return kl, maxDiff, refTop1, candTop1
}

func TestPhase7MegakernelGateAAndLayerSpeed(t *testing.T) {
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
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
		MaxVRAMSegments: 8,
		CopyRAMExperts:  false,
		KVResidentCells: 2048,
		Adapt:           AdaptConfig{Enabled: false}, // fixed expert placement for deterministic A/B!
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// --- 1. Direct Layer-2 GDN GPU Timestamp A/B (Phase 4 27-dispatch vs Phase 7 1-dispatch Resident Megakernel!) ---
	ctx := eng.vkCtx
	qp, err := ctx.CreateTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	cb := eng.cbA
	measureCB := func(target *vk.CommandBuffer) float64 {
		// Warmup clocks
		for w := 0; w < 60; w++ {
			_ = ctx.SubmitAndWait(0, target)
		}
		const reps = 40
		var sumUs float64
		for r := 0; r < reps; r++ {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)

			// Measure inside one pair submit? Easier: record a timing CB wrapping the exact dispatch(es)
			_ = ctx.SubmitAndWait(0, target)
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			sumUs += float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
		}
		return sumUs / float64(reps)
	}
	_ = measureCB

	measureInline := func(T int, mega bool) float64 {
		commit := (T == 1)
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		if mega {
			eng.cmdMegaGDNPartA(cb, eng.activeSession, 2, T, commit, false)
		} else {
			eng.recordGDNLayerPartA(cb, eng.activeSession, 2, T, commit, false)
		}
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		for w := 0; w < 80; w++ {
			_ = ctx.SubmitAndWait(0, cb)
		}
		const reps = 40
		var sum float64
		for r := 0; r < reps; r++ {
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			sum += float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
		}
		return sum / float64(reps)
	}

	for _, T := range []int{1, 4} {
		p4Us := measureInline(T, false)
		p7Us := measureInline(T, true)
		t.Logf("GDN Layer 2 GPU Time (T=%d): Phase4(27 disp)=%.1f us (x36=%.2f ms) -> Phase7(MegaHC+ConvL2+MegaFFN)=%.1f us (x36=%.2f ms) | speedup=%.2fx (saved %.2f ms/win)",
			T, p4Us, p4Us*36/1000.0, p7Us, p7Us*36/1000.0, p4Us/p7Us, (p4Us-p7Us)*36/1000.0)
	}

	// --- 2. Gate A Logit Exactness Verification (T=1, T=4 Speculative Verify + Commit, ESP=ON) ---
	prompt := tokenizer.FormatChatPrompt("", "What is the capital of Japan? Answer in one short sentence.", false)
	toks := eng.Tokenizer.Encode(prompt, true)

	for _, espOn := range []bool{false, true} {
		// Reference: Phase 4 (Megakernel OFF)
		eng.disableMegakernel = true
		eng.ResetSession(eng.activeSession, espOn)
		refLogits, err := eng.ForwardBatch(eng.activeSession, toks[:4], true, espOn, false)
		if err != nil {
			t.Fatalf("ref ForwardBatch(T=4, esp=%v): %v", espOn, err)
		}
		if err := eng.CommitBatch(eng.activeSession, 4); err != nil {
			t.Fatal(err)
		}
		refNext, err := eng.ForwardBatch(eng.activeSession, toks[4:5], true, espOn, true)
		if err != nil {
			t.Fatalf("ref ForwardBatch(T=1, esp=%v): %v", espOn, err)
		}

		// Candidate: Phase 7 Resident Megakernel ON
		eng.disableMegakernel = false
		eng.ResetSession(eng.activeSession, espOn)
		candLogits, err := eng.ForwardBatch(eng.activeSession, toks[:4], true, espOn, false)
		if err != nil {
			t.Fatalf("mega ForwardBatch(T=4, esp=%v): %v", espOn, err)
		}
		if err := eng.CommitBatch(eng.activeSession, 4); err != nil {
			t.Fatal(err)
		}
		candNext, err := eng.ForwardBatch(eng.activeSession, toks[4:5], true, espOn, true)
		if err != nil {
			t.Fatalf("mega ForwardBatch(T=1, esp=%v): %v", espOn, err)
		}

		V := eng.Cfg.VocabSize
		kl4, diff4, rTop4, cTop4 := logitsKL(refLogits[3*V:4*V], candLogits[3*V:4*V])
		kl1, diff1, rTop1, cTop1 := logitsKL(refNext[:V], candNext[:V])
		t.Logf("Gate A (esp=%v): T=4 kl=%.8f maxDiff=%.6f top1=%d/%d | T=1+postCommit kl=%.8f maxDiff=%.6f top1=%d/%d",
			espOn, kl4, diff4, rTop4, cTop4, kl1, diff1, rTop1, cTop1)
		if rTop4 != cTop4 || rTop1 != cTop1 || kl4 > 1e-4 || kl1 > 1e-4 {
			t.Fatalf("Gate A mismatch (esp=%v): T4(kl=%g top1=%d/%d) T1(kl=%g top1=%d/%d)", espOn, kl4, rTop4, cTop4, kl1, rTop1, cTop1)
		}
	}

	// --- 3. Full E2E Greedy Generation Exact Match (Both T=1 and Speculative MTP+Suffix!) ---
	pGen := tokenizer.FormatChatPrompt("", "Explain how Vulkan Wave32 subgroup reductions accelerate matrix multiplication in two concise sentences.", false)
	pIDs := eng.Tokenizer.Encode(pGen, true)
	greedy := SamplingParams{Temperature: 0}

	for _, disableSpec := range []bool{true, false} {
		eng.disableSpeculative = disableSpec

		eng.disableMegakernel = true
		eng.ResetSession(eng.activeSession, false)
		resRef, err := eng.Generate(GenerateRequest{PromptTokens: pIDs, MaxTokens: 48, Sampling: greedy})
		if err != nil {
			t.Fatal(err)
		}
		outRef := strings.TrimSpace(eng.Tokenizer.Decode(resRef.Tokens, true))

		eng.disableMegakernel = false
		eng.ResetSession(eng.activeSession, false)
		resMega, err := eng.Generate(GenerateRequest{PromptTokens: pIDs, MaxTokens: 48, Sampling: greedy})
		if err != nil {
			t.Fatal(err)
		}
		outMega := strings.TrimSpace(eng.Tokenizer.Decode(resMega.Tokens, true))

		t.Logf("E2E (spec=%v): Ref=%.1fms vs Mega=%.1fms | exactMatch=%v | %q",
			!disableSpec, resRef.DecodeMS, resMega.DecodeMS, outRef == outMega, outMega)
		if outRef != outMega {
			t.Fatalf("E2E token mismatch (spec=%v):\n  ref : %q\n  mega: %q", !disableSpec, outRef, outMega)
		}
	}
}
