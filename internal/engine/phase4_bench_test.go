package engine

import (
	"os"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

// TestProfileLayer0GPU measures exact GPU microseconds for EVERY dispatch inside a single GDN layer at T=1 and T=4.
func TestProfileLayer0GPU(t *testing.T) {
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path: testShard1, Shard2Path: testShard2, Shard3Path: testShard3,
		ProfilePath: testProfile, MaxVRAMSegments: 1, CopyRAMExperts: false, KVResidentCells: 512,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	ctx := eng.vkCtx
	qp, err := ctx.CreateTimestampPool(64)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	gl := &eng.layers[0]
	st := eng.activeSession
	cfg := &eng.Cfg

	for _, T := range []int{1, 4} {
		labels := []string{}
		cb := eng.cbA
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 64)
		qIdx := uint32(0)
		mark := func(name string) {
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, qIdx)
			if qIdx > 0 {
				labels = append(labels, name)
			}
			qIdx++
		}
		mark("")

		// HC_attn
		pcHC := spirv.HCWriteNormBatchPushConst{
			RAddr: eng.scR.BDA, XNAddr: eng.scXN.BDA, NormWAddr: gl.hcAttnNorm,
			PrevOutAddr: eng.scPrevOut.BDA, PrevInjAddr: eng.scPrevInj.BDA,
			ESPFlagAddr: eng.scESPFlag.BDA, D: uint32(cfg.D), HasPrev: 0, DoNorm: 1,
		}
		ctx.CmdBindDispatch(cb, eng.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, uint32(T), 1)
		ctx.CmdBarrierCompute(cb)
		mark("HCWriteNorm")

		eng.cmdMatVecBatch(cb, gl.hcAttnDown, eng.scXN.BDA, eng.scLo.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("hcAttnDown(320x10240 Q8)")

		eng.cmdMatVecBatch(cb, gl.hcAttnInject, eng.scXN.BDA, eng.scPrevInj.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("hcAttnInj(4x10240 BF16)")

		eng.cmdMatVecBatch(cb, gl.hcAttnUp, eng.scLo.BDA, eng.scUp.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("hcAttnUp(10240x320 Q8)")

		eng.cmdMatVecBatch(cb, gl.attnQKV, eng.scX.BDA, eng.scQKVIn.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("attnQKV(10240x2560 Q8)")

		eng.cmdMatVecBatch(cb, gl.attnGate, eng.scX.BDA, eng.scZ.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("attnGate(6144x2560 Q6K)")

		eng.cmdMatVecBatch(cb, gl.ssmAlpha, eng.scX.BDA, eng.scAlpha.BDA, T, 1.0, 0)
		eng.cmdMatVecBatch(cb, gl.ssmBeta, eng.scX.BDA, eng.scBeta.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("ssmAlpha+Beta(48x2560 BF16)")

		pcConv := spirv.GDNConvBatchPushConst{
			QKVInAddr: eng.scQKVIn.BDA, QKVOutAddr: eng.scQKVOut.BDA,
			HistAddr: st.gdnHistBufs[0].BDA, WeightAddr: gl.ssmConv1D,
			Channels: uint32(cfg.HCD), BatchT: uint32(T), UpdateHist: 1,
		}
		ctx.CmdBindDispatch(cb, eng.pipeGDNConvBatch, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
		ctx.CmdBarrierCompute(cb)
		mark("GDNConv")

		commitMode := uint32(1)
		workBDA := st.gdnStateBufs[0].BDA
		if T > 1 {
			commitMode = 0
			workBDA = eng.scGDNWork.BDA
		}
		pcRec := spirv.GDNRecurrenceBatchPushConst{
			QKVAddr: eng.scQKVOut.BDA, ZAddr: eng.scZ.BDA, AlphaAddr: eng.scAlpha.BDA, BetaAddr: eng.scBeta.BDA,
			DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA, NormWAddr: gl.ssmNorm,
			StateAddr: st.gdnStateBufs[0].BDA, WorkStateAddr: workBDA, LogAddr: eng.scGDNLog[0].BDA,
			OutAddr: eng.scGDNOut.BDA, BatchT: uint32(T), CommitMode: commitMode,
		}
		ctx.CmdBindDispatch(cb, eng.pipeGDNRecBatch, unsafe.Pointer(&pcRec), uint32(unsafe.Sizeof(pcRec)), 48, 1, 1)
		ctx.CmdBarrierCompute(cb)
		mark("GDNRecurrence")

		eng.cmdMatVecBatch(cb, gl.ssmOut, eng.scGDNOut.BDA, eng.scPrevOut.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("ssmOut(2560x6144 Q8)")

		eng.cmdMatVecBatch(cb, gl.ffnGateInp, eng.scX.BDA, eng.scRouter.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("Router(512x2560 F32)")

		eng.cmdMatVecBatch(cb, gl.ffnGateShexp, eng.scX.BDA, eng.scShGate.BDA, T, 1.0, 0)
		eng.cmdMatVecBatch(cb, gl.ffnUpShexp, eng.scX.BDA, eng.scShUp.BDA, T, 1.0, 0)
		ctx.CmdBarrierCompute(cb)
		mark("SharedGate+Up(2x640x2560 Q8)")

		_ = ctx.EndCmd(cb)
		// Warmup clocks
		for w := 0; w < 80; w++ {
			_ = ctx.SubmitAndWait(0, cb)
		}
		ts, _ := ctx.GetTimestamps(qp, 0, qIdx)
		var totalUs float64
		t.Logf("=== Layer 0 GPU Profile (T=%d) ===", T)
		for i, lbl := range labels {
			u := float64(ts[i+1]-ts[i]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
			totalUs += u
			t.Logf("  %-28s: %6.1f us  (x36 = %5.2f ms)", lbl, u, u*36/1000.0)
		}
		t.Logf("  TOTAL measured (x36)        : %6.1f us  (x36 = %5.2f ms)", totalUs, totalUs*36/1000.0)
	}
}

func TestPhase4FullVRAMDecodeBenchmark(t *testing.T) {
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
		KeepVRAMMiB:     1536,
		MaxVRAMSegments: 0, // Full VRAM!
		CopyRAMExperts:  true,
		KVResidentCells: 16384,
		Adapt:           DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Wait for Phase 2 background RAM pool so DDR4 is 100% resident (zero NVMe faults during decode benchmark!)
	eng.WaitPhase2RAM()

	t.Logf("Full-VRAM Loaded in %.2fs: VRAM=%d experts (%d x 512MiB segs), RAM=%d experts (%d segs), Phase2Ready=%v",
		eng.Metrics.LoadDurationSec, eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs,
		eng.Metrics.RAMExpertCount, eng.Metrics.RAMExpertSegs, eng.Metrics.Phase2RAMReady.Load())

	greedy := SamplingParams{Temperature: 0}

	// Warmup GPU clocks (mclk 96MHz -> 1258MHz, sclk -> 2350+MHz)
	warmP := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: warmP, MaxTokens: 16, Sampling: greedy})

	runBench := func(label string, prompt string, maxTok int, disableSpec bool) (toks int, ms float64, tps float64, accRate float64, tokPerWin float64, hitRate float64) {
		eng.disableSpeculative = disableSpec
		eng.ResetSession(eng.activeSession, false)
		w0 := eng.Metrics.SpecWindows.Load()
		d0 := eng.Metrics.SpecDraftTokens.Load()
		a0 := eng.Metrics.SpecAcceptedTokens.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()

		prof := &DecodeProfile{}
		eng.ProfileDecode = prof
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: eng.Tokenizer.Encode(prompt, true),
			MaxTokens:    maxTok,
			Sampling:     greedy,
		})
		eng.ProfileDecode = nil
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		if prof.Steps > 0 {
			n := float64(prof.Steps)
			t.Logf("  [Breakdown/win] PLE=%.2f GDN_A=%.2f QSA1=%.2f Idx=%.2f QSA2=%.2f Router=%.2f MoE=%.2f(CPU=%.2f) LMHead=%.2f Commit=%.2f ms",
				prof.PLEMS/n, prof.GDNPartAMS/n, prof.QSAPart1MS/n, prof.QSAIdxMS/n, prof.QSAPart2MS/n,
				prof.RouterMS/n, prof.MoEWallMS/n, prof.CPUMissMS/n, prof.LMHeadMS/n, prof.CommitMS/n)
		}
		toks = len(res.Tokens)
		ms = res.DecodeMS
		tps = float64(toks) / (ms / 1000.0)
		w := eng.Metrics.SpecWindows.Load() - w0
		d := eng.Metrics.SpecDraftTokens.Load() - d0
		a := eng.Metrics.SpecAcceptedTokens.Load() - a0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		if d > 0 {
			accRate = 100.0 * float64(a) / float64(d)
		}
		if w > 0 {
			tokPerWin = float64(toks-1) / float64(w)
		}
		if h+mi > 0 {
			hitRate = 100.0 * float64(h) / float64(h+mi)
		}
		out := strings.TrimSpace(eng.Tokenizer.Decode(res.Tokens, true))
		if len(out) > 100 {
			out = out[:100] + "..."
		}
		t.Logf("%-22s | %3d tok in %6.1f ms -> %6.2f tok/s | VRAM hit=%.1f%% | wins=%2d acc=%.1f%% (%.2f tok/win) | %q",
			label, toks, ms, tps, hitRate, w, accRate, tokPerWin, out)
		return
	}

	pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
	pEdit := tokenizer.FormatChatPrompt("", "Repeat the following JSON configuration verbatim, changing only \"version\" from \"1.0\" to \"2.0\":\n```json\n{\"engine\": \"sinference\", \"architecture\": \"qwen4exp\", \"quantization\": \"UD-IQ2_XS\", \"backend\": \"vulkan-1.4\", \"gpu\": \"AMD Radeon AI PRO R9700\", \"features\": [\"wave32\", \"bda\", \"q8_0_soa\", \"mtp\", \"wide_suffix\", \"adaptive_cache\"], \"version\": \"1.0\"}\n```", false)

	// Measure MTP 3-step draft latency directly
	tMTP := time.Now()
	md, _ := eng.mtp.Draft(100, eng.activeSession.LastR[:eng.Cfg.HCD], eng.activeSession.Pos-1, 3, 0.2)
	mtpMS := float64(time.Since(tMTP).Microseconds()) / 1000.0
	t.Logf("MTP 3-step draft latency: %.2f ms (drafted %d tokens)", mtpMS, len(md))

	_, _, tpsBase, _, _, _ := runBench("Prose T=1 Baseline", pProse, 96, true)
	_, _, tpsSpec, _, _, _ := runBench("Prose MTP+Suffix", pProse, 96, false)
	_, _, tpsEditBase, _, _, _ := runBench("JSON Edit T=1", pEdit, 96, true)
	_, _, tpsEditSpec, _, _, _ := runBench("JSON Edit WideSuffix", pEdit, 96, false)

	t.Logf("Summary: Prose %.2f -> %.2f tok/s (%.2fx) | JSON Edit %.2f -> %.2f tok/s (%+.1f%%) | AdaptSwaps=%d",
		tpsBase, tpsSpec, tpsSpec/tpsBase, tpsEditBase, tpsEditSpec, 100.0*(tpsEditSpec/tpsEditBase-1.0), eng.Metrics.AdaptSwaps.Load())
}
