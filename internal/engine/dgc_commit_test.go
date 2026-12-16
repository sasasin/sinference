package engine

import (
	"bytes"
	"encoding/binary"
	"os"
	"os/exec"
	"reflect"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

// TestIssue25DGCCommitExactMatch verifies 100% bit-exact token parity between
// SINFERENCE_DGC=0 (CPU-recorded cbCommit) and SINFERENCE_DGC=1 (GPU DGC cbCommitDGC)
// on both Greedy and Non-Greedy GPU-sampled MTP speculative decode.
func TestIssue25DGCCommitExactMatch(t *testing.T) {
	if path, err := exec.LookPath("spirv-val"); err == nil {
		var b bytes.Buffer
		_ = binary.Write(&b, binary.LittleEndian, spirv.DGCPatchCommitKShader())
		cmd := exec.Command(path, "--target-env", "vulkan1.4")
		cmd.Stdin = &b
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("spirv-val(DGCPatchCommitKShader) failed: %v\n%s", err, string(out))
		}
	}
	if testing.Short() {
		t.Skip("skipping R9700 DGC CommitBatch exact-match test in -short")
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

	if eng.dgcCommit == nil {
		t.Skip("DGC CommitBatch unavailable on this GPU")
	}

	// 1. Direct 0-ULP raw logits proof of CommitBatch for acceptedK = 1, 2, 3, 4!
	toks4 := eng.Tokenizer.Encode("Vulkan compute shaders on RDNA4 GPUs use", false)[:4]
	nextTok := eng.Tokenizer.Encode(" pipelines", false)[:1]
	for k := 1; k <= 4; k++ {
		evalAfterCommit := func(dgc string) []float32 {
			t.Setenv("SINFERENCE_DGC", dgc)
			eng.ResetSession(eng.activeSession, false)
			if _, err := eng.ForwardBatch(eng.activeSession, toks4, true, false, false); err != nil {
				t.Fatalf("ForwardBatch(k=%d, dgc=%s): %v", k, dgc, err)
			}
			if err := eng.CommitBatch(eng.activeSession, k); err != nil {
				t.Fatalf("CommitBatch(k=%d, dgc=%s): %v", k, dgc, err)
			}
			logits, err := eng.ForwardBatch(eng.activeSession, nextTok, true, false, true)
			if err != nil {
				t.Fatalf("ForwardBatch next(k=%d, dgc=%s): %v", k, dgc, err)
			}
			return append([]float32(nil), logits...)
		}
		l0 := evalAfterCommit("0")
		l1 := evalAfterCommit("1")
		kl, maxDiff, top0, top1 := logitsKL(l0, l1)
		t.Logf("CommitBatch(acceptedK=%d) DGC=0 vs DGC=1: top1=%d/%d KL=%.8f maxDiff=%.3e", k, top0, top1, kl, maxDiff)
		if top0 != top1 || kl > 0 || maxDiff > 0 {
			t.Fatalf("CommitBatch(acceptedK=%d) 0-ULP mismatch: top=%d/%d KL=%.8f maxDiff=%.3e", k, top0, top1, kl, maxDiff)
		}
	}

	// 2. End-to-end 64-token Greedy & Non-Greedy MTP decode exact match (after 1 warmup).
	prompt := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses.", false)
	pToks := eng.Tokenizer.Encode(prompt, true)
	t.Setenv("SINFERENCE_DGC", "0")
	eng.ResetSession(eng.activeSession, false)
	_, _ = eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 16, Sampling: SamplingParams{Temperature: 0}})

	cases := []struct {
		name     string
		sampling SamplingParams
	}{
		{"Greedy", SamplingParams{Temperature: 0}},
		{"NonGreedy_T07_K40", SamplingParams{Temperature: 0.7, TopK: 40, TopP: 0.95, Seed: 42}},
	}
	for _, tc := range cases {
		run := func(dgc string) []int32 {
			t.Setenv("SINFERENCE_DGC", dgc)
			eng.ResetSession(eng.activeSession, false)
			if eng.mtp != nil {
				eng.mtp.Reset()
			}
			res, err := eng.Generate(GenerateRequest{PromptTokens: pToks, MaxTokens: 64, Sampling: tc.sampling})
			if err != nil {
				t.Fatalf("%s(DGC=%s): %v", tc.name, dgc, err)
			}
			return res.Tokens
		}
		toks0 := run("0")
		toks1 := run("1")
		if !reflect.DeepEqual(toks0, toks1) {
			t.Fatalf("%s: DGC=0 vs DGC=1 token mismatch:\n  dgc0=%v\n  dgc1=%v", tc.name, toks0, toks1)
		}
		t.Logf("DGC CommitBatch [%s]: 64/64 tokens 100%% EXACT MATCH (DGC=0 vs DGC=1)", tc.name)
	}
}

// TestIssue25DGCCommitBench measures both isolated 10ns GPU timestamp execution latency of the
// 73 CommitBatch dispatches (Direct cbCommit vs DGC cbCommitDGC) AND end-to-end Decode Before/After profile.
func TestIssue25DGCCommitBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 DGC CommitBatch bench in -short")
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
		Adapt:           DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	if eng.dgcCommit == nil {
		t.Skip("DGC CommitBatch unavailable on this GPU")
	}

	// 1. Isolated 10ns GPU timestamp + CPU wall benchmark of the 73 CommitBatch dispatches (acceptedK=3)
	st := eng.activeSession
	cfg := &eng.Cfg
	eng.ensureDGCCommitSession(st)
	eng.dgcCommit.hK[0] = 3

	qp, err := eng.vkCtx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer eng.vkCtx.DestroyQueryPool(qp)

	cbDirectTS, err := eng.vkCtx.AllocCommandBuffer(eng.cmdPool)
	if err != nil {
		t.Fatal(err)
	}
	cbDGCTS, err := eng.vkCtx.AllocCommandBuffer(eng.cmdPool)
	if err != nil {
		t.Fatal(err)
	}

	const iters = 200
	var directGPUNs, directHostNs float64
	for i := 0; i < iters+20; i++ {
		tH := time.Now()
		if err := eng.vkCtx.BeginCmd(cbDirectTS, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		eng.vkCtx.CmdResetQueries(cbDirectTS, qp, 0, 2)
		eng.vkCtx.CmdWriteTimestamp(cbDirectTS, vk.StageCompute, qp, 0)
		pcPLE := spirv.PLEBatchPushConst{HistAddr: st.pleConvHistBuf.BDA, PendingAddr: st.plePendingBuf.BDA, BatchT: 3}
		eng.vkCtx.CmdBindDispatch(cbDirectTS, eng.pipePLECommit, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), uint32(cfg.HCD/128), 1, 1)
		for l := 0; l < cfg.BlockCount; l++ {
			gIdx := eng.gdnLayerIdx[l]
			if gIdx < 0 {
				continue
			}
			pcConv := spirv.GDNConvBatchPushConst{QKVInAddr: eng.scGDNQKV[gIdx].BDA, HistAddr: st.gdnHistBufs[l].BDA, Channels: uint32(cfg.HCD), BatchT: 3}
			eng.vkCtx.CmdBindDispatch(cbDirectTS, eng.pipeGDNConvCom, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
			var pcCom struct {
				StateAddr uint64
				LogAddr   uint64
				AcceptedK uint32
				Pad       uint32
			}
			pcCom.StateAddr = st.gdnStateBufs[l].BDA
			pcCom.LogAddr = eng.scGDNLog[gIdx].BDA
			pcCom.AcceptedK = 3
			eng.vkCtx.CmdBindDispatch(cbDirectTS, eng.pipeGDNStateCom, unsafe.Pointer(&pcCom), 24, uint32(cfg.SSMTimeRank), 4, 1)
		}
		eng.vkCtx.CmdWriteTimestamp(cbDirectTS, vk.StageCompute, qp, 1)
		if err := eng.vkCtx.EndCmd(cbDirectTS); err != nil {
			t.Fatal(err)
		}
		hostDt := float64(time.Since(tH).Nanoseconds())
		if err := eng.vkCtx.SubmitAndWait(eng.commitQueue, cbDirectTS); err != nil {
			t.Fatal(err)
		}
		if i >= 20 {
			ts, err := eng.vkCtx.GetTimestamps(qp, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			directGPUNs += float64(ts[1]-ts[0]) * float64(eng.vkCtx.Info.TimestampPeriodNS)
			directHostNs += hostDt
		}
	}

	d := eng.dgcCommit
	cmdBytes := uint64(d.numSeqs) * uint64(spirv.DGCCommitStride)
	if err := eng.vkCtx.BeginCmd(cbDGCTS, vk.CmdUsageSimultaneous); err != nil {
		t.Fatal(err)
	}
	eng.vkCtx.CmdResetQueries(cbDGCTS, qp, 0, 2)
	eng.vkCtx.CmdBarrierHostToCompute(cbDGCTS)
	eng.vkCtx.CmdWriteTimestamp(cbDGCTS, vk.StageCompute, qp, 0)
	pcPatch := spirv.DGCPatchCommitKPushConst{CmdBufAddr: d.cmdBuf.BDA, SeqCntAddr: d.seqCntBuf.BDA, KAddr: d.kBuf.BDA, NumSeqs: d.numSeqs}
	eng.vkCtx.CmdBindDispatch(cbDGCTS, d.pipePatchK, unsafe.Pointer(&pcPatch), uint32(unsafe.Sizeof(pcPatch)), 1, 1, 1)
	eng.vkCtx.CmdBarrierComputeToDGC(cbDGCTS)
	eng.vkCtx.CmdExecuteGeneratedCommands(cbDGCTS, false, vk.GeneratedCommandsInfo{
		ExecSet:           d.set.ExecSet,
		Layout:            d.set.CmdLayout,
		IndirectAddr:      d.cmdBuf.BDA,
		IndirectSize:      cmdBytes,
		PreprocessAddr:    d.set.PreBuf.BDA,
		PreprocessSize:    d.set.PreSize,
		MaxSequenceCount:  d.numSeqs,
		SequenceCountAddr: d.seqCntBuf.BDA,
	})
	eng.vkCtx.CmdWriteTimestamp(cbDGCTS, vk.StageCompute, qp, 1)
	if err := eng.vkCtx.EndCmd(cbDGCTS); err != nil {
		t.Fatal(err)
	}

	var dgcGPUNs, dgcHostNs float64
	for i := 0; i < iters+20; i++ {
		tH := time.Now()
		d.hK[0] = 3
		hostDt := float64(time.Since(tH).Nanoseconds())
		if err := eng.vkCtx.SubmitAndWait(eng.commitQueue, cbDGCTS); err != nil {
			t.Fatal(err)
		}
		if i >= 20 {
			ts, err := eng.vkCtx.GetTimestamps(qp, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			dgcGPUNs += float64(ts[1]-ts[0]) * float64(eng.vkCtx.Info.TimestampPeriodNS)
			dgcHostNs += hostDt
		}
	}
	dirGPUUs := directGPUNs / float64(iters) / 1000.0
	dgcGPUUs := dgcGPUNs / float64(iters) / 1000.0
	dirHostUs := directHostNs / float64(iters) / 1000.0
	dgcHostUs := dgcHostNs / float64(iters) / 1000.0
	t.Logf("Isolated 73-dispatch CommitBatch (acceptedK=3): Direct(GPU=%.2f us, HostRec=%.2f us) vs DGC(GPU=%.2f us, HostRec=%.3f us) -> GPU %.2fx faster!",
		dirGPUUs, dirHostUs, dgcGPUUs, dgcHostUs, dirGPUUs/dgcGPUUs)

	// 2. End-to-end Decode Before/After profile (interleaved DGC=0 / DGC=1 / DGC=0 / DGC=1)
	greedy := SamplingParams{Temperature: 0}
	pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
	pCode := tokenizer.FormatChatPrompt("", "Write a clean, idiomatic Go implementation of a thread-safe LRU cache with generics, supporting Get, Put, Delete, and Len methods, with brief inline comments.", false)
	pToksProse := eng.Tokenizer.Encode(pProse, true)
	pToksCode := eng.Tokenizer.Encode(pCode, true)

	// Warm AdaptiveCache so both modes run at identical steady-state VRAM hit rate
	for w := 0; w < 2; w++ {
		eng.ResetSession(eng.activeSession, false)
		_, _ = eng.Generate(GenerateRequest{PromptTokens: pToksProse, MaxTokens: 96, Sampling: greedy})
		eng.ResetSession(eng.activeSession, false)
		_, _ = eng.Generate(GenerateRequest{PromptTokens: pToksCode, MaxTokens: 96, Sampling: greedy})
	}

	for _, dgcVal := range []string{"0", "1", "0", "1"} {
		t.Setenv("SINFERENCE_DGC", dgcVal)
		for _, pc := range []struct {
			name string
			toks []int32
		}{
			{"Prose", pToksProse},
			{"Code ", pToksCode},
		} {
			eng.ResetSession(eng.activeSession, false)
			if eng.mtp != nil {
				eng.mtp.Reset()
			}
			prof := &DecodeProfile{}
			eng.ProfileDecode = prof
			res, err := eng.Generate(GenerateRequest{PromptTokens: pc.toks, MaxTokens: 192, Sampling: greedy})
			eng.ProfileDecode = nil
			if err != nil {
				t.Fatalf("Generate(DGC=%s, %s): %v", dgcVal, pc.name, err)
			}
			n := float64(max(prof.Steps, 1))
			tokS := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
			msWin := res.DecodeMS / n
			comUs := prof.CommitMS * 1000.0 / n
			mtpMS := prof.MTPDraftMS / n
			t.Logf("  DGC=%s | %s | %6.2f tok/s | %5.2f ms/win | Commit=%6.1f us/win | MTP=%.2f ms/win",
				dgcVal, pc.name, tokS, msWin, comUs, mtpMS)
		}
	}
}
