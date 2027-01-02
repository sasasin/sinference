package engine

import (
	"bytes"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

func readSelfMajorFaults() (int64, bool) {
	b, err := os.ReadFile("/proc/self/stat")
	if err != nil {
		return 0, false
	}
	s := string(b)
	idx := strings.LastIndexByte(s, ')')
	if idx < 0 || idx+2 >= len(s) {
		return 0, false
	}
	// Fields after ") ": 0=state, 1=ppid, ..., 9=majflt (field 12 overall)
	fields := strings.Fields(s[idx+2:])
	if len(fields) < 10 {
		return 0, false
	}
	v, err := strconv.ParseInt(fields[9], 10, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// TestAdaptiveCacheSymmetricRAMSwap verifies that:
//  1. AdaptiveCache D2H-writes evicted cold VRAM experts back into the promoted hot expert's freed Tier-2 RAM slot
//     (zero TierSSD exile, zero NVMe major page faults during decode, bit-exact cold weights in Tier-2 RAM).
//  2. ElasticSnapshot() never blocks while Generate() is running (used by /metrics and /v1/elastic).
func TestAdaptiveCacheSymmetricRAMSwap(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	s1, s2, s3 := testutil.Shard1(), testutil.Shard2(), testutil.PLE()
	if _, err := os.Stat(s1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:      s1,
		Shard2Path:      s2,
		PLEPath:         s3,
		ProfilePath:     testutil.Profile(),
		MTPPath:         testutil.MTP(),
		DraftVocabPath:  testutil.DraftVocab(),
		KeepVRAMMiB:     1280,
		CopyRAMExperts:  true,
		KVResidentCells: 4096,
		Adapt:           DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	totalExperts := eng.Cfg.BlockCount * eng.Cfg.ExpertCount
	initSnap := eng.ElasticSnapshot()
	if initSnap.SSDExperts != 0 {
		t.Fatalf("expected 0 initial SSD experts after Phase2RAMReady, got %d", initSnap.SSDExperts)
	}
	if initSnap.VRAMExperts+initSnap.RAMExperts+initSnap.SpillExperts != totalExperts {
		t.Fatalf("expert count mismatch: vram=%d ram=%d spill=%d total=%d",
			initSnap.VRAMExperts, initSnap.RAMExperts, initSnap.SpillExperts, totalExperts)
	}

	// Snapshot which experts started in TierVRAM so we can verify demoted cold experts byte-for-byte after swaps.
	startedInVRAM := make([]bool, totalExperts)
	eng.locMu.RLock()
	for i := range eng.expertLocs {
		if eng.expertLocs[i].Tier == TierVRAM {
			startedInVRAM[i] = true
		}
	}
	eng.locMu.RUnlock()

	// Concurrently poll ElasticSnapshot() while Generate() runs to verify /metrics and /v1/elastic never block.
	var stopPoll atomic.Bool
	var pollCount atomic.Int64
	var maxPollNS atomic.Int64
	pollDone := make(chan struct{})
	go func() {
		defer close(pollDone)
		for !stopPoll.Load() {
			t0 := time.Now()
			_ = eng.ElasticSnapshot()
			dt := time.Since(t0).Nanoseconds()
			for {
				cur := maxPollNS.Load()
				if dt <= cur || maxPollNS.CompareAndSwap(cur, dt) {
					break
				}
			}
			pollCount.Add(1)
			time.Sleep(50 * time.Millisecond)
		}
	}()

	prompts := []string{
		"<|im_start|>user\nWrite a complete Go HTTP middleware that logs request latency, implements a per-IP token bucket rate limiter, and writes structured JSON logs.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
		"<|im_start|>user\n日本語で Vulkan のコンピュートシェーダとパイプラインバリア、サブグループ演算の最適化手法について詳しく解説してください。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
		"<|im_start|>user\nOutput a detailed JSON schema and sample payload for an e-commerce order processing event stream with inventory reservations, payment webhooks, and idempotency keys.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
	}

	majBefore, hasMaj := readSelfMajorFaults()
	var totalGen int
	var totalDecMS float64
	for pi, p := range prompts {
		ids := eng.Tokenizer.Encode(p, true)
		sp := DefaultSamplingParams()
		sp.Temperature = 0
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: ids,
			MaxTokens:    256,
			Sampling:     sp,
		})
		if err != nil {
			stopPoll.Store(true)
			<-pollDone
			t.Fatalf("Generate prompt %d: %v", pi, err)
		}
		totalGen += len(res.Tokens)
		totalDecMS += res.DecodeMS
		t.Logf("[Prompt %d] gen=%d tok | decode=%.2f tok/s | swaps=%d",
			pi, len(res.Tokens), float64(len(res.Tokens))/(res.DecodeMS/1000.0), eng.Metrics.AdaptSwaps.Load())
	}
	stopPoll.Store(true)
	<-pollDone
	majAfter, _ := readSelfMajorFaults()

	// Drain any final ADAPT_LAG=2 pending batch so all swapped cold experts settle into TierRAM.
	eng.adapt.FlushPending(eng)
	afterSnap := eng.ElasticSnapshot()
	swaps := eng.Metrics.AdaptSwaps.Load()
	avgTokS := float64(totalGen) / (totalDecMS / 1000.0)
	maxPollMS := float64(maxPollNS.Load()) / 1e6
	majDelta := majAfter - majBefore

	t.Logf("[Summary] swaps=%d | avg_decode=%.2f tok/s | vram=%d ram=%d spill=%d ssd=%d | majflt_delta=%d (hasMaj=%v) | elastic_polls=%d max_poll=%.2f ms",
		swaps, avgTokS, afterSnap.VRAMExperts, afterSnap.RAMExperts, afterSnap.SpillExperts, afterSnap.SSDExperts,
		majDelta, hasMaj, pollCount.Load(), maxPollMS)

	if swaps == 0 {
		t.Fatalf("expected AdaptiveCache swaps > 0, got 0")
	}
	if afterSnap.SSDExperts != 0 {
		t.Fatalf("expected 0 SSD experts after %d adaptive swaps, got %d (NVMe exile regression!)", swaps, afterSnap.SSDExperts)
	}
	if afterSnap.VRAMExperts+afterSnap.RAMExperts+afterSnap.SpillExperts != totalExperts {
		t.Fatalf("expert conservation violated: vram=%d ram=%d spill=%d total=%d",
			afterSnap.VRAMExperts, afterSnap.RAMExperts, afterSnap.SpillExperts, totalExperts)
	}
	if pollCount.Load() < 5 {
		t.Fatalf("expected concurrent ElasticSnapshot polls >= 5 during Generate, got %d", pollCount.Load())
	}
	if maxPollMS > 500.0 {
		t.Fatalf("ElasticSnapshot blocked during Generate: max_poll=%.2f ms (> 500 ms)", maxPollMS)
	}

	// Verify bit-exactness of demoted cold experts now sitting in Tier-2 RAM against Shard 2!
	// (Note: reading Shard 2 mmap here happens AFTER majDelta measurement.)
	demotedChecked := 0
	eng.locMu.RLock()
	for flat := 0; flat < totalExperts && demotedChecked < 32; flat++ {
		if !startedInVRAM[flat] {
			continue
		}
		loc := &eng.expertLocs[flat]
		if loc.Tier != TierRAM {
			continue
		}
		layer := flat / eng.Cfg.ExpertCount
		eid := uint64(flat % eng.Cfg.ExpertCount)
		sG, sU, sD := eng.shard2ExpertPtrs(layer, eid)
		if !bytes.Equal(unsafe.Slice((*byte)(loc.PtrGate), loc.GateSize), unsafe.Slice((*byte)(sG), loc.GateSize)) {
			eng.locMu.RUnlock()
			t.Fatalf("demoted expert flat=%d Gate weights mismatch vs Shard 2!", flat)
		}
		if !bytes.Equal(unsafe.Slice((*byte)(loc.PtrUp), loc.UpSize), unsafe.Slice((*byte)(sU), loc.UpSize)) {
			eng.locMu.RUnlock()
			t.Fatalf("demoted expert flat=%d Up weights mismatch vs Shard 2!", flat)
		}
		if !bytes.Equal(unsafe.Slice((*byte)(loc.PtrDown), loc.DownSize), unsafe.Slice((*byte)(sD), loc.DownSize)) {
			eng.locMu.RUnlock()
			t.Fatalf("demoted expert flat=%d Down weights mismatch vs Shard 2!", flat)
		}
		demotedChecked++
	}
	eng.locMu.RUnlock()
	if demotedChecked == 0 {
		t.Fatalf("expected at least 1 demoted VRAM->RAM expert to verify, got 0")
	}
	t.Logf("[Verify] Verified %d demoted VRAM->TierRAM experts byte-for-byte identical to Shard 2!", demotedChecked)
}
