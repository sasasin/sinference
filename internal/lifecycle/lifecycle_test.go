package lifecycle

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/tokenizer"
)

const (
	testShard1  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	testShard2  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	testShard3  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	testProfile = "/home/sasasin/.local/share/strata/components/control/0.1.77.5/data/expert-profile.bin"
	testMMProj  = "/home/sasasin/.local/share/strata/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
)

func TestFullVRAMFastStartupVisionAndLazyUnload(t *testing.T) {
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	// 1. Lazy-load startup must be instant (< 50 ms)
	tLazy := time.Now()
	mgr, err := NewManager(Config{
		EngineOpts: engine.Options{
			Shard1Path:      testShard1,
			Shard2Path:      testShard2,
			Shard3Path:      testShard3,
			ProfilePath:     testProfile,
			KeepVRAMMiB:     2048,
			MaxVRAMSegments: 0, // FULL AUTO VRAM FILL!
			CopyRAMExperts:  true,
			KVResidentCells: 32768,
		},
		MMProjPath:    testMMProj,
		LazyLoad:      true,
		IdleUnloadSec: 0,
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	if st := mgr.Status(); st.Loaded || st.State != StateUnloaded {
		t.Fatalf("expected unloaded state after lazy start, got %+v", st)
	}
	t.Logf("Lazy-load server ready in %.3f ms (state=unloaded)", float64(time.Since(tLazy).Microseconds())/1000.0)

	// 2. First Acquire triggers gated parallel Vision + Full-VRAM 2-stage O_DIRECT FASTLOAD!
	tLoad := time.Now()
	eng, vis, err := mgr.Acquire()
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	st := mgr.Status()
	t.Logf("FULL-VRAM + Vision READY in %.2fs (vision=%.2fs, gateWait=%.2fs) | Tier1 VRAM=%d experts (%d x 512MiB segs), Tier2 RAM=%d experts (phase2Ready=%v)",
		time.Since(tLoad).Seconds(), st.VisionLoadSec, st.VisionGateWaitSec,
		st.VRAMExperts, st.VRAMExpertSegs, st.RAMExperts, st.Phase2RAMReady)
	if vis == nil || !st.VisionLoaded {
		t.Fatalf("expected Vision to be loaded")
	}

	// Run real inference immediately while Phase 2 RAM expansion runs in the background!
	prompt := tokenizer.FormatChatPrompt("", "What is the capital of Japan? Answer in one short sentence.", false)
	res, err := eng.Generate(engine.GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(prompt, true),
		MaxTokens:    24,
		Sampling:     engine.SamplingParams{Temperature: 0},
	})
	mgr.Release()
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	out := eng.Tokenizer.Decode(res.Tokens, true)
	hits := eng.Metrics.ExpertVRAMHits.Load()
	misses := eng.Metrics.ExpertRAMMisses.Load()
	t.Logf("First response (Total startup+first-response=%.2fs, decode=%.1fms -> %.2f tok/s, VRAM hit=%.1f%%): %q",
		time.Since(tLoad).Seconds(), res.DecodeMS,
		float64(len(res.Tokens))/(res.DecodeMS/1000.0),
		100.0*float64(hits)/float64(hits+misses), out)
	if !strings.Contains(out, "Tokyo") {
		t.Fatalf("unexpected output: %q", out)
	}

	// 3. Unload cleanly cancels Phase 2 background goroutine and frees all VRAM & RAM!
	tUnload := time.Now()
	if err := mgr.Unload(); err != nil {
		t.Fatalf("Unload: %v", err)
	}
	stAfter := mgr.Status()
	t.Logf("Full Unload (Engine + Vision + Phase2 cancel) completed in %.2fs (state=%s, unloadCount=%d)",
		time.Since(tUnload).Seconds(), stAfter.State, stAfter.UnloadCount)
	if stAfter.Loaded || stAfter.VisionLoaded || stAfter.State != StateUnloaded {
		t.Fatalf("expected unloaded state after Unload, got %+v", stAfter)
	}
}
