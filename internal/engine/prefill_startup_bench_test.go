package engine

import (
	"os"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/testutil"
)

// TestPrefillStartup0To128KBench measures cold-start Prefill throughput & fixed-overhead breakdown
// across 2K..128K using the exact elastic server configuration (KeepVRAMMiB=1280, SysRAMKeep=4096,
// BF16 PLE, MTP IQ4_NL, MaxContextLength=1M) including reclaimAutoSpilledPrefillVRAM().
func TestPrefillStartup0To128KBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 0..128K prefill startup benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	plePath := "./models/engram/Qwen3.8-Flash-Next-engram-BF16.gguf_file"
	if _, err := os.Stat(plePath); err != nil {
		plePath = "../../models/engram/Qwen3.8-Flash-Next-engram-BF16.gguf_file"
	}
	if _, err := os.Stat(plePath); err != nil {
		plePath = testPLE
	}

	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              plePath,
		ProfilePath:          testProfile,
		MTPPath:              testMTP,
		KeepVRAMMiB:          1280,
		ElasticSysRAMKeepMiB: 4096,
		KVResidentCells:      32768,
		KVQuant:              testutil.BenchKVQuant(),
		MaxContextLength:     1048576,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Wait for Phase 2 RAM complement experts to finish loading so 2K..128K are measured in steady server state.
	for !eng.Metrics.Phase2RAMReady.Load() {
		time.Sleep(50 * time.Millisecond)
	}
	snap0 := eng.ElasticSnapshot()
	t.Logf("[Env] kvQuant=%s PLE=%s (%s) VRAM=%d exp (%d/%d segs, free=%dMiB) RAM=%d exp (avail=%dMiB)",
		eng.kvQuant.String(), plePath, eng.PLEType(), snap0.VRAMExperts, snap0.VRAMSegs, snap0.VRAMMaxSegs,
		snap0.VRAMFreeBytes>>20, snap0.RAMExperts, snap0.RAMAvailBytes>>20)

	// Build a high-entropy token stream (like llama-benchy's random vocabulary prompts) so BF16 PLE
	// O_DIRECT reads exercise realistic ~1.0s / 16K unique n-gram rows instead of repeating a tiny vocab.
	vocabLim := eng.Cfg.VocabSize
	if vocabLim > 120000 {
		vocabLim = 120000
	}
	makeToks := func(n, salt int) []int32 {
		out := make([]int32, n)
		rng := uint64(0x9e3779b97f4a7c15) ^ uint64(salt+1)*0xbf58476d1ce4e5b9
		for i := 0; i < n; i++ {
			rng ^= rng << 13
			rng ^= rng >> 7
			rng ^= rng << 17
			// Stay in normal printable token ID range [1000 .. vocabLim-1000]
			out[i] = int32(1000 + rng%uint64(vocabLim-2000))
		}
		return out
	}

	st := eng.activeSession
	// Warm up lazy Prefill SPIR-V pipeline compilation (same as server warmup)
	eng.ResetSession(st, false)
	if _, err := eng.PrefillChunk(st, makeToks(2048, 0), true, false); err != nil {
		t.Fatalf("warmup: %v", err)
	}
	eng.reclaimAutoSpilledPrefillVRAM(st.Pos)

	lengths := []int{2048, 8192, 16384, 32768, 65536, 131072}
	for idx, n := range lengths {
		eng.ResetSession(st, false)
		toks := makeToks(n, idx+1)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof

		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks, true, false)
		pfMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("PrefillChunk(%d): %v", n, err)
		}
		tR := time.Now()
		eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
		reclMS := float64(time.Since(tR).Microseconds()) / 1000.0
		eng.ProfilePrefill = nil

		totMS := pfMS + reclMS
		wsMax := 0
		ringSlots := 0
		if eng.pf != nil {
			if eng.pf.ws != nil {
				wsMax = eng.pf.ws.MaxTokens()
			}
			if eng.pf.ring != nil {
				ringSlots = eng.pf.ring.NumSlots()
			}
		}
		snap := eng.ElasticSnapshot()
		t.Logf("[Prefill %6d tok] pf=%7.1fms (%6.1f t/s) + recl=%6.1fms => TTFT=%7.1fms (%6.1f t/s) | ch=%2d spill=%d ready=%6.1fms PLE=%6.1fms GDN=%7.1fms QSA=%7.1fms MoE=%7.1fms | postWS=%d ring=%d free=%dMiB vSegs=%d",
			n, pfMS, float64(n)/(pfMS/1000.0), reclMS, totMS, float64(n)/(totMS/1000.0),
			prof.Chunks, prof.SpillSegs, prof.ReadyMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.MoEMS,
			wsMax, ringSlots, snap.VRAMFreeBytes>>20, snap.VRAMSegs)
	}
}
