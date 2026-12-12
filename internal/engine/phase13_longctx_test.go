package engine

import (
	"os"
	"strings"
	"testing"
	"time"
)

// TestPhase13LongCtxPrefillBenchmark measures uninstrumented Empty 18K, 128K Bulk (131,072 tok),
// and 146K+18K (149,504 prefix + 18,432 continuation) Prefill speeds on R9700,
// plus a 10ns GPU dispatch breakdown of the 146K+18K continuation chunk.
func TestPhase13LongCtxPrefillBenchmark(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 128K/146K+18K prefill benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		Shard3Path:         testShard3,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		KeepVRAMMiB:        5120,
		CopyRAMExperts:     false,
		KVResidentCells:    32768,
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	t.Logf("Phase 13 LongCtx Env: VRAM=%d experts (%d segs), RAM=%d experts, KVResident=%d",
		eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs, eng.Metrics.RAMExpertCount, eng.kvResCells)

	base := "In modern large language model inference engines, Mixture-of-Experts architectures combine sparse routing with dense state-space and grouped-query attention layers across long contexts. "
	allToks := eng.Tokenizer.Encode(strings.Repeat(base, 1200), true)
	makeToks := func(n int) []int32 {
		out := make([]int32, 0, n)
		for len(out) < n {
			need := n - len(out)
			if need > len(allToks) {
				out = append(out, allToks...)
			} else {
				out = append(out, allToks[:need]...)
			}
		}
		return out
	}

	st := eng.activeSession

	// Warmup clocks & lazy Prefill state
	eng.ResetSession(st, false)
	if _, err := eng.PrefillChunk(st, makeToks(2048), true, false); err != nil {
		t.Fatalf("warmup prefill: %v", err)
	}

	// 1. Clean Empty 18K (18,432 tok) — Target >= 6,000 tok/s
	{
		toks18k := makeToks(18432)
		eng.ResetSession(st, false)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks18k, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("Empty 18K: %v", err)
		}
		tps := float64(len(toks18k)) / dt.Seconds()
		t.Logf("[CLEAN] Empty  18K ( 18432 tok): %7.1f ms -> %7.1f tok/s | chunks=%d Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			float64(dt.Microseconds())/1000.0, tps, prof.Chunks,
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	}

	// 2. Clean 128K Bulk (131,072 tok) — Target >= 5,700 tok/s
	{
		toks128k := makeToks(131072)
		eng.ResetSession(st, false)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks128k, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("128K Bulk: %v", err)
		}
		tps := float64(len(toks128k)) / dt.Seconds()
		t.Logf("[CLEAN] Bulk  128K (131072 tok): %7.1f ms -> %7.1f tok/s | chunks=%d Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			float64(dt.Microseconds())/1000.0, tps, prof.Chunks,
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	}

	// 3. Clean 146K + 18K (continue from 128K -> +18K = 146K, then measure +18K continuation!) — Target >= 5,500 tok/s
	{
		// Advance st.Pos from 131,072 -> 149,504 (+18,432)
		if _, err := eng.PrefillChunk(st, makeToks(18432), false, false); err != nil {
			t.Fatalf("advance to 146K: %v", err)
		}
		if st.Pos != 149504 {
			t.Fatalf("expected Pos=149504, got %d", st.Pos)
		}

		toksCont := makeToks(18432)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toksCont, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("146K+18K: %v", err)
		}
		tps := float64(len(toksCont)) / dt.Seconds()
		t.Logf("[CLEAN] 146K + 18K ( 18432 tok): %7.1f ms -> %7.1f tok/s | pos=%d chunks=%d Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
			float64(dt.Microseconds())/1000.0, tps, st.Pos, prof.Chunks,
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	}

	// 4. 10ns GPU Dispatch Profile of a 164K+18K chunk so we see exact QSA_Score / QSA_Attn / MoE breakdown!
	{
		gp, err := NewGPUProfiler(eng.vkCtx, 32768)
		if err != nil {
			t.Fatalf("NewGPUProfiler: %v", err)
		}
		defer gp.Close()
		eng.AttachGPUProfiler(gp)
		defer eng.AttachGPUProfiler(nil)
		gp.Reset()
		t0 := time.Now()
		_, err = eng.PrefillChunk(st, makeToks(18432), true, false)
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("profiled 164K+18K: %v", err)
		}
		gp.SetWallMS(wallMS)
		t.Logf("\n%s", gp.FormatSummary("Prefill 164K+18K (18432 tok)", 25))
	}
}
