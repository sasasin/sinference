package engine

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// TestIssue17LongCtxPrefillProfileBench profiles Prefill across 0 .. 960K (~1M) context tiers:
//   - Tier 1 (<=32K):     0, 14K
//   - Tier 2 (32K..256K): 36K, 128K, 240K
//   - Tier 3 (256K..1M):  260K (just past 256K cliff!), 512K, 960K
// Measures BOTH bulk (+18K = 18,432 tok) and incremental (+2K = 2,048 tok) continuations,
// plus 10ns GPUProfiler breakdowns at 0, 128K, 260K, and 960K.
func TestIssue17LongCtxPrefillProfileBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Issue #17 long-context prefill benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	kvQuant := strings.TrimSpace(os.Getenv("SINFERENCE_KV_QUANT"))
	if kvQuant == "" {
		kvQuant = "int8"
	}
	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		KeepVRAMMiB:        5120,
		CopyRAMExperts:     os.Getenv("SINFERENCE_BENCH_COPY_RAM") == "1",
		KVResidentCells:    32768,
		KVQuant:            kvQuant,
		MaxContextLength:   1048576, // 1M YaRN context
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	snap0 := eng.ElasticSnapshot()
	t.Logf("[Issue17 Env] kvQuant=%s maxCtx=%d kvRes=%d VRAM=%d exp (%d/%d segs, free=%dMiB) RAM=%d exp (avail=%dMiB)",
		eng.kvQuant.String(), eng.maxCtx, eng.kvResCells, snap0.VRAMExperts, snap0.VRAMSegs, snap0.VRAMMaxSegs,
		snap0.VRAMFreeBytes>>20, snap0.RAMExperts, snap0.RAMAvailBytes>>20)

	paragraphs := []string{
		"In modern GPU inference engines, Vulkan compute pipelines use Wave32 subgroup reductions and cooperative matrix instructions to saturate GDDR6 memory bandwidth across long context windows.\n",
		"Paged KV caches split attention histories into four-token pages so that hot working sets reside in device-local VRAM while cold archival pages stream asynchronously from host-cached SysRAM GTT.\n",
		"Sparse block indexers project queries and mean-pooled keys into a compact subspace, scoring candidate pages with symmetric INT8 dot products and selecting top-512 blocks for grouped-query attention.\n",
		"Mixture-of-Experts prefill chunks group tokens by routed expert IDs to achieve high arithmetic intensity during quantized matrix multiplication while overlapping PCIe expert streaming.\n",
		"Rotary position embeddings with YaRN frequency interpolation maintain short-range phase resolution while extending attention span smoothly from 256K up to one million tokens.\n",
		"Asynchronous transfer queues prefetch upcoming layer prefixes into a shared GDDR6 staging buffer while compute queues execute preceding state-space layers concurrently.\n",
	}
	var sb strings.Builder
	for i := 0; i < 600; i++ {
		sb.WriteString(fmt.Sprintf("[Doc %04d] ", i))
		sb.WriteString(paragraphs[i%len(paragraphs)])
	}
	baseToks := eng.Tokenizer.Encode(sb.String(), true)
	makeToks := func(n int, salt int) []int32 {
		out := make([]int32, 0, n)
		off := (salt * 137) % len(baseToks)
		for len(out) < n {
			rem := n - len(out)
			avail := len(baseToks) - off
			if avail > rem {
				avail = rem
			}
			out = append(out, baseToks[off:off+avail]...)
			off = 0
		}
		return out
	}

	st := eng.activeSession
	// Warmup GPU clocks & lazy Prefill pipelines
	eng.ResetSession(st, false)
	if _, err := eng.PrefillChunk(st, makeToks(2048, 0), true, false); err != nil {
		t.Fatalf("warmup prefill: %v", err)
	}

	gp, err := NewGPUProfiler(eng.hsaCtx, 65536)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()

	targets := []int{0, 14336, 36864, 131072, 245760, 266240, 524288, 983040}
	if env := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE17_LENS")); env != "" {
		targets = nil
		for _, s := range strings.Split(env, ",") {
			var v int
			if _, err := fmt.Sscanf(strings.TrimSpace(s), "%d", &v); err == nil && v >= 0 {
				targets = append(targets, v)
			}
		}
	}

	gpuProfTargets := map[int]bool{0: true, 131072: true, 266240: true, 983040: true}

	// Build/advance session to prefixLen cleanly (real prefill for <= 36K; 16K real seed + extend for >= 128K).
	// When rolling back within an already-extended session (e.g. +18K -> +2K / GPUProf at same prefixLen),
	// truncate logical Pos/KV/indexer state in O(1) to avoid re-copying 12 GiB of SysRAM GTT!
	seeded16K := false
	rollbackLogicalPos := func(targetPos int) {
		kd := eng.Cfg.IdxKeyDim
		targetB := targetPos / eng.Cfg.CompressRatio
		for l := 0; l < eng.Cfg.BlockCount; l++ {
			if !eng.layers[l].isQSA {
				continue
			}
			if st.kvLayers[l] != nil {
				if eng.kvQuant.IsSealKV() && l < len(st.sealLayers) && st.sealLayers[l] != nil {
					newSealed := 128
					if targetPos >= 128+256+16 {
						newSealed = ((targetPos - 256) / 16) * 16
					}
					st.sealLayers[l].sealedEnd = newSealed
					st.kvLayers[l].RollbackToPos(newSealed)
				} else {
					st.kvLayers[l].RollbackToPos(targetPos)
				}
			}
			if len(st.idxPooled[l]) > targetB*kd {
				st.idxPooled[l] = st.idxPooled[l][:targetB*kd]
			}
			if len(st.idxPooledS8[l]) > targetB*kd {
				st.idxPooledS8[l] = st.idxPooledS8[l][:targetB*kd]
			}
			if len(st.idxPooledSc[l]) > targetB {
				st.idxPooledSc[l] = st.idxPooledSc[l][:targetB]
			}
			if l < len(st.idxPoolS8Synced) && st.idxPoolS8Synced[l] > targetB {
				st.idxPoolS8Synced[l] = targetB
			}
			st.idxKRaw[l].ResetAt(targetPos)
		}
		if len(st.Tokens) > targetPos {
			st.Tokens = st.Tokens[:targetPos]
		}
		st.Pos = targetPos
	}
	seedToPrefix := func(prefixLen int) {
		if prefixLen == 0 {
			eng.ResetSession(st, false)
			seeded16K = false
			return
		}
		if prefixLen <= 40960 {
			eng.ResetSession(st, false)
			seeded16K = false
			if _, err := eng.PrefillChunk(st, makeToks(prefixLen, 1), false, false); err != nil {
				t.Fatalf("seed real prefill(%d): %v", prefixLen, err)
			}
			return
		}
		if !seeded16K {
			eng.ResetSession(st, false)
			if _, err := eng.PrefillChunk(st, makeToks(16384, 2), false, false); err != nil {
				t.Fatalf("seed 16K prefill: %v", err)
			}
			seeded16K = true
		}
		if st.Pos > prefixLen {
			rollbackLogicalPos(prefixLen)
		}
		extendSessionToPos(t, eng, st, prefixLen)
	}

	runMeasure := func(label string, prefixLen, addToks int, withGPUProf bool) {
		seedToPrefix(prefixLen)
		// Ensure we don't exceed MaxContextLength (1,048,576)
		if st.Pos+addToks > eng.maxCtx {
			addToks = ((eng.maxCtx - st.Pos) / 4) * 4
		}
		toks := makeToks(addToks, prefixLen/1024+addToks)
		prof := &PrefillProfile{}
		eng.ProfilePrefill = prof
		t0 := time.Now()
		_, err := eng.PrefillChunk(st, toks, true, false)
		dt := time.Since(t0)
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("%s (%d + %d): %v", label, prefixLen, addToks, err)
		}
		wallMS := float64(dt.Microseconds()) / 1000.0
		tps := float64(addToks) / dt.Seconds()
		wsMaxT := 0
		qsaBatch := 0
		if eng.pf != nil && eng.pf.ws != nil {
			wsMaxT = eng.pf.ws.MaxTokens()
			qsaBatch = eng.pf.ws.QSAScoreBatchTokens()
		}
		snap := eng.ElasticSnapshot()
		t.Logf("[CLEAN %-14s %4dK+%2dK] %7.1f ms -> %7.1f tok/s | chunks=%d wsMaxT=%d qsaBatch=%d vramFree=%dMiB sysAvail=%dMiB | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QIdx=%.1f Rtr=%.1f MoE=%.1f LM=%.1f ms",
			label, prefixLen/1024, addToks/1024, wallMS, tps, prof.Chunks, wsMaxT, qsaBatch,
			snap.VRAMFreeBytes>>20, snap.RAMAvailBytes>>20,
			prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)

		if withGPUProf {
			// Roll back / re-seed to identical prefixLen for 10ns GPUProfiler run
			seedToPrefix(prefixLen)
			eng.AttachGPUProfiler(gp)
			gp.Reset()
			t1 := time.Now()
			_, err := eng.PrefillChunk(st, toks, true, false)
			gpWall := float64(time.Since(t1).Microseconds()) / 1000.0
			eng.AttachGPUProfiler(nil)
			if err != nil {
				t.Fatalf("gpuprof %s: %v", label, err)
			}
			gp.SetWallMS(gpWall)
			t.Logf("\n%s", gp.FormatSummary(fmt.Sprintf("Prefill %dK + %dK (%d tok)", prefixLen/1024, addToks/1024, addToks), 22))
		}
	}

	for _, prefixLen := range targets {
		label := fmt.Sprintf("P%dK", prefixLen/1024)
		t.Logf("==================== Prefill Prefix Target: %dK (%d tokens) ====================", prefixLen/1024, prefixLen)
		// 1. Bulk continuation (+18K = 18,432 tok)
		runMeasure(label+"-bulk18K", prefixLen, 18432, gpuProfTargets[prefixLen])
		// 2. Incremental chat/agent continuation (+2K = 2,048 tok)
		runMeasure(label+"-incr2K", prefixLen, 2048, false)
	}
}
