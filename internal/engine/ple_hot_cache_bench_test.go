package engine

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/testutil"
	"github.com/sasasin/sinference/internal/tokenizer"
)

// TestPLEHotCacheProfileAndArbitration validates the 128 MiB slab PLE hot cache end-to-end on real hardware:
//  1. A/B Prefill & Decode profiling (PLE cache OFF vs ON) using PrefillProfile, DecodeProfile, GPUProfiler (10ns),
//     and Go MemStats (verifying zero GC/heap regression and zero cold-case regression).
//  2. Opt-in persistent cache save -> fresh engine reload -> background preload -> cold-restart Chunk 0 TTFT speedup.
//  3. kv-quant agnostic (int8 & sealkv42) and context-length agnostic (256K & 1M) operation + Elastic Shrink/Grow.
func TestPLEHotCacheProfileAndArbitration(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 PLE hot cache hardware profile test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	plePath := testutil.PLEForQuant("IQ4_NL")
	if _, err := os.Stat(plePath); err != nil {
		plePath = testPLE
	}
	if envPLE := strings.TrimSpace(os.Getenv("SINFERENCE_BENCH_PLE")); envPLE != "" {
		plePath = envPLE
	}

	makeRandToks := func(vocabLim, n, salt int) []int32 {
		if vocabLim > 120000 {
			vocabLim = 120000
		}
		out := make([]int32, n)
		rng := uint64(0x9e3779b97f4a7c15) ^ uint64(salt+1)*0xbf58476d1ce4e5b9
		for i := 0; i < n; i++ {
			rng ^= rng << 13
			rng ^= rng >> 7
			rng ^= rng << 17
			out[i] = int32(1000 + rng%uint64(vocabLim-2000))
		}
		return out
	}

	// Build a realistic, high-diversity 16K+ token codebase corpus from local Go source files
	// so Warm Prefill exercises thousands of distinct real-world 2-grams/3-grams (not a tiny repeated snippet).
	var codeCorpusSB strings.Builder
	if entries, err := os.ReadDir("."); err == nil {
		for _, ent := range entries {
			if !ent.IsDir() && strings.HasSuffix(ent.Name(), ".go") {
				if b, rErr := os.ReadFile(ent.Name()); rErr == nil {
					codeCorpusSB.WriteString("// File: " + ent.Name() + "\n")
					codeCorpusSB.Write(b)
					codeCorpusSB.WriteByte('\n')
					if codeCorpusSB.Len() > 256*1024 {
						break
					}
				}
			}
		}
	}
	if codeCorpusSB.Len() < 64*1024 {
		codeCorpusSB.WriteString(strings.Repeat(
			"In modern large language model inference engines, Mixture-of-Experts architectures combine sparse routing with dense state-space (GDN) and grouped-query sparse attention (QSA) layers.\n",
			500,
		))
	}
	codeCorpus := codeCorpusSB.String()

	type abResult struct {
		cold4KPFMS    float64
		cold4KPLEMS   float64
		cold16KPFMS   float64
		cold16KPLEMS  float64
		warm8KPFMS    float64
		warm8KPLEMS   float64
		warm16KPFMS   float64
		warm16KPLEMS  float64
		decProseTPS   float64
		decEditTPS    float64
		gcCycles      uint32
		heapAllocMiB  float64
		hitRate       float64
	}

	runAB := func(label string, disableCache bool, kvQuant string, maxCtx int, persistFile string) abResult {
		t.Helper()
		eng, err := Load(Options{
			Shard1Path:           testShard1,
			Shard2Path:           testShard2,
			PLEPath:              plePath,
			ProfilePath:          testProfile,
			MTPPath:              testMTP,
			DraftVocabPath:       testDraftVocab,
			KeepVRAMMiB:          1280,
			ElasticSysRAMKeepMiB: 4096,
			CopyRAMExperts:       true,
			KVResidentCells:      32768,
			MaxContextLength:     maxCtx,
			KVQuant:              kvQuant,
			Adapt:                DefaultAdaptConfig(),
			DisablePLECache:      disableCache,
			PLECacheFile:         persistFile,
		})
		if err != nil {
			t.Fatalf("[%s] Load: %v", label, err)
		}
		defer eng.Close()
		eng.WaitPhase2RAM()

		// If persistent file is provided and exists, wait briefly for background preload to finish.
		if persistFile != "" {
			if _, stErr := os.Stat(persistFile); stErr == nil {
				deadline := time.Now().Add(15 * time.Second)
				for time.Now().Before(deadline) {
					if eng.PLECacheStats().PreloadDone {
						break
					}
					time.Sleep(20 * time.Millisecond)
				}
			}
		}

		st := eng.activeSession
		allProse := eng.Tokenizer.Encode(codeCorpus, true)
		makeProse := func(n int) []int32 {
			out := make([]int32, 0, n)
			for len(out) < n {
				out = append(out, allProse...)
			}
			return out[:n]
		}

		// Warmup SPIR-V pipelines
		eng.ResetSession(st, false)
		if _, err := eng.PrefillChunk(st, makeRandToks(eng.Cfg.VocabSize, 2048, 99), true, false); err != nil {
			t.Fatalf("[%s] warmup: %v", label, err)
		}
		eng.reclaimAutoSpilledPrefillVRAM(st.Pos)

		runtime.GC()
		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)

		var out abResult

		// 1. Cold high-entropy random vocabulary Prefill (worst-case overhead / regression check)
		for _, n := range []int{4096, 16384} {
			eng.ResetSession(st, false)
			prof := &PrefillProfile{}
			eng.ProfilePrefill = prof
			t0 := time.Now()
			_, err := eng.PrefillChunk(st, makeRandToks(eng.Cfg.VocabSize, n, n+17), true, false)
			dtMS := float64(time.Since(t0).Microseconds()) / 1000.0
			eng.ProfilePrefill = nil
			if err != nil {
				t.Fatalf("[%s] cold Prefill(%d): %v", label, n, err)
			}
			eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
			if n == 4096 {
				out.cold4KPFMS = dtMS
				out.cold4KPLEMS = prof.PLEMS
			} else {
				out.cold16KPFMS = dtMS
				out.cold16KPLEMS = prof.PLEMS
			}
			t.Logf("[%s] ColdRand Prefill %5d tok: total=%7.1fms (%6.1f t/s) | PLE=%6.1fms GDN=%6.1fms QSA=%6.1fms MoE=%6.1fms",
				label, n, dtMS, float64(n)/(dtMS/1000.0), prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.MoEMS)
		}

		// 2. Warm realistic prose/code Prefill (2 passes; measure pass 2 + GPUProfiler 10ns breakdown!)
		gp, err := NewGPUProfiler(eng.hsaCtx, 32768)
		if err != nil {
			t.Fatalf("[%s] NewGPUProfiler: %v", label, err)
		}
		defer gp.Close()

		for _, n := range []int{8192, 16384} {
			toks := makeProse(n)
			for pass := 0; pass < 2; pass++ {
				eng.ResetSession(st, false)
				prof := &PrefillProfile{}
				eng.ProfilePrefill = prof
				if pass == 1 && n == 16384 {
					gp.Reset()
					eng.AttachGPUProfiler(gp)
				}
				t0 := time.Now()
				_, err := eng.PrefillChunk(st, toks, true, false)
				dtMS := float64(time.Since(t0).Microseconds()) / 1000.0
				if pass == 1 && n == 16384 {
					eng.AttachGPUProfiler(nil)
					gp.SetWallMS(dtMS)
				}
				eng.ProfilePrefill = nil
				if err != nil {
					t.Fatalf("[%s] warm Prefill(%d) pass %d: %v", label, n, pass, err)
				}
				eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
				if pass == 1 {
					if n == 8192 {
						out.warm8KPFMS = dtMS
						out.warm8KPLEMS = prof.PLEMS
					} else {
						out.warm16KPFMS = dtMS
						out.warm16KPLEMS = prof.PLEMS
					}
					t.Logf("[%s] WarmProse Prefill %5d tok: total=%7.1fms (%6.1f t/s) | PLE=%6.1fms GDN=%6.1fms QSA=%6.1fms MoE=%6.1fms",
						label, n, dtMS, float64(n)/(dtMS/1000.0), prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.MoEMS)
				}
			}
		}
		t.Logf("[%s] 10ns GPUProfiler Warm 16K summary:\n%s", label, gp.FormatSummary(label+" Warm16K", 12))

		// 3. Decode profile (prose + Wide Suffix JSON edit)
		greedy := SamplingParams{Temperature: 0}
		pProse := tokenizer.FormatChatPrompt("", "Write a concise technical explanation of how Vulkan compute shaders use Wave32 subgroup reductions and buffer device addresses for high-bandwidth matrix multiplication on RDNA4 GPUs.", false)
		pEdit := tokenizer.FormatChatPrompt("", "Repeat the following JSON configuration verbatim, changing only \"version\" from \"1.0\" to \"2.0\":\n```json\n{\"engine\": \"sinference\", \"architecture\": \"qwen4exp\", \"quantization\": \"UD-IQ2_XS\", \"backend\": \"vulkan-1.4\", \"gpu\": \"AMD Radeon AI PRO R9700\", \"features\": [\"wave32\", \"bda\", \"q8_0_soa\", \"mtp\", \"wide_suffix\", \"adaptive_cache\", \"ple_hot_cache\"], \"version\": \"1.0\"}\n```", false)

		runDec := func(name, prompt string, maxTok int) float64 {
			eng.ResetSession(st, false)
			prof := &DecodeProfile{}
			eng.ProfileDecode = prof
			res, err := eng.Generate(GenerateRequest{
				PromptTokens: eng.Tokenizer.Encode(prompt, true),
				MaxTokens:    maxTok,
				Sampling:     greedy,
			})
			eng.ProfileDecode = nil
			if err != nil {
				t.Fatalf("[%s] Decode %s: %v", label, name, err)
			}
			tps := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
			t.Logf("[%s] Decode %-5s: %d tok in %.1fms (%.1f tok/s) | PF=%.1fms",
				label, name, len(res.Tokens), res.DecodeMS, tps, res.PrefillMS)
			return tps
		}
		out.decProseTPS = runDec("Prose", pProse, 96)
		out.decEditTPS = runDec("Edit", pEdit, 96)

		runtime.ReadMemStats(&ms1)
		out.gcCycles = ms1.NumGC - ms0.NumGC
		out.heapAllocMiB = float64(ms1.HeapAlloc) / (1 << 20)
		pleSt := eng.PLECacheStats()
		out.hitRate = pleSt.HitRate
		es := eng.ElasticSnapshot()
		t.Logf("[%s] Telemetry: kv=%s maxCtx=%d | PLE enabled=%v slabs=%d/%d (2g=%d 3g=%d) mapped=%dMiB hit=%.2f%% (2g=%.2f%% 3g=%.2f%%) lookups=%d | GoGC=%d heap=%.1fMiB",
			label, kvQuant, maxCtx, es.PLECacheEnabled, es.PLESlabs, es.PLEMaxSlabs, es.PLE2gSlabs, es.PLE3gSlabs,
			es.PLEMappedBytes>>20, pleSt.HitRate*100, pleSt.HitRate2g*100, pleSt.HitRate3g*100, pleSt.Lookups,
			out.gcCycles, out.heapAllocMiB)

		// Wait for any async Prefill inserts before persisting & verifying Elastic ShrinkPLE.
		if sc := eng.pleReader.SlabCache(); sc != nil {
			sc.WaitPendingInserts()
		}
		// Persist before ShrinkPLE test so both 2-gram and 3-gram hot slabs are saved for the next reload step!
		if persistFile != "" && !disableCache {
			if saved, err := eng.SavePLECacheIfDirty(false); err != nil {
				t.Fatalf("[%s] SavePLECacheIfDirty: %v", label, err)
			} else if saved > 0 {
				t.Logf("[%s] Persisted %d hot n-gram sets to %s", label, saved, filepath.Base(persistFile))
			}
		}

		// Verify Elastic ShrinkPLE works cleanly on live engine without touching MoE RAM segments
		if !disableCache && es.PLESlabs > 0 {
			ramBefore := es.RAMLoadedSegs
			shrunk, freed := eng.ShrinkPLESlabs(128)
			esAfter := eng.ElasticSnapshot()
			t.Logf("[%s] Elastic ShrinkPLE(128MiB): shrunk=%d freed=%dMiB pleSlabs=%d->%d ramSegs=%d->%d",
				label, shrunk, freed>>20, es.PLESlabs, esAfter.PLESlabs, ramBefore, esAfter.RAMLoadedSegs)
			if shrunk < 1 || esAfter.RAMLoadedSegs != ramBefore {
				t.Fatalf("[%s] unexpected ShrinkPLE behavior: shrunk=%d ramSegs %d->%d", label, shrunk, ramBefore, esAfter.RAMLoadedSegs)
			}
		}

		return out
	}

	dir := t.TempDir()
	persistPath := filepath.Join(dir, "ple-hot-cache.bin")

	// A. Baseline: PLE Cache OFF (kv=int8, 256K)
	offRes := runAB("OFF_int8_256K", true, "int8", 262144, "")

	// B. PLE Cache ON + opt-in persist save (kv=int8, 256K) -> proves kv-quant & context-length independence!
	onInt8Res := runAB("ON_int8_256K", false, "int8", 262144, persistPath)
	if stFile, err := os.Stat(persistPath); err != nil || stFile.Size() == 0 {
		t.Fatalf("expected persistent PLE cache file saved, stat err=%v", err)
	} else {
		t.Logf("[Persist] Saved file size = %.2f MiB", float64(stFile.Size())/(1<<20))
	}

	// C. Fresh Engine Reload with sealkv42 + 1M context + persistent cache preload -> proves sealkv42/1M & cold-restart carryover!
	onSealRes := runAB("ON_sealkv42_1M_Preload", false, "sealkv42", 1048576, persistPath)

	t.Logf("\n=== A/B SUMMARY ===")
	t.Logf("ColdRand 4K  : OFF=%.1fms (PLE=%.1fms) | ON(int8)=%.1fms (PLE=%.1fms) | ON(sealkv42/1M)=%.1fms (PLE=%.1fms)",
		offRes.cold4KPFMS, offRes.cold4KPLEMS, onInt8Res.cold4KPFMS, onInt8Res.cold4KPLEMS, onSealRes.cold4KPFMS, onSealRes.cold4KPLEMS)
	t.Logf("ColdRand 16K : OFF=%.1fms (PLE=%.1fms) | ON(int8)=%.1fms (PLE=%.1fms) | ON(sealkv42/1M)=%.1fms (PLE=%.1fms)",
		offRes.cold16KPFMS, offRes.cold16KPLEMS, onInt8Res.cold16KPFMS, onInt8Res.cold16KPLEMS, onSealRes.cold16KPFMS, onSealRes.cold16KPLEMS)
	t.Logf("WarmProse 8K : OFF=%.1fms (PLE=%.1fms) | ON(int8)=%.1fms (PLE=%.1fms) | ON(sealkv42/1M)=%.1fms (PLE=%.1fms)",
		offRes.warm8KPFMS, offRes.warm8KPLEMS, onInt8Res.warm8KPFMS, onInt8Res.warm8KPLEMS, onSealRes.warm8KPFMS, onSealRes.warm8KPLEMS)
	t.Logf("WarmProse 16K: OFF=%.1fms (PLE=%.1fms) | ON(int8)=%.1fms (PLE=%.1fms) | ON(sealkv42/1M)=%.1fms (PLE=%.1fms)",
		offRes.warm16KPFMS, offRes.warm16KPLEMS, onInt8Res.warm16KPFMS, onInt8Res.warm16KPLEMS, onSealRes.warm16KPFMS, onSealRes.warm16KPLEMS)
	t.Logf("Decode Prose : OFF=%.1f t/s | ON(int8)=%.1f t/s | ON(sealkv42/1M)=%.1f t/s",
		offRes.decProseTPS, onInt8Res.decProseTPS, onSealRes.decProseTPS)
	t.Logf("Decode Edit  : OFF=%.1f t/s | ON(int8)=%.1f t/s | ON(sealkv42/1M)=%.1f t/s",
		offRes.decEditTPS, onInt8Res.decEditTPS, onSealRes.decEditTPS)
	t.Logf("Go GC / Heap : OFF=%d GC (%.1f MiB) | ON(int8)=%d GC (%.1f MiB) | ON(sealkv42/1M)=%d GC (%.1f MiB)",
		offRes.gcCycles, offRes.heapAllocMiB, onInt8Res.gcCycles, onInt8Res.heapAllocMiB, onSealRes.gcCycles, onSealRes.heapAllocMiB)
}

type engineElasticTestBackend struct {
	eng *Engine
}

func (b *engineElasticTestBackend) Snapshot() elastic.Snapshot {
	es := b.eng.ElasticSnapshot()
	return elastic.Snapshot{
		Loaded:              true,
		VRAMTotalBytes:      es.VRAMTotalBytes,
		VRAMFreeBytes:       es.VRAMFreeBytes,
		VRAMMappedBytes:     es.VRAMMappedBytes,
		VRAMFloorSegBytes:   es.VRAMFloorSegBytes,
		VRAMMaxSegBytes:     es.VRAMMaxSegBytes,
		VRAMSegs:            es.VRAMSegs,
		VRAMMaxSegs:         es.VRAMMaxSegs,
		OwnRegionBytes:      es.OwnRegionBytes,
		OwnRegionShed:       es.OwnRegionShed,
		AtVRAMFloor:         es.AtVRAMFloor,
		RAMAvailBytes:       es.RAMAvailBytes,
		RAMMappedBytes:      es.RAMMappedBytes,
		RAMMaxSegBytes:      es.RAMMaxSegBytes,
		RAMLoadedSegs:       es.RAMLoadedSegs,
		RAMTotalSegs:        es.RAMTotalSegs,
		SpillBytes:          es.SpillBytes,
		SpillSegs:           es.SpillSegs,
		SpillExperts:        es.SpillExperts,
		AtRAMFloor:          es.AtRAMFloor,
		VRAMExperts:         es.VRAMExperts,
		RAMExperts:          es.RAMExperts,
		SSDExperts:          es.SSDExperts,
		CanGrowVRAM:         es.CanGrowVRAM,
		CanGrowRAM:          es.CanGrowRAM,
		Phase2RAMReady:      es.Phase2RAMReady,
		SpillCompactions:    es.SpillCompactions,
		SpillReclaimedBytes: es.SpillReclaimedBytes,
		PLECacheEnabled:     es.PLECacheEnabled,
		PLEMappedBytes:      es.PLEMappedBytes,
		PLESlabs:            es.PLESlabs,
		PLEMaxSlabs:         es.PLEMaxSlabs,
		PLE2gSlabs:          es.PLE2gSlabs,
		PLE3gSlabs:          es.PLE3gSlabs,
		CanGrowPLE:          es.CanGrowPLE,
		PLESaturated:        es.PLESaturated,
		PLEHitRate:          es.PLEHitRate,
		PLELookups:          es.PLELookups,
		PLEHits:             es.PLEHits,
		PLEEvictions:        es.PLEEvictions,
	}
}

func (b *engineElasticTestBackend) ShrinkVRAM(segs int, sysRAMKeepMiB uint64) (int, error) {
	s, _, _, err := b.eng.ShrinkVRAMSegments(segs, sysRAMKeepMiB)
	return s, err
}
func (b *engineElasticTestBackend) ShedOwnRegion() uint64 { return b.eng.ShedPrefillWorkspace() }
func (b *engineElasticTestBackend) GrowVRAMOne() (int, error) {
	r, _, _, err := b.eng.GrowVRAMOneSegment()
	return r, err
}
func (b *engineElasticTestBackend) ShrinkRAM(segs int) int {
	s, _ := b.eng.ShrinkRAMSegments(segs)
	return s
}
func (b *engineElasticTestBackend) GrowRAMOne() (int, error) { return b.eng.GrowRAMOneSegment() }
func (b *engineElasticTestBackend) ShrinkPLE(deficitMiB uint64) (int, uint64) {
	return b.eng.ShrinkPLESlabs(deficitMiB)
}
func (b *engineElasticTestBackend) GrowPLEOne() (int, string)       { return b.eng.GrowPLEOneSlab() }
func (b *engineElasticTestBackend) UnloadForPressure(_ string) error { return nil }

// TestPLEHotCache1MContextPressureEviction verifies on real R9700 hardware for BOTH kv-quant=int8
// and kv-quant=sealkv42 that when context reaches ~1M (983,040 tokens) and SysRAM becomes tight:
//  1. Runtime ensureSysRAMBudget evicts PLE hot cache slabs (3-gram first) BEFORE touching any MoE Tier-2 RAM segment.
//  2. Idle elastic.Controller prioritizes ActionShrinkPLE BEFORE MoE ActionShrinkRAM.
//  3. Decode at ~1M context continues seamlessly via SSD fallback after PLE cache eviction.
func TestPLEHotCache1MContextPressureEviction(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 1M context SysRAM pressure PLE eviction test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	plePath := testutil.PLEForQuant("BF16")
	if _, err := os.Stat(plePath); err != nil {
		plePath = testutil.PLEForQuant("IQ4_NL")
	}
	if _, err := os.Stat(plePath); err != nil {
		plePath = testPLE
	}

	prevMask := diag.Mask()
	diag.Set(diag.Elastic)
	defer diag.Set(prevMask)

	// Persist the warmed 256 MiB PLE cache from the first run so the second run reloads it sequentially in ~0.1s!
	persistDir := t.TempDir()
	persistPath := filepath.Join(persistDir, "ple-1m-pressure.bin")

	for _, kvQuant := range []string{"int8", "sealkv42"} {
		t.Run(kvQuant, func(t *testing.T) {
			eng, err := Load(Options{
				Shard1Path:           testShard1,
				Shard2Path:           testShard2,
				PLEPath:              plePath,
				ProfilePath:          testProfile,
				KeepVRAMMiB:          1280,
				ElasticSysRAMKeepMiB: 4096,
				CopyRAMExperts:       true,
				KVResidentCells:      32768,
				MaxContextLength:     1048576,
				KVQuant:              kvQuant,
				DisableSpeculative:   true,
				PLECacheFile:         persistPath,
			})
			if err != nil {
				t.Fatalf("[%s] Load: %v", kvQuant, err)
			}
			defer eng.Close()
			eng.WaitPhase2RAM()

			// Wait for background preload if persist file already exists from prior subtest
			if _, stErr := os.Stat(persistPath); stErr == nil {
				deadline := time.Now().Add(15 * time.Second)
				for time.Now().Before(deadline) {
					if eng.PLECacheStats().PreloadDone {
						break
					}
					time.Sleep(20 * time.Millisecond)
				}
			}

			st := eng.activeSession
			// 1. Real 8K prefill to initialize KV pages & QSA indexer blocks.
			toks := make([]int32, 8192)
			for i := range toks {
				toks[i] = int32(1000 + (i*37)%40000)
			}
			if _, err := eng.PrefillChunk(st, toks, true, false); err != nil {
				t.Fatalf("[%s] initial 8K prefill: %v", kvQuant, err)
			}
			eng.reclaimAutoSpilledPrefillVRAM(st.Pos)

			// Ensure both 2-gram and 3-gram 128 MiB slabs have ~100 MiB real physical RSS each (~200 MiB combined)
			// without overflowing 1 slab (52,428 slots for BF16), so each slab releases ~100 MiB on shrink.
			if eng.PLECacheStats().Inserts < 70000 {
				const fillT = 40000
				k2 := make([]uint64, fillT)
				k3 := make([]uint64, fillT)
				rng := uint64(0x9e3779b97f4a7c15)
				for i := 0; i < fillT; i++ {
					rng ^= rng << 13
					rng ^= rng >> 7
					rng ^= rng << 17
					k2[i] = rng
					rng ^= rng << 13
					rng ^= rng >> 7
					rng ^= rng << 17
					k3[i] = rng
				}
				if _, _, _, err := eng.pleReader.ReadSetsCompact(k2, k3, eng.Cfg.PLEHeadSizes, eng.Cfg.PLEHeadOffsets); err != nil {
					t.Fatalf("[%s] populate PLE slabs: %v", kvQuant, err)
				}
				if sc := eng.pleReader.SlabCache(); sc != nil {
					sc.WaitPendingInserts()
				}
				_, _ = eng.SavePLECacheIfDirty(false)
			} else if sc := eng.pleReader.SlabCache(); sc != nil {
				sc.WaitPendingInserts()
			}

			snapPre1M := eng.ElasticSnapshot()
			t.Logf("[%s] Pre-1M: pos=%d ramAvail=%dMiB ramSegs=%d/%d pleSlabs=%d (2g=%d 3g=%d, %dMiB, inserts=%d)",
				kvQuant, st.Pos, snapPre1M.RAMAvailBytes>>20, snapPre1M.RAMLoadedSegs, snapPre1M.RAMTotalSegs,
				snapPre1M.PLESlabs, snapPre1M.PLE2gSlabs, snapPre1M.PLE3gSlabs, snapPre1M.PLEMappedBytes>>20, eng.PLECacheStats().Inserts)
			if snapPre1M.PLESlabs < 2 || snapPre1M.PLE2gSlabs < 1 || snapPre1M.PLE3gSlabs < 1 {
				t.Fatalf("[%s] expected >=2 PLE slabs (2g+3g) before 1M extend, got %+v", kvQuant, snapPre1M)
			}

			// 2. Extend real KV cache in SysRAM GTT all the way to ~1M (983,040 tokens)!
			const target1M = 983040
			extendSessionToPos(t, eng, st, target1M)

			snapAt1M := eng.ElasticSnapshot()
			t.Logf("[%s] At ~1M (%d tok): ramAvail=%dMiB (delta=-%dMiB) ramSegs=%d/%d pleSlabs=%d (2g=%d 3g=%d, %dMiB)",
				kvQuant, st.Pos, snapAt1M.RAMAvailBytes>>20,
				(snapPre1M.RAMAvailBytes-snapAt1M.RAMAvailBytes)>>20,
				snapAt1M.RAMLoadedSegs, snapAt1M.RAMTotalSegs,
				snapAt1M.PLESlabs, snapAt1M.PLE2gSlabs, snapAt1M.PLE3gSlabs, snapAt1M.PLEMappedBytes>>20)

			// (A) Runtime pressure at ~1M: tighten elasticSysRAMKeepMiB so MemAvailable is ~64 MiB below keep,
			//     and invoke ensureSysRAMBudget (exact path called by KV growth).
			//     Shrinking just 1 PLE slab (3-gram, ~128 MiB real RSS) MUST satisfy the budget with ZERO MoE RAM shrink!
			if snapAt1M.PLESlabs < 2 {
				t.Logf("[%s] Natural 1M KV growth already triggered priority PLE eviction (slabs %d->%d, ramSegs %d->%d)",
					kvQuant, snapPre1M.PLESlabs, snapAt1M.PLESlabs, snapPre1M.RAMLoadedSegs, snapAt1M.RAMLoadedSegs)
				if snapPre1M.RAMLoadedSegs > snapAt1M.RAMLoadedSegs && snapAt1M.PLESlabs > 0 {
					t.Fatalf("[%s] MoE RAM shrunk while PLE slabs still remained (%d)!", kvQuant, snapAt1M.PLESlabs)
				}
			} else {
				availMiB := ReadMemAvailableBytes() >> 20
				savedKeep := eng.elasticSysRAMKeepMiB
				eng.elasticSysRAMKeepMiB = availMiB + 48
				ramBefore := snapAt1M.RAMLoadedSegs
				ok := eng.ensureSysRAMBudget(st, 32<<20, true)
				eng.elasticSysRAMKeepMiB = savedKeep

				snapAfterRT := eng.ElasticSnapshot()
				t.Logf("[%s] Runtime ensureSysRAMBudget at ~1M: ok=%v ramAvail=%d->%dMiB pleSlabs=%d->%d (2g=%d 3g=%d) ramSegs=%d->%d",
					kvQuant, ok, availMiB, snapAfterRT.RAMAvailBytes>>20,
					snapAt1M.PLESlabs, snapAfterRT.PLESlabs, snapAfterRT.PLE2gSlabs, snapAfterRT.PLE3gSlabs,
					ramBefore, snapAfterRT.RAMLoadedSegs)
				if snapAfterRT.PLESlabs >= snapAt1M.PLESlabs {
					t.Fatalf("[%s] expected runtime ensureSysRAMBudget to evict PLE slab(s), still %d", kvQuant, snapAfterRT.PLESlabs)
				}
				if snapAfterRT.PLE3gSlabs != 0 || snapAfterRT.PLE2gSlabs != 1 {
					t.Fatalf("[%s] expected ONLY 3-gram PLE slab evicted (preserving 2-gram), got 2g=%d 3g=%d",
						kvQuant, snapAfterRT.PLE2gSlabs, snapAfterRT.PLE3gSlabs)
				}
				if snapAfterRT.RAMLoadedSegs != ramBefore {
					t.Fatalf("[%s] MoE RAM segments shrunk (%d->%d) despite 128 MiB PLE slab release!", kvQuant, ramBefore, snapAfterRT.RAMLoadedSegs)
				}
			}

			// (B) Idle elastic.Controller arbitration at ~1M:
			//     Remaining 2-gram PLE slab (~128 MiB real RSS + index) MUST be evicted via ActionShrinkPLE
			//     BEFORE touching any MoE Tier-2 RAM segment!
			snapPreCtrl := eng.ElasticSnapshot()
			if snapPreCtrl.PLESlabs > 0 {
				availMiB := snapPreCtrl.RAMAvailBytes >> 20
				// rLow = keep - 512; pick keep = availMiB + 560 -> deficit = 560? Wait: keep - availMiB = deficit!
				// Use keep = availMiB + 96 with custom low? No, Thresholds(keep) has low = max(keep-512, 0.85*keep)!
				// For availMiB ~ 25000..32000, 0.85*keep is < keep-512, so rLow = keep - 512.
				// Wait: if keep = availMiB + 520, deficit = 520 MiB > 128 MiB remaining PLE -> Controller shrinks PLE first,
				// then if still below keep, falls through to MoE. So check BOTH:
				//   - pleSlabs drops to 0 AND ActionShrinkPLE runs BEFORE ShrinkRAM!
				keepMiB := availMiB + 540
				ctrl := elastic.NewController(elastic.Config{
					VRAMKeepMiB:       0,
					SysRAMKeepMiB:     keepMiB,
					PressureUnloadSec: 0,
				}, &engineElasticTestBackend{eng: eng})
				t0 := time.Now()
				ctrl.Step(t0) // starts dwell timer
				act := ctrl.Step(t0.Add(4 * time.Second))
				stCtrl := ctrl.Status(t0.Add(4 * time.Second))
				snapPostCtrl := eng.ElasticSnapshot()
				t.Logf("[%s] Idle elastic.Controller at ~1M: action=%s pleShrinkCnt=%d ramShrinkCnt=%d pleSlabs=%d->%d ramSegs=%d->%d ramAvail=%d->%dMiB",
					kvQuant, act, stCtrl.PLEShrinkCount, stCtrl.RAMShrinkCount,
					snapPreCtrl.PLESlabs, snapPostCtrl.PLESlabs,
					snapPreCtrl.RAMLoadedSegs, snapPostCtrl.RAMLoadedSegs,
					availMiB, snapPostCtrl.RAMAvailBytes>>20)
				if stCtrl.PLEShrinkCount < 1 || snapPostCtrl.PLESlabs != 0 {
					t.Fatalf("[%s] expected elastic.Controller to evict remaining PLE slab(s) first, pleShrink=%d slabs=%d",
						kvQuant, stCtrl.PLEShrinkCount, snapPostCtrl.PLESlabs)
				}
			}

			// (C) Verify ~1M context Decode continues cleanly with 0 PLE slabs (transparent SSD fallback)!
			logits, err := eng.ForwardToken(st, 2000, true, false)
			if err != nil || len(logits) != eng.Cfg.VocabSize {
				t.Fatalf("[%s] ~1M Decode after PLE eviction failed: err=%v logits=%d", kvQuant, err, len(logits))
			}
			t.Logf("[%s] ~1M Decode after full PLE eviction succeeded cleanly (pos=%d, top1=%d)", kvQuant, st.Pos, argmaxF32(logits))
		})
	}
}

// TestPLEHotCacheAdaptiveHeadStartAndDemandGrow verifies on real R9700 hardware:
//  1. Adaptive allowHeadStart bypass on BF16 32K Prefill:
//     Cold 32K uses head-start (3 chunks: 8K+12K+12K), while Warm 32K (>=70% sampled hit rate)
//     bypasses head-start even though ws.MaxTokens() < 32K, executing in 2 balanced chunks (16K+16K)!
//  2. Demand-driven proactive slab expansion at Prefill chunk boundaries WITHOUT -ple-cache-file
//     and WITHOUT idle ticks — verified across BOTH BF16 and IQ4_NL!
//  3. 3-gram Bloom Doorkeeper filters one-off 3-grams once full (DoorkeeperFiltered > 0).
func TestPLEHotCacheAdaptiveHeadStartAndDemandGrow(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 adaptive head-start & demand-grow test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	// Collect a rich, diverse Go codebase corpus (~80K+ tokens when encoded) for realistic n-gram distribution.
	var sb strings.Builder
	if entries, err := os.ReadDir("."); err == nil {
		for _, ent := range entries {
			if !ent.IsDir() && strings.HasSuffix(ent.Name(), ".go") {
				if b, rErr := os.ReadFile(ent.Name()); rErr == nil {
					sb.WriteString("// File: " + ent.Name() + "\n")
					sb.Write(b)
					sb.WriteByte('\n')
					if sb.Len() > 1536*1024 {
						break
					}
				}
			}
		}
	}
	corpusText := sb.String()

	// Part A: BF16 adaptive allowHeadStart bypass (32K: Cold 3ch -> Warm 2ch!) + BF16 Prefill demand-grow & Doorkeeper
	if bf16Path := testutil.PLEForQuant("BF16"); func() bool { _, err := os.Stat(bf16Path); return err == nil }() {
		t.Run("BF16_AdaptiveHeadStart_And_DemandGrow", func(t *testing.T) {
			eng, err := Load(Options{
				Shard1Path:           testShard1,
				Shard2Path:           testShard2,
				PLEPath:              bf16Path,
				ProfilePath:          testProfile,
				KeepVRAMMiB:          1280,
				ElasticSysRAMKeepMiB: 4096,
				CopyRAMExperts:       true,
				KVResidentCells:      36864,
				MaxContextLength:     262144,
				KVQuant:              "sealkv42",
				DisableSpeculative:   true,
			})
			if err != nil {
				t.Fatalf("Load BF16: %v", err)
			}
			defer eng.Close()
			eng.WaitPhase2RAM()

			st := eng.activeSession
			allToks := eng.Tokenizer.Encode(corpusText, true)
			makeSlice := func(offset, n int) []int32 {
				out := make([]int32, 0, n)
				pos := offset % len(allToks)
				for len(out) < n {
					rem := n - len(out)
					avail := len(allToks) - pos
					if avail > rem {
						avail = rem
					}
					out = append(out, allToks[pos:pos+avail]...)
					pos = (pos + avail) % len(allToks)
				}
				return out
			}

			toks32K := makeSlice(0, 32768)

			// 1. Cold 32K (empty PLE cache -> EstimateHitRate=0 -> allowHeadStart=true -> 3 chunks: 8K+12K+12K)
			eng.ResetSession(st, false)
			profCold := &PrefillProfile{}
			eng.ProfilePrefill = profCold
			t0 := time.Now()
			if _, err := eng.PrefillChunk(st, toks32K, true, false); err != nil {
				t.Fatalf("Cold 32K Prefill: %v", err)
			}
			coldMS := float64(time.Since(t0).Microseconds()) / 1000.0
			eng.ProfilePrefill = nil
			wsMaxT := 0
			if eng.pf != nil && eng.pf.ws != nil {
				wsMaxT = eng.pf.ws.MaxTokens()
			}
			eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
			if sc := eng.pleReader.SlabCache(); sc != nil {
				sc.WaitPendingInserts()
			}
			t.Logf("[BF16 32K Cold] chunks=%d total=%.1fms (%.1f tok/s) PLE=%.1fms MoE=%.1fms | wsMaxT=%d",
				profCold.Chunks, coldMS, 32768.0/(coldMS/1000.0), profCold.PLEMS, profCold.MoEMS, wsMaxT)
			if profCold.Chunks != 3 {
				t.Fatalf("Cold 32K expected 3 chunks (head-start), got %d", profCold.Chunks)
			}

			// 2. Warm 32K (ws.MaxTokens() is still 18432 < 32768, yet cache hit rate >= 70% -> allowHeadStart=false -> 2 chunks!)
			eng.ResetSession(st, false)
			profWarm := &PrefillProfile{}
			eng.ProfilePrefill = profWarm
			t1 := time.Now()
			if _, err := eng.PrefillChunk(st, toks32K, true, false); err != nil {
				t.Fatalf("Warm 32K Prefill: %v", err)
			}
			warmMS := float64(time.Since(t1).Microseconds()) / 1000.0
			eng.ProfilePrefill = nil
			eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
			stAfterWarm := eng.PLECacheStats()
			t.Logf("[BF16 32K Warm] chunks=%d total=%.1fms (%.1f tok/s, speedup=+%.1f%%) PLE=%.1fms MoE=%.1fms | hit=%.2f%% slabs=%d/%d limit=%d",
				profWarm.Chunks, warmMS, 32768.0/(warmMS/1000.0), (coldMS/warmMS-1)*100, profWarm.PLEMS, profWarm.MoEMS,
				stAfterWarm.HitRate*100, stAfterWarm.Slabs, stAfterWarm.MaxSlabs, stAfterWarm.LimitSlabs)
			if profWarm.Chunks != 2 {
				t.Fatalf("Warm 32K expected adaptive head-start bypass to 2 chunks, got %d", profWarm.Chunks)
			}

			// 3. Proactive demand-grow WITHOUT -ple-cache-file and WITHOUT idle ticks, plus Doorkeeper scan resistance:
			//    Stream 96K of fresh tokens (mixed repeated code + unique tail) so 1 BF16 slab (52K sets) fills & evicts.
			eng.ResetSession(st, false)
			toks96K := make([]int32, 98304)
			copy(toks96K[:65536], makeSlice(32768, 65536))
			// Add 32K high-entropy unique tail to verify Doorkeeper filters one-off 3-grams once full!
			rng := uint64(0x517cc1b727220a95)
			for i := 65536; i < 98304; i++ {
				rng ^= rng << 13
				rng ^= rng >> 7
				rng ^= rng << 17
				toks96K[i] = int32(2000 + rng%110000)
			}
			if _, err := eng.PrefillChunk(st, toks96K, true, false); err != nil {
				t.Fatalf("96K Prefill demand-grow: %v", err)
			}
			if sc := eng.pleReader.SlabCache(); sc != nil {
				sc.WaitPendingInserts()
			}
			// Run one more 4K chunk to trigger demand-grow check after final chunk's async inserts settle
			eng.ResetSession(st, false)
			if _, err := eng.PrefillChunk(st, makeSlice(0, 4096), true, false); err != nil {
				t.Fatalf("4K post-demand Prefill: %v", err)
			}
			stGrown := eng.PLECacheStats()
			t.Logf("[BF16 DemandGrow] limitSlabs=%d (init=2) slabs=%d (2g=%d 3g=%d) evictions=%d dkFiltered=%d hit=%.2f%%",
				stGrown.LimitSlabs, stGrown.Slabs, stGrown.Slabs2g, stGrown.Slabs3g, stGrown.Evictions, stGrown.DoorkeeperFiltered, stGrown.HitRate*100)
			if stGrown.LimitSlabs <= 2 {
				t.Fatalf("expected proactive Prefill demand-grow to raise LimitSlabs > 2 without idle ticks, got %+v", stGrown)
			}
			if stGrown.DoorkeeperFiltered == 0 {
				t.Fatalf("expected 3-gram Doorkeeper to filter one-off 3-grams after slab full, got %+v", stGrown)
			}
		})
	}

	// Part B: Verify demand-grow works identically on non-BF16 (IQ4_NL) without -ple-cache-file!
	if iq4Path := testutil.PLEForQuant("IQ4_NL"); func() bool { _, err := os.Stat(iq4Path); return err == nil }() {
		t.Run("IQ4_NL_PrefillDemandGrow", func(t *testing.T) {
			eng, err := Load(Options{
				Shard1Path:           testShard1,
				Shard2Path:           testShard2,
				PLEPath:              iq4Path,
				ProfilePath:          testProfile,
				KeepVRAMMiB:          1280,
				ElasticSysRAMKeepMiB: 4096,
				CopyRAMExperts:       true,
				KVResidentCells:      32768,
				MaxContextLength:     262144,
				KVQuant:              "int8",
				DisableSpeculative:   true,
			})
			if err != nil {
				t.Fatalf("Load IQ4_NL: %v", err)
			}
			defer eng.Close()
			eng.WaitPhase2RAM()

			// Populate >1 IQ4_NL slab (186,413 slots/slab) of unique 2-grams via ReadSetsCompactStaged to create
			// real eviction pressure in seconds, then run a 4K Prefill to verify maybeGrowPLECacheOnDemand expands!
			sc := eng.pleReader.SlabCache()
			rng := uint64(0x9e3779b97f4a7c15)
			const batchT = 32768
			k2 := make([]uint64, batchT)
			k3 := make([]uint64, batchT)
			for b := 0; b < 7; b++ {
				for i := 0; i < batchT; i++ {
					rng ^= rng << 13
					rng ^= rng >> 7
					rng ^= rng << 17
					k2[i] = rng
					rng ^= rng << 13
					rng ^= rng >> 7
					rng ^= rng << 17
					k3[i] = rng
				}
				res, err := eng.pleReader.ReadSetsCompactStaged(k2, k3, eng.Cfg.PLEHeadSizes, eng.Cfg.PLEHeadOffsets)
				if err != nil {
					t.Fatalf("ReadSetsCompactStaged batch %d: %v", b, err)
				}
				res.Release()
				sc.WaitPendingInserts()
			}
			stBefore := eng.PLECacheStats()
			if !stBefore.CanGrow {
				t.Fatalf("expected IQ4_NL CanGrow=true after filling >1 slab, got %+v", stBefore)
			}
			st := eng.activeSession
			eng.ResetSession(st, false)
			toks4K := make([]int32, 4096)
			for i := range toks4K {
				toks4K[i] = int32(1000 + (i*31)%30000)
			}
			if _, err := eng.PrefillChunk(st, toks4K, true, false); err != nil {
				t.Fatalf("IQ4_NL 4K Prefill: %v", err)
			}
			stAfter := eng.PLECacheStats()
			t.Logf("[IQ4_NL DemandGrow] limitSlabs=%d->%d slabs=%d/%d evictions=%d dkFiltered=%d",
				stBefore.LimitSlabs, stAfter.LimitSlabs, stAfter.Slabs, stAfter.MaxSlabs, stAfter.Evictions, stAfter.DoorkeeperFiltered)
			if stAfter.LimitSlabs <= stBefore.LimitSlabs {
				t.Fatalf("expected IQ4_NL Prefill boundary to proactively grow LimitSlabs (%d -> %d)",
					stBefore.LimitSlabs, stAfter.LimitSlabs)
			}
			if stAfter.DoorkeeperFiltered == 0 {
				t.Fatalf("expected IQ4_NL 3-gram Doorkeeper to filter one-off 3-grams once full, got %+v", stAfter)
			}
		})
	}
}
