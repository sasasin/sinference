package engine

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/testutil"
)

type piScenarioTurn struct {
	Turn           int     `json:"turn"`
	RecordedInput  int     `json:"recorded_input"`
	RecordedOutput int     `json:"recorded_output"`
	StopReason     string  `json:"stop_reason"`
	PromptTokens   []int32 `json:"prompt_tokens"`
	CommonWithPrev int     `json:"common_with_prev"`
	DeltaFromPrev  int     `json:"delta_from_prev"`
}

type piScenarioFile struct {
	SessionPath string           `json:"session_path"`
	NumTurns    int              `json:"num_turns"`
	Turns       []piScenarioTurn `json:"turns"`
}

// TestPiSessionProfileBench replays realistic turns and context regimes derived from a real
// Pi coding agent session log (exported by TestPiSessionFrontendBench), running with sinference's
// PrefillProfile, DecodeProfile, 10ns GPUProfiler, RADV pipeline stats, and Go MemStats.
//
// Run:
//
//	SINFERENCE_PI_SCENARIO=/path/to/pi_session_scenario.json \
//	go test -v -count=1 -timeout 20m ./internal/engine -run TestPiSessionProfileBench
func TestPiSessionProfileBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Pi session benchmark in -short")
	}
	scPath := strings.TrimSpace(os.Getenv("SINFERENCE_PI_SCENARIO"))
	if scPath == "" {
		t.Skip("set SINFERENCE_PI_SCENARIO to run Pi session GPU benchmark")
	}
	raw, err := os.ReadFile(scPath)
	if err != nil {
		t.Fatalf("read scenario %s: %v", scPath, err)
	}
	var sc piScenarioFile
	if err := json.Unmarshal(raw, &sc); err != nil {
		t.Fatalf("unmarshal scenario: %v", err)
	}
	if len(sc.Turns) < 10 {
		t.Fatalf("scenario has too few turns: %d", len(sc.Turns))
	}

	plePath := testutil.PLEForQuant("BF16")
	if _, err := os.Stat(plePath); err != nil {
		plePath = testPLE
	}
	if envPLE := strings.TrimSpace(os.Getenv("SINFERENCE_BENCH_PLE")); envPLE != "" {
		plePath = envPLE
	}

	kvQuant := strings.TrimSpace(os.Getenv("SINFERENCE_KV_QUANT"))
	if kvQuant == "" {
		kvQuant = "int8"
	}
	tLoad := time.Now()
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
		MaxContextLength:     1048576,
		KVQuant:              kvQuant,
		Adapt:                DefaultAdaptConfig(),
		CapturePipelineStats: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	loadDur := time.Since(tLoad)
	tP2 := time.Now()
	eng.WaitPhase2RAM()
	p2Wait := time.Since(tP2)

	snap0 := eng.ElasticSnapshot()
	t.Logf("[Init] load=%.2fs phase2Wait=%.2fs PLE=%s | vram=%d exp (%d/%d segs, free=%dMiB) ram=%d exp (%d segs, avail=%dMiB) ssd=%d",
		loadDur.Seconds(), p2Wait.Seconds(), filepath.Base(plePath),
		snap0.VRAMExperts, snap0.VRAMSegs, snap0.VRAMMaxSegs, snap0.VRAMFreeBytes>>20,
		snap0.RAMExperts, snap0.RAMLoadedSegs, snap0.RAMAvailBytes>>20, snap0.SSDExperts)

	piSampling := SamplingParams{
		Temperature:         1.0,
		ThinkingTemperature: -1,
		TopK:                20,
		TopP:                0.95,
		Seed:                42,
	}
	greedySampling := SamplingParams{
		Temperature:         0,
		ThinkingTemperature: -1,
		TopK:                0,
		TopP:                1.0,
		Seed:                42,
	}

	// Helper to log a full Generate run with DecodeProfile + PrefillProfile + Elastic + GC stats
	runGen := func(label string, prompt []int32, maxTok int, sp SamplingParams) (*GenerateResult, *PrefillProfile, *DecodeProfile, float64) {
		pfProf := &PrefillProfile{}
		decProf := &DecodeProfile{}
		eng.ProfilePrefill = pfProf
		eng.ProfileDecode = decProf
		defer func() {
			eng.ProfilePrefill = nil
			eng.ProfileDecode = nil
		}()

		w0 := eng.Metrics.SpecWindows.Load()
		d0 := eng.Metrics.SpecDraftTokens.Load()
		a0 := eng.Metrics.SpecAcceptedTokens.Load()
		s0 := eng.Metrics.SuffixHits.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		sw0 := eng.Metrics.AdaptSwaps.Load()

		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		t0 := time.Now()
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: prompt,
			MaxTokens:    maxTok,
			Sampling:     sp,
		})
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		runtime.ReadMemStats(&ms1)
		if err != nil {
			t.Fatalf("%s Generate failed: %v", label, err)
		}

		w := eng.Metrics.SpecWindows.Load() - w0
		dr := eng.Metrics.SpecDraftTokens.Load() - d0
		ac := eng.Metrics.SpecAcceptedTokens.Load() - a0
		sf := eng.Metrics.SuffixHits.Load() - s0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		sw := eng.Metrics.AdaptSwaps.Load() - sw0
		hitPct := 100.0 * float64(h) / float64(max(h+mi, 1))
		accPct := 0.0
		if dr > 0 {
			accPct = 100.0 * float64(ac) / float64(dr)
		}
		tokPerWin := float64(len(res.Tokens)) / float64(max(w, 1))
		outsideMS := wallMS - res.PrefillMS - res.DecodeMS
		newTok := res.PromptTokens - res.CachedPrefix
		pfTPS := 0.0
		if res.PrefillMS > 0 {
			pfTPS = float64(newTok) / (res.PrefillMS / 1000.0)
		}
		decTPS := 0.0
		if res.DecodeMS > 0 {
			decTPS = float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
		}
		gcCnt := ms1.NumGC - ms0.NumGC
		gcPauseMS := float64(ms1.PauseTotalNs-ms0.PauseTotalNs) / 1e6
		allocMiB := float64(ms1.TotalAlloc-ms0.TotalAlloc) / (1024 * 1024)
		snap := eng.ElasticSnapshot()

		t.Logf("[%s] prompt=%d cached=%d new=%d gen=%d | wall=%.1fms (pf=%.1fms[%.0f t/s] dec=%.1fms[%.1f t/s] outside=%.1fms) | vramSegs=%d/%d spill=%d | expHit=%.1f%% swaps=%d | spec: win=%d dr=%d ac=%d(%.1f%%) %.2ftok/win suf=%d | GC=%d(%.1fms) alloc=%.1fMiB heap=%.1fMiB",
			label, res.PromptTokens, res.CachedPrefix, newTok, len(res.Tokens),
			wallMS, res.PrefillMS, pfTPS, res.DecodeMS, decTPS, outsideMS,
			snap.VRAMSegs, snap.VRAMMaxSegs, snap.SpillSegs, hitPct, sw,
			w, dr, ac, accPct, tokPerWin, sf, gcCnt, gcPauseMS, allocMiB, float64(ms1.HeapAlloc)/(1024*1024))
		if pfProf.Chunks > 0 {
			t.Logf("  [PrefillProf] chunks=%d tok=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f",
				pfProf.Chunks, pfProf.Tokens, pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.QSAIdxMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS)
		}
		if decProf.Steps > 0 {
			n := float64(decProf.Steps)
			t.Logf("  [DecodeProf] steps=%d batchTok=%d (avgT=%.2f) long1CB=%d wide9+=%d | TOTAL_ms: Emb=%.1f PLE=%.1f GDN=%.1f QSA1=%.1f QIdx=%.1f[p=%.1f s=%.1f tk=%.1f sl=%.1f] QSA2=%.1f(kvP=%.1f) Rtr=%.1f MoE=%.1f CPU=%.1f LM=%.1f LogC=%.1f Com=%.1f Swap=%.1f | Spec_ms: init=%.1f host=%.1f mtp=%.1f(%d calls,act=%d,gpu=%d) mtpKV=%.1f ver=%.1f | kvMiss=%.1f/st kvHit=%.1f/st",
				decProf.Steps, decProf.Tokens, float64(decProf.Tokens)/n, decProf.Long1CBHits, decProf.WideT9PlusCalls,
				decProf.EmbMS, decProf.PLEMS, decProf.GDNPartAMS, decProf.QSAPart1MS, decProf.QSAIdxMS,
				decProf.QSAIdxPrepMS, decProf.QSAIdxScoMS, decProf.QSAIdxTopKMS, decProf.QSAIdxSelMS,
				decProf.QSAPart2MS, decProf.KVPrepMS, decProf.RouterMS, decProf.MoEWallMS, decProf.CPUMissMS,
				decProf.LMHeadMS, decProf.LogitsCopyMS, decProf.CommitMS, decProf.AdaptSwapMS,
				decProf.DraftInitMS, decProf.DraftHostMS, decProf.MTPDraftMS, decProf.MTPDraftCalls, decProf.MTPActiveSteps, decProf.MTPGPUExecSteps, decProf.MTPPopKVMS, decProf.VerifyMS,
				float64(decProf.KVPageMisses)/n, float64(decProf.KVPageHits)/n)
		}
		return res, pfProf, decProf, wallMS
	}

	// =========================================================================
	// PHASE 1: Early Session Replay (T001 -> T002 -> T003 -> T004) @ 14K..27K
	// =========================================================================
	t.Logf("========== PHASE 1: Early Session Multi-Turn Replay (T001..T004, 14.5K -> 27.3K) ==========")
	for i := 0; i < 4 && i < len(sc.Turns); i++ {
		turn := sc.Turns[i]
		maxTok := turn.RecordedOutput
		if maxTok > 256 {
			maxTok = 256
		}
		if maxTok < 64 {
			maxTok = 64
		}
		// Force clean prefix progression by taking real turn tokens
		runGen(fmt.Sprintf("P1_T%03d_pi", turn.Turn), turn.PromptTokens, maxTok, piSampling)
	}

	// =========================================================================
	// PHASE 2: Reach Real 200K Pi Session Context & Profile Bulk Prefill + Checkpoint Cost
	// =========================================================================
	t.Logf("========== PHASE 2: Bulk Prefill to Real ~100K & ~200K Context + Checkpoint Cost ==========")
	// Find turns closest to 100K and 200K
	turn100Idx := -1
	turn200Idx := -1
	for i, tr := range sc.Turns {
		if turn100Idx < 0 && len(tr.PromptTokens) >= 100000 {
			turn100Idx = i
		}
		if turn200Idx < 0 && len(tr.PromptTokens) >= 200000 {
			turn200Idx = i
		}
	}
	if turn100Idx < 0 || turn200Idx < 0 {
		t.Fatalf("could not find 100K (%d) or 200K (%d) turns", turn100Idx, turn200Idx)
	}

	// Prefill up to 100K cleanly via PrefillChunk (real tokens from session!)
	st := eng.activeSession
	eng.ResetSession(st, false)
	if eng.mtp != nil {
		eng.mtp.Reset()
	}
	{
		t100 := sc.Turns[turn100Idx]
		pfProf := &PrefillProfile{}
		eng.ProfilePrefill = pfProf
		t0 := time.Now()
		if _, err := eng.PrefillChunk(st, t100.PromptTokens, true, false); err != nil {
			t.Fatalf("Prefill 100K: %v", err)
		}
		pfMS := float64(time.Since(t0).Microseconds()) / 1000.0
		eng.ProfilePrefill = nil

		// Measure standalone SaveCheckpoint at 100K!
		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		tCP := time.Now()
		_ = eng.SaveCheckpoint(st)
		cpMS := float64(time.Since(tCP).Microseconds()) / 1000.0
		runtime.ReadMemStats(&ms1)

		tRec := time.Now()
		eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
		recMS := float64(time.Since(tRec).Microseconds()) / 1000.0

		snap := eng.ElasticSnapshot()
		t.Logf("[Cold 100K T%03d] tok=%d prefill=%.1fms (%.0f tok/s) chunks=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Rtr=%.1f MoE=%.1f LM=%.1f | SaveCP=%.1fms(alloc=%.1fMiB,heap=%.1fMiB) Reclaim=%.1fms | vramSegs=%d/%d spill=%d",
			t100.Turn, len(t100.PromptTokens), pfMS, float64(len(t100.PromptTokens))/(pfMS/1000.0), pfProf.Chunks,
			pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.QSAIdxMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS,
			cpMS, float64(ms1.TotalAlloc-ms0.TotalAlloc)/(1024*1024), float64(ms1.HeapAlloc)/(1024*1024), recMS,
			snap.VRAMSegs, snap.VRAMMaxSegs, snap.SpillSegs)
	}

	// Continue incrementally from 100K to 200K using exact shared prefix!
	t200 := sc.Turns[turn200Idx]
	common100 := 0
	for common100 < len(st.Tokens) && common100 < len(t200.PromptTokens) && st.Tokens[common100] == t200.PromptTokens[common100] {
		common100++
	}
	t.Logf("[Advance 100K->200K] common=%d appending=%d tokens", common100, len(t200.PromptTokens)-common100)
	{
		if common100 < len(st.Tokens) {
			// Should match cleanly because session is strictly append-only up to T110 (except maybe aborted turn 82)
			eng.ResetSession(st, false)
			if eng.mtp != nil {
				eng.mtp.Reset()
			}
			common100 = 0
		}
		pfProf := &PrefillProfile{}
		eng.ProfilePrefill = pfProf
		t0 := time.Now()
		if _, err := eng.PrefillChunk(st, t200.PromptTokens[common100:], true, false); err != nil {
			t.Fatalf("Prefill ->200K: %v", err)
		}
		pfMS := float64(time.Since(t0).Microseconds()) / 1000.0
		eng.ProfilePrefill = nil

		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		tCP := time.Now()
		_ = eng.SaveCheckpoint(st)
		cpMS := float64(time.Since(tCP).Microseconds()) / 1000.0
		runtime.ReadMemStats(&ms1)

		tRec := time.Now()
		eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
		recMS := float64(time.Since(tRec).Microseconds()) / 1000.0

		snap := eng.ElasticSnapshot()
		t.Logf("[Prefill ->200K T%03d] pos=%d added=%d prefill=%.1fms (%.0f tok/s) chunks=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Rtr=%.1f MoE=%.1f LM=%.1f | SaveCP=%.1fms(alloc=%.1fMiB,heap=%.1fMiB) Reclaim=%.1fms | vramSegs=%d/%d spill=%d",
			t200.Turn, st.Pos, len(t200.PromptTokens)-common100, pfMS, float64(len(t200.PromptTokens)-common100)/(pfMS/1000.0), pfProf.Chunks,
			pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.QSAIdxMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS,
			cpMS, float64(ms1.TotalAlloc-ms0.TotalAlloc)/(1024*1024), float64(ms1.HeapAlloc)/(1024*1024), recMS,
			snap.VRAMSegs, snap.VRAMMaxSegs, snap.SpillSegs)
	}

	// Grab a real 10K-token tail slice from later turns (T200..T134) for incremental prefill tests!
	lastTurn := sc.Turns[len(sc.Turns)-1]
	base200CP := st.checkpoints[len(st.checkpoints)-1]
	tailSource := lastTurn.PromptTokens[len(t200.PromptTokens):]
	t.Logf("[TailSource] real future session tokens after 200K: %d tokens", len(tailSource))

	// =========================================================================
	// PHASE 3: Incremental Prefill Micro-Benchmark at 200K (PrefillChunk vs ForwardBatch!)
	// =========================================================================
	t.Logf("========== PHASE 3: Incremental Prefill @ 200K (delta=16, 20, 48, 100, 200, 500, 1500, 4096) ==========")
	// Measure RestoreCheckpoint latency once first!
	{
		tRes := time.Now()
		if err := eng.RestoreCheckpoint(st, base200CP); err != nil {
			t.Fatalf("RestoreCheckpoint: %v", err)
		}
		t.Logf("[Checkpoint @ 200K] RestoreCheckpoint wall=%.1f ms", float64(time.Since(tRes).Microseconds())/1000.0)
	}

	deltas := []int{16, 20, 48, 100, 200, 500, 1500, 4096}
	for _, d := range deltas {
		if d > len(tailSource) {
			break
		}
		chunk := tailSource[:d]

		// A. Current path (PrefillChunk for d>=17, ForwardBatch for d<=16)
		_ = eng.RestoreCheckpoint(st, base200CP)
		pfProf := &PrefillProfile{}
		eng.ProfilePrefill = pfProf
		t0 := time.Now()
		var err error
		if d >= 17 {
			_, err = eng.PrefillChunk(st, chunk, true, false)
		} else {
			_, err = eng.ForwardBatch(st, chunk, true, false, true)
		}
		pfMS := float64(time.Since(t0).Microseconds()) / 1000.0
		eng.ProfilePrefill = nil
		if err != nil {
			t.Fatalf("inc prefill d=%d: %v", d, err)
		}
		tRec := time.Now()
		eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
		recMS := float64(time.Since(tRec).Microseconds()) / 1000.0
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
		t.Logf("[IncPrefill@200K d=%4d CUR] %.1f ms (%6.1f tok/s) reclaim=%.1fms wsMaxT=%d ring=%d | Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Rtr=%.1f MoE=%.1f LM=%.1f",
			d, pfMS, float64(d)/(pfMS/1000.0), recMS, wsMaxT, ringSlots,
			pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.QSAIdxMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS)

		// B. Compare against ForwardBatch(MaxBatchT=16) loop for d in [20, 48, 100, 200]!
		if d >= 20 && d <= 200 {
			_ = eng.RestoreCheckpoint(st, base200CP)
			decProf := &DecodeProfile{}
			eng.ProfileDecode = decProf
			tFB := time.Now()
			for off := 0; off < d; {
				end := off + MaxBatchT
				if end > d {
					end = d
				}
				isLast := end == d
				if _, err := eng.ForwardBatch(st, chunk[off:end], isLast, false, true); err != nil {
					t.Fatalf("ForwardBatch inc d=%d: %v", d, err)
				}
				off = end
			}
			fbMS := float64(time.Since(tFB).Microseconds()) / 1000.0
			eng.ProfileDecode = nil
			t.Logf("[IncPrefill@200K d=%4d  FB] %.1f ms (%6.1f tok/s) speedup=%.2fx | GDN=%.1f QSA1=%.1f QIdx=%.1f QSA2=%.1f MoE=%.1f CPU=%.1f LM=%.1f Com=%.1f",
				d, fbMS, float64(d)/(fbMS/1000.0), pfMS/fbMS,
				decProf.GDNPartAMS, decProf.QSAPart1MS, decProf.QSAIdxMS, decProf.QSAPart2MS, decProf.MoEWallMS, decProf.CPUMissMS, decProf.LMHeadMS, decProf.CommitMS)
		}
	}

	// =========================================================================
	// PHASE 4: Realistic 200K Agentic Decode (Pi Stochastic vs Greedy + MTP Sweep)
	// =========================================================================
	t.Logf("========== PHASE 4: 200K Agentic Decode (Real Pi temp=1.0/k=20/p=0.95 vs Greedy + MTP Tuning) ==========")
	// Build a clean append-1 prompt at 200K (or real next turn!)
	turn201 := sc.Turns[turn200Idx+1]
	_ = eng.RestoreCheckpoint(st, base200CP)
	// Run 1: Real Pi sampling (temp=1.0, top_k=20, top_p=0.95)
	runGen("P4_200K_PiStochastic_DefaultMTP", turn201.PromptTokens, 320, piSampling)

	// Run 2: Greedy (temp=0) on exact same 200K prompt
	_ = eng.RestoreCheckpoint(st, base200CP)
	runGen("P4_200K_Greedy_DefaultMTP", turn201.PromptTokens, 320, greedySampling)

	// Run 3: Real Pi sampling with MTP spec depth / cutoff sweep
	for _, cfg := range []struct {
		name string
		spec int
		cum  float32
	}{
		{"MTP_spec3_cum10", 3, 0.10},
		{"MTP_spec5_cum05", 5, 0.05},
		{"MTP_spec6_cum02", 6, 0.02},
		{"MTP_spec4_cum25", 4, 0.25},
	} {
		_ = eng.RestoreCheckpoint(st, base200CP)
		eng.mtpSpecOverride = cfg.spec
		eng.mtpCumOverride = cfg.cum
		runGen("P4_200K_Pi_"+cfg.name, turn201.PromptTokens, 320, piSampling)
	}
	eng.mtpSpecOverride = 0
	eng.mtpCumOverride = 0

	// Run 4: Measure real Pi turn-to-turn consecutive flow at 200K (3 consecutive real turns!)
	_ = eng.RestoreCheckpoint(st, base200CP)
	for k := 1; k <= 3 && turn200Idx+k < len(sc.Turns); k++ {
		tr := sc.Turns[turn200Idx+k]
		maxTok := tr.RecordedOutput
		if maxTok > 256 {
			maxTok = 256
		}
		// Ensure exact prefix append to measure steady-state Pi flow
		runGen(fmt.Sprintf("P4_200K_Consec_T%03d", tr.Turn), tr.PromptTokens, maxTok, piSampling)
	}

	// =========================================================================
	// PHASE 5: 10ns GPUProfiler Dispatch Breakdown (Prefill d=100, d=500 & Decode @ 200K)
	// =========================================================================
	t.Logf("========== PHASE 5: 10ns GPUProfiler Breakdown & RADV Pipeline Stats ==========")
	gp, err := NewGPUProfiler(eng.hsaCtx, 65536)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()

	// 5A. GPUProfile Incremental Prefill d=100 @ 200K
	_ = eng.RestoreCheckpoint(st, base200CP)
	gp.Reset()
	eng.AttachGPUProfiler(gp)
	tGP1 := time.Now()
	if _, err := eng.PrefillChunk(st, tailSource[:100], true, false); err != nil {
		t.Fatalf("GPUProf Prefill d=100: %v", err)
	}
	_ = gp.Flush()
	gp.SetWallMS(float64(time.Since(tGP1).Microseconds()) / 1000.0)
	eng.AttachGPUProfiler(nil)
	t.Logf("\n%s", gp.FormatSummary("Incremental Prefill d=100 @ 200K", 25))

	// 5B. GPUProfile Incremental Prefill d=500 @ 200K
	_ = eng.RestoreCheckpoint(st, base200CP)
	gp.Reset()
	eng.AttachGPUProfiler(gp)
	tGP2 := time.Now()
	if _, err := eng.PrefillChunk(st, tailSource[:500], true, false); err != nil {
		t.Fatalf("GPUProf Prefill d=500: %v", err)
	}
	_ = gp.Flush()
	gp.SetWallMS(float64(time.Since(tGP2).Microseconds()) / 1000.0)
	eng.AttachGPUProfiler(nil)
	t.Logf("\n%s", gp.FormatSummary("Incremental Prefill d=500 @ 200K", 25))

	// 5C. GPUProfile Stochastic Speculative Decode @ 200K (64 tokens) + Chrome Trace!
	_ = eng.RestoreCheckpoint(st, base200CP)
	// Prefill 16 tokens first without profiler so we profile pure decode!
	if _, err := eng.ForwardBatch(st, tailSource[:16], true, false, true); err != nil {
		t.Fatalf("prep decode: %v", err)
	}
	// Build prompt = st.Tokens + 1 token so Generate hits 100% prefix cache and enters decode immediately
	decPrompt := make([]int32, len(st.Tokens)+1)
	copy(decPrompt, st.Tokens)
	decPrompt[len(st.Tokens)] = tailSource[16]

	gp.Reset()
	gp.EnableTrace(true)
	eng.AttachGPUProfiler(gp)
	tGP3 := time.Now()
	resGP, err := eng.Generate(GenerateRequest{
		PromptTokens: decPrompt,
		MaxTokens:    64,
		Sampling:     piSampling,
	})
	_ = gp.Flush()
	gp.SetWallMS(float64(time.Since(tGP3).Microseconds()) / 1000.0)
	eng.AttachGPUProfiler(nil)
	if err != nil {
		t.Fatalf("GPUProf Decode: %v", err)
	}
	t.Logf("[GPUProf Decode] gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s under GPUProf)",
		len(resGP.Tokens), resGP.PrefillMS, resGP.DecodeMS, float64(len(resGP.Tokens))/(resGP.DecodeMS/1000.0))
	t.Logf("\n%s", gp.FormatSummary("Speculative Stochastic Decode (64 tok) @ 200K", 25))

	if traceOut := strings.TrimSpace(os.Getenv("SINFERENCE_PI_TRACE_OUT")); traceOut != "" {
		if err := gp.WriteChromeTrace(traceOut); err != nil {
			t.Logf("WriteChromeTrace error: %v", err)
		} else {
			t.Logf("Wrote Chrome Trace -> %s", traceOut)
		}
	}

	// 5D. RADV ACO Pipeline Static Stats (spills, L0I$>32KB, LOW_OCC)
	if pstats, err := eng.CollectPipelineStats(); err == nil {
		var flagged []PipelineStaticStat
		for _, s := range pstats {
			if s.SpilledSGPRs > 0 || s.SpilledVGPRs > 0 || s.ScratchSize > 0 || s.CodeSize > 32768 || (s.VGPRs > 128 && s.SubgroupsPerSIMD <= 4) {
				flagged = append(flagged, s)
			}
		}
		t.Logf("[RADV ACO Pipeline Stats] total=%d flagged=%d\n%s", len(pstats), len(flagged), FormatPipelineStatsTable(flagged))
	} else {
		t.Logf("CollectPipelineStats unavailable: %v", err)
	}
}
