package engine

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/tokenizer"
)

// extendSessionToPos extends an already-prefilled session (with >= 4096 real blocks in SysRAM GTT & idxPooled)
// to targetExtPos (multiple of 4) by tiling real KV pages and norm-preserving rotated/perturbed indexer blocks.
// This preserves realistic score distributions and Top-K heap behavior all the way to 1M tokens in ~1-2 seconds!
func extendSessionToPos(t *testing.T, eng *Engine, st *SessionState, targetExtPos int) {
	t.Helper()
	cfg := &eng.Cfg
	kd := cfg.IdxKeyDim
	targetExtPos = (targetExtPos / cfg.CompressRatio) * cfg.CompressRatio
	if targetExtPos <= st.Pos {
		return
	}
	targetPages := targetExtPos / 4
	targetBlocks := targetExtPos / cfg.CompressRatio

	// Ensure deterministic norm-preserving perturbation across all QSA layers
	for l := 0; l < cfg.BlockCount; l++ {
		if !eng.layers[l].isQSA {
			continue
		}
		ks := st.kvLayers[l]
		srcPages := ks.touchedPages
		if srcPages < 256 {
			t.Fatalf("layer %d has only %d real pages before extend", l, srcPages)
		}
		if growBytes := ks.EstimateSysGrowBytes(targetPages + 512); growBytes > 0 {
			eng.ensureSysRAMBudget(st, growBytes, true)
		}
		if err := ks.EnsureSysPages(eng.hsaCtx, targetPages+512); err != nil {
			t.Fatalf("EnsureSysPages(layer=%d, pages=%d): %v", l, targetPages+512, err)
		}
		// Tile real KV pages into segmented SysRAM GTT
		if eng.kvQuant.IsSealKV() && l < len(st.sealLayers) && st.sealLayers[l] != nil {
			sl := st.sealLayers[l]
			srcSealedP := sl.sealedEnd / 4
			targetSealed := ((targetExtPos - 256) / 16) * 16
			if targetSealed < sl.sealedEnd {
				targetSealed = sl.sealedEnd
			}
			targetSealedP := targetSealed / 4
			// Tile sealed pages [32 .. srcSealedP) into [srcSealedP .. targetSealedP)
			validP := srcSealedP - 32
			if validP < 64 {
				t.Fatalf("layer %d has only %d sealed pages before extend", l, validP)
			}
			for dstP := srcSealedP; dstP < targetSealedP; {
				n := validP
				if dstP+n > targetSealedP {
					n = targetSealedP - dstP
				}
				ks.CopySysPages(dstP, 32, n)
				dstP += n
			}
			ks.touchedPages = targetSealedP
			// Tile INT4 BMS meanBuf blocks [8 .. srcSealedB) into [srcSealedB .. targetSealedB)
			srcSealedB := sl.sealedEnd / 16
			targetSealedB := targetSealed / 16
			if growM := sl.EstimateMeanGrowBytes(targetSealedB + 64); growM > 0 {
				eng.ensureSysRAMBudget(st, growM, true)
			}
			if err := sl.EnsureMeanBlocks(eng.hsaCtx, targetSealedB+64); err != nil {
				t.Fatalf("EnsureMeanBlocks(layer=%d, blocks=%d): %v", l, targetSealedB+64, err)
			}
			recU32 := 2 * 68
			validB := srcSealedB - 8
			for dstB := srcSealedB; dstB < targetSealedB; {
				n := validB
				if dstB+n > targetSealedB {
					n = targetSealedB - dstB
				}
				copy(sl.hMeanU32[dstB*recU32:(dstB+n)*recU32], sl.hMeanU32[8*recU32:(8+n)*recU32])
				dstB += n
			}
			sl.sealedEnd = targetSealed
		} else {
			for dstP := srcPages; dstP < targetPages; {
				n := srcPages
				if dstP+n > targetPages {
					n = targetPages - dstP
				}
				ks.CopySysPages(dstP, 0, n)
				dstP += n
			}
			ks.touchedPages = targetPages
		}

		// Extend idxPooled[l] with norm-preserving pairwise Givens rotations + slight scale jitter
		// so every block is unique and Top-K scores are realistically spread across [0..targetBlocks-1].
		srcBlocks := len(st.idxPooled[l]) / kd
		if srcBlocks < 256 {
			t.Fatalf("layer %d has only %d real idxPooled blocks", l, srcBlocks)
		}
		needF32 := targetBlocks * kd
		if cap(st.idxPooled[l]) < needF32 {
			grown := make([]float32, needF32)
			copy(grown, st.idxPooled[l])
			st.idxPooled[l] = grown
		} else {
			st.idxPooled[l] = st.idxPooled[l][:needF32]
		}
		pool := st.idxPooled[l]
		for b := srcBlocks; b < targetBlocks; b++ {
			// Deterministic pseudo-random source block & Givens angle
			h := uint64(b)*0x9e3779b97f4a7c15 ^ uint64(l+1)*0xbf58476d1ce4e5b9
			h ^= h >> 30
			h *= 0xbf58476d1ce4e5b9
			h ^= h >> 27
			sb := int(h % uint64(srcBlocks))
			// Slight scale variation in [0.92, 1.04] + 2D rotation across pairs
			angle := float64(h&0xFFFF) / 65536.0 * (2.0 * math.Pi)
			c := float32(math.Cos(angle))
			s := float32(math.Sin(angle))
			// Blend lightly with original so old blocks remain moderately competitive without dominating
			scale := float32(0.92 + float64((h>>16)&0xFF)/255.0*0.12)
			src := pool[sb*kd : (sb+1)*kd]
			dst := pool[b*kd : (b+1)*kd]
			for d := 0; d < kd; d += 2 {
				x0 := src[d]
				x1 := src[d+1]
				dst[d] = (x0*c - x1*s) * scale
				dst[d+1] = (x0*s + x1*c) * scale
			}
		}
		st.syncIdxPooledS8(l, kd)
		st.idxKRaw[l].ResetAt(targetExtPos)
	}

	// Sync MTP indexer pool so MTP long-context indexing runs realistically too
	if eng.mtp != nil {
		m := eng.mtp
		srcB := len(m.idxPool) / kd
		if srcB >= 64 {
			needF32 := targetBlocks * kd
			if cap(m.idxPool) < needF32+1024*kd {
				grown := make([]float32, needF32, needF32+1024*kd)
				copy(grown, m.idxPool)
				m.idxPool = grown
			} else {
				m.idxPool = m.idxPool[:needF32]
			}
			for b := srcB; b < targetBlocks; b++ {
				sb := b % srcB
				copy(m.idxPool[b*kd:(b+1)*kd], m.idxPool[sb*kd:(sb+1)*kd])
			}
			m.syncIdxPoolS8(kd)
			m.idxKRaw.ResetAt(targetExtPos)
			m.kvPos = targetExtPos
		}
	}

	// Pad st.Tokens to targetExtPos so Generate() prefix matching reuses everything
	if len(st.Tokens) < targetExtPos {
		oldLen := len(st.Tokens)
		grown := make([]int32, targetExtPos)
		copy(grown, st.Tokens)
		for i := oldLen; i < targetExtPos; i++ {
			grown[i] = st.Tokens[i%oldLen]
		}
		st.Tokens = grown
	}
	st.Pos = targetExtPos
}

// evictOldVRAMKVPages evicts all VRAM-resident KV pages except the most recent keepRecentPages
// (simulating a sudden topic shift / long-range jump where selected past pages miss VRAM!).
func evictOldVRAMKVPages(eng *Engine, st *SessionState, keepRecentPages int) {
	for l := 0; l < eng.Cfg.BlockCount; l++ {
		if !eng.layers[l].isQSA {
			continue
		}
		ks := st.kvLayers[l]
		keepFrom := ks.touchedPages - keepRecentPages
		if keepFrom < 0 {
			keepFrom = 0
		}
		for s := 0; s < ks.resPages; s++ {
			lp := ks.slotToPage[s]
			if lp >= 0 && int(lp) < keepFrom {
				ks.pageToSlot[lp] = -1
				ks.hPageToSlot[lp] = -1
				ks.slotToPage[s] = -1
				ks.slotPinGen[s] = 0
				ks.slotRef[s] = 0
			}
		}
	}
}

// TestIssue18LongCtxDecodeProfileBench profiles Decode across 512 .. 960K (~1M) context boundaries
// (512 [shortCtx], 4K [post-2K cliff], 32K [VRAM window], 128K, 256K, 512K, 960K)
// for both T=1 Decode and MTP+Suffix Speculative Decode, plus KV-miss storm & 10ns GPUProfiler breakdowns.
func TestIssue18LongCtxDecodeProfileBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Issue #18 long-context decode benchmark in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}

	kvQuant := strings.TrimSpace(os.Getenv("SINFERENCE_KV_QUANT"))
	if kvQuant == "" {
		kvQuant = "int8"
	}
	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              testPLE,
		ProfilePath:          testProfile,
		MTPPath:              testMTP,
		DraftVocabPath:       testDraftVocab,
		KeepVRAMMiB:          1280,
		ElasticSysRAMKeepMiB: 4096,
		CopyRAMExperts:       true,
		KVResidentCells:      32768,
		KVQuant:              kvQuant,
		MaxContextLength:     1048576, // 1M YaRN context
		Adapt:                DefaultAdaptConfig(),
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	snap0 := eng.ElasticSnapshot()
	t.Logf("[Issue18 Env] kvQuant=%s maxCtx=%d kvRes=%d VRAM=%d exp (%d/%d segs, free=%dMiB) RAM=%d exp (%d segs, avail=%dMiB)",
		eng.kvQuant.String(), eng.maxCtx, eng.kvResCells, snap0.VRAMExperts, snap0.VRAMSegs, snap0.VRAMMaxSegs, snap0.VRAMFreeBytes>>20,
		snap0.RAMExperts, snap0.RAMLoadedSegs, snap0.RAMAvailBytes>>20)

	// Build diverse base corpus & realistic continuation prompt
	paragraphs := []string{
		"In modern GPU inference engines, Vulkan compute pipelines use Wave32 subgroup reductions and buffer device addresses to maximize GDDR6 bandwidth while minimizing host synchronization overhead.\n",
		"Paged KV caches split attention histories into fixed four-token blocks so that hot working sets stay in device-local VRAM while cold archival pages stream seamlessly from host-cached SysRAM GTT.\n",
		"Sparse block indexers project queries and mean-pooled keys into a compact subspace, scoring candidate pages with quantized INT8 dot products and selecting top-K blocks for grouped-query attention.\n",
		"Speculative decoding combines multi-token prediction drafters with suffix-tree n-gram matching to verify batches of candidate tokens in a single target forward pass, amortizing MoE expert reads.\n",
		"Adaptive expert residency tracks layer-wise routing frequencies across windows and swaps hot experts between SysRAM and VRAM asynchronously without stalling active compute submissions.\n",
		"Rotary position embeddings with YaRN frequency scaling preserve local phase resolution while interpolating low-frequency bands to support one-million-token context windows stably.\n",
	}
	var corpSB strings.Builder
	for i := 0; i < 650; i++ {
		corpSB.WriteString(fmt.Sprintf("[Log %04d] ", i))
		corpSB.WriteString(paragraphs[i%len(paragraphs)])
	}
	corpusToks := eng.Tokenizer.Encode(corpSB.String(), true)

	tailPrompt := tokenizer.FormatChatPrompt(
		"You are a concise, accurate systems engineering assistant.",
		"Write a clear technical overview explaining how long-context KV cache paging, sparse block indexing, and speculative verification interact on RDNA4 GPUs.",
		false,
	)
	tailToks := eng.Tokenizer.Encode(tailPrompt, true)
	// Pad tailToks to ~1024 tokens with real prose context before the question
	var tailPadSB strings.Builder
	for i := 0; i < 24; i++ {
		tailPadSB.WriteString(paragraphs[i%len(paragraphs)])
	}
	tailPadSB.WriteString("\nQuestion: Explain in detail how paged KV streaming, block indexing, and speculative decoding work together on RDNA4 GPUs.")
	tailFullPrompt := tokenizer.FormatChatPrompt("You are a concise systems engineering assistant.", tailPadSB.String(), false)
	tailFullToks := eng.Tokenizer.Encode(tailFullPrompt, true)
	t.Logf("[Corpus] base=%d tok, shortTail=%d tok, fullTail=%d tok", len(corpusToks), len(tailToks), len(tailFullToks))

	// Warmup clocks & pipelines
	{
		warmToks := eng.Tokenizer.Encode(tokenizer.FormatChatPrompt("", "Count 1 to 10.", false), true)
		if _, err := eng.Generate(GenerateRequest{PromptTokens: warmToks, MaxTokens: 16, Sampling: SamplingParams{Temperature: 0}}); err != nil {
			t.Fatalf("warmup: %v", err)
		}
	}

	// Context lengths to benchmark across all boundaries
	// Can be filtered via SINFERENCE_ISSUE18_LENS="512,4096,32768,131072,262144,524288,983040"
	targets := []int{512, 4096, 32768, 131072, 262144, 524288, 983040}
	if env := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE18_LENS")); env != "" {
		targets = nil
		for _, s := range strings.Split(env, ",") {
			var v int
			if _, err := fmt.Sscanf(strings.TrimSpace(s), "%d", &v); err == nil && v > 0 {
				targets = append(targets, v)
			}
		}
	}

	gp, err := NewGPUProfiler(eng.hsaCtx, 65536)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()

	argmax := func(v []float32) int32 {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}

	// Helper to prepare session at exact context length targetLen
	st := eng.activeSession
	seeded16K := false
	prepareAtLen := func(targetLen int) int32 {
		if targetLen <= 8192 {
			eng.ResetSession(st, false)
			if eng.mtp != nil {
				eng.mtp.Reset()
			}
			seeded16K = false
			// Build exact targetLen prompt ending with tailToks
			prefixNeed := targetLen - len(tailToks)
			if prefixNeed < 0 {
				prefixNeed = 0
			}
			prompt := make([]int32, 0, prefixNeed+len(tailToks))
			for len(prompt) < prefixNeed {
				rem := prefixNeed - len(prompt)
				if rem > len(corpusToks) {
					prompt = append(prompt, corpusToks...)
				} else {
					prompt = append(prompt, corpusToks[:rem]...)
				}
			}
			prompt = append(prompt, tailToks...)
			logits, err := eng.PrefillChunk(st, prompt, true, false)
			if err != nil {
				t.Fatalf("Prefill(%d): %v", targetLen, err)
			}
			return argmax(logits)
		}

		// >= 32K: seed 16,384 real tokens once, then incrementally extend + prefill realistic ~1K tail
		if !seeded16K {
			eng.ResetSession(st, false)
			if eng.mtp != nil {
				eng.mtp.Reset()
			}
			seedToks := make([]int32, 0, 16384)
			for len(seedToks) < 16384 {
				rem := 16384 - len(seedToks)
				if rem > len(corpusToks) {
					seedToks = append(seedToks, corpusToks...)
				} else {
					seedToks = append(seedToks, corpusToks[:rem]...)
				}
			}
			if _, err := eng.PrefillChunk(st, seedToks, false, false); err != nil {
				t.Fatalf("seed 16K prefill: %v", err)
			}
			seeded16K = true
		}
		extTarget := ((targetLen - len(tailFullToks)) / 4) * 4
		if extTarget < st.Pos {
			t.Fatalf("targets must be non-decreasing: have pos=%d want ext=%d", st.Pos, extTarget)
		}
		tExt := time.Now()
		extendSessionToPos(t, eng, st, extTarget)
		dtExt := time.Since(tExt)
		logits, err := eng.PrefillChunk(st, tailFullToks, true, false)
		if err != nil {
			t.Fatalf("tail prefill at %d: %v", targetLen, err)
		}
		t.Logf("  [Seed -> pos=%d] extend=%.1fms tailPrefill=%d tok", st.Pos, float64(dtExt.Microseconds())/1000.0, len(tailFullToks))
		return argmax(logits)
	}

	// Run T=1 Decode benchmark (direct ForwardBatch loop)
	benchT1 := func(label string, firstTok int32, steps int) {
		// Brief 2-step warmup
		tok := firstTok
		for w := 0; w < 2; w++ {
			lb, err := eng.ForwardBatch(st, []int32{tok}, true, false, true)
			if err != nil {
				t.Fatalf("%s warmup: %v", label, err)
			}
			tok = argmax(lb)
		}

		// 1. Clean timing (ProfileDecode = nil)
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()
		t0 := time.Now()
		for s := 0; s < steps; s++ {
			lb, err := eng.ForwardBatch(st, []int32{tok}, true, false, true)
			if err != nil {
				t.Fatalf("%s clean step %d: %v", label, s, err)
			}
			tok = argmax(lb)
		}
		dtClean := time.Since(t0)
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		hitPct := 100.0 * float64(h) / float64(max(h+mi, 1))
		cleanMS := float64(dtClean.Microseconds()) / 1000.0
		cleanTPS := float64(steps) / dtClean.Seconds()

		// 2. Profiled timing (DecodeProfile)
		prof := &DecodeProfile{}
		eng.ProfileDecode = prof
		t1 := time.Now()
		for s := 0; s < steps; s++ {
			lb, err := eng.ForwardBatch(st, []int32{tok}, true, false, true)
			if err != nil {
				t.Fatalf("%s prof step %d: %v", label, s, err)
			}
			tok = argmax(lb)
		}
		dtProf := time.Since(t1)
		eng.ProfileDecode = nil
		n := float64(max(prof.Steps, 1))
		t.Logf("[T=1 %-12s pos=%7d] CLEAN: %6.2f tok/s (%6.2f ms/step) expHit=%5.1f%% | PROF(%6.2fms): GDN=%.2f QSA1=%.2f QIdx=%.2f[p=%.2f s=%.2f tk=%.2f sl=%.2f] QSA2=%.2f(kvP=%.2f) MoE=%.2f CPU=%.2f LM=%.2f Com=%.2f | kvMiss=%.1f/step kvHit=%.1f/step",
			label, st.Pos, cleanTPS, cleanMS/float64(steps), hitPct,
			float64(dtProf.Microseconds())/1000.0/n,
			prof.GDNPartAMS/n, prof.QSAPart1MS/n, prof.QSAIdxMS/n,
			prof.QSAIdxPrepMS/n, prof.QSAIdxScoMS/n, prof.QSAIdxTopKMS/n, prof.QSAIdxSelMS/n,
			prof.QSAPart2MS/n, prof.KVPrepMS/n, prof.MoEWallMS/n, prof.CPUMissMS/n, prof.LMHeadMS/n, prof.CommitMS/n,
			float64(prof.KVPageMisses)/n, float64(prof.KVPageHits)/n)
	}

	// Run Speculative Decode (MTP + Suffix) via eng.Generate prefix reuse
	benchSpec := func(label string, maxTok int) {
		// Append 1 token so Generate reuses st.Tokens prefix with 0-ms prefill overhead!
		reqToks := make([]int32, len(st.Tokens)+1)
		copy(reqToks, st.Tokens)
		reqToks[len(st.Tokens)] = st.Tokens[len(st.Tokens)-1]

		// Clean run
		w0 := eng.Metrics.SpecWindows.Load()
		d0 := eng.Metrics.SpecDraftTokens.Load()
		a0 := eng.Metrics.SpecAcceptedTokens.Load()
		s0 := eng.Metrics.SuffixHits.Load()
		h0 := eng.Metrics.ExpertVRAMHits.Load()
		m0 := eng.Metrics.ExpertRAMMisses.Load()

		var ms0, ms1 runtime.MemStats
		runtime.ReadMemStats(&ms0)
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: reqToks,
			MaxTokens:    maxTok,
			Sampling:     SamplingParams{Temperature: 0},
		})
		runtime.ReadMemStats(&ms1)
		if err != nil {
			t.Fatalf("%s spec clean: %v", label, err)
		}
		gcCnt := ms1.NumGC - ms0.NumGC
		gcPauseMS := float64(ms1.PauseTotalNs-ms0.PauseTotalNs) / 1e6
		w := eng.Metrics.SpecWindows.Load() - w0
		dr := eng.Metrics.SpecDraftTokens.Load() - d0
		ac := eng.Metrics.SpecAcceptedTokens.Load() - a0
		sf := eng.Metrics.SuffixHits.Load() - s0
		h := eng.Metrics.ExpertVRAMHits.Load() - h0
		mi := eng.Metrics.ExpertRAMMisses.Load() - m0
		hitPct := 100.0 * float64(h) / float64(max(h+mi, 1))
		accPct := 100.0 * float64(ac) / float64(max(dr, 1))
		tpw := float64(max(len(res.Tokens)-1, 0)) / float64(max(w, 1))
		cleanTPS := float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
		msPerWin := res.DecodeMS / float64(max(w, 1))

		// Profiled run (same continuing session)
		reqToks2 := make([]int32, len(st.Tokens)+1)
		copy(reqToks2, st.Tokens)
		reqToks2[len(st.Tokens)] = st.Tokens[len(st.Tokens)-1]
		prof := &DecodeProfile{}
		eng.ProfileDecode = prof
		res2, err := eng.Generate(GenerateRequest{
			PromptTokens: reqToks2,
			MaxTokens:    maxTok,
			Sampling:     SamplingParams{Temperature: 0},
		})
		eng.ProfileDecode = nil
		if err != nil {
			t.Fatalf("%s spec prof: %v", label, err)
		}
		n := float64(max(prof.Steps, 1))
		idxVRAM := 0
		idxTotal := 0
		for l := 0; l < eng.Cfg.BlockCount; l++ {
			if eng.layers[l].isQSA && l < len(st.idxPoolS8Buf) && st.idxPoolS8Buf[l] != nil {
				idxTotal++
				if st.idxPoolS8VRAM[l] {
					idxVRAM++
				}
			}
		}
		snap := eng.ElasticSnapshot()
		t.Logf("[SPEC %-11s pos=%7d] CLEAN: %6.2f tok/s (%6.2f ms/win, %.2f tok/win, acc=%4.1f%% suf=%d/%d expHit=%5.1f%% gen=%d gc=%d/%.1fms) | PROF ms/win(steps=%d,tok=%d,1cb=%d,wide9+=%d,dInit=%.1fms): GDN=%.2f QSA1=%.2f QIdx=%.2f[p=%.2f s=%.2f tk=%.2f sl=%.2f] QSA2=%.2f(kvP=%.2f) CPU=%.2f LM=%.2f MTP=%.2f PopKV=%.2f Com=%.2f | kvMiss=%.1f/win | idxVRAM=%d/%d vramExp=%d ramExp=%d freeVRAM=%dMiB",
			label, st.Pos, cleanTPS, msPerWin, tpw, accPct, sf, w, hitPct, len(res.Tokens), gcCnt, gcPauseMS,
			prof.Steps, len(res2.Tokens), prof.Long1CBHits, prof.WideT9PlusCalls, prof.DraftInitMS,
			prof.GDNPartAMS/n, prof.QSAPart1MS/n, prof.QSAIdxMS/n,
			prof.QSAIdxPrepMS/n, prof.QSAIdxScoMS/n, prof.QSAIdxTopKMS/n, prof.QSAIdxSelMS/n,
			prof.QSAPart2MS/n, prof.KVPrepMS/n, prof.CPUMissMS/n, prof.LMHeadMS/n,
			prof.MTPDraftMS/n, prof.MTPPopKVMS/n, prof.CommitMS/n,
			float64(prof.KVPageMisses)/n, idxVRAM, idxTotal, snap.VRAMExperts, snap.RAMExperts, snap.VRAMFreeBytes>>20)
	}

	// GPUProfiler snapshot at key lengths
	gpuProfLengths := map[int]bool{512: true, 4096: true, 131072: true, 983040: true}

	for _, targetLen := range targets {
		label := fmt.Sprintf("%dK", targetLen/1024)
		if targetLen < 1024 {
			label = fmt.Sprintf("%d", targetLen)
		}
		t.Logf("==================== Context Target: %s (%d tokens) ====================", label, targetLen)
		firstTok := prepareAtLen(targetLen)

		// 1. Steady-state T=1 Decode
		t1Steps := 24
		if targetLen >= 524288 {
			t1Steps = 16
		}
		benchT1(label+"-steady", firstTok, t1Steps)

		// 2. Steady-state Speculative Decode (MTP + Suffix)
		specToks := 48
		if targetLen >= 524288 {
			specToks = 32
		}
		benchSpec(label+"-steady", specToks)

		// 3. For > 32K: simulate topic-shift / KV-miss storm by evicting old VRAM KV pages
		if targetLen > 32768 {
			evictOldVRAMKVPages(eng, st, 256)
			benchT1(label+"-kvMiss", firstTok, 12)
			evictOldVRAMKVPages(eng, st, 256)
			benchSpec(label+"-kvMiss", 24)
		}

		// 4. 10ns GPUProfiler breakdown at key lengths (T=1, 4 steps + T=4 verify, 2 steps)
		if gpuProfLengths[targetLen] {
			eng.AttachGPUProfiler(gp)
			gp.Reset()
			t0 := time.Now()
			tok := firstTok
			for s := 0; s < 4; s++ {
				lb, err := eng.ForwardBatch(st, []int32{tok}, true, false, true)
				if err != nil {
					t.Fatalf("gpuprof T=1 at %s: %v", label, err)
				}
				tok = argmax(lb)
			}
			gp.SetWallMS(float64(time.Since(t0).Microseconds()) / 1000.0)
			t.Logf("\n%s", gp.FormatSummary(fmt.Sprintf("Decode T=1 x4 at %s (pos=%d)", label, st.Pos), 20))

			gp.Reset()
			t0 = time.Now()
			batch := []int32{tok, tok, tok, tok}
			for s := 0; s < 2; s++ {
				if _, err := eng.ForwardBatch(st, batch, true, false, false); err != nil {
					t.Fatalf("gpuprof T=4 at %s: %v", label, err)
				}
				if err := eng.CommitBatch(st, 2); err != nil {
					t.Fatalf("gpuprof CommitBatch at %s: %v", label, err)
				}
			}
			gp.SetWallMS(float64(time.Since(t0).Microseconds()) / 1000.0)
			eng.AttachGPUProfiler(nil)
			t.Logf("\n%s", gp.FormatSummary(fmt.Sprintf("Decode T=4 x2 at %s (pos=%d)", label, st.Pos), 20))
		}
	}
}

// TestIssue18GPUDecodeIdxExactMatch proves that the GPU-resident Decode QSA Block Indexer
// (1-CB preRecChain47Long + per-layer GPU Indexer + async Queue-2 KV promotion) matches the
// reference CPU S8 Indexer at 4K (post-2K cliff) and 40K (>32K KV streaming) across T=1, T=4 rollback, and E2E!
func TestIssue18GPUDecodeIdxExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Issue #18 exact match test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		KeepVRAMMiB:        1280,
		CopyRAMExperts:     true,
		KVResidentCells:    32768,
		MaxContextLength:   262144,
		DisableSpeculative: true,
		Adapt:              AdaptConfig{Enabled: false}, // fixed residency for bit-fair comparison
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	argmax := func(v []float32) int32 {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}

	for _, tc := range []struct {
		name        string
		needle      string
		targetChars int
		stepsT1     int
	}{
		{"4K-post2K", "COBALT-1804-ALPHA", 18000, 24},
		{"40K-kvStream", "NEON-1840-OMEGA", 190000, 24},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Use an open-ended continuation question (includes Needle + 3-sentence explanation so T=4 runs on real prose, not post-EOS!)
			prompt := strings.Replace(
				buildNeedleHaystackPrompt(tc.needle, tc.targetChars),
				"Answer with the code only, with no extra explanation.",
				"First state the exact code, then explain in 3 detailed sentences why archival verification codes matter.",
				1,
			)
			toks := eng.Tokenizer.Encode(prompt, true)
			t.Logf("[%s] prompt=%d tokens (kvRes=%d)", tc.name, len(toks), eng.kvResCells)

			// First obtain natural greedy continuation tokens from FP32 reference so T=4 tests realistic draft tokens
			runSeq := func(useGPU bool, optIn bool, specFeed []int32) (t1Logits [][]float32, t4Logits [][]float32, outText string, nextFeed []int32) {
				eng.optInFast = optIn
				eng.disableGPUDecodeIdx = !useGPU
				st := eng.activeSession
				eng.ResetSession(st, false)
				l0, err := eng.PrefillChunk(st, toks, true, false)
				if err != nil {
					t.Fatalf("Prefill: %v", err)
				}
				nextTok := argmax(l0)
				var gen []int32
				for s := 0; s < tc.stepsT1; s++ {
					gen = append(gen, nextTok)
					if nextTok == 248044 || nextTok == 248046 {
						break
					}
					lb, err := eng.ForwardBatch(st, []int32{nextTok}, true, false, true)
					if err != nil {
						t.Fatalf("T=1 step %d (gpu=%v): %v", s, useGPU, err)
					}
					t1Logits = append(t1Logits, append([]float32(nil), lb...))
					nextTok = argmax(lb)
				}
				outText = eng.Tokenizer.Decode(gen, true)

				// Also verify T=4 speculative verify + partial CommitBatch(2) rollback on natural prose!
				if specFeed == nil {
					// Record 8 natural greedy tokens as realistic T=4 draft batches
					cur := nextTok
					for k := 0; k < 8; k++ {
						nextFeed = append(nextFeed, cur)
						lb, err := eng.ForwardBatch(st, []int32{cur}, true, false, true)
						if err != nil {
							t.Fatalf("seed feed %d: %v", k, err)
						}
						cur = argmax(lb)
					}
					return
				}
				for w := 0; w < 3; w++ {
					off := w * 2
					batch := []int32{specFeed[off], specFeed[off+1], specFeed[off+2], specFeed[off+3]}
					lb, err := eng.ForwardBatch(st, batch, true, false, false)
					if err != nil {
						t.Fatalf("T=4 win %d (gpu=%v): %v", w, useGPU, err)
					}
					t4Logits = append(t4Logits, append([]float32(nil), lb[:eng.Cfg.VocabSize]...))
					t4Logits = append(t4Logits, append([]float32(nil), lb[eng.Cfg.VocabSize:2*eng.Cfg.VocabSize]...))
					if err := eng.CommitBatch(st, 2); err != nil {
						t.Fatalf("CommitBatch (gpu=%v): %v", useGPU, err)
					}
				}
				return
			}

			_, _, _, feed := runSeq(false, false, nil)
			fp32T1, fp32T4, fp32Out, _ := runSeq(false, false, feed)
			refT1, refT4, refOut, _ := runSeq(false, true, feed)
			gpuT1, gpuT4, gpuOut, _ := runSeq(true, true, feed)
			eng.optInFast = true
			eng.disableGPUDecodeIdx = false

			t.Logf("[%s] FP32=%q | CPU_S8=%q | GPU_S8=%q", tc.name, fp32Out, refOut, gpuOut)
			if !strings.Contains(refOut, tc.needle) || !strings.Contains(gpuOut, tc.needle) {
				t.Fatalf("[%s] needle %q missing: cpu=%q gpu=%q", tc.name, tc.needle, refOut, gpuOut)
			}
			if len(refT1) != len(gpuT1) {
				t.Fatalf("[%s] T=1 length mismatch: cpu=%d gpu=%d", tc.name, len(refT1), len(gpuT1))
			}
			maxKL1vsCPU := 0.0
			for i := range refT1 {
				klC, tc8, tg := klDivAndTop1(refT1[i], gpuT1[i])
				_, tf, _ := klDivAndTop1(fp32T1[i], gpuT1[i])
				if klC > maxKL1vsCPU {
					maxKL1vsCPU = klC
				}
				if tc8 != tg || tf != tg {
					t.Fatalf("[%s] T=1 step %d top1 mismatch: fp32=%d cpu8=%d gpu8=%d KL_vs_cpu8=%.3e", tc.name, i, tf, tc8, tg, klC)
				}
			}
			maxKL4vsCPU := 0.0
			maxKL4MinRef := 0.0
			for i := range refT4 {
				klGvsF, tr, tg := klDivAndTop1(fp32T4[i], gpuT4[i])
				klCvsF, _, tc8 := klDivAndTop1(fp32T4[i], refT4[i])
				klGvsC, _, _ := klDivAndTop1(refT4[i], gpuT4[i])
				t.Logf("[%s] T=4 entry %d: top1(fp32=%d cpu8=%d gpu8=%d) | KL(GPU vs CPU8)=%.3e | KL(GPU vs FP32)=%.3e | KL(CPU8 vs FP32)=%.3e",
					tc.name, i, tr, tc8, tg, klGvsC, klGvsF, klCvsF)
				if klGvsC > maxKL4vsCPU {
					maxKL4vsCPU = klGvsC
				}
				minRef := klGvsC
				if klGvsF < minRef {
					minRef = klGvsF
				}
				if minRef > maxKL4MinRef {
					maxKL4MinRef = minRef
				}
				if tr != tg || tc8 != tg {
					t.Fatalf("[%s] T=4 entry %d top1 mismatch: fp32=%d cpu8=%d gpu8=%d KL_vs_cpu8=%.3e", tc.name, i, tr, tc8, tg, klGvsC)
				}
			}
			t.Logf("[%s] EXACT PASS: T=1 %d/%d top1 match (maxKL_GPU_vs_CPU8=%.3e) | T=4+CommitBatch %d/%d top1 match (maxKL_GPU_vs_CPU8=%.3e, maxMinRefKL=%.3e)",
				tc.name, len(fp32T1), len(fp32T1), maxKL1vsCPU, len(fp32T4), len(fp32T4), maxKL4vsCPU, maxKL4MinRef)
			if maxKL1vsCPU > 1e-3 || maxKL4MinRef > 1e-3 || maxKL4vsCPU > 5e-3 {
				t.Fatalf("[%s] GPU KL exceeded threshold: T1_vs_CPU8=%.3e T4_minRef=%.3e T4_vs_CPU8=%.3e", tc.name, maxKL1vsCPU, maxKL4MinRef, maxKL4vsCPU)
			}
		})
	}
}

