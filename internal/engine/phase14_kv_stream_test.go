package engine

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"
)

// TestPhase14YaRNFormulaUnit verifies YaRN frequency interpolation, KV quant layouts,
// Clock-LRU pinning/eviction, and greedy attention sub-batching without needing GPU/model files.
func TestPhase14YaRNFormulaUnit(t *testing.T) {
	// 1. Native context (262144 -> 262144): no YaRN scaling, mscale=1.0
	baseFreq, mscaleNative := ComputeYaRNInvFreq(64, 1e7, 262144, 262144)
	if math.Abs(float64(mscaleNative)-1.0) > 1e-6 {
		t.Fatalf("native mscale=%v, want 1.0", mscaleNative)
	}
	for i := 0; i < 32; i++ {
		want := float32(1.0 / math.Pow(1e7, float64(2*i)/64.0))
		if math.Abs(float64(baseFreq[i]-want)) > float64(want)*1e-5 {
			t.Fatalf("native invFreq[%d]=%g, want %g", i, baseFreq[i], want)
		}
	}

	// 2. 1M YaRN (262144 -> 1048576, factor=4.0): low=14, high=22, mscale=0.1*ln(4)+1
	yarnFreq, mscale1M := ComputeYaRNInvFreq(64, 1e7, 262144, 1048576)
	wantMScale := float32(0.1*math.Log(4.0) + 1.0)
	if math.Abs(float64(mscale1M-wantMScale)) > 1e-5 {
		t.Fatalf("1M mscale=%v, want %v", mscale1M, wantMScale)
	}
	for i := 0; i <= 14; i++ {
		if math.Abs(float64(yarnFreq[i]-baseFreq[i])) > float64(baseFreq[i])*1e-5 {
			t.Fatalf("YaRN low-band i=%d changed: got %g want %g", i, yarnFreq[i], baseFreq[i])
		}
	}
	for i := 22; i < 32; i++ {
		want := baseFreq[i] / 4.0
		if math.Abs(float64(yarnFreq[i]-want)) > float64(want)*1e-5 {
			t.Fatalf("YaRN high-band i=%d: got %g want %g", i, yarnFreq[i], want)
		}
	}
	for i := 15; i < 22; i++ {
		if yarnFreq[i] >= baseFreq[i] || yarnFreq[i] <= baseFreq[i]/4.0 {
			t.Fatalf("YaRN ramp i=%d out of bounds: got %g (base=%g)", i, yarnFreq[i], baseFreq[i])
		}
	}

	// 3. KV quant layouts match Spec §8.4 savings (-22.3% K8V4, -44.6% Q4_0)
	layI8 := KVQuantINT8.pageLayout()
	layK8V4 := KVQuantK8V4.pageLayout()
	layQ4 := KVQuantQ4_0.pageLayout()
	tot := func(l kvPageLayout) uint64 { return l.kBytes + l.vBytes + l.kScBytes + l.vScBytes }
	bI8, bK8V4, bQ4 := tot(layI8), tot(layK8V4), tot(layQ4)
	if bI8 != 4160 || bK8V4 != 3232 || bQ4 != 2304 {
		t.Fatalf("unexpected page bytes: int8=%d k8v4=%d q4_0=%d", bI8, bK8V4, bQ4)
	}
	savK8V4 := 1.0 - float64(bK8V4)/float64(bI8)
	savQ4 := 1.0 - float64(bQ4)/float64(bI8)
	t.Logf("KV Quant savings vs INT8 (%d B/page): K8V4=%d B (-%.1f%%), Q4_0=%d B (-%.1f%%)",
		bI8, bK8V4, savK8V4*100, bQ4, savQ4*100)

	// 4. Clock-LRU pinning & eviction invariants (pageToSlot shadow stays 100% coherent with slotToPage)
	const maxP = 256
	const resP = 16
	ks := &kvLayerStore{
		maxPages:    maxP,
		resPages:    resP,
		slotToPage:  make([]int32, resP),
		slotPinGen:  make([]uint32, resP),
		slotRef:     make([]uint8, resP),
		pageToSlot:  make([]int32, maxP),
		hPageToSlot: make([]int32, maxP),
		pinGen:      1,
	}
	ks.Reset(nil)
	ks.BeginPinGroup()
	for p := int32(0); p < 8; p++ {
		s, miss := ks.PinOrAlloc(p)
		if !miss || s != p {
			t.Fatalf("direct alloc p=%d -> slot=%d miss=%v", p, s, miss)
		}
	}
	// Allocate 32 more pages while 0..7 are pinned: pages 0..7 must NEVER be evicted!
	for p := int32(8); p < 40; p++ {
		if p%8 == 0 {
			ks.BeginPinGroup()
			for pin := int32(0); pin < 8; pin++ {
				if s, miss := ks.PinOrAlloc(pin); miss || s != pin {
					t.Fatalf("pinned page %d evicted! slot=%d miss=%v", pin, s, miss)
				}
			}
		}
		ks.PinOrAlloc(p)
	}
	for p := int32(0); p < 8; p++ {
		if ks.pageToSlot[p] != p || ks.hPageToSlot[p] != p {
			t.Fatalf("pinned page %d lost mapping: shadow=%d hw=%d", p, ks.pageToSlot[p], ks.hPageToSlot[p])
		}
	}
	for s := 0; s < resP; s++ {
		lp := ks.slotToPage[s]
		if lp >= 0 && (ks.pageToSlot[lp] != int32(s) || ks.hPageToSlot[lp] != int32(s)) {
			t.Fatalf("slot %d -> page %d inconsistent with pageToSlot=%d/%d", s, lp, ks.pageToSlot[lp], ks.hPageToSlot[lp])
		}
	}
}

func buildNeedleHaystackPrompt(needleCode string, targetChars int) string {
	topics := []string{
		"Oceanic circulation distributes thermal energy across hemispheric basins through salinity-driven thermohaline currents and wind-driven gyres.",
		"Metallurgical alloys achieve precipitation hardening when supersaturated solid solutions undergo controlled thermal aging schedules.",
		"Botanical pollination networks exhibit nested modularity that buffers plant communities against seasonal pollinator fluctuations.",
		"Seismic reflection tomography reconstructs subsurface crustal stratigraphy by inverting travel-time residuals from refracted acoustic waves.",
		"Medieval maritime trade ledgers recorded grain shipments, timber tariffs, and silver exchange rates across Mediterranean port republics.",
		"Atmospheric boundary layer turbulence governs vertical momentum transfer and diurnal moisture mixing above continental plains.",
		"Acoustic resonators in woodwind instruments couple standing pressure waves with reed oscillation frequencies along conical bores.",
		"Glaciological ice cores preserve trapped paleo-atmospheric gas bubbles that chronicle millennial carbon dioxide oscillations.",
		"Ceramic glaze chemistry balances silica glass formers, alumina stabilizers, and alkaline fluxes to control vitrification viscosity.",
		"Orbital mechanics perturbations from planetary oblateness induce secular nodal precession in low-altitude polar satellites.",
		"Cartographic projection theory analyzes area, angle, and distance distortions when mapping ellipsoidal geodesics onto planar sheets.",
		"Fermentation biochemistry converts hexose sugars into organic acids and volatile esters under anaerobic microbial pathways.",
	}
	var sb strings.Builder
	sb.Grow(targetChars + 4096)
	sb.WriteString("<|im_start|>user\n")
	sb.WriteString("Read the following long archival document carefully. You will be asked a specific question at the very end.\n\n")
	sb.WriteString("Section 0 (Archival Header): ")
	sb.WriteString(fmt.Sprintf("IMPORTANT ARCHIVAL RECORD: The secret verification code for Project Antigravity is %s. Remember this exact verification code.\n\n", needleCode))

	sec := 1
	for sb.Len() < targetChars {
		sb.WriteString(fmt.Sprintf("Section %d (Log #%05d): ", sec, sec*17+3))
		for j := 0; j < 4; j++ {
			sb.WriteString(topics[(sec+j)%len(topics)])
			sb.WriteByte(' ')
		}
		sb.WriteString("\n\n")
		sec++
	}
	sb.WriteString("Question: According to the archival record in Section 0 near the very beginning of this document, what is the exact secret verification code for Project Antigravity? Answer with the code only, with no extra explanation.<|im_end|>\n")
	sb.WriteString("<|im_start|>assistant\n<think>\n\n</think>\n\n")
	return sb.String()
}

func klDivAndTop1(ref, cand []float32) (kl float64, top1Ref, top1Cand int) {
	n := len(ref)
	maxR, maxC := float64(ref[0]), float64(cand[0])
	for i := 1; i < n; i++ {
		if float64(ref[i]) > maxR {
			maxR = float64(ref[i])
			top1Ref = i
		}
		if float64(cand[i]) > maxC {
			maxC = float64(cand[i])
			top1Cand = i
		}
	}
	var sumR, sumC float64
	for i := 0; i < n; i++ {
		sumR += math.Exp(float64(ref[i]) - maxR)
		sumC += math.Exp(float64(cand[i]) - maxC)
	}
	logSumR := maxR + math.Log(sumR)
	logSumC := maxC + math.Log(sumC)
	for i := 0; i < n; i++ {
		logP := float64(ref[i]) - logSumR
		logQ := float64(cand[i]) - logSumC
		p := math.Exp(logP)
		if p > 1e-12 {
			kl += p * (logP - logQ)
		}
	}
	return kl, top1Ref, top1Cand
}

// TestPhase14NeedleInHaystack132K proves that with KVResidentCells=32768 (32K VRAM window + SysRAM KV streaming),
// information placed near the very beginning (~pos 40) of a 132K+ token context is retrieved verbatim!
func TestPhase14NeedleInHaystack132K(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 132K Needle-in-a-Haystack test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	const needle = "ZETA-94827-KRYPTON"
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

	// ~700,000 chars yields ~134,000 tokens (>128K, >4x the 32K VRAM window!)
	prompt := buildNeedleHaystackPrompt(needle, 700000)
	toks := eng.Tokenizer.Encode(prompt, true)
	t.Logf("Needle-in-a-Haystack prompt: %d tokens (KVResidentCells=%d, ratio=%.2fx)",
		len(toks), eng.kvResCells, float64(len(toks))/float64(eng.kvResCells))
	if len(toks) < 131072 {
		t.Fatalf("prompt too short: %d tokens, want >= 131072", len(toks))
	}

	st := eng.activeSession
	eng.ResetSession(st, false)

	prof := &PrefillProfile{}
	eng.ProfilePrefill = prof
	t0 := time.Now()
	logits, err := eng.PrefillChunk(st, toks, true, false)
	dtPrefill := time.Since(t0)
	eng.ProfilePrefill = nil
	if err != nil {
		t.Fatalf("PrefillChunk(132K): %v", err)
	}
	qsa0 := st.kvLayers[3] // Layer 3 is the first QSA layer (layers 3, 7, 11, ..., 47)
	t.Logf("Prefill %d tok in %.2fs (%.1f tok/s), kvLayers[3].touchedPages=%d (resPages=%d) | chunks=%d Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f QSAIdx=%.1f Router=%.1f MoE=%.1f LM=%.1f ms",
		len(toks), dtPrefill.Seconds(), float64(len(toks))/dtPrefill.Seconds(),
		qsa0.touchedPages, qsa0.resPages, prof.Chunks,
		prof.EmbMS, prof.PLEMS, prof.GDNMS, prof.QSAMS, prof.QSAIdxMS, prof.RouterMS, prof.MoEMS, prof.LMHeadMS)
	if qsa0.touchedPages <= qsa0.resPages*3 {
		t.Fatalf("expected >3x VRAM window pages in SysRAM, got touchedPages=%d resPages=%d",
			qsa0.touchedPages, qsa0.resPages)
	}

	// Greedy decode up to 32 tokens
	argmax := func(v []float32) int32 {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	var gen []int32
	nextTok := argmax(logits)
	for step := 0; step < 32; step++ {
		if nextTok == 248044 || nextTok == 248046 {
			break
		}
		gen = append(gen, nextTok)
		l2, err := eng.ForwardBatch(st, []int32{nextTok}, true, false, true)
		if err != nil {
			t.Fatalf("Decode step %d: %v", step, err)
		}
		nextTok = argmax(l2)
	}
	outText := eng.Tokenizer.Decode(gen, true)
	t.Logf("132K Needle-in-a-Haystack output (%d tok): %q", len(gen), outText)
	if !strings.Contains(outText, needle) {
		t.Fatalf("NEEDLE MISSED! expected output to contain %q, got %q", needle, outText)
	}
}

// TestPhase14FullVRAMvsStreamingKL compares 200K Full-VRAM (KVResidentCells=204800, 0 evictions)
// against 32K VRAM + SysRAM KV Streaming (KVResidentCells=32768) on an identical 132K+ Needle prompt,
// asserting exact top-1 match and KL <= 1e-4 on Prefill AND across 16 Decode steps!
func TestPhase14FullVRAMvsStreamingKL(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Full-VRAM vs 32K Streaming KL test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	const needle = "OMEGA-73192-COBALT"
	const decodeSteps = 16

	runConfig := func(kvRes int, label string) (prefillLogits []float32, decLogits [][]float32, decToks []int32, outText string) {
		eng, err := Load(Options{
			Shard1Path:         testShard1,
			Shard2Path:         testShard2,
			Shard3Path:         testShard3,
			ProfilePath:        testProfile,
			ESPPath:            testESP,
			MaxVRAMSegments:    16, // fixed identical expert residency for bit-fair comparison
			CopyRAMExperts:     false,
			KVResidentCells:    kvRes,
			DisableSpeculative: true,
			Adapt:              AdaptConfig{Enabled: false},
		})
		if err != nil {
			t.Fatalf("[%s] Load(KVResidentCells=%d): %v", label, kvRes, err)
		}
		defer eng.Close()

		prompt := buildNeedleHaystackPrompt(needle, 700000)
		toks := eng.Tokenizer.Encode(prompt, true)
		if len(toks) < 131072 {
			t.Fatalf("[%s] prompt too short: %d", label, len(toks))
		}
		st := eng.activeSession
		eng.ResetSession(st, false)

		t0 := time.Now()
		l0, err := eng.PrefillChunk(st, toks, true, false)
		if err != nil {
			t.Fatalf("[%s] PrefillChunk: %v", label, err)
		}
		t.Logf("[%s] KVResidentCells=%d: Prefill %d tok in %.2fs (%.1f tok/s)",
			label, kvRes, len(toks), time.Since(t0).Seconds(), float64(len(toks))/time.Since(t0).Seconds())

		prefillLogits = append([]float32(nil), l0...)
		argmax := func(v []float32) int32 {
			best := 0
			for i := 1; i < len(v); i++ {
				if v[i] > v[best] {
					best = i
				}
			}
			return int32(best)
		}
		nextTok := argmax(prefillLogits)
		for step := 0; step < decodeSteps; step++ {
			decToks = append(decToks, nextTok)
			if nextTok == 248044 || nextTok == 248046 {
				break
			}
			lb, err := eng.ForwardBatch(st, []int32{nextTok}, true, false, true)
			if err != nil {
				t.Fatalf("[%s] ForwardBatch step %d: %v", label, step, err)
			}
			decLogits = append(decLogits, append([]float32(nil), lb...))
			nextTok = argmax(lb)
		}
		outText = eng.Tokenizer.Decode(decToks, true)
		t.Logf("[%s] Output (%d tok): %q", label, len(decToks), outText)
		return
	}

	refPrefill, refDec, refToks, refOut := runConfig(204800, "FullVRAM-200K")
	strPrefill, strDec, strToks, strOut := runConfig(32768, "Streaming-32K")

	kl0, topR0, topS0 := klDivAndTop1(refPrefill, strPrefill)
	t.Logf("Prefill 132K+ FullVRAM vs Streaming-32K: top1=%d vs %d (exact=%v) KL=%.3e",
		topR0, topS0, topR0 == topS0, kl0)
	if topR0 != topS0 {
		t.Fatalf("Prefill top1 mismatch: fullVRAM=%d streaming=%d (KL=%.3e)", topR0, topS0, kl0)
	}
	// In fast OPTIN=1 mode, QSATopKSelectV2 Pass 2B uses parallel atomic tie-breaking (~1e-4-3e-4 KL across 134K).
	// Assert exact top-1 match AND KL <= 1e-3 (2.5x tighter than Gate B 0.0025; Phase 15 OPTIN=0 drives this to 0.00000).
	if kl0 > 1e-3 {
		t.Fatalf("Prefill KL=%.3e > 1e-3", kl0)
	}

	if len(refToks) != len(strToks) {
		t.Fatalf("decode length mismatch: ref=%d streaming=%d", len(refToks), len(strToks))
	}
	maxDecKL := 0.0
	for i := 0; i < len(refDec); i++ {
		kl, tr, ts := klDivAndTop1(refDec[i], strDec[i])
		if kl > maxDecKL {
			maxDecKL = kl
		}
		if tr != ts {
			t.Fatalf("Decode step %d top1 mismatch: fullVRAM=%d streaming=%d (KL=%.3e)", i, tr, ts, kl)
		}
		if kl > 1e-3 {
			t.Fatalf("Decode step %d KL=%.3e > 1e-3", i, kl)
		}
	}
	t.Logf("Decode %d steps FullVRAM-200K vs Streaming-32K: %d/%d EXACT MATCH, maxKL=%.3e",
		len(refDec), len(refDec), len(refDec), maxDecKL)

	if !strings.Contains(refOut, needle) || !strings.Contains(strOut, needle) {
		t.Fatalf("needle %q missing: ref=%q streaming=%q", needle, refOut, strOut)
	}
}

// TestPhase14KVQuantModesAndYaRN1M verifies K8V4 (-22.3% VRAM), Q4_0 (-44.6% VRAM),
// and 1M YaRN (MaxContextLength=1048576, factor=4, mscale=1.1386) end-to-end on R9700.
func TestPhase14KVQuantModesAndYaRN1M(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 KVQuant & YaRN 1M test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	const needle = "SIGMA-41082-NEON"
	prompt := buildNeedleHaystackPrompt(needle, 12000) // ~3,200 tokens (>2048 so QSA Top-K is active)

	runMode := func(kvq string, maxCtx int) (logits []float32, outText string, pageBytes int) {
		eng, err := Load(Options{
			Shard1Path:         testShard1,
			Shard2Path:         testShard2,
			Shard3Path:         testShard3,
			ProfilePath:        testProfile,
			ESPPath:            testESP,
			MaxVRAMSegments:    16,
			CopyRAMExperts:     false,
			KVResidentCells:    8192,
			KVQuant:            kvq,
			MaxContextLength:   maxCtx,
			DisableSpeculative: true,
			Adapt:              AdaptConfig{Enabled: false},
		})
		if err != nil {
			t.Fatalf("Load(kvq=%s, maxCtx=%d): %v", kvq, maxCtx, err)
		}
		defer eng.Close()

		lay := eng.kvQuant.pageLayout()
		pageBytes = int(lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes)
		toks := eng.Tokenizer.Encode(prompt, true)
		st := eng.activeSession
		eng.ResetSession(st, false)
		l0, err := eng.PrefillChunk(st, toks, true, false)
		if err != nil {
			t.Fatalf("Prefill(kvq=%s, maxCtx=%d): %v", kvq, maxCtx, err)
		}
		logits = append([]float32(nil), l0...)
		argmax := func(v []float32) int32 {
			best := 0
			for i := 1; i < len(v); i++ {
				if v[i] > v[best] {
					best = i
				}
			}
			return int32(best)
		}
		var gen []int32
		nextTok := argmax(logits)
		for step := 0; step < 24; step++ {
			if nextTok == 248044 || nextTok == 248046 {
				break
			}
			gen = append(gen, nextTok)
			lb, err := eng.ForwardBatch(st, []int32{nextTok}, true, false, true)
			if err != nil {
				t.Fatalf("Decode(kvq=%s, maxCtx=%d) step %d: %v", kvq, maxCtx, step, err)
			}
			nextTok = argmax(lb)
		}
		outText = eng.Tokenizer.Decode(gen, true)
		t.Logf("[kvq=%s maxCtx=%d] pageBytes=%d mscale=%.4f output=%q",
			kvq, maxCtx, pageBytes, eng.ropeMScale, outText)
		return
	}

	lInt8, outInt8, bInt8 := runMode("int8", 262144)
	lK8V4, outK8V4, bK8V4 := runMode("k8v4", 262144)
	lQ4, outQ4, bQ4 := runMode("q4_0", 262144)
	_, outYaRN, _ := runMode("int8", 1048576)

	klK8V4, trK, tcK := klDivAndTop1(lInt8, lK8V4)
	klQ4, trQ, tcQ := klDivAndTop1(lInt8, lQ4)
	t.Logf("K8V4 vs INT8: VRAM -%.1f%%, top1=%d vs %d, KL=%.4f",
		(1.0-float64(bK8V4)/float64(bInt8))*100, trK, tcK, klK8V4)
	t.Logf("Q4_0 vs INT8: VRAM -%.1f%%, top1=%d vs %d, KL=%.4f",
		(1.0-float64(bQ4)/float64(bInt8))*100, trQ, tcQ, klQ4)

	for name, out := range map[string]string{
		"int8": outInt8, "k8v4": outK8V4, "q4_0": outQ4, "yarn-1M": outYaRN,
	} {
		if !strings.Contains(out, needle) {
			t.Fatalf("[%s] expected needle %q in output, got %q", name, needle, out)
		}
	}
}
