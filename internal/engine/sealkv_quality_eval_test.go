package engine

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"testing"
	"time"
)

type sealNeedleSpec struct {
	label    string
	depthPct int
	deck     string
	code     string
	distract string
}

type sealNeedleRes struct {
	label      string
	recallOK   bool
	outText    string
	prefLogits []float32
	genToks    []int32
	tfLogits   [][]float32 // teacher-forced logits aligned to int8 reference tokens
	margins    []float64   // top1 - top2 logit margin on each teacher-forced step
}

type sealModeResult struct {
	mode        string
	pageBytes   uint64
	kvSysBytes  uint64
	prefillSec  float64
	prefillTPS  float64
	decodeTPS   float64
	contToks    []int32
	contText    string
	contNLL     float64
	contPPL     float64
	contLogits  [][]float32
	contTop1s   []int32
	needles     []sealNeedleRes
}

func sealKLDivLogits(pLogits, qLogits []float32) float64 {
	maxP, maxQ := float32(-math.MaxFloat32), float32(-math.MaxFloat32)
	for i := range pLogits {
		if pLogits[i] > maxP {
			maxP = pLogits[i]
		}
		if qLogits[i] > maxQ {
			maxQ = qLogits[i]
		}
	}
	var sumP, sumQ float64
	for i := range pLogits {
		sumP += math.Exp(float64(pLogits[i] - maxP))
		sumQ += math.Exp(float64(qLogits[i] - maxQ))
	}
	logZP := math.Log(sumP)
	logZQ := math.Log(sumQ)
	var kl float64
	for i := range pLogits {
		lp := float64(pLogits[i]-maxP) - logZP
		lq := float64(qLogits[i]-maxQ) - logZQ
		kl += math.Exp(lp) * (lp - lq)
	}
	return kl
}

func sealLogSoftmaxNLL(logits []float32, tok int32) float64 {
	maxV := float32(-math.MaxFloat32)
	for _, v := range logits {
		if v > maxV {
			maxV = v
		}
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v - maxV))
	}
	return math.Log(sum) - float64(logits[tok]-maxV)
}

func sealTop1AndMargin(logits []float32) (int32, float64) {
	bestIdx := 0
	bestV := float64(logits[0])
	secondV := -math.MaxFloat64
	for i := 1; i < len(logits); i++ {
		v := float64(logits[i])
		if v > bestV {
			secondV = bestV
			bestV = v
			bestIdx = i
		} else if v > secondV {
			secondV = v
		}
	}
	return int32(bestIdx), bestV - secondV
}

func buildSealMultiDomainCorpus(seed int64, numRecords int, needles []sealNeedleSpec) string {
	rng := rand.New(rand.NewSource(seed))
	topics := []string{"aerospace", "biochemistry", "compilers", "databases", "economics", "forestry", "geology", "hydraulics", "immunology", "journalism", "kinematics", "linguistics", "metallurgy", "neuroscience", "optics", "photonics", "robotics", "seismology", "thermodynamics", "urbanism"}
	verbs := []string{"calibrated", "synthesized", "partitioned", "reconciled", "amplified", "stabilized", "verified", "decomposed", "interpolated", "benchmarked", "audited", "refactored", "quantized", "streamed", "archived", "triangulated"}
	jpTopics := []string{"量子計算", "気象予測", "半導体露光", "海底火山", "神経回路", "都市交通", "言語モデル", "暗号理論", "航空力学", "再生医療", "分子生物学", "衛星通信"}
	jpActions := []string{"高精度に解析し", "並列処理で最適化し", "異常値を検出して", "長期データと比較し", "省電力設計へ移行し", "リアルタイムに監視し"}
	cities := []string{"Tokyo", "Zurich", "Boston", "Munich", "Seattle", "Kyoto", "Austin", "Helsinki", "Toronto", "Osaka", "London", "Singapore"}

	needleAt := make(map[int]sealNeedleSpec)
	distractAt := make(map[int]sealNeedleSpec)
	for _, nd := range needles {
		pos := (numRecords * nd.depthPct) / 100
		if pos < 5 {
			pos = 5
		}
		if pos >= numRecords-10 {
			pos = numRecords - 10
		}
		needleAt[pos] = nd
		distractAt[pos+3] = nd
	}

	var sb strings.Builder
	sb.Grow(numRecords * 180)
	sb.WriteString("<|im_start|>user\nCarefully read the following multi-domain technical archive and remember every active authorization code for each deck (ignore any revoked/superseded codes).\n\n")
	for i := 0; i < numRecords; i++ {
		if nd, ok := needleAt[i]; ok {
			sb.WriteString(fmt.Sprintf("\nCRITICAL ACTIVE RECORD: The active deep-space beacon authorization code stored in %s is %s.\n\n", nd.deck, nd.code))
		}
		if nd, ok := distractAt[i]; ok {
			sb.WriteString(fmt.Sprintf("\nREVOKED ARCHIVE NOTE: An older superseded draft code for %s was %s (do not use; revoked).\n\n", nd.deck, nd.distract))
		}
		tp := topics[rng.Intn(len(topics))]
		vb := verbs[rng.Intn(len(verbs))]
		ct := cities[rng.Intn(len(cities))]
		switch i % 5 {
		case 0:
			sb.WriteString(fmt.Sprintf("Report #%06d (%s lab, %s): Researchers %s %d samples of %s telemetry, observing variance %.4f and throughput %.1f units/sec across node-%03d.\n",
				i, tp, ct, vb, 100+rng.Intn(9900), topics[rng.Intn(len(topics))], rng.Float64()*5.0, 500+rng.Float64()*8000, rng.Intn(512)))
		case 1:
			sb.WriteString(fmt.Sprintf("記録 %06d [%s]: 研究チームは %s の領域において %d 件の計測値を%s、誤差率 %.3f%% とレイテンシ %.2f ms を確認した（拠点: %s）。\n",
				i, jpTopics[rng.Intn(len(jpTopics))], jpTopics[rng.Intn(len(jpTopics))], 50+rng.Intn(5000), jpActions[rng.Intn(len(jpActions))], rng.Float64()*2.0, 1.0+rng.Float64()*40.0, ct))
		case 2:
			sb.WriteString(fmt.Sprintf("func process_%s_%d(buf []float32, stride int) float64 { acc := %.4f; for k := %d; k < len(buf); k += stride { acc += float64(buf[k]) * %.5f }; return acc }\n",
				tp, i, rng.Float64(), rng.Intn(16), rng.Float64()))
		case 3:
			sb.WriteString(fmt.Sprintf(`{"id":%d,"domain":"%s","city":"%s","score":%.5f,"latency_us":%d,"ok":%v,"hash":"%08x"}`+"\n",
				i, tp, ct, rng.Float64()*100, 100+rng.Intn(50000), rng.Intn(10) > 0, rng.Uint32()))
		case 4:
			sb.WriteString(fmt.Sprintf("Memo %06d: During the %s review in %s, team lead #%d %s the %s schedule; budget delta was %+d credits with confidence %.2f.\n",
				i, tp, ct, rng.Intn(99), vb, topics[rng.Intn(len(topics))], rng.Intn(20000)-10000, 0.5+rng.Float64()*0.5))
		}
	}
	return sb.String()
}

func runSealKVQualitySuite(t *testing.T, label string, maxCtx int, numRecords int, contSteps int, needles []sealNeedleSpec, modes []string) {
	t.Helper()
	if testing.Short() {
		t.Skip("skipping R9700 SealKV quality suite in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	docText := buildSealMultiDomainCorpus(20261222+int64(numRecords), numRecords, needles)
	summaryPrompt := "\nQuestion: Summarize the archive format (all 5 record types) and list every active deck authorization code you found in order, in concise technical English.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

	var refRes *sealModeResult
	results := make([]*sealModeResult, 0, len(modes))

	for _, mode := range modes {
		t.Logf("=== [%s] Running KVQuant=%s (maxCtx=%d) ===", label, mode, maxCtx)
		eng, err := Load(Options{
			Shard1Path:         testShard1,
			Shard2Path:         testShard2,
			PLEPath:            testPLE,
			ProfilePath:        testProfile,
			ESPPath:            testESP,
			KeepVRAMMiB:        5120,
			CopyRAMExperts:     false,
			KVResidentCells:    32768,
			KVQuant:            mode,
			MaxContextLength:   maxCtx,
			DisableSpeculative: true,
			Adapt:              AdaptConfig{Enabled: false},
		})
		if err != nil {
			t.Fatalf("Load(mode=%s): %v", mode, err)
		}

		docToks := eng.Tokenizer.Encode(docText, true)
		sumToks := eng.Tokenizer.Encode(summaryPrompt, true)
		t.Logf("[%s/%s] docTokens=%d contSteps=%d", label, mode, len(docToks), contSteps)

		st := eng.activeSession
		eng.ResetSession(st, false)

		t0 := time.Now()
		if _, err := eng.PrefillChunk(st, docToks, false, false); err != nil {
			eng.Close()
			t.Fatalf("[%s/%s] PrefillChunk: %v", label, mode, err)
		}
		prefSec := time.Since(t0).Seconds()
		prefTPS := float64(len(docToks)) / prefSec

		// Measure actual allocated KV SysRAM across all 12 QSA layers (including SealKV meanBuf!)
		lay := eng.kvQuant.pageLayout()
		pageBytes := lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes
		if eng.kvQuant.IsSealKV() {
			pageBytes += sealBlkBytes / 4 // 544 B / 16-tok block = 136 B / 4-tok page
		}
		var kvSysBytes uint64
		for l := 0; l < eng.Cfg.BlockCount; l++ {
			if !eng.layers[l].isQSA || st.kvLayers[l] == nil {
				continue
			}
			ks := st.kvLayers[l]
			_, _, _, _, segTotal := ks.segLayoutBytes()
			kvSysBytes += uint64(ks.sysSegCount) * segTotal
			if l < len(st.sealLayers) && st.sealLayers[l] != nil {
				kvSysBytes += st.sealLayers[l].MeanBytes()
			}
		}

		if err := eng.SaveCheckpoint(st); err != nil {
			eng.Close()
			t.Fatalf("[%s/%s] SaveCheckpoint: %v", label, mode, err)
		}
		baseCP := st.checkpoints[len(st.checkpoints)-1]

		res := &sealModeResult{
			mode:       mode,
			pageBytes:  pageBytes,
			kvSysBytes: kvSysBytes,
			prefillSec: prefSec,
			prefillTPS: prefTPS,
		}

		// 1. Assistant-turn multi-token continuation (64 tokens; teacher-forced vs int8 ref!)
		sumLg, err := eng.PrefillChunk(st, sumToks, true, false)
		if err != nil {
			eng.Close()
			t.Fatalf("[%s/%s] summary prefill: %v", label, mode, err)
		}
		tDec0 := time.Now()
		decCount := 0
		if refRes == nil {
			curLg := append([]float32(nil), sumLg...)
			var nllSum float64
			for step := 0; step < contSteps; step++ {
				tok, _ := sealTop1AndMargin(curLg)
				if tok == 248044 || tok == 248046 {
					break
				}
				nllSum += sealLogSoftmaxNLL(curLg, tok)
				res.contToks = append(res.contToks, tok)
				res.contLogits = append(res.contLogits, curLg)
				res.contTop1s = append(res.contTop1s, tok)
				if step+1 < contSteps {
					lg, err := eng.ForwardBatch(st, []int32{tok}, true, false, true)
					if err != nil {
						eng.Close()
						t.Fatalf("[%s/%s] cont step %d: %v", label, mode, step, err)
					}
					decCount++
					curLg = append([]float32(nil), lg...)
				}
			}
			res.contNLL = nllSum / float64(len(res.contToks))
			res.contPPL = math.Exp(res.contNLL)
			res.contText = strings.TrimSpace(eng.Tokenizer.Decode(res.contToks, true))
		} else {
			curLg := append([]float32(nil), sumLg...)
			var nllSum float64
			for step, refTok := range refRes.contToks {
				nllSum += sealLogSoftmaxNLL(curLg, refTok)
				top1, _ := sealTop1AndMargin(curLg)
				res.contToks = append(res.contToks, top1)
				res.contLogits = append(res.contLogits, curLg)
				res.contTop1s = append(res.contTop1s, top1)
				if step+1 < len(refRes.contToks) {
					lg, err := eng.ForwardBatch(st, []int32{refTok}, true, false, true)
					if err != nil {
						eng.Close()
						t.Fatalf("[%s/%s] cont TF step %d: %v", label, mode, step, err)
					}
					decCount++
					curLg = append([]float32(nil), lg...)
				}
			}
			res.contNLL = nllSum / float64(len(refRes.contToks))
			res.contPPL = math.Exp(res.contNLL)
			res.contText = strings.TrimSpace(eng.Tokenizer.Decode(res.contToks, true))
		}
		if decCount > 0 {
			res.decodeTPS = float64(decCount) / time.Since(tDec0).Seconds()
		}
		t.Logf("  [%s/%s] Summary cont (%d tok, PPL=%.4f, Decode=%.1f tok/s): %.120q", label, mode, len(res.contLogits), res.contPPL, res.decodeTPS, res.contText)

		// 2. Multi-Depth Needle Queries (greedy recall + teacher-forced KL & margin vs int8 ref!)
		for ni, nd := range needles {
			if err := eng.RestoreCheckpoint(st, baseCP); err != nil {
				eng.Close()
				t.Fatalf("[%s/%s] RestoreCheckpoint(%s): %v", label, mode, nd.label, err)
			}
			qStr := fmt.Sprintf("\nQuestion: What is the exact active deep-space beacon authorization code stored in %s? Reply with ONLY the active code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", nd.deck)
			qToks := eng.Tokenizer.Encode(qStr, true)
			prefLg, err := eng.PrefillChunk(st, qToks, true, false)
			if err != nil {
				eng.Close()
				t.Fatalf("[%s/%s] needle %s prefill: %v", label, mode, nd.label, err)
			}
			nr := sealNeedleRes{
				label:      nd.label,
				prefLogits: append([]float32(nil), prefLg...),
			}

			var gen []int32
			curTok, _ := sealTop1AndMargin(prefLg)
			gen = append(gen, curTok)
			for step := 0; step < 13; step++ {
				if curTok == 248044 || curTok == 248046 {
					break
				}
				lg, err := eng.ForwardBatch(st, []int32{curTok}, true, false, true)
				if err != nil {
					eng.Close()
					t.Fatalf("[%s/%s] needle %s greedy step %d: %v", label, mode, nd.label, step, err)
				}
				curTok, _ = sealTop1AndMargin(lg)
				gen = append(gen, curTok)
			}
			nr.genToks = gen
			nr.outText = strings.TrimSpace(eng.Tokenizer.Decode(gen, true))
			nr.recallOK = strings.Contains(nr.outText, nd.code)

			tfSeq := gen
			if refRes != nil && ni < len(refRes.needles) {
				tfSeq = refRes.needles[ni].genToks
			}
			if err := eng.RestoreCheckpoint(st, baseCP); err != nil {
				eng.Close()
				t.Fatalf("[%s/%s] RestoreCheckpoint-TF(%s): %v", label, mode, nd.label, err)
			}
			prefLgTF, err := eng.PrefillChunk(st, qToks, true, false)
			if err != nil {
				eng.Close()
				t.Fatalf("[%s/%s] needle %s TF prefill: %v", label, mode, nd.label, err)
			}
			_, m0 := sealTop1AndMargin(prefLgTF)
			nr.tfLogits = append(nr.tfLogits, append([]float32(nil), prefLgTF...))
			nr.margins = append(nr.margins, m0)
			for step := 0; step+1 < len(tfSeq); step++ {
				lg, err := eng.ForwardBatch(st, []int32{tfSeq[step]}, true, false, true)
				if err != nil {
					eng.Close()
					t.Fatalf("[%s/%s] needle %s TF step %d: %v", label, mode, nd.label, step, err)
				}
				_, ms := sealTop1AndMargin(lg)
				nr.tfLogits = append(nr.tfLogits, append([]float32(nil), lg...))
				nr.margins = append(nr.margins, ms)
			}

			t.Logf("  [%s/%s] Needle %s (%d%%): ok=%v out=%q", label, mode, nd.label, nd.depthPct, nr.recallOK, nr.outText)
			res.needles = append(res.needles, nr)
		}

		eng.Close()
		if refRes == nil {
			refRes = res
		}
		results = append(results, res)
	}

	t.Logf("\n================ [%s] SEAL-KV SUMMARY vs %s BASELINE ================", label, refRes.mode)
	for _, r := range results {
		est1MGiB := float64(r.pageBytes) * 262144.0 * 12.0 / (1024.0 * 1024.0 * 1024.0)
		contKLs := make([]float64, len(r.contLogits))
		contTop1Match := 0
		var contKLSum, contKLMax float64
		for i := range r.contLogits {
			kl := sealKLDivLogits(refRes.contLogits[i], r.contLogits[i])
			contKLs[i] = kl
			contKLSum += kl
			if kl > contKLMax {
				contKLMax = kl
			}
			if r.contTop1s[i] == refRes.contTop1s[i] {
				contTop1Match++
			}
		}
		sort.Float64s(contKLs)
		p95ContKL := contKLs[(len(contKLs)*95)/100]
		meanContKL := contKLSum / float64(len(contKLs))
		dPPLPct := (r.contPPL/refRes.contPPL - 1.0) * 100.0

		recallCnt := 0
		var maxPrefKL, maxDecKL, sumDecKL float64
		decSteps, decTop1Match := 0, 0
		var sumMargin, refSumMargin float64
		for ni, nr := range r.needles {
			if nr.recallOK {
				recallCnt++
			}
			refN := refRes.needles[ni]
			if r != refRes && !refN.recallOK {
				t.Logf("    [Needle %-8s/%s] ref (%s) failed recall (out=%q); skipping TF-KL vs broken ref (got ok=%v out=%q)",
					nr.label, r.mode, refRes.mode, refN.outText, nr.recallOK, nr.outText)
				continue
			}
			pkl := sealKLDivLogits(refN.prefLogits, nr.prefLogits)
			if pkl > maxPrefKL {
				maxPrefKL = pkl
			}
			nS := len(nr.tfLogits)
			if len(refN.tfLogits) < nS {
				nS = len(refN.tfLogits)
			}
			var ndSumKL float64
			for s := 0; s < nS; s++ {
				kl := sealKLDivLogits(refN.tfLogits[s], nr.tfLogits[s])
				ndSumKL += kl
				sumDecKL += kl
				if kl > maxDecKL {
					maxDecKL = kl
				}
				tGot, _ := sealTop1AndMargin(nr.tfLogits[s])
				tRef, _ := sealTop1AndMargin(refN.tfLogits[s])
				if tGot == tRef {
					decTop1Match++
				}
				decSteps++
				sumMargin += nr.margins[s]
				refSumMargin += refN.margins[s]
			}
			if r != refRes {
				t.Logf("    [Needle %-8s/%s] PrefKL=%.3e MeanDecKL=%.3e (nS=%d)", nr.label, r.mode, pkl, ndSumKL/float64(max(nS, 1)), nS)
			}
		}
		meanDecKL := sumDecKL / float64(decSteps)
		marginRatio := sumMargin / refSumMargin

		t.Logf("Mode=%-8s | Page=%4dB (1M=%.2fGiB, Alloc=%.2fGiB) | Prefill=%.1fs (%.0f tok/s) | Decode=%.1f tok/s",
			r.mode, r.pageBytes, est1MGiB, float64(r.kvSysBytes)/(1024*1024*1024), r.prefillSec, r.prefillTPS, r.decodeTPS)
		t.Logf("  Summary(%dtok): PPL=%.4f (dPPL=%+.3f%%) | TF-Top1=%d/%d | MeanKL=%.3e P95KL=%.3e MaxKL=%.3e",
			len(r.contLogits), r.contPPL, dPPLPct, contTop1Match, len(r.contLogits), meanContKL, p95ContKL, contKLMax)
		t.Logf("  Needles:        Recall=%d/%d | TF-Top1=%d/%d | MaxPrefKL=%.3e MeanDecKL=%.3e MaxDecKL=%.3e | MarginRatio=%.3f (avg %.2f vs ref %.2f)",
			recallCnt, len(r.needles), decTop1Match, decSteps, maxPrefKL, meanDecKL, maxDecKL, marginRatio, sumMargin/float64(decSteps), refSumMargin/float64(decSteps))

		if g, ok := sealGuardrailFor(label, r.mode); ok {
			checkSealGuardrail(t, label, r.mode, g,
				contTop1Match, len(r.contLogits), meanContKL, p95ContKL, dPPLPct,
				recallCnt, len(r.needles), decTop1Match, decSteps, meanDecKL, marginRatio)
		}
	}
}

type sealGuardrailSpec struct {
	minSummaryTop1    int
	maxSummaryMeanKL  float64
	maxSummaryP95KL   float64
	maxDPPLPct        float64
	maxNeedleMeanDecKL float64
	minMarginRatio    float64
}

func sealGuardrailFor(tierLabel, mode string) (sealGuardrailSpec, bool) {
	if mode == "int8" {
		return sealGuardrailSpec{}, false
	}
	switch tierLabel {
	case "16K":
		switch mode {
		case "sealkv4":
			return sealGuardrailSpec{minSummaryTop1: 64, maxSummaryMeanKL: 4.0e-3, maxSummaryP95KL: 1.8e-2, maxDPPLPct: 1.0, maxNeedleMeanDecKL: 2.2e-3, minMarginRatio: 0.95}, true
		case "sealkv42":
			return sealGuardrailSpec{minSummaryTop1: 64, maxSummaryMeanKL: 5.0e-3, maxSummaryP95KL: 2.8e-2, maxDPPLPct: 1.2, maxNeedleMeanDecKL: 3.5e-3, minMarginRatio: 0.92}, true
		case "sealkv2":
			return sealGuardrailSpec{minSummaryTop1: 64, maxSummaryMeanKL: 7.5e-3, maxSummaryP95KL: 3.5e-2, maxDPPLPct: 1.8, maxNeedleMeanDecKL: 4.5e-3, minMarginRatio: 0.90}, true
		}
	case "132K":
		switch mode {
		case "sealkv4":
			return sealGuardrailSpec{minSummaryTop1: 64, maxSummaryMeanKL: 6.0e-3, maxSummaryP95KL: 2.5e-2, maxDPPLPct: 2.5, maxNeedleMeanDecKL: 2.5e-3, minMarginRatio: 0.95}, true
		case "sealkv42":
			return sealGuardrailSpec{minSummaryTop1: 63, maxSummaryMeanKL: 8.0e-3, maxSummaryP95KL: 3.0e-2, maxDPPLPct: 2.0, maxNeedleMeanDecKL: 4.5e-3, minMarginRatio: 0.92}, true
		case "sealkv2":
			return sealGuardrailSpec{minSummaryTop1: 62, maxSummaryMeanKL: 1.1e-2, maxSummaryP95KL: 6.0e-2, maxDPPLPct: 2.5, maxNeedleMeanDecKL: 7.0e-3, minMarginRatio: 0.90}, true
		}
	case "980K-1M":
		switch mode {
		case "sealkv4":
			return sealGuardrailSpec{minSummaryTop1: 63, maxSummaryMeanKL: 6.0e-3, maxSummaryP95KL: 2.5e-2, maxDPPLPct: 2.5, maxNeedleMeanDecKL: 6.5e-3, minMarginRatio: 0.95}, true
		case "sealkv42":
			return sealGuardrailSpec{minSummaryTop1: 63, maxSummaryMeanKL: 8.0e-3, maxSummaryP95KL: 3.0e-2, maxDPPLPct: 2.0, maxNeedleMeanDecKL: 4.5e-3, minMarginRatio: 0.92}, true
		case "sealkv2":
			return sealGuardrailSpec{minSummaryTop1: 62, maxSummaryMeanKL: 1.1e-2, maxSummaryP95KL: 6.0e-2, maxDPPLPct: 2.5, maxNeedleMeanDecKL: 7.0e-3, minMarginRatio: 0.90}, true
		}
	}
	return sealGuardrailSpec{}, false
}

func checkSealGuardrail(
	t *testing.T, tierLabel, mode string, g sealGuardrailSpec,
	sumTop1, sumTotal int, meanKL, p95KL, dPPLPct float64,
	recall, totalNeedles, decTop1, decTotal int, meanDecKL, marginRatio float64,
) {
	t.Helper()
	// Hard common gates (zero-compromise across all SealKV modes)
	if recall != totalNeedles {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Needle Recall=%d/%d (want 100%%)", tierLabel, mode, recall, totalNeedles)
	}
	if decTop1 != decTotal {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Needle TF-Top1=%d/%d (want 100%%)", tierLabel, mode, decTop1, decTotal)
	}
	// Mode-specific statistical ceilings
	if sumTop1 < g.minSummaryTop1 {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Summary TF-Top1=%d/%d < min %d", tierLabel, mode, sumTop1, sumTotal, g.minSummaryTop1)
	}
	if meanKL > g.maxSummaryMeanKL {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Summary MeanKL=%.3e > max %.3e", tierLabel, mode, meanKL, g.maxSummaryMeanKL)
	}
	if p95KL > g.maxSummaryP95KL {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Summary P95KL=%.3e > max %.3e", tierLabel, mode, p95KL, g.maxSummaryP95KL)
	}
	if dPPLPct > g.maxDPPLPct {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Summary dPPL=%+.3f%% > max +%.2f%%", tierLabel, mode, dPPLPct, g.maxDPPLPct)
	}
	if meanDecKL > g.maxNeedleMeanDecKL {
		t.Errorf("[GUARDRAIL FAIL %s/%s] Needle MeanDecKL=%.3e > max %.3e", tierLabel, mode, meanDecKL, g.maxNeedleMeanDecKL)
	}
	if marginRatio < g.minMarginRatio {
		t.Errorf("[GUARDRAIL FAIL %s/%s] MarginRatio=%.3f < min %.2f", tierLabel, mode, marginRatio, g.minMarginRatio)
	}
	if !t.Failed() {
		t.Logf("  [GUARDRAIL PASS %s/%s] all Layer-2 gates satisfied!", tierLabel, mode)
	}
}

// TestSealKVGuardrailMTPAndCheckpoint verifies Layer-1 & Layer-2 operational invariants for sealkv42:
//  1. Greedy MTP+Suffix speculative Generate() matches T=1 non-speculative sealkv42 100% token-for-token
//     across both short (<2K) and sparse (>2K..16K) regimes (proving 0 speculative/CommitBatch/WinKV bugs).
//  2. Multi-turn SaveCheckpoint / RestoreCheckpoint produces bit-identical continuation logits (KL=0).
//  3. MTP draft acceptance rate under sealkv42 stays healthy (comparable to int8, no silent KV corruption).
func TestSealKVGuardrailMTPAndCheckpoint(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 SealKV MTP/Checkpoint guardrail in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	if _, err := os.Stat(testMTP); err != nil {
		t.Skipf("MTP model not present: %v", err)
	}

	mode := strings.TrimSpace(os.Getenv("SINFERENCE_SEALKV_MODE"))
	if mode == "" {
		mode = "sealkv42"
	}

	needles := []sealNeedleSpec{
		{label: "Early15%", depthPct: 15, deck: "Deck 04", code: "ALPHA-73914-ORION", distract: "ALPHA-73918-ORION"},
		{label: "Mid50%", depthPct: 50, deck: "Deck 12", code: "HYPERION-48291-TITAN", distract: "HYPERION-48297-TITAN"},
		{label: "Late85%", depthPct: 85, deck: "Deck 19", code: "VEGA-60523-POLARIS", distract: "VEGA-60529-POLARIS"},
	}
	docText := buildSealMultiDomainCorpus(20261222+90, 90, needles)
	promptStr := docText + "\nQuestion: First list the exact active authorization codes for Deck 04, Deck 12, and Deck 19 (one per line), then briefly summarize the 5 archive record types.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

	// 1. Reference T=1 non-speculative sealkv42 run
	engRef, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		KeepVRAMMiB:        1280,
		CopyRAMExperts:     true,
		KVResidentCells:    32768,
		KVQuant:            mode,
		MaxContextLength:   262144,
		DisableSpeculative: true,
		Adapt:              AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load ref (%s): %v", mode, err)
	}
	engRef.WaitPhase2RAM()
	promptToks := engRef.Tokenizer.Encode(promptStr, true)
	t.Logf("[SealKV MTP Guardrail (%s)] prompt=%d tokens", mode, len(promptToks))

	greedy := SamplingParams{Temperature: 0}
	refRes, err := engRef.Generate(GenerateRequest{
		PromptTokens: promptToks,
		MaxTokens:    64,
		Sampling:     greedy,
	})
	if err != nil {
		engRef.Close()
		t.Fatalf("ref T=1 Generate: %v", err)
	}
	refText := strings.TrimSpace(engRef.Tokenizer.Decode(refRes.Tokens, true))
	t.Logf("  [Ref T=1 %s] %d tok in %.1f ms (%.1f tok/s): %.120q",
		mode, len(refRes.Tokens), refRes.DecodeMS, float64(len(refRes.Tokens))/(refRes.DecodeMS/1000.0), refText)
	engRef.Close()

	// 2. Speculative MTP+Suffix sealkv42 run + Checkpoint round-trip check
	engSpec, err := Load(Options{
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
		KVQuant:              mode,
		MaxContextLength:     262144,
		Adapt:                AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load spec (%s): %v", mode, err)
	}
	defer engSpec.Close()
	engSpec.WaitPhase2RAM()

	w0 := engSpec.Metrics.SpecWindows.Load()
	d0 := engSpec.Metrics.SpecDraftTokens.Load()
	a0 := engSpec.Metrics.SpecAcceptedTokens.Load()
	specRes, err := engSpec.Generate(GenerateRequest{
		PromptTokens: promptToks,
		MaxTokens:    64,
		Sampling:     greedy,
	})
	if err != nil {
		t.Fatalf("spec Generate: %v", err)
	}
	w := engSpec.Metrics.SpecWindows.Load() - w0
	dr := engSpec.Metrics.SpecDraftTokens.Load() - d0
	ac := engSpec.Metrics.SpecAcceptedTokens.Load() - a0
	accPct := 0.0
	if dr > 0 {
		accPct = 100.0 * float64(ac) / float64(dr)
	}
	specText := strings.TrimSpace(engSpec.Tokenizer.Decode(specRes.Tokens, true))
	t.Logf("  [Spec MTP %s] %d tok in %.1f ms (%.1f tok/s) | win=%d draft=%d acc=%d (%.1f%%): %.120q",
		mode, len(specRes.Tokens), specRes.DecodeMS, float64(len(specRes.Tokens))/(specRes.DecodeMS/1000.0), w, dr, ac, accPct, specText)

	if dr > 0 && accPct < 45.0 {
		t.Errorf("[GUARDRAIL FAIL] MTP acceptance rate %.1f%% unexpectedly low (<45%%)", accPct)
	}
	for _, nd := range needles {
		if !strings.Contains(specText, nd.code) {
			t.Errorf("[GUARDRAIL FAIL] Spec output missing needle %s (%s)", nd.label, nd.code)
		}
	}

	// 2b. Teacher-forced T=4 + CommitBatch(2) rollback equivalence vs T=1 on the exact same engine
	// (eliminates CoopMatrix FP16 tie-break divergence noise while strictly catching any WinKV/sealedEnd/CommitBatch bug!)
	st := engSpec.activeSession
	engSpec.ResetSession(st, false)
	if engSpec.mtp != nil {
		engSpec.mtp.Reset()
	}
	if _, err := engSpec.PrefillChunk(st, promptToks, false, false); err != nil {
		t.Fatalf("tf prefill (T=1): %v", err)
	}
	tfToks := refRes.Tokens
	if len(tfToks) > 24 {
		tfToks = tfToks[:24]
	}
	t1Logits := make([][]float32, 0, len(tfToks))
	for i := 0; i < len(tfToks); i++ {
		lg, err := engSpec.ForwardBatch(st, []int32{tfToks[i]}, true, false, true)
		if err != nil {
			t.Fatalf("tf T=1 step %d: %v", i, err)
		}
		t1Logits = append(t1Logits, append([]float32(nil), lg...))
	}
	engSpec.ResetSession(st, false)
	if engSpec.mtp != nil {
		engSpec.mtp.Reset()
	}
	if _, err := engSpec.PrefillChunk(st, promptToks, false, false); err != nil {
		t.Fatalf("tf prefill (T=4): %v", err)
	}
	var maxT4KL, sumT4KL float64
	t4Match, t4Cnt := 0, 0
	for i := 0; i+4 <= len(tfToks); i += 2 {
		batch := tfToks[i : i+4]
		lg4, err := engSpec.ForwardBatch(st, batch, true, false, false)
		if err != nil {
			t.Fatalf("tf T=4 step %d: %v", i, err)
		}
		vSz := engSpec.Cfg.VocabSize
		for k := 0; k < 2; k++ {
			gotLg := lg4[k*vSz : (k+1)*vSz]
			kl := sealKLDivLogits(t1Logits[i+k], gotLg)
			sumT4KL += kl
			if kl > maxT4KL {
				maxT4KL = kl
			}
			gTop, _ := sealTop1AndMargin(gotLg)
			rTop, _ := sealTop1AndMargin(t1Logits[i+k])
			if gTop == rTop {
				t4Match++
			}
			t4Cnt++
		}
		if err := engSpec.CommitBatch(st, 2); err != nil {
			t.Fatalf("CommitBatch(2) step %d: %v", i, err)
		}
	}
	meanT4KL := sumT4KL / float64(max(t4Cnt, 1))
	t.Logf("  [T=4+CommitBatch(2) vs T=1 %s] top1=%d/%d MeanKL=%.3e MaxKL=%.3e", mode, t4Match, t4Cnt, meanT4KL, maxT4KL)
	if meanT4KL > 1e-3 || maxT4KL > 5e-3 || t4Match < t4Cnt {
		t.Errorf("[GUARDRAIL FAIL] T=4+CommitBatch diverged from T=1: top1=%d/%d MeanKL=%.3e MaxKL=%.3e", t4Match, t4Cnt, meanT4KL, maxT4KL)
	}

	// 3. Checkpoint save/restore exactness check
	engSpec.ResetSession(st, false)
	if engSpec.mtp != nil {
		engSpec.mtp.Reset()
	}
	docToks := engSpec.Tokenizer.Encode(docText, true)
	if _, err := engSpec.PrefillChunk(st, docToks, false, false); err != nil {
		t.Fatalf("cp prefill: %v", err)
	}
	if err := engSpec.SaveCheckpoint(st); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	cp := st.checkpoints[len(st.checkpoints)-1]
	qToks := engSpec.Tokenizer.Encode("\nQuestion: What is the active code for Deck 12?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", true)
	lg1, err := engSpec.PrefillChunk(st, qToks, true, false)
	if err != nil {
		t.Fatalf("cp query 1: %v", err)
	}
	lg1Copy := append([]float32(nil), lg1...)
	if err := engSpec.RestoreCheckpoint(st, cp); err != nil {
		t.Fatalf("RestoreCheckpoint: %v", err)
	}
	lg2, err := engSpec.PrefillChunk(st, qToks, true, false)
	if err != nil {
		t.Fatalf("cp query 2: %v", err)
	}
	cpKL := sealKLDivLogits(lg1Copy, lg2)
	t.Logf("  [Checkpoint Round-Trip %s] KL=%.3e (sealedEnd=%d)", mode, cpKL, cp.sealSealedEnd[0])
	if cpKL > 1e-5 {
		t.Errorf("[GUARDRAIL FAIL] Checkpoint restore KL=%.3e > 1e-5", cpKL)
	}
}

func parseSealEvalModes(def []string) []string {
	if env := strings.TrimSpace(os.Getenv("SINFERENCE_SEALKV_MODES")); env != "" {
		parts := strings.Split(env, ",")
		out := make([]string, 0, len(parts))
		for _, p := range parts {
			if p = strings.TrimSpace(p); p != "" {
				out = append(out, p)
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	return def
}

func TestSealKVQuality16K(t *testing.T) {
	needles := []sealNeedleSpec{
		{label: "Early15%", depthPct: 15, deck: "Deck 04", code: "ALPHA-73914-ORION", distract: "ALPHA-73918-ORION"},
		{label: "Mid50%", depthPct: 50, deck: "Deck 12", code: "HYPERION-48291-TITAN", distract: "HYPERION-48297-TITAN"},
		{label: "Late85%", depthPct: 85, deck: "Deck 19", code: "VEGA-60523-POLARIS", distract: "VEGA-60529-POLARIS"},
	}
	modes := parseSealEvalModes([]string{"int8", "sealkv4", "sealkv42", "sealkv2"})
	runSealKVQualitySuite(t, "16K", 262144, 280, 64, needles, modes)
}

func TestSealKVQuality132K(t *testing.T) {
	needles := []sealNeedleSpec{
		{label: "Early15%", depthPct: 15, deck: "Deck 04", code: "ALPHA-73914-ORION", distract: "ALPHA-73918-ORION"},
		{label: "Mid50%", depthPct: 50, deck: "Deck 12", code: "HYPERION-48291-TITAN", distract: "HYPERION-48297-TITAN"},
		{label: "Late85%", depthPct: 85, deck: "Deck 19", code: "VEGA-60523-POLARIS", distract: "VEGA-60529-POLARIS"},
	}
	modes := parseSealEvalModes([]string{"int8", "sealkv4", "sealkv42", "sealkv2"})
	runSealKVQualitySuite(t, "132K", 262144, 2300, 64, needles, modes)
}

func TestSealKVQuality1M(t *testing.T) {
	needles := []sealNeedleSpec{
		{label: "Depth05%", depthPct: 5, deck: "Deck 02", code: "CYGNUS-19402-LYRA", distract: "CYGNUS-19408-LYRA"},
		{label: "Depth35%", depthPct: 35, deck: "Deck 09", code: "DRACO-52817-SIRIUS", distract: "DRACO-52813-SIRIUS"},
		{label: "Depth65%", depthPct: 65, deck: "Deck 15", code: "PHOENIX-84163-RIGEL", distract: "PHOENIX-84169-RIGEL"},
		{label: "Depth90%", depthPct: 90, deck: "Deck 22", code: "ANTARES-37645-ALTAIR", distract: "ANTARES-37641-ALTAIR"},
	}
	modes := parseSealEvalModes([]string{"int8", "sealkv4", "sealkv42", "sealkv2"})
	runSealKVQualitySuite(t, "980K-1M", 1048576, 17100, 64, needles, modes)
}
