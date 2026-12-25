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
			pkl := sealKLDivLogits(refN.prefLogits, nr.prefLogits)
			if pkl > maxPrefKL {
				maxPrefKL = pkl
			}
			nS := len(nr.tfLogits)
			if len(refN.tfLogits) < nS {
				nS = len(refN.tfLogits)
			}
			for s := 0; s < nS; s++ {
				kl := sealKLDivLogits(refN.tfLogits[s], nr.tfLogits[s])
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
		}
		meanDecKL := sumDecKL / float64(decSteps)
		marginRatio := sumMargin / refSumMargin

		t.Logf("Mode=%-8s | Page=%4dB (1M=%.2fGiB, Alloc=%.2fGiB) | Prefill=%.1fs (%.0f tok/s) | Decode=%.1f tok/s",
			r.mode, r.pageBytes, est1MGiB, float64(r.kvSysBytes)/(1024*1024*1024), r.prefillSec, r.prefillTPS, r.decodeTPS)
		t.Logf("  Summary(%dtok): PPL=%.4f (dPPL=%+.3f%%) | TF-Top1=%d/%d | MeanKL=%.3e P95KL=%.3e MaxKL=%.3e",
			len(r.contLogits), r.contPPL, dPPLPct, contTop1Match, len(r.contLogits), meanContKL, p95ContKL, contKLMax)
		t.Logf("  Needles:        Recall=%d/%d | TF-Top1=%d/%d | MaxPrefKL=%.3e MeanDecKL=%.3e MaxDecKL=%.3e | MarginRatio=%.3f (avg %.2f vs ref %.2f)",
			recallCnt, len(r.needles), decTop1Match, decSteps, maxPrefKL, meanDecKL, maxDecKL, marginRatio, sumMargin/float64(decSteps), refSumMargin/float64(decSteps))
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
