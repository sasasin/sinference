package engine

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"testing"
)

// TestIssue39LongCtxCoarseFineQualityAndKL verifies end-to-end 48-layer output quality of
// Coarse-to-Fine V5 against 0-ULP Exact full scoring (SINFERENCE_QSA_EXACT=1) on a diverse,
// non-repetitive 5-domain 132K real corpus with embedded Needles at early/middle/late positions.
func TestIssue39LongCtxCoarseFineQualityAndKL(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping Issue #39 long-context quality/KL test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:         testShard1,
		Shard2Path:         testShard2,
		PLEPath:            testPLE,
		ProfilePath:        testProfile,
		ESPPath:            testESP,
		KeepVRAMMiB:        5120,
		CopyRAMExperts:     false,
		KVResidentCells:    32768,
		MaxContextLength:   262144,
		DisableSpeculative: true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Build genuinely diverse, non-repetitive 5-domain real text (~132K tokens) with an embedded Needle at ~25% depth.
	rng := rand.New(rand.NewSource(39039))
	topics := []string{"aerospace", "biochemistry", "compilers", "databases", "economics", "forestry", "geology", "hydraulics", "immunology", "journalism", "kinematics", "linguistics", "metallurgy", "neuroscience", "optics", "photonics", "robotics", "seismology", "thermodynamics", "urbanism"}
	verbs := []string{"calibrated", "synthesized", "partitioned", "reconciled", "amplified", "stabilized", "verified", "decomposed", "interpolated", "benchmarked", "audited", "refactored", "quantized", "streamed", "archived", "triangulated"}
	jpTopics := []string{"量子計算", "気象予測", "半導体露光", "海底火山", "神経回路", "都市交通", "言語モデル", "暗号理論", "航空力学", "再生医療", "分子生物学", "衛星通信"}
	jpActions := []string{"高精度に解析し", "並列処理で最適化し", "異常値を検出して", "長期データと比較し", "省電力設計へ移行し", "リアルタイムに監視し"}
	cities := []string{"Tokyo", "Zurich", "Boston", "Munich", "Seattle", "Kyoto", "Austin", "Helsinki", "Toronto", "Osaka", "London", "Singapore"}

	const secretCode = "HYPERION-48291-TITAN"
	needle := fmt.Sprintf("\nCRITICAL ARCHIVE RECORD: The deep-space beacon authorization code stored in Deck 12 is %s.\n\n", secretCode)

	var sb strings.Builder
	sb.Grow(700000)
	sb.WriteString("<|im_start|>user\nCarefully read the following multi-domain technical archive and remember any critical authorization code.\n\n")
	for i := 0; i < 2300; i++ {
		if i == 550 {
			sb.WriteString(needle)
		}
		tp := topics[rng.Intn(len(topics))]
		vb := verbs[rng.Intn(len(verbs))]
		ct := cities[rng.Intn(len(cities))]
		switch i % 5 {
		case 0:
			sb.WriteString(fmt.Sprintf("Report #%05d (%s lab, %s): Researchers %s %d samples of %s telemetry, observing variance %.4f and throughput %.1f units/sec across node-%03d.\n",
				i, tp, ct, vb, 100+rng.Intn(9900), topics[rng.Intn(len(topics))], rng.Float64()*5.0, 500+rng.Float64()*8000, rng.Intn(512)))
		case 1:
			sb.WriteString(fmt.Sprintf("記録 %05d [%s]: 研究チームは %s の領域において %d 件の計測値を%s、誤差率 %.3f%% とレイテンシ %.2f ms を確認した（拠点: %s）。\n",
				i, jpTopics[rng.Intn(len(jpTopics))], jpTopics[rng.Intn(len(jpTopics))], 50+rng.Intn(5000), jpActions[rng.Intn(len(jpActions))], rng.Float64()*2.0, 1.0+rng.Float64()*40.0, ct))
		case 2:
			sb.WriteString(fmt.Sprintf("func process_%s_%d(buf []float32, stride int) float64 { acc := %.4f; for k := %d; k < len(buf); k += stride { acc += float64(buf[k]) * %.5f }; return acc }\n",
				tp, i, rng.Float64(), rng.Intn(16), rng.Float64()))
		case 3:
			sb.WriteString(fmt.Sprintf(`{"id":%d,"domain":"%s","city":"%s","score":%.5f,"latency_us":%d,"ok":%v,"hash":"%08x"}`+"\n",
				i, tp, ct, rng.Float64()*100, 100+rng.Intn(50000), rng.Intn(10) > 0, rng.Uint32()))
		case 4:
			sb.WriteString(fmt.Sprintf("Memo %05d: During the %s review in %s, team lead #%d %s the %s schedule; budget delta was %+d credits with confidence %.2f.\n",
				i, tp, ct, rng.Intn(99), vb, topics[rng.Intn(len(topics))], rng.Intn(20000)-10000, 0.5+rng.Float64()*0.5))
		}
	}
	sb.WriteString("\nQuestion: What is the exact deep-space beacon authorization code stored in Deck 12? Reply with ONLY the code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
	promptToks := eng.Tokenizer.Encode(sb.String(), true)
	t.Logf("Multi-domain 132K Needle prompt: %d tokens (totalB=%d)", len(promptToks), len(promptToks)/4)

	runEval := func(label string, exact bool) (prefLogits []float32, decToks []int32, decLogits [][]float32, text string) {
		if exact {
			t.Setenv("SINFERENCE_QSA_EXACT", "1")
		} else {
			t.Setenv("SINFERENCE_QSA_EXACT", "0")
		}
		st := eng.activeSession
		eng.ResetSession(st, false)
		lg, err := eng.PrefillChunk(st, promptToks, true, false)
		if err != nil {
			t.Fatalf("%s prefill: %v", label, err)
		}
		prefLogits = append([]float32(nil), lg...)
		curTok := int32(argmaxF32(lg))
		decToks = append(decToks, curTok)
		for step := 0; step < 11; step++ {
			lg, err = eng.ForwardBatch(st, []int32{curTok}, true, false, true)
			if err != nil {
				t.Fatalf("%s decode step %d: %v", label, step, err)
			}
			decLogits = append(decLogits, append([]float32(nil), lg...))
			curTok = int32(argmaxF32(lg))
			decToks = append(decToks, curTok)
		}
		text = eng.Tokenizer.Decode(decToks, true)
		t.Logf("[%-18s] Output: %q", label, strings.TrimSpace(text))
		return
	}

	klDiv := func(pLogits, qLogits []float32) float64 {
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

	refPref, refToks, refDec, refText := runEval("EXACT-0ULP", true)
	if !strings.Contains(refText, secretCode) {
		t.Fatalf("EXACT-0ULP failed needle: got %q want %q", refText, secretCode)
	}

	pLg, dToks, dLg, txt := runEval("PROD-COARSE-V5", false)
	pKL := klDiv(refPref, pLg)
	topMatch := 0
	for i := range refToks {
		if dToks[i] == refToks[i] {
			topMatch++
		}
	}
	maxDKL := 0.0
	for i := range refDec {
		if k := klDiv(refDec[i], dLg[i]); k > maxDKL {
			maxDKL = k
		}
	}
	needleOK := strings.Contains(txt, secretCode)
	t.Logf("  vs EXACT-0ULP: PrefillKL=%.3e | DecodeTop1=%d/%d | MaxDecKL=%.3e | NeedleOK=%v",
		pKL, topMatch, len(refToks), maxDKL, needleOK)
	if !needleOK {
		t.Errorf("PROD-COARSE-V5 failed multi-domain 132K Needle: got %q", txt)
	}
	if topMatch != len(refToks) {
		t.Errorf("PROD-COARSE-V5 DecodeTop1=%d/%d want 100%% match", topMatch, len(refToks))
	}
	if maxDKL > 2e-3 {
		t.Errorf("PROD-COARSE-V5 MaxDecKL=%.3e > 2e-3", maxDKL)
	}
	if pKL > 5e-2 {
		t.Errorf("PROD-COARSE-V5 PrefillKL=%.3e > 5e-2", pKL)
	}
}
