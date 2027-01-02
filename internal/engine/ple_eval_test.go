package engine

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

type pplPassage struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

type pplGenre struct {
	Name     string       `json:"name"`
	Desc     string       `json:"desc"`
	Passages []pplPassage `json:"passages"`
}

type pplCorpus struct {
	Version int        `json:"version"`
	Genres  []pplGenre `json:"genres"`
}

// defaultMITPPLCorpus provides a compact, MIT-clean fallback 4-genre corpus
// when SINFERENCE_PPL_CORPUS is not set.
func defaultMITPPLCorpus() pplCorpus {
	return pplCorpus{
		Version: 1,
		Genres: []pplGenre{
			{
				Name: "ja_prose",
				Desc: "Japanese prose & proper nouns",
				Passages: []pplPassage{
					{ID: "ja_1", Text: "日本の新幹線は1964年10月1日に東海道新幹線（東京駅〜新大阪駅間）が開業して以来、高速鉄道網として全国へ広がった。現在では東北新幹線、上越新幹線、北陸新幹線、山陽新幹線、九州新幹線、北海道新幹線、西九州新幹線が運行されており、高度な自動列車制御装置（ATC）によって高い定時性と安全性を維持している。"},
					{ID: "ja_2", Text: "富士山の標高は3,776メートルであり、静岡県と山梨県にまたがる活火山である。宝永4年（1707年）の宝永大噴火以降、約300年間にわたり噴火していないが、気象庁によって常時観測火山に指定されている。2013年には「富士山—信仰の対象と芸術の源泉」としてユネスコの世界文化遺産に登録された。"},
				},
			},
			{
				Name: "en_prose",
				Desc: "English general technical & encyclopedia prose",
				Passages: []pplPassage{
					{ID: "en_1", Text: "Modern graphics processing units achieve high throughput by executing thousands of lightweight threads in lockstep across wide SIMD units called warps or wavefronts. Memory latency is hidden through high occupancy and rapid hardware context switching between resident wavefronts rather than deep out-of-order speculation."},
					{ID: "en_2", Text: "Solid-state drives connected over PCI Express with the NVMe protocol expose deep submission and completion queues directly to the host operating system. Using asynchronous I/O interfaces such as Linux io_uring with O_DIRECT bypasses page-cache locking and enables hundreds of thousands of random 4 KiB reads per second."},
				},
			},
			{
				Name: "code_go_py",
				Desc: "Go & Python source code",
				Passages: []pplPassage{
					{ID: "go_1", Text: "package cache\n\nimport (\n\t\"context\"\n\t\"sync\"\n\t\"time\"\n)\n\ntype Entry[V any] struct {\n\tValue     V\n\tExpiresAt time.Time\n}\n\ntype Store[K comparable, V any] struct {\n\tmu    sync.RWMutex\n\titems map[K]Entry[V]\n}\n\nfunc (s *Store[K, V]) Get(ctx context.Context, key K) (V, bool) {\n\ts.mu.RLock()\n\tdefer s.mu.RUnlock()\n\te, ok := s.items[key]\n\tif !ok || time.Now().After(e.ExpiresAt) {\n\t\tvar zero V\n\t\treturn zero, false\n\t}\n\treturn e.Value, true\n}\n"},
				},
			},
			{
				Name: "json_toolcall",
				Desc: "Agent tool-calling & JSON logs",
				Passages: []pplPassage{
					{ID: "tool_1", Text: "<|im_start|>system\nAvailable tools: read_file, edit_file, bash.<|im_end|>\n<|im_start|>user\nInspect internal/engine/ppl.go and report its exported functions as JSON.<|im_end|>\n<|im_start|>assistant\n<think>\nLet me read internal/engine/ppl.go first.\n</think>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"internal/engine/ppl.go\", \"start_line\": 1, \"end_line\": 80}}\n</tool_call><|im_end|>"},
				},
			},
		},
	}
}

// TestEvalPerplexityMatchesForwardToken verifies that GPU batched EvalPerplexity (OPTIN=0)
// matches token-by-token ForwardToken FP64 log-softmax NLL accumulation.
func TestEvalPerplexityMatchesForwardToken(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:           testShard1,
		Shard2Path:           testShard2,
		PLEPath:              testPLE,
		ProfilePath:          testProfile,
		MaxVRAMSegments:      16,
		CopyRAMExperts:       false,
		KVResidentCells:      4096,
		DeterministicPrefill: true,
		DisableSpeculative:   true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	sample := "日本の新幹線は1964年に東海道新幹線が開業して以来、東京と大阪を結ぶ大動脈として発展してきた。Vulkan 1.4 compute shaders enable high-bandwidth inference."
	toks := eng.Tokenizer.Encode(sample, true)
	st := eng.activeSession

	// 1. Exact token-by-token Decode NLL
	eng.ResetSession(st, false)
	var refNLL float64
	for i := 0; i < len(toks)-1; i++ {
		lg, err := eng.ForwardToken(st, toks[i], true, false)
		if err != nil {
			t.Fatalf("ForwardToken(%d): %v", i, err)
		}
		refNLL += logSoftmaxNLL(lg, toks[i+1])
	}
	refPPL := math.Exp(refNLL / float64(len(toks)-1))

	// 2. Batched Prefill EvalPerplexity (OPTIN=0)
	got, err := eng.EvalPerplexity(st, toks, false)
	if err != nil {
		t.Fatalf("EvalPerplexity: %v", err)
	}
	relErr := math.Abs(got.PPL-refPPL) / refPPL
	t.Logf("N=%d transitions | ForwardToken PPL=%.6f (NLL=%.6f) vs EvalPerplexity PPL=%.6f (NLL=%.6f) | relErr=%.4f%% (%.1f ms)",
		got.Tokens, refPPL, refNLL, got.PPL, got.NLLSum, relErr*100.0, got.ElapsedMS)
	if got.Tokens != len(toks)-1 {
		t.Fatalf("EvalPerplexity token count=%d, want %d", got.Tokens, len(toks)-1)
	}
	if relErr > 0.025 {
		t.Fatalf("EvalPerplexity diverged from ForwardToken: relErr=%.4f%% > 2.5%%", relErr*100.0)
	}
}

// TestPLEStep1PerplexityComparison runs Issue #16 Step 1: deterministic genre-wise Perplexity
// comparison across IQ4_NL, Q8_0, and BF16 PLE tables on the same UD-IQ2_XS base model.
// Set SINFERENCE_PPL_CORPUS=/path/to/corpus.json for a custom 15K-20K token 4-genre corpus,
// SINFERENCE_PPL_OPTIN=1 to evaluate OPTIN=1 (default 0 = strict FP32/FP16 deterministic),
// and SINFERENCE_PPL_OUT=/path/to/results.json to save detailed per-passage JSON metrics.
func TestPLEStep1PerplexityComparison(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	corpus := defaultMITPPLCorpus()
	if cp := os.Getenv("SINFERENCE_PPL_CORPUS"); cp != "" {
		raw, err := os.ReadFile(cp)
		if err != nil {
			t.Fatalf("read SINFERENCE_PPL_CORPUS %q: %v", cp, err)
		}
		if err := json.Unmarshal(raw, &corpus); err != nil {
			t.Fatalf("parse SINFERENCE_PPL_CORPUS %q: %v", cp, err)
		}
	}

	optInMode := os.Getenv("SINFERENCE_PPL_OPTIN") == "1"
	variants := []string{"IQ4_NL", "Q8_0", "BF16"}
	for _, v := range variants {
		if _, err := os.Stat(testutil.PLEForQuant(v)); err != nil {
			t.Skipf("PLE %s not present at %s", v, testutil.PLEForQuant(v))
		}
	}

	type passageMetric struct {
		Genre  string  `json:"genre"`
		ID     string  `json:"id"`
		Tokens int     `json:"tokens"`
		NLLSum float64 `json:"nll_sum"`
		PPL    float64 `json:"ppl"`
	}
	type genreSummary struct {
		Name   string  `json:"name"`
		Tokens int     `json:"tokens"`
		NLLSum float64 `json:"nll_sum"`
		PPL    float64 `json:"ppl"`
	}
	type variantResult struct {
		Variant   string                   `json:"variant"`
		RowBytes  uint64                   `json:"row_bytes"`
		OPTIN     bool                     `json:"optin"`
		TotalToks int                      `json:"total_tokens"`
		TotalNLL  float64                  `json:"total_nll"`
		TotalPPL  float64                  `json:"total_ppl"`
		ElapsedMS float64                  `json:"elapsed_ms"`
		Genres    map[string]genreSummary  `json:"genres"`
		Passages  map[string]passageMetric `json:"passages"`
	}

	results := make(map[string]*variantResult, len(variants))

	for _, v := range variants {
		plePath := testutil.PLEForQuant(v)
		eng, err := Load(Options{
			Shard1Path:           testShard1,
			Shard2Path:           testShard2,
			PLEPath:              plePath,
			ProfilePath:          testProfile,
			KeepVRAMMiB:          1280,
			ElasticSysRAMKeepMiB: 4096,
			CopyRAMExperts:       true,
			KVResidentCells:      32768,
			DeterministicPrefill: !optInMode,
			DisableSpeculative:   true,
		})
		if err != nil {
			t.Fatalf("Load(%s): %v", v, err)
		}
		eng.WaitPhase2RAM()

		vr := &variantResult{
			Variant:  v,
			RowBytes: eng.PLERowBytes(),
			OPTIN:    optInMode,
			Genres:   make(map[string]genreSummary),
			Passages: make(map[string]passageMetric),
		}
		st := eng.activeSession
		for _, g := range corpus.Genres {
			var gNLL float64
			gTok := 0
			for _, p := range g.Passages {
				toks := eng.Tokenizer.Encode(p.Text, true)
				res, err := eng.EvalPerplexity(st, toks, false)
				if err != nil {
					eng.Close()
					t.Fatalf("[%s] %s/%s: %v", v, g.Name, p.ID, err)
				}
				gNLL += res.NLLSum
				gTok += res.Tokens
				vr.ElapsedMS += res.ElapsedMS
				key := g.Name + "/" + p.ID
				vr.Passages[key] = passageMetric{
					Genre: g.Name, ID: p.ID, Tokens: res.Tokens, NLLSum: res.NLLSum, PPL: res.PPL,
				}
			}
			vr.Genres[g.Name] = genreSummary{
				Name: g.Name, Tokens: gTok, NLLSum: gNLL, PPL: math.Exp(gNLL / float64(gTok)),
			}
			vr.TotalNLL += gNLL
			vr.TotalToks += gTok
		}
		vr.TotalPPL = math.Exp(vr.TotalNLL / float64(vr.TotalToks))
		results[v] = vr
		t.Logf("[%s | %d B/row | OPTIN=%v] Total %d tok -> PPL=%.6f (NLL=%.4f, %.1f ms)",
			v, vr.RowBytes, optInMode, vr.TotalToks, vr.TotalPPL, vr.TotalNLL, vr.ElapsedMS)
		eng.Close()
	}

	rIQ4 := results["IQ4_NL"]
	rQ8 := results["Q8_0"]
	rBF := results["BF16"]

	t.Logf("")
	t.Logf("=== Step 1 Genre-wise Perplexity Comparison (OPTIN=%v, Total=%d tokens) ===", optInMode, rIQ4.TotalToks)
	t.Logf("%-15s %7s | %10s %10s %10s | %9s %9s | %11s | %s",
		"Genre", "Tokens", "IQ4_NL PPL", "Q8_0 PPL", "BF16 PPL", "Q8 vs IQ4", "BF vs IQ4", "Q8 Recovery", "Win(BF<IQ4)")
	for _, g := range corpus.Genres {
		gIQ4 := rIQ4.Genres[g.Name]
		gQ8 := rQ8.Genres[g.Name]
		gBF := rBF.Genres[g.Name]
		dQ8Pct := (gQ8.PPL - gIQ4.PPL) / gIQ4.PPL * 100.0
		dBFPct := (gBF.PPL - gIQ4.PPL) / gIQ4.PPL * 100.0
		recov := 0.0
		if math.Abs(gBF.PPL-gIQ4.PPL) > 1e-12 {
			recov = (gIQ4.PPL - gQ8.PPL) / (gIQ4.PPL - gBF.PPL) * 100.0
		}
		wins := 0
		for _, p := range g.Passages {
			k := g.Name + "/" + p.ID
			if rBF.Passages[k].PPL < rIQ4.Passages[k].PPL {
				wins++
			}
		}
		t.Logf("%-15s %7d | %10.5f %10.5f %10.5f | %+8.3f%% %+8.3f%% | %10.1f%% | %d/%d",
			g.Name, gIQ4.Tokens, gIQ4.PPL, gQ8.PPL, gBF.PPL, dQ8Pct, dBFPct, recov, wins, len(g.Passages))
	}
	totDQ8 := (rQ8.TotalPPL - rIQ4.TotalPPL) / rIQ4.TotalPPL * 100.0
	totDBF := (rBF.TotalPPL - rIQ4.TotalPPL) / rIQ4.TotalPPL * 100.0
	totRecov := 0.0
	if math.Abs(rBF.TotalPPL-rIQ4.TotalPPL) > 1e-12 {
		totRecov = (rIQ4.TotalPPL - rQ8.TotalPPL) / (rIQ4.TotalPPL - rBF.TotalPPL) * 100.0
	}
	totWins, totPass := 0, 0
	for k, pIQ4 := range rIQ4.Passages {
		totPass++
		if rBF.Passages[k].PPL < pIQ4.PPL {
			totWins++
		}
	}
	t.Logf("%-15s %7d | %10.5f %10.5f %10.5f | %+8.3f%% %+8.3f%% | %10.1f%% | %d/%d",
		"OVERALL", rIQ4.TotalToks, rIQ4.TotalPPL, rQ8.TotalPPL, rBF.TotalPPL, totDQ8, totDBF, totRecov, totWins, totPass)

	if outPath := os.Getenv("SINFERENCE_PPL_OUT"); outPath != "" {
		b, err := json.MarshalIndent(results, "", "  ")
		if err != nil {
			t.Fatalf("marshal results: %v", err)
		}
		if err := os.WriteFile(outPath, b, 0o644); err != nil {
			t.Fatalf("write SINFERENCE_PPL_OUT: %v", err)
		}
		t.Logf("Saved detailed PPL results to %s", outPath)
	}
}
