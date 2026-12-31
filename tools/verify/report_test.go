package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildPlans(t *testing.T) {
	fast, err := buildGatePlan(GateOptions{Tier: "fast"})
	if err != nil {
		t.Fatal(err)
	}
	if len(fast) != 3 {
		t.Fatalf("fast tier: got %d steps, want 3", len(fast))
	}

	envChk, err := buildGatePlan(GateOptions{Tier: "env-check"})
	if err != nil {
		t.Fatal(err)
	}
	wantEnvIDs := []string{"vet", "unit", "abi-check", "doctor", "gate-phase7"}
	if len(envChk) != len(wantEnvIDs) {
		t.Fatalf("env-check tier: got %d steps, want %d", len(envChk), len(wantEnvIDs))
	}
	for i, w := range wantEnvIDs {
		if envChk[i].ID != w {
			t.Fatalf("env-check step %d: got %q, want %q", i, envChk[i].ID, w)
		}
	}

	std, err := buildGatePlan(GateOptions{Tier: "standard"})
	if err != nil {
		t.Fatal(err)
	}
	if len(std) != 11 {
		t.Fatalf("standard tier: got %d steps, want 11", len(std))
	}

	full, err := buildGatePlan(GateOptions{Tier: "full"})
	if err != nil {
		t.Fatal(err)
	}
	if len(full) != 13 {
		t.Fatalf("full tier: got %d steps, want 13", len(full))
	}

	bench, err := buildBenchPlan(BenchOptions{
		Prof:   true,
		Only:   []string{"issue18", "issue63-aiperf"},
		KVList: []string{"int8"},
		Depths: "983040",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(bench) != 2 {
		t.Fatalf("bench plan: got %d steps, want 2", len(bench))
	}
	for _, s := range bench {
		envJoined := strings.Join(s.Env, " ")
		if !strings.Contains(envJoined, "SINFERENCE_KV_QUANT=int8") {
			t.Errorf("step %s missing SINFERENCE_KV_QUANT=int8: %s", s.ID, envJoined)
		}
		if !strings.Contains(envJoined, "SINFERENCE_GPUPROF=1") {
			t.Errorf("step %s missing SINFERENCE_GPUPROF=1: %s", s.ID, envJoined)
		}
		if !strings.Contains(envJoined, "SINFERENCE_BENCH_DEPTHS=983040") {
			t.Errorf("step %s missing SINFERENCE_BENCH_DEPTHS=983040: %s", s.ID, envJoined)
		}
	}
	if !strings.Contains(strings.Join(bench[1].Env, " "), "SINFERENCE_ISSUE63_BENCH=aiperf") {
		t.Errorf("issue63-aiperf missing BENCH=aiperf: %v", bench[1].Env)
	}
}

func TestParseRunAndHealth(t *testing.T) {
	dir := t.TempDir()
	meta := RunMeta{
		Mode:        "all-prof",
		GPUProf:     true,
		Commit:      "abc1234",
		Branch:      "chore/verify-harness",
		PowerCapUW:  "275000000",
		DurationSec: 42.5,
		Steps: []StepMeta{
			{ID: "gate-phase5-optin0", Kind: "gate", Tier: "standard", LogFile: "01_gate.log", Status: "PASS", DurationSec: 10.0},
			{ID: "bench-phase8-prefill-int8", Kind: "bench", Tier: "bench", KVQuant: "int8", LogFile: "02_p8.log", Status: "PASS", DurationSec: 5.0},
			{ID: "bench-startup-sealkv42", Kind: "bench", Tier: "bench", KVQuant: "sealkv42", LogFile: "03_startup.log", Status: "PASS", DurationSec: 5.0},
			{ID: "bench-pi-int8", Kind: "bench", Tier: "bench", KVQuant: "int8", LogFile: "04_pi.log", Status: "PASS", DurationSec: 5.0},
			{ID: "bench-issue17-int8", Kind: "bench", Tier: "bench", KVQuant: "int8", LogFile: "05_i17.log", Status: "PASS", DurationSec: 5.0},
			{ID: "bench-issue18-sealkv42", Kind: "bench", Tier: "bench", KVQuant: "sealkv42", LogFile: "06_i18.log", Status: "PASS", DurationSec: 5.0},
			{ID: "bench-issue63-int8", Kind: "bench", Tier: "bench", KVQuant: "int8", LogFile: "07_i63.log", Status: "PASS", DurationSec: 7.5},
		},
	}
	if err := writeMeta(dir, meta); err != nil {
		t.Fatal(err)
	}

	writeLog := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeLog("01_gate.log", `    phase5_test.go:154: === Gate B Summary (8 prompts): prefill top1=8/8 meanKL=0.001515 | +1tok top1=8/8 meanKL=0.000071 ===
--- PASS: TestPhase5GateBQualityAndESP (10.00s)
`)
	writeLog("02_p8.log", `    phase8_profile_test.go:110: [CLEAN] Prefill  4096 tok:  1169.7 ms ->  3501.6 tok/s | Emb=0.2
    phase8_profile_test.go:110: [CLEAN] Prefill 18432 tok:  3481.3 ms ->  5294.6 tok/s | Emb=1.2
    phase8_profile_test.go:218: [CLEAN] Prose MTP+Suffix (p2)    |  96 tok in  757.9 ms -> 126.66 tok/s | hit= 99.6%
        === GPU Profile: Prefill 18K (18432 tok) ===
        Wall=2895.92 ms | GPU_DispatchSum=2891.58 ms | GPU_CBWall=2891.58 ms | GPU/Wall=99.9% | CBs=193 | Barriers=2190 | Overflow=true
        [Top 25 Kernels (Aggregated)]
        Kernel                                 Calls    GPU_ms  Share   Avg_us   Min_us   Max_us    AvgWGs
        Prefill_GemmS8_128x128_256               252    127.61  18.3%    506.4     61.8   1562.0       926
`)
	writeLog("03_startup.log", `    prefill_startup_bench_test.go:109: [Prefill   2048 tok] pf=  729.2ms (2808.5 t/s) + recl=   0.0ms => TTFT=  729.2ms (2808.5 t/s) | ch= 1
`)
	writeLog("04_pi.log", `    pi_workload_bench_test.go:117: [Suite1 Prose MTP+Suffix (p2) ] 128 tok in 1160.3 ms -> 110.31 tok/s | hit= 97.6%
    pi_workload_bench_test.go:202: [Suite2 Prefill 16384 tok]  2630.8 ms ->  6227.7 tok/s (chunks=1)
    pi_workload_bench_test.go:353: [SUMMARY] Prose_p2=110.31 tok/s | Prose_postPF=110.78 tok/s | pi_0_to_190K: Prefill=189000 new tok in 37.9s (4988 tok/s), Decode=554 tok in 4.7s (119.0 tok/s)
`)
	writeLog("05_i17.log", `    issue17_longctx_prefill_bench_test.go:201: [CLEAN P960K-bulk18K   960K+18K]  3079.5 ms ->  5985.4 tok/s | chunks=1 vramFree=1112MiB
`)
	writeLog("06_i18.log", `    issue18_longctx_decode_bench_test.go:426: [T=1 960K-steady  pos= 983072] CLEAN:  56.27 tok/s ( 17.77 ms/step)
    issue18_longctx_decode_bench_test.go:502: [SPEC 960K-steady pos= 983136] CLEAN: 148.24 tok/s ( 43.17 ms/win) | freeVRAM=1285MiB
`)
	writeLog("07_i63.log", `Coherence test FAILED.
        | Qwen3.8-Flash-Next-UD-IQ2_XS | ctx_pp @ d983040 | 5526.90 ± 0.00 |              | 177865.68 ± 0.00 |
    issue63_external_profile_bench_test.go:284: [Issue63 Exec] uvx --python 3.12 aiperf profile --artifact-dir /tmp/x/out_json_greedy
        Profiling: 3/3 complete | worker_errors=2 | elapsed=6.14s
        │               Output Token Throughput Per User │   135.38 │
        │  E2E Output Token Throughput (tokens/sec/user) │   125.40 │
        │                       Inter Token Latency (ms) │     7.39 │
        │                       Time to First Token (ms) │   157.20 │
`)

	pr, err := ParseRun(dir)
	if err != nil {
		t.Fatal(err)
	}
	if pr.Health.CoherenceFail != 1 || pr.Health.WorkerErrorsMax != 2 || pr.Health.OverflowCount != 1 {
		t.Fatalf("unexpected health: %+v", pr.Health)
	}
	if !pr.Health.HasMinFreeVRAM || pr.Health.MinFreeVRAMMiB != 1112 {
		t.Fatalf("unexpected min freeVRAM: %+v", pr.Health)
	}
	wantMetrics := map[string]float64{
		"phase8_prefill/int8/18432tok":             5294.6,
		"phase8_decode/int8/Prose MTP+Suffix (p2)": 126.66,
		"startup/sealkv42/2048tok_pf":              2808.5,
		"startup/sealkv42/2048tok_ttft":            729.2,
		"pi/int8/suite1/Prose MTP+Suffix (p2)":     110.31,
		"pi/int8/suite2/pf_16384tok":               6227.7,
		"pi/int8/suite3/dec_avg":                   119.0,
		"issue17/int8/P960K-bulk18K":               5985.4,
		"issue18/sealkv42/t1_960K-steady":          56.27,
		"issue18/sealkv42/spec_960K-steady":        148.24,
		"issue63_benchy/int8/ctx_pp @ d983040":     5526.90,
		"issue63_aiperf/int8/json_greedy/out_tps":  135.38,
		"issue63_aiperf/int8/json_greedy/itl":      7.39,
		"issue63_aiperf/int8/json_greedy/ttft":     157.20,
	}
	for k, want := range wantMetrics {
		got, ok := pr.metricByID[k]
		if !ok {
			t.Errorf("missing metric %q (have: %v)", k, pr.Metrics)
			continue
		}
		if math.Abs(got.Value-want) > 1e-6 {
			t.Errorf("metric %q = %.4f, want %.4f", k, got.Value, want)
		}
	}
	if len(pr.GPUProfs) != 1 || len(pr.GPUProfs[0].TopKernels) != 1 {
		t.Fatalf("unexpected GPUProfs: %+v", pr.GPUProfs)
	}
	md, err := GenerateSummary(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(md, "Prefill_GemmS8_128x128_256") || !strings.Contains(md, "Gate B Summary") {
		t.Fatalf("summary.md missing expected content:\n%s", md)
	}
	if pr.Health.FatalCount != 0 || !strings.Contains(md, "| Runtime fatal / signals | `0` |") {
		t.Fatalf("expected 0 fatal signals in healthy run: health=%+v\n%s", pr.Health, md)
	}
}

func TestParseRunFatalSignals(t *testing.T) {
	dir := t.TempDir()
	meta := RunMeta{
		Mode:   "gate-standard",
		Commit: "deadbeef",
		Steps: []StepMeta{
			{ID: "gate-phase6", Kind: "gate", Tier: "standard", LogFile: "01_p6.log", Status: "FAIL", DurationSec: 32.5},
			{ID: "gate-phase7", Kind: "gate", Tier: "standard", LogFile: "02_p7.log", Status: "FAIL", DurationSec: 33.1},
			{ID: "gate-ok", Kind: "gate", Tier: "standard", LogFile: "03_ok.log", Status: "PASS", DurationSec: 1.0},
		},
	}
	if err := writeMeta(dir, meta); err != nil {
		t.Fatal(err)
	}
	writeLog := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeLog("01_p6.log", `=== RUN   TestPhase6ElasticVRAMSpillCompactionAndRAMGrow
fatal error: unexpected signal during runtime execution
[signal SIGSEGV: segmentation violation code=0x1 addr=0x0 pc=0x44b664]

goroutine 7 gp=0x55b07e2e3c0 m=25 mp=0x55b2d900008 [running]:
runtime.throw({0xbf9a8a?, 0x0?})
	/usr/local/go/src/runtime/panic.go:1245 +0x48
runtime.sigpanic()
	/usr/local/go/src/runtime/signal_unix.go:915 +0x3d6
runtime.(*spanSet).pop(0xa000?)
	/usr/local/go/src/runtime/mspanset.go:211 +0xa4
`)
	writeLog("02_p7.log", `    phase7_test.go:178: Gate A (esp=false): T=4 kl=0.00002831 maxDiff=0.085657 top1=248046/248046
fatal error: unexpected signal during runtime execution
[signal SIGSEGV: segmentation violation code=0x1 addr=0x792e933d0400 pc=0x44b679]

goroutine 3 gp=0x457843732c0 m=7 mp=0x45784443808 [running]:
runtime.throw({0xbf9a8a?, 0x0?})
	/usr/local/go/src/runtime/panic.go:1245 +0x48
runtime.sigpanic()
	/usr/local/go/src/runtime/signal_unix.go:915 +0x3d6
internal/runtime/atomic.(*UnsafePointer).Load(...)
	/usr/local/go/src/internal/runtime/atomic/types.go:466
runtime.(*atomicMSpanPointer).Load(...)
	/usr/local/go/src/runtime/mspanset.go:420
runtime.(*spanSet).pop(0x0?)
	/usr/local/go/src/runtime/mspanset.go:216 +0xb9
`)
	writeLog("03_ok.log", "--- PASS: TestOK (1.00s)\n")

	pr, err := ParseRun(dir)
	if err != nil {
		t.Fatal(err)
	}
	if pr.Health.FatalCount != 2 || len(pr.Health.FatalSignals) != 2 {
		t.Fatalf("expected 2 fatal signals, got %+v", pr.Health)
	}
	for _, h := range pr.Health.FatalSignals {
		if h.Frame != "runtime.(*spanSet).pop" {
			t.Errorf("step %s: got frame %q, want runtime.(*spanSet).pop", h.StepID, h.Frame)
		}
		if !strings.Contains(h.Signal, "SIGSEGV") {
			t.Errorf("step %s: missing SIGSEGV in %q", h.StepID, h.Signal)
		}
	}
	md := RenderSummary(pr)
	for _, want := range []string{
		"| Runtime fatal / signals | `2` |",
		"## Runtime Crashes",
		"| `gate-phase6` |",
		"| `gate-phase7` |",
		"runtime.(*spanSet).pop",
		"Gate A (esp=false)",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("summary missing %q:\n%s", want, md)
		}
	}
}

func TestRenderDiff(t *testing.T) {
	mkRun := func(commit, power, line string) string {
		dir := t.TempDir()
		meta := RunMeta{
			Mode:       "bench-clean",
			Commit:     commit,
			PowerCapUW: power,
			Steps: []StepMeta{
				{ID: "bench-issue17-int8", Kind: "bench", KVQuant: "int8", LogFile: "01.log", Status: "PASS"},
			},
		}
		if err := writeMeta(dir, meta); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "01.log"), []byte(line+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	base := mkRun("1111111", "275000000", "[CLEAN P960K-bulk18K   960K+18K]  3100.0 ms ->  5000.0 tok/s")
	target := mkRun("2222222", "275000000", "[CLEAN P960K-bulk18K   960K+18K]  2900.0 ms ->  5500.0 tok/s")

	md, err := RenderDiff(base, target)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(md, "+500.00") || !strings.Contains(md, "+10.00%") {
		t.Fatalf("unexpected diff output:\n%s", md)
	}
}
