package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	sub := os.Args[1]
	args := os.Args[2:]
	if root, rootErr := findRepoRoot(); rootErr == nil {
		if err := loadDotEnv(filepath.Join(root, ".env")); err != nil {
			fmt.Fprintf(os.Stderr, "warning: could not load .env: %v\n", err)
		}
	}

	var (
		code int
		err  error
	)
	switch sub {
	case "gate":
		code, err = cmdGate(args)
	case "bench":
		code, err = cmdBench(args)
	case "all":
		code, err = cmdAll(args)
	case "report":
		code, err = cmdReport(args)
	case "list":
		cmdList()
	case "-h", "--help", "help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n\n", sub)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	os.Exit(code)
}

func usage() {
	fmt.Fprintln(os.Stderr, `Usage: go run ./tools/verify <command> [flags]

Commands:
  gate    Run quality gates (default: standard tier)
            --fast       Tier 1 only (vet, unit, isa)
            --env-check  Post-update smoke (vet, unit, abi-check, doctor, gate-phase7)
            --full       Tier 1-3 (adds Issue #39 132K Needle+KL and Issue #18 GPU Indexer)
            --only       Comma-separated gate IDs
            --fail-fast  Stop on first failure
            --dry-run    Print plan without running
            --out-dir    Custom output directory

  bench   Run benchmark suites (default: clean mode, GPUPROF=0)
            --prof       Enable 10ns GPUProfiler (SINFERENCE_GPUPROF=1)
            --only       Comma-separated bench IDs (or aliases: pi-1..3, issue63-empty/depth/aiperf)
            --kv         KV quant list: all, int8, sealkv42 (comma-separated)
            --depths     Override SINFERENCE_BENCH_DEPTHS (comma-separated)
            --fail-fast  Stop on first failure
            --dry-run    Print plan without running
            --out-dir    Custom output directory

  all     Run gate --full followed by bench in one run directory
            Supports --prof, --kv, --depths, --fail-fast, --dry-run, --out-dir

  report  Regenerate summary.md for a run dir (default: verifylogs/latest)
            --diff <baseDir> <targetDir>  Compare two run directories

  list    Show available gate and benchmark IDs`)
}

func cmdGate(args []string) (int, error) {
	fs := flag.NewFlagSet("gate", flag.ContinueOnError)
	fast := fs.Bool("fast", false, "run Tier 1 (fast) gates only")
	envCheck := fs.Bool("env-check", false, "run post-update environment smoke gate")
	full := fs.Bool("full", false, "run Tier 1-3 (full) gates")
	only := fs.String("only", "", "comma-separated gate IDs")
	failFast := fs.Bool("fail-fast", false, "stop on first failure")
	dryRun := fs.Bool("dry-run", false, "print plan without executing")
	outDir := fs.String("out-dir", "", "custom output directory")
	if err := fs.Parse(args); err != nil {
		return 2, err
	}
	modeFlags := 0
	if *fast {
		modeFlags++
	}
	if *envCheck {
		modeFlags++
	}
	if *full {
		modeFlags++
	}
	if modeFlags > 1 {
		return 2, fmt.Errorf("cannot combine --fast, --env-check, and --full")
	}
	tier := "standard"
	switch {
	case *fast:
		tier = "fast"

	case *envCheck:
		tier = "env-check"

	case *full:
		tier = "full"

	}
	steps, err := buildGatePlan(GateOptions{
		Tier: tier,
		Only: splitCSV(*only),
	})
	if err != nil {
		return 2, err
	}
	mode := "gate-" + tier
	if *only != "" {
		mode = "gate-only"
	}
	return runPlan(mode, false, steps, *outDir, *failFast, *dryRun)
}

func cmdBench(args []string) (int, error) {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	prof := fs.Bool("prof", false, "enable 10ns GPUProfiler (SINFERENCE_GPUPROF=1)")
	only := fs.String("only", "", "comma-separated bench IDs")
	kv := fs.String("kv", "", "KV quant mode(s): all, int8, sealkv42")
	depths := fs.String("depths", "", "override SINFERENCE_BENCH_DEPTHS")
	failFast := fs.Bool("fail-fast", false, "stop on first failure")
	dryRun := fs.Bool("dry-run", false, "print plan without executing")
	outDir := fs.String("out-dir", "", "custom output directory")
	if err := fs.Parse(args); err != nil {
		return 2, err
	}
	steps, err := buildBenchPlan(BenchOptions{
		Prof:   *prof,
		Only:   splitCSV(*only),
		KVList: splitCSV(*kv),
		Depths: *depths,
	})
	if err != nil {
		return 2, err
	}
	mode := "bench-clean"
	if *prof {
		mode = "bench-prof"
	}
	return runPlan(mode, *prof, steps, *outDir, *failFast, *dryRun)
}

func cmdAll(args []string) (int, error) {
	fs := flag.NewFlagSet("all", flag.ContinueOnError)
	prof := fs.Bool("prof", false, "enable 10ns GPUProfiler (SINFERENCE_GPUPROF=1)")
	kv := fs.String("kv", "", "KV quant mode(s): all, int8, sealkv42")
	depths := fs.String("depths", "", "override SINFERENCE_BENCH_DEPTHS")
	failFast := fs.Bool("fail-fast", false, "stop on first failure")
	dryRun := fs.Bool("dry-run", false, "print plan without executing")
	outDir := fs.String("out-dir", "", "custom output directory")
	if err := fs.Parse(args); err != nil {
		return 2, err
	}
	gateSteps, err := buildGatePlan(GateOptions{Tier: "full"})
	if err != nil {
		return 2, err
	}
	benchSteps, err := buildBenchPlan(BenchOptions{
		Prof:   *prof,
		KVList: splitCSV(*kv),
		Depths: *depths,
	})
	if err != nil {
		return 2, err
	}
	steps := make([]Step, 0, len(gateSteps)+len(benchSteps))
	steps = append(steps, gateSteps...)
	steps = append(steps, benchSteps...)
	mode := "all-clean"
	if *prof {
		mode = "all-prof"
	}
	return runPlan(mode, *prof, steps, *outDir, *failFast, *dryRun)
}

func cmdReport(args []string) (int, error) {
	fs := flag.NewFlagSet("report", flag.ContinueOnError)
	diff := fs.Bool("diff", false, "compare two run directories")
	if err := fs.Parse(args); err != nil {
		return 2, err
	}
	repoRoot, err := findRepoRoot()
	if err != nil {
		return 1, err
	}
	resolve := func(p string) string {
		if filepath.IsAbs(p) {
			return p
		}
		return filepath.Join(repoRoot, p)
	}
	if *diff {
		if fs.NArg() != 2 {
			return 2, fmt.Errorf("report --diff requires <baseDir> <targetDir>")
		}
		md, err := RenderDiff(resolve(fs.Arg(0)), resolve(fs.Arg(1)))
		if err != nil {
			return 1, err
		}
		fmt.Print(md)
		return 0, nil
	}
	target := filepath.Join(repoRoot, "verifylogs", "latest")
	if fs.NArg() >= 1 {
		target = resolve(fs.Arg(0))
	}
	md, err := GenerateSummary(target)
	if err != nil {
		return 1, err
	}
	fmt.Print(md)
	return 0, nil
}

func cmdList() {
	fmt.Println("Quality Gates:")
	for _, g := range gateCatalog {
		fmt.Printf("  %-20s [%-8s] %s\n", g.ID, g.Tier, g.Note)
	}
	fmt.Println("\nBenchmarks:")
	for _, b := range benchCatalog {
		fmt.Printf("  %-20s [kv=%-13s] %s\n", b.ID, strings.Join(b.DefaultKVs, ","), b.Description)
	}
}
