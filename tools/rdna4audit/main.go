package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sasasin/sinference/internal/envcheck"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	sub := os.Args[1]
	args := os.Args[2:]

	var err error
	switch sub {
	case "unused":
		err = cmdUnused(args)
	case "rocm-diff":
		err = cmdROCmDiff(args)
	case "check-isa":
		err = cmdCheckISA(args)
	case "check-abi":
		err = cmdCheckABI(args)
	case "boundary":
		err = cmdBoundary(args)
	case "all":
		err = cmdAll(args)
	case "diff":
		err = cmdDiff(args)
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
}

func usage() {
	fmt.Fprintln(os.Stderr, `Usage: go run ./tools/rdna4audit <command> [flags]

Commands:
  unused      Compare exported *Asm methods in internal/rdna4/asm.go against
              call counts in internal/isa/ (prod vs test) and internal/rdna4/ir/
                --all    Show all methods (default: only 0 or <=3 prod calls)
                --json   Output JSON

  rocm-diff   Diff ROCm gfx1201 libraries, HSA headers, and amdgpu nvd.h
              against sinference (internal/rdna4, internal/hsa)
                --rocm       ROCm root (default: auto-detect /opt/rocm)
                --nvd        Path to amdgpu nvd.h (default: auto-detect /usr/src/amdgpu-*)
                --all-hsaco  Also scan Tensile fallback .hsaco files
                --top        Max unmatched mnemonics to show (default: 40)
                --json       Output JSON

  check-isa   Verify candidate gfx1201 instructions with llvm-mc -show-encoding
                --rocm   ROCm root (default: auto-detect /opt/rocm)
                --file   Read candidate instructions (one per line) from file
                --json   Output JSON
                [inst...]

  check-abi   Compare internal/hsa/hsa_abi.h and loader struct offsets against
              real ROCm headers (skipped cleanly when headers are absent)
                --rocm   ROCm root (default: auto-detect /opt/rocm)
                --json   Output JSON

  boundary    Summarize definition coverage and current-env verification status
              across all 7 external interface boundaries (GPU-free)
                --rocm   ROCm root (default: auto-detect /opt/rocm)
                --stamp  Path to last_verified_env.json (default: verifylogs/last_verified_env.json)
                --json   Output JSON

  all         Run unused + rocm-diff + check-abi + boundary and save snapshot.json + report.md under
              verifylogs/rdna4audit/<YYYYMMDD_HHMMSS>_<git-sha>_rocm<ver>/
                --rocm       ROCm root (default: auto-detect /opt/rocm)
                --nvd        Path to amdgpu nvd.h (default: auto-detect /usr/src/amdgpu-*)
                --all-hsaco  Also scan Tensile fallback .hsaco files
                --top        Max unmatched mnemonics in report.md (default: 40)
                --out-dir    Custom output directory

  diff        Compare two audit snapshots (directories or snapshot.json files)
                diff <base> <target>`)
}

func findRepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found from %s", dir)
		}
		dir = parent
	}
}

func cmdUnused(args []string) error {
	fs := flag.NewFlagSet("unused", flag.ContinueOnError)
	showAll := fs.Bool("all", false, "show all exported Asm methods")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := findRepoRoot()
	if err != nil {
		return err
	}
	report, err := scanUnused(root)
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	fmt.Printf("Exported *Asm ISA methods: %d (0 prod calls: %d [parked: %d], 1-3 prod calls: %d)\n\n",
		report.TotalMethods, report.ZeroProdCount, report.ParkedCount, report.LowProdCount)
	fmt.Printf("%-34s %6s %6s %6s %6s  %s\n", "Method", "Total", "ISA", "IR", "Test", "Status")
	fmt.Printf("%s\n", strings.Repeat("-", 76))
	for _, m := range report.Methods {
		if !*showAll && m.ProdTotal > 3 {
			continue
		}
		status := ""
		if m.ProdTotal == 0 {
			if m.Parked {
				status = "parked"
			} else {
				status = "unclassified"
			}
		}
		fmt.Printf("%-34s %6d %6d %6d %6d  %s\n", m.Name, m.ProdTotal, m.ISAProdCalls, m.IRProdCalls, m.ISATestCalls, status)
	}

	// Layer 2a: ISA *Spec reachability
	fmt.Printf("\n[Layer 2a] internal/isa *Spec reachability: total=%d (dead=%d, test-only=%d, diff-ref=%d)\n",
		report.TotalISASpecs, report.DeadISASpecCount, report.TestOnlyISASpecs, report.DiffRefISASpecs)
	for _, s := range report.ISASpecs {
		if !*showAll && s.Classification == "prod" {
			continue
		}
		fmt.Printf("  %-10s %-46s %s:%d (ext=%d isa=%d test=%d)\n",
			s.Classification, s.Name, s.File, s.Line, s.ExtProdCalls, s.ISACalls, s.TestCalls)
	}

	// Layer 2b: Unused *hsa.Kernel fields
	fmt.Printf("\n[Layer 2b] Unused *hsa.Kernel fields: %d\n", len(report.UnusedKernelFields))
	for _, kf := range report.UnusedKernelFields {
		fmt.Printf("  %-22s %-30s %s:%d (refs=%d)\n",
			kf.Struct, kf.Field, kf.File, kf.Line, kf.TotalProdRefs)
	}

	// Layer 3: Production os.Getenv inventory
	fmt.Printf("\n[Layer 3] Production os.Getenv calls: %d (%d unique keys)\n",
		len(report.ProdEnvVars), report.UniqueProdEnvCount)
	seenEnv := make(map[string]int)
	for _, e := range report.ProdEnvVars {
		seenEnv[e.Name]++
	}
	for _, e := range report.ProdEnvVars {
		if seenEnv[e.Name] < 0 {
			continue
		}
		fmt.Printf("  %-32s (%d refs, e.g. %s:%d)\n", e.Name, seenEnv[e.Name], e.File, e.Line)
		seenEnv[e.Name] = -1
	}
	return nil
}

func cmdROCmDiff(args []string) error {
	fs := flag.NewFlagSet("rocm-diff", flag.ContinueOnError)
	rocmOpt := fs.String("rocm", "", "ROCm root directory")
	nvdOpt := fs.String("nvd", "", "path to amdgpu nvd.h")
	allHSACO := fs.Bool("all-hsaco", false, "also scan rocblas Tensile fallback hsaco files")
	top := fs.Int("top", 40, "max unmatched mnemonics to print")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := findRepoRoot()
	if err != nil {
		return err
	}
	rocmReport, err := scanROCmDiff(root, ROCmOptions{
		ROCmDir:  *rocmOpt,
		NVDPath:  *nvdOpt,
		AllHSACO: *allHSACO,
	})
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rocmReport)
	}
	fmt.Print(renderROCmDiffMD(rocmReport, *top))
	return nil
}

func cmdCheckISA(args []string) error {
	fs := flag.NewFlagSet("check-isa", flag.ContinueOnError)
	rocmOpt := fs.String("rocm", "", "ROCm root directory")
	filePath := fs.String("file", "", "file containing one instruction per line")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var lines []string
	if *filePath != "" {
		b, err := os.ReadFile(*filePath)
		if err != nil {
			return err
		}
		lines = append(lines, splitNonEmptyLines(string(b))...)
	}
	lines = append(lines, fs.Args()...)
	if len(lines) == 0 {
		return fmt.Errorf("no instructions provided (pass positional args or --file)")
	}
	rocmDir, err := detectROCmDir(*rocmOpt)
	if err != nil {
		return err
	}
	llvmMC := filepath.Join(rocmDir, "lib", "llvm", "bin", "llvm-mc")
	results, err := checkISAInstructions(llvmMC, lines)
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(results)
	}
	for _, r := range results {
		if r.Supported {
			fmt.Printf("SUPPORTED   %-48s %s\n", r.Instruction, r.Encoding)
		} else {
			fmt.Printf("UNSUPPORTED %-48s %s\n", r.Instruction, r.Error)
		}
	}
	return nil
}

func cmdCheckABI(args []string) error {
	fs := flag.NewFlagSet("check-abi", flag.ContinueOnError)
	rocmOpt := fs.String("rocm", "", "ROCm root directory")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := findRepoRoot()
	if err != nil {
		return err
	}
	rep, err := checkABI(root, *rocmOpt)
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			return err
		}
	} else {
		fmt.Print(renderABICheckMD(rep))
	}
	if len(rep.Mismatches) > 0 {
		return fmt.Errorf("HSA ABI mismatch detected: %d/%d checks failed", len(rep.Mismatches), rep.TotalChecks)
	}
	return nil
}

func cmdBoundary(args []string) error {
	fs := flag.NewFlagSet("boundary", flag.ContinueOnError)
	rocmOpt := fs.String("rocm", "", "ROCm root directory")
	stampOpt := fs.String("stamp", "", "path to last_verified_env.json")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := findRepoRoot()
	if err != nil {
		return err
	}
	rep, err := scanBoundary(root, BoundaryOptions{
		ROCmDir:   *rocmOpt,
		StampPath: *stampOpt,
	})
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	}
	fmt.Print(renderBoundaryTable(rep))
	return nil
}

func cmdAll(args []string) error {
	fs := flag.NewFlagSet("all", flag.ContinueOnError)
	rocmOpt := fs.String("rocm", "", "ROCm root directory")
	nvdOpt := fs.String("nvd", "", "path to amdgpu nvd.h")
	allHSACO := fs.Bool("all-hsaco", false, "also scan rocblas Tensile fallback hsaco files")
	top := fs.Int("top", 40, "max unmatched mnemonics in report.md")
	outDir := fs.String("out-dir", "", "custom output directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := findRepoRoot()
	if err != nil {
		return err
	}
	snap, err := buildSnapshot(root, ROCmOptions{
		ROCmDir:  *rocmOpt,
		NVDPath:  *nvdOpt,
		AllHSACO: *allHSACO,
	})
	if err != nil {
		return err
	}
	dir, err := writeSnapshot(root, snap, *outDir, *top)
	if err != nil {
		return err
	}
	fmt.Printf("Snapshot written: %s\n", dir)
	fmt.Printf("  - snapshot.json\n")
	fmt.Printf("  - report.md\n")
	fmt.Printf("Summary: asm=%d (0-prod=%d), rocm=%s, hsaco=%d, unmatched_mnemonics=%d, hsa_used=%d/%d, pm4_used=%d/%d, abi=%d/%d(mismatches=%d,skipped=%v), boundary=%d/%d(%.1f%%,%s)\n",
		snap.Unused.TotalMethods,
		snap.Unused.ZeroProdCount,
		snap.ROCmVersion,
		len(snap.ROCm.HSACOs),
		len(snap.ROCm.UnmatchedMnemonics),
		snap.ROCm.HSAUsedCount,
		snap.ROCm.HSATotalCount,
		snap.ROCm.PM4UsedCount,
		snap.ROCm.PM4TotalCount,
		snap.ABI.PassedChecks,
		snap.ABI.TotalChecks,
		len(snap.ABI.Mismatches),
		snap.ABI.Skipped,
		snap.Boundary.TotalDefined,
		snap.Boundary.TotalUsed,
		snap.Boundary.TotalDefPct,
		snap.Boundary.VerifiedStatus,
	)
	if verStatus, verDiffs, _ := envcheck.CheckVerifiedEnv(envcheck.DefaultVerifiedEnvPath(root), snap.Env); verStatus == "STALE" {
		fmt.Printf("ENV ALERT: unverified environment change detected: %s (recommend: go run ./tools/verify gate --env-check)\n",
			envcheck.FormatDiffs(verDiffs))
	}
	return nil
}

func cmdDiff(args []string) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: go run ./tools/rdna4audit diff <base> <target>")
	}
	base, err := loadSnapshot(args[0])
	if err != nil {
		return fmt.Errorf("load base: %w", err)
	}
	target, err := loadSnapshot(args[1])
	if err != nil {
		return fmt.Errorf("load target: %w", err)
	}
	fmt.Print(diffSnapshots(base, target))
	return nil
}
