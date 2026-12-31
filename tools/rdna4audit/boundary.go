package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/sasasin/sinference/internal/envcheck"
)

// BoundaryCategory summarizes definition coverage and current-env verification status
// for one external interface boundary of sinference.
type BoundaryCategory struct {
	Name     string   `json:"name"`
	Used     int      `json:"used"`
	Defined  int      `json:"defined"`
	DefPct   float64  `json:"def_pct"`
	Verified string   `json:"verified"`
	Gaps     []string `json:"gaps,omitempty"`
}

// BoundaryReport aggregates all boundary categories with the current environment fingerprint
// and last verified stamp comparison.
type BoundaryReport struct {
	GeneratedAt    string               `json:"generated_at"`
	Env            envcheck.Fingerprint `json:"env"`
	VerifiedStatus string               `json:"verified_status"` // "MATCH", "STALE", "NO_BASELINE"
	VerifiedAt     string               `json:"verified_at,omitempty"`
	VerifiedMode   string               `json:"verified_mode,omitempty"`
	VerifiedCommit string               `json:"verified_commit,omitempty"`
	VerifiedDiffs  string               `json:"verified_diffs,omitempty"`
	Categories     []BoundaryCategory   `json:"categories"`
	TotalUsed      int                  `json:"total_used"`
	TotalDefined   int                  `json:"total_defined"`
	TotalDefPct    float64              `json:"total_def_pct"`
}

type BoundaryOptions struct {
	ROCmDir   string
	StampPath string
	Env       *envcheck.Fingerprint
}

type verifyRunMeta struct {
	Mode  string `json:"mode"`
	Steps []struct {
		ID     string   `json:"id"`
		Status string   `json:"status"`
		Args   []string `json:"args,omitempty"`
	} `json:"steps"`
}

func (m verifyRunMeta) unitCoversISA() bool {
	for _, s := range m.Steps {
		if s.ID != "unit" || s.Status != "PASS" {
			continue
		}
		for _, a := range s.Args {
			if a == "./..." || a == "./internal/isa" || a == "./internal/isa/..." {
				return true
			}
		}
	}
	return false
}

func calcPct(defined, used int) float64 {
	if used <= 0 {
		return 100.0
	}
	return float64(defined) * 100.0 / float64(used)
}

func loadVerifyMeta(runDir string) (verifyRunMeta, bool) {
	if runDir == "" {
		return verifyRunMeta{}, false
	}
	b, err := os.ReadFile(filepath.Join(runDir, "meta.json"))
	if err != nil {
		return verifyRunMeta{}, false
	}
	var m verifyRunMeta
	if err := json.Unmarshal(b, &m); err != nil {
		return verifyRunMeta{}, false
	}
	return m, true
}

func (m verifyRunMeta) stepPassed(id string) bool {
	for _, s := range m.Steps {
		if s.ID == id && s.Status == "PASS" {
			return true
		}
	}
	return false
}

func scanBoundaryABI(repoRoot, rocmOverride string) (BoundaryCategory, ABICheckReport, error) {
	abiPath := filepath.Join(repoRoot, "internal", "hsa", "hsa_abi.h")
	abiBytes, err := os.ReadFile(abiPath)
	if err != nil {
		return BoundaryCategory{}, ABICheckReport{}, err
	}
	defs, err := parseHSAAbiDefines(string(abiBytes))
	if err != nil {
		return BoundaryCategory{}, ABICheckReport{}, err
	}
	const staticStructChecks = 33 // 7 sizeof + 26 offsetof in check_abi.go

	rep, err := checkABI(repoRoot, rocmOverride)
	if err != nil {
		return BoundaryCategory{}, ABICheckReport{}, err
	}
	cat := BoundaryCategory{Name: "HSA ABI enums/structs"}
	if rep.Skipped {
		cat.Used = len(defs) + staticStructChecks
		cat.Defined = len(defs) + staticStructChecks
		cat.DefPct = calcPct(cat.Defined, cat.Used)
		cat.Verified = "SKIPPED (no ROCm headers)"
		return cat, rep, nil
	}
	// Detect any HSA_* #define lines in hsa_abi.h not matched by parseHSAAbiDefines.
	defSet := make(map[string]bool, len(defs))
	for _, d := range defs {
		defSet[d.Name] = true
	}
	reAnyHSADef := regexp.MustCompile(`(?m)^#define\s+(HSA_[A-Z0-9_]+)\b`)
	var extraGaps []string
	for _, m := range reAnyHSADef.FindAllStringSubmatch(string(abiBytes), -1) {
		if !defSet[m[1]] {
			extraGaps = append(extraGaps, m[1])
		}
	}
	sort.Strings(extraGaps)

	cat.Used = rep.TotalChecks + len(extraGaps)
	cat.Defined = rep.TotalChecks
	cat.DefPct = calcPct(cat.Defined, cat.Used)
	if len(rep.Mismatches) > 0 {
		cat.Verified = fmt.Sprintf("FAIL (%d/%d mismatches)", len(rep.Mismatches), rep.TotalChecks)
		for _, mm := range rep.Mismatches {
			extraGaps = append(extraGaps, "mismatch:"+mm.Name)
		}
	} else {
		cat.Verified = fmt.Sprintf("PASS (%d/%d live)", rep.PassedChecks, rep.TotalChecks)
	}
	cat.Gaps = extraGaps
	return cat, rep, nil
}

func readConcatFiles(paths []string) string {
	var b strings.Builder
	for _, p := range paths {
		if raw, err := os.ReadFile(p); err == nil {
			b.Write(raw)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func globFiles(patterns ...string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, pat := range patterns {
		matches, _ := filepath.Glob(pat)
		sort.Strings(matches)
		for _, m := range matches {
			if !seen[m] {
				seen[m] = true
				out = append(out, m)
			}
		}
	}
	return out
}

func scanBoundaryHSASymbols(repoRoot string) (BoundaryCategory, error) {
	loaderPath := filepath.Join(repoRoot, "internal", "hsa", "hsa_loader.c")
	lb, err := os.ReadFile(loaderPath)
	if err != nil {
		return BoundaryCategory{}, err
	}
	content := string(lb)

	// Required LOAD_SYM(...) symbols fail-fast inside hsa_rt_init().
	reqSet := make(map[string]bool)
	for _, m := range reLoadSym.FindAllStringSubmatch(content, -1) {
		reqSet[m[1]] = true
	}
	// Optional dlsym(g_hsa_dl, "...") symbols are checked against wrapper/symbol references in tests, GPU POST, or init.
	optSet := make(map[string]bool)
	for _, m := range reDlsym.FindAllStringSubmatch(content, -1) {
		if !reqSet[m[1]] {
			optSet[m[1]] = true
		}
	}
	optAliases := map[string][]string{
		"hsa_amd_memory_copy_engine_status": {"sdma_engine_mask", "hsa_amd_memory_copy_engine_status"},
		"hsa_amd_queue_set_priority":        {"SetPriority", "hsa_amd_queue_set_priority"},
		"hsa_amd_queue_cu_set_mask":         {"SetCUMask", "hsa_amd_queue_cu_set_mask"},
		"hsa_amd_agent_set_attribute":       {"SetPersistingL2CacheSize", "hsa_amd_agent_set_attribute"},
		"hsa_amd_ais_file_read":             {"AISFileRead", "hsa_amd_ais_file_read"},
		"hsa_amd_memory_fill":               {"MemoryFill", "hsa_amd_memory_fill"},
		"hsa_amd_memory_async_batch_copy":   {"MemoryAsyncBatchCopyLinear", "hsa_amd_memory_async_batch_copy"},
	}

	probeCorpus := readConcatFiles(globFiles(
		filepath.Join(repoRoot, "internal", "isa", "gpupost.go"),
		filepath.Join(repoRoot, "internal", "hsa", "*_test.go"),
		filepath.Join(repoRoot, "internal", "isa", "*_test.go"),
		filepath.Join(repoRoot, "cmd", "sinference", "*.go"),
	))

	used := len(reqSet) + len(optSet)
	defined := len(reqSet)
	var gaps []string

	var optNames []string
	for name := range optSet {
		optNames = append(optNames, name)
	}
	sort.Strings(optNames)
	for _, name := range optNames {
		if name == "hsa_amd_memory_copy_engine_status" {
			// Exercised unconditionally inside hsa_rt_init().
			defined++
			continue
		}
		terms := optAliases[name]
		if len(terms) == 0 {
			terms = []string{name}
		}
		found := false
		for _, term := range terms {
			if strings.Contains(probeCorpus, term) {
				found = true
				break
			}
		}
		if found {
			defined++
		} else {
			gaps = append(gaps, name)
		}
	}
	return BoundaryCategory{
		Name:    "HSA dlsym symbols",
		Used:    used,
		Defined: defined,
		DefPct:  calcPct(defined, used),
		Gaps:    gaps,
	}, nil
}

func collectPM4Consts(f *ast.File) map[string]bool {
	consts := make(map[string]bool)
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.CONST {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for _, id := range vs.Names {
				if strings.HasPrefix(id.Name, "pkt3") || strings.HasPrefix(id.Name, "shCompute") {
					consts[id.Name] = true
				}
			}
		}
	}
	return consts
}

func collectPM4MethodGraph(f *ast.File, consts map[string]bool) (map[string]map[string]bool, map[string]map[string]bool) {
	methodConsts := make(map[string]map[string]bool)
	methodCalls := make(map[string]map[string]bool)
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Recv == nil || len(fd.Recv.List) == 0 || fd.Body == nil {
			continue
		}
		se, ok := fd.Recv.List[0].Type.(*ast.StarExpr)
		if !ok {
			continue
		}
		id, ok := se.X.(*ast.Ident)
		if !ok || id.Name != "PM4Recorder" {
			continue
		}
		mc := make(map[string]bool)
		calls := make(map[string]bool)
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			if ident, ok := n.(*ast.Ident); ok && consts[ident.Name] {
				mc[ident.Name] = true
			}
			if ce, ok := n.(*ast.CallExpr); ok {
				if sel, ok := ce.Fun.(*ast.SelectorExpr); ok {
					calls[sel.Sel.Name] = true
				}
			}
			return true
		})
		methodConsts[fd.Name.Name] = mc
		methodCalls[fd.Name.Name] = calls
	}
	return methodConsts, methodCalls
}

func collectInvokedMethods(fset *token.FileSet, scanFiles []string) map[string]bool {
	testMethods := make(map[string]bool)
	for _, path := range scanFiles {
		tf, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			continue
		}
		ast.Inspect(tf, func(n ast.Node) bool {
			ce, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if sel, ok := ce.Fun.(*ast.SelectorExpr); ok {
				testMethods[sel.Sel.Name] = true
			}
			return true
		})
	}
	return testMethods
}

var pm4WrapperMap = map[string][]string{
	"RecordDispatch":              {"DispatchDirectArgs"},
	"RecordDispatchIndirect":      {"DispatchIndirectArgs"},
	"RecordBarrierCompute":        {"BarrierCompute"},
	"RecordWriteTimestamp":        {"WriteTimestamp"},
	"RecordCSPartialFlush":        {"CSPartialFlush"},
	"RecordAcquireMem":            {"AcquireMem"},
	"RecordCopyData64":            {"CopyData64"},
	"RecordWriteData32":           {"WriteData32"},
	"RecordWriteData64":           {"WriteData64"},
	"RecordDMADataFill":           {"DMADataFill"},
	"RecordDMADataCopy":           {"DMADataCopy"},
	"RecordWaitRegMem":            {"WaitRegMem"},
	"RecordCondExecBegin":         {"CondExecBegin"},
	"RecordSetSEMask":             {"SetSEMask"},
	"RecordSetResourceLimits":     {"SetResourceLimits"},
	"RecordSetDispatchInterleave": {"SetDispatchInterleave"},
}

func expandPM4Reachable(testMethods map[string]bool, methodConsts, methodCalls map[string]map[string]bool) map[string]bool {
	for wrapper, targets := range pm4WrapperMap {
		if testMethods[wrapper] {
			for _, t := range targets {
				testMethods[t] = true
			}
		}
	}
	reachable := make(map[string]bool)
	var queue []string
	for m := range testMethods {
		if _, ok := methodConsts[m]; ok {
			reachable[m] = true
			queue = append(queue, m)
		}
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for next := range methodCalls[cur] {
			if _, ok := methodConsts[next]; ok && !reachable[next] {
				reachable[next] = true
				queue = append(queue, next)
			}
		}
	}
	covered := make(map[string]bool)
	for m := range reachable {
		for c := range methodConsts[m] {
			covered[c] = true
		}
	}
	return covered
}

func scanBoundaryPM4(repoRoot string) (BoundaryCategory, error) {
	pm4Path := filepath.Join(repoRoot, "internal", "hsa", "pm4.go")
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, pm4Path, nil, 0)
	if err != nil {
		return BoundaryCategory{}, fmt.Errorf("parse %s: %w", pm4Path, err)
	}
	consts := collectPM4Consts(f)
	methodConsts, methodCalls := collectPM4MethodGraph(f, consts)
	scanFiles := globFiles(
		filepath.Join(repoRoot, "internal", "isa", "gpupost.go"),
		filepath.Join(repoRoot, "internal", "hsa", "*_test.go"),
		filepath.Join(repoRoot, "internal", "isa", "*_test.go"),
	)
	testMethods := collectInvokedMethods(fset, scanFiles)
	covered := expandPM4Reachable(testMethods, methodConsts, methodCalls)

	allConsts := make([]string, 0, len(consts))
	for c := range consts {
		allConsts = append(allConsts, c)
	}
	sort.Strings(allConsts)

	var gaps []string
	defined := 0
	for _, c := range allConsts {
		if covered[c] {
			defined++
		} else {
			gaps = append(gaps, c)
		}
	}
	return BoundaryCategory{
		Name:    "PM4 packets / SH regs",
		Used:    len(allConsts),
		Defined: defined,
		DefPct:  calcPct(defined, len(allConsts)),
		Gaps:    gaps,
	}, nil
}

func scanISASpecCallsInFile(fset *token.FileSet, path string, used map[string]bool) error {
	f, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return err
	}
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if pkg, ok := sel.X.(*ast.Ident); ok && pkg.Name == "isa" && strings.HasSuffix(sel.Sel.Name, "Spec") {
			used[sel.Sel.Name] = true
		}
		return true
	})
	return nil
}

func collectUsedISASpecs(repoRoot string, fset *token.FileSet) (map[string]bool, error) {
	used := make(map[string]bool)
	for _, dir := range []string{"internal/engine", "internal/prefill", "internal/vision", "cmd"} {
		base := filepath.Join(repoRoot, dir)
		if _, err := os.Stat(base); err != nil {
			continue
		}
		err := filepath.WalkDir(base, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			return scanISASpecCallsInFile(fset, path, used)
		})
		if err != nil {
			return nil, err
		}
	}
	return used, nil
}

func scanBoundaryKernargs(repoRoot string) (BoundaryCategory, error) {
	fset := token.NewFileSet()
	used, err := collectUsedISASpecs(repoRoot, fset)
	if err != nil {
		return BoundaryCategory{}, err
	}
	tested, err := scanTestedLayoutSpecs(fset, filepath.Join(repoRoot, "internal", "isa", "layout_verify_test.go"))
	if err != nil {
		return BoundaryCategory{}, err
	}
	names := make([]string, 0, len(used))
	for name := range used {
		names = append(names, name)
	}
	sort.Strings(names)
	var gaps []string
	defined := 0
	for _, name := range names {
		if tested[name] {
			defined++
		} else {
			gaps = append(gaps, name)
		}
	}
	return BoundaryCategory{
		Name:    "GPU Kernarg structs",
		Used:    len(names),
		Defined: defined,
		DefPct:  calcPct(defined, len(names)),
		Gaps:    gaps,
	}, nil
}

func scanTestedLayoutSpecs(fset *token.FileSet, layoutPath string) (map[string]bool, error) {
	lf, err := parser.ParseFile(fset, layoutPath, nil, 0)
	if err != nil {
		return nil, err
	}
	tested := make(map[string]bool)
	for _, decl := range lf.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || (fn.Name.Name != "allProdKernelEntries" && fn.Name.Name != "TestPushConstLayoutAllKernels") || fn.Body == nil {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if id, ok := call.Fun.(*ast.Ident); ok && strings.HasSuffix(id.Name, "Spec") {
				tested[id.Name] = true
			}
			return true
		})
	}
	return tested, nil
}

func scanBoundaryOSProbes(repoRoot string) BoundaryCategory {
	corpus := readConcatFiles([]string{
		filepath.Join(repoRoot, "internal", "hsa", "envcheck.go"),
		filepath.Join(repoRoot, "internal", "hsa", "envcheck_test.go"),
		filepath.Join(repoRoot, "internal", "envcheck", "envcheck.go"),
		filepath.Join(repoRoot, "internal", "envcheck", "probes.go"),
		filepath.Join(repoRoot, "internal", "envcheck", "envcheck_test.go"),
		filepath.Join(repoRoot, "internal", "engine", "fastload.go"),
		filepath.Join(repoRoot, "internal", "cpuexec", "topology.go"),
		filepath.Join(repoRoot, "internal", "cpuexec", "topology_test.go"),
	})
	checks := []struct {
		name  string
		terms []string
	}{
		{"drm_rebar_sysfs", []string{"mem_info_vis_vram_total", "REBAR_DEGRADED"}},
		{"drm_rebar_rw_probe", []string{"ProbeReBARAccess", "TestProbeReBARAccessLive"}},
		{"drm_pcie_link", []string{"PCIeLinkSpeed", "PCIE_WIDTH_DEGRADED"}},
		{"drm_fw_versions", []string{"GPUFirmwareVersions", "mec_fw_version"}},
		{"drm_power1_cap", []string{"power1_cap", "PowerCapUW"}},
		{"io_uring_setup", []string{"IO_URING_DEGRADED", "warnIOUringFallback"}},
		{"odirect_mincore", []string{"ProbeODirectNoPageCache", "SYS_MINCORE"}},
		{"madvise_dontneed_rss", []string{"ProbeMadviseEffects", "MADV_DONTNEED"}},
		{"madvise_hugepage", []string{"ProbeMadviseEffects", "MADV_HUGEPAGE"}},
		{"rlimit_memlock", []string{"MEMLOCK_LOW", "Memlock"}},
		{"cpu_topology_sysfs", []string{"thread_siblings_list", "CPU_TOPO_FALLBACK"}},
	}
	defined := 0
	var gaps []string
	for _, c := range checks {
		ok := true
		for _, term := range c.terms {
			if !strings.Contains(corpus, term) {
				ok = false
				break
			}
		}
		if ok {
			defined++
		} else {
			gaps = append(gaps, c.name)
		}
	}
	return BoundaryCategory{
		Name:    "OS / BIOS / sysfs / io",
		Used:    len(checks),
		Defined: defined,
		DefPct:  calcPct(defined, len(checks)),
		Gaps:    gaps,
	}
}

func scanBoundaryGPUPOST(repoRoot string) BoundaryCategory {
	postSrc := readConcatFiles([]string{filepath.Join(repoRoot, "internal", "isa", "gpupost.go")})
	testSrc := readConcatFiles([]string{filepath.Join(repoRoot, "internal", "isa", "gpupost_test.go")})

	reCheck := regexp.MustCompile(`opts\.InjectFailure\s*==\s*"([a-z0-9_]+)"`)
	seen := make(map[string]bool)
	var probes []string
	for _, m := range reCheck.FindAllStringSubmatch(postSrc, -1) {
		if !seen[m[1]] {
			seen[m[1]] = true
			probes = append(probes, m[1])
		}
	}
	sort.Strings(probes)

	defined := 0
	var gaps []string
	for _, p := range probes {
		if strings.Contains(testSrc, `"`+p+`"`) {
			defined++
		} else {
			gaps = append(gaps, p)
		}
	}
	return BoundaryCategory{
		Name:    "GPU Cache/Clock/Canary/Reclaim",
		Used:    len(probes),
		Defined: defined,
		DefPct:  calcPct(defined, len(probes)),
		Gaps:    gaps,
	}
}

func scanBoundaryQualityPerf(repoRoot string) BoundaryCategory {
	checks := []struct {
		name  string
		files []string
		terms []string
	}{
		{
			name:  "cpu_0ulp_golden",
			files: []string{filepath.Join(repoRoot, "internal", "cpuexec", "golden_test.go")},
			terms: []string{"TestCPUKernelsGolden0ULP"},
		},
		{
			name:  "oracle_kl_gate",
			files: []string{filepath.Join(repoRoot, "tools", "verify", "suites.go")},
			terms: []string{"gate-phase7", "gate-issue39"},
		},
		{
			name: "passive_telemetry",
			files: []string{
				filepath.Join(repoRoot, "internal", "server", "telemetry.go"),
				filepath.Join(repoRoot, "internal", "server", "telemetry_test.go"),
			},
			terms: []string{"PassiveTelemetry", "vram_monotonic_growth"},
		},
		{
			name: "clean_bench_diff",
			files: []string{
				filepath.Join(repoRoot, "tools", "verify", "report.go"),
				filepath.Join(repoRoot, "tools", "verify", "report_test.go"),
			},
			terms: []string{"SINFERENCE_GPUPROF", "RenderDiff"},
		},
	}
	defined := 0
	var gaps []string
	for _, c := range checks {
		corpus := readConcatFiles(c.files)
		ok := true
		for _, term := range c.terms {
			if !strings.Contains(corpus, term) {
				ok = false
				break
			}
		}
		if ok {
			defined++
		} else {
			gaps = append(gaps, c.name)
		}
	}
	return BoundaryCategory{
		Name:    "CPU 0-ULP / Oracle / Telemetry",
		Used:    len(checks),
		Defined: defined,
		DefPct:  calcPct(defined, len(checks)),
		Gaps:    gaps,
	}
}

func applyEnvVerification(rep *BoundaryReport, abiRep ABICheckReport, meta verifyRunMeta, hasMeta bool) {
	for i := range rep.Categories {
		cat := &rep.Categories[i]
		cat.Verified = verifyCategoryStatus(cat.Name, cat.Verified, rep, abiRep, meta, hasMeta)
	}
}

func verifyCategoryStatus(name, current string, rep *BoundaryReport, abiRep ABICheckReport, meta verifyRunMeta, hasMeta bool) string {
	status := rep.VerifiedStatus
	if name == "HSA ABI enums/structs" {
		if !abiRep.Skipped {
			return current
		}
		if status == "STALE" {
			return "STALE (" + rep.VerifiedDiffs + ")"
		}
		if status == "MATCH" && hasMeta && meta.stepPassed("abi-check") {
			return "PASS (abi-check via " + meta.Mode + ")"
		}
		if status == "NO_BASELINE" {
			return "SKIPPED (no ROCm headers)"
		}
		return current
	}
	if status == "STALE" {
		return "STALE (" + rep.VerifiedDiffs + ")"
	}
	if status == "NO_BASELINE" {
		if name == "GPU Kernarg structs" {
			return "UNVERIFIED (run gate --fast)"
		}
		return "UNVERIFIED (run gate --env-check)"
	}
	if status != "MATCH" {
		return current
	}
	return verifyMatchedCategory(name, rep.VerifiedMode, meta, hasMeta)
}

func verifyMatchedCategory(name, verifiedMode string, meta verifyRunMeta, hasMeta bool) string {
	switch name {
	case "HSA dlsym symbols":
		if hasMeta && (meta.stepPassed("doctor") || meta.stepPassed("gate-phase7")) {
			return "PASS (" + meta.Mode + ")"
		}
		return "PASS (stamp " + verifiedMode + ")"
	case "PM4 packets / SH regs":
		return verifyPM4Matched(verifiedMode, meta, hasMeta)
	case "GPU Kernarg structs":
		return verifyKernargMatched(verifiedMode, meta, hasMeta)
	case "OS / BIOS / sysfs / io", "GPU Cache/Clock/Canary/Reclaim":
		if hasMeta && meta.stepPassed("doctor") {
			return "PASS (doctor via " + meta.Mode + ")"
		}
		return "UNVERIFIED (run gate --env-check)"
	case "CPU 0-ULP / Oracle / Telemetry":
		return verifyQualityMatched(verifiedMode, meta, hasMeta)
	default:
		return ""
	}
}

func verifyPM4Matched(verifiedMode string, meta verifyRunMeta, hasMeta bool) string {
	if hasMeta && meta.stepPassed("doctor") {
		return "PASS (doctor via " + meta.Mode + ")"
	}
	if hasMeta && meta.stepPassed("isa") {
		return "PASS (isa via " + meta.Mode + ")"
	}
	return "PASS (stamp " + verifiedMode + ")"
}

func verifyKernargMatched(verifiedMode string, meta verifyRunMeta, hasMeta bool) string {
	if hasMeta && meta.stepPassed("isa") {
		return "PASS (isa via " + meta.Mode + ")"
	}
	if hasMeta && meta.unitCoversISA() {
		return "PASS (unit/layout via " + meta.Mode + ")"
	}
	if hasMeta && meta.stepPassed("unit") {
		return "STATIC (run gate --fast for isa)"
	}
	return "PASS (stamp " + verifiedMode + ")"
}

func verifyQualityMatched(verifiedMode string, meta verifyRunMeta, hasMeta bool) string {
	if !hasMeta {
		return "PASS (stamp " + verifiedMode + ")"
	}
	var passed []string
	for _, id := range []string{"unit", "gate-phase7", "gate-issue39"} {
		if meta.stepPassed(id) {
			passed = append(passed, id)
		}
	}
	if len(passed) > 0 {
		return fmt.Sprintf("PASS (%s via %s)", strings.Join(passed, "+"), meta.Mode)
	}
	return "UNVERIFIED (run gate --env-check)"
}

// scanBoundary computes definition coverage across sinference's 7 external boundary categories
// and cross-checks current environment verification status against verifylogs/last_verified_env.json.
func scanBoundary(repoRoot string, opts BoundaryOptions) (BoundaryReport, error) {
	var fp envcheck.Fingerprint
	if opts.Env != nil {
		fp = *opts.Env
	} else {
		fp = envcheck.CollectFingerprint("", "", "")
	}
	stampPath := opts.StampPath
	if stampPath == "" {
		stampPath = envcheck.DefaultVerifiedEnvPath(repoRoot)
	}
	verStatus, verDiffs, stamp := envcheck.CheckVerifiedEnv(stampPath, fp)
	meta, hasMeta := loadVerifyMeta(stamp.RunDir)

	abiCat, abiRep, err := scanBoundaryABI(repoRoot, opts.ROCmDir)
	if err != nil {
		return BoundaryReport{}, err
	}
	hsaCat, err := scanBoundaryHSASymbols(repoRoot)
	if err != nil {
		return BoundaryReport{}, err
	}
	pm4Cat, err := scanBoundaryPM4(repoRoot)
	if err != nil {
		return BoundaryReport{}, err
	}
	kernargCat, err := scanBoundaryKernargs(repoRoot)
	if err != nil {
		return BoundaryReport{}, err
	}
	osCat := scanBoundaryOSProbes(repoRoot)
	postCat := scanBoundaryGPUPOST(repoRoot)
	qualCat := scanBoundaryQualityPerf(repoRoot)

	cats := []BoundaryCategory{abiCat, hsaCat, pm4Cat, kernargCat, osCat, postCat, qualCat}
	var totalUsed, totalDef int
	for _, c := range cats {
		totalUsed += c.Used
		totalDef += c.Defined
	}

	rep := BoundaryReport{
		GeneratedAt:    time.Now().Format(time.RFC3339),
		Env:            fp,
		VerifiedStatus: verStatus,
		VerifiedAt:     stamp.VerifiedAt,
		VerifiedMode:   stamp.Mode,
		VerifiedCommit: stamp.GitCommit,
		VerifiedDiffs:  envcheck.FormatDiffs(verDiffs),
		Categories:     cats,
		TotalUsed:      totalUsed,
		TotalDefined:   totalDef,
		TotalDefPct:    calcPct(totalDef, totalUsed),
	}
	applyEnvVerification(&rep, abiRep, meta, hasMeta)
	return rep, nil
}

func formatGapsCompact(gaps []string, maxShow int) string {
	if len(gaps) == 0 {
		return "-"
	}
	if maxShow <= 0 || len(gaps) <= maxShow {
		return strings.Join(gaps, ", ")
	}
	return fmt.Sprintf("%s (+%d)", strings.Join(gaps[:maxShow], ", "), len(gaps)-maxShow)
}

func renderBoundaryTable(r BoundaryReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Boundary Coverage Report (env=%s", r.VerifiedStatus)
	if r.VerifiedMode != "" {
		fmt.Fprintf(&b, ", last=%s@%s", r.VerifiedMode, r.VerifiedCommit)
	}
	if r.VerifiedStatus == "STALE" && r.VerifiedDiffs != "" && r.VerifiedDiffs != "none" {
		fmt.Fprintf(&b, ", diffs=%s", r.VerifiedDiffs)
	}
	fmt.Fprintln(&b, ")")
	fmt.Fprintf(&b, "%-32s %6s %7s %7s  %-42s %s\n", "Category", "Used", "Defined", "Def%", "Verified (this env)", "Gaps")
	fmt.Fprintln(&b, strings.Repeat("-", 122))
	for _, c := range r.Categories {
		fmt.Fprintf(&b, "%-32s %6d %7d %6.1f%%  %-42s %s\n",
			c.Name, c.Used, c.Defined, c.DefPct, c.Verified, formatGapsCompact(c.Gaps, 4))
	}
	fmt.Fprintln(&b, strings.Repeat("-", 122))
	fmt.Fprintf(&b, "%-32s %6d %7d %6.1f%%  %-42s\n",
		"TOTAL", r.TotalUsed, r.TotalDefined, r.TotalDefPct, r.VerifiedStatus)
	return b.String()
}

func renderBoundaryMD(r BoundaryReport) string {
	var b strings.Builder
	fmt.Fprintln(&b, "## 外界接点カバレッジ (`boundary`)")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- 現環境検証状態: `%s`", r.VerifiedStatus)
	if r.VerifiedMode != "" {
		fmt.Fprintf(&b, "（直近: `%s` @ `%s`, `%s`）", r.VerifiedMode, r.VerifiedCommit, r.VerifiedAt)
	}
	if r.VerifiedStatus == "STALE" && r.VerifiedDiffs != "" && r.VerifiedDiffs != "none" {
		fmt.Fprintf(&b, " / 差分: `%s`", r.VerifiedDiffs)
	}
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- 合計定義カバレッジ: `%d / %d` (`%.1f%%`)\n\n", r.TotalDefined, r.TotalUsed, r.TotalDefPct)
	fmt.Fprintln(&b, "| カテゴリ | Used | Defined | Def% | Verified (this env) | Gaps |")
	fmt.Fprintln(&b, "|---|---:|---:|---:|---|---|")
	for _, c := range r.Categories {
		fmt.Fprintf(&b, "| %s | %d | %d | %.1f%% | `%s` | %s |\n",
			c.Name, c.Used, c.Defined, c.DefPct, c.Verified, formatGapsCompact(c.Gaps, 5))
	}
	fmt.Fprintln(&b)
	return b.String()
}
