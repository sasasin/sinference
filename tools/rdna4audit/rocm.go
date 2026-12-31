package main

import (
	"bufio"
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// ROCmOptions controls ROCm / nvd.h scanning.
type ROCmOptions struct {
	ROCmDir  string
	NVDPath  string
	AllHSACO bool
}

// MnemonicCount records an instruction mnemonic and its frequency.
type MnemonicCount struct {
	Mnemonic string `json:"mnemonic"`
	Count    int    `json:"count"`
}

// PM4Packet records a PACKET3_* constant from nvd.h.
type PM4Packet struct {
	Name   string `json:"name"`
	Opcode string `json:"opcode"`
}

// HSARuntimeAudit records static disassembly status for libhsa-runtime64.so.1 double-munmap.
type HSARuntimeAudit struct {
	LibraryPath             string `json:"library_path,omitempty"`
	Status                  string `json:"status"` // "affected" | "fixed" | "unknown" | "skipped"
	FmmReleaseCallsMunmap   bool   `json:"fmm_release_calls_munmap"`
	FmmReleaseCallsIndirect bool   `json:"fmm_release_calls_indirect"`
	MmapApertureCallsMbind  bool   `json:"mmap_aperture_calls_mbind"`
	MmapApertureCallsMunmap bool   `json:"mmap_aperture_calls_munmap"`
	Detail                  string `json:"detail,omitempty"`
}

// ROCmDiffReport holds the 3-layer outer join against local ROCm & amdgpu headers.
type ROCmDiffReport struct {
	ROCmDir            string           `json:"rocm_dir"`
	ROCmVersion        string           `json:"rocm_version"`
	NVDPath            string           `json:"nvd_path,omitempty"`
	HSACOs             []string         `json:"hsacos"`
	TotalInsts         int              `json:"total_insts"`
	UniqueMnemonics    int              `json:"unique_mnemonics"`
	ImplementedCount   int              `json:"implemented_count"`
	UnmatchedMnemonics []MnemonicCount  `json:"unmatched_mnemonics"`
	AllMnemonics       []MnemonicCount  `json:"all_mnemonics,omitempty"`
	HSATotalCount      int              `json:"hsa_total_count"`
	HSAUsedCount       int              `json:"hsa_used_count"`
	HSAUsedSymbols     []string         `json:"hsa_used_symbols"`
	HSAUnusedSymbols   []string         `json:"hsa_unused_symbols"`
	PM4TotalCount      int              `json:"pm4_total_count"`
	PM4UsedCount       int              `json:"pm4_used_count"`
	PM4UsedPackets     []PM4Packet      `json:"pm4_used_packets"`
	PM4UnusedPackets   []PM4Packet      `json:"pm4_unused_packets"`
	HSARuntime         *HSARuntimeAudit `json:"hsa_runtime,omitempty"`
}

func detectROCmDir(override string) (string, error) {
	if override != "" {
		if fi, err := os.Stat(override); err != nil || !fi.IsDir() {
			return "", fmt.Errorf("invalid --rocm directory: %s", override)
		}
		return override, nil
	}
	candidates := []string{"/opt/rocm"}
	if matches, _ := filepath.Glob("/opt/rocm/core-*"); len(matches) > 0 {
		sort.Strings(matches)
		candidates = append(candidates, matches[len(matches)-1])
	}
	for _, c := range candidates {
		if _, err := os.Stat(filepath.Join(c, "lib", "llvm", "bin", "llvm-objdump")); err == nil {
			return c, nil
		}
	}
	return "", fmt.Errorf("ROCm installation not found under /opt/rocm (pass --rocm)")
}

func detectROCmVersion(rocmDir string) string {
	for _, rel := range []string{".info/version", "core-10/.info/version"} {
		b, err := os.ReadFile(filepath.Join(rocmDir, rel))
		if err == nil {
			if v := strings.TrimSpace(string(b)); v != "" {
				return v
			}
		}
	}
	matches, _ := filepath.Glob(filepath.Join(rocmDir, "core-*", ".info", "version"))
	sort.Strings(matches)
	if len(matches) > 0 {
		if b, err := os.ReadFile(matches[len(matches)-1]); err == nil {
			if v := strings.TrimSpace(string(b)); v != "" {
				return v
			}
		}
	}
	return "unknown"
}

func detectNVDHeader(override string) string {
	if override != "" {
		if _, err := os.Stat(override); err == nil {
			return override
		}
		return ""
	}
	matches, _ := filepath.Glob("/usr/src/amdgpu-*/amd/amdgpu/nvd.h")
	sort.Strings(matches)
	if len(matches) > 0 {
		return matches[len(matches)-1]
	}
	return ""
}

func findGFX1201HSACOs(rocmDir string, allHSACO bool) []string {
	var files []string
	seen := make(map[string]bool)
	add := func(glob string) {
		matches, _ := filepath.Glob(glob)
		sort.Strings(matches)
		for _, m := range matches {
			if !seen[m] {
				seen[m] = true
				files = append(files, m)
			}
		}
	}
	add(filepath.Join(rocmDir, "lib", "hipblaslt", "library", "gfx1201", "*.hsaco"))
	add(filepath.Join(rocmDir, "lib", "rocblas", "library", "Kernels.so-000-gfx1201.hsaco"))
	if allHSACO {
		add(filepath.Join(rocmDir, "lib", "rocblas", "library", "*gfx1201*.hsaco"))
	}
	return files
}

var (
	reObjdumpInst   = regexp.MustCompile(`^\s*([a-z][a-z0-9_]+)(?:\s+.*)?//\s+[0-9A-Fa-f]{8,}:`)
	reDisasmFuncHdr = regexp.MustCompile(`^[0-9A-Fa-f]+\s+<([^>]+)>:$`)
	reIndirectCall  = regexp.MustCompile(`\bcallq?\s+\*`)
	reDisasmLit     = regexp.MustCompile(`"([a-z][a-z0-9_]+)\s`)
	reHSAApi        = regexp.MustCompile(`\bHSA_API\s+(hsa_[a-z0-9_]+)\s*\(`)
	reHSAApiLine    = regexp.MustCompile(`^hsa_status_t\s+HSA_API\s+(hsa_[a-z0-9_]+)\s*\(`)
	reLoadSym       = regexp.MustCompile(`LOAD_SYM\((hsa_[a-z0-9_]+)\)`)
	reDlsym         = regexp.MustCompile(`dlsym\([^,]+,\s*"(hsa_[a-z0-9_]+)"\)`)
	rePacket3Def    = regexp.MustCompile(`^#define\s+(PACKET3_[A-Z0-9_]+)\s+(0x[0-9A-Fa-f]+)`)
	rePkt3Const     = regexp.MustCompile(`\b(pkt3[A-Z][A-Za-z0-9_]*)\s+uint32\s*=\s*(0x[0-9A-Fa-f]+)`)
)

func normalizeMnemonic(m string) string {
	m = strings.ToLower(strings.TrimSpace(m))
	for _, suf := range []string{"_e32", "_e64", "_dpp", "_sdwa", "_vop3"} {
		if before, ok := strings.CutSuffix(m, suf); ok {
			m = before
			break
		}
	}
	return m
}

var (
	reCamelBoundary = regexp.MustCompile(`([a-z0-9])([A-Z])`)
	reAcronymSplit  = regexp.MustCompile(`([A-Z]+)([A-Z][a-z])`)
	reNumUnitSplit  = regexp.MustCompile(`([a-z])([A-Z][0-9])`)
)

func methodNameToMnemonic(name string) string {
	// Strip common Go helper suffixes.
	for _, suf := range []string{"Lit", "Ex", "Immed", "Imm", "Reg", "Mod", "NC"} {
		if strings.HasSuffix(name, suf) && len(name) > len(suf)+2 {
			name = strings.TrimSuffix(name, suf)
		}
	}
	// Handle 2-letter / 1-letter ISA prefixes before camel splitting.
	s := reAcronymSplit.ReplaceAllString(name, "${1}_${2}")
	s = reCamelBoundary.ReplaceAllString(s, "${1}_${2}")
	s = reNumUnitSplit.ReplaceAllString(s, "${1}_${2}")
	s = strings.ToLower(s)
	// Handle Go naming variants vs LLVM gfx1201 mnemonics.
	repls := []struct{ old, new string }{
		{"_cnt", "cnt"},
		{"load2_addr", "load_2addr"},
		{"store2_addr", "store_2addr"},
		{"_2_addr", "_2addr"},
		{"_cbranch", "_cbranch"},
		{"s_cbranch", "s_cbranch"},
		{"v_lshlrev", "v_lshlrev"},
		{"v_lshrrev", "v_lshrrev"},
		{"v_ashrrev", "v_ashrrev"},
		{"v_readfirstlane", "v_readfirstlane"},
		{"v_readlane", "v_readlane"},
		{"s_wait_kmcnt", "s_wait_kmcnt"},
		{"s_wait_dscnt", "s_wait_dscnt"},
		{"s_wait_loadcnt", "s_wait_loadcnt"},
		{"s_wait_storecnt", "s_wait_storecnt"},
		{"s_c_branch", "s_cbranch"},
		{"s_c_select", "s_cselect"},
		{"s_c_cmp", "s_cmp"},
		{"_d_p_p", "_dpp"},
		{"_s_cc", "_scc"},
		{"_v_cc", "_vcc"},
		{"_n_z", "nz"},
		{"_exec_z", "_execz"},
		{"_exec_nz", "_execnz"},
		{"_s_cc0", "_scc0"},
		{"_s_cc1", "_scc1"},
		{"_v_ccz", "_vccz"},
		{"_v_ccnz", "_vccnz"},
		{"ds_store_2addr", "ds_store_2addr"},
		{"ds_load_2addr", "ds_load_2addr"},
		{"_stride_64", "_stride64"},
	}
	for _, r := range repls {
		s = strings.ReplaceAll(s, r.old, r.new)
	}
	// Strip trailing "_16" / "_32" confusion? No, keep exact bitwidths.
	// Normalize common LLVM names where Go drops or adds underscores.
	for _, p := range [][2]string{
		{"s_end_pgm", "s_endpgm"},
		{"s_send_msg", "s_sendmsg"},
		{"v_cnd_mask", "v_cndmask"},
		{"v_perm_b32", "v_perm_b32"},
		{"v_sub_rev_", "v_subrev_"},
		{"v_lshl_rev_", "v_lshlrev_"},
		{"v_lshr_rev_", "v_lshrrev_"},
		{"v_ashr_rev_", "v_ashrrev_"},
		{"sc_branch_", "s_cbranch_"},
		{"sc_select_", "s_cselect_"},
		{"s_cbranch_scc_1", "s_cbranch_scc1"},
		{"s_cbranch_scc_0", "s_cbranch_scc0"},
		{"s_cbranch_exec_z", "s_cbranch_execz"},
		{"s_cbranch_exec_nz", "s_cbranch_execnz"},
		{"s_cbranch_vcc_z", "s_cbranch_vccz"},
		{"s_cbranch_vcc_nz", "s_cbranch_vccnz"},
		{"v_pk_fma_f16", "v_pk_fma_f16"},
		{"v_fma_mix_f32_lo16", "v_fma_mixlo_f16"},
		{"v_fma_mix_f32_hi16", "v_fma_mixhi_f16"},
	} {
		s = strings.ReplaceAll(s, p[0], p[1])
	}
	return normalizeMnemonic(s)
}

func collectImplementedMnemonics(repoRoot string) (map[string]bool, error) {
	impl := make(map[string]bool)
	asmPath := filepath.Join(repoRoot, "internal", "rdna4")
	methods, err := extractAsmMethods(asmPath)
	if err != nil {
		return nil, err
	}
	for _, m := range methods {
		impl[methodNameToMnemonic(m)] = true
	}
	// Also inspect string expectations in asm_test.go and vopd_test.go (ground-truth llvm-objdump names).
	for _, rel := range []string{"internal/rdna4/asm_test.go", "internal/rdna4/vopd_test.go"} {
		path := filepath.Join(repoRoot, rel)
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			continue
		}
		ast.Inspect(f, func(n ast.Node) bool {
			bl, ok := n.(*ast.BasicLit)
			if !ok || bl.Kind != token.STRING {
				return true
			}
			val, err := strconv.Unquote(bl.Value)
			if err != nil {
				return true
			}
			if m := reDisasmLit.FindStringSubmatch("\"" + val + " "); m != nil {
				impl[normalizeMnemonic(m[1])] = true
			}
			return true
		})
	}
	return impl, nil
}

func parseObjdumpLine(line string) (string, bool) {
	m := reObjdumpInst.FindStringSubmatch(line)
	if m == nil {
		return "", false
	}
	return normalizeMnemonic(m[1]), true
}

func isELFFile(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	var magic [4]byte
	if _, err := f.Read(magic[:]); err != nil {
		return false
	}
	return magic == [4]byte{0x7F, 'E', 'L', 'F'}
}

func scanHSACOsWithObjdump(llvmObjdump string, hsacos []string) (scanned []string, counts map[string]int, total int, err error) {
	counts = make(map[string]int)
	for _, path := range hsacos {
		if !isELFFile(path) {
			continue
		}
		cmd := exec.CommandContext(context.Background(), llvmObjdump, "-d", "--mcpu=gfx1201", path)
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			return nil, nil, 0, err
		}
		if err := cmd.Start(); err != nil {
			return nil, nil, 0, fmt.Errorf("start llvm-objdump %s: %w", path, err)
		}
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
		for sc.Scan() {
			mn, ok := parseObjdumpLine(sc.Text())
			if !ok {
				continue
			}
			counts[mn]++
			total++
		}
		if err := sc.Err(); err != nil {
			_ = cmd.Wait()
			return nil, nil, 0, fmt.Errorf("scan objdump %s: %w", path, err)
		}
		if err := cmd.Wait(); err != nil {
			return nil, nil, 0, fmt.Errorf("llvm-objdump %s: %w", path, err)
		}
		scanned = append(scanned, path)
	}
	return scanned, counts, total, nil
}

func parseHSASymbolsFromHeader(content string) []string {
	seen := make(map[string]bool)
	var out []string
	sc := bufio.NewScanner(strings.NewReader(content))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		var name string
		if m := reHSAApiLine.FindStringSubmatch(line); m != nil {
			name = m[1]
		} else if m := reHSAApi.FindStringSubmatch(line); m != nil {
			name = m[1]
		}
		if name != "" && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	sort.Strings(out)
	return out
}

func parseLoadedHSASymbols(content string) map[string]bool {
	used := make(map[string]bool)
	for _, m := range reLoadSym.FindAllStringSubmatch(content, -1) {
		used[m[1]] = true
	}
	for _, m := range reDlsym.FindAllStringSubmatch(content, -1) {
		used[m[1]] = true
	}
	return used
}

func scanHSAAPI(rocmDir, loaderPath string) (used, unused []string, err error) {
	headers, _ := filepath.Glob(filepath.Join(rocmDir, "include", "hsa", "*.h"))
	sort.Strings(headers)
	allSet := make(map[string]bool)
	for _, h := range headers {
		b, err := os.ReadFile(h)
		if err != nil {
			return nil, nil, err
		}
		for _, sym := range parseHSASymbolsFromHeader(string(b)) {
			allSet[sym] = true
		}
	}
	lb, err := os.ReadFile(loaderPath)
	if err != nil {
		return nil, nil, err
	}
	loaded := parseLoadedHSASymbols(string(lb))
	for sym := range loaded {
		allSet[sym] = true
	}
	for sym := range allSet {
		if loaded[sym] {
			used = append(used, sym)
		} else {
			unused = append(unused, sym)
		}
	}
	sort.Strings(used)
	sort.Strings(unused)
	return used, unused, nil
}

func parseNVDPackets(content string) []PM4Packet {
	seen := make(map[string]bool)
	var out []PM4Packet
	sc := bufio.NewScanner(strings.NewReader(content))
	for sc.Scan() {
		m := rePacket3Def.FindStringSubmatch(strings.TrimSpace(sc.Text()))
		if m == nil {
			continue
		}
		op := strings.ToLower(m[2])
		if seen[m[1]] {
			continue
		}
		seen[m[1]] = true
		out = append(out, PM4Packet{Name: m[1], Opcode: op})
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Opcode < out[j].Opcode || (out[i].Opcode == out[j].Opcode && out[i].Name < out[j].Name)
	})
	return out
}

func parseUsedPM4Opcodes(content string) map[string]bool {
	used := make(map[string]bool)
	for _, m := range rePkt3Const.FindAllStringSubmatch(content, -1) {
		val, err := strconv.ParseUint(m[2], 0, 32)
		if err == nil {
			used[fmt.Sprintf("0x%x", val)] = true
		}
	}
	return used
}

func scanPM4(nvdPath, pm4Path string) (used, unused []PM4Packet, err error) {
	if nvdPath == "" {
		return nil, nil, nil
	}
	nb, err := os.ReadFile(nvdPath)
	if err != nil {
		return nil, nil, err
	}
	pb, err := os.ReadFile(pm4Path)
	if err != nil {
		return nil, nil, err
	}
	usedOps := parseUsedPM4Opcodes(string(pb))
	for _, pkt := range parseNVDPackets(string(nb)) {
		val, err := strconv.ParseUint(pkt.Opcode, 0, 32)
		norm := pkt.Opcode
		if err == nil {
			norm = fmt.Sprintf("0x%x", val)
		}
		if usedOps[norm] {
			used = append(used, pkt)
		} else {
			unused = append(unused, pkt)
		}
	}
	return used, unused, nil
}

func scanROCmDiff(repoRoot string, opts ROCmOptions) (ROCmDiffReport, error) {
	rocmDir, err := detectROCmDir(opts.ROCmDir)
	if err != nil {
		return ROCmDiffReport{}, err
	}
	llvmObjdump := filepath.Join(rocmDir, "lib", "llvm", "bin", "llvm-objdump")
	hsacos := findGFX1201HSACOs(rocmDir, opts.AllHSACO)
	if len(hsacos) == 0 {
		return ROCmDiffReport{}, fmt.Errorf("no gfx1201 .hsaco files found under %s", rocmDir)
	}
	impl, err := collectImplementedMnemonics(repoRoot)
	if err != nil {
		return ROCmDiffReport{}, err
	}
	scannedHSACOs, counts, total, err := scanHSACOsWithObjdump(llvmObjdump, hsacos)
	if err != nil {
		return ROCmDiffReport{}, err
	}
	hsacos = scannedHSACOs

	var all, unmatched []MnemonicCount
	for mn, c := range counts {
		mc := MnemonicCount{Mnemonic: mn, Count: c}
		all = append(all, mc)
		if !impl[mn] {
			unmatched = append(unmatched, mc)
		}
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].Count != all[j].Count {
			return all[i].Count > all[j].Count
		}
		return all[i].Mnemonic < all[j].Mnemonic
	})
	sort.Slice(unmatched, func(i, j int) bool {
		if unmatched[i].Count != unmatched[j].Count {
			return unmatched[i].Count > unmatched[j].Count
		}
		return unmatched[i].Mnemonic < unmatched[j].Mnemonic
	})

	hsaUsed, hsaUnused, err := scanHSAAPI(rocmDir, filepath.Join(repoRoot, "internal", "hsa", "hsa_loader.c"))
	if err != nil {
		return ROCmDiffReport{}, err
	}
	nvdPath := detectNVDHeader(opts.NVDPath)
	pm4Used, pm4Unused, err := scanPM4(nvdPath, filepath.Join(repoRoot, "internal", "hsa", "pm4.go"))
	if err != nil {
		return ROCmDiffReport{}, err
	}

	hsaRuntime := auditHSARuntimeDoubleMunmap(llvmObjdump, rocmDir)

	return ROCmDiffReport{
		ROCmDir:            rocmDir,
		ROCmVersion:        detectROCmVersion(rocmDir),
		NVDPath:            nvdPath,
		HSACOs:             hsacos,
		TotalInsts:         total,
		UniqueMnemonics:    len(counts),
		ImplementedCount:   len(impl),
		UnmatchedMnemonics: unmatched,
		AllMnemonics:       all,
		HSATotalCount:      len(hsaUsed) + len(hsaUnused),
		HSAUsedCount:       len(hsaUsed),
		HSAUsedSymbols:     hsaUsed,
		HSAUnusedSymbols:   hsaUnused,
		PM4TotalCount:      len(pm4Used) + len(pm4Unused),
		PM4UsedCount:       len(pm4Used),
		PM4UsedPackets:     pm4Used,
		PM4UnusedPackets:   pm4Unused,
		HSARuntime:         hsaRuntime,
	}, nil
}

func detectHSARuntimeLib(rocmDir string) string {
	candidates := []string{filepath.Join(rocmDir, "lib", "libhsa-runtime64.so.1")}
	if matches, _ := filepath.Glob(filepath.Join(rocmDir, "core-*", "lib", "libhsa-runtime64.so.1")); len(matches) > 0 {
		sort.Strings(matches)
		candidates = append(candidates, matches[len(matches)-1])
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			if resolved, err := filepath.EvalSymlinks(c); err == nil {
				return resolved
			}
			return c
		}
	}
	return ""
}

func parseHSARuntimeDisasm(disasm string) HSARuntimeAudit {
	var a HSARuntimeAudit
	var section string
	foundFmm, foundAperture := false, false
	sc := bufio.NewScanner(strings.NewReader(disasm))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if m := reDisasmFuncHdr.FindStringSubmatch(line); m != nil {
			section = m[1]
			foundFmm = foundFmm || section == "__fmm_release_locked"
			foundAperture = foundAperture || section == "mmap_aperture_release"
			continue
		}
		recordHSARuntimeInsn(&a, section, line)
	}
	a.Status, a.Detail = classifyHSARuntimeAudit(a, foundFmm, foundAperture)
	return a
}

func recordHSARuntimeInsn(a *HSARuntimeAudit, section, line string) {
	switch section {
	case "__fmm_release_locked":
		if strings.Contains(line, "<munmap@plt>") {
			a.FmmReleaseCallsMunmap = true
		}
		if reIndirectCall.MatchString(line) {
			a.FmmReleaseCallsIndirect = true
		}
	case "mmap_aperture_release":
		if strings.Contains(line, "<mbind@plt>") {
			a.MmapApertureCallsMbind = true
		}
		if strings.Contains(line, "<munmap@plt>") {
			a.MmapApertureCallsMunmap = true
		}
	}
}

func classifyHSARuntimeAudit(a HSARuntimeAudit, foundFmm, foundAperture bool) (string, string) {
	if !foundFmm || !foundAperture {
		return "unknown", fmt.Sprintf("symbols missing (fmm=%v, mmap_aperture_release=%v)", foundFmm, foundAperture)
	}
	if a.FmmReleaseCallsMunmap && a.FmmReleaseCallsIndirect && a.MmapApertureCallsMunmap {
		return "affected", "__fmm_release_locked calls munmap before aperture->release (mmap_aperture_release calls munmap)"
	}
	return "fixed", fmt.Sprintf("fmm_munmap=%v fmm_indir=%v aperture_mbind=%v aperture_munmap=%v",
		a.FmmReleaseCallsMunmap, a.FmmReleaseCallsIndirect, a.MmapApertureCallsMbind, a.MmapApertureCallsMunmap)
}

func auditHSARuntimeDoubleMunmap(llvmObjdump, rocmDir string) *HSARuntimeAudit {
	libPath := detectHSARuntimeLib(rocmDir)
	if libPath == "" {
		return &HSARuntimeAudit{Status: "skipped", Detail: "libhsa-runtime64.so.1 not found"}
	}
	if _, err := os.Stat(llvmObjdump); err != nil {
		return &HSARuntimeAudit{LibraryPath: libPath, Status: "skipped", Detail: "llvm-objdump not found"}
	}
	cmd := exec.CommandContext(context.Background(), llvmObjdump, "-d",
		"--disassemble-symbols=__fmm_release_locked,mmap_aperture_release", libPath)
	out, err := cmd.Output()
	if err != nil {
		return &HSARuntimeAudit{LibraryPath: libPath, Status: "unknown", Detail: err.Error()}
	}
	res := parseHSARuntimeDisasm(string(out))
	res.LibraryPath = libPath
	return &res
}
