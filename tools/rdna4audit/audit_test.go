package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/envcheck"
)

func TestScanUnusedRealRepo(t *testing.T) {
	root, err := findRepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	rep, err := scanUnused(root)
	if err != nil {
		t.Fatal(err)
	}
	if rep.TotalMethods < 200 {
		t.Fatalf("expected >= 200 exported *Asm methods, got %d", rep.TotalMethods)
	}
	if len(rep.Methods) != rep.TotalMethods {
		t.Fatalf("len(Methods)=%d != TotalMethods=%d", len(rep.Methods), rep.TotalMethods)
	}
	for _, m := range rep.Methods {
		if m.Name == "Finalize" || m.Name == "Label" || m.Name == "Len" {
			t.Fatalf("bookkeeping helper %q should be excluded", m.Name)
		}
	}
	if rep.TotalISASpecs < 100 {
		t.Fatalf("expected >= 100 internal/isa *Spec funcs, got %d", rep.TotalISASpecs)
	}
	if rep.ParkedCount == 0 {
		t.Fatalf("expected >= 1 parked primitive matched from docs/rdna4-hardware-guide.md")
	}
	if rep.UniqueProdEnvCount == 0 {
		t.Fatalf("expected >= 1 production os.Getenv key")
	}
}

func TestParseParkedPrimitives(t *testing.T) {
	tmp := filepath.Join(t.TempDir(), "guide.md")
	doc := `### C. 実装済み・待機中プリミティブ
| プリミティブ | 実装箇所 | 補足 |
|---|---|---|
| ` + "`BufferLoadB32` / `B64` / `B128`" + ` | asm.go | ok |
| ` + "`VPk*F16` / `SALU Float`" + ` | asm.go | ok |
### D. Next
`
	if err := os.WriteFile(tmp, []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	pats := parseParkedPrimitives(tmp)
	for _, m := range []string{"BufferLoadB32", "BufferLoadB64", "BufferLoadB128", "VPkFmaF16", "VPkAddF16"} {
		if !isParkedMethod(m, pats) {
			t.Errorf("expected %q to match parked patterns %v", m, pats)
		}
	}
	if isParkedMethod("GlobalLoadB128", pats) {
		t.Errorf("did not expect GlobalLoadB128 to match parked patterns %v", pats)
	}
}

func TestParseObjdumpAndNormalize(t *testing.T) {
	cases := []struct {
		line string
		want string
		ok   bool
	}{
		{"\tv_add_nc_u32_e32 v0, v1, v2 // 000000001000: 4A000501", "v_add_nc_u32", true},
		{"\ts_delay_alu instid0(VALU_DEP_1) // 000000001004: BF870001", "s_delay_alu", true},
		{"\tglobal_load_tr_b128 v[4:7], v1, s[4:5] // 000000001008: EE570000", "global_load_tr_b128", true},
		{"0000000000001000 <my_kernel>:", "", false},
		{"", "", false},
	}
	for _, tc := range cases {
		got, ok := parseObjdumpLine(tc.line)
		if ok != tc.ok || got != tc.want {
			t.Errorf("parseObjdumpLine(%q) = (%q, %v), want (%q, %v)", tc.line, got, ok, tc.want, tc.ok)
		}
	}
	if got := methodNameToMnemonic("GlobalLoadTrB128"); got != "global_load_tr_b128" {
		t.Errorf("methodNameToMnemonic(GlobalLoadTrB128) = %q", got)
	}
	if got := methodNameToMnemonic("DSStore2AddrB64"); got != "ds_store_2addr_b64" {
		t.Errorf("methodNameToMnemonic(DSStore2AddrB64) = %q", got)
	}
}

func TestParseHSAAndNVD(t *testing.T) {
	hdr := `
hsa_status_t HSA_API hsa_init();
hsa_status_t HSA_API hsa_amd_memory_fill(
    void* ptr, uint32_t value, size_t count);
`
	syms := parseHSASymbolsFromHeader(hdr)
	if len(syms) != 2 || syms[0] != "hsa_amd_memory_fill" || syms[1] != "hsa_init" {
		t.Fatalf("unexpected HSA symbols: %v", syms)
	}
	loaded := parseLoadedHSASymbols(`LOAD_SYM(hsa_init); p = dlsym(g_hsa_dl, "hsa_amd_memory_fill");`)
	if !loaded["hsa_init"] || !loaded["hsa_amd_memory_fill"] {
		t.Fatalf("unexpected loaded symbols: %v", loaded)
	}

	nvd := `
#define PACKET3_COPY_DATA 0x40
#define PACKET3_DMA_DATA  0x50
#define PACKET3_NOT_AN_OP foo
`
	pkts := parseNVDPackets(nvd)
	if len(pkts) != 2 || pkts[0].Name != "PACKET3_COPY_DATA" || pkts[1].Opcode != "0x50" {
		t.Fatalf("unexpected PM4 packets: %v", pkts)
	}
	ops := parseUsedPM4Opcodes(`pkt3CopyData uint32 = 0x40`)
	if !ops["0x40"] || ops["0x50"] {
		t.Fatalf("unexpected used PM4 opcodes: %v", ops)
	}
}

func TestParseLLVMMCOutput(t *testing.T) {
	okRes := parseLLVMMCOutput(
		"global_load_tr_b128 v[4:7], v1, s[4:5]",
		"\tglobal_load_tr_b128 v[4:7], v1, s[4:5] ; encoding: [0x04,0x00,0x57,0xee,0x04,0x00,0x00,0x01]\n",
		"",
		nil,
	)
	if !okRes.Supported || !strings.Contains(okRes.Encoding, "0x57") {
		t.Fatalf("unexpected ok result: %+v", okRes)
	}
	errRes := parseLLVMMCOutput(
		"ds_load_tr16_b128 v[4:7], v1",
		"",
		"<stdin>:1:1: error: instruction not supported on this GPU\n",
		errors.New("exit status 1"),
	)
	if errRes.Supported || !strings.Contains(errRes.Error, "not supported") {
		t.Fatalf("unexpected err result: %+v", errRes)
	}
}

func TestSnapshotRoundTripAndDiff(t *testing.T) {
	dir := t.TempDir()
	base := Snapshot{
		GeneratedAt: "2026-12-29T00:00:00Z",
		GitCommit:   "aaa1111",
		GitBranch:   "main",
		ROCmVersion: "10.2.0",
		Unused: UnusedReport{
			TotalMethods:  2,
			ZeroProdCount: 1,
			Methods: []MethodUsage{
				{Name: "Alpha", ProdTotal: 0},
				{Name: "Beta", ProdTotal: 5},
			},
		},
		ROCm: ROCmDiffReport{
			ROCmVersion:        "10.2.0",
			UnmatchedMnemonics: []MnemonicCount{{Mnemonic: "v_foo", Count: 10}},
			HSAUnusedSymbols:   []string{"hsa_old_fn"},
			PM4UnusedPackets:   []PM4Packet{{Name: "PACKET3_BAR", Opcode: "0x99"}},
		},
	}
	target := base
	target.GitCommit = "bbb2222"
	target.ROCmVersion = "10.3.0"
	target.Unused = UnusedReport{
		TotalMethods:  2,
		ZeroProdCount: 0,
		Methods: []MethodUsage{
			{Name: "Alpha", ProdTotal: 1},
			{Name: "Beta", ProdTotal: 5},
		},
	}
	target.ROCm = ROCmDiffReport{
		ROCmVersion:        "10.3.0",
		UnmatchedMnemonics: []MnemonicCount{{Mnemonic: "v_new_op", Count: 42}},
		HSAUnusedSymbols:   []string{"hsa_new_fn"},
		PM4UnusedPackets:   []PM4Packet{{Name: "PACKET3_BAR", Opcode: "0x99"}},
	}

	bDir := filepath.Join(dir, "base")
	tDir := filepath.Join(dir, "target")
	if _, err := writeSnapshot(dir, base, bDir, 10); err != nil {
		t.Fatal(err)
	}
	if _, err := writeSnapshot(dir, target, tDir, 10); err != nil {
		t.Fatal(err)
	}
	lb, err := loadSnapshot(bDir)
	if err != nil {
		t.Fatal(err)
	}
	lt, err := loadSnapshot(tDir)
	if err != nil {
		t.Fatal(err)
	}
	diffMD := diffSnapshots(lb, lt)
	for _, want := range []string{"10.2.0", "10.3.0", "Alpha", "v_new_op", "v_foo", "hsa_new_fn", "hsa_old_fn"} {
		if !strings.Contains(diffMD, want) {
			t.Errorf("diff output missing %q:\n%s", want, diffMD)
		}
	}
}

func TestCheckABI(t *testing.T) {
	inc, err := detectROCmIncludeDir("")
	if err != nil || inc == "" {
		t.Skip("ROCm HSA headers not installed")
	}
	root, err := findRepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	rep, err := checkABI(root, "")
	if err != nil {
		t.Fatal(err)
	}
	if rep.Skipped {
		t.Skipf("checkABI skipped: %s", rep.SkipReason)
	}
	if rep.TotalChecks < 50 {
		t.Fatalf("expected >= 50 ABI checks, got %d", rep.TotalChecks)
	}
	if len(rep.Mismatches) > 0 {
		t.Fatalf("HSA ABI mismatches detected: %+v", rep.Mismatches)
	}
}

func TestCheckABIDetectsMismatch(t *testing.T) {
	inc, err := detectROCmIncludeDir("")
	if err != nil || inc == "" {
		t.Skip("ROCm HSA headers not installed")
	}
	root, err := findRepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	orig, err := os.ReadFile(filepath.Join(root, "internal", "hsa", "hsa_abi.h"))
	if err != nil {
		t.Fatal(err)
	}
	tampered := strings.Replace(string(orig), "#define HSA_QUEUE_TYPE_SINGLE 1", "#define HSA_QUEUE_TYPE_SINGLE 99", 1)
	if tampered == string(orig) {
		t.Fatalf("failed to tamper HSA_QUEUE_TYPE_SINGLE in test copy")
	}
	tmpHeader := filepath.Join(t.TempDir(), "hsa_abi.h")
	if err := os.WriteFile(tmpHeader, []byte(tampered), 0o600); err != nil {
		t.Fatal(err)
	}
	rep, err := checkABIWithHeader(tmpHeader, "")
	if err != nil {
		t.Fatal(err)
	}
	if rep.Skipped {
		t.Skipf("checkABIWithHeader skipped: %s", rep.SkipReason)
	}
	found := false
	for _, m := range rep.Mismatches {
		if m.Name == "HSA_QUEUE_TYPE_SINGLE" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected HSA_QUEUE_TYPE_SINGLE mismatch, got %+v", rep.Mismatches)
	}
}

func TestScanBoundaryRealRepo(t *testing.T) {
	root, err := findRepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	rep, err := scanBoundary(root, BoundaryOptions{
		StampPath: filepath.Join(t.TempDir(), "nonexistent.json"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Categories) != 7 {
		t.Fatalf("expected 7 boundary categories, got %d", len(rep.Categories))
	}
	if rep.VerifiedStatus != "NO_BASELINE" {
		t.Fatalf("expected NO_BASELINE for missing stamp, got %q", rep.VerifiedStatus)
	}
	if rep.TotalUsed < 250 {
		t.Fatalf("expected >= 250 total boundary items, got %d", rep.TotalUsed)
	}
	table := renderBoundaryTable(rep)
	md := renderBoundaryMD(rep)
	for _, want := range []string{"HSA ABI enums/structs", "HSA dlsym symbols", "PM4 packets / SH regs", "GPU Kernarg structs", "OS / BIOS / sysfs / io", "GPU Cache/Clock/Canary/Reclaim", "CPU 0-ULP / Oracle / Telemetry"} {
		if !strings.Contains(table, want) {
			t.Errorf("boundary table missing %q:\n%s", want, table)
		}
		if !strings.Contains(md, want) {
			t.Errorf("boundary md missing %q:\n%s", want, md)
		}
	}
}

func TestScanBoundaryEnvMatchAndStale(t *testing.T) {
	root, err := findRepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	tmpDir := t.TempDir()
	runDir := filepath.Join(tmpDir, "run")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	meta := map[string]any{
		"mode": "gate-env-check",
		"steps": []map[string]any{
			{"id": "vet", "status": "PASS"},
			{"id": "unit", "status": "PASS", "args": []string{"test", "-short", "-count=1", "./..."}},
			{"id": "abi-check", "status": "PASS"},
			{"id": "doctor", "status": "PASS"},
			{"id": "gate-phase7", "status": "PASS"},
		},
	}
	mb, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runDir, "meta.json"), mb, 0o644); err != nil {
		t.Fatal(err)
	}

	fp := envcheck.Fingerprint{
		KernelRelease: "7.0.0-test",
		ROCmVersion:   "10.2.0",
		GoVersion:     "go1.27.5",
		ReBAREnabled:  true,
		PCIeLinkSpeed: "32.0 GT/s PCIe",
		PCIeLinkWidth: 16,
	}
	stampPath := filepath.Join(tmpDir, "last_verified_env.json")
	if err := envcheck.SaveVerifiedEnv(stampPath, envcheck.VerifiedEnvStamp{
		VerifiedAt:  "2026-12-29T00:00:00Z",
		GitCommit:   "abc1234",
		Mode:        "gate-env-check",
		RunDir:      runDir,
		Fingerprint: fp,
	}); err != nil {
		t.Fatal(err)
	}

	// Matching env -> MATCH
	repMatch, err := scanBoundary(root, BoundaryOptions{StampPath: stampPath, Env: &fp})
	if err != nil {
		t.Fatal(err)
	}
	if repMatch.VerifiedStatus != "MATCH" {
		t.Fatalf("expected MATCH, got %q", repMatch.VerifiedStatus)
	}
	foundDoctor := false
	foundKernarg := false
	for _, c := range repMatch.Categories {
		if c.Name == "OS / BIOS / sysfs / io" && strings.Contains(c.Verified, "PASS (doctor via gate-env-check)") {
			foundDoctor = true
		}
		if c.Name == "GPU Kernarg structs" && strings.Contains(c.Verified, "PASS (unit/layout via gate-env-check)") {
			foundKernarg = true
		}
		if c.Name == "PM4 packets / SH regs" && c.DefPct != 100.0 {
			t.Errorf("expected PM4 coverage 100.0%%, got %.1f%% (gaps=%v)", c.DefPct, c.Gaps)
		}
	}
	if !foundDoctor {
		t.Fatalf("expected OS/BIOS category verified via doctor, got %+v", repMatch.Categories)
	}
	if !foundKernarg {
		t.Fatalf("expected GPU Kernarg structs verified via unit/layout, got %+v", repMatch.Categories)
	}

	// Changed kernel + ReBAR -> STALE with diffs
	fpDrifted := fp
	fpDrifted.KernelRelease = "7.0.1-new"
	fpDrifted.ReBAREnabled = false
	repStale, err := scanBoundary(root, BoundaryOptions{StampPath: stampPath, Env: &fpDrifted})
	if err != nil {
		t.Fatal(err)
	}
	if repStale.VerifiedStatus != "STALE" {
		t.Fatalf("expected STALE, got %q", repStale.VerifiedStatus)
	}
	if !strings.Contains(repStale.VerifiedDiffs, "kernel_release:7.0.0-test->7.0.1-new") ||
		!strings.Contains(repStale.VerifiedDiffs, "rebar_enabled:true->false") {
		t.Fatalf("unexpected STALE diffs: %q", repStale.VerifiedDiffs)
	}
	for _, c := range repStale.Categories {
		if c.Name == "GPU Cache/Clock/Canary/Reclaim" && !strings.HasPrefix(c.Verified, "STALE (") {
			t.Fatalf("expected GPU POST category to be STALE, got %q", c.Verified)
		}
	}
}

func TestParseHSARuntimeDisasm(t *testing.T) {
	affected := `
00000000001e63b0 <__fmm_release_locked>:
  1e6511: e8 da f7 00 00  callq 0x1f5cf0 <munmap@plt>
  1e6527: ff 50 08        callq *0x8(%rax)
00000000001e6650 <mmap_aperture_release>:
  1e6673: e8 18 06 01 00  callq 0x1f6c90 <mbind@plt>
  1e6685: e9 66 f6 00 00  jmp   0x1f5cf0 <munmap@plt>
`
	gotAff := parseHSARuntimeDisasm(affected)
	if gotAff.Status != "affected" || !gotAff.FmmReleaseCallsMunmap || !gotAff.MmapApertureCallsMunmap {
		t.Fatalf("expected affected, got %+v", gotAff)
	}

	fixed := `
00000000001e63b0 <__fmm_release_locked>:
  1e6527: ff 50 08        callq *0x8(%rax)
00000000001e6650 <mmap_aperture_release>:
  1e6673: e8 18 06 01 00  callq 0x1f6c90 <mbind@plt>
  1e6685: e9 66 f6 00 00  jmp   0x1f5cf0 <munmap@plt>
`
	gotFix := parseHSARuntimeDisasm(fixed)
	if gotFix.Status != "fixed" {
		t.Fatalf("expected fixed, got %+v", gotFix)
	}

	unknown := `
00000000001e63b0 <__fmm_release_locked>:
  1e6511: e8 da f7 00 00  callq 0x1f5cf0 <munmap@plt>
`
	gotUnk := parseHSARuntimeDisasm(unknown)
	if gotUnk.Status != "unknown" {
		t.Fatalf("expected unknown, got %+v", gotUnk)
	}
}

func TestAuditHSARuntimeLive(t *testing.T) {
	rocmDir, err := detectROCmDir("")
	if err != nil {
		t.Skipf("ROCm not available: %v", err)
	}
	llvmObjdump := filepath.Join(rocmDir, "lib", "llvm", "bin", "llvm-objdump")
	res := auditHSARuntimeDoubleMunmap(llvmObjdump, rocmDir)
	if res.Status == "skipped" {
		t.Skipf("HSA runtime audit skipped: %s", res.Detail)
	}
	if res.Status != "affected" && res.Status != "fixed" {
		t.Fatalf("unexpected live HSA runtime audit status: %+v", res)
	}
}
