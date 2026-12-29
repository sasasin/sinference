package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
