package main

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// localPathAllowlist lists files containing intentional synthetic prompt examples.
var localPathAllowlist = map[string]bool{
	"internal/engine/ple_tasks_data_test.go": true,
}

// bannedLegacyTerms flags retired backend terminology in non-test source and docs.
var bannedLegacyTerms = []string{
	"Vulkan",
	"vulkan",
	"SPIR-V",
	"spirv",
	"MESA_VK_",
	"RADV ACO",
	"vkCmd",
}

// allowedProdEnvVars enumerates every os.Getenv("<KEY>") allowed in non-test Go code.
var allowedProdEnvVars = map[string]string{
	// OS / ROCm / cache standards
	"XDG_CACHE_HOME":                "GGUF metadata cache and converted MTP root directory",
	"XDG_DATA_HOME":                 "User data directory for optional sinference profiles/files",
	"HF_HOME":                       "Hugging Face cache base directory",
	"ROCM_PATH":                     "ROCm installation path override for envcheck fingerprint",
	"SINFERENCE_DISABLE_META_CACHE": "Disable persistent GGUF metadata cache",

	// Model discovery / test & benchmark unified configuration
	"SINFERENCE_MODELS_DIR":   "Override model root directory (CLI and tests)",
	"SINFERENCE_TEST_PLE":     "Override test PLE GGUF path",
	"SINFERENCE_TEST_MTP":     "Override test MTP GGUF path",
	"SINFERENCE_KV_QUANT":     "Unified benchmark KV quantization selector",
	"SINFERENCE_GPUPROF":      "Unified 10 ns GPUProfiler enable switch",
	"SINFERENCE_BENCH_DEPTHS": "Unified benchmark context depth filter",

	// Gate / reference-mode switches exercised by tests or benchmarks
	"SINFERENCE_OPTIN":          "OPTIN=0/1 quality gate reference switch",
	"SINFERENCE_QSA_EXACT":      "Exact QSA scoring reference switch (Issue #39 KL gate)",
	"SINFERENCE_SYNC_MODE":      "Megakernel sync mode switch (zero_miss_sync_test)",
	"SINFERENCE_MTP_1CB":        "MTP 1-CB legacy path switch (mtp_early_stop_test)",
	"SINFERENCE_MTP_2STAGE":     "MTP 2-stage path switch (mtp_early_stop_test)",
	"SINFERENCE_DGC":            "Static CommitBatch PM4_IB toggle (dgc_commit_test)",
	"SINFERENCE_PREFILL_SDMA":   "Prefill SDMA vs CPU fallback toggle (prefill/planner_test)",
	"SINFERENCE_GPU_DECODE_IDX": "Disable GPU-resident decode QSA indexer for verification",
}

var reLocalPath = regexp.MustCompile(`(?:/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|/mnt/[A-Za-z0-9_.-]+)`)

func findHardcodedLocalPaths(root string) ([]string, error) {
	var violations []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "verifylogs", "models":
				return filepath.SkipDir
			}
			return nil
		}
		ext := filepath.Ext(d.Name())
		if ext != ".go" && ext != ".c" && ext != ".h" && ext != ".md" {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		if localPathAllowlist[rel] {
			return nil
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		lines := strings.Split(string(raw), "\n")
		for i, line := range lines {
			if strings.Contains(line, "github.com/sasasin/sinference") && !reLocalPath.MatchString(line) {
				continue
			}
			if m := reLocalPath.FindString(line); m != "" {
				violations = append(violations, fmt.Sprintf("%s:%d: hardcoded local path %q", rel, i+1, m))
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(violations)
	return violations, nil
}

func findBannedLegacyTerms(root string) ([]string, error) {
	var violations []string
	scanFile := func(path string) error {
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		lines := strings.Split(string(raw), "\n")
		for i, line := range lines {
			for _, term := range bannedLegacyTerms {
				if strings.Contains(line, term) {
					violations = append(violations, fmt.Sprintf("%s:%d: banned legacy term %q", rel, i+1, term))
					break
				}
			}
		}
		return nil
	}

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "verifylogs", "models":
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		ext := filepath.Ext(name)
		if strings.HasSuffix(name, "_test.go") {
			return nil
		}
		if ext == ".go" || ext == ".c" || ext == ".h" {
			return scanFile(path)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	docFiles := []string{
		filepath.Join(root, "README.md"),
		filepath.Join(root, "AGENTS.md"),
	}
	if matches, err := filepath.Glob(filepath.Join(root, "docs", "*.md")); err == nil {
		docFiles = append(docFiles, matches...)
	}
	for _, doc := range docFiles {
		if _, err := os.Stat(doc); err == nil {
			if err := scanFile(doc); err != nil {
				return nil, err
			}
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func extractCLISubcommands(mainGoPath string) ([]string, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, mainGoPath, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", mainGoPath, err)
	}
	seen := make(map[string]bool)
	var cmds []string
	ast.Inspect(file, func(n ast.Node) bool {
		sw, ok := n.(*ast.SwitchStmt)
		if !ok || sw.Tag == nil {
			return true
		}
		tag, ok := sw.Tag.(*ast.Ident)
		if !ok || tag.Name != "sub" {
			return true
		}
		for _, stmt := range sw.Body.List {
			cc, ok := stmt.(*ast.CaseClause)
			if !ok {
				continue
			}
			for _, expr := range cc.List {
				lit, ok := expr.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					continue
				}
				name, err := strconv.Unquote(lit.Value)
				if err != nil {
					continue
				}
				if name == "help" || strings.HasPrefix(name, "-") {
					continue
				}
				if !seen[name] {
					seen[name] = true
					cmds = append(cmds, name)
				}
			}
		}
		return false
	})
	sort.Strings(cmds)
	return cmds, nil
}

func findDocCLIDrift(root string) ([]string, error) {
	mainPath := filepath.Join(root, "cmd", "sinference-qwen38fn-r9700", "main.go")
	cmds, err := extractCLISubcommands(mainPath)
	if err != nil {
		return nil, err
	}
	var violations []string
	for _, docName := range []string{"AGENTS.md", "README.md"} {
		docPath := filepath.Join(root, docName)
		raw, err := os.ReadFile(docPath)
		if err != nil {
			return nil, err
		}
		text := string(raw)
		for _, cmd := range cmds {
			if !strings.Contains(text, cmd) {
				violations = append(violations, fmt.Sprintf("%s: missing CLI subcommand %q", docName, cmd))
			}
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func findUnregisteredProdEnvVars(root string, allowlist map[string]string) ([]string, error) {
	fset := token.NewFileSet()
	var violations []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "verifylogs", "models":
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") || strings.HasSuffix(d.Name(), "_test.go") {
			return nil
		}
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		ast.Inspect(file, func(n ast.Node) bool {
			ce, ok := n.(*ast.CallExpr)
			if !ok || len(ce.Args) != 1 {
				return true
			}
			sel, ok := ce.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "Getenv" {
				return true
			}
			id, ok := sel.X.(*ast.Ident)
			if !ok || id.Name != "os" {
				return true
			}
			lit, ok := ce.Args[0].(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			key, err := strconv.Unquote(lit.Value)
			if err != nil {
				return true
			}
			if _, ok := allowlist[key]; !ok {
				pos := fset.Position(ce.Pos())
				violations = append(violations, fmt.Sprintf("%s:%d: unregistered os.Getenv(%q)", rel, pos.Line, key))
			}
			return true
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(violations)
	return violations, nil
}

func findGofmtViolations(root string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "verifylogs", "models":
				return filepath.SkipDir
			}
			return nil
		}
		if filepath.Ext(d.Name()) == ".go" {
			files = append(files, path)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, nil
	}
	sort.Strings(files)

	const chunkSize = 128
	var violations []string
	for start := 0; start < len(files); start += chunkSize {
		end := min(start+chunkSize, len(files))
		args := append([]string{"-s", "-l"}, files[start:end]...)
		cmd := exec.CommandContext(context.Background(), "gofmt", args...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			return nil, fmt.Errorf("gofmt -s -l failed: %w: %s", err, strings.TrimSpace(stderr.String()))
		}
		for line := range strings.SplitSeq(strings.TrimSpace(stdout.String()), "\n") {
			if line == "" {
				continue
			}
			rel, err := filepath.Rel(root, line)
			if err != nil {
				rel = line
			}
			violations = append(violations, filepath.ToSlash(rel))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func TestHygieneScannersSynthetic(t *testing.T) {
	tmp := t.TempDir()

	// 1. Local path detector
	fakeLocal := "/ho" + "me/alice"
	if err := os.WriteFile(filepath.Join(tmp, "bad.go"), []byte("package p\nvar x = \""+fakeLocal+"/secret\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	paths, err := findHardcodedLocalPaths(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 1 || !strings.Contains(paths[0], fakeLocal) {
		t.Fatalf("findHardcodedLocalPaths = %v, want 1 hit for %s", paths, fakeLocal)
	}

	// 2. Banned legacy terms detector
	legacyTerm := "Vul" + "kan"
	if err := os.WriteFile(filepath.Join(tmp, "legacy.go"), []byte("package p\n// uses "+legacyTerm+" 1.4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "legacy_test.go"), []byte("package p\n// "+legacyTerm+" allowed in test strings\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	legacy, err := findBannedLegacyTerms(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(legacy) != 1 || !strings.Contains(legacy[0], "legacy.go") {
		t.Fatalf("findBannedLegacyTerms = %v, want only legacy.go", legacy)
	}

	// 3. Doc / CLI drift detector
	cmdDir := filepath.Join(tmp, "cmd", "sinference-qwen38fn-r9700")
	if err := os.MkdirAll(cmdDir, 0o755); err != nil {
		t.Fatal(err)
	}
	mainSrc := `package main
func run(sub string) {
	switch sub {
	case "serve":
	case "doctor":
	case "help", "-h":
	}
}
`
	if err := os.WriteFile(filepath.Join(cmdDir, "main.go"), []byte(mainSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "AGENTS.md"), []byte("serve and doctor\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "README.md"), []byte("only serve\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	drift, err := findDocCLIDrift(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(drift) != 1 || !strings.Contains(drift[0], "README.md") || !strings.Contains(drift[0], "doctor") {
		t.Fatalf("findDocCLIDrift = %v, want README.md missing doctor", drift)
	}

	// 4. Unregistered os.Getenv detector
	envSrc := `package p
import "os"
func f() string { return os.Getenv("ALLOWED_KEY") + os.Getenv("STRAY_EXP_KNOB") }
`
	if err := os.WriteFile(filepath.Join(tmp, "env.go"), []byte(envSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	envs, err := findUnregisteredProdEnvVars(tmp, map[string]string{"ALLOWED_KEY": "ok"})
	if err != nil {
		t.Fatal(err)
	}
	if len(envs) != 1 || !strings.Contains(envs[0], "STRAY_EXP_KNOB") {
		t.Fatalf("findUnregisteredProdEnvVars = %v, want STRAY_EXP_KNOB", envs)
	}

	// 5. gofmt -s detector
	unfmtSrc := "package p\nfunc  bad( ){\nreturn\n}\n"
	if err := os.WriteFile(filepath.Join(tmp, "unfmt.go"), []byte(unfmtSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	fmtViolations, err := findGofmtViolations(tmp)
	if err != nil {
		t.Fatal(err)
	}
	var hasUnfmt bool
	for _, v := range fmtViolations {
		if v == "unfmt.go" {
			hasUnfmt = true
		}
	}
	if !hasUnfmt {
		t.Fatalf("findGofmtViolations = %v, want unfmt.go", fmtViolations)
	}
}

func TestHygieneNoLocalPaths(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findHardcodedLocalPaths(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneNoLegacyTerms(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findBannedLegacyTerms(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneDocCLISync(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findDocCLIDrift(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneProdEnvVarsRegistered(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findUnregisteredProdEnvVars(root, allowedProdEnvVars)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneGofmt(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findGofmtViolations(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s: not formatted with gofmt -s", v)
	}
}
