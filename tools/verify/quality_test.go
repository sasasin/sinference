package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestQualityScannersSynthetic(t *testing.T) {
	tmp := t.TempDir()

	// 1. nolint directive detection (comments only, string literals ignored)
	nlDirective := "//" + "nolint:errcheck"
	nlSrc := "package p\n" + nlDirective + "\nfunc f() { _ = \"" + nlDirective + "\" }\n"
	if err := os.WriteFile(filepath.Join(tmp, "nl.go"), []byte(nlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	nlHits, err := findNolintViolations(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(nlHits) != 1 || !strings.Contains(nlHits[0], "nl.go:2") {
		t.Fatalf("findNolintViolations = %v, want single hit at nl.go:2", nlHits)
	}

	// 2. internal/ fmt.Print* detection
	intDir := filepath.Join(tmp, "internal", "pkg")
	if err := os.MkdirAll(intDir, 0o755); err != nil {
		t.Fatal(err)
	}
	prtSrc := "package pkg\nimport \"fmt\"\nfunc f() { fmt.Println(\"hi\") }\n"
	if err := os.WriteFile(filepath.Join(intDir, "a.go"), []byte(prtSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(intDir, "a_test.go"), []byte(prtSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	prtHits, err := findInternalFmtPrintViolations(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(prtHits) != 1 || !strings.Contains(prtHits[0], "internal/pkg/a.go:3") {
		t.Fatalf("findInternalFmtPrintViolations = %v, want single hit at internal/pkg/a.go:3", prtHits)
	}

	// 3. Structural limits (hard-locked, no baseline exemptions)
	structDir := t.TempDir()
	deepSrc := `package p
func deep(a, b, c, d, e, f, g int) int {
	if a > 0 {
		if b > 0 {
			if c > 0 {
				if d > 0 {
					if e > 0 {
						return f + g
					}
				}
			}
		}
	}
	return 0
}
func small() int { return 1 }
`
	if err := os.WriteFile(filepath.Join(structDir, "s.go"), []byte(deepSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := checkStructuralLimits(structDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 1 || !strings.Contains(v[0], "s.go::deep") {
		t.Fatalf("deep func = %v, want 1 hit", v)
	}
	cleanDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(cleanDir, "c.go"), []byte("package p\nfunc ok() int { return 1 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err = checkStructuralLimits(cleanDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 0 {
		t.Fatalf("clean dir = %v, want 0 violations", v)
	}

	// 4. .golangci.yml hard-lock checker (valid, missing structural linter, prod exclusion)
	cfgDir := t.TempDir()
	validCfg := `version: "2"
linters:
  enable:
    - funlen
    - gocyclo
    - gocognit
    - nestif
  exclusions:
    rules:
      - path: _test\.go
        linters:
          - funlen
          - gocyclo
          - gocognit
          - nestif
`
	if err := os.WriteFile(filepath.Join(cfgDir, ".golangci.yml"), []byte(validCfg), 0o644); err != nil {
		t.Fatal(err)
	}
	if v, err = checkGolangciConfig(cfgDir); err != nil || len(v) != 0 {
		t.Fatalf("valid .golangci.yml = (%v, %v), want 0 violations", v, err)
	}
	badCfg := `version: "2"
linters:
  enable:
    - funlen
  exclusions:
    rules:
      - path: internal/engine/
        linters:
          - errcheck
`
	if err := os.WriteFile(filepath.Join(cfgDir, ".golangci.yml"), []byte(badCfg), 0o644); err != nil {
		t.Fatal(err)
	}
	if v, err = checkGolangciConfig(cfgDir); err != nil || len(v) != 5 {
		t.Fatalf("bad .golangci.yml = (%v, %v), want 5 violations (3 missing + bad path + bad linter)", v, err)
	}
}

func TestQualityNoNolint(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findNolintViolations(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityNoInternalFmtPrint(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := findInternalFmtPrintViolations(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityStructuralLimits(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := checkStructuralLimits(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityGolangciConfig(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := checkGolangciConfig(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
