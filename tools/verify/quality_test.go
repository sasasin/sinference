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

	// 3. Structural limits: new violation, baseline regression, stale baseline, missing entry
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
	v, err := checkStructuralLimits(structDir, map[string]int{}, map[string]funcBaseline{})
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 1 || !strings.Contains(v[0], "s.go::deep") {
		t.Fatalf("unregistered deep func = %v, want 1 hit", v)
	}
	snap, err := collectQualitySnapshot(structDir)
	if err != nil {
		t.Fatal(err)
	}
	fm := snap.Funcs["s.go::deep"]
	base := map[string]funcBaseline{
		"s.go::deep": {Lines: fm.Lines, Cyclo: fm.Cyclo, Cognit: fm.Cognit, Depth: fm.Depth, Params: fm.Params},
	}
	v, err = checkStructuralLimits(structDir, map[string]int{}, base)
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 0 {
		t.Fatalf("exact baseline = %v, want 0 violations", v)
	}
	badBase := map[string]funcBaseline{
		"s.go::deep":    {Lines: fm.Lines, Cyclo: fm.Cyclo, Cognit: fm.Cognit, Depth: fm.Depth - 1, Params: fm.Params},
		"s.go::small":   {Lines: 150, Cyclo: 1, Cognit: 1, Depth: 0, Params: 0},
		"s.go::missing": {Lines: 150, Cyclo: 1, Cognit: 1, Depth: 0, Params: 0},
	}
	v, err = checkStructuralLimits(structDir, map[string]int{"gone.go": 1200}, badBase)
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 4 {
		t.Fatalf("expected 4 violations (regressed, stale, missing func, missing file), got %d: %v", len(v), v)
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
	violations, err := checkStructuralLimits(root, fileLineBaselines, funcQualityBaselines)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
