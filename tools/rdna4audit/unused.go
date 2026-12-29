package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"sort"
	"strings"
)

// MethodUsage tracks how often an exported *Asm method is called.
type MethodUsage struct {
	Name         string `json:"name"`
	ISAProdCalls int    `json:"isa_prod_calls"`
	IRProdCalls  int    `json:"ir_prod_calls"`
	ISATestCalls int    `json:"isa_test_calls"`
	ProdTotal    int    `json:"prod_total"`
}

// UnusedReport summarizes *Asm method usage across internal/isa and internal/rdna4/ir.
type UnusedReport struct {
	TotalMethods  int           `json:"total_methods"`
	ZeroProdCount int           `json:"zero_prod_count"`
	LowProdCount  int           `json:"low_prod_count"` // 1..3 prod calls
	Methods       []MethodUsage `json:"methods"`
}

var nonISAMethods = map[string]bool{
	"Len":       true,
	"Label":     true,
	"Finalize":  true,
	"Bytes":     true,
	"PC":        true,
	"WordCount": true,
	"Resolve":   true,
	"Align":     true,
	"Clone":     true,
	"Reset":     true,
	"String":    true,
	"HasLabel":  true,
}

func isISAMethodName(name string) bool {
	if name == "" || !ast.IsExported(name) {
		return false
	}
	if nonISAMethods[name] {
		return false
	}
	if strings.HasPrefix(name, "Emit") || strings.HasPrefix(name, "Set") || strings.HasPrefix(name, "Align") {
		return false
	}
	return true
}

func extractAsmMethods(asmFile string) ([]string, error) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, asmFile, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", asmFile, err)
	}
	seen := make(map[string]bool)
	var methods []string
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Recv == nil || len(fd.Recv.List) == 0 {
			continue
		}
		se, ok := fd.Recv.List[0].Type.(*ast.StarExpr)
		if !ok {
			continue
		}
		id, ok := se.X.(*ast.Ident)
		if !ok || id.Name != "Asm" {
			continue
		}
		name := fd.Name.Name
		if !isISAMethodName(name) || seen[name] {
			continue
		}
		seen[name] = true
		methods = append(methods, name)
	}
	sort.Strings(methods)
	return methods, nil
}

func countSelectorCalls(dir string, known map[string]bool) (prodCounts, testCounts map[string]int, err error) {
	prodCounts = make(map[string]int)
	testCounts = make(map[string]int)
	fset := token.NewFileSet()
	err = filepath.WalkDir(dir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		f, parseErr := parser.ParseFile(fset, path, nil, 0)
		if parseErr != nil {
			return fmt.Errorf("parse %s: %w", path, parseErr)
		}
		isTest := strings.HasSuffix(d.Name(), "_test.go")
		ast.Inspect(f, func(n ast.Node) bool {
			ce, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := ce.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if !known[sel.Sel.Name] {
				return true
			}
			if isTest {
				testCounts[sel.Sel.Name]++
			} else {
				prodCounts[sel.Sel.Name]++
			}
			return true
		})
		return nil
	})
	return prodCounts, testCounts, err
}

func scanUnused(repoRoot string) (UnusedReport, error) {
	asmPath := filepath.Join(repoRoot, "internal", "rdna4", "asm.go")
	methods, err := extractAsmMethods(asmPath)
	if err != nil {
		return UnusedReport{}, err
	}
	known := make(map[string]bool, len(methods))
	for _, m := range methods {
		known[m] = true
	}

	isaProd, isaTest, err := countSelectorCalls(filepath.Join(repoRoot, "internal", "isa"), known)
	if err != nil {
		return UnusedReport{}, err
	}
	irProd, _, err := countSelectorCalls(filepath.Join(repoRoot, "internal", "rdna4", "ir"), known)
	if err != nil {
		return UnusedReport{}, err
	}

	var report UnusedReport
	report.TotalMethods = len(methods)
	report.Methods = make([]MethodUsage, 0, len(methods))
	for _, name := range methods {
		ip := isaProd[name]
		rp := irProd[name]
		it := isaTest[name]
		tot := ip + rp
		if tot == 0 {
			report.ZeroProdCount++
		} else if tot <= 3 {
			report.LowProdCount++
		}
		report.Methods = append(report.Methods, MethodUsage{
			Name:         name,
			ISAProdCalls: ip,
			IRProdCalls:  rp,
			ISATestCalls: it,
			ProdTotal:    tot,
		})
	}
	sort.Slice(report.Methods, func(i, j int) bool {
		if report.Methods[i].ProdTotal != report.Methods[j].ProdTotal {
			return report.Methods[i].ProdTotal < report.Methods[j].ProdTotal
		}
		return report.Methods[i].Name < report.Methods[j].Name
	})
	return report, nil
}
