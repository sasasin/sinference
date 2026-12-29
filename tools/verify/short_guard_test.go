package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func findMissingShortGuards(root string) ([]string, error) {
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
		if !strings.HasSuffix(d.Name(), "_test.go") {
			return nil
		}
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		pkgName := file.Name.Name

		type fnInfo struct {
			decl     *ast.FuncDecl
			hasShort bool
			isHeavy  bool
			calls    []string
		}
		funcs := make(map[string]*fnInfo)
		var tests []string

		for _, decl := range file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || fd.Body == nil {
				continue
			}
			info := &fnInfo{decl: fd}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch node := n.(type) {
				case *ast.CallExpr:
					switch fun := node.Fun.(type) {
					case *ast.SelectorExpr:
						if id, ok := fun.X.(*ast.Ident); ok {
							sel := id.Name + "." + fun.Sel.Name
							switch sel {
							case "testing.Short":
								info.hasShort = true
							case "hsa.NewContext", "engine.Load", "vision.Load":
								info.isHeavy = true
							}
						}
					case *ast.Ident:
						info.calls = append(info.calls, fun.Name)
						switch fun.Name {
						case "NewContext":
							if pkgName == "hsa" || pkgName == "hsa_test" {
								info.isHeavy = true
							}
						case "Load":
							if pkgName == "engine" || pkgName == "engine_test" || pkgName == "vision" || pkgName == "vision_test" {
								info.isHeavy = true
							}
						}
					}
				case *ast.CompositeLit:
					if sel, ok := node.Type.(*ast.SelectorExpr); ok {
						if id, ok := sel.X.(*ast.Ident); ok && id.Name == "engine" && sel.Sel.Name == "Options" {
							info.isHeavy = true
						}
					}
				}
				return true
			})
			funcs[fd.Name.Name] = info
			if strings.HasPrefix(fd.Name.Name, "Test") {
				tests = append(tests, fd.Name.Name)
			}
		}

		// Transitive closure over same-file helper calls.
		var resolve func(name string, visited map[string]bool) (heavy, guarded bool)
		resolve = func(name string, visited map[string]bool) (bool, bool) {
			if visited[name] {
				return false, false
			}
			visited[name] = true
			fi, ok := funcs[name]
			if !ok {
				return false, false
			}
			h := fi.isHeavy
			g := fi.hasShort
			for _, callee := range fi.calls {
				ch, cg := resolve(callee, visited)
				if ch {
					h = true
				}
				if cg {
					g = true
				}
			}
			return h, g
		}

		rel, relErr := filepath.Rel(root, path)
		if relErr != nil {
			rel = path
		}
		for _, name := range tests {
			heavy, guarded := resolve(name, make(map[string]bool))
			if heavy && !guarded {
				pos := fset.Position(funcs[name].decl.Pos())
				violations = append(violations, fmt.Sprintf("%s:%d: %s invokes GPU/model-loading code without testing.Short() guard", rel, pos.Line, name))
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

func TestShortGuardCoverage(t *testing.T) {
	// 1. Verify detector catches a synthetic unguarded GPU test.
	tmp := t.TempDir()
	sample := `package sample_test
import "testing"
func helper() { _, _ = hsa.NewContext() }
func TestUnguarded(t *testing.T) { helper() }
func TestGuarded(t *testing.T) {
	if testing.Short() {
		t.Skip("skip")
	}
	helper()
}
`
	if err := os.WriteFile(filepath.Join(tmp, "sample_test.go"), []byte(sample), 0o644); err != nil {
		t.Fatal(err)
	}
	found, err := findMissingShortGuards(tmp)
	if err != nil {
		t.Fatalf("synthetic scan failed: %v", err)
	}
	if len(found) != 1 || !strings.Contains(found[0], "TestUnguarded") {
		t.Fatalf("synthetic detector mismatch: got %v, want only TestUnguarded", found)
	}

	// 2. Verify entire repository has zero unguarded GPU/model-loading tests.
	root := filepath.Join("..", "..")
	violations, err := findMissingShortGuards(root)
	if err != nil {
		t.Fatalf("repo scan failed: %v", err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
