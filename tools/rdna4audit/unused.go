package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// MethodUsage tracks how often an exported *Asm method is called.
type MethodUsage struct {
	Name         string `json:"name"`
	ISAProdCalls int    `json:"isa_prod_calls"`
	IRProdCalls  int    `json:"ir_prod_calls"`
	ISATestCalls int    `json:"isa_test_calls"`
	ProdTotal    int    `json:"prod_total"`
	Parked       bool   `json:"parked,omitempty"`
}

// ISASpecUsage tracks transitive production reachability of a KernelSpec builder in internal/isa.
type ISASpecUsage struct {
	Name           string `json:"name"`
	File           string `json:"file"`
	Line           int    `json:"line"`
	ProdReachable  bool   `json:"prod_reachable"`
	ExtProdCalls   int    `json:"ext_prod_calls"`
	ISACalls       int    `json:"isa_calls"`
	TestCalls      int    `json:"test_calls"`
	Classification string `json:"classification"` // "prod", "diff-ref", "test-only", "dead"
}

// UnusedKernelField reports a *hsa.Kernel struct field compiled/destroyed without any dispatch use.
type UnusedKernelField struct {
	Struct        string `json:"struct"`
	Field         string `json:"field"`
	File          string `json:"file"`
	Line          int    `json:"line"`
	TotalProdRefs int    `json:"total_prod_refs"`
}

// ProdEnvUsage records a single os.Getenv("<LITERAL>") call in non-test Go code.
type ProdEnvUsage struct {
	Name string `json:"name"`
	File string `json:"file"`
	Line int    `json:"line"`
}

// UnusedReport summarizes all 3 dead-code / subtraction layers.
type UnusedReport struct {
	TotalMethods        int                 `json:"total_methods"`
	ZeroProdCount       int                 `json:"zero_prod_count"`
	ParkedCount         int                 `json:"parked_count"`
	LowProdCount        int                 `json:"low_prod_count"` // 1..3 prod calls
	Methods             []MethodUsage       `json:"methods"`
	TotalISASpecs       int                 `json:"total_isa_specs,omitempty"`
	DeadISASpecCount    int                 `json:"dead_isa_spec_count,omitempty"`
	TestOnlyISASpecs    int                 `json:"test_only_isa_specs,omitempty"`
	DiffRefISASpecs     int                 `json:"diff_ref_isa_specs,omitempty"`
	ISASpecs            []ISASpecUsage      `json:"isa_specs,omitempty"`
	UnusedKernelFields  []UnusedKernelField `json:"unused_kernel_fields,omitempty"`
	ProdEnvVars         []ProdEnvUsage      `json:"prod_env_vars,omitempty"`
	UniqueProdEnvCount  int                 `json:"unique_prod_env_count,omitempty"`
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

var reBacktickToken = regexp.MustCompile("`([^`]+)`")

// parseParkedPrimitives parses Section C ("実装済み・待機中プリミティブ") of docs/rdna4-hardware-guide.md
// and returns exact/glob patterns matching parked *Asm method names.
func parseParkedPrimitives(guidePath string) []string {
	raw, err := os.ReadFile(guidePath)
	if err != nil {
		return nil
	}
	lines := strings.Split(string(raw), "\n")
	inSecC := false
	var patterns []string
	for _, line := range lines {
		trim := strings.TrimSpace(line)
		if strings.HasPrefix(trim, "### C.") {
			inSecC = true
			continue
		}
		if inSecC && strings.HasPrefix(trim, "#") {
			break
		}
		if !inSecC || !strings.HasPrefix(trim, "|") {
			continue
		}
		if strings.HasPrefix(trim, "|---") || strings.Contains(trim, "プリミティブ") {
			continue
		}
		cols := strings.Split(trim, "|")
		if len(cols) < 3 {
			continue
		}
		firstCol := cols[1]
		matches := reBacktickToken.FindAllStringSubmatch(firstCol, -1)
		prefix := ""
		for _, m := range matches {
			tok := strings.TrimSpace(m[1])
			if tok == "" || strings.Contains(tok, " ") || strings.HasPrefix(tok, "hsa_") || strings.HasPrefix(tok, "PACKET3_") || strings.HasPrefix(tok, "0x") {
				continue
			}
			// Handle shorthand like `BufferLoadB32` / `B64` / `B128`.
			if len(tok) <= 4 && (strings.HasPrefix(tok, "B") || strings.HasPrefix(tok, "I") || strings.HasPrefix(tok, "U")) && prefix != "" {
				patterns = append(patterns, prefix+tok)
				continue
			}
			patterns = append(patterns, tok)
			if idx := strings.LastIndex(tok, "B"); idx > 0 {
				prefix = tok[:idx]
			} else {
				prefix = ""
			}
		}
	}
	return patterns
}

func isParkedMethod(name string, patterns []string) bool {
	for _, pat := range patterns {
		if pat == name {
			return true
		}
		if strings.Contains(pat, "*") {
			if ok, err := path.Match(pat, name); err == nil && ok {
				return true
			}
		}
	}
	return false
}

func returnsKernelSpec(fd *ast.FuncDecl) bool {
	if fd.Type == nil || fd.Type.Results == nil {
		return false
	}
	for _, res := range fd.Type.Results.List {
		if sel, ok := res.Type.(*ast.SelectorExpr); ok {
			if id, ok := sel.X.(*ast.Ident); ok && id.Name == "rdna4" && sel.Sel.Name == "KernelSpec" {
				return true
			}
		}
	}
	return false
}

// scanISASpecs computes transitive production reachability for all KernelSpec builders in internal/isa.
func scanISASpecs(repoRoot string) (specs []ISASpecUsage, total, dead, testOnly, diffRef int, err error) {
	isaDir := filepath.Join(repoRoot, "internal", "isa")
	fset := token.NewFileSet()

	type fnDef struct {
		name      string
		file      string
		line      int
		isSpec    bool
		body      *ast.BlockStmt
		refs      map[string]bool
		isGPUPost bool
	}
	funcs := make(map[string]*fnDef)
	isaNonTestCallCounts := make(map[string]int)
	isaTestCallCounts := make(map[string]int)
	diffRefNames := make(map[string]bool)

	err = filepath.WalkDir(isaDir, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		f, parseErr := parser.ParseFile(fset, p, nil, 0)
		if parseErr != nil {
			return fmt.Errorf("parse %s: %w", p, parseErr)
		}
		rel, _ := filepath.Rel(repoRoot, p)
		rel = filepath.ToSlash(rel)
		isTest := strings.HasSuffix(d.Name(), "_test.go")
		isDiffTest := isTest && strings.Contains(d.Name(), "_diff_test.go")
		isGPUPost := d.Name() == "gpupost.go"

		for _, decl := range f.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || fd.Body == nil {
				continue
			}
			refs := make(map[string]bool)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				id, ok := n.(*ast.Ident)
				if !ok {
					return true
				}
				refs[id.Name] = true
				if isTest {
					isaTestCallCounts[id.Name]++
					if isDiffTest {
						diffRefNames[id.Name] = true
					}
				} else {
					isaNonTestCallCounts[id.Name]++
				}
				return true
			})
			if !isTest {
				pos := fset.Position(fd.Pos())
				spec := ast.IsExported(fd.Name.Name) && (strings.HasSuffix(fd.Name.Name, "Spec") || returnsKernelSpec(fd))
				funcs[fd.Name.Name] = &fnDef{
					name:      fd.Name.Name,
					file:      rel,
					line:      pos.Line,
					isSpec:    spec,
					body:      fd.Body,
					refs:      refs,
					isGPUPost: isGPUPost,
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, 0, 0, 0, 0, err
	}

	// Collect external production seeds referencing isa.<Name>.
	extProdCounts := make(map[string]int)
	reachable := make(map[string]bool)
	var queue []string
	enqueue := func(name string) {
		if !reachable[name] {
			if _, ok := funcs[name]; ok {
				reachable[name] = true
				queue = append(queue, name)
			}
		}
	}

	// gpupost.go is executed directly from doctor / engine startup.
	for _, fd := range funcs {
		if fd.isGPUPost && ast.IsExported(fd.name) {
			enqueue(fd.name)
		}
	}

	for _, dir := range []string{"internal/engine", "internal/prefill", "internal/vision", "cmd"} {
		absDir := filepath.Join(repoRoot, dir)
		if _, statErr := os.Stat(absDir); statErr != nil {
			continue
		}
		walkErr := filepath.WalkDir(absDir, func(p string, d fs.DirEntry, wErr error) error {
			if wErr != nil {
				return wErr
			}
			if d.IsDir() || !strings.HasSuffix(d.Name(), ".go") || strings.HasSuffix(d.Name(), "_test.go") {
				return nil
			}
			f, parseErr := parser.ParseFile(fset, p, nil, 0)
			if parseErr != nil {
				return fmt.Errorf("parse %s: %w", p, parseErr)
			}
			ast.Inspect(f, func(n ast.Node) bool {
				sel, ok := n.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				pkgID, ok := sel.X.(*ast.Ident)
				if !ok || pkgID.Name != "isa" {
					return true
				}
				extProdCounts[sel.Sel.Name]++
				enqueue(sel.Sel.Name)
				return true
			})
			return nil
		})
		if walkErr != nil {
			return nil, 0, 0, 0, 0, walkErr
		}
	}

	// BFS over intra-isa references.
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		fd := funcs[cur]
		if fd == nil {
			continue
		}
		for ref := range fd.refs {
			enqueue(ref)
		}
	}

	for _, fd := range funcs {
		if !fd.isSpec {
			continue
		}
		total++
		prodReach := reachable[fd.name]
		tc := isaTestCallCounts[fd.name]
		cls := "prod"
		if !prodReach {
			if strings.HasSuffix(fd.name, "IRSpec") && diffRefNames[fd.name] {
				cls = "diff-ref"
				diffRef++
			} else if tc > 0 {
				cls = "test-only"
				testOnly++
			} else {
				cls = "dead"
				dead++
			}
		}
		// Subtract self reference? ast.Inspect ran on Body only, so refs in Body are calls/self-refs.
		specs = append(specs, ISASpecUsage{
			Name:           fd.name,
			File:           fd.file,
			Line:           fd.line,
			ProdReachable:  prodReach,
			ExtProdCalls:   extProdCounts[fd.name],
			ISACalls:       isaNonTestCallCounts[fd.name],
			TestCalls:      tc,
			Classification: cls,
		})
	}
	sort.Slice(specs, func(i, j int) bool {
		rank := func(c string) int {
			switch c {
			case "dead":
				return 0
			case "test-only":
				return 1
			case "diff-ref":
				return 2
			default:
				return 3
			}
		}
		ri, rj := rank(specs[i].Classification), rank(specs[j].Classification)
		if ri != rj {
			return ri < rj
		}
		return specs[i].Name < specs[j].Name
	})
	return specs, total, dead, testOnly, diffRef, nil
}

func isPtrHSAKernel(expr ast.Expr) bool {
	st, ok := expr.(*ast.StarExpr)
	if !ok {
		return false
	}
	sel, ok := st.X.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	id, ok := sel.X.(*ast.Ident)
	return ok && id.Name == "hsa" && sel.Sel.Name == "Kernel"
}

// scanUnusedKernelFields detects *hsa.Kernel struct fields in internal/engine and internal/vision
// that are only assigned, nil-checked, or destroyed without ever being used in dispatch/execution.
func scanUnusedKernelFields(repoRoot string) ([]UnusedKernelField, error) {
	fset := token.NewFileSet()
	var out []UnusedKernelField

	for _, relDir := range []string{"internal/engine", "internal/vision"} {
		absDir := filepath.Join(repoRoot, relDir)
		entries, err := os.ReadDir(absDir)
		if err != nil {
			continue
		}
		var files []*ast.File
		var fileRels []string
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			full := filepath.Join(absDir, ent.Name())
			f, parseErr := parser.ParseFile(fset, full, nil, 0)
			if parseErr != nil {
				return nil, fmt.Errorf("parse %s: %w", full, parseErr)
			}
			files = append(files, f)
			fileRels = append(fileRels, filepath.ToSlash(filepath.Join(relDir, ent.Name())))
		}

		type kfield struct {
			st    string
			name  string
			file  string
			line  int
			total int
			uses  int
		}
		fields := make(map[string]*kfield)
		for fi, f := range files {
			for _, decl := range f.Decls {
				gd, ok := decl.(*ast.GenDecl)
				if !ok || gd.Tok != token.TYPE {
					continue
				}
				for _, spec := range gd.Specs {
					ts, ok := spec.(*ast.TypeSpec)
					if !ok {
						continue
					}
					st, ok := ts.Type.(*ast.StructType)
					if !ok || st.Fields == nil {
						continue
					}
					for _, fl := range st.Fields.List {
						if !isPtrHSAKernel(fl.Type) {
							continue
						}
						for _, nm := range fl.Names {
							pos := fset.Position(nm.Pos())
							fields[nm.Name] = &kfield{
								st:   ts.Name.Name,
								name: nm.Name,
								file: fileRels[fi],
								line: pos.Line,
							}
						}
					}
				}
			}
		}

		if len(fields) == 0 {
			continue
		}

		// Mark selector occurrences inside non-use contexts (LHS assignment, nil check, Destroy slice/arg).
		for _, f := range files {
			ast.Inspect(f, func(n ast.Node) bool {
				switch node := n.(type) {
				case *ast.AssignStmt:
					for _, lhs := range node.Lhs {
						if sel, ok := lhs.(*ast.SelectorExpr); ok {
							if kf, ok := fields[sel.Sel.Name]; ok {
								kf.total++
								// Wait: do not count LHS as real use.
								_ = kf
							}
						}
					}
					for _, rhs := range node.Rhs {
						ast.Inspect(rhs, func(rn ast.Node) bool {
							if sel, ok := rn.(*ast.SelectorExpr); ok {
								if kf, ok := fields[sel.Sel.Name]; ok {
									kf.total++
									kf.uses++
								}
							}
							return true
						})
					}
					return false
				case *ast.BinaryExpr:
					if node.Op == token.EQL || node.Op == token.NEQ {
						isNilX := false
						isNilY := false
						if id, ok := node.X.(*ast.Ident); ok && id.Name == "nil" {
							isNilX = true
						}
						if id, ok := node.Y.(*ast.Ident); ok && id.Name == "nil" {
							isNilY = true
						}
						if isNilX || isNilY {
							if sel, ok := node.X.(*ast.SelectorExpr); ok {
								if kf, ok := fields[sel.Sel.Name]; ok {
									kf.total++
									return false
								}
							}
							if sel, ok := node.Y.(*ast.SelectorExpr); ok {
								if kf, ok := fields[sel.Sel.Name]; ok {
									kf.total++
									return false
								}
							}
						}
					}
				case *ast.CompositeLit:
					if arr, ok := node.Type.(*ast.ArrayType); ok && isPtrHSAKernel(arr.Elt) {
						// Slice literals of *hsa.Kernel are used for bulk DestroyKernel loops.
						for _, el := range node.Elts {
							if sel, ok := el.(*ast.SelectorExpr); ok {
								if kf, ok := fields[sel.Sel.Name]; ok {
									kf.total++
								}
							}
						}
						return false
					}
				case *ast.CallExpr:
					if fnSel, ok := node.Fun.(*ast.SelectorExpr); ok {
						fnName := fnSel.Sel.Name
						if fnName == "DestroyKernel" || fnName == "destroyKernel" {
							for _, arg := range node.Args {
								if sel, ok := arg.(*ast.SelectorExpr); ok {
									if kf, ok := fields[sel.Sel.Name]; ok {
										kf.total++
									}
								}
							}
							return false
						}
					}
				case *ast.SelectorExpr:
					if kf, ok := fields[node.Sel.Name]; ok {
						kf.total++
						kf.uses++
					}
				}
				return true
			})
		}

		for _, kf := range fields {
			if kf.uses == 0 {
				out = append(out, UnusedKernelField{
					Struct:        kf.st,
					Field:         kf.name,
					File:          kf.file,
					Line:          kf.line,
					TotalProdRefs: kf.total,
				})
			}
		}
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].File != out[j].File {
			return out[i].File < out[j].File
		}
		return out[i].Line < out[j].Line
	})
	return out, nil
}

// scanProdEnvVars collects all os.Getenv("<LITERAL>") calls across non-test Go files.
func scanProdEnvVars(repoRoot string) ([]ProdEnvUsage, int, error) {
	fset := token.NewFileSet()
	var list []ProdEnvUsage
	uniq := make(map[string]bool)

	err := filepath.WalkDir(repoRoot, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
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
		f, parseErr := parser.ParseFile(fset, p, nil, 0)
		if parseErr != nil {
			return fmt.Errorf("parse %s: %w", p, parseErr)
		}
		rel, _ := filepath.Rel(repoRoot, p)
		rel = filepath.ToSlash(rel)
		ast.Inspect(f, func(n ast.Node) bool {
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
			key, unqErr := strconv.Unquote(lit.Value)
			if unqErr != nil {
				return true
			}
			pos := fset.Position(ce.Pos())
			uniq[key] = true
			list = append(list, ProdEnvUsage{Name: key, File: rel, Line: pos.Line})
			return true
		})
		return nil
	})
	if err != nil {
		return nil, 0, err
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].Name != list[j].Name {
			return list[i].Name < list[j].Name
		}
		if list[i].File != list[j].File {
			return list[i].File < list[j].File
		}
		return list[i].Line < list[j].Line
	})
	return list, len(uniq), nil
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
	parkedPatterns := parseParkedPrimitives(filepath.Join(repoRoot, "docs", "rdna4-hardware-guide.md"))

	var report UnusedReport
	report.TotalMethods = len(methods)
	report.Methods = make([]MethodUsage, 0, len(methods))
	for _, name := range methods {
		ip := isaProd[name]
		rp := irProd[name]
		it := isaTest[name]
		tot := ip + rp
		parked := tot == 0 && isParkedMethod(name, parkedPatterns)
		if tot == 0 {
			report.ZeroProdCount++
			if parked {
				report.ParkedCount++
			}
		} else if tot <= 3 {
			report.LowProdCount++
		}
		report.Methods = append(report.Methods, MethodUsage{
			Name:         name,
			ISAProdCalls: ip,
			IRProdCalls:  rp,
			ISATestCalls: it,
			ProdTotal:    tot,
			Parked:       parked,
		})
	}
	sort.Slice(report.Methods, func(i, j int) bool {
		if report.Methods[i].ProdTotal != report.Methods[j].ProdTotal {
			return report.Methods[i].ProdTotal < report.Methods[j].ProdTotal
		}
		return report.Methods[i].Name < report.Methods[j].Name
	})

	// Layer 2a: ISA *Spec transitive reachability
	specs, totalSpecs, deadSpecs, testOnlySpecs, diffRefSpecs, err := scanISASpecs(repoRoot)
	if err != nil {
		return UnusedReport{}, err
	}
	report.TotalISASpecs = totalSpecs
	report.DeadISASpecCount = deadSpecs
	report.TestOnlyISASpecs = testOnlySpecs
	report.DiffRefISASpecs = diffRefSpecs
	report.ISASpecs = specs

	// Layer 2b: Unused *hsa.Kernel struct fields
	unusedKFields, err := scanUnusedKernelFields(repoRoot)
	if err != nil {
		return UnusedReport{}, err
	}
	report.UnusedKernelFields = unusedKFields

	// Layer 3: Production os.Getenv inventory
	envList, uniqEnv, err := scanProdEnvVars(repoRoot)
	if err != nil {
		return UnusedReport{}, err
	}
	report.ProdEnvVars = envList
	report.UniqueProdEnvCount = uniqEnv

	return report, nil
}
