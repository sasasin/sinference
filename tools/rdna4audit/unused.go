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
	TotalMethods       int                 `json:"total_methods"`
	ZeroProdCount      int                 `json:"zero_prod_count"`
	ParkedCount        int                 `json:"parked_count"`
	LowProdCount       int                 `json:"low_prod_count"` // 1..3 prod calls
	Methods            []MethodUsage       `json:"methods"`
	TotalISASpecs      int                 `json:"total_isa_specs,omitempty"`
	DeadISASpecCount   int                 `json:"dead_isa_spec_count,omitempty"`
	TestOnlyISASpecs   int                 `json:"test_only_isa_specs,omitempty"`
	DiffRefISASpecs    int                 `json:"diff_ref_isa_specs,omitempty"`
	ISASpecs           []ISASpecUsage      `json:"isa_specs,omitempty"`
	UnusedKernelFields []UnusedKernelField `json:"unused_kernel_fields,omitempty"`
	ProdEnvVars        []ProdEnvUsage      `json:"prod_env_vars,omitempty"`
	UniqueProdEnvCount int                 `json:"unique_prod_env_count,omitempty"`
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

func listGoFilesOrSingle(pathOrDir string) ([]string, error) {
	info, err := os.Stat(pathOrDir)
	if err != nil {
		return nil, fmt.Errorf("stat %s: %w", pathOrDir, err)
	}
	if !info.IsDir() {
		return []string{pathOrDir}, nil
	}
	entries, err := os.ReadDir(pathOrDir)
	if err != nil {
		return nil, fmt.Errorf("readdir %s: %w", pathOrDir, err)
	}
	var files []string
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
			continue
		}
		files = append(files, filepath.Join(pathOrDir, ent.Name()))
	}
	return files, nil
}

func collectAsmMethodsFromFile(fset *token.FileSet, filePath string, seen map[string]bool) ([]string, error) {
	f, err := parser.ParseFile(fset, filePath, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", filePath, err)
	}
	var out []string
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Recv == nil || len(fd.Recv.List) == 0 {
			continue
		}
		se, ok := fd.Recv.List[0].Type.(*ast.StarExpr)
		if !ok {
			continue
		}
		if id, ok := se.X.(*ast.Ident); !ok || id.Name != "Asm" {
			continue
		}
		name := fd.Name.Name
		if isISAMethodName(name) && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	return out, nil
}

func extractAsmMethods(pathOrDir string) ([]string, error) {
	files, err := listGoFilesOrSingle(pathOrDir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	seen := make(map[string]bool)
	var methods []string
	for _, filePath := range files {
		found, err := collectAsmMethodsFromFile(fset, filePath, seen)
		if err != nil {
			return nil, err
		}
		methods = append(methods, found...)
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
func parseParkedRow(line string) []string {
	cols := strings.Split(line, "|")
	if len(cols) < 3 {
		return nil
	}
	matches := reBacktickToken.FindAllStringSubmatch(cols[1], -1)
	var out []string
	prefix := ""
	for _, m := range matches {
		tok := strings.TrimSpace(m[1])
		if tok == "" || strings.Contains(tok, " ") || strings.HasPrefix(tok, "hsa_") || strings.HasPrefix(tok, "PACKET3_") || strings.HasPrefix(tok, "0x") {
			continue
		}
		if len(tok) <= 4 && (strings.HasPrefix(tok, "B") || strings.HasPrefix(tok, "I") || strings.HasPrefix(tok, "U")) && prefix != "" {
			out = append(out, prefix+tok)
			continue
		}
		out = append(out, tok)
		if idx := strings.LastIndex(tok, "B"); idx > 0 {
			prefix = tok[:idx]
		} else {
			prefix = ""
		}
	}
	return out
}

func parseParkedPrimitives(guidePath string) []string {
	raw, err := os.ReadFile(guidePath)
	if err != nil {
		return nil
	}
	inSecC := false
	var patterns []string
	for _, line := range strings.Split(string(raw), "\n") {
		trim := strings.TrimSpace(line)
		if strings.HasPrefix(trim, "### C.") {
			inSecC = true
			continue
		}
		if inSecC && strings.HasPrefix(trim, "#") {
			break
		}
		if !inSecC || !strings.HasPrefix(trim, "|") || strings.HasPrefix(trim, "|---") || strings.Contains(trim, "プリミティブ") {
			continue
		}
		patterns = append(patterns, parseParkedRow(trim)...)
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

type isaFnDef struct {
	name      string
	file      string
	line      int
	isSpec    bool
	body      *ast.BlockStmt
	refs      map[string]bool
	isGPUPost bool
}

type isaScanIndex struct {
	funcs      map[string]*isaFnDef
	nonTestCnt map[string]int
	testCnt    map[string]int
	diffRefs   map[string]bool
}

func indexISAPackage(repoRoot string, fset *token.FileSet) (isaScanIndex, error) {
	idx := isaScanIndex{
		funcs:      make(map[string]*isaFnDef),
		nonTestCnt: make(map[string]int),
		testCnt:    make(map[string]int),
		diffRefs:   make(map[string]bool),
	}
	isaDir := filepath.Join(repoRoot, "internal", "isa")
	err := filepath.WalkDir(isaDir, func(p string, d fs.DirEntry, walkErr error) error {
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
		idx.recordFile(fset, f, filepath.ToSlash(rel), d.Name())
		return nil
	})
	return idx, err
}

func (idx *isaScanIndex) recordFile(fset *token.FileSet, f *ast.File, rel, base string) {
	isTest := strings.HasSuffix(base, "_test.go")
	isDiffTest := isTest && strings.Contains(base, "_diff_test.go")
	isGPUPost := base == "gpupost.go"
	for _, decl := range f.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Recv != nil || fd.Body == nil {
			continue
		}
		refs := idx.collectRefs(fd.Body, isTest, isDiffTest)
		if isTest {
			continue
		}
		spec := ast.IsExported(fd.Name.Name) && (strings.HasSuffix(fd.Name.Name, "Spec") || returnsKernelSpec(fd))
		idx.funcs[fd.Name.Name] = &isaFnDef{
			name:      fd.Name.Name,
			file:      rel,
			line:      fset.Position(fd.Pos()).Line,
			isSpec:    spec,
			body:      fd.Body,
			refs:      refs,
			isGPUPost: isGPUPost,
		}
	}
}

func (idx *isaScanIndex) collectRefs(body *ast.BlockStmt, isTest, isDiffTest bool) map[string]bool {
	refs := make(map[string]bool)
	ast.Inspect(body, func(n ast.Node) bool {
		id, ok := n.(*ast.Ident)
		if !ok {
			return true
		}
		refs[id.Name] = true
		if isTest {
			idx.testCnt[id.Name]++
			if isDiffTest {
				idx.diffRefs[id.Name] = true
			}
			return true
		}
		idx.nonTestCnt[id.Name]++
		return true
	})
	return refs
}

func collectExternalISACalls(repoRoot string, fset *token.FileSet) (map[string]int, error) {
	extCounts := make(map[string]int)
	for _, dir := range []string{"internal/engine", "internal/prefill", "internal/vision", "cmd"} {
		absDir := filepath.Join(repoRoot, dir)
		if _, statErr := os.Stat(absDir); statErr != nil {
			continue
		}
		err := filepath.WalkDir(absDir, func(p string, d fs.DirEntry, wErr error) error {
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
				if pkgID, ok := sel.X.(*ast.Ident); ok && pkgID.Name == "isa" {
					extCounts[sel.Sel.Name]++
				}
				return true
			})
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	return extCounts, nil
}

func computeISAReachable(funcs map[string]*isaFnDef, extCounts map[string]int) map[string]bool {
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
	for _, fd := range funcs {
		if fd.isGPUPost && ast.IsExported(fd.name) {
			enqueue(fd.name)
		}
	}
	for name := range extCounts {
		enqueue(name)
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if fd := funcs[cur]; fd != nil {
			for ref := range fd.refs {
				enqueue(ref)
			}
		}
	}
	return reachable
}

func specClassRank(c string) int {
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

// scanISASpecs computes transitive production reachability for all KernelSpec builders in internal/isa.
func scanISASpecs(repoRoot string) (specs []ISASpecUsage, total, dead, testOnly, diffRef int, err error) {
	fset := token.NewFileSet()
	idx, err := indexISAPackage(repoRoot, fset)
	if err != nil {
		return nil, 0, 0, 0, 0, err
	}
	extCounts, err := collectExternalISACalls(repoRoot, fset)
	if err != nil {
		return nil, 0, 0, 0, 0, err
	}
	reachable := computeISAReachable(idx.funcs, extCounts)
	for _, fd := range idx.funcs {
		if !fd.isSpec {
			continue
		}
		total++
		prodReach := reachable[fd.name]
		tc := idx.testCnt[fd.name]
		cls := "prod"
		if !prodReach {
			switch {
			case strings.HasSuffix(fd.name, "IRSpec") && idx.diffRefs[fd.name]:
				cls, diffRef = "diff-ref", diffRef+1
			case tc > 0:
				cls, testOnly = "test-only", testOnly+1
			default:
				cls, dead = "dead", dead+1
			}
		}
		specs = append(specs, ISASpecUsage{
			Name:           fd.name,
			File:           fd.file,
			Line:           fd.line,
			ProdReachable:  prodReach,
			ExtProdCalls:   extCounts[fd.name],
			ISACalls:       idx.nonTestCnt[fd.name],
			TestCalls:      tc,
			Classification: cls,
		})
	}
	sort.Slice(specs, func(i, j int) bool {
		ri, rj := specClassRank(specs[i].Classification), specClassRank(specs[j].Classification)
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

type kfieldRef struct {
	st    string
	name  string
	file  string
	line  int
	total int
	uses  int
}

func collectKernelFields(fset *token.FileSet, files []*ast.File, fileRels []string) map[string]*kfieldRef {
	fields := make(map[string]*kfieldRef)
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
				addStructKernelFields(fset, fields, ts.Name.Name, fileRels[fi], st)
			}
		}
	}
	return fields
}

func addStructKernelFields(fset *token.FileSet, fields map[string]*kfieldRef, stName, rel string, st *ast.StructType) {
	for _, fl := range st.Fields.List {
		if !isPtrHSAKernel(fl.Type) {
			continue
		}
		for _, nm := range fl.Names {
			fields[nm.Name] = &kfieldRef{
				st:   stName,
				name: nm.Name,
				file: rel,
				line: fset.Position(nm.Pos()).Line,
			}
		}
	}
}

func countKernelFieldRefs(files []*ast.File, fields map[string]*kfieldRef) {
	for _, f := range files {
		ast.Inspect(f, func(n ast.Node) bool {
			return visitKernelFieldNode(n, fields)
		})
	}
}

func visitKernelFieldNode(n ast.Node, fields map[string]*kfieldRef) bool {
	switch node := n.(type) {
	case *ast.AssignStmt:
		markAssignKernelFields(node, fields)
		return false
	case *ast.BinaryExpr:
		return !markNilCheckKernelField(node, fields)
	case *ast.CompositeLit:
		return !markDestroySliceKernelFields(node, fields)
	case *ast.CallExpr:
		return !markDestroyCallKernelFields(node, fields)
	case *ast.SelectorExpr:
		if kf, ok := fields[node.Sel.Name]; ok {
			kf.total++
			kf.uses++
		}
	}
	return true
}

func markAssignKernelFields(node *ast.AssignStmt, fields map[string]*kfieldRef) {
	for _, lhs := range node.Lhs {
		if sel, ok := lhs.(*ast.SelectorExpr); ok {
			if kf, ok := fields[sel.Sel.Name]; ok {
				kf.total++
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
}

func isNilIdent(e ast.Expr) bool {
	id, ok := e.(*ast.Ident)
	return ok && id.Name == "nil"
}

func markNilCheckKernelField(node *ast.BinaryExpr, fields map[string]*kfieldRef) bool {
	if (node.Op != token.EQL && node.Op != token.NEQ) || (!isNilIdent(node.X) && !isNilIdent(node.Y)) {
		return false
	}
	for _, side := range []ast.Expr{node.X, node.Y} {
		if sel, ok := side.(*ast.SelectorExpr); ok {
			if kf, ok := fields[sel.Sel.Name]; ok {
				kf.total++
				return true
			}
		}
	}
	return false
}

func markDestroySliceKernelFields(node *ast.CompositeLit, fields map[string]*kfieldRef) bool {
	arr, ok := node.Type.(*ast.ArrayType)
	if !ok || !isPtrHSAKernel(arr.Elt) {
		return false
	}
	for _, el := range node.Elts {
		if sel, ok := el.(*ast.SelectorExpr); ok {
			if kf, ok := fields[sel.Sel.Name]; ok {
				kf.total++
			}
		}
	}
	return true
}

func markDestroyCallKernelFields(node *ast.CallExpr, fields map[string]*kfieldRef) bool {
	fnSel, ok := node.Fun.(*ast.SelectorExpr)
	if !ok || (fnSel.Sel.Name != "DestroyKernel" && fnSel.Sel.Name != "destroyKernel") {
		return false
	}
	for _, arg := range node.Args {
		if sel, ok := arg.(*ast.SelectorExpr); ok {
			if kf, ok := fields[sel.Sel.Name]; ok {
				kf.total++
			}
		}
	}
	return true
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
		fields := collectKernelFields(fset, files, fileRels)
		if len(fields) == 0 {
			continue
		}
		countKernelFieldRefs(files, fields)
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

func extractOSGetenvLiteral(n ast.Node) (string, bool) {
	ce, ok := n.(*ast.CallExpr)
	if !ok || len(ce.Args) != 1 {
		return "", false
	}
	sel, ok := ce.Fun.(*ast.SelectorExpr)
	if !ok || sel.Sel.Name != "Getenv" {
		return "", false
	}
	if id, ok := sel.X.(*ast.Ident); !ok || id.Name != "os" {
		return "", false
	}
	lit, ok := ce.Args[0].(*ast.BasicLit)
	if !ok || lit.Kind != token.STRING {
		return "", false
	}
	key, err := strconv.Unquote(lit.Value)
	return key, err == nil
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
			if d.Name() == ".git" || d.Name() == "verifylogs" || d.Name() == "models" {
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
			if key, ok := extractOSGetenvLiteral(n); ok {
				uniq[key] = true
				list = append(list, ProdEnvUsage{Name: key, File: rel, Line: fset.Position(n.Pos()).Line})
			}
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
	asmPath := filepath.Join(repoRoot, "internal", "rdna4")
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
