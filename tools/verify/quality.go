package main

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type funcMetrics struct {
	Key    string
	File   string
	Line   int
	Lines  int
	Cyclo  int
	Cognit int
	Depth  int
	Params int
}

type qualitySnapshot struct {
	FileLines map[string]int
	Funcs     map[string]funcMetrics
}

func countFuncParams(fl *ast.FieldList) int {
	if fl == nil {
		return 0
	}
	n := 0
	for _, f := range fl.List {
		if len(f.Names) == 0 {
			n++
		} else {
			n += len(f.Names)
		}
	}
	return n
}

func funcDeclKey(fset *token.FileSet, rel string, decl *ast.FuncDecl) string {
	name := decl.Name.Name
	if decl.Recv != nil && len(decl.Recv.List) > 0 {
		var buf bytes.Buffer
		_ = format.Node(&buf, fset, decl.Recv.List[0].Type)
		name = "(" + buf.String() + ")." + name
	}
	return rel + "::" + name
}

func calcLogicOps(expr ast.Expr) (cycloAdd, cognitAdd int) {
	var walk func(e ast.Expr, prevOp token.Token)
	walk = func(e ast.Expr, prevOp token.Token) {
		be, ok := e.(*ast.BinaryExpr)
		if !ok {
			if pe, ok := e.(*ast.ParenExpr); ok {
				walk(pe.X, prevOp)
			}
			return
		}
		if be.Op == token.LAND || be.Op == token.LOR {
			cycloAdd++
			if be.Op != prevOp {
				cognitAdd++
			}
			walk(be.X, be.Op)
			walk(be.Y, be.Op)
			return
		}
		walk(be.X, token.ILLEGAL)
		walk(be.Y, token.ILLEGAL)
	}
	walk(expr, token.ILLEGAL)
	return cycloAdd, cognitAdd
}

func calcFuncMetrics(fset *token.FileSet, rel string, decl *ast.FuncDecl) funcMetrics {
	start := fset.Position(decl.Pos()).Line
	end := fset.Position(decl.End()).Line
	m := funcMetrics{
		Key:    funcDeclKey(fset, rel, decl),
		File:   rel,
		Line:   start,
		Lines:  end - start + 1,
		Cyclo:  1,
		Params: countFuncParams(decl.Type.Params),
	}
	if decl.Body == nil {
		return m
	}

	var walk func(n ast.Node, nest int)
	walk = func(n ast.Node, nest int) {
		if n == nil {
			return
		}
		if walkControlNode(n, nest, &m, walk) {
			return
		}
		ast.Inspect(n, func(child ast.Node) bool {
			if child == n || child == nil {
				return true
			}
			walk(child, nest)
			return false
		})
	}
	walk(decl.Body, 0)
	return m
}

func bumpDepth(m *funcMetrics, depth int) {
	if depth > m.Depth {
		m.Depth = depth
	}
}

func addCondOps(cond ast.Expr, m *funcMetrics) {
	if cond == nil {
		return
	}
	cy, co := calcLogicOps(cond)
	m.Cyclo += cy
	m.Cognit += co
}

func walkControlNode(n ast.Node, nest int, m *funcMetrics, walk func(ast.Node, int)) bool {
	switch x := n.(type) {
	case *ast.IfStmt:
		m.Cyclo++
		m.Cognit += 1 + nest
		addCondOps(x.Cond, m)
		if x.Init != nil {
			walk(x.Init, nest)
		}
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		walkElse(x.Else, nest, m, walk)
		return true
	case *ast.ForStmt:
		m.Cyclo++
		m.Cognit += 1 + nest
		addCondOps(x.Cond, m)
		if x.Init != nil {
			walk(x.Init, nest)
		}
		if x.Post != nil {
			walk(x.Post, nest)
		}
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		return true
	case *ast.RangeStmt:
		m.Cyclo++
		m.Cognit += 1 + nest
		walk(x.X, nest)
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		return true
	case *ast.SwitchStmt:
		m.Cognit += 1 + nest
		if x.Init != nil {
			walk(x.Init, nest)
		}
		addCondOps(x.Tag, m)
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		return true
	case *ast.TypeSwitchStmt:
		m.Cognit += 1 + nest
		if x.Init != nil {
			walk(x.Init, nest)
		}
		walk(x.Assign, nest)
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		return true
	case *ast.SelectStmt:
		m.Cognit += 1 + nest
		bumpDepth(m, nest+1)
		walk(x.Body, nest+1)
		return true
	case *ast.CaseClause:
		if x.List != nil {
			m.Cyclo++
		}
	case *ast.CommClause:
		if x.Comm != nil {
			m.Cyclo++
		}
	case *ast.BranchStmt:
		if x.Tok == token.GOTO || x.Label != nil {
			m.Cognit++
		}
	case *ast.BinaryExpr:
		if x.Op == token.LAND || x.Op == token.LOR {
			cy, co := calcLogicOps(x)
			m.Cyclo += cy
			m.Cognit += co
			return true
		}
	case *ast.FuncLit:
		walk(x.Body, nest+1)
		return true
	}
	return false
}

func walkElse(elseStmt ast.Stmt, nest int, m *funcMetrics, walk func(ast.Node, int)) {
	if elseStmt == nil {
		return
	}
	if elif, ok := elseStmt.(*ast.IfStmt); ok {
		m.Cyclo++
		m.Cognit++ // else-if adds +1 without nesting penalty
		addCondOps(elif.Cond, m)
		if elif.Init != nil {
			walk(elif.Init, nest)
		}
		bumpDepth(m, nest+1)
		walk(elif.Body, nest+1)
		walkElse(elif.Else, nest, m, walk)
		return
	}
	m.Cognit++
	bumpDepth(m, nest+1)
	walk(elseStmt, nest+1)
}

func shouldSkipQualityDir(name string) bool {
	return name == ".git" || name == "verifylogs" || name == "models"
}

func collectFileSnapshot(root, path string, fset *token.FileSet, snap *qualitySnapshot) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		rel = path
	}
	rel = filepath.ToSlash(rel)
	snap.FileLines[rel] = bytes.Count(raw, []byte{'\n'}) + 1

	file, err := parser.ParseFile(fset, path, raw, 0)
	if err != nil {
		return fmt.Errorf("parse %s: %w", rel, err)
	}
	for _, decl := range file.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Body == nil {
			continue
		}
		fm := calcFuncMetrics(fset, rel, fd)
		if prev, exists := snap.Funcs[fm.Key]; exists {
			// Multiple init() declarations in one file keep worst metrics per metric.
			fm.Lines = max(fm.Lines, prev.Lines)
			fm.Cyclo = max(fm.Cyclo, prev.Cyclo)
			fm.Cognit = max(fm.Cognit, prev.Cognit)
			fm.Depth = max(fm.Depth, prev.Depth)
			fm.Params = max(fm.Params, prev.Params)
		}
		snap.Funcs[fm.Key] = fm
	}
	return nil
}

func collectQualitySnapshot(root string) (qualitySnapshot, error) {
	snap := qualitySnapshot{
		FileLines: make(map[string]int),
		Funcs:     make(map[string]funcMetrics),
	}
	fset := token.NewFileSet()
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipQualityDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}
		return collectFileSnapshot(root, path, fset, &snap)
	})
	if err != nil {
		return qualitySnapshot{}, err
	}
	return snap, nil
}

func exceedsFuncLimits(fm funcMetrics) bool {
	return fm.Lines > MaxFuncLines ||
		fm.Cyclo > MaxCyclo ||
		fm.Cognit > MaxCognit ||
		fm.Depth > MaxNestDepth ||
		fm.Params > MaxParams
}

func checkStructuralLimits(root string) ([]string, error) {
	snap, err := collectQualitySnapshot(root)
	if err != nil {
		return nil, err
	}
	violations := checkFileLineLimits(snap.FileLines)
	violations = append(violations, checkFuncQualityLimits(snap.Funcs)...)
	sort.Strings(violations)
	return violations, nil
}

func checkFileLineLimits(fileLines map[string]int) []string {
	var violations []string
	for rel, lines := range fileLines {
		if lines > MaxFileLines {
			violations = append(violations, fmt.Sprintf("%s: file lines %d > %d", rel, lines, MaxFileLines))
		}
	}
	return violations
}

func checkFuncQualityLimits(funcs map[string]funcMetrics) []string {
	var violations []string
	for key, fm := range funcs {
		if exceedsFuncLimits(fm) {
			violations = append(violations, fmt.Sprintf(
				"%s:%d: %s exceeds target (L=%d/%d C=%d/%d Co=%d/%d D=%d/%d P=%d/%d)",
				fm.File, fm.Line, key,
				fm.Lines, MaxFuncLines, fm.Cyclo, MaxCyclo, fm.Cognit, MaxCognit, fm.Depth, MaxNestDepth, fm.Params, MaxParams,
			))
		}
	}
	return violations
}

type golangciExclRule struct {
	path    string
	linters []string
}

type golangciConfigSummary struct {
	enabled map[string]bool
	rules   []golangciExclRule
	errors  []string
}

func parseGolangciConfig(raw string) golangciConfigSummary {
	sum := golangciConfigSummary{enabled: make(map[string]bool)}
	section, sub, exclSub := "", "", ""
	inRuleLinters := false
	for _, rawLine := range strings.Split(raw, "\n") {
		line := strings.Split(rawLine, "#")[0]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " \t"))
		if indent == 0 {
			section, sub, exclSub, inRuleLinters = strings.TrimSuffix(trimmed, ":"), "", "", false
			continue
		}
		if section != "linters" {
			continue
		}
		if indent == 2 {
			sub, exclSub, inRuleLinters = strings.TrimSuffix(trimmed, ":"), "", false
			continue
		}
		parseGolangciLintersItem(trimmed, indent, sub, &exclSub, &inRuleLinters, &sum)
	}
	return sum
}

func parseGolangciLintersItem(trimmed string, indent int, sub string, exclSub *string, inRuleLinters *bool, sum *golangciConfigSummary) {
	if sub == "enable" {
		if strings.HasPrefix(trimmed, "- ") {
			sum.enabled[strings.TrimSpace(strings.TrimPrefix(trimmed, "- "))] = true
		}
		return
	}
	if sub != "exclusions" {
		return
	}
	if indent == 4 {
		key := strings.TrimSuffix(trimmed, ":")
		*exclSub = key
		*inRuleLinters = false
		if key == "presets" || key == "paths" || key == "paths-except" || strings.HasPrefix(trimmed, "presets:") || strings.HasPrefix(trimmed, "paths:") || strings.HasPrefix(trimmed, "paths-except:") {
			sum.errors = append(sum.errors, fmt.Sprintf(".golangci.yml: disallowed exclusions key %q", key))
		}
		return
	}
	if *exclSub != "rules" {
		return
	}
	parseGolangciExclRuleLine(trimmed, inRuleLinters, sum)
}

func parseGolangciExclRuleLine(trimmed string, inRuleLinters *bool, sum *golangciConfigSummary) {
	if strings.HasPrefix(trimmed, "- ") {
		rest := strings.TrimSpace(strings.TrimPrefix(trimmed, "- "))
		if *inRuleLinters && !strings.HasPrefix(rest, "path:") && !strings.HasPrefix(rest, "linters:") {
			idx := len(sum.rules) - 1
			sum.rules[idx].linters = append(sum.rules[idx].linters, strings.Trim(rest, `"'`))
			return
		}
		sum.rules = append(sum.rules, golangciExclRule{})
		*inRuleLinters = false
		trimmed = rest
	}
	if len(sum.rules) == 0 {
		sum.errors = append(sum.errors, fmt.Sprintf(".golangci.yml: unexpected exclusion entry %q", trimmed))
		return
	}
	cur := &sum.rules[len(sum.rules)-1]
	if strings.HasPrefix(trimmed, "path:") {
		cur.path = strings.Trim(strings.TrimSpace(strings.TrimPrefix(trimmed, "path:")), `"'`)
		*inRuleLinters = false
		return
	}
	if trimmed == "linters:" {
		*inRuleLinters = true
		return
	}
	sum.errors = append(sum.errors, fmt.Sprintf(".golangci.yml: disallowed exclusion rule clause %q", trimmed))
}

func checkGolangciConfig(root string) ([]string, error) {
	raw, err := os.ReadFile(filepath.Join(root, ".golangci.yml"))
	if err != nil {
		return nil, err
	}
	sum := parseGolangciConfig(string(raw))
	violations := append([]string(nil), sum.errors...)
	reqStructural := []string{"funlen", "gocyclo", "gocognit", "nestif"}
	allowedTestOnly := map[string]bool{"funlen": true, "gocyclo": true, "gocognit": true, "nestif": true}
	for _, name := range reqStructural {
		if !sum.enabled[name] {
			violations = append(violations, fmt.Sprintf(".golangci.yml: missing required structural linter %q", name))
		}
	}
	for i, rule := range sum.rules {
		if rule.path != `_test\.go` {
			violations = append(violations, fmt.Sprintf(".golangci.yml: exclusion rule #%d targets %q (only _test\\.go allowed)", i+1, rule.path))
		}
		if len(rule.linters) == 0 {
			violations = append(violations, fmt.Sprintf(".golangci.yml: exclusion rule #%d has empty linters list", i+1))
		}
		for _, l := range rule.linters {
			if !allowedTestOnly[l] {
				violations = append(violations, fmt.Sprintf(".golangci.yml: exclusion rule #%d excludes disallowed linter %q", i+1, l))
			}
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func findNolintViolations(root string) ([]string, error) {
	fset := token.NewFileSet()
	var violations []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipQualityDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		file, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
		if err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		for _, cg := range file.Comments {
			for _, c := range cg.List {
				trimmed := strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(c.Text, "//"), "/*"))
				if strings.HasPrefix(trimmed, "nolint") {
					pos := fset.Position(c.Pos())
					violations = append(violations, fmt.Sprintf("%s:%d: disallowed nolint directive", rel, pos.Line))
				}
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

func scanFileFmtPrints(root, path string, fset *token.FileSet) ([]string, error) {
	file, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		rel = path
	}
	rel = filepath.ToSlash(rel)
	var hits []string
	ast.Inspect(file, func(n ast.Node) bool {
		ce, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := ce.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		pkg, ok := sel.X.(*ast.Ident)
		if ok && pkg.Name == "fmt" && strings.HasPrefix(sel.Sel.Name, "Print") {
			pos := fset.Position(ce.Pos())
			hits = append(hits, fmt.Sprintf("%s:%d: disallowed fmt.%s in internal/", rel, pos.Line, sel.Sel.Name))
		}
		return true
	})
	return hits, nil
}

func findInternalFmtPrintViolations(root string) ([]string, error) {
	internalRoot := filepath.Join(root, "internal")
	if _, err := os.Stat(internalRoot); os.IsNotExist(err) {
		return nil, nil
	}
	fset := token.NewFileSet()
	var violations []string
	err := filepath.WalkDir(internalRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipQualityDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}
		hits, err := scanFileFmtPrints(root, path, fset)
		if err != nil {
			return err
		}
		violations = append(violations, hits...)
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(violations)
	return violations, nil
}
