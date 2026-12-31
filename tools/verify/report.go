package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Metric represents a normalized benchmark measurement suitable for summary tables and diffs.
type Metric struct {
	Key            string
	Value          float64
	Unit           string
	HigherIsBetter bool
}

// FatalSignalHit records a runtime fatal error or OS crash signal found in a step log.
type FatalSignalHit struct {
	StepID  string
	Reason  string
	Signal  string
	Frame   string
	Summary string
}

// HealthSummary aggregates pass/fail and runtime safety indicators across a run.
type HealthSummary struct {
	PassSteps       int
	FailSteps       int
	CoherencePass   int
	CoherenceFail   int
	WorkerErrorsMax int
	OverflowCount   int
	FatalCount      int
	FatalSignals    []FatalSignalHit
	HasMinFreeVRAM  bool
	MinFreeVRAMMiB  int
}

// GPUProfBlock captures one `=== GPU Profile:` header and its top kernels.
type GPUProfBlock struct {
	StepID     string
	Title      string
	WallMS     float64
	GPUSumMS   float64
	GPUWallPct float64
	CBs        int
	Barriers   int
	Overflow   bool
	TopKernels []GPUKernelRow
}

// GPUKernelRow represents one aggregated kernel entry in a GPUProfiler summary.
type GPUKernelRow struct {
	Name   string
	Calls  int
	GPUMS  float64
	Share  string
	AvgUS  float64
	AvgWGs int
}

// GateHighlight holds concise pass evidence extracted from a gate log.
type GateHighlight struct {
	StepMeta
	Detail string
}

// ParsedRun holds everything extracted from meta.json and step logs.
type ParsedRun struct {
	Meta       RunMeta
	Health     HealthSummary
	Gates      []GateHighlight
	Metrics    []Metric
	GPUProfs   []GPUProfBlock
	metricByID map[string]Metric
}

var (
	rePhase8Prefill = regexp.MustCompile(`\[CLEAN\]\s+Prefill\s+(\d+)\s+tok:\s+([0-9.]+)\s+ms\s+->\s+([0-9.]+)\s+tok/s`)
	rePhase8Decode  = regexp.MustCompile(`\[CLEAN\]\s+(.+?)\s+\|\s+\d+\s+tok in\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s`)
	reStartup       = regexp.MustCompile(`\[Prefill\s+(\d+)\s+tok\]\s+pf=\s*[0-9.]+ms\s+\(\s*([0-9.]+)\s+t/s\).*TTFT=\s*([0-9.]+)ms\s+\(\s*([0-9.]+)\s+t/s\)`)
	rePiSuite1      = regexp.MustCompile(`\[Suite1\s+(.+?)\s*\]\s+\d+\s+tok in\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s`)
	rePiSuite2      = regexp.MustCompile(`\[Suite2\s+Prefill\s+(\d+)\s+tok\]\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s`)
	rePiSummary     = regexp.MustCompile(`\[SUMMARY\].*pi_0_to_190K:\s+Prefill=\d+\s+new tok in\s+[0-9.]+s\s+\(([0-9.]+)\s+tok/s\),\s+Decode=\d+\s+tok in\s+[0-9.]+s\s+\(([0-9.]+)\s+tok/s\)`)
	reIssue17       = regexp.MustCompile(`\[CLEAN\s+(\S+)\s+\d+K\+\s*\d+K\]\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s`)
	reIssue18T1     = regexp.MustCompile(`\[T=1\s+(\S+)\s+pos=\s*\d+\]\s+CLEAN:\s+([0-9.]+)\s+tok/s`)
	reIssue18Spec   = regexp.MustCompile(`\[SPEC\s+(\S+)\s+pos=\s*\d+\]\s+CLEAN:\s+([0-9.]+)\s+tok/s`)
	reBenchyRow     = regexp.MustCompile(`\|\s*Qwen3\.8-Flash-Next[^|]*\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*±`)
	reAIPerfExec    = regexp.MustCompile(`\[Issue63 Exec\].*--artifact-dir\s+\S+/out_([A-Za-z0-9_]+)`)
	reAIPerfMetric  = regexp.MustCompile(`│\s*(Output Token Throughput Per User|E2E Output Token Throughput \(tokens/sec/user\)|Inter Token Latency \(ms\)|Time to First Token \(ms\))\s*│\s*([0-9,]+\.[0-9]+)`)
	reWorkerErrors  = regexp.MustCompile(`worker_errors=(\d+)`)
	reFreeVRAM      = regexp.MustCompile(`(?:freeVRAM|vramFree|vFree)=(\d+)MiB`)
	reFatalError    = regexp.MustCompile(`^fatal error:\s*(.+)$`)
	reSignalCrash   = regexp.MustCompile(`^\[signal\s+(SIG[A-Z0-9]+):[^\]]*\]`)
	reGPUProfTitle  = regexp.MustCompile(`=== GPU Profile:\s*(.+?)\s*===`)
	reGPUProfStats  = regexp.MustCompile(`Wall=([0-9.]+)\s+ms\s+\|\s+GPU_DispatchSum=([0-9.]+)\s+ms\s+\|.*GPU/Wall=([0-9.]+)%\s+\|\s+CBs=(\d+)\s+\|\s+Barriers=(\d+)\s+\|\s+Overflow=(true|false)`)
	reGPUKernelRow  = regexp.MustCompile(`^(\S+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+%)\s+([0-9.]+)\s+[0-9.]+\s+[0-9.]+\s+(\d+)$`)
)

// ParseRun reads meta.json and all step logs in runDir into a structured summary.
func ParseRun(runDir string) (*ParsedRun, error) {
	meta, err := loadMeta(runDir)
	if err != nil {
		return nil, err
	}
	pr := &ParsedRun{
		Meta:       meta,
		metricByID: make(map[string]Metric),
	}
	for _, sm := range meta.Steps {
		if sm.Status == "PASS" {
			pr.Health.PassSteps++
		} else {
			pr.Health.FailSteps++
		}
		logPath := filepath.Join(runDir, sm.LogFile)
		raw, err := os.ReadFile(logPath)
		if err != nil {
			if sm.Kind == "gate" {
				pr.Gates = append(pr.Gates, GateHighlight{StepMeta: sm, Detail: "log unreadable"})
			}
			continue
		}
		text := string(raw)
		pr.scanHealth(text)
		fatalHits := extractFatalSignals(sm.ID, text)
		if len(fatalHits) > 0 {
			pr.Health.FatalCount += len(fatalHits)
			pr.Health.FatalSignals = append(pr.Health.FatalSignals, fatalHits...)
		}
		if sm.Kind == "gate" {
			detail := extractGateDetail(text)
			if len(fatalHits) > 0 {
				detail = mergeGateDetailFatal(detail, fatalHits[0].Summary)
			}
			pr.Gates = append(pr.Gates, GateHighlight{
				StepMeta: sm,
				Detail:   detail,
			})
		} else {
			pr.parseBenchLog(sm, text)
		}
		pr.GPUProfs = append(pr.GPUProfs, parseGPUProfBlocks(sm.ID, text)...)
	}
	return pr, nil
}

func (pr *ParsedRun) addMetric(m Metric) {
	if _, exists := pr.metricByID[m.Key]; exists {
		for i := range pr.Metrics {
			if pr.Metrics[i].Key == m.Key {
				pr.Metrics[i] = m
				break
			}
		}
	} else {
		pr.Metrics = append(pr.Metrics, m)
	}
	pr.metricByID[m.Key] = m
}

func (pr *ParsedRun) scanHealth(text string) {
	pr.Health.CoherencePass += strings.Count(text, "Coherence test PASSED")
	pr.Health.CoherenceFail += strings.Count(text, "Coherence test FAILED")
	pr.Health.OverflowCount += strings.Count(text, "Overflow=true")
	for _, m := range reWorkerErrors.FindAllStringSubmatch(text, -1) {
		if n, err := strconv.Atoi(m[1]); err == nil && n > pr.Health.WorkerErrorsMax {
			pr.Health.WorkerErrorsMax = n
		}
	}
	for _, m := range reFreeVRAM.FindAllStringSubmatch(text, -1) {
		if v, err := strconv.Atoi(m[1]); err == nil {
			if !pr.Health.HasMinFreeVRAM || v < pr.Health.MinFreeVRAMMiB {
				pr.Health.HasMinFreeVRAM = true
				pr.Health.MinFreeVRAMMiB = v
			}
		}
	}
}

func mergeGateDetailFatal(detail, fatalSummary string) string {
	if detail == "" || detail == "-" {
		return fatalSummary
	}
	return detail + " ; " + fatalSummary
}

func isRuntimeNoiseFrame(line string) bool {
	return strings.HasPrefix(line, "runtime.throw(") ||
		strings.HasPrefix(line, "runtime.sigpanic(") ||
		strings.HasPrefix(line, "internal/runtime/atomic.") ||
		strings.HasPrefix(line, "runtime.(*atomicMSpanPointer).")
}

func stripFrameArgs(line string) string {
	if !strings.HasSuffix(line, ")") {
		return line
	}
	depth := 0
	for i := len(line) - 1; i >= 0; i-- {
		switch line[i] {
		case ')':
			depth++
		case '(':
			depth--
			if depth == 0 {
				return line[:i]
			}
		}
	}
	return line
}

func findCrashTopFrame(lines []string, startIdx int) string {
	limit := min(startIdx+25, len(lines))
	inGoroutine := false
	for i := startIdx; i < limit; i++ {
		trim := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trim, "goroutine ") {
			inGoroutine = true
			continue
		}
		if !inGoroutine || trim == "" || strings.HasPrefix(trim, "/") || strings.HasPrefix(trim, "created by ") {
			continue
		}
		if isRuntimeNoiseFrame(trim) {
			continue
		}
		return stripFrameArgs(trim)
	}
	return ""
}

func formatFatalSummary(hit FatalSignalHit) string {
	var parts []string
	if hit.Reason != "" {
		parts = append(parts, "fatal error: "+hit.Reason)
	}
	if hit.Signal != "" {
		parts = append(parts, hit.Signal)
	}
	if hit.Frame != "" {
		parts = append(parts, hit.Frame)
	}
	if len(parts) == 0 {
		return "runtime crash"
	}
	return strings.Join(parts, " / ")
}

func extractFatalSignals(stepID, text string) []FatalSignalHit {
	lines := strings.Split(text, "\n")
	var hits []FatalSignalHit
	for i := 0; i < len(lines); i++ {
		trim := strings.TrimSpace(lines[i])
		if m := reFatalError.FindStringSubmatch(trim); m != nil {
			hit := FatalSignalHit{StepID: stepID, Reason: strings.TrimSpace(m[1])}
			if i+1 < len(lines) {
				nextTrim := strings.TrimSpace(lines[i+1])
				if sm := reSignalCrash.FindStringSubmatch(nextTrim); sm != nil {
					hit.Signal = nextTrim
					i++
				}
			}
			hit.Frame = findCrashTopFrame(lines, i+1)
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
			continue
		}
		if sm := reSignalCrash.FindStringSubmatch(trim); sm != nil {
			hit := FatalSignalHit{
				StepID: stepID,
				Signal: trim,
				Frame:  findCrashTopFrame(lines, i+1),
			}
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
		}
	}
	return hits
}

func extractGateDetail(text string) string {
	var picked []string
	for _, line := range strings.Split(text, "\n") {
		trim := strings.TrimSpace(line)
		switch {
		case strings.Contains(trim, "Gate B Summary"):
			picked = append(picked, stripTestPrefix(trim))
		case strings.Contains(trim, "Gate A (esp="):
			picked = append(picked, stripTestPrefix(trim))
		case strings.Contains(trim, "EXACT MATCH"):
			if strings.Contains(trim, "2051-boundary") || len(picked) == 0 {
				picked = append(picked, stripTestPrefix(trim))
			}
		case strings.Contains(trim, "NeedleOK="):
			picked = append(picked, stripTestPrefix(trim))
		case strings.Contains(trim, "EXACT PASS:"):
			picked = append(picked, stripTestPrefix(trim))
		case strings.Contains(trim, "MeanKL="):
			picked = append(picked, stripTestPrefix(trim))
		case strings.Contains(trim, "top1=") && strings.Contains(trim, "KL="):
			if len(picked) < 3 {
				picked = append(picked, stripTestPrefix(trim))
			}
		}
	}
	if len(picked) == 0 {
		return "-"
	}
	if len(picked) > 2 {
		picked = picked[len(picked)-2:]
	}
	return strings.Join(picked, " ; ")
}

func stripTestPrefix(line string) string {
	if _, after, ok := strings.Cut(line, ".go:"); ok {
		rest := after
		if _, after, ok := strings.Cut(rest, ": "); ok {
			return strings.TrimSpace(after)
		}
	}
	return line
}

func (pr *ParsedRun) parseBenchLog(sm StepMeta, text string) {
	kv := sm.KVQuant
	if kv == "" {
		kv = "int8"
	}
	curAIPerf := ""
	for _, line := range strings.Split(text, "\n") {
		if m := reAIPerfExec.FindStringSubmatch(line); m != nil {
			curAIPerf = m[1]
			continue
		}
		if pr.parseBenchLine(kv, curAIPerf, line) {
			continue
		}
	}
}

func (pr *ParsedRun) parseBenchLine(kv, curAIPerf, line string) bool {
	if pr.parseCoreBenchLine(kv, line) {
		return true
	}
	if pr.parseIssueBenchLine(kv, line) {
		return true
	}
	if curAIPerf != "" {
		if m := reAIPerfMetric.FindStringSubmatch(line); m != nil {
			val := parseFloat(strings.ReplaceAll(m[2], ",", ""))
			short, unit, hib := normalizeAIPerfName(m[1])
			pr.addMetric(Metric{
				Key:            fmt.Sprintf("issue63_aiperf/%s/%s/%s", kv, curAIPerf, short),
				Value:          val,
				Unit:           unit,
				HigherIsBetter: hib,
			})
			return true
		}
	}
	return false
}

func (pr *ParsedRun) parseCoreBenchLine(kv, line string) bool {
	if m := rePhase8Prefill.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("phase8_prefill/%s/%stok", kv, m[1]), Value: parseFloat(m[3]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := rePhase8Decode.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("phase8_decode/%s/%s", kv, strings.TrimSpace(m[1])), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := reStartup.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("startup/%s/%stok_pf", kv, m[1]), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		pr.addMetric(Metric{Key: fmt.Sprintf("startup/%s/%stok_ttft", kv, m[1]), Value: parseFloat(m[3]), Unit: "ms", HigherIsBetter: false})
		return true
	}
	if m := rePiSuite1.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("pi/%s/suite1/%s", kv, strings.TrimSpace(m[1])), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := rePiSuite2.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("pi/%s/suite2/pf_%stok", kv, m[1]), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := rePiSummary.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("pi/%s/suite3/pf_avg", kv), Value: parseFloat(m[1]), Unit: "tok/s", HigherIsBetter: true})
		pr.addMetric(Metric{Key: fmt.Sprintf("pi/%s/suite3/dec_avg", kv), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	return false
}

func (pr *ParsedRun) parseIssueBenchLine(kv, line string) bool {
	if m := reIssue17.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("issue17/%s/%s", kv, m[1]), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := reIssue18T1.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("issue18/%s/t1_%s", kv, m[1]), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := reIssue18Spec.FindStringSubmatch(line); m != nil {
		pr.addMetric(Metric{Key: fmt.Sprintf("issue18/%s/spec_%s", kv, m[1]), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	if m := reBenchyRow.FindStringSubmatch(line); m != nil {
		label := strings.Join(strings.Fields(m[1]), " ")
		pr.addMetric(Metric{Key: fmt.Sprintf("issue63_benchy/%s/%s", kv, label), Value: parseFloat(m[2]), Unit: "tok/s", HigherIsBetter: true})
		return true
	}
	return false
}

func normalizeAIPerfName(name string) (short, unit string, higherIsBetter bool) {
	switch name {
	case "Output Token Throughput Per User":
		return "out_tps", "tok/s", true
	case "E2E Output Token Throughput (tokens/sec/user)":
		return "e2e_tps", "tok/s", true
	case "Inter Token Latency (ms)":
		return "itl", "ms", false
	case "Time to First Token (ms)":
		return "ttft", "ms", false
	default:
		return name, "", true
	}
}

func parseGPUKernelRow(line string) (GPUKernelRow, bool) {
	m := reGPUKernelRow.FindStringSubmatch(line)
	if m == nil {
		return GPUKernelRow{}, false
	}
	calls, _ := strconv.Atoi(m[2])
	wgs, _ := strconv.Atoi(m[6])
	return GPUKernelRow{
		Name:   m[1],
		Calls:  calls,
		GPUMS:  parseFloat(m[3]),
		Share:  m[4],
		AvgUS:  parseFloat(m[5]),
		AvgWGs: wgs,
	}, true
}

func parseGPUProfBlocks(stepID, text string) []GPUProfBlock {
	var blocks []GPUProfBlock
	var cur *GPUProfBlock
	inTopK := false
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if m := reGPUProfTitle.FindStringSubmatch(line); m != nil {
			if cur != nil {
				blocks = append(blocks, *cur)
			}
			cur = &GPUProfBlock{StepID: stepID, Title: m[1]}
			inTopK = false
			continue
		}
		if cur == nil {
			continue
		}
		if m := reGPUProfStats.FindStringSubmatch(line); m != nil {
			cur.WallMS = parseFloat(m[1])
			cur.GPUSumMS = parseFloat(m[2])
			cur.GPUWallPct = parseFloat(m[3])
			cur.CBs, _ = strconv.Atoi(m[4])
			cur.Barriers, _ = strconv.Atoi(m[5])
			cur.Overflow = m[6] == "true"
			continue
		}
		if strings.HasPrefix(line, "[Top ") && strings.Contains(line, "Kernels (Aggregated)]") {
			inTopK = true
			continue
		}
		if strings.HasPrefix(line, "[") && inTopK {
			inTopK = false
			continue
		}
		if !inTopK || len(cur.TopKernels) >= 5 || strings.HasPrefix(line, "Kernel ") || line == "" {
			continue
		}
		if row, ok := parseGPUKernelRow(line); ok {
			cur.TopKernels = append(cur.TopKernels, row)
		}
	}
	if cur != nil {
		blocks = append(blocks, *cur)
	}
	return blocks
}

func parseFloat(s string) float64 {
	v, _ := strconv.ParseFloat(strings.TrimSpace(s), 64)
	return v
}

// RenderSummary renders a Markdown report for a single run.
func RenderSummary(pr *ParsedRun) string {
	var b strings.Builder
	m := pr.Meta
	fmt.Fprintf(&b, "# Verification Summary (%s)\n\n", m.Mode)
	fmt.Fprintf(&b, "- Commit: `%s` (branch: `%s`, dirty: `%v`)\n", m.Commit, m.Branch, m.Dirty)
	fmt.Fprintf(&b, "- GPUProf: `%v`\n", m.GPUProf)
	if m.PowerCapUW != "" {
		fmt.Fprintf(&b, "- Power cap: `%s uW` (default: `%s uW`)\n", m.PowerCapUW, m.PowerCapDefault)
	}
	if m.ROCmVersion != "" {
		fmt.Fprintf(&b, "- ROCm: `%s`\n", m.ROCmVersion)
	}
	fmt.Fprintf(&b, "- Duration: `%.1f s` (`%.1f min`)\n\n", m.DurationSec, m.DurationSec/60.0)
	writeSummaryHealth(&b, pr.Health)
	writeSummarySteps(&b, m.Steps)
	writeSummaryGates(&b, pr.Gates)
	writeSummaryMetrics(&b, pr.Metrics)
	writeSummaryGPUProfs(&b, pr.GPUProfs)
	return b.String()
}

func writeSummaryHealth(b *strings.Builder, h HealthSummary) {
	fmt.Fprintf(b, "## Health Check\n\n")
	fmt.Fprintf(b, "| Check | Value |\n|---|---|\n")
	fmt.Fprintf(b, "| Steps PASS / FAIL | `%d / %d` |\n", h.PassSteps, h.FailSteps)
	if h.CoherencePass > 0 || h.CoherenceFail > 0 {
		fmt.Fprintf(b, "| Coherence PASSED / FAILED | `%d / %d` |\n", h.CoherencePass, h.CoherenceFail)
	}
	fmt.Fprintf(b, "| Max `worker_errors` | `%d` |\n", h.WorkerErrorsMax)
	fmt.Fprintf(b, "| GPUProfiler `Overflow=true` | `%d` |\n", h.OverflowCount)
	fmt.Fprintf(b, "| Runtime fatal / signals | `%d` |\n", h.FatalCount)
	if h.HasMinFreeVRAM {
		fmt.Fprintf(b, "| Min observed `freeVRAM` | `%d MiB` |\n", h.MinFreeVRAMMiB)
	}
	fmt.Fprintf(b, "\n")
	writeSummaryFatalSignals(b, h.FatalSignals)
}

func writeSummaryFatalSignals(b *strings.Builder, hits []FatalSignalHit) {
	if len(hits) == 0 {
		return
	}
	fmt.Fprintf(b, "## Runtime Crashes\n\n")
	fmt.Fprintf(b, "| Step | Signal / Fatal | Top Frame |\n|---|---|---|\n")
	for _, hit := range hits {
		label := hit.Reason
		if hit.Signal != "" {
			if label != "" {
				label += " " + hit.Signal
			} else {
				label = hit.Signal
			}
		}
		frame := hit.Frame
		if frame == "" {
			frame = "-"
		}
		fmt.Fprintf(b, "| `%s` | `%s` | `%s` |\n", hit.StepID, label, frame)
	}
	fmt.Fprintf(b, "\n")
}

func writeSummarySteps(b *strings.Builder, steps []StepMeta) {
	if len(steps) == 0 {
		return
	}
	fmt.Fprintf(b, "## Steps\n\n")
	fmt.Fprintf(b, "| Step | Status | Time (s) | Log | Note |\n|---|---|---:|---|---|\n")
	for _, sm := range steps {
		note := sm.Note
		if note == "" {
			note = "-"
		}
		fmt.Fprintf(b, "| `%s` | %s | %.1f | `%s` | %s |\n", sm.ID, sm.Status, sm.DurationSec, sm.LogFile, note)
	}
	fmt.Fprintf(b, "\n")
}

func writeSummaryGates(b *strings.Builder, gates []GateHighlight) {
	if len(gates) == 0 {
		return
	}
	fmt.Fprintf(b, "## Quality Gates\n\n")
	fmt.Fprintf(b, "| Gate | Status | Time (s) | Evidence |\n|---|---|---:|---|\n")
	for _, g := range gates {
		fmt.Fprintf(b, "| `%s` | %s | %.1f | %s |\n", g.ID, g.Status, g.DurationSec, g.Detail)
	}
	fmt.Fprintf(b, "\n")
}

func writeSummaryMetrics(b *strings.Builder, metrics []Metric) {
	if len(metrics) == 0 {
		return
	}
	fmt.Fprintf(b, "## Benchmark Metrics\n\n")
	fmt.Fprintf(b, "| Metric | Value | Unit |\n|---|---:|---|\n")
	for _, mt := range metrics {
		fmt.Fprintf(b, "| `%s` | %.2f | %s |\n", mt.Key, mt.Value, mt.Unit)
	}
	fmt.Fprintf(b, "\n")
}

func writeSummaryGPUProfs(b *strings.Builder, profs []GPUProfBlock) {
	if len(profs) == 0 {
		return
	}
	fmt.Fprintf(b, "## GPU Profiler Summaries\n\n")
	for _, gp := range profs {
		fmt.Fprintf(b, "### %s (`%s`)\n\n", gp.Title, gp.StepID)
		fmt.Fprintf(b, "- Wall: `%.2f ms` | GPU_DispatchSum: `%.2f ms` | GPU/Wall: `%.1f%%` | CBs: `%d` | Barriers: `%d` | Overflow: `%v`\n\n",
			gp.WallMS, gp.GPUSumMS, gp.GPUWallPct, gp.CBs, gp.Barriers, gp.Overflow)
		if len(gp.TopKernels) == 0 {
			continue
		}
		fmt.Fprintf(b, "| Kernel | Calls | GPU ms | Share | Avg us | AvgWGs |\n|---|---:|---:|---:|---:|---:|\n")
		for _, k := range gp.TopKernels {
			fmt.Fprintf(b, "| `%s` | %d | %.2f | %s | %.1f | %d |\n", k.Name, k.Calls, k.GPUMS, k.Share, k.AvgUS, k.AvgWGs)
		}
		fmt.Fprintf(b, "\n")
	}
}

// GenerateSummary parses runDir, writes summary.md, and returns the rendered Markdown.
func GenerateSummary(runDir string) (string, error) {
	pr, err := ParseRun(runDir)
	if err != nil {
		return "", err
	}
	md := RenderSummary(pr)
	if err := os.WriteFile(filepath.Join(runDir, "summary.md"), []byte(md), 0o644); err != nil {
		return "", err
	}
	return md, nil
}

// RenderDiff compares normalized benchmark metrics between baseDir and targetDir.
func RenderDiff(baseDir, targetDir string) (string, error) {
	base, err := ParseRun(baseDir)
	if err != nil {
		return "", fmt.Errorf("parse base %s: %w", baseDir, err)
	}
	target, err := ParseRun(targetDir)
	if err != nil {
		return "", fmt.Errorf("parse target %s: %w", targetDir, err)
	}

	var keys []string
	for k := range base.metricByID {
		if _, ok := target.metricByID[k]; ok {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)

	var b strings.Builder
	fmt.Fprintf(&b, "# Benchmark Diff\n\n")
	fmt.Fprintf(&b, "- Base: `%s` (commit `%s`, power `%s uW`, gpu_prof `%v`)\n",
		filepath.Base(baseDir), base.Meta.Commit, base.Meta.PowerCapUW, base.Meta.GPUProf)
	fmt.Fprintf(&b, "- Target: `%s` (commit `%s`, power `%s uW`, gpu_prof `%v`)\n\n",
		filepath.Base(targetDir), target.Meta.Commit, target.Meta.PowerCapUW, target.Meta.GPUProf)
	if base.Meta.PowerCapUW != "" && target.Meta.PowerCapUW != "" && base.Meta.PowerCapUW != target.Meta.PowerCapUW {
		fmt.Fprintf(&b, "> WARNING: power_cap differs between base (%s uW) and target (%s uW).\n\n",
			base.Meta.PowerCapUW, target.Meta.PowerCapUW)
	}
	if len(keys) == 0 {
		fmt.Fprintf(&b, "No overlapping metrics found.\n")
		return b.String(), nil
	}
	fmt.Fprintf(&b, "| Metric | Unit | Base | Target | Delta | Delta %% |\n|---|---|---:|---:|---:|---:|\n")
	for _, k := range keys {
		bm := base.metricByID[k]
		tm := target.metricByID[k]
		delta := tm.Value - bm.Value
		pct := 0.0
		if math.Abs(bm.Value) > 1e-9 {
			pct = (delta / bm.Value) * 100.0
		}
		fmt.Fprintf(&b, "| `%s` | %s | %.2f | %.2f | %+.2f | %+.2f%% |\n",
			k, bm.Unit, bm.Value, tm.Value, delta, pct)
	}
	return b.String(), nil
}
