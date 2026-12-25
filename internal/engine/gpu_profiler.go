package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/sasasin/sinference/internal/vk"
)

// PipelineStaticStat holds RADV ACO compiler statistics queried via VK_KHR_pipeline_executable_properties.
type PipelineStaticStat struct {
	Name             string
	SubgroupSize     uint32
	SGPRs            int64
	VGPRs            int64
	SpilledSGPRs     int64
	SpilledVGPRs     int64
	CodeSize         int64
	LDSSize          int64
	ScratchSize      int64
	SubgroupsPerSIMD int64
	Instructions     int64
	VALU             int64
	SALU             int64
	VMEM             int64
	SMEM             int64
	VOPD             int64
	Latency          int64
	InvThroughput    int64
}

func (e *Engine) registerPipeline(p *vk.ComputePipeline, name string) {
	if p == nil || name == "" {
		return
	}
	e.vkCtx.SetPipelineName(p, name)
	for _, existing := range e.namedPipes {
		if existing == p {
			return
		}
	}
	e.namedPipes = append(e.namedPipes, p)
}

// CollectPipelineStats queries RADV compiler statistics for all registered engine pipelines.
// Requires Options.CapturePipelineStats=true (or SINFERENCE_PIPE_STATS=1) at Load time.
func (e *Engine) CollectPipelineStats() ([]PipelineStaticStat, error) {
	if e.vkCtx == nil || !e.vkCtx.Info.HasPipelineExecProps {
		return nil, fmt.Errorf("VK_KHR_pipeline_executable_properties unavailable")
	}
	out := make([]PipelineStaticStat, 0, len(e.namedPipes))
	for _, p := range e.namedPipes {
		if p == nil || p.Handle == 0 {
			continue
		}
		raw, sgSize, err := e.vkCtx.GetPipelineStats(p)
		if err != nil {
			continue
		}
		st := PipelineStaticStat{
			Name:         p.Name,
			SubgroupSize: sgSize,
		}
		for _, s := range raw {
			v := int64(s.ValueFloat())
			switch s.Name {
			case "SGPRs":
				st.SGPRs = v
			case "VGPRs":
				st.VGPRs = v
			case "Spilled SGPRs":
				st.SpilledSGPRs = v
			case "Spilled VGPRs":
				st.SpilledVGPRs = v
			case "Code size":
				st.CodeSize = v
			case "LDS size":
				st.LDSSize = v
			case "Scratch size":
				st.ScratchSize = v
			case "Subgroups per SIMD", "Max Waves":
				st.SubgroupsPerSIMD = v
			case "Instructions":
				st.Instructions = v
			case "VALU":
				st.VALU = v
			case "SALU":
				st.SALU = v
			case "VMEM":
				st.VMEM = v
			case "SMEM":
				st.SMEM = v
			case "VOPD":
				st.VOPD = v
			case "Latency":
				st.Latency = v
			case "Inverse Throughput":
				st.InvThroughput = v
			}
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// FormatPipelineStatsTable formats RADV static pipeline statistics with L0-I$ (>32KB) and spill warnings.
func FormatPipelineStatsTable(stats []PipelineStaticStat) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%-36s %4s %4s %5s %7s %6s %4s %5s %5s %5s %5s %s\n",
		"Pipeline", "SGPR", "VGPR", "Spill", "CodeB", "LDSB", "W/SM", "Instr", "VALU", "VMEM", "SMEM", "Flags")
	fmt.Fprintf(&b, "%s\n", strings.Repeat("-", 108))
	for _, s := range stats {
		var flags []string
		if s.SpilledSGPRs > 0 || s.SpilledVGPRs > 0 || s.ScratchSize > 0 {
			flags = append(flags, fmt.Sprintf("SPILL(S=%d,V=%d,Scr=%d)", s.SpilledSGPRs, s.SpilledVGPRs, s.ScratchSize))
		}
		if s.CodeSize > 32768 {
			flags = append(flags, "L0I$>32KB")
		}
		if s.VGPRs > 128 && s.SubgroupsPerSIMD <= 4 {
			flags = append(flags, "LOW_OCC")
		}
		fmt.Fprintf(&b, "%-36s %4d %4d %5d %7d %6d %4d %5d %5d %5d %5d %s\n",
			s.Name, s.SGPRs, s.VGPRs, s.SpilledSGPRs+s.SpilledVGPRs, s.CodeSize, s.LDSSize,
			s.SubgroupsPerSIMD, s.Instructions, s.VALU, s.VMEM, s.SMEM, strings.Join(flags, ","))
	}
	return b.String()
}

// KernelAgg holds aggregated GPU timing metrics for a single kernel/label.
type KernelAgg struct {
	Name      string
	Scope     string
	Calls     int64
	TotalUS   float64
	MinUS     float64
	MaxUS     float64
	TotalWGs  int64
	CopyBytes int64
}

// ScopeAgg holds aggregated GPU timing metrics per execution scope (e.g. Prefill/GDN, Decode/MoE).
type ScopeAgg struct {
	Scope      string
	Dispatches int64
	TotalUS    float64
}

// CPUAgg holds aggregated CPU / synchronization wall-time metrics.
type CPUAgg struct {
	Scope   string
	Name    string
	Calls   int64
	TotalUS float64
	MinUS   float64
	MaxUS   float64
}

type pendingDispatch struct {
	name      string
	scope     string
	layer     int
	gx, gy, gz uint32
	startQ    uint32
	endQ      uint32
	isCopy    bool
	copyBytes int64
}

type pendingCBSpan struct {
	scope  string
	layer  int
	firstQ uint32
	lastQ  uint32
}

type chromeTraceEvent struct {
	Name string         `json:"name"`
	Cat  string         `json:"cat"`
	Ph   string         `json:"ph"`
	Ts   float64        `json:"ts"`
	Dur  float64        `json:"dur"`
	Pid  int            `json:"pid"`
	Tid  int            `json:"tid"`
	Args map[string]any `json:"args,omitempty"`
}

// GPUProfiler is a 10ns-precision Vulkan dispatch timestamp profiler and RGP debug-label emitter.
// It implements vk.DispatchHook with zero overhead when not attached (vkCtx.Hook == nil).
type GPUProfiler struct {
	mu           sync.Mutex
	ctx          *vk.Context
	qp           *vk.QueryPool
	maxQueries   uint32
	periodNS     float64
	emitLabels   bool
	traceEnabled bool

	needsReset  bool
	nextQ       uint32
	activeCB    *vk.CommandBuffer
	curScope    string
	curLayer    int
	hasPrevTS   bool
	prevTSQ     uint32
	cbStartQ    uint32
	hasCBStart  bool
	overflowed  bool
	flushCount  int64

	pending []pendingDispatch
	cbSpans []pendingCBSpan

	// Aggregated results
	byKernel      map[string]*KernelAgg // key: scope + "|" + name
	byKernelOnly  map[string]*KernelAgg // key: name
	byScope       map[string]*ScopeAgg
	byCPU         map[string]*CPUAgg
	totalGPUUS    float64
	totalCBWallUS float64
	totalWallMS   float64
	totalBarriers int64
	totalCBs      int64

	baseGPUTick uint64
	hasBaseTick bool
	traceEvents []chromeTraceEvent
}

// NewGPUProfiler allocates a Vulkan timestamp QueryPool attached to this engine's Vulkan context.
func (e *Engine) NewGPUProfiler(maxQueries uint32) (*GPUProfiler, error) {
	if e == nil || e.vkCtx == nil {
		return nil, fmt.Errorf("engine Vulkan context not initialized")
	}
	return NewGPUProfiler(e.vkCtx, maxQueries)
}

// NewGPUProfiler allocates a Vulkan timestamp QueryPool for dispatch-level profiling.
func NewGPUProfiler(ctx *vk.Context, maxQueries uint32) (*GPUProfiler, error) {
	if maxQueries == 0 {
		maxQueries = 32768
	}
	qp, err := ctx.CreateTimestampPool(maxQueries)
	if err != nil {
		return nil, err
	}
	return &GPUProfiler{
		ctx:          ctx,
		qp:           qp,
		maxQueries:   maxQueries,
		periodNS:     float64(ctx.Info.TimestampPeriodNS),
		emitLabels:   ctx.Info.HasDebugUtils,
		needsReset:   true,
		byKernel:     make(map[string]*KernelAgg),
		byKernelOnly: make(map[string]*KernelAgg),
		byScope:      make(map[string]*ScopeAgg),
		byCPU:        make(map[string]*CPUAgg),
	}, nil
}

func (p *GPUProfiler) Close() {
	if p == nil {
		return
	}
	if p.ctx != nil && p.ctx.Hook == p {
		p.ctx.Hook = nil
	}
	if p.ctx != nil && p.qp != nil {
		p.ctx.DestroyQueryPool(p.qp)
		p.qp = nil
	}
}

func (p *GPUProfiler) EnableTrace(enable bool) {
	p.mu.Lock()
	p.traceEnabled = enable
	p.mu.Unlock()
}

func (p *GPUProfiler) Reset() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pending = p.pending[:0]
	p.cbSpans = p.cbSpans[:0]
	p.byKernel = make(map[string]*KernelAgg)
	p.byKernelOnly = make(map[string]*KernelAgg)
	p.byScope = make(map[string]*ScopeAgg)
	p.byCPU = make(map[string]*CPUAgg)
	p.totalGPUUS = 0
	p.totalCBWallUS = 0
	p.totalWallMS = 0
	p.totalBarriers = 0
	p.totalCBs = 0
	p.overflowed = false
	p.flushCount = 0
	p.hasBaseTick = false
	p.traceEvents = p.traceEvents[:0]
	p.needsReset = true
	p.nextQ = 0
	p.activeCB = nil
	p.hasPrevTS = false
	p.hasCBStart = false
}

// BeginCB starts timestamp recording on cb after vkBeginCommandBuffer.
func (p *GPUProfiler) BeginCB(cb *vk.CommandBuffer, scope string, layer int) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.activeCB = cb
	p.curScope = scope
	p.curLayer = layer
	p.hasPrevTS = false
	p.hasCBStart = false
	if p.needsReset {
		p.ctx.CmdResetQueries(cb, p.qp, 0, p.maxQueries)
		p.needsReset = false
		p.nextQ = 0
	}
	if p.nextQ+2 <= p.maxQueries {
		q := p.nextQ
		p.nextQ++
		p.ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, p.qp, q)
		p.prevTSQ = q
		p.hasPrevTS = true
		p.cbStartQ = q
		p.hasCBStart = true
	} else {
		p.overflowed = true
	}
	if p.emitLabels {
		lbl := scope
		if layer >= 0 {
			lbl = fmt.Sprintf("%s_L%02d", scope, layer)
		}
		p.ctx.CmdBeginLabel(cb, lbl, 0.2, 0.6, 0.9)
	}
}

// SetScope switches the logical scope/layer tag within an already-open command buffer.
func (p *GPUProfiler) SetScope(scope string, layer int) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.curScope = scope
	p.curLayer = layer
	p.mu.Unlock()
}

// EndCB closes timestamp recording on cb right before vkEndCommandBuffer.
func (p *GPUProfiler) EndCB(cb *vk.CommandBuffer) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if p.hasCBStart && p.hasPrevTS {
		p.cbSpans = append(p.cbSpans, pendingCBSpan{
			scope:  p.curScope,
			layer:  p.curLayer,
			firstQ: p.cbStartQ,
			lastQ:  p.prevTSQ,
		})
	}
	p.totalCBs++
	p.activeCB = nil
	p.hasPrevTS = false
	p.hasCBStart = false
}

// BeforeDispatch implements vk.DispatchHook.
func (p *GPUProfiler) BeforeDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, gx, gy, gz uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	if p.emitLabels {
		p.ctx.CmdBeginLabel(cb, name, 0.9, 0.5, 0.1)
	}
	if !p.hasPrevTS {
		if p.nextQ+2 <= p.maxQueries {
			q := p.nextQ
			p.nextQ++
			p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, q)
			p.prevTSQ = q
			p.hasPrevTS = true
		} else {
			p.overflowed = true
		}
	}
}

// AfterDispatch implements vk.DispatchHook.
func (p *GPUProfiler) AfterDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, gx, gy, gz uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		return
	}
	startQ := p.prevTSQ
	endQ := p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ = endQ
	p.hasPrevTS = true

	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	p.pending = append(p.pending, pendingDispatch{
		name:   name,
		scope:  p.curScope,
		layer:  p.curLayer,
		gx:     gx,
		gy:     gy,
		gz:     gz,
		startQ: startQ,
		endQ:   endQ,
	})
}

// OnBarrier implements vk.DispatchHook.
func (p *GPUProfiler) OnBarrier(cb *vk.CommandBuffer) {
	p.mu.Lock()
	if p.activeCB == cb {
		p.totalBarriers++
	}
	p.mu.Unlock()
}

// OnCopyBuffer implements vk.DispatchHook.
func (p *GPUProfiler) OnCopyBuffer(cb *vk.CommandBuffer, size uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		return
	}
	startQ := p.prevTSQ
	endQ := p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ = endQ
	p.hasPrevTS = true
	p.pending = append(p.pending, pendingDispatch{
		name:      "vkCmdCopyBuffer",
		scope:     p.curScope,
		layer:     p.curLayer,
		startQ:    startQ,
		endQ:      endQ,
		isCopy:    true,
		copyBytes: int64(size),
	})
}

// Flush reads back all completed timestamp queries since the last Flush and folds them into totals.
// Caller MUST ensure all command buffers recorded since last Flush have finished executing on GPU.
func (p *GPUProfiler) Flush() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.nextQ == 0 {
		p.pending = p.pending[:0]
		p.cbSpans = p.cbSpans[:0]
		return nil
	}
	ts, err := p.ctx.GetTimestamps(p.qp, 0, p.nextQ)
	if err != nil {
		p.pending = p.pending[:0]
		p.cbSpans = p.cbSpans[:0]
		p.nextQ = 0
		p.needsReset = true
		return err
	}
	if !p.hasBaseTick && len(ts) > 0 {
		p.baseGPUTick = ts[0]
		p.hasBaseTick = true
	}
	usPerTick := p.periodNS / 1000.0
	for _, d := range p.pending {
		if int(d.endQ) >= len(ts) || int(d.startQ) >= len(ts) {
			continue
		}
		var dt float64
		if ts[d.endQ] >= ts[d.startQ] {
			dt = float64(ts[d.endQ]-ts[d.startQ]) * usPerTick
		}
		p.totalGPUUS += dt

		sk := d.scope + "|" + d.name
		ka := p.byKernel[sk]
		if ka == nil {
			ka = &KernelAgg{Name: d.name, Scope: d.scope, MinUS: math.MaxFloat64}
			p.byKernel[sk] = ka
		}
		ka.Calls++
		ka.TotalUS += dt
		if dt < ka.MinUS {
			ka.MinUS = dt
		}
		if dt > ka.MaxUS {
			ka.MaxUS = dt
		}
		ka.TotalWGs += int64(d.gx) * int64(d.gy) * int64(d.gz)
		ka.CopyBytes += d.copyBytes

		ko := p.byKernelOnly[d.name]
		if ko == nil {
			ko = &KernelAgg{Name: d.name, Scope: "*", MinUS: math.MaxFloat64}
			p.byKernelOnly[d.name] = ko
		}
		ko.Calls++
		ko.TotalUS += dt
		if dt < ko.MinUS {
			ko.MinUS = dt
		}
		if dt > ko.MaxUS {
			ko.MaxUS = dt
		}
		ko.TotalWGs += int64(d.gx) * int64(d.gy) * int64(d.gz)
		ko.CopyBytes += d.copyBytes

		sa := p.byScope[d.scope]
		if sa == nil {
			sa = &ScopeAgg{Scope: d.scope}
			p.byScope[d.scope] = sa
		}
		sa.Dispatches++
		sa.TotalUS += dt

		if p.traceEnabled && len(p.traceEvents) < 200000 {
			tsRel := float64(ts[d.startQ]-p.baseGPUTick) * usPerTick
			p.traceEvents = append(p.traceEvents, chromeTraceEvent{
				Name: d.name,
				Cat:  d.scope,
				Ph:   "X",
				Ts:   tsRel,
				Dur:  dt,
				Pid:  1,
				Tid:  1,
				Args: map[string]any{"layer": d.layer, "grid": fmt.Sprintf("%dx%dx%d", d.gx, d.gy, d.gz)},
			})
		}
	}
	for _, sp := range p.cbSpans {
		if int(sp.lastQ) < len(ts) && int(sp.firstQ) < len(ts) && ts[sp.lastQ] >= ts[sp.firstQ] {
			p.totalCBWallUS += float64(ts[sp.lastQ]-ts[sp.firstQ]) * usPerTick
		}
	}

	p.pending = p.pending[:0]
	p.cbSpans = p.cbSpans[:0]
	p.nextQ = 0
	p.needsReset = true
	p.flushCount++
	return nil
}

// RecordCPU records a CPU-side or wait-side timing interval in microseconds.
func (p *GPUProfiler) RecordCPU(scope, name string, durUS float64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	key := scope + "|" + name
	ca := p.byCPU[key]
	if ca == nil {
		ca = &CPUAgg{Scope: scope, Name: name, MinUS: math.MaxFloat64}
		p.byCPU[key] = ca
	}
	ca.Calls++
	ca.TotalUS += durUS
	if durUS < ca.MinUS {
		ca.MinUS = durUS
	}
	if durUS > ca.MaxUS {
		ca.MaxUS = durUS
	}
}

func (p *GPUProfiler) SetWallMS(wallMS float64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.totalWallMS = wallMS
	p.mu.Unlock()
}

func (p *GPUProfiler) KernelStats() []KernelAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]KernelAgg, 0, len(p.byKernelOnly))
	for _, v := range p.byKernelOnly {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) ScopedKernelStats() []KernelAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]KernelAgg, 0, len(p.byKernel))
	for _, v := range p.byKernel {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) ScopeStats() []ScopeAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]ScopeAgg, 0, len(p.byScope))
	for _, v := range p.byScope {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) CPUStats() []CPUAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]CPUAgg, 0, len(p.byCPU))
	for _, v := range p.byCPU {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

// FormatSummary renders a comprehensive rocprof-style dispatch and scope timing report.
func (p *GPUProfiler) FormatSummary(title string, topN int) string {
	if topN <= 0 {
		topN = 30
	}
	scopes := p.ScopeStats()
	kernels := p.KernelStats()
	scopedK := p.ScopedKernelStats()
	cpus := p.CPUStats()

	p.mu.Lock()
	totGPU := p.totalGPUUS / 1000.0
	totCBWall := p.totalCBWallUS / 1000.0
	wallMS := p.totalWallMS
	barriers := p.totalBarriers
	cbs := p.totalCBs
	ovf := p.overflowed
	p.mu.Unlock()

	var b strings.Builder
	fmt.Fprintf(&b, "=== GPU Profile: %s ===\n", title)
	gpuUtil := 0.0
	if wallMS > 0 {
		gpuUtil = 100.0 * totGPU / wallMS
	}
	fmt.Fprintf(&b, "Wall=%.2f ms | GPU_DispatchSum=%.2f ms | GPU_CBWall=%.2f ms | GPU/Wall=%.1f%% | CBs=%d | Barriers=%d | Overflow=%v\n",
		wallMS, totGPU, totCBWall, gpuUtil, cbs, barriers, ovf)

	fmt.Fprintf(&b, "\n[By Scope]\n")
	fmt.Fprintf(&b, "%-28s %8s %9s %6s\n", "Scope", "Disps", "GPU_ms", "Share")
	for _, s := range scopes {
		pct := 0.0
		if totGPU > 0 {
			pct = 100.0 * (s.TotalUS / 1000.0) / totGPU
		}
		fmt.Fprintf(&b, "%-28s %8d %9.2f %5.1f%%\n", s.Scope, s.Dispatches, s.TotalUS/1000.0, pct)
	}

	fmt.Fprintf(&b, "\n[Top %d Kernels (Aggregated)]\n", topN)
	fmt.Fprintf(&b, "%-36s %7s %9s %6s %8s %8s %8s %9s\n",
		"Kernel", "Calls", "GPU_ms", "Share", "Avg_us", "Min_us", "Max_us", "AvgWGs")
	for i, k := range kernels {
		if i >= topN {
			break
		}
		pct := 0.0
		if totGPU > 0 {
			pct = 100.0 * (k.TotalUS / 1000.0) / totGPU
		}
		avg := k.TotalUS / float64(k.Calls)
		avgWG := float64(k.TotalWGs) / float64(k.Calls)
		fmt.Fprintf(&b, "%-36s %7d %9.2f %5.1f%% %8.1f %8.1f %8.1f %9.0f\n",
			k.Name, k.Calls, k.TotalUS/1000.0, pct, avg, k.MinUS, k.MaxUS, avgWG)
	}

	fmt.Fprintf(&b, "\n[Top 20 Scope x Kernel]\n")
	fmt.Fprintf(&b, "%-22s %-34s %7s %9s %6s %8s\n", "Scope", "Kernel", "Calls", "GPU_ms", "Share", "Avg_us")
	for i, k := range scopedK {
		if i >= 20 {
			break
		}
		pct := 0.0
		if totGPU > 0 {
			pct = 100.0 * (k.TotalUS / 1000.0) / totGPU
		}
		fmt.Fprintf(&b, "%-22s %-34s %7d %9.2f %5.1f%% %8.1f\n",
			k.Scope, k.Name, k.Calls, k.TotalUS/1000.0, pct, k.TotalUS/float64(k.Calls))
	}

	if len(cpus) > 0 {
		fmt.Fprintf(&b, "\n[CPU / Sync Events]\n")
		fmt.Fprintf(&b, "%-24s %-28s %7s %9s %8s %8s\n", "Scope", "Event", "Calls", "Total_ms", "Avg_us", "Max_us")
		for _, c := range cpus {
			fmt.Fprintf(&b, "%-24s %-28s %7d %9.2f %8.1f %8.1f\n",
				c.Scope, c.Name, c.Calls, c.TotalUS/1000.0, c.TotalUS/float64(c.Calls), c.MaxUS)
		}
	}
	return b.String()
}

// WriteChromeTrace writes recorded GPU dispatch events in Chrome Trace / Perfetto JSON format.
func (p *GPUProfiler) WriteChromeTrace(path string) error {
	p.mu.Lock()
	ev := make([]chromeTraceEvent, len(p.traceEvents))
	copy(ev, p.traceEvents)
	p.mu.Unlock()
	payload := map[string]any{
		"traceEvents": ev,
		"displayTimeUnit": "ms",
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// AttachGPUProfiler attaches (or detaches when prof == nil) a GPUProfiler to the engine.
func (e *Engine) AttachGPUProfiler(prof *GPUProfiler) {
	e.GPUProf = prof
	if e.vkCtx != nil {
		if prof != nil {
			e.vkCtx.Hook = prof
		} else {
			e.vkCtx.Hook = nil
		}
	}
}
