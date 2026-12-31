package envcheck

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/iouring"
)

// Finding describes a single warning or error discovered during environment inspection.
type Finding struct {
	Code     string `json:"code"`
	Severity string `json:"severity"` // "WARN" or "ERROR"
	Message  string `json:"message"`
}

// InspectOptions allows overriding OS/sysfs probes for deterministic unit testing.
type InspectOptions struct {
	HSAInfo         *hsa.Info
	DRMCardDir      string
	ProcIOUringPath string
	SysTHPPath      string
	ProbeIOUring    func() error
	GetMemlockLimit func() (bytes uint64, unlimited bool, err error)
	CPUTopology     *cpuexec.CPUTopology
}

// Report summarizes startup OS and hardware health checks.
type Report struct {
	GPUName           string              `json:"gpu_name,omitempty"`
	CUCount           uint32              `json:"cu_count,omitempty"`
	WaveSize          uint32              `json:"wave_size,omitempty"`
	HSASoPath         string              `json:"hsa_so_path,omitempty"`
	GPUSysfs          hsa.GPUSysfsInfo    `json:"gpu_sysfs"`
	IOUringDisabled   int                 `json:"io_uring_disabled"`
	IOUringOK         bool                `json:"io_uring_ok"`
	IOUringErr        string              `json:"io_uring_err,omitempty"`
	THPEnabled        string              `json:"thp_enabled,omitempty"`
	MemlockLimitBytes uint64              `json:"memlock_limit_bytes,omitempty"`
	MemlockUnlimited  bool                `json:"memlock_unlimited"`
	CPUTopo           cpuexec.CPUTopology `json:"cpu_topology"`
	Warnings          []Finding           `json:"warnings,omitempty"`
	Errors            []Finding           `json:"errors,omitempty"`
	Duration          time.Duration       `json:"duration_ns"`
}

// Degraded reports whether any warning or error was detected.
func (r Report) Degraded() bool {
	return len(r.Errors) > 0 || len(r.Warnings) > 0
}

// HasErrors reports whether any fatal mismatch error was detected.
func (r Report) HasErrors() bool {
	return len(r.Errors) > 0
}

func parseBracketedValue(s string) string {
	s = strings.TrimSpace(s)
	if start := strings.IndexByte(s, '['); start >= 0 {
		if end := strings.IndexByte(s[start+1:], ']'); end >= 0 {
			return s[start+1 : start+1+end]
		}
	}
	return s
}

func parsePCIeSpeedGTs(s string) (float64, bool) {
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return 0, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

func defaultProbeIOUring() error {
	r, err := iouring.NewRing(16)
	if err != nil {
		return err
	}
	r.Close()
	return nil
}

func defaultGetMemlockLimit() (uint64, bool, error) {
	var rl syscall.Rlimit
	// Linux x86_64 RLIMIT_MEMLOCK = 8
	if err := syscall.Getrlimit(8, &rl); err != nil {
		return 0, false, err
	}
	if rl.Cur == ^uint64(0) {
		return 0, true, nil
	}
	return rl.Cur, false, nil
}

// Inspect runs lightweight (<1 ms) OS and hardware health checks without touching the inference hot path.
func Inspect(opts InspectOptions) Report {
	t0 := time.Now()
	rep := Report{
		IOUringDisabled: -1,
	}

	drmDir := opts.DRMCardDir
	if opts.HSAInfo != nil {
		rep.GPUName = opts.HSAInfo.GPUName
		rep.CUCount = opts.HSAInfo.CUCount
		rep.WaveSize = opts.HSAInfo.WaveSize
		rep.HSASoPath = opts.HSAInfo.HSASoPath
		if drmDir == "" {
			drmDir = opts.HSAInfo.DRMCardSysfsDir
		}
	}
	rep.GPUSysfs = hsa.ReadGPUSysfsInfo(drmDir)

	// io_uring sysctl and live setup check
	procIOUring := opts.ProcIOUringPath
	if procIOUring == "" {
		procIOUring = "/proc/sys/kernel/io_uring_disabled"
	}
	if b, err := os.ReadFile(procIOUring); err == nil {
		if v, err2 := strconv.Atoi(strings.TrimSpace(string(b))); err2 == nil {
			rep.IOUringDisabled = v
		}
	}
	probeIOU := opts.ProbeIOUring
	if probeIOU == nil {
		probeIOU = defaultProbeIOUring
	}
	if err := probeIOU(); err != nil {
		rep.IOUringOK = false
		rep.IOUringErr = err.Error()
	} else {
		rep.IOUringOK = true
	}

	// Transparent Huge Pages policy
	thpPath := opts.SysTHPPath
	if thpPath == "" {
		thpPath = "/sys/kernel/mm/transparent_hugepage/enabled"
	}
	if b, err := os.ReadFile(thpPath); err == nil {
		rep.THPEnabled = parseBracketedValue(string(b))
	}

	// RLIMIT_MEMLOCK
	getMemlock := opts.GetMemlockLimit
	if getMemlock == nil {
		getMemlock = defaultGetMemlockLimit
	}
	if bytes, unlim, err := getMemlock(); err == nil {
		rep.MemlockLimitBytes = bytes
		rep.MemlockUnlimited = unlim
	}

	// CPU topology
	if opts.CPUTopology != nil {
		rep.CPUTopo = *opts.CPUTopology
	} else {
		rep.CPUTopo = cpuexec.DetectCPUTopology()
	}

	// Evaluate findings
	evaluateFindings(&rep, opts)

	rep.Duration = time.Since(t0)
	return rep
}

func evaluateFindings(rep *Report, opts InspectOptions) {
	addErr := func(code, msg string) {
		rep.Errors = append(rep.Errors, Finding{Code: code, Severity: "ERROR", Message: msg})
	}
	addWarn := func(code, msg string) {
		rep.Warnings = append(rep.Warnings, Finding{Code: code, Severity: "WARN", Message: msg})
	}

	if opts.HSAInfo != nil {
		if rep.GPUName != "gfx1201" {
			addErr("GPU_ARCH_MISMATCH", fmt.Sprintf("expected GPU gfx1201, got %q", rep.GPUName))
		}
		if rep.CUCount != 64 {
			addWarn("GPU_CU_UNEXPECTED", fmt.Sprintf("expected 64 CUs on R9700, got %d", rep.CUCount))
		}
		if rep.WaveSize != 32 {
			addErr("GPU_WAVESIZE_MISMATCH", fmt.Sprintf("expected WaveSize=32, got %d", rep.WaveSize))
		}
	}
	if rep.GPUSysfs.VRAMTotalBytes > 0 && !rep.GPUSysfs.ReBAREnabled {
		addWarn("REBAR_DEGRADED", fmt.Sprintf("visible VRAM (%d MiB) < total VRAM (%d MiB); Resizable BAR may be disabled",
			rep.GPUSysfs.VisVRAMTotalBytes>>20, rep.GPUSysfs.VRAMTotalBytes>>20))
	}
	if rep.GPUSysfs.PCIeLinkWidth > 0 && rep.GPUSysfs.PCIeLinkWidth < 16 {
		addWarn("PCIE_WIDTH_DEGRADED", fmt.Sprintf("PCIe link width x%d < x16", rep.GPUSysfs.PCIeLinkWidth))
	}
	if rep.GPUSysfs.PCIeLinkSpeed != "" {
		if speed, ok := parsePCIeSpeedGTs(rep.GPUSysfs.PCIeLinkSpeed); ok && speed < 16.0 {
			addWarn("PCIE_SPEED_DEGRADED", fmt.Sprintf("PCIe link speed %q < 16.0 GT/s", rep.GPUSysfs.PCIeLinkSpeed))
		}
	}
	if rep.IOUringDisabled > 0 || !rep.IOUringOK {
		detail := rep.IOUringErr
		if detail == "" {
			detail = fmt.Sprintf("io_uring_disabled=%d", rep.IOUringDisabled)
		}
		addWarn("IO_URING_DEGRADED", fmt.Sprintf("io_uring unavailable (%s); fastload/PLE will fall back to syscall.Pread", detail))
	}
	if rep.THPEnabled == "never" {
		addWarn("THP_DISABLED", "transparent_hugepage is set to 'never' (Tier 2 SysRAM MADV_HUGEPAGE will have no effect)")
	}
	if !rep.MemlockUnlimited && rep.MemlockLimitBytes > 0 && rep.MemlockLimitBytes < (64<<20) {
		addWarn("MEMLOCK_LOW", fmt.Sprintf("RLIMIT_MEMLOCK=%d MiB < 64 MiB; pinned GTT locks may fail", rep.MemlockLimitBytes>>20))
	}
	if !rep.CPUTopo.FromSysfs {
		addWarn("CPU_TOPO_FALLBACK", "sysfs thread_siblings_list unavailable; using half-split CPU topology fallback")
	}
}

// SummaryLines returns a concise one-line status summary followed by any DEGRADED/ERROR findings.
func (r Report) SummaryLines() []string {
	status := "OK"
	if r.HasErrors() {
		status = "ERROR"
	} else if r.Degraded() {
		status = "DEGRADED"
	}
	rebar := "unknown"
	if r.GPUSysfs.VRAMTotalBytes > 0 {
		if r.GPUSysfs.ReBAREnabled {
			rebar = "ON"
		} else {
			rebar = fmt.Sprintf("OFF(%dMiB)", r.GPUSysfs.VisVRAMTotalBytes>>20)
		}
	}
	pcie := "unknown"
	if r.GPUSysfs.PCIeLinkSpeed != "" || r.GPUSysfs.PCIeLinkWidth > 0 {
		pcie = fmt.Sprintf("%s x%d", r.GPUSysfs.PCIeLinkSpeed, r.GPUSysfs.PCIeLinkWidth)
	}
	pwr := "unknown"
	if r.GPUSysfs.PowerCapUW > 0 {
		pwr = fmt.Sprintf("%dW", r.GPUSysfs.PowerCapUW/1_000_000)
	}
	ioStr := "OK"
	if !r.IOUringOK || r.IOUringDisabled > 0 {
		ioStr = "DEGRADED"
	}
	memlock := "unknown"
	if r.MemlockUnlimited {
		memlock = "unlimited"
	} else if r.MemlockLimitBytes > 0 {
		memlock = fmt.Sprintf("%dMiB", r.MemlockLimitBytes>>20)
	}
	fw := fmt.Sprintf("mec=%s mes=%s sdma=%s smc=%s",
		orDash(r.GPUSysfs.Firmware.MEC),
		orDash(r.GPUSysfs.Firmware.MES),
		orDash(r.GPUSysfs.Firmware.SDMA),
		orDash(r.GPUSysfs.Firmware.SMC),
	)
	lines := []string{
		fmt.Sprintf("[envcheck] %s | gpu=%s(cu=%d,w=%d) | ReBAR=%s | PCIe=%s | power=%s | io_uring=%s | THP=%s | memlock=%s | topo_sysfs=%v | fw(%s) | %.2fms",
			status, orDash(r.GPUName), r.CUCount, r.WaveSize, rebar, pcie, pwr, ioStr,
			orDash(r.THPEnabled), memlock, r.CPUTopo.FromSysfs, fw, float64(r.Duration.Microseconds())/1000.0),
	}
	for _, f := range r.Errors {
		lines = append(lines, fmt.Sprintf("[envcheck] ERROR [%s] %s", f.Code, f.Message))
	}
	for _, f := range r.Warnings {
		lines = append(lines, fmt.Sprintf("[envcheck] DEGRADED [%s] %s", f.Code, f.Message))
	}
	return lines
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
