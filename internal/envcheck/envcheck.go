package envcheck

import (
	"fmt"
	"time"

	"github.com/sasasin/sinference-core/osenv"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/hsacheck"
)

// Finding describes a warning or error discovered during environment inspection.
type Finding = osenv.Finding

// ProbeResult aliases osenv.ProbeResult.
type ProbeResult = osenv.ProbeResult

// Fingerprint aliases hsacheck.Fingerprint.
type Fingerprint = hsacheck.Fingerprint

// FingerprintDiff aliases hsacheck.FingerprintDiff.
type FingerprintDiff = hsacheck.FingerprintDiff

// VerifiedEnvStamp aliases hsacheck.VerifiedEnvStamp.
type VerifiedEnvStamp = hsacheck.VerifiedEnvStamp

// InspectOptions allows overriding OS/sysfs probes for deterministic unit testing.
type InspectOptions struct {
	HSAInfo         *hsa.Info
	DRMCardDir      string
	ProcIOUringPath string
	SysTHPPath      string
	ProbeIOUring    func() error
	GetMemlockLimit func() (bytes uint64, unlimited bool, err error)
	CPUTopology     *osenv.CPUTopology
}

// Report combines OS health checks (sinference-core/osenv) and GPU checks (sinference-rdna4/hsacheck).
type Report struct {
	GPUName           string            `json:"gpu_name,omitempty"`
	CUCount           uint32            `json:"cu_count,omitempty"`
	WaveSize          uint32            `json:"wave_size,omitempty"`
	HSASoPath         string            `json:"hsa_so_path,omitempty"`
	GPUSysfs          hsa.GPUSysfsInfo  `json:"gpu_sysfs"`
	IOUringDisabled   int               `json:"io_uring_disabled"`
	IOUringOK         bool              `json:"io_uring_ok"`
	IOUringErr        string            `json:"io_uring_err,omitempty"`
	THPEnabled        string            `json:"thp_enabled,omitempty"`
	MemlockLimitBytes uint64            `json:"memlock_limit_bytes,omitempty"`
	MemlockUnlimited  bool              `json:"memlock_unlimited"`
	CPUTopo           osenv.CPUTopology `json:"cpu_topology"`
	Warnings          []Finding         `json:"warnings,omitempty"`
	Errors            []Finding         `json:"errors,omitempty"`
	Duration          time.Duration     `json:"duration_ns"`
}

func (r Report) Degraded() bool  { return len(r.Errors) > 0 || len(r.Warnings) > 0 }
func (r Report) HasErrors() bool { return len(r.Errors) > 0 }

// Inspect runs OS and GPU health checks by composing osenv.InspectOS and hsacheck.InspectGPU.
func Inspect(opts InspectOptions) Report {
	t0 := time.Now()
	gpuRep := hsacheck.InspectGPU(opts.HSAInfo, opts.DRMCardDir)
	osRep := osenv.InspectOS(osenv.OSInspectOptions{
		ProcIOUringPath: opts.ProcIOUringPath,
		SysTHPPath:      opts.SysTHPPath,
		ProbeIOUring:    opts.ProbeIOUring,
		GetMemlockLimit: opts.GetMemlockLimit,
		CPUTopology:     opts.CPUTopology,
	})
	rep := Report{
		GPUName:           gpuRep.GPUName,
		CUCount:           gpuRep.CUCount,
		WaveSize:          gpuRep.WaveSize,
		HSASoPath:         gpuRep.HSASoPath,
		GPUSysfs:          gpuRep.GPUSysfs,
		IOUringDisabled:   osRep.IOUringDisabled,
		IOUringOK:         osRep.IOUringOK,
		IOUringErr:        osRep.IOUringErr,
		THPEnabled:        osRep.THPEnabled,
		MemlockLimitBytes: osRep.MemlockLimitBytes,
		MemlockUnlimited:  osRep.MemlockUnlimited,
		CPUTopo:           osRep.CPUTopo,
		Warnings:          append([]Finding{}, osRep.Warnings...),
		Errors:            append([]Finding{}, osRep.Errors...),
	}
	for _, f := range gpuRep.Warnings {
		rep.Warnings = append(rep.Warnings, Finding{Code: f.Code, Severity: f.Severity, Message: f.Message})
	}
	for _, f := range gpuRep.Errors {
		rep.Errors = append(rep.Errors, Finding{Code: f.Code, Severity: f.Severity, Message: f.Message})
	}
	rep.Duration = time.Since(t0)
	return rep
}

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

func ReadSelfSmapsRollup() (uint64, uint64, error) { return osenv.ReadSelfSmapsRollup() }
func ProbeMadviseEffects() ProbeResult             { return osenv.ProbeMadviseEffects() }
func ProbeODirectNoPageCache(dir string) ProbeResult {
	return osenv.ProbeODirectNoPageCache(dir)
}

func CollectFingerprint(drmCardDir, gpuName, hsaSoPath string) Fingerprint {
	return hsacheck.CollectFingerprint(drmCardDir, gpuName, hsaSoPath)
}
func DiffFingerprints(prev, cur Fingerprint) []FingerprintDiff {
	return hsacheck.DiffFingerprints(prev, cur)
}
func FormatDiffs(diffs []FingerprintDiff) string            { return hsacheck.FormatDiffs(diffs) }
func DefaultVerifiedEnvPath(repoRoot string) string         { return hsacheck.DefaultVerifiedEnvPath(repoRoot) }
func LoadVerifiedEnv(path string) (VerifiedEnvStamp, error) { return hsacheck.LoadVerifiedEnv(path) }
func SaveVerifiedEnv(path string, stamp VerifiedEnvStamp) error {
	return hsacheck.SaveVerifiedEnv(path, stamp)
}
func CheckVerifiedEnv(path string, cur Fingerprint) (string, []FingerprintDiff, VerifiedEnvStamp) {
	return hsacheck.CheckVerifiedEnv(path, cur)
}
