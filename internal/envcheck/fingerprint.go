package envcheck

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/sasasin/sinference/internal/hsa"
)

// Fingerprint uniquely identifies the host OS, GPU firmware, ROCm runtime, compiler, and PCIe/ReBAR state.
type Fingerprint struct {
	KernelRelease string                  `json:"kernel_release,omitempty"`
	GPUName       string                  `json:"gpu_name,omitempty"`
	Firmware      hsa.GPUFirmwareVersions `json:"firmware"`
	HSASoPath     string                  `json:"hsa_so_path,omitempty"`
	HSASoSHA256   string                  `json:"hsa_so_sha256,omitempty"`
	ROCmVersion   string                  `json:"rocm_version,omitempty"`
	GoVersion     string                  `json:"go_version,omitempty"`
	GCCVersion    string                  `json:"gcc_version,omitempty"`
	ReBAREnabled  bool                    `json:"rebar_enabled"`
	PCIeLinkSpeed string                  `json:"pcie_link_speed,omitempty"`
	PCIeLinkWidth int                     `json:"pcie_link_width,omitempty"`
}

// FingerprintDiff describes one field that changed between verified and current environments.
type FingerprintDiff struct {
	Field  string `json:"field"`
	Before string `json:"before"`
	After  string `json:"after"`
}

// VerifiedEnvStamp records the last environment fingerprint that passed verification.
type VerifiedEnvStamp struct {
	VerifiedAt  string      `json:"verified_at"`
	GitCommit   string      `json:"git_commit"`
	Mode        string      `json:"mode"`
	RunDir      string      `json:"run_dir,omitempty"`
	Fingerprint Fingerprint `json:"fingerprint"`
}

func readTrimmedFile(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func readFirstGlob(pattern string) string {
	matches, err := filepath.Glob(pattern)
	if err != nil || len(matches) == 0 {
		return ""
	}
	sort.Strings(matches)
	return readTrimmedFile(matches[0])
}

func detectAMDDRMDir() string {
	matches, err := filepath.Glob("/sys/class/drm/card*/device/fw_version/mec_fw_version")
	if err != nil || len(matches) == 0 {
		return ""
	}
	sort.Strings(matches)
	// .../cardN/device/fw_version/mec_fw_version -> .../cardN/device
	return filepath.Dir(filepath.Dir(matches[0]))
}

func detectHSASoPath(override string) string {
	if override != "" {
		if real, err := filepath.EvalSymlinks(override); err == nil {
			return real
		}
		return override
	}
	var candidates []string
	if rocm := os.Getenv("ROCM_PATH"); rocm != "" {
		candidates = append(candidates, filepath.Join(rocm, "lib", "libhsa-runtime64.so.1"))
	}
	candidates = append(candidates, "/opt/rocm/lib/libhsa-runtime64.so.1")
	if matches, err := filepath.Glob("/opt/rocm/core-*/lib/libhsa-runtime64.so.1"); err == nil && len(matches) > 0 {
		sort.Strings(matches)
		candidates = append(candidates, matches[len(matches)-1])
	}
	for _, c := range candidates {
		if fi, err := os.Stat(c); err == nil && !fi.IsDir() {
			if real, err2 := filepath.EvalSymlinks(c); err2 == nil {
				return real
			}
			return c
		}
	}
	return ""
}

func sha256File(path string) string {
	if path == "" {
		return ""
	}
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

func detectGCCVersion() string {
	for _, cc := range []string{"gcc", "cc"} {
		if _, err := exec.LookPath(cc); err != nil {
			continue
		}
		out, err := exec.CommandContext(context.Background(), cc, "--version").Output()
		if err != nil {
			continue
		}
		line := strings.TrimSpace(strings.SplitN(string(out), "\n", 2)[0])
		if line != "" {
			return line
		}
	}
	return ""
}

// CollectFingerprint gathers the current environment fingerprint without requiring GPU initialization.
func CollectFingerprint(drmCardDir, gpuName, hsaSoPath string) Fingerprint {
	if drmCardDir == "" {
		drmCardDir = detectAMDDRMDir()
	}
	sysInfo := hsa.ReadGPUSysfsInfo(drmCardDir)
	rocmVer := readTrimmedFile("/opt/rocm/.info/version")
	if rocmVer == "" {
		rocmVer = readFirstGlob("/opt/rocm/core-*/.info/version")
	}
	resolvedSO := detectHSASoPath(hsaSoPath)
	return Fingerprint{
		KernelRelease: readTrimmedFile("/proc/sys/kernel/osrelease"),
		GPUName:       gpuName,
		Firmware:      sysInfo.Firmware,
		HSASoPath:     resolvedSO,
		HSASoSHA256:   sha256File(resolvedSO),
		ROCmVersion:   rocmVer,
		GoVersion:     runtime.Version(),
		GCCVersion:    detectGCCVersion(),
		ReBAREnabled:  sysInfo.ReBAREnabled,
		PCIeLinkSpeed: sysInfo.PCIeLinkSpeed,
		PCIeLinkWidth: sysInfo.PCIeLinkWidth,
	}
}

// DiffFingerprints compares two fingerprints and returns every changed field.
func DiffFingerprints(prev, cur Fingerprint) []FingerprintDiff {
	var diffs []FingerprintDiff
	cmpStr := func(field, a, b string) {
		if a != b {
			diffs = append(diffs, FingerprintDiff{Field: field, Before: a, After: b})
		}
	}
	cmpStr("kernel_release", prev.KernelRelease, cur.KernelRelease)
	if prev.GPUName != "" && cur.GPUName != "" {
		cmpStr("gpu_name", prev.GPUName, cur.GPUName)
	}
	cmpStr("firmware.mec", prev.Firmware.MEC, cur.Firmware.MEC)
	cmpStr("firmware.mes", prev.Firmware.MES, cur.Firmware.MES)
	cmpStr("firmware.sdma", prev.Firmware.SDMA, cur.Firmware.SDMA)
	cmpStr("firmware.smc", prev.Firmware.SMC, cur.Firmware.SMC)
	cmpStr("hsa_so_path", prev.HSASoPath, cur.HSASoPath)
	cmpStr("hsa_so_sha256", prev.HSASoSHA256, cur.HSASoSHA256)
	cmpStr("rocm_version", prev.ROCmVersion, cur.ROCmVersion)
	cmpStr("go_version", prev.GoVersion, cur.GoVersion)
	cmpStr("gcc_version", prev.GCCVersion, cur.GCCVersion)
	if prev.ReBAREnabled != cur.ReBAREnabled {
		diffs = append(diffs, FingerprintDiff{
			Field:  "rebar_enabled",
			Before: strconv.FormatBool(prev.ReBAREnabled),
			After:  strconv.FormatBool(cur.ReBAREnabled),
		})
	}
	cmpStr("pcie_link_speed", prev.PCIeLinkSpeed, cur.PCIeLinkSpeed)
	if prev.PCIeLinkWidth != cur.PCIeLinkWidth {
		diffs = append(diffs, FingerprintDiff{
			Field:  "pcie_link_width",
			Before: strconv.Itoa(prev.PCIeLinkWidth),
			After:  strconv.Itoa(cur.PCIeLinkWidth),
		})
	}
	return diffs
}

// FormatDiffs renders FingerprintDiff values as a compact comma-separated string.
func FormatDiffs(diffs []FingerprintDiff) string {
	if len(diffs) == 0 {
		return "none"
	}
	parts := make([]string, len(diffs))
	for i, d := range diffs {
		before := d.Before
		after := d.After
		if len(before) > 16 && strings.HasSuffix(d.Field, "sha256") {
			before = before[:12] + "..."
		}
		if len(after) > 16 && strings.HasSuffix(d.Field, "sha256") {
			after = after[:12] + "..."
		}
		parts[i] = fmt.Sprintf("%s:%s->%s", d.Field, before, after)
	}
	return strings.Join(parts, ", ")
}

// DefaultVerifiedEnvPath returns verifylogs/last_verified_env.json under repoRoot.
func DefaultVerifiedEnvPath(repoRoot string) string {
	return filepath.Join(repoRoot, "verifylogs", "last_verified_env.json")
}

// LoadVerifiedEnv reads a previously saved VerifiedEnvStamp JSON file.
func LoadVerifiedEnv(path string) (VerifiedEnvStamp, error) {
	var stamp VerifiedEnvStamp
	b, err := os.ReadFile(path)
	if err != nil {
		return stamp, err
	}
	if err := json.Unmarshal(b, &stamp); err != nil {
		return stamp, err
	}
	return stamp, nil
}

// SaveVerifiedEnv persists a VerifiedEnvStamp JSON file atomically.
func SaveVerifiedEnv(path string, stamp VerifiedEnvStamp) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(stamp, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// CheckVerifiedEnv compares cur against the last verified environment stamp.
// Returns status in {"MATCH", "STALE", "NO_BASELINE"}.
func CheckVerifiedEnv(path string, cur Fingerprint) (status string, diffs []FingerprintDiff, stamp VerifiedEnvStamp) {
	stamp, err := LoadVerifiedEnv(path)
	if err != nil {
		return "NO_BASELINE", nil, VerifiedEnvStamp{}
	}
	diffs = DiffFingerprints(stamp.Fingerprint, cur)
	if len(diffs) > 0 {
		return "STALE", diffs, stamp
	}
	return "MATCH", nil, stamp
}
