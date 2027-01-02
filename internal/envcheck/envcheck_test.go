package envcheck

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func writeMockFile(t *testing.T, p, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func makeHealthyMockOpts(t *testing.T) InspectOptions {
	t.Helper()
	root := t.TempDir()
	drm := filepath.Join(root, "drm")
	writeMockFile(t, filepath.Join(drm, "mem_info_vram_total"), "34208743424")
	writeMockFile(t, filepath.Join(drm, "mem_info_vis_vram_total"), "34208743424")
	writeMockFile(t, filepath.Join(drm, "current_link_speed"), "32.0 GT/s PCIe")
	writeMockFile(t, filepath.Join(drm, "current_link_width"), "16")
	writeMockFile(t, filepath.Join(drm, "hwmon", "hwmon1", "power1_cap"), "275000000")
	writeMockFile(t, filepath.Join(drm, "fw_version", "mec_fw_version"), "0xda2")
	writeMockFile(t, filepath.Join(drm, "fw_version", "mes_fw_version"), "0x97")
	writeMockFile(t, filepath.Join(drm, "fw_version", "sdma_fw_version"), "0x798e96")
	writeMockFile(t, filepath.Join(drm, "fw_version", "smc_fw_version"), "0x685000")

	iou := filepath.Join(root, "io_uring_disabled")
	writeMockFile(t, iou, "0")
	thp := filepath.Join(root, "thp")
	writeMockFile(t, thp, "always [madvise] never")
	topo := cpuexec.CPUTopology{
		PhysicalCores: []int{0, 1, 2, 3},
		SMTSiblings:   []int{4, 5, 6, 7},
		FromSysfs:     true,
	}
	return InspectOptions{
		HSAInfo: &hsa.Info{
			GPUName:         "gfx1201",
			CUCount:         64,
			WaveSize:        32,
			DRMCardSysfsDir: drm,
		},
		ProcIOUringPath: iou,
		SysTHPPath:      thp,
		ProbeIOUring:    func() error { return nil },
		GetMemlockLimit: func() (uint64, bool, error) { return 0, true, nil },
		CPUTopology:     &topo,
	}
}

func hasFinding(list []Finding, code string) bool {
	for _, f := range list {
		if f.Code == code {
			return true
		}
	}
	return false
}

func TestInspectHealthyAndDegradedCases(t *testing.T) {
	okRep := Inspect(makeHealthyMockOpts(t))
	if okRep.Degraded() {
		t.Fatalf("expected healthy report, got errors=%v warnings=%v", okRep.Errors, okRep.Warnings)
	}
	lines := okRep.SummaryLines()
	if len(lines) != 1 || !strings.Contains(lines[0], "[envcheck] OK") {
		t.Fatalf("unexpected summary lines: %v", lines)
	}

	// GPU arch mismatch + wave size mismatch
	o1 := makeHealthyMockOpts(t)
	o1.HSAInfo.GPUName = "gfx1100"
	o1.HSAInfo.WaveSize = 64
	r1 := Inspect(o1)
	if !hasFinding(r1.Errors, "GPU_ARCH_MISMATCH") || !hasFinding(r1.Errors, "GPU_WAVESIZE_MISMATCH") {
		t.Fatalf("expected GPU mismatch errors, got %+v", r1.Errors)
	}

	// ReBAR degraded + PCIe degraded
	o2 := makeHealthyMockOpts(t)
	writeMockFile(t, filepath.Join(o2.HSAInfo.DRMCardSysfsDir, "mem_info_vis_vram_total"), "268435456")
	writeMockFile(t, filepath.Join(o2.HSAInfo.DRMCardSysfsDir, "current_link_width"), "8")
	writeMockFile(t, filepath.Join(o2.HSAInfo.DRMCardSysfsDir, "current_link_speed"), "8.0 GT/s PCIe")
	r2 := Inspect(o2)
	for _, code := range []string{"REBAR_DEGRADED", "PCIE_WIDTH_DEGRADED", "PCIE_SPEED_DEGRADED"} {
		if !hasFinding(r2.Warnings, code) {
			t.Fatalf("missing warning %s in %+v", code, r2.Warnings)
		}
	}

	// io_uring degraded + THP never + memlock low + CPU topo fallback
	o3 := makeHealthyMockOpts(t)
	writeMockFile(t, o3.ProcIOUringPath, "2")
	o3.ProbeIOUring = func() error { return errors.New("operation not permitted") }
	writeMockFile(t, o3.SysTHPPath, "always madvise [never]")
	o3.GetMemlockLimit = func() (uint64, bool, error) { return 8 << 20, false, nil }
	o3.CPUTopology.FromSysfs = false
	r3 := Inspect(o3)
	for _, code := range []string{"IO_URING_DEGRADED", "THP_DISABLED", "MEMLOCK_LOW", "CPU_TOPO_FALLBACK"} {
		if !hasFinding(r3.Warnings, code) {
			t.Fatalf("missing warning %s in %+v", code, r3.Warnings)
		}
	}
}

func TestProbeMadviseEffects(t *testing.T) {
	res := ProbeMadviseEffects()
	t.Logf("ProbeMadviseEffects: passed=%v detail=%s dur=%v", res.Passed, res.Detail, res.Duration)
	if !res.Passed {
		t.Fatalf("ProbeMadviseEffects failed: %+v", res)
	}
}

func TestProbeODirectNoPageCache(t *testing.T) {
	res := ProbeODirectNoPageCache(".")
	t.Logf("ProbeODirectNoPageCache: passed=%v skipped=%v detail=%s dur=%v", res.Passed, res.Skipped, res.Detail, res.Duration)
	if !res.Passed {
		t.Fatalf("ProbeODirectNoPageCache failed: %+v", res)
	}
}
