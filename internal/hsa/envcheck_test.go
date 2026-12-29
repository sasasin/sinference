package hsa

import (
	"os"
	"path/filepath"
	"testing"
)

func writeMockSysfsFile(t *testing.T, root, rel, content string) {
	t.Helper()
	p := filepath.Join(root, rel)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestReadGPUSysfsInfoMock(t *testing.T) {
	t.Run("ReBAREnabled", func(t *testing.T) {
		dir := t.TempDir()
		writeMockSysfsFile(t, dir, "mem_info_vram_total", "34208743424")
		writeMockSysfsFile(t, dir, "mem_info_vis_vram_total", "34208743424")
		writeMockSysfsFile(t, dir, "current_link_speed", "32.0 GT/s PCIe")
		writeMockSysfsFile(t, dir, "current_link_width", "16")
		writeMockSysfsFile(t, dir, "hwmon/hwmon1/power1_cap", "275000000")
		writeMockSysfsFile(t, dir, "fw_version/mec_fw_version", "0x00000da2")
		writeMockSysfsFile(t, dir, "fw_version/mes_fw_version", "0x00000097")
		writeMockSysfsFile(t, dir, "fw_version/sdma_fw_version", "0x00798e96")
		writeMockSysfsFile(t, dir, "fw_version/smc_fw_version", "0x00685000")

		info := ReadGPUSysfsInfo(dir)
		if !info.ReBAREnabled {
			t.Fatalf("expected ReBAREnabled=true, got false")
		}
		if info.PCIeLinkSpeed != "32.0 GT/s PCIe" || info.PCIeLinkWidth != 16 {
			t.Fatalf("unexpected PCIe link: %q x%d", info.PCIeLinkSpeed, info.PCIeLinkWidth)
		}
		if info.PowerCapUW != 275000000 {
			t.Fatalf("unexpected PowerCapUW: %d", info.PowerCapUW)
		}
		if info.Firmware.MEC != "0x00000da2" || info.Firmware.MES != "0x00000097" ||
			info.Firmware.SDMA != "0x00798e96" || info.Firmware.SMC != "0x00685000" {
			t.Fatalf("unexpected firmware versions: %+v", info.Firmware)
		}
	})

	t.Run("ReBARDegraded256MiB", func(t *testing.T) {
		dir := t.TempDir()
		writeMockSysfsFile(t, dir, "mem_info_vram_total", "34208743424")
		writeMockSysfsFile(t, dir, "mem_info_vis_vram_total", "268435456")
		writeMockSysfsFile(t, dir, "current_link_speed", "16.0 GT/s PCIe")
		writeMockSysfsFile(t, dir, "current_link_width", "8")

		info := ReadGPUSysfsInfo(dir)
		if info.ReBAREnabled {
			t.Fatalf("expected ReBAREnabled=false for 256 MiB window")
		}
		if info.PCIeLinkWidth != 8 {
			t.Fatalf("unexpected PCIeLinkWidth: %d", info.PCIeLinkWidth)
		}
	})
}

func TestProbeReBARAccessLive(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU ReBAR probe in -short mode")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	res, err := ctx.ProbeReBARAccess()
	if err != nil {
		t.Fatalf("ProbeReBARAccess error: %v", err)
	}
	t.Logf("ProbeReBARAccess: passed=%v offset=%d MiB write=%.2f GB/s detail=%s",
		res.Passed, res.TestedOffsetBytes>>20, res.WriteGBs, res.Detail)
	if !res.Passed {
		t.Fatalf("ProbeReBARAccess failed: %+v", res)
	}
	if res.TestedOffsetBytes <= 256<<20 {
		t.Fatalf("expected tested offset > 256 MiB, got %d", res.TestedOffsetBytes)
	}
}
