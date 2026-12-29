package hsa

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unsafe"
)

// GPUFirmwareVersions captures AMDGPU firmware revisions exposed in DRM sysfs.
type GPUFirmwareVersions struct {
	MEC  string `json:"mec,omitempty"`
	MES  string `json:"mes,omitempty"`
	SDMA string `json:"sdma,omitempty"`
	SMC  string `json:"smc,omitempty"`
}

// GPUSysfsInfo captures static/live GPU health attributes read from DRM sysfs.
type GPUSysfsInfo struct {
	DRMCardDir        string              `json:"drm_card_dir,omitempty"`
	VRAMTotalBytes    uint64              `json:"vram_total_bytes,omitempty"`
	VisVRAMTotalBytes uint64              `json:"vis_vram_total_bytes,omitempty"`
	ReBAREnabled      bool                `json:"rebar_enabled"`
	PCIeLinkSpeed     string              `json:"pcie_link_speed,omitempty"`
	PCIeLinkWidth     int                 `json:"pcie_link_width,omitempty"`
	PowerCapUW        uint64              `json:"power_cap_uw,omitempty"`
	Firmware          GPUFirmwareVersions `json:"firmware"`
}

// ReBARProbeResult reports the outcome of testing CPU direct VRAM writes past 256 MiB.
type ReBARProbeResult struct {
	Passed            bool    `json:"passed"`
	TestedOffsetBytes uint64  `json:"tested_offset_bytes"`
	WriteGBs          float64 `json:"write_gbs"`
	Detail            string  `json:"detail"`
}

func readSysfsString(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func readSysfsUint64(path string) uint64 {
	s := readSysfsString(path)
	if s == "" {
		return 0
	}
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		return 0
	}
	return v
}

// ReadGPUSysfsInfo inspects a Linux AMDGPU DRM device sysfs directory (e.g. /sys/class/drm/card1/device).
// Missing files leave their corresponding fields zero-valued so callers can test partial/mock trees cleanly.
func ReadGPUSysfsInfo(drmCardDir string) GPUSysfsInfo {
	info := GPUSysfsInfo{DRMCardDir: drmCardDir}
	if drmCardDir == "" {
		return info
	}
	info.VRAMTotalBytes = readSysfsUint64(filepath.Join(drmCardDir, "mem_info_vram_total"))
	info.VisVRAMTotalBytes = readSysfsUint64(filepath.Join(drmCardDir, "mem_info_vis_vram_total"))
	if info.VRAMTotalBytes > 0 && info.VisVRAMTotalBytes > 0 && info.VisVRAMTotalBytes >= (info.VRAMTotalBytes/100)*95 {
		info.ReBAREnabled = true
	}
	info.PCIeLinkSpeed = readSysfsString(filepath.Join(drmCardDir, "current_link_speed"))
	if wStr := readSysfsString(filepath.Join(drmCardDir, "current_link_width")); wStr != "" {
		if w, err := strconv.Atoi(wStr); err == nil {
			info.PCIeLinkWidth = w
		}
	}
	if hwmonMatches, err := filepath.Glob(filepath.Join(drmCardDir, "hwmon", "hwmon*", "power1_cap")); err == nil && len(hwmonMatches) > 0 {
		sort.Strings(hwmonMatches)
		info.PowerCapUW = readSysfsUint64(hwmonMatches[0])
	}
	fwDir := filepath.Join(drmCardDir, "fw_version")
	info.Firmware = GPUFirmwareVersions{
		MEC:  readSysfsString(filepath.Join(fwDir, "mec_fw_version")),
		MES:  readSysfsString(filepath.Join(fwDir, "mes_fw_version")),
		SDMA: readSysfsString(filepath.Join(fwDir, "sdma_fw_version")),
		SMC:  readSysfsString(filepath.Join(fwDir, "smc_fw_version")),
	}
	return info
}

// QuerySysfsInfo reads ReBAR, PCIe link, power1_cap, and firmware revisions for this Context's GPU.
func (c *Context) QuerySysfsInfo() GPUSysfsInfo {
	if c == nil {
		return GPUSysfsInfo{}
	}
	return ReadGPUSysfsInfo(c.Info.DRMCardSysfsDir)
}

// ProbeReBARAccess allocates a 260 MiB VRAM buffer (> 256 MiB legacy BAR window), enables CPU access,
// writes and verifies a 1 MiB pattern at offset 0 and offset 258 MiB, and measures effective CPU write bandwidth.
func (c *Context) ProbeReBARAccess() (ReBARProbeResult, error) {
	const (
		allocBytes  uint64 = 260 << 20
		testOffset  uint64 = 258 << 20
		chunkBytes  uint64 = 1 << 20
		chunkDwords int    = int(chunkBytes / 4)
		minWriteGBs        = 0.5
	)
	buf, err := c.AllocVRAM(allocBytes)
	if err != nil {
		return ReBARProbeResult{}, fmt.Errorf("ProbeReBARAccess: AllocVRAM(%d MiB): %w", allocBytes>>20, err)
	}
	defer buf.Free()

	if err := buf.AllowCPUAccess(); err != nil {
		return ReBARProbeResult{
			Passed:            false,
			TestedOffsetBytes: testOffset,
			Detail:            fmt.Sprintf("AllowCPUAccess failed: %v", err),
		}, nil
	}

	s0 := unsafe.Slice((*uint32)(buf.Ptr), chunkDwords)
	sHi := unsafe.Slice((*uint32)(unsafe.Add(buf.Ptr, testOffset)), chunkDwords)

	t0 := time.Now()
	for i := 0; i < chunkDwords; i++ {
		s0[i] = uint32(0xA5A50000) ^ uint32(i)
	}
	for i := 0; i < chunkDwords; i++ {
		sHi[i] = uint32(0x5A5A0000) ^ uint32(i*3+7)
	}
	elapsed := time.Since(t0).Seconds()
	gbps := 0.0
	if elapsed > 0 {
		gbps = float64(2*chunkBytes) / 1e9 / elapsed
	}

	for i := 0; i < chunkDwords; i += 64 {
		want0 := uint32(0xA5A50000) ^ uint32(i)
		wantHi := uint32(0x5A5A0000) ^ uint32(i*3+7)
		if s0[i] != want0 || sHi[i] != wantHi {
			return ReBARProbeResult{
				Passed:            false,
				TestedOffsetBytes: testOffset,
				WriteGBs:          gbps,
				Detail:            fmt.Sprintf("mismatch at dw=%d (lo=0x%x/0x%x hi=0x%x/0x%x)", i, s0[i], want0, sHi[i], wantHi),
			}, nil
		}
	}
	if gbps < minWriteGBs {
		return ReBARProbeResult{
			Passed:            false,
			TestedOffsetBytes: testOffset,
			WriteGBs:          gbps,
			Detail:            fmt.Sprintf("CPU direct VRAM write bandwidth %.2f GB/s < %.2f GB/s", gbps, minWriteGBs),
		}, nil
	}
	return ReBARProbeResult{
		Passed:            true,
		TestedOffsetBytes: testOffset,
		WriteGBs:          gbps,
		Detail:            fmt.Sprintf("2x1 MiB R/W verified at 0 and %d MiB (%.2f GB/s)", testOffset>>20, gbps),
	}, nil
}
