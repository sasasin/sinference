package hsa

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

// TestProbeROCm10_PersistingL2Cache probes HSA Ext 1.33 GL2 persisting L2 cache size control
// on gfx1201 (R9700). If max > 0, it A/B benchmarks a hot working-set (THLoadHT) + streaming
// thrasher (THLoadNT) kernel across persisting = 0 / 16 / 32 / 48 MiB.
func TestProbeROCm10_PersistingL2Cache(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 persisting L2 probe in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	cur, mx, err := ctx.QueryPersistingL2CacheSize()
	t.Logf("[Probe 5B-1 PersistingL2] Query: cur=%d MiB (%d B), max=%d MiB (%d B), err=%v",
		cur/(1024*1024), cur, mx/(1024*1024), mx, err)
	if err != nil || mx == 0 {
		t.Logf("[Probe 5B-1 PersistingL2] UNSUPPORTED or disabled on this HW/driver (max=%d, err=%v)", mx, err)
		return
	}

	// Build a probe kernel reading hotBuf (16 MiB, THLoadHT) and streaming streamBuf (128 MiB, THLoadNT).
	// kernarg: hotAddr(0), streamAddr(8), outAddr(16), hotCount(24, vec4), streamCount(28, vec4), iters(32)
	a := rdna4.NewAsm()
	a.SLoadB64(4, 0, 0)  // s[4:5] = hotAddr
	a.SLoadB64(6, 0, 8)  // s[6:7] = streamAddr
	a.SLoadB64(8, 0, 16) // s[8:9] = outAddr
	a.SLoadB32(10, 0, 24)
	a.SLoadB32(11, 0, 28)
	a.SLoadB32(12, 0, 32)
	a.SWaitKMCnt(0)

	// global tid = wgIdX * 256 + lid
	a.SMovB32Lit(13, 256)
	a.SMulI32(13, 2, 13)              // s13 = wgIdX * 256
	a.VAddNcU32(0, 13, rdna4.VReg(0)) // v0 = tid
	a.VMovB32(1, rdna4.SImm(0))       // v1 = acc
	a.VMovB32(2, rdna4.SImm(0))       // v2 = iter
	a.SMovB32Lit(14, 0xFFFFFFFF)
	a.SAddCoU32(15, 11, 14) // s15 = streamMask
	a.SAddCoU32(14, 10, 14) // s14 = hotMask
	a.Label("outer")
	a.VMovB32(5, rdna4.SImm(0))
	a.Label("inner")
	a.VLshlrevB32(6, rdna4.SImm(14), 5) // v6 = step * 16384
	a.VAddNcU32(6, rdna4.VReg(0), 6)    // v6 = tid + step*16384
	a.VAndB32(7, 14, 6)                 // v7 = hotIdx
	a.VLshlrevB32(7, rdna4.SImm(4), 7)  // byte off
	a.GlobalLoadB128Ex(8, 7, 4, 0, rdna4.THLoadHT, rdna4.ScopeDEV)
	a.VAndB32(12, 15, 6) // streamIdx
	a.VLshlrevB32(12, rdna4.SImm(4), 12)
	a.GlobalLoadB128Ex(16, 12, 6, 0, rdna4.THLoadNT, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)
	a.VAddNcU32(1, rdna4.VReg(8), 1)
	a.VAddNcU32(1, rdna4.VReg(16), 1)
	a.VAddNcU32(5, rdna4.SImm(1), 5)
	a.VCmpGtU32(rdna4.SImm(32), 5) // 32 > v5 <=> v5 < 32
	a.SCBranchVccNZ("inner")
	a.VAddNcU32(2, rdna4.SImm(1), 2)
	a.VCmpGtU32(12, 2) // s12 > v2 <=> v2 < iters
	a.SCBranchVccNZ("outer")
	// Store thread 0 result to suppress dead-code elimination
	a.VCmpEqU32(rdna4.SImm(0), 0)
	a.SMovB32(16, rdna4.RegExecLo)
	a.SAndB32(rdna4.RegExecLo, rdna4.RegExecLo, rdna4.RegVccLo)
	a.VMovB32(20, rdna4.SImm(0))
	a.GlobalStoreB32Ex(20, 1, 8, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SMovB32(rdna4.RegExecLo, 16)
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("finalize persisting L2 probe kernel: %v", err)
	}
	kern, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_persisting_l2",
		VGPRCount:   32,
		SGPRCount:   32,
		KernargSize: 48,
		MaxWGSize:   256,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("LoadSpec: %v", err)
	}
	defer kern.Destroy()

	const hotBytes = 16 * 1024 * 1024
	const streamBytes = 128 * 1024 * 1024
	hotBuf, err := ctx.AllocVRAM(hotBytes)
	if err != nil {
		t.Fatalf("AllocVRAM hot: %v", err)
	}
	defer hotBuf.Free()
	streamBuf, err := ctx.AllocVRAM(streamBytes)
	if err != nil {
		t.Fatalf("AllocVRAM stream: %v", err)
	}
	defer streamBuf.Free()
	outBuf, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine out: %v", err)
	}
	defer outBuf.Free()

	tsPool, err := ctx.NewTimestampPool(8)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(16*1024, 16*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}

	var args struct {
		HotAddr     uint64
		StreamAddr  uint64
		OutAddr     uint64
		HotCount    uint32
		StreamCount uint32
		Iters       uint32
		Pad         uint32
	}
	args.HotAddr = hotBuf.Addr
	args.StreamAddr = streamBuf.Addr
	args.OutAddr = outBuf.Addr
	args.HotCount = hotBytes / 16
	args.StreamCount = streamBytes / 16
	args.Iters = 16

	rec.Reset()
	ctx.RecordWriteTimestamp(rec, tsPool, 0)
	if err := ctx.RecordDispatch(rec, kern, unsafe.Pointer(&args), uint64(unsafe.Sizeof(args)), D3(64, 1, 1)); err != nil {
		t.Fatalf("RecordDispatch: %v", err)
	}
	ctx.RecordWriteTimestamp(rec, tsPool, 1)

	sizes := []uint64{0, 16 << 20, 32 << 20, 48 << 20}
	defer func() { _ = ctx.SetPersistingL2CacheSize(0) }()
	for _, sz := range sizes {
		if sz > mx {
			continue
		}
		errSet := ctx.SetPersistingL2CacheSize(sz)
		curAfter, _, _ := ctx.QueryPersistingL2CacheSize()
		if errSet != nil {
			t.Logf("[Probe 5B-1] SetPersistingL2CacheSize(%d MiB) ERROR: %v", sz>>20, errSet)
			continue
		}
		// Warmup + best of 5
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("run sz=%d: %v", sz, err)
		}
		bestUS := 1e9
		for rep := range 5 {
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("run sz=%d rep=%d: %v", sz, rep, err)
			}
			us := PM4TicksToUS(tsPool.Read(0, 2)[1] - tsPool.Read(0, 2)[0])
			if us < bestUS {
				bestUS = us
			}
		}
		totalBytes := float64(64 * 256 * 32 * 16 * 2 * 16) // threads*steps*iters*2buf*16B
		gbps := (totalBytes / 1e9) / (bestUS / 1e6)
		t.Logf("[Probe 5B-1] req=%2d MiB (actual=%2d MiB): best=%.1f us (%.1f GB/s)",
			sz>>20, curAfter>>20, bestUS, gbps)
	}
}

// TestProbeROCm10_AISFileRead probes experimental hsa_amd_ais_file_read (GPU Direct Storage)
// on gfx1201 vs pread + SDMA H2D.
func TestProbeROCm10_AISFileRead(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 AIS file read probe in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	// Create a 64 MiB temporary file in current working dir / tmp on NVMe (try model dir or os.TempDir).
	const testSize = 64 * 1024 * 1024
	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "ais_probe.bin")
	fWrite, err := os.Create(path)
	if err != nil {
		t.Fatalf("create temp file: %v", err)
	}
	chunk := make([]byte, 4*1024*1024)
	for i := range chunk {
		chunk[i] = byte((i*131 + 17) & 0xFF)
	}
	for off := 0; off < testSize; off += len(chunk) {
		if _, err := fWrite.Write(chunk); err != nil {
			_ = fWrite.Close()
			t.Fatalf("write temp file: %v", err)
		}
	}
	_ = fWrite.Sync()
	_ = fWrite.Close()

	// Open with O_RDONLY | O_DIRECT (typical GDS/NVMe bypass) and regular O_RDONLY.
	for _, tc := range []struct {
		name  string
		flags int
	}{
		{"O_RDONLY|O_DIRECT", os.O_RDONLY | syscall.O_DIRECT},
		{"O_RDONLY", os.O_RDONLY},
	} {
		f, err := os.OpenFile(path, tc.flags, 0)
		if err != nil {
			t.Logf("[Probe 5B-2 AIS] open(%s): %v", tc.name, err)
			continue
		}
		for _, mode := range []struct {
			name   string
			cpuAcc bool
		}{
			{"AllocVRAM", false},
			{"AllocVRAM+CPUAccess", true},
		} {
			vbuf, err := ctx.AllocVRAM(testSize)
			if err != nil {
				t.Fatalf("AllocVRAM: %v", err)
			}
			if mode.cpuAcc {
				if err := vbuf.AllowCPUAccess(); err != nil {
					vbuf.Free()
					t.Logf("[Probe 5B-2 AIS] %s %s AllowCPUAccess err: %v", tc.name, mode.name, err)
					continue
				}
			}
			for _, sz := range []uint64{4 << 20, 64 << 20} {
				t0 := time.Now()
				copied, ast, err := ctx.AISFileRead(int(f.Fd()), vbuf.Ptr, sz, 0)
				dt := time.Since(t0)
				if err != nil {
					t.Logf("[Probe 5B-2 AIS] %-17s | %-19s | %2d MiB -> ERR: %v (copied=%d, ais_status=%d)",
						tc.name, mode.name, sz>>20, err, copied, ast)
				} else {
					gbps := (float64(copied) / 1e9) / dt.Seconds()
					t.Logf("[Probe 5B-2 AIS] %-17s | %-19s | %2d MiB -> OK in %.2f ms (%.2f GB/s, copied=%d, status=%d)",
						tc.name, mode.name, sz>>20, float64(dt.Microseconds())/1000.0, gbps, copied, ast)
				}
			}
			vbuf.Free()
		}
		_ = f.Close()
	}

	// Baseline: pread (O_DIRECT) into pinned HostFine + SDMA H2D -> VRAM for 64 MiB
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err == nil {
		defer func() { _ = f.Close() }()
		hostBuf, err := ctx.AllocHostFine(testSize)
		if err != nil {
			t.Fatalf("AllocHostFine: %v", err)
		}
		defer hostBuf.Free()
		vbuf, err := ctx.AllocVRAM(testSize)
		if err != nil {
			t.Fatalf("AllocVRAM: %v", err)
		}
		defer vbuf.Free()
		t0 := time.Now()
		n, err := syscall.Pread(int(f.Fd()), hostBuf.Bytes(), 0)
		tRead := time.Since(t0)
		t1 := time.Now()
		errSDMA := ctx.SDMACopySync(vbuf.Ptr, true, hostBuf.Ptr, false, testSize, ctx.DefaultSDMAEngine())
		tSDMA := time.Since(t1)
		totalS := (tRead + tSDMA).Seconds()
		t.Logf("[Probe 5B-2 Baseline] O_DIRECT pread(64 MiB)=%.2f ms (%.2f GB/s, n=%d, err=%v) + SDMA=%.2f ms (%.2f GB/s, err=%v) -> total=%.2f ms (%.2f GB/s)",
			float64(tRead.Microseconds())/1000.0, (float64(testSize)/1e9)/tRead.Seconds(), n, err,
			float64(tSDMA.Microseconds())/1000.0, (float64(testSize)/1e9)/tSDMA.Seconds(), errSDMA,
			totalS*1000.0, (float64(testSize)/1e9)/totalS)
	}

	// Also log live power1_average / cap for reference.
	if ctx.Info.DRMCardSysfsDir != "" {
		matches, _ := filepath.Glob(filepath.Join(ctx.Info.DRMCardSysfsDir, "hwmon", "hwmon*", "power1_average"))
		for _, m := range matches {
			if b, err := os.ReadFile(m); err == nil {
				if uw, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64); err == nil {
					t.Logf("[Probe 5B Info] %s = %.1f W", m, float64(uw)/1e6)
				}
			}
		}
	}
}

var (
	reProbeMunmap = regexp.MustCompile(`munmap\((0x[0-9a-f]+),\s*(\d+)\)\s*=\s*0`)
	reProbeMbind  = regexp.MustCompile(`mbind\((0x[0-9a-f]+),\s*(\d+),\s*MPOL_DEFAULT,.*\)\s*=\s*-1\s+EFAULT`)
)

func countDoubleMunmapTriplets(trace string, targetSize string) int {
	lines := strings.Split(trace, "\n")
	count := 0
	for i := 0; i+2 < len(lines); i++ {
		m1 := reProbeMunmap.FindStringSubmatch(lines[i])
		if len(m1) < 3 || m1[2] != targetSize {
			continue
		}
		m2 := reProbeMbind.FindStringSubmatch(lines[i+1])
		m3 := reProbeMunmap.FindStringSubmatch(lines[i+2])
		if len(m2) >= 3 && len(m3) >= 3 && m2[1] == m1[1] && m2[2] == m1[2] && m3[1] == m1[1] && m3[2] == m1[2] {
			count++
		}
	}
	return count
}

// TestProbeROCm10_HostPoolFreeDoubleMunmapHelper is invoked under strace by
// TestProbeROCm10_HostPoolFreeDoubleMunmap to bypass globalHostPool and trigger raw hsakmt frees.
func TestProbeROCm10_HostPoolFreeDoubleMunmapHelper(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 double munmap probe helper in -short")
	}
	if os.Getenv("SINFERENCE_TEST_DOUBLE_MUNMAP_HELPER") != "1" {
		t.Skip("helper invoked only by TestProbeROCm10_HostPoolFreeDoubleMunmap")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	const sz uint64 = 32768
	hf, err := ctx.allocHostFineUncached(sz)
	if err != nil {
		t.Fatalf("allocHostFineUncached: %v", err)
	}
	if err := hf.FreeErr(); err != nil {
		t.Fatalf("HostFine FreeErr: %v", err)
	}
	ka, err := ctx.allocKernargUncached(sz)
	if err != nil {
		t.Fatalf("allocKernargUncached: %v", err)
	}
	if err := ka.FreeErr(); err != nil {
		t.Fatalf("Kernarg FreeErr: %v", err)
	}
}

// TestProbeROCm10_HostPoolFreeDoubleMunmap checks whether libhsa-runtime64.so.1 still emits
// munmap -> mbind(-1 EFAULT) -> munmap when freeing cpu_fine_pool / cpu_kernarg_pool buffers.
func TestProbeROCm10_HostPoolFreeDoubleMunmap(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 double munmap probe in -short")
	}
	stracePath, err := exec.LookPath("strace")
	if err != nil {
		t.Logf("[Probe ROCm10 DoubleMunmap] strace not available: %v", err)
		return
	}
	tracePath := filepath.Join(t.TempDir(), "strace.log")
	cmd := exec.CommandContext(context.Background(), stracePath,
		"-f", "-e", "trace=munmap,mbind", "-o", tracePath,
		os.Args[0], "-test.v", "-test.count=1", "-test.run", "^TestProbeROCm10_HostPoolFreeDoubleMunmapHelper$")
	cmd.Env = append(os.Environ(), "SINFERENCE_TEST_DOUBLE_MUNMAP_HELPER=1")
	out, runErr := cmd.CombinedOutput()
	if runErr != nil {
		t.Fatalf("strace helper failed: %v\n%s", runErr, string(out))
	}
	traceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatalf("read strace log: %v", err)
	}
	triplets := countDoubleMunmapTriplets(string(traceBytes), "32768")
	status := "FIXED"
	if triplets > 0 {
		status = "AFFECTED"
	}
	t.Logf("[Probe ROCm10 DoubleMunmap] STATUS=%s triplets_32k=%d (want 0 once hsakmt is fixed)", status, triplets)
}
