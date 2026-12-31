package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront4AQ6KMicrobench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(512*1024, 128*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		BuildMatVecQ6KT1FastSpec(2),        // MatVecQ6K_T1_8R
		BuildMatVecQ6KT1FastSpec(4),        // MatVecQ6K_T1_16R
		BuildMatVecQ6KT1FastSpec(8),        // MatVecQ6K_T1_32R
		BuildMatVecQ6KCoopV2RawSpec(4, 2),  // MatVecQ6K_CoopV2_4W_2R (8 rows/WG)
		BuildMatVecQ6KCoopV2RawSpec(4, 4),  // MatVecQ6K_CoopV2_4W_4R (16 rows/WG)
		BuildMatVecQ6KCoopV2RawSpec(4, 8),  // MatVecQ6K_CoopV2_4W_8R (32 rows/WG)
		BuildMatVecQ6KCoopV2RawSpec(4, 16), // MatVecQ6K_CoopV2_4W_16R (64 rows/WG)
		BuildMatVecQ6KCoopWMMARawSpec("MatVecQ6K_CoopWMMA_16R", 16),
		BuildMatVecQ6KCoopWMMARawSpec("MatVecQ6K_CoopWMMA_64R", 64),
		MatVecQ8_0_SoA_BatchV2Spec(1),   // Live roofline reference
		MatVecQ8_0_SoA_CoopFP16V3Spec(), // Live roofline reference
	}
	for _, sp := range specs {
		t.Logf("Spec %-26s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%3d Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, sp.WGPModeZero, sp.MaxWGSize, len(sp.Code)*4)
	}

	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	kMap := make(map[string]*hsa.Kernel, len(specs))
	wgMap := make(map[string]uint32, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kMap[sp.Name] = k
		wgMap[sp.Name] = sp.MaxWGSize
	}

	// Single largest weight buffer (248320 x 2560 Q6_K = 521.47 MB; Q8_0 SoA 248320 x 2560 = 675.43 MB?
	// Keep 248320 x 2560 Q6_K size and use 191680 x 2560 Q8_0 SoA = 521.37 MB for exact roofline match!)
	bWSize := uint64(248320) * uint64(2560/256) * 210
	bW, err := ctx.AllocVRAM(bWSize)
	if err != nil {
		t.Fatalf("AllocVRAM(%d): %v", bWSize, err)
	}
	defer bW.Free()

	hPat, err := ctx.AllocHostFine(16 << 20)
	if err != nil {
		t.Fatalf("AllocHostFine: %v", err)
	}
	defer hPat.Free()
	pb := hPat.Bytes()
	for i := 0; i < len(pb); i += 4 {
		pb[i] = 0x11
		pb[i+1] = 0x22
		pb[i+2] = 0x33
		pb[i+3] = 0x00
	}
	eng := ctx.DefaultSDMAEngine()
	for off := uint64(0); off < bW.Size; off += hPat.Size {
		n := hPat.Size
		if off+n > bW.Size {
			n = bW.Size - off
		}
		if err := ctx.SDMACopySync(unsafe.Add(bW.Ptr, off), true, hPat.Ptr, false, n, eng); err != nil {
			t.Fatalf("SDMACopySync fill W: %v", err)
		}
	}

	// Initialize bX with finite floats (0.01f) via SDMA
	const xBytes = 16 * 6144 * 4
	bX, err := ctx.AllocVRAM(xBytes)
	if err != nil {
		t.Fatalf("AllocVRAM X: %v", err)
	}
	defer bX.Free()
	xf := hPat.F32Slice()[:xBytes/4]
	bits := math.Float32bits(0.01)
	for i := range xf {
		xf[i] = math.Float32frombits(bits)
	}
	if err := ctx.SDMACopySync(bX.Ptr, true, hPat.Ptr, false, xBytes, eng); err != nil {
		t.Fatalf("SDMACopySync fill X: %v", err)
	}

	bY, err := ctx.AllocVRAM(16 * 248320 * 4)
	if err != nil {
		t.Fatalf("AllocVRAM Y: %v", err)
	}
	defer bY.Free()

	// Warm up GPU SCLK/MCLK to steady boost clocks (~100 ms sustained load)!
	{
		kWarm := kMap["MatVecQ6K_T1_32R"]
		pcWarm := MatVecPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			Rows: 248320, Cols: 2560, Scale: 1.0, Accum: 0,
		}
		rec.Reset()
		for range 50 {
			if err := rec.DispatchDirectArgs(kWarm, hsa.D3(128, 1, 1), hsa.D3((248320+31)/32, 1, 1), unsafe.Pointer(&pcWarm), uint64(unsafe.Sizeof(pcWarm))); err != nil {
				t.Fatalf("warmup dispatch: %v", err)
			}
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("clock warmup: %v", err)
		}
	}

	bench := func(label, kName string, gridX uint32, pc unsafe.Pointer, pcSz uint64, weightBytes uint64) {
		k := kMap[kName]
		lx := wgMap[kName]
		warmup, iters := 10, 20
		if weightBytes <= 20*1000*1000 {
			warmup, iters = 20, 200
		}
		rec.Reset()
		for i := 0; i < warmup; i++ {
			if err := rec.DispatchDirectArgs(k, hsa.D3(lx, 1, 1), hsa.D3(gridX, 1, 1), pc, pcSz); err != nil {
				t.Fatalf("Dispatch(%s): %v", label, err)
			}
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup(%s): %v", label, err)
		}
		rec.Reset()
		for i := 0; i < iters; i++ {
			if err := rec.DispatchDirectArgs(k, hsa.D3(lx, 1, 1), hsa.D3(gridX, 1, 1), pc, pcSz); err != nil {
				t.Fatalf("Dispatch(%s): %v", label, err)
			}
			rec.BarrierCompute(true)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("timed(%s): %v", label, err)
		}
		ms := (float64(time.Since(t0).Microseconds()) / float64(iters)) / 1000.0
		gbps := (float64(weightBytes) / 1e9) / (ms / 1000.0)
		t.Logf("%-38s: %6.3f ms | %6.1f GB/s | %6.2f MB", label, ms, gbps, float64(weightBytes)/1e6)
	}

	runMV := func(label, kName string, rows, cols, rowsPerWG uint32) {
		pc := MatVecPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			Rows: rows, Cols: cols, Scale: 1.0, Accum: 0,
		}
		wb := uint64(rows) * uint64(cols/256) * 210
		bench(label, kName, (rows+rowsPerWG-1)/rowsPerWG, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb)
	}
	runCoop := func(label, kName string, rows, cols, rowsPerWG, batchT uint32) {
		pc := MatVecCoopPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			Rows: rows, Cols: cols, Scale: 1.0, Accum: 0, BatchT: batchT,
		}
		wb := uint64(rows) * uint64(cols/256) * 210
		bench(label, kName, (rows+rowsPerWG-1)/rowsPerWG, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb)
	}
	runQ8MV := func(label, kName string, rows, cols, rowsPerWG uint32) {
		pc := MatVecPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			Rows: rows, Cols: cols, Scale: 1.0, Accum: 0,
		}
		wb := uint64(rows) * uint64(cols/32) * 34
		bench(label, kName, (rows+rowsPerWG-1)/rowsPerWG, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb)
	}
	runQ8Coop := func(label, kName string, rows, cols, rowsPerWG, batchT uint32) {
		pc := MatVecCoopPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			Rows: rows, Cols: cols, Scale: 1.0, Accum: 0, BatchT: batchT,
		}
		wb := uint64(rows) * uint64(cols/32) * 34
		bench(label, kName, (rows+rowsPerWG-1)/rowsPerWG, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb)
	}

	runMV("T1_8R    [  6144 x 2560]", "MatVecQ6K_T1_8R", 6144, 2560, 8)
	runMV("T1_8R    [  2560 x 6144]", "MatVecQ6K_T1_8R", 2560, 6144, 8)
	runMV("T1_16R   [  6144 x 2560]", "MatVecQ6K_T1_16R", 6144, 2560, 16)
	runMV("T1_16R   [  2560 x 6144]", "MatVecQ6K_T1_16R", 2560, 6144, 16)
	runMV("T1_32R   [ 58625 x 2560] MTP", "MatVecQ6K_T1_32R", 58625, 2560, 32)
	runMV("T1_32R   [248320 x 2560] LMHead", "MatVecQ6K_T1_32R", 248320, 2560, 32)
	runCoop("CoopV2_8R  T=4 [  6144 x 2560]", "MatVecQ6K_CoopV2_4W_2R", 6144, 2560, 8, 4)
	runCoop("CoopV2_8R  T=6 [  6144 x 2560]", "MatVecQ6K_CoopV2_4W_2R", 6144, 2560, 8, 6)
	runCoop("CoopV2_16R T=4 [248320 x 2560]", "MatVecQ6K_CoopV2_4W_4R", 248320, 2560, 16, 4)
	runCoop("CoopV2_32R T=4 [248320 x 2560]", "MatVecQ6K_CoopV2_4W_8R", 248320, 2560, 32, 4)
	runCoop("CoopV2_64R T=4 [248320 x 2560]", "MatVecQ6K_CoopV2_4W_16R", 248320, 2560, 64, 4)
	runCoop("CoopWMMA16 T=12[  6144 x 2560]", "MatVecQ6K_CoopWMMA_16R", 6144, 2560, 16, 12)
	runCoop("CoopWMMA64 T=12[248320 x 2560]", "MatVecQ6K_CoopWMMA_64R", 248320, 2560, 64, 12)
	t.Log("--- Q8_0 SoA Live Roofline Reference ---")
	runQ8MV("Q8_T1_8R [  6144 x 2560]", "MatVecQ8SoAV2_B1", 6144, 2560, 8)
	runQ8MV("Q8_T1_8R [191680 x 2560] ~521MB", "MatVecQ8SoAV2_B1", 191680, 2560, 8)
	runQ8Coop("Q8_CoopV3 T=4 [191680 x 2560]", "MatVecQ8SoA_CoopV3", 191680, 2560, 16, 4)
}
