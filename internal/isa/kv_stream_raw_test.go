package isa

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestKVStreamRawBitExactAndBench(t *testing.T) {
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

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	rawSc := BuildKVPageTransferRawSpec(true)
	rawGa := BuildKVPageTransferRawSpec(false)
	irSc := kvPageTransferIRSpec(true)
	irSc.Name = "kv_page_scatter_ir"
	irGa := kvPageTransferIRSpec(false)
	irGa.Name = "kv_page_gather_ir"

	for _, sp := range []rdna4.KernelSpec{rawSc, rawGa, irSc, irGa} {
		t.Logf("  %-24s VGPR=%2d SGPR=%2d LDS=%dB Code=%dB", sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code))
	}

	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{rawSc, rawGa, irSc, irGa})
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	kRawSc, _ := exe.ResolveKernel(rawSc.Name)
	kRawGa, _ := exe.ResolveKernel(rawGa.Name)
	kIRSc, _ := exe.ResolveKernel(irSc.Name)
	kIRGa, _ := exe.ResolveKernel(irGa.Name)

	const (
		nPages   = 16384 // ~70 MiB per call (realistic 960K hot-page scatter size)
		kBytes   = 2048  // 128 Vec4
		vBytes   = 2048  // 128 Vec4
		kScBytes = 128   // 8 Vec4
		vScBytes = 128   // 8 Vec4
	)

	allocHost := func(sz uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(sz)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", sz, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocVRAM := func(sz uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(sz)
		if err != nil {
			t.Fatalf("AllocVRAM(%d): %v", sz, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// Segmented SysRAM backing (single seg for test)
	stK := allocHost(nPages * kBytes)
	stV := allocHost(nPages * vBytes)
	stKSc := allocHost(nPages * kScBytes)
	stVSc := allocHost(nPages * vScBytes)
	const nSegs = (nPages + KVSysSegPages - 1) / KVSysSegPages
	sysDir := allocHost(nSegs * 32)
	dirU64 := unsafe.Slice((*uint64)(sysDir.Ptr), nSegs*4)
	for s := range nSegs {
		off := uint64(s * KVSysSegPages)
		dirU64[s*4+0] = stK.Addr + off*kBytes
		dirU64[s*4+1] = stV.Addr + off*vBytes
		dirU64[s*4+2] = stKSc.Addr + off*kScBytes
		dirU64[s*4+3] = stVSc.Addr + off*vScBytes
	}

	// Fill source with deterministic pattern
	fillPat := func(buf *hsa.Buffer, seed uint32) {
		u := buf.U32Slice()
		for i := range u {
			u[i] = uint32(i)*2654435761 ^ seed
		}
	}
	fillPat(stK, 0x11111111)
	fillPat(stV, 0x22222222)
	fillPat(stKSc, 0x33333333)
	fillPat(stVSc, 0x44444444)

	logMap := allocHost(nPages * 4)
	logU := logMap.U32Slice()
	for i := range nPages {
		logU[i] = uint32((i*73 + 17) % nPages)
	}

	// VRAM destinations (raw vs IR)
	caKRaw := allocVRAM(nPages * kBytes)
	caVRaw := allocVRAM(nPages * vBytes)
	caKScRaw := allocVRAM(nPages * kScBytes)
	caVScRaw := allocVRAM(nPages * vScBytes)
	caKIR := allocVRAM(nPages * kBytes)
	caVIR := allocVRAM(nPages * vBytes)
	caKScIR := allocVRAM(nPages * kScBytes)
	caVScIR := allocVRAM(nPages * vScBytes)

	mkPC := func(ck, cv, cksc, cvsc uint64) KVPageTransferPushConst {
		return KVPageTransferPushConst{
			StageKAddr:     sysDir.Addr,
			CacheKAddr:     ck,
			CacheVAddr:     cv,
			CacheKScAddr:   cksc,
			CacheVScAddr:   cvsc,
			SlotMapAddr:    logMap.Addr,
			Count:          nPages,
			KU32PerPage:    kBytes / 4,
			VU32PerPage:    vBytes / 4,
			KScU32PerPage:  kScBytes / 4,
			VScU32PerPage:  vScBytes / 4,
			LogPageMapAddr: logMap.Addr,
			Flags:          KVTransferFlagSegmented | KVTransferFlagLinearSlot,
		}
	}

	run := func(k *hsa.Kernel, pc KVPageTransferPushConst) {
		t.Logf("running %s (stK=%#x caK=%#x caV=%#x caKSc=%#x caVSc=%#x)", k.Name, pc.StageKAddr, pc.CacheKAddr, pc.CacheVAddr, pc.CacheKScAddr, pc.CacheVScAddr)
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3(nPages, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("%s: %v", k.Name, err)
		}
	}

	// 1. Verify Scatter Raw vs IR (100% bit-exact)
	pcRaw := mkPC(caKRaw.Addr, caVRaw.Addr, caKScRaw.Addr, caVScRaw.Addr)
	pcIR := mkPC(caKIR.Addr, caVIR.Addr, caKScIR.Addr, caVScIR.Addr)
	run(kRawSc, pcRaw)
	run(kIRSc, pcIR)

	checkBuf := func(label string, a, b *hsa.Buffer) {
		ha := allocHost(a.Size)
		hb := allocHost(b.Size)
		if err := ctx.SDMACopySync(ha.Ptr, false, a.Ptr, true, a.Size, ctx.DefaultSDMAEngine()); err != nil {
			t.Fatalf("SDMA %s A: %v", label, err)
		}
		if err := ctx.SDMACopySync(hb.Ptr, false, b.Ptr, true, b.Size, ctx.DefaultSDMAEngine()); err != nil {
			t.Fatalf("SDMA %s B: %v", label, err)
		}
		ua, ub := ha.U32Slice(), hb.U32Slice()
		for i := range ua {
			if ua[i] != ub[i] {
				t.Fatalf("%s mismatch at u32[%d]: raw=0x%08x ir=0x%08x", label, i, ua[i], ub[i])
			}
		}
	}
	checkBuf("Scatter.K", caKRaw, caKIR)
	checkBuf("Scatter.V", caVRaw, caVIR)
	checkBuf("Scatter.KSc", caKScRaw, caKScIR)
	checkBuf("Scatter.VSc", caVScRaw, caVScIR)

	// 2. Verify Gather Raw vs IR (100% bit-exact)
	gaKRaw := allocHost(nPages * kBytes)
	gaVRaw := allocHost(nPages * vBytes)
	gaKScRaw := allocHost(nPages * kScBytes)
	gaVScRaw := allocHost(nPages * vScBytes)
	gaKIR := allocHost(nPages * kBytes)
	gaVIR := allocHost(nPages * vBytes)
	gaKScIR := allocHost(nPages * kScBytes)
	gaVScIR := allocHost(nPages * vScBytes)

	dirGaRaw := allocHost(nSegs * 32)
	dRaw := unsafe.Slice((*uint64)(dirGaRaw.Ptr), nSegs*4)
	dirGaIR := allocHost(nSegs * 32)
	dIR := unsafe.Slice((*uint64)(dirGaIR.Ptr), nSegs*4)
	for s := range nSegs {
		off := uint64(s * KVSysSegPages)
		dRaw[s*4+0] = gaKRaw.Addr + off*kBytes
		dRaw[s*4+1] = gaVRaw.Addr + off*vBytes
		dRaw[s*4+2] = gaKScRaw.Addr + off*kScBytes
		dRaw[s*4+3] = gaVScRaw.Addr + off*vScBytes
		dIR[s*4+0] = gaKIR.Addr + off*kBytes
		dIR[s*4+1] = gaVIR.Addr + off*vBytes
		dIR[s*4+2] = gaKScIR.Addr + off*kScBytes
		dIR[s*4+3] = gaVScIR.Addr + off*vScBytes
	}

	pcGaRaw := pcRaw
	pcGaRaw.StageKAddr = dirGaRaw.Addr
	pcGaIR := pcIR
	pcGaIR.StageKAddr = dirGaIR.Addr
	run(kRawGa, pcGaRaw)
	run(kIRGa, pcGaIR)

	cmpHost := func(label string, a, b *hsa.Buffer) {
		ua, ub := a.U32Slice(), b.U32Slice()
		for i := range ua {
			if ua[i] != ub[i] {
				t.Fatalf("%s mismatch at u32[%d]: raw=0x%08x ir=0x%08x", label, i, ua[i], ub[i])
			}
		}
	}
	cmpHost("Gather.K", gaKRaw, gaKIR)
	cmpHost("Gather.V", gaVRaw, gaVIR)
	cmpHost("Gather.KSc", gaKScRaw, gaKScIR)
	cmpHost("Gather.VSc", gaVScRaw, gaVScIR)

	// 3. Benchmark Scatter & Gather Raw vs IR (16384 pages = 71.3 MB)
	bytesTot := float64(nPages * (kBytes + vBytes + kScBytes + vScBytes))
	bench := func(label string, k *hsa.Kernel, pc KVPageTransferPushConst) {
		run(k, pc)
		const iters = 10
		var tot time.Duration
		for range iters {
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3(nPages, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("%s: %v", label, err)
			}
			tot += time.Since(t0)
		}
		ms := float64(tot.Microseconds()) / float64(iters) / 1000.0
		t.Logf("%-22s %.3f ms (%.2f GB/s) | 12L=%.2f ms", label, ms, (bytesTot/1e9)/(ms/1000.0), ms*12)
	}
	bench("Scatter_IR", kIRSc, pcIR)
	bench("Scatter_Raw", kRawSc, pcRaw)
	bench("Gather_IR", kIRGa, pcGaIR)
	bench("Gather_Raw", kRawGa, pcGaRaw)
	t.Log("PASS 100% bit-exact KVPageScatter & KVPageGather (Raw vs IR)")
}
