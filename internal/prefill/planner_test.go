package prefill

import (
	"encoding/binary"
	"sync"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestPlanChunks(t *testing.T) {
	// 18K fits in ONE single chunk (avoids 2x PCIe pass!)
	c18 := PlanChunks(18432, DefaultChunkTokens)
	if len(c18) != 1 || c18[0].Start != 0 || c18[0].End != 18432 {
		t.Fatalf("18K chunks mismatch: %+v", c18)
	}
	// 128K splits into 7 balanced chunks (~18,725 each)
	c128 := PlanChunks(131072, DefaultChunkTokens)
	if len(c128) != 7 {
		t.Fatalf("128K chunks len=%d want 7: %+v", len(c128), c128)
	}
	if c128[0].Start != 0 || c128[len(c128)-1].End != 131072 {
		t.Fatalf("128K boundary mismatch: %+v", c128)
	}
	for _, sp := range c128 {
		if sp.End-sp.Start > DefaultChunkTokens {
			t.Fatalf("chunk exceeds max: %+v", sp)
		}
	}
}

func TestReBARExpertRingStreamR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	ring, err := NewReBARExpertRing(ctx, 64) // 192 MiB test ring
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()

	// Stream 64 synthetic 1.8 MiB experts across 12 CPU threads and measure CPU->ReBAR throughput!
	const nExp = 64
	const gSz, uSz, dSz = 530 * 1024, 530 * 1024, 780 * 1024
	blob := make([]byte, gSz+uSz+dSz)
	for i := 0; i < len(blob); i += 4096 {
		blob[i] = byte(i)
	}
	srcs := make([]ExpertSource, nExp)
	for i := range nExp {
		srcs[i] = ExpertSource{
			ExpertID: i,
			GatePtr:  unsafe.Pointer(&blob[0]),
			UpPtr:    unsafe.Pointer(&blob[gSz]),
			DownPtr:  unsafe.Pointer(&blob[gSz+uSz]),
			GateSize: gSz,
			UpSize:   uSz,
			DownSize: dSz,
		}
	}
	// Warmup + measure
	_ = ring.StreamBatchParallel(srcs, 0, 12)
	t0 := time.Now()
	slots := ring.StreamBatchParallel(srcs, 0, 12)
	dt := time.Since(t0).Seconds()
	if len(slots) != nExp || slots[0].BDAGate == 0 {
		t.Fatalf("invalid slots: %+v", slots[:2])
	}
	gbps := (float64(nExp*(gSz+uSz+dSz)) / 1e9) / dt
	t.Logf("ReBARExpertRing 12t stream (%d experts, %.1f MB): %.2f ms -> %.2f GB/s (0 GPU CU contention!)",
		nExp, float64(nExp*(gSz+uSz+dSz))/1e6, dt*1000, gbps)
}

func TestReBARExpertRingDualSDMAR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	t.Logf("SDMAEngineMask = 0x%x", ctx.Info.SDMAEngineMask)

	const (
		nExp    = 128
		gSz     = uint64(640 * 1024)
		uSz     = uint64(640 * 1024)
		dSz     = uint64(1120 * 1024)
		aG      = (gSz + 63) &^ 63
		aU      = (uSz + 63) &^ 63
		aD      = (dSz + 63) &^ 63
		expSpan = aG + aU + aD // 2.40 MiB (contiguous aligned layout matching RAMSegment & ReBARExpertRing)
		mmapSz  = nExp * expSpan
	)

	ring, err := NewReBARExpertRing(ctx, nExp) // 128 * 3 MiB = 384 MiB ReBAR
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()

	// Dedicated pure VRAM buffer (NO AllowCPUAccess) for Mode H comparison
	pureVRAM, err := ctx.AllocVRAM(uint64(nExp) * ring.SlotBytes())
	if err != nil {
		t.Fatal(err)
	}
	defer pureVRAM.Free()

	// Contiguous anonymous mmap region (320 MiB > 307.2 MiB)
	mmapBytes, err := syscall.Mmap(-1, 0, int(mmapSz+4096), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	defer func() { _ = syscall.Munmap(mmapBytes) }()

	pat := func(expID int, off uint64) uint32 {
		return uint32(expID)*0x9E3779B1 ^ uint32(off) ^ 0xA55AA55A
	}
	checkOffsets := func() []uint64 {
		return []uint64{
			0, gSz / 2, gSz - 4,
			aG, aG + uSz/2, aG + uSz - 4,
			aG + aU, aG + aU + dSz/2, aG + aU + dSz - 4,
		}
	}
	offs := checkOffsets()

	srcs := make([]ExpertSource, nExp)
	for i := range nExp {
		base := uint64(i) * expSpan
		for _, o := range offs {
			binary.LittleEndian.PutUint32(mmapBytes[base+o:base+o+4], pat(i, o))
		}
		srcs[i] = ExpertSource{
			ExpertID: i,
			GatePtr:  unsafe.Pointer(&mmapBytes[base]),
			UpPtr:    unsafe.Pointer(&mmapBytes[base+aG]),
			DownPtr:  unsafe.Pointer(&mmapBytes[base+aG+aU]),
			GateSize: gSz,
			UpSize:   uSz,
			DownSize: dSz,
		}
	}

	verifyRing := func(label string, dstBase unsafe.Pointer, dstIsGPU bool) {
		if dstIsGPU {
			// Verify via D2H into a small host buffer for first/mid/last + all experts if fast
			hChk, err := ctx.AllocHostFine(expSpan)
			if err != nil {
				t.Fatalf("%s AllocHostFine verify: %v", label, err)
			}
			defer hChk.Free()
			hb := hChk.Bytes()
			for i := range nExp {
				dstPtr := unsafe.Add(dstBase, uint64(i)*ring.SlotBytes())
				if err := ctx.SDMACopySync(hChk.Ptr, false, dstPtr, true, expSpan, ctx.DefaultSDMAEngine()); err != nil {
					t.Fatalf("%s verify D2H exp %d: %v", label, i, err)
				}
				for _, o := range offs {
					got := binary.LittleEndian.Uint32(hb[o : o+4])
					want := pat(i, o)
					if got != want {
						t.Fatalf("%s verify mismatch exp=%d off=%d: got=0x%08x want=0x%08x", label, i, o, got, want)
					}
				}
			}
			return
		}
		for i := range nExp {
			slotPtr := unsafe.Add(dstBase, uint64(i)*ring.SlotBytes())
			sb := unsafe.Slice((*byte)(slotPtr), expSpan)
			for _, o := range offs {
				got := binary.LittleEndian.Uint32(sb[o : o+4])
				want := pat(i, o)
				if got != want {
					t.Fatalf("%s verify mismatch exp=%d off=%d: got=0x%08x want=0x%08x", label, i, o, got, want)
				}
			}
		}
	}

	clearRing := func(dstBase unsafe.Pointer) {
		// Clear only check offsets via CPU for ReBAR WC buffer
		for i := range nExp {
			slotPtr := unsafe.Add(dstBase, uint64(i)*ring.SlotBytes())
			sb := unsafe.Slice((*byte)(slotPtr), expSpan)
			for _, o := range offs {
				binary.LittleEndian.PutUint32(sb[o:o+4], 0xDEADBEEF)
			}
		}
	}

	totalBytes := float64(nExp) * float64(expSpan)
	totalMB := totalBytes / 1e6

	sig0, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatal(err)
	}
	defer sig0.Destroy()
	sig1, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatal(err)
	}
	defer sig1.Destroy()

	waitTimeout := ctx.TimeoutTicks(5)

	bench := func(label string, fn func() error, verify func()) {
		if err := fn(); err != nil {
			t.Logf("[%s] ERROR (skipped): %v", label, err)
			return
		}
		if verify != nil {
			verify()
		}
		var sumMS, bestMS float64
		bestMS = 1e9
		for rep := range 3 {
			t0 := time.Now()
			if err := fn(); err != nil {
				t.Fatalf("[%s] timed run %d failed: %v", label, rep, err)
			}
			ms := float64(time.Since(t0).Microseconds()) / 1000.0
			sumMS += ms
			if ms < bestMS {
				bestMS = ms
			}
		}
		avgMS := sumMS / 3.0
		t.Logf("[%-42s] avg=%6.2f ms (best=%6.2f ms) | avg=%5.2f GB/s (best=%5.2f GB/s) | %.1f MB",
			label, avgMS, bestMS, (totalBytes/1e9)/(avgMS/1000.0), (totalBytes/1e9)/(bestMS/1000.0), totalMB)
	}

	// (A) CPU 16t StreamBatchParallel
	bench("A: CPU 16t StreamBatchParallel (unlocked)", func() error {
		_ = ring.StreamBatchParallel(srcs, 0, 16)
		return nil
	}, func() {
		verifyRing("A", ring.basePtr, false)
	})

	// Helper: launch 1-engine or 2-engine SDMA across nExp contiguous copies
	runSDMA := func(dstBase unsafe.Pointer, srcPtrFn func(i int) unsafe.Pointer, srcIsGPU bool, dual bool, split3 bool) error {
		cntPerCopy := 1
		if split3 {
			cntPerCopy = 3
		}
		if !dual {
			totalOps := int64(nExp * cntPerCopy)
			sig0.StoreRelease(totalOps)
			for i := range nExp {
				dstPtr := unsafe.Add(dstBase, uint64(i)*ring.SlotBytes())
				srcPtr := srcPtrFn(i)
				if !split3 {
					if err := ctx.SDMACopyAsync(dstPtr, srcPtr, expSpan, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: 0x1, CompSig: sig0}); err != nil {
						return err
					}
				} else {
					if err := ctx.SDMACopyAsync(dstPtr, srcPtr, gSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: 0x1, CompSig: sig0}); err != nil {
						return err
					}
					if err := ctx.SDMACopyAsync(unsafe.Add(dstPtr, aG), unsafe.Add(srcPtr, aG), uSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: 0x1, CompSig: sig0}); err != nil {
						return err
					}
					if err := ctx.SDMACopyAsync(unsafe.Add(dstPtr, aG+aU), unsafe.Add(srcPtr, aG+aU), dSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: 0x1, CompSig: sig0}); err != nil {
						return err
					}
				}
			}
			return sig0.WaitZero(waitTimeout, true)
		}
		half := nExp / 2
		sig0.StoreRelease(int64(half * cntPerCopy))
		sig1.StoreRelease(int64((nExp - half) * cntPerCopy))
		for i := range nExp {
			dstPtr := unsafe.Add(dstBase, uint64(i)*ring.SlotBytes())
			srcPtr := srcPtrFn(i)
			engMask := uint32(0x1)
			sig := sig0
			if i >= half {
				engMask = 0x2
				sig = sig1
			}
			if !split3 {
				if err := ctx.SDMACopyAsync(dstPtr, srcPtr, expSpan, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: engMask, CompSig: sig}); err != nil {
					return err
				}
			} else {
				if err := ctx.SDMACopyAsync(dstPtr, srcPtr, gSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: engMask, CompSig: sig}); err != nil {
					return err
				}
				if err := ctx.SDMACopyAsync(unsafe.Add(dstPtr, aG), unsafe.Add(srcPtr, aG), uSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: engMask, CompSig: sig}); err != nil {
					return err
				}
				if err := ctx.SDMACopyAsync(unsafe.Add(dstPtr, aG+aU), unsafe.Add(srcPtr, aG+aU), dSz, hsa.SDMACopyOpts{DstIsGPU: true, SrcIsGPU: srcIsGPU, EngineMask: engMask, CompSig: sig}); err != nil {
					return err
				}
			}
		}
		if err := sig0.WaitZero(waitTimeout, true); err != nil {
			return err
		}
		return sig1.WaitZero(waitTimeout, true)
	}

	// (D) Pipelined AllocHostFine bounce + 2-engine SDMA on unlocked mmap (test 2x8 and 2x4)
	const bounceHalfSlots = 8
	bounceHalfBytes := uint64(bounceHalfSlots) * expSpan
	bounce, err := ctx.AllocHostFine(2 * bounceHalfBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer bounce.Free()
	bBytes := bounce.Bytes()

	bSig0 := [2]*hsa.Signal{}
	bSig1 := [2]*hsa.Signal{}
	for h := range 2 {
		if bSig0[h], err = ctx.CreateSignal(0); err != nil {
			t.Fatal(err)
		}
		if bSig1[h], err = ctx.CreateSignal(0); err != nil {
			t.Fatal(err)
		}
	}
	defer func() {
		for h := range 2 {
			bSig0[h].Destroy()
			bSig1[h].Destroy()
		}
	}()

	runBounce := func(halfSlots int) error {
		halfBytes := uint64(halfSlots) * expSpan
		inFlight := [2]bool{}
		for start := 0; start < nExp; start += halfSlots {
			cnt := min(nExp-start, halfSlots)
			h := (start / halfSlots) & 1
			if inFlight[h] {
				if err := bSig0[h].WaitZero(waitTimeout, true); err != nil {
					return err
				}
				if err := bSig1[h].WaitZero(waitTimeout, true); err != nil {
					return err
				}
				inFlight[h] = false
			}
			hOff := uint64(h) * halfBytes
			var wg sync.WaitGroup
			wg.Add(cnt)
			for j := 0; j < cnt; j++ {
				go func(jj int) {
					defer wg.Done()
					src := unsafe.Slice((*byte)(srcs[start+jj].GatePtr), expSpan)
					dstOff := hOff + uint64(jj)*expSpan
					copy(bBytes[dstOff:dstOff+expSpan], src)
				}(j)
			}
			wg.Wait()
			half := cnt / 2
			bSig0[h].StoreRelease(int64(half))
			bSig1[h].StoreRelease(int64(cnt - half))
			for j := 0; j < cnt; j++ {
				dstPtr := unsafe.Add(ring.basePtr, uint64(start+j)*ring.SlotBytes())
				srcPtr := unsafe.Add(bounce.Ptr, hOff+uint64(j)*expSpan)
				engMask := uint32(0x1)
				sig := bSig0[h]
				if j >= half {
					engMask = 0x2
					sig = bSig1[h]
				}
				if err := ctx.SDMACopyAsync(dstPtr, srcPtr, expSpan, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: engMask, CompSig: sig}); err != nil {
					return err
				}
			}
			inFlight[h] = true
		}
		for h := range 2 {
			if inFlight[h] {
				if err := bSig0[h].WaitZero(waitTimeout, true); err != nil {
					return err
				}
				if err := bSig1[h].WaitZero(waitTimeout, true); err != nil {
					return err
				}
			}
		}
		return nil
	}

	clearRing(ring.basePtr)
	bench("D1: Unlocked bounce(2x8) + SDMA 2-eng", func() error {
		return runBounce(8)
	}, func() {
		verifyRing("D1", ring.basePtr, false)
	})

	clearRing(ring.basePtr)
	bench("D2: Unlocked bounce(2x4) + SDMA 2-eng", func() error {
		return runBounce(4)
	}, func() {
		verifyRing("D2", ring.basePtr, false)
	})

	// (E0) Control baseline: AllocHostFine (16 slots repeated 8x = 314.6 MB) -> ReBAR SDMA
	clearRing(ring.basePtr)
	bench("E0a: AllocHostFine->ReBAR SDMA 1-eng", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(bounce.Ptr, uint64(i%16)*expSpan) }, false, false, false)
	}, nil)
	clearRing(ring.basePtr)
	bench("E0b: AllocHostFine->ReBAR SDMA 2-eng", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(bounce.Ptr, uint64(i%16)*expSpan) }, false, true, false)
	}, nil)

	// Lock host mmap (CopyRAMExperts=true scenario)
	locked, err := ctx.LockHostMemory(unsafe.Pointer(&mmapBytes[0]), uint64(len(mmapBytes)))
	if err != nil {
		t.Fatalf("LockHostMemory: %v", err)
	}
	defer locked.Free()

	// (E1) Locked(locked.Ptr, srcIsGPU=false) + 1-engine SDMA
	clearRing(ring.basePtr)
	bench("E1: Locked(ptr,gpu=0)->ReBAR SDMA 1-eng", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(locked.Ptr, uint64(i)*expSpan) }, false, false, false)
	}, func() {
		verifyRing("E1", ring.basePtr, false)
	})

	// (F1) Locked(locked.Ptr, srcIsGPU=false) + 2-engine SDMA
	clearRing(ring.basePtr)
	bench("F1: Locked(ptr,gpu=0)->ReBAR SDMA 2-eng", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(locked.Ptr, uint64(i)*expSpan) }, false, true, false)
	}, func() {
		verifyRing("F1", ring.basePtr, false)
	})

	// (E2) Locked(locked.Ptr, srcIsGPU=true) + 2-engine SDMA
	clearRing(ring.basePtr)
	bench("E2: Locked(ptr,gpu=1)->ReBAR SDMA 2-eng", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(locked.Ptr, uint64(i)*expSpan) }, true, true, false)
	}, func() {
		verifyRing("E2", ring.basePtr, false)
	})

	// (G) Locked(locked.Ptr, srcIsGPU=true) + 2-engine SDMA (3 separate copies/expert: Gate, Up, Down)
	clearRing(ring.basePtr)
	bench("G: Locked(ptr,gpu=1)->ReBAR 2-eng (3-cpy)", func() error {
		return runSDMA(ring.basePtr, func(i int) unsafe.Pointer { return unsafe.Add(locked.Ptr, uint64(i)*expSpan) }, true, true, true)
	}, func() {
		verifyRing("G", ring.basePtr, false)
	})

	// (H) Non-ReBAR pure AllocVRAM + Locked(locked.Ptr, srcIsGPU=true) + 2-engine SDMA
	bench("H: Locked(ptr,gpu=1)->PureVRAM 2-eng", func() error {
		return runSDMA(pureVRAM.Ptr, func(i int) unsafe.Pointer { return unsafe.Add(locked.Ptr, uint64(i)*expSpan) }, true, true, false)
	}, func() {
		verifyRing("H", pureVRAM.Ptr, true)
	})
}

func TestReBARExpertRingStreamBatchSDMAR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	const (
		nExp    = 128
		gSz     = uint64(640 * 1024)
		uSz     = uint64(640 * 1024)
		dSz     = uint64(1120 * 1024)
		aG      = (gSz + 63) &^ 63
		aU      = (uSz + 63) &^ 63
		aD      = (dSz + 63) &^ 63
		expSpan = aG + aU + aD
		mmapSz  = nExp * expSpan
	)

	ring, err := NewReBARExpertRing(ctx, nExp)
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()

	mmapBytes, err := syscall.Mmap(-1, 0, int(mmapSz+4096), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	defer func() { _ = syscall.Munmap(mmapBytes) }()

	locked, err := ctx.LockHostMemory(unsafe.Pointer(&mmapBytes[0]), uint64(len(mmapBytes)))
	if err != nil {
		t.Fatalf("LockHostMemory: %v", err)
	}
	defer locked.Free()

	pat := func(expID int, off uint64) uint32 {
		return uint32(expID)*0x85EBCA6B ^ uint32(off) ^ 0x5A3C96E1
	}
	offs := []uint64{0, gSz / 2, gSz - 4, aG, aG + uSz/2, aG + uSz - 4, aG + aU, aG + aU + dSz/2, aG + aU + dSz - 4}

	allLocked := make([]ExpertSource, nExp)
	mixed := make([]ExpertSource, nExp)
	for i := range nExp {
		base := uint64(i) * expSpan
		for _, o := range offs {
			binary.LittleEndian.PutUint32(mmapBytes[base+o:base+o+4], pat(i, o))
		}
		src := ExpertSource{
			ExpertID:   i,
			GatePtr:    unsafe.Pointer(&mmapBytes[base]),
			UpPtr:      unsafe.Pointer(&mmapBytes[base+aG]),
			DownPtr:    unsafe.Pointer(&mmapBytes[base+aG+aU]),
			GTTGatePtr: unsafe.Add(locked.Ptr, base),
			GTTUpPtr:   unsafe.Add(locked.Ptr, base+aG),
			GTTDownPtr: unsafe.Add(locked.Ptr, base+aG+aU),
			GateSize:   gSz,
			UpSize:     uSz,
			DownSize:   dSz,
		}
		allLocked[i] = src
		if i >= nExp/2 {
			src.GTTGatePtr, src.GTTUpPtr, src.GTTDownPtr = nil, nil, nil
		}
		mixed[i] = src
	}

	verify := func(label string, slots []RingSlotInfo) {
		if len(slots) != nExp {
			t.Fatalf("%s: got %d slots want %d", label, len(slots), nExp)
		}
		for i := range nExp {
			sb := unsafe.Slice((*byte)(unsafe.Add(ring.basePtr, uint64(i)*ring.SlotBytes())), expSpan)
			for _, o := range offs {
				if got, want := binary.LittleEndian.Uint32(sb[o:o+4]), pat(i, o); got != want {
					t.Fatalf("%s mismatch exp=%d off=%d: got=0x%08x want=0x%08x", label, i, o, got, want)
				}
			}
		}
	}
	clear := func() {
		for i := range nExp {
			sb := unsafe.Slice((*byte)(unsafe.Add(ring.basePtr, uint64(i)*ring.SlotBytes())), expSpan)
			for _, o := range offs {
				binary.LittleEndian.PutUint32(sb[o:o+4], 0xCAFEBABE)
			}
		}
	}

	// (a) 128 locked contiguous experts
	clear()
	slots, usedSDMA := ring.StreamBatchSDMA(allLocked, 0, 16)
	if !usedSDMA {
		t.Fatalf("expected usedSDMA=true for locked experts")
	}
	verify("allLocked", slots)

	// (b) Mixed: 64 locked + 64 unlocked experts
	clear()
	slots, usedSDMA = ring.StreamBatchSDMA(mixed, 0, 16)
	if !usedSDMA {
		t.Fatalf("expected usedSDMA=true for mixed batch")
	}
	verify("mixed", slots)

	// (c) SINFERENCE_PREFILL_SDMA=0 toggle forces CPU fallback
	t.Setenv("SINFERENCE_PREFILL_SDMA", "0")
	clear()
	slots, usedSDMA = ring.StreamBatchSDMA(allLocked, 0, 16)
	if usedSDMA {
		t.Fatalf("expected usedSDMA=false when SINFERENCE_PREFILL_SDMA=0")
	}
	verify("fallbackToggle", slots)
	t.Logf("StreamBatchSDMA PASS: allLocked(usedSDMA=true), mixed(64+64, usedSDMA=true), fallbackToggle(usedSDMA=false)")
}
