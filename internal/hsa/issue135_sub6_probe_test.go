package hsa

import (
	"sort"
	"testing"
	"time"
	"unsafe"
)

func medianFloat(xs []float64) float64 {
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	if len(cp) == 0 {
		return 0
	}
	m := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[m]
	}
	return 0.5 * (cp[m-1] + cp[m])
}

func TestProbeIssue135Sub6_HSAFillAndBatchCopy(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	eng := ctx.DefaultSDMAEngine()
	const maxBytes = 16 << 20

	vram, err := ctx.AllocVRAM(maxBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer vram.Free()
	vram2, err := ctx.AllocVRAM(maxBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer vram2.Free()
	hostPat, err := ctx.AllocHostFine(maxBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer hostPat.Free()
	hostChk, err := ctx.AllocHostFine(maxBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer hostChk.Free()

	pat := unsafe.Slice((*uint32)(hostPat.Ptr), maxBytes/4)
	for i := range pat {
		pat[i] = 0xDEADBEEF
	}

	// 1. hsa_amd_memory_fill vs SDMACopySync (H2D pattern)
	for _, sz := range []uint64{4 << 10, 64 << 10, 1 << 20, 16 << 20} {
		cnt := sz / 4
		if err := ctx.MemoryFill(vram.Ptr, 0xDEADBEEF, cnt); err != nil {
			t.Fatalf("MemoryFill(%d): %v", sz, err)
		}
		if err := ctx.SDMACopySync(hostChk.Ptr, false, vram.Ptr, true, sz, eng); err != nil {
			t.Fatalf("SDMACopySync readback(%d): %v", sz, err)
		}
		chk := unsafe.Slice((*uint32)(hostChk.Ptr), cnt)
		for i, v := range chk {
			if v != 0xDEADBEEF {
				t.Fatalf("MemoryFill mismatch sz=%d idx=%d: got=0x%08x", sz, i, v)
			}
		}

		var fillUS, sdmaUS []float64
		for r := 0; r <= 7; r++ {
			t0 := time.Now()
			if err := ctx.MemoryFill(vram.Ptr, 0x12345678, cnt); err != nil {
				t.Fatal(err)
			}
			dtFill := float64(time.Since(t0).Nanoseconds()) / 1000.0
			t1 := time.Now()
			if err := ctx.SDMACopySync(vram2.Ptr, true, hostPat.Ptr, false, sz, eng); err != nil {
				t.Fatal(err)
			}
			dtSDMA := float64(time.Since(t1).Nanoseconds()) / 1000.0
			if r == 0 {
				continue
			}
			fillUS = append(fillUS, dtFill)
			sdmaUS = append(sdmaUS, dtSDMA)
		}
		fMed := medianFloat(fillUS)
		sMed := medianFloat(sdmaUS)
		fGBs := float64(sz) / (fMed * 1e3)
		sGBs := float64(sz) / (sMed * 1e3)
		t.Logf("[Probe 6C MemoryFill] sz=%5d KiB | Fill=%.2f us (%.1f GB/s) | SDMA_H2D=%.2f us (%.1f GB/s)",
			sz>>10, fMed, fGBs, sMed, sGBs)
	}

	// 2. hsa_amd_memory_async_batch_copy signal decrement semantics (N=1, N=16, N=64)
	sig, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatal(err)
	}
	defer sig.Destroy()

	// N=1 check
	dsts1 := []unsafe.Pointer{vram.Ptr}
	srcs1 := []unsafe.Pointer{hostPat.Ptr}
	sizes1 := []uint64{4096}
	pat[0] = 0xA55A1234
	sig.StoreRelease(1)
	if err := ctx.MemoryAsyncBatchCopyLinear(dsts1, true, srcs1, false, sizes1, sig); err != nil {
		t.Fatalf("BatchCopyLinear(N=1): %v", err)
	}
	if err := sig.WaitZero(2_000_000_000, true); err != nil {
		t.Fatalf("BatchCopyLinear(N=1) WaitZero: %v", err)
	}
	if err := ctx.SDMACopySync(hostChk.Ptr, false, vram.Ptr, true, 4096, eng); err != nil {
		t.Fatal(err)
	}
	if unsafe.Slice((*uint32)(hostChk.Ptr), 1)[0] != 0xA55A1234 {
		t.Fatalf("BatchCopyLinear(N=1) data mismatch")
	}

	for _, n := range []int{16, 64} {
		for _, sz := range []uint64{4 << 10, 64 << 10} {
			stride := sz + 4096
			dsts := make([]unsafe.Pointer, n)
			srcs := make([]unsafe.Pointer, n)
			sizes := make([]uint64, n)
			for i := range n {
				off := uint64(i) * stride
				srcs[i] = unsafe.Add(hostPat.Ptr, off)
				dsts[i] = unsafe.Add(vram.Ptr, off)
				sizes[i] = sz
				*(*uint32)(srcs[i]) = uint32(0x70000000 + i)
			}

			// Verify batch copy completion & data
			sig.StoreRelease(int64(n))
			if err := ctx.MemoryAsyncBatchCopyLinear(dsts, true, srcs, false, sizes, sig); err != nil {
				t.Fatalf("BatchCopyLinear(n=%d sz=%d): %v", n, sz, err)
			}
			if err := sig.WaitZero(2_000_000_000, true); err != nil {
				t.Fatalf("BatchCopyLinear(n=%d sz=%d) WaitZero: %v", n, sz, err)
			}
			for i := range n {
				off := uint64(i) * stride
				if err := ctx.SDMACopySync(unsafe.Add(hostChk.Ptr, off), false, unsafe.Add(vram.Ptr, off), true, sz, eng); err != nil {
					t.Fatal(err)
				}
				got := *(*uint32)(unsafe.Add(hostChk.Ptr, off))
				want := uint32(0x70000000 + i)
				if got != want {
					t.Fatalf("BatchCopy mismatch n=%d sz=%d i=%d: got=0x%08x want=0x%08x", n, sz, i, got, want)
				}
			}

			var batchUS, loopUS []float64
			for r := 0; r <= 7; r++ {
				sig.StoreRelease(int64(n))
				t0 := time.Now()
				if err := ctx.MemoryAsyncBatchCopyLinear(dsts, true, srcs, false, sizes, sig); err != nil {
					t.Fatal(err)
				}
				if err := sig.WaitZero(2_000_000_000, true); err != nil {
					t.Fatal(err)
				}
				dtB := float64(time.Since(t0).Nanoseconds()) / 1000.0

				sig.StoreRelease(int64(n))
				t1 := time.Now()
				for i := range n {
					if err := ctx.SDMACopyAsync(dsts[i], srcs[i], sizes[i], SDMACopyOpts{DstIsGPU: true, EngineMask: eng, CompSig: sig}); err != nil {
						t.Fatal(err)
					}
				}
				if err := sig.WaitZero(2_000_000_000, true); err != nil {
					t.Fatal(err)
				}
				dtL := float64(time.Since(t1).Nanoseconds()) / 1000.0
				if r == 0 {
					continue
				}
				batchUS = append(batchUS, dtB)
				loopUS = append(loopUS, dtL)
			}
			bMed := medianFloat(batchUS)
			lMed := medianFloat(loopUS)
			t.Logf("[Probe 6C BatchCopy]  n=%2d sz=%2d KiB | Batch=%.2f us | LoopSDMA=%.2f us | delta=%+.2f us (%+.2f%%)",
				n, sz>>10, bMed, lMed, bMed-lMed, (bMed-lMed)/lMed*100)
		}
	}
}

func TestProbeIssue135Sub6_PM4CopyDataAndDmaData(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	sig, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatal(err)
	}
	defer sig.Destroy()

	const (
		pkt3CopyData uint32 = 0x40
		pkt3DmaData  uint32 = 0x50
	)
	const bufSz = 1 << 20
	src, err := ctx.AllocHostFine(bufSz)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dst, err := ctx.AllocHostFine(bufSz)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()
	vramSrc, err := ctx.AllocVRAM(bufSz)
	if err != nil {
		t.Fatal(err)
	}
	defer vramSrc.Free()
	vramDst, err := ctx.AllocVRAM(bufSz)
	if err != nil {
		t.Fatal(err)
	}
	defer vramDst.Free()

	srcU32 := unsafe.Slice((*uint32)(src.Ptr), bufSz/4)
	dstU32 := unsafe.Slice((*uint32)(dst.Ptr), bufSz/4)
	for i := range srcU32 {
		srcU32[i] = uint32(0x22000000 + i)
		dstU32[i] = 0
	}

	// Helper: submit with bounded 2s timeout
	submitTimed := func(label string) bool {
		t.Helper()
		sig.StoreRelease(1)
		if err := rec.SubmitAsync(q, true, FenceSystem, FenceSystem, sig); err != nil {
			t.Logf("[Probe 6D %s] SubmitAsync failed: %v", label, err)
			return false
		}
		if err := sig.WaitZero(2_000_000_000, true); err != nil {
			t.Logf("[Probe 6D %s] TIMEOUT / REJECTED: %v", label, err)
			return false
		}
		return true
	}

	// 1. PACKET3_COPY_DATA (0x40): 32-bit immediate -> TC_L2
	rec.Reset()
	ctrlImm := uint32(5<<0) | uint32(2<<8) | uint32(1<<20) // SRC_SEL=IMMEDIATE(5), DST_SEL=TC_L2(2), WR_CONFIRM=1
	rec.emit(
		pm4Pkt3(pkt3CopyData, 5),
		ctrlImm,
		0xCAFE1234,
		0,
		uint32(dst.Addr),
		uint32(dst.Addr>>32),
	)
	if !submitTimed("COPY_DATA imm32") {
		return
	}
	t.Logf("[Probe 6D COPY_DATA imm32] dst[0]=0x%08x (want 0xCAFE1234)", dstU32[0])

	// 2. PACKET3_COPY_DATA (0x40): 64-bit TC_L2 -> TC_L2
	rec.Reset()
	dstU32[2], dstU32[3] = 0, 0
	ctrl64 := uint32(2<<0) | uint32(2<<8) | uint32(1<<16) | uint32(1<<20) // SRC=TC_L2, DST=TC_L2, COUNT=64b, WR_CONFIRM
	rec.emit(
		pm4Pkt3(pkt3CopyData, 5),
		ctrl64,
		uint32(src.Addr),
		uint32(src.Addr>>32),
		uint32(dst.Addr+8),
		uint32((dst.Addr+8)>>32),
	)
	if !submitTimed("COPY_DATA copy64") {
		return
	}
	t.Logf("[Probe 6D COPY_DATA copy64] got=[0x%08x,0x%08x] want=[0x%08x,0x%08x]",
		dstU32[2], dstU32[3], srcU32[0], srcU32[1])

	// 3. PACKET3_DMA_DATA (0x50): immediate fill & VRAM->VRAM copy
	eng := ctx.DefaultSDMAEngine()
	for _, sz := range []uint64{4 << 10, 64 << 10, 1 << 20} {
		// Immediate fill -> vramDst
		rec.Reset()
		dmaFillCtrl := uint32(2<<29) | uint32(3<<20) | uint32(1<<31) // SRC_SEL=DATA(2), DST_SEL=L2(3), CP_SYNC=1
		dmaCmd := uint32(1<<30) | uint32(sz)                         // RAW_WAIT | BYTE_COUNT
		rec.emit(
			pm4Pkt3(pkt3DmaData, 6),
			dmaFillCtrl,
			0xBEEF5678,
			0,
			uint32(vramDst.Addr),
			uint32(vramDst.Addr>>32),
			dmaCmd,
		)
		if !submitTimed("DMA_DATA fill") {
			return
		}
		if err := ctx.SDMACopySync(dst.Ptr, false, vramDst.Ptr, true, sz, eng); err != nil {
			t.Fatal(err)
		}
		okFill := true
		for i := uint64(0); i < sz/4; i++ {
			if dstU32[i] != 0xBEEF5678 {
				t.Logf("[Probe 6D DMA_DATA fill %d KiB] MISMATCH idx=%d got=0x%08x", sz>>10, i, dstU32[i])
				okFill = false
				break
			}
		}
		if okFill {
			t.Logf("[Probe 6D DMA_DATA fill %4d KiB] PASS", sz>>10)
		}

		// Copy vramSrc -> vramDst
		if err := ctx.SDMACopySync(vramSrc.Ptr, true, src.Ptr, false, sz, eng); err != nil {
			t.Fatal(err)
		}
		if err := ctx.MemoryFill(vramDst.Ptr, 0, sz/4); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		dmaCopyCtrl := uint32(3<<29) | uint32(3<<20) | uint32(1<<31) // SRC_SEL=L2(3), DST_SEL=L2(3), CP_SYNC=1
		rec.emit(
			pm4Pkt3(pkt3DmaData, 6),
			dmaCopyCtrl,
			uint32(vramSrc.Addr),
			uint32(vramSrc.Addr>>32),
			uint32(vramDst.Addr),
			uint32(vramDst.Addr>>32),
			dmaCmd,
		)
		if !submitTimed("DMA_DATA copy") {
			return
		}
		if err := ctx.SDMACopySync(dst.Ptr, false, vramDst.Ptr, true, sz, eng); err != nil {
			t.Fatal(err)
		}
		okCopy := true
		for i := uint64(0); i < sz/4; i++ {
			if dstU32[i] != srcU32[i] {
				t.Logf("[Probe 6D DMA_DATA copy %d KiB] MISMATCH idx=%d got=0x%08x want=0x%08x", sz>>10, i, dstU32[i], srcU32[i])
				okCopy = false
				break
			}
		}
		if okCopy {
			t.Logf("[Probe 6D DMA_DATA copy %4d KiB] PASS", sz>>10)
		}
	}

	// Benchmark DMA_DATA fill/copy vs GPU timestamps
	tsPool, err := ctx.NewTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer tsPool.Destroy()
	for _, sz := range []uint64{4 << 10, 64 << 10, 1 << 20} {
		dmaCmd := uint32(1<<30) | uint32(sz)
		dmaFillCtrl := uint32(2<<29) | uint32(3<<20) | uint32(1<<31)
		dmaCopyCtrl := uint32(3<<29) | uint32(3<<20) | uint32(1<<31)
		var fillUS, copyUS []float64
		for r := 0; r <= 7; r++ {
			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			rec.emit(pm4Pkt3(pkt3DmaData, 6), dmaFillCtrl, 0, 0, uint32(vramDst.Addr), uint32(vramDst.Addr>>32), dmaCmd)
			rec.CSPartialFlush()
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if !submitTimed("DMA_DATA fill bench") {
				return
			}
			ts := tsPool.Read(0, 2)
			df := PM4TicksToUS(ts[1] - ts[0])

			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			rec.emit(pm4Pkt3(pkt3DmaData, 6), dmaCopyCtrl, uint32(vramSrc.Addr), uint32(vramSrc.Addr>>32), uint32(vramDst.Addr), uint32(vramDst.Addr>>32), dmaCmd)
			rec.CSPartialFlush()
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if !submitTimed("DMA_DATA copy bench") {
				return
			}
			ts2 := tsPool.Read(0, 2)
			dc := PM4TicksToUS(ts2[1] - ts2[0])
			if r == 0 {
				continue
			}
			fillUS = append(fillUS, df)
			copyUS = append(copyUS, dc)
		}
		fMed := medianFloat(fillUS)
		cMed := medianFloat(copyUS)
		t.Logf("[Probe 6D DMA_DATA BW %4d KiB] Fill=%.2f us (%.1f GB/s) | Copy=%.2f us (%.1f GB/s)",
			sz>>10, fMed, float64(sz)/(fMed*1e3), cMed, float64(sz)/(cMed*1e3))
	}
}
