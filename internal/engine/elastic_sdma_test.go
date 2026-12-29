package engine

import (
	"sync"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func parallelTouchPages4K(buf []byte, workers int) {
	if len(buf) == 0 {
		return
	}
	if workers < 1 {
		workers = 1
	}
	chunk := ((len(buf) + workers - 1) / workers + 4095) &^ 4095
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		off := w * chunk
		if off >= len(buf) {
			break
		}
		end := off + chunk
		if end > len(buf) {
			end = len(buf)
		}
		wg.Add(1)
		go func(s []byte) {
			defer wg.Done()
			for i := 0; i < len(s); i += 4096 {
				s[i] = 0
			}
		}(buf[off:end])
	}
	wg.Wait()
}

func TestElasticSDMASpillRestoreRoundtrip(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	const segBytes = 512 << 20
	vram, err := ctx.AllocVRAM(segBytes)
	if err != nil {
		t.Fatalf("AllocVRAM(%d): %v", segBytes, err)
	}
	defer vram.Free()

	mmapAlloc := func() []byte {
		b, err := syscall.Mmap(-1, 0, segBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if err != nil {
			t.Fatalf("Mmap: %v", err)
		}
		return b
	}
	src := mmapAlloc()
	defer func() { _ = syscall.Munmap(src) }()
	srcU64 := unsafe.Slice((*uint64)(unsafe.Pointer(&src[0])), segBytes/8)
	for i := 0; i < len(srcU64); i += 8 {
		srcU64[i] = uint64(i)*0x9e3779b97f4a7c15 ^ 0xdeadbeefcafebabe
	}

	e := &Engine{hsaCtx: ctx}
	defer e.closeElasticBounce()
	engMask := ctx.DefaultSDMAEngine()

	// Seed VRAM from resident src
	if err := e.copyHostToVRAMLocked(vram, 0, src); err != nil {
		t.Fatalf("seed VRAM: %v", err)
	}

	// (a) Double-buffered 2x32 MiB pre-pinned SDMA Bounce on COLD mmap D2H + RESIDENT H2D
	if err := e.ensureElasticBounce(); err != nil {
		t.Fatalf("ensureElasticBounce: %v", err)
	}
	sdmaBounce := func(d2h bool, buf []byte) time.Duration {
		nChunks := (len(buf) + elasticBounceBytes - 1) / elasticBounceBytes
		var slotSig [2]*hsa.Signal
		waitSlot := func(slot int) {
			if slotSig[slot] != nil {
				if err := slotSig[slot].WaitZero(ctx.TimeoutTicks(hsa.DefaultTimeoutSeconds), true); err != nil {
					t.Fatalf("WaitZero: %v", err)
				}
				slotSig[slot].Destroy()
				slotSig[slot] = nil
			}
		}
		submit := func(ci int, n int) {
			slot := ci & 1
			off := ci * elasticBounceBytes
			sig, err := ctx.CreateSignal(1)
			if err != nil {
				t.Fatalf("CreateSignal: %v", err)
			}
			vPtr := unsafe.Add(vram.Ptr, off)
			if d2h {
				err = ctx.SDMACopyAsync(e.elasticBounceBuf[slot].Ptr, false, vPtr, true, uint64(n), engMask, nil, sig)
			} else {
				err = ctx.SDMACopyAsync(vPtr, true, e.elasticBounceBuf[slot].Ptr, false, uint64(n), engMask, nil, sig)
			}
			if err != nil {
				sig.Destroy()
				t.Fatalf("SDMACopyAsync: %v", err)
			}
			slotSig[slot] = sig
		}
		t0 := time.Now()
		if d2h {
			n0 := len(buf)
			if n0 > elasticBounceBytes {
				n0 = elasticBounceBytes
			}
			submit(0, n0)
			for ci := 0; ci < nChunks; ci++ {
				slot := ci & 1
				off := ci * elasticBounceBytes
				end := off + elasticBounceBytes
				if end > len(buf) {
					end = len(buf)
				}
				if ci+1 < nChunks {
					n1 := len(buf) - end
					if n1 > elasticBounceBytes {
						n1 = elasticBounceBytes
					}
					submit(ci+1, n1)
				}
				waitSlot(slot)
				parallelCopyBytes(buf[off:end], e.elasticBounceMem[slot][:end-off])
			}
		} else {
			for ci := 0; ci < nChunks; ci++ {
				slot := ci & 1
				waitSlot(slot)
				off := ci * elasticBounceBytes
				end := off + elasticBounceBytes
				if end > len(buf) {
					end = len(buf)
				}
				parallelCopyBytes(e.elasticBounceMem[slot][:end-off], buf[off:end])
				submit(ci, end-off)
			}
			waitSlot(0)
			waitSlot(1)
		}
		return time.Since(t0)
	}

	verifyBuf := func(label string, b []byte) {
		du := unsafe.Slice((*uint64)(unsafe.Pointer(&b[0])), segBytes/8)
		for i := 0; i < len(srcU64); i += 8 {
			if du[i] != srcU64[i] {
				t.Fatalf("%s mismatch at u64[%d]: got %#x want %#x", label, i, du[i], srcU64[i])
			}
		}
	}

	// (a) SDMA Bounce on COLD mmap D2H
	dstA := mmapAlloc()
	d2hA := sdmaBounce(true, dstA)
	verifyBuf("SDMA-Bounce", dstA)
	// Resident H2D
	h2dA := sdmaBounce(false, dstA)
	_ = syscall.Munmap(dstA)
	t.Logf("[A: SDMA Bounce 2x32M ] COLD D2H=%.2f ms (%.2f GB/s) | RES H2D=%.2f ms (%.2f GB/s)",
		float64(d2hA.Microseconds())/1000.0, (float64(segBytes)/1e9)/d2hA.Seconds(),
		float64(h2dA.Microseconds())/1000.0, (float64(segBytes)/1e9)/h2dA.Seconds())

	// (b) 8-worker parallel page-touch + LockHostMemory + SDMA on COLD mmap D2H
	dstB := mmapAlloc()
	t0 := time.Now()
	parallelTouchPages4K(dstB, 8)
	tTouch := time.Since(t0)
	lb, err := ctx.LockHostMemory(unsafe.Pointer(&dstB[0]), segBytes)
	if err != nil {
		t.Fatalf("LockHostMemory: %v", err)
	}
	tLock := time.Since(t0) - tTouch
	tD := time.Now()
	if err := ctx.SDMACopySync(lb.Ptr, true, vram.Ptr, true, segBytes, engMask); err != nil {
		lb.Free()
		t.Fatalf("SDMACopySync D2H: %v", err)
	}
	lb.Free()
	d2hB := time.Since(t0)
	tSDMA := time.Since(tD)
	verifyBuf("ParTouch+Lock+SDMA", dstB)

	tH := time.Now()
	lb2, err := ctx.LockHostMemory(unsafe.Pointer(&dstB[0]), segBytes)
	if err != nil {
		t.Fatalf("LockHostMemory H2D: %v", err)
	}
	_ = ctx.SDMACopySync(vram.Ptr, true, lb2.Ptr, true, segBytes, engMask)
	lb2.Free()
	h2dB := time.Since(tH)
	_ = syscall.Munmap(dstB)
	t.Logf("[B: ParTouch+Lock+SDMA] COLD D2H=%.2f ms (touch=%.1f lock=%.1f sdma=%.1f, %.2f GB/s) | RES H2D=%.2f ms (%.2f GB/s)",
		float64(d2hB.Microseconds())/1000.0,
		float64(tTouch.Microseconds())/1000.0, float64(tLock.Microseconds())/1000.0, float64(tSDMA.Microseconds())/1000.0,
		(float64(segBytes)/1e9)/d2hB.Seconds(),
		float64(h2dB.Microseconds())/1000.0, (float64(segBytes)/1e9)/h2dB.Seconds())
}
