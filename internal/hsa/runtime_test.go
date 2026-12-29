package hsa

import (
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

func TestHSARuntimePrimitivesR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	// Build a trivial kernel that writes val to dst[0]
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0)  // s[2:3] = dstAddr
	a.SLoadB32(4, 0, 8)  // s4 = val
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.VMovB32(1, 4) // v1 = s4
	a.GlobalStoreB32(0, 1, 2, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name: "rt_write_u32", VGPRCount: 8, SGPRCount: 16, KernargSize: 16, MaxWGSize: 32, Code: code,
	})
	if err != nil {
		t.Fatalf("LoadSpec: %v", err)
	}
	defer k.Destroy()

	outBuf, err := ctx.AllocHostFine(512)
	if err != nil {
		t.Fatal(err)
	}
	defer outBuf.Free()

	// 1. Host-to-GPU Event inside a single PM4_IB + 10 ns TimestampPool
	ev, err := ctx.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer ev.Destroy()
	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatal(err)
	}
	defer tsPool.Destroy()

	rec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	type writeArgs struct {
		Dst uint64
		Val uint32
		Pad uint32
	}
	args1 := writeArgs{Dst: outBuf.Addr, Val: 0x1111}
	args2 := writeArgs{Dst: outBuf.Addr + 4, Val: 0x2222}

	ctx.BeginCmd(rec)
	ctx.RecordWriteTimestamp(rec, tsPool, 0)
	if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&args1), 16, 1, 1, 1); err != nil {
		t.Fatal(err)
	}
	ctx.RecordBarrierHostToCompute(rec)
	if err := ctx.RecordWaitEventHost(rec, ev); err != nil {
		t.Fatal(err)
	}
	if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&args2), 16, 1, 1, 1); err != nil {
		t.Fatal(err)
	}
	ctx.RecordWriteTimestamp(rec, tsPool, 1)
	if err := ctx.EndCmd(rec); err != nil {
		t.Fatal(err)
	}

	tl := ctx.NewTimeline()
	defer tl.Destroy()
	if err := ctx.SubmitTimeline(0, rec, nil, 0, tl, 1); err != nil {
		t.Fatalf("SubmitTimeline: %v", err)
	}

	// Wait until GPU completes args1, verify args2 has NOT run yet, then Set() event from CPU!
	deadline := time.Now().Add(2 * time.Second)
	for outBuf.U32Slice()[0] != 0x1111 && time.Now().Before(deadline) {
		time.Sleep(50 * time.Microsecond)
	}
	if outBuf.U32Slice()[0] != 0x1111 {
		t.Fatalf("expected out[0]=0x1111 before event, got 0x%x", outBuf.U32Slice()[0])
	}
	if outBuf.U32Slice()[1] != 0 {
		t.Fatalf("expected out[1]=0 while blocked on event, got 0x%x", outBuf.U32Slice()[1])
	}
	ev.Set()
	if err := ctx.WaitTimeline(tl, 1, 5_000_000_000); err != nil {
		t.Fatalf("WaitTimeline(1): %v", err)
	}
	if outBuf.U32Slice()[1] != 0x2222 {
		t.Fatalf("expected out[1]=0x2222 after event, got 0x%x", outBuf.U32Slice()[1])
	}
	ts := tsPool.Read(0, 2)
	if ts[1] <= ts[0] {
		t.Fatalf("timestamps did not advance: ts0=%d ts1=%d", ts[0], ts[1])
	}
	t.Logf("Event + Timeline + TimestampPool PASS (dt=%.1f us)", PM4TicksToUS(ts[1]-ts[0]))

	// 2. Cross-queue Timeline dependency (Q0 -> Q1) + SubmitPairAndWait + KernargArena auto-grow!
	rec2, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer rec2.Free()

	ctx.BeginCmd(rec2)
	// Write > 4096 bytes of kernargs (> 64 dispatches) to exercise auto-grow across 80 distinct slots!
	for i := uint32(0); i < 80; i++ {
		arg := writeArgs{Dst: outBuf.Addr + 8 + uint64(i)*4, Val: 0x3000 + i}
		if err := ctx.RecordDispatch(rec2, k, unsafe.Pointer(&arg), 16, 1, 1, 1); err != nil {
			t.Fatalf("auto-grow dispatch %d: %v", i, err)
		}
	}
	if err := ctx.EndCmd(rec2); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SubmitTimeline(1, rec2, tl, 1, tl, 2); err != nil {
		t.Fatalf("SubmitTimeline Q1: %v", err)
	}
	if err := ctx.WaitTimeline(tl, 2, 5_000_000_000); err != nil {
		t.Fatalf("WaitTimeline(2): %v", err)
	}
	for i := uint32(0); i < 80; i++ {
		if got := outBuf.U32Slice()[2+i]; got != 0x3000+i {
			t.Fatalf("expected out[%d]=0x%x, got 0x%x", 2+i, 0x3000+i, got)
		}
	}
	if err := ctx.WaitIdle(); err != nil {
		t.Fatalf("WaitIdle: %v", err)
	}
	t.Logf("Cross-queue Timeline + KernargArena auto-grow (80 dispatches) + WaitIdle PASS")
}

func TestTimelineSignalInvariantsAndTimeout(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	// 1. Bounded finite timeout conversion (never 0 or unlimited)
	if ticks := ctx.TimeoutTicks(0); ticks == 0 {
		t.Fatalf("TimeoutTicks(0) must clamp to finite positive default")
	}
	if ticks := ctx.TimeoutTicks(999999); ticks != ctx.TimeoutTicks(MaxWaitTimeoutSeconds) {
		t.Fatalf("TimeoutTicks(999999)=%d != clamped max %d", ticks, ctx.TimeoutTicks(MaxWaitTimeoutSeconds))
	}
	if ticks := ctx.TimeoutTicksNS(0); ticks != ctx.TimeoutTicks(MaxWaitTimeoutSeconds) {
		t.Fatalf("TimeoutTicksNS(0)=%d != clamped max %d", ticks, ctx.TimeoutTicks(MaxWaitTimeoutSeconds))
	}
	if ticks := ctx.TimeoutTicksNS(^uint64(0)); ticks != ctx.TimeoutTicks(MaxWaitTimeoutSeconds) {
		t.Fatalf("TimeoutTicksNS(MaxUint64)=%d != clamped max %d", ticks, ctx.TimeoutTicks(MaxWaitTimeoutSeconds))
	}

	// 2. Direct signal lifetime invariant checks
	tl := ctx.NewTimeline()
	defer tl.Destroy()
	sig, err := ctx.CreateSignal(1)
	if err != nil {
		t.Fatal(err)
	}
	defer sig.Destroy()

	tl.mu.Lock()
	// Incomplete signal (val == 1 != 0) MUST be rejected
	if err := tl.checkRecycleSafeLocked(sig); err == nil {
		t.Fatalf("checkRecycleSafeLocked accepted signal with val=1 != 0")
	}
	sig.StoreRelease(0)
	// Signal still in pending MUST be rejected even if value == 0
	tl.pending[42] = timelineEntry{sig: sig, qIdx: 0}
	if err := tl.checkRecycleSafeLocked(sig); err == nil {
		t.Fatalf("checkRecycleSafeLocked accepted signal still in pending map")
	}
	delete(tl.pending, 42)
	// Signal with active cross-queue waitRefs MUST be rejected
	tl.waitRefs[sig] = 1
	if err := tl.checkRecycleSafeLocked(sig); err == nil {
		t.Fatalf("checkRecycleSafeLocked accepted signal with active waitRefs")
	}
	delete(tl.waitRefs, sig)
	// Clean signal (val == 0, not pending, waitRefs == 0) MUST be accepted
	if err := tl.checkRecycleSafeLocked(sig); err != nil {
		t.Fatalf("checkRecycleSafeLocked rejected clean signal: %v", err)
	}
	tl.mu.Unlock()

	// 3. Duplicate pending timeline value rejection + finite timeout diagnostics on blocked Event
	ev, err := ctx.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer ev.Destroy()

	rec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	ctx.BeginCmd(rec)
	if err := ctx.RecordWaitEventHost(rec, ev); err != nil {
		t.Fatal(err)
	}
	if err := ctx.EndCmd(rec); err != nil {
		t.Fatal(err)
	}

	if err := ctx.SubmitTimeline(0, rec, nil, 0, tl, 10); err != nil {
		t.Fatalf("SubmitTimeline(10): %v", err)
	}
	// Duplicate submission on pending value 10 MUST fail
	if err := ctx.SubmitTimeline(0, rec, nil, 0, tl, 10); err == nil {
		ev.Set()
		t.Fatalf("expected error for duplicate pending timeline value 10")
	}
	// AssertDrained MUST report pending incomplete signal
	if err := tl.AssertDrained(); err == nil {
		ev.Set()
		t.Fatalf("AssertDrained expected error while val=10 is blocked on Event")
	}
	// Short finite timeout (80ms) MUST time out with rich diagnostic info
	err = ctx.WaitTimeline(tl, 10, 80_000_000)
	if err == nil {
		ev.Set()
		t.Fatalf("expected timeout error from WaitTimeline while Event is unset")
	}
	for _, wantSub := range []string{"val=10", "completed=", "maxIssued=10", "pending="} {
		if !strings.Contains(err.Error(), wantSub) {
			ev.Set()
			t.Fatalf("timeout error %q missing diagnostic %q", err.Error(), wantSub)
		}
	}
	// Unblock Event and verify clean drain
	ev.Set()
	if err := ctx.WaitTimeline(tl, 10, 5_000_000_000); err != nil {
		t.Fatalf("WaitTimeline(10) after ev.Set: %v", err)
	}
	if err := tl.AssertDrained(); err != nil {
		t.Fatalf("AssertDrained after completion: %v", err)
	}
	t.Logf("Timeline signal invariants, duplicate guard, and finite timeout diagnostics PASS")
}

func TestTimelineMultiGoroutineMultiQueueRace(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	// Build a fast kernel that writes dst[0] = val
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0)
	a.SLoadB32(4, 0, 8)
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.VMovB32(1, 4)
	a.GlobalStoreB32(0, 1, 2, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name: "rt_race_write", VGPRCount: 8, SGPRCount: 16, KernargSize: 16, MaxWGSize: 32, Code: code,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer k.Destroy()

	const numWorkers = 4
	const itersPerWorker = 24
	outBuf, err := ctx.AllocHostFine(uint64(numWorkers * itersPerWorker * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer outBuf.Free()

	tl := ctx.NewTimeline()
	defer tl.Destroy()

	var nextVal atomic.Uint64
	var lastIssued atomic.Uint64
	var wg sync.WaitGroup
	errCh := make(chan error, numWorkers*itersPerWorker)

	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			rec, err := ctx.NewPM4Recorder(4096, 4096)
			if err != nil {
				errCh <- err
				return
			}
			defer rec.Free()

			type writeArgs struct {
				Dst uint64
				Val uint32
				Pad uint32
			}
			for it := 0; it < itersPerWorker; it++ {
				slotIdx := workerID*itersPerWorker + it
				want := uint32(0xA0000000 | (workerID << 16) | it)
				args := writeArgs{Dst: outBuf.Addr + uint64(slotIdx)*4, Val: want}

				ctx.BeginCmd(rec)
				if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&args), 16, 1, 1, 1); err != nil {
					errCh <- err
					return
				}
				if err := ctx.EndCmd(rec); err != nil {
					errCh <- err
					return
				}

				// Cross-queue wait on a recent timeline value submitted by another goroutine/queue!
				waitVal := lastIssued.Load()
				sigVal := nextVal.Add(1)
				qIdx := uint32((workerID + it) % 4)
				if err := ctx.SubmitTimeline(qIdx, rec, tl, waitVal, tl, sigVal); err != nil {
					errCh <- err
					return
				}
				lastIssued.Store(sigVal)

				if err := ctx.WaitTimeline(tl, sigVal, 5_000_000_000); err != nil {
					errCh <- err
					return
				}
				if got := outBuf.U32Slice()[slotIdx]; got != want {
					errCh <- fmt.Errorf("worker %d iter %d: got 0x%x want 0x%x", workerID, it, got, want)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	if err := ctx.WaitIdle(); err != nil {
		t.Fatalf("WaitIdle: %v", err)
	}
	if err := tl.AssertDrained(); err != nil {
		t.Fatalf("AssertDrained: %v", err)
	}
	t.Logf("Multi-goroutine (%d workers x %d iters across 4 queues) -race stress test PASS", numWorkers, itersPerWorker)
}

func TestCondExecWaitEventAndCloseDrain(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	// (a) CondExec + RecordWaitEventHost (HW PACKET3_WAIT_REG_MEM)
	condVRAM, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatalf("AllocVRAM condVRAM: %v", err)
	}
	defer condVRAM.Free()

	outBuf, err := ctx.AllocHostFine(64)
	if err != nil {
		t.Fatalf("AllocHostFine outBuf: %v", err)
	}
	defer outBuf.Free()
	outU32 := outBuf.U32Slice()

	ev, err := ctx.NewEvent()
	if err != nil {
		t.Fatalf("NewEvent: %v", err)
	}
	defer ev.Destroy()

	rec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	// cond == 0: CondExec must skip RecordWaitEventHost even though ev is unset.
	outU32[0] = 0
	outU32[1] = 0
	ev.Reset()
	ctx.BeginCmd(rec)
	rec.WriteData32(condVRAM.Addr, 0)
	rec.BarrierCompute(true)
	pIdx := rec.CondExecBegin(condVRAM.Addr)
	if err := ctx.RecordWaitEventHost(rec, ev); err != nil {
		t.Fatalf("RecordWaitEventHost(skip): %v", err)
	}
	rec.WriteData32(outBuf.Addr, 0x1111)
	rec.CondExecEnd(pIdx)
	rec.WriteData32(outBuf.Addr+4, 0x2222)
	if err := ctx.EndCmd(rec); err != nil {
		t.Fatalf("EndCmd(skip): %v", err)
	}
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		t.Fatalf("CondExec skip stalled or failed: %v", err)
	}
	if outU32[0] != 0 || outU32[1] != 0x2222 {
		t.Fatalf("CondExec skip mismatch: out[0]=0x%x out[1]=0x%x (want 0, 0x2222)", outU32[0], outU32[1])
	}

	// cond == 1: CondExec must enter RecordWaitEventHost, stall until ev.Set(), then finish.
	outU32[0] = 0
	outU32[1] = 0
	ev.Reset()
	ctx.BeginCmd(rec)
	rec.WriteData32(condVRAM.Addr, 1)
	rec.BarrierCompute(true)
	pIdx = rec.CondExecBegin(condVRAM.Addr)
	if err := ctx.RecordWaitEventHost(rec, ev); err != nil {
		t.Fatalf("RecordWaitEventHost(wait): %v", err)
	}
	rec.WriteData32(outBuf.Addr, 0x1111)
	rec.CondExecEnd(pIdx)
	rec.WriteData32(outBuf.Addr+4, 0x2222)
	if err := ctx.EndCmd(rec); err != nil {
		t.Fatalf("EndCmd(wait): %v", err)
	}
	tl := ctx.NewTimeline()
	defer tl.Destroy()
	if err := ctx.SubmitTimeline(0, rec, nil, 0, tl, 1); err != nil {
		t.Fatalf("SubmitTimeline(wait): %v", err)
	}
	time.Sleep(2 * time.Millisecond)
	if atomic.LoadUint32(&outU32[0]) != 0 || atomic.LoadUint32(&outU32[1]) != 0 {
		ev.Set()
		t.Fatalf("CondExec wait did not stall: out[0]=0x%x out[1]=0x%x", outU32[0], outU32[1])
	}
	ev.Set()
	if err := ctx.WaitTimeline(tl, 1, 5_000_000_000); err != nil {
		t.Fatalf("WaitTimeline(wait): %v", err)
	}
	if outU32[0] != 0x1111 || outU32[1] != 0x2222 {
		t.Fatalf("CondExec wait mismatch: out[0]=0x%x out[1]=0x%x (want 0x1111, 0x2222)", outU32[0], outU32[1])
	}

	// (b) Context.Close() drains active queues before destroying them, is idempotent, and rejects Queue().
	ctx2, err := NewContext()
	if err != nil {
		t.Fatalf("NewContext(ctx2): %v", err)
	}
	drainBuf, err := ctx2.AllocHostFine(256)
	if err != nil {
		ctx2.Close()
		t.Fatalf("AllocHostFine(drainBuf): %v", err)
	}
	defer drainBuf.Free()
	drainU32 := drainBuf.U32Slice()
	clear(drainU32)

	recDrain, err := ctx2.NewPM4Recorder(4096, 4096)
	if err != nil {
		ctx2.Close()
		t.Fatalf("NewPM4Recorder(recDrain): %v", err)
	}
	defer recDrain.Free()
	ctx2.BeginCmd(recDrain)
	for i := uint32(0); i < 64; i++ {
		recDrain.WriteData32(drainBuf.Addr+uint64(i)*4, 0xD000+i)
	}
	if err := ctx2.EndCmd(recDrain); err != nil {
		ctx2.Close()
		t.Fatalf("EndCmd(recDrain): %v", err)
	}
	tl2 := ctx2.NewTimeline()
	defer tl2.Destroy()
	if err := ctx2.SubmitTimeline(0, recDrain, nil, 0, tl2, 1); err != nil {
		ctx2.Close()
		t.Fatalf("SubmitTimeline(recDrain): %v", err)
	}
	// Intentionally skip WaitTimeline and close directly to verify best-effort queue drain.
	ctx2.Close()
	for i := uint32(0); i < 64; i++ {
		if got := atomic.LoadUint32(&drainU32[i]); got != 0xD000+i {
			t.Fatalf("Context.Close did not drain queue: drain[%d]=0x%x want 0x%x", i, got, 0xD000+i)
		}
	}
	// Idempotent second Close() and Queue() error after close.
	ctx2.Close()
	if _, err := ctx2.Queue(0); err == nil {
		t.Fatalf("expected error from Queue(0) after Context.Close()")
	}
	t.Log("CondExec + WaitRegMem RecordWaitEventHost + Context.Close drain PASS")
}
