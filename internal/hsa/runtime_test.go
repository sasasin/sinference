package hsa

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

func TestHSARuntimePrimitivesR9700(t *testing.T) {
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
