package hsa

import (
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

func buildWriteU32Kernel(t *testing.T, ctx *Context, name string) *Kernel {
	t.Helper()
	// kernarg[0..7] = uint64 dstAddr, kernarg[8..11] = uint32 val
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0)
	a.SLoadB32(4, 0, 8)
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.VMovB32(1, 4)
	a.GlobalStoreB32Ex(0, 1, 2, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("buildWriteU32Kernel finalize: %v", err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("buildWriteU32Kernel LoadSpec: %v", err)
	}
	return k
}

func buildIncU32Kernel(t *testing.T, ctx *Context) *Kernel {
	t.Helper()
	// kernarg[0..7] = uint64 addr
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0)
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.GlobalLoadB32Ex(1, 0, 2, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VAddNcU32(1, rdna4.SImm(1), 1)
	a.GlobalStoreB32Ex(0, 1, 2, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("buildIncU32Kernel finalize: %v", err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_inc_u32",
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("buildIncU32Kernel LoadSpec: %v", err)
	}
	return k
}

func buildNoopKernel(t *testing.T, ctx *Context) *Kernel {
	t.Helper()
	a := rdna4.NewAsm()
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("buildNoopKernel finalize: %v", err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_noop",
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("buildNoopKernel LoadSpec: %v", err)
	}
	return k
}

// Probe 1A: Verify PACKET3_WAIT_REG_MEM and PACKET3_COND_EXEC correctness and latency vs existing primitives.
func TestProbeGPUCtrl_PM4Primitives(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}

	hostBuf, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine: %v", err)
	}
	defer hostBuf.Free()
	hostU32 := hostBuf.U32Slice()

	condVRAM, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatalf("AllocVRAM: %v", err)
	}
	defer condVRAM.Free()

	tsPool, err := ctx.NewTimestampPool(64)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()

	kWrite := buildWriteU32Kernel(t, ctx, "probe_write_u32")
	defer kWrite.Destroy()
	kNoop := buildNoopKernel(t, ctx)
	defer kNoop.Destroy()

	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	// 1. WaitRegMem Eq wakeup from host
	flagAddr := hostBuf.Addr
	outAddr := hostBuf.Addr + 64
	hostU32[0] = 0
	hostU32[16] = 0
	rec.Reset()
	rec.WaitRegMem(flagAddr, WaitRegMemFuncEq, 1, 0xFFFFFFFF, 10, true)
	rec.WriteData32(outAddr, 0xCAFEBABE)
	if err := rec.Upload(); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	sig, err := ctx.CreateSignal(1)
	if err != nil {
		t.Fatalf("CreateSignal: %v", err)
	}
	defer sig.Destroy()
	if err := rec.SubmitAsync(q, true, FenceSystem, FenceSystem, sig); err != nil {
		t.Fatalf("SubmitAsync WaitRegMem Eq: %v", err)
	}
	time.Sleep(2 * time.Millisecond)
	if v := atomic.LoadUint32(&hostU32[16]); v != 0 {
		t.Fatalf("WaitRegMem Eq did not stall: out=0x%x", v)
	}
	atomic.StoreUint32(&hostU32[0], 1)
	if err := sig.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
		t.Fatalf("WaitRegMem Eq timeout: %v", err)
	}
	if v := atomic.LoadUint32(&hostU32[16]); v != 0xCAFEBABE {
		t.Fatalf("WaitRegMem Eq out mismatch: got 0x%x want 0xCAFEBABE", v)
	}

	// 2. WaitRegMem Ge wakeup with sequence value
	hostU32[0] = 5
	hostU32[16] = 0
	rec.Reset()
	rec.WaitRegMem(flagAddr, WaitRegMemFuncGe, 7, 0xFFFFFFFF, 10, true)
	rec.WriteData32(outAddr, 0x55AA1234)
	if err := rec.Upload(); err != nil {
		t.Fatalf("Upload Ge: %v", err)
	}
	sig.StoreRelease(1)
	if err := rec.SubmitAsync(q, true, FenceSystem, FenceSystem, sig); err != nil {
		t.Fatalf("SubmitAsync WaitRegMem Ge: %v", err)
	}
	time.Sleep(1 * time.Millisecond)
	if v := atomic.LoadUint32(&hostU32[16]); v != 0 {
		t.Fatalf("WaitRegMem Ge did not stall: out=0x%x", v)
	}
	atomic.StoreUint32(&hostU32[0], 8)
	if err := sig.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
		t.Fatalf("WaitRegMem Ge timeout: %v", err)
	}
	if v := atomic.LoadUint32(&hostU32[16]); v != 0x55AA1234 {
		t.Fatalf("WaitRegMem Ge out mismatch: got 0x%x want 0x55AA1234", v)
	}
	t.Log("PASS: WaitRegMem Eq and Ge host wakeup verified")

	// 3. Latency: 48x WaitRegMem vs 48x RecordWaitEventHost (pre-set flag = 1)
	hostU32[0] = 1
	ev, err := ctx.NewEvent()
	if err != nil {
		t.Fatalf("NewEvent: %v", err)
	}
	defer ev.Destroy()
	ev.Set()

	// Test WaitRegMem cached vs bypass + RecordWaitEventHost
	var waitRegUS, waitRegCachedUS, waitEvUS float64
	for range 5 {
		rec.Reset()
		ctx.RecordWriteTimestamp(rec, tsPool, 0)
		for range 48 {
			rec.WaitRegMem(flagAddr, WaitRegMemFuncEq, 1, 0xFFFFFFFF, 10, true)
		}
		ctx.RecordWriteTimestamp(rec, tsPool, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait 48x WaitRegMem(bypass): %v", err)
		}
		ts := tsPool.Read(0, 2)
		waitRegUS = PM4TicksToUS(ts[1] - ts[0])

		rec.Reset()
		ctx.RecordWriteTimestamp(rec, tsPool, 0)
		for range 48 {
			rec.WaitRegMem(flagAddr, WaitRegMemFuncEq, 1, 0xFFFFFFFF, 10, false)
		}
		ctx.RecordWriteTimestamp(rec, tsPool, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait 48x WaitRegMem(cached): %v", err)
		}
		ts = tsPool.Read(0, 2)
		waitRegCachedUS = PM4TicksToUS(ts[1] - ts[0])

		rec.Reset()
		ctx.RecordWriteTimestamp(rec, tsPool, 2)
		for range 48 {
			if err := ctx.RecordWaitEventHost(rec, ev); err != nil {
				t.Fatalf("RecordWaitEventHost: %v", err)
			}
		}
		ctx.RecordWriteTimestamp(rec, tsPool, 3)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait 48x EventWait: %v", err)
		}
		ts = tsPool.Read(2, 2)
		waitEvUS = PM4TicksToUS(ts[1] - ts[0])
	}
	t.Logf("[Probe 1A Wait Latency] 48x WaitRegMem(bypass): %.2f us (%.3f us/l) | 48x WaitRegMem(cached): %.2f us (%.3f us/l) | 48x RecordWaitEventHost: %.2f us (%.3f us/l)",
		waitRegUS, waitRegUS/48.0, waitRegCachedUS, waitRegCachedUS/48.0, waitEvUS, waitEvUS/48.0)

	// 4. CondExec correctness: GPU kernel writes condBuf (VRAM), then BarrierCompute, then CondExec
	type writeArgs struct {
		Dst uint64
		Val uint32
		Pad uint32
	}
	for _, flushL2 := range []bool{false, true} {
		for _, condVal := range []uint32{0, 1} {
			hostU32[16] = 0
			hostU32[17] = 0
			rec.Reset()
			aCond := writeArgs{Dst: condVRAM.Addr, Val: condVal}
			if err := rec.DispatchDirectArgs(kWrite, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&aCond), 16); err != nil {
				t.Fatalf("Dispatch cond write: %v", err)
			}
			rec.BarrierCompute(flushL2)
			pIdx := rec.CondExecBegin(condVRAM.Addr)
			rec.WriteData32(outAddr, 0x12345678)
			aOut := writeArgs{Dst: outAddr + 4, Val: 0x87654321}
			if err := rec.DispatchDirectArgs(kWrite, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&aOut), 16); err != nil {
				t.Fatalf("Dispatch inner write: %v", err)
			}
			rec.CondExecEnd(pIdx)
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("CondExec(flushL2=%v, cond=%d): %v", flushL2, condVal, err)
			}
			gotCP := atomic.LoadUint32(&hostU32[16])
			gotKern := atomic.LoadUint32(&hostU32[17])
			wantCP, wantKern := uint32(0), uint32(0)
			if condVal == 1 {
				wantCP, wantKern = 0x12345678, 0x87654321
			}
			t.Logf("[Probe 1A CondExec] flushL2=%-5v cond=%d -> CP=0x%08x (want 0x%08x), Kern=0x%08x (want 0x%08x)",
				flushL2, condVal, gotCP, wantCP, gotKern, wantKern)
			if gotCP != wantCP || gotKern != wantKern {
				t.Logf("NOTE: CondExec visibility issue with flushL2=%v cond=%d", flushL2, condVal)
				if flushL2 {
					t.Fatalf("CondExec failed even with flushL2=true!")
				}
			}
		}
	}

	// 5. CondExec vs DispatchIndirect(0,1,1) skip latency over 48 blocks
	indBuf, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatalf("AllocVRAM indBuf: %v", err)
	}
	defer indBuf.Free()
	var condSkipUS, indSkipUS float64
	var dummyArgs [16]byte
	for range 5 {
		rec.Reset()
		aZero := writeArgs{Dst: condVRAM.Addr, Val: 0}
		_ = rec.DispatchDirectArgs(kWrite, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&aZero), 16)
		rec.WriteData32(indBuf.Addr, 0)
		rec.WriteData32(indBuf.Addr+4, 1)
		rec.WriteData32(indBuf.Addr+8, 1)
		rec.BarrierCompute(true)
		ctx.RecordWriteTimestamp(rec, tsPool, 4)
		for range 48 {
			pIdx := rec.CondExecBegin(condVRAM.Addr)
			_ = rec.DispatchDirectArgs(kNoop, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&dummyArgs[0]), 16)
			rec.CondExecEnd(pIdx)
		}
		ctx.RecordWriteTimestamp(rec, tsPool, 5)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait 48x CondExec skip: %v", err)
		}
		ts := tsPool.Read(4, 2)
		condSkipUS = PM4TicksToUS(ts[1] - ts[0])

		rec.Reset()
		ctx.RecordWriteTimestamp(rec, tsPool, 6)
		for range 48 {
			_ = rec.DispatchIndirectArgs(kNoop, D3(32, 1, 1), indBuf.Addr, unsafe.Pointer(&dummyArgs[0]), 16)
			rec.CSPartialFlush()
		}
		ctx.RecordWriteTimestamp(rec, tsPool, 7)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait 48x Indirect 0-WG skip: %v", err)
		}
		ts = tsPool.Read(6, 2)
		indSkipUS = PM4TicksToUS(ts[1] - ts[0])
	}
	t.Logf("[Probe 1A Skip Latency] 48x CondExec skip: %.2f us (%.3f us/blk) | 48x DispatchIndirect(0,1,1)+CSFlush: %.2f us (%.3f us/blk)",
		condSkipUS, condSkipUS/48.0, indSkipUS, indSkipUS/48.0)
}

func buildSelfDispatchCtrlKernel(t *testing.T, ctx *Context) *Kernel {
	t.Helper()
	// Single-wave (localX=32) GPU controller kernel that writes AMD_AQL_FORMAT_PM4IB packets
	// directly to a worker HSA queue ring and rings hardware_doorbell_ptr.
	//
	// kernarg[0..7] = uint64 ctrlBufAddr:
	//   [0]  uint64 ringBase
	//   [8]  uint32 ringMask
	//   [12] uint32 targetIters
	//   [16] uint64 writeIdxAddr
	//   [24] uint64 doorbellPtr
	//   [32] uint64 targetIBAddr
	//   [40] uint32 targetIBDwords
	//   [44] uint32 pad0
	//   [48] uint64 doneCounterAddr
	//   [56] uint64 stopFlagAddr
	//   [64] uint64 startIdx
	//   [72] uint32 itersCompleted
	//   [76] uint32 aborted
	a := rdna4.NewAsm()
	// Only lane 0 acts; keep wave exec clean by running lane-0-only stores via vcc/exec or uniform SGPRs.
	// All SGPR loads are uniform across all 32 lanes; let's mask EXEC=1 so only lane 0 issues global stores/loads!
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLoadB64(2, 0, 0) // s[2:3] = ctrlBufAddr
	a.SWaitKMCnt(0)

	a.SLoadB64(4, 2, 0)   // s[4:5] = ringBase
	a.SLoadB32(6, 2, 8)   // s6 = ringMask
	a.SLoadB32(7, 2, 12)  // s7 = targetIters
	a.SLoadB64(8, 2, 16)  // s[8:9] = writeIdxAddr
	a.SLoadB64(10, 2, 24) // s[10:11] = doorbellPtr
	a.SLoadB64(12, 2, 32) // s[12:13] = targetIBAddr
	a.SLoadB32(14, 2, 40) // s14 = targetIBDwords
	a.SLoadB64(16, 2, 48) // s[16:17] = doneCounterAddr
	a.SLoadB64(18, 2, 56) // s[18:19] = stopFlagAddr
	a.SLoadB64(20, 2, 64) // s[20:21] = current idx (64-bit)
	a.SWaitKMCnt(0)

	// Precompute constant packet fields into VGPRs:
	// v0 = 0 (offset)
	// v1 = 0xC0023F00 (dw[1])
	// v2 = targetIBAddr lo & ~3 (dw[2])
	// v3 = targetIBAddr hi (dw[3])
	// v4 = (targetIBDwords & 0xFFFFF) | 0x10800000 (dw[4])
	// v5 = 10 (dw[5])
	// v6 = 0 (dw[6..15])
	// v7 = 0x00011500 (dw[0]: VENDOR_SPECIFIC | barrier | acq=SYS | rel=SYS | PM4IB<<16)
	a.VMovB32(0, rdna4.SImm(0))
	a.VMovB32Lit(1, 0xC0023F00)
	a.SAndB32Lit(22, 12, 0xFFFFFFFC)
	a.VMovB32(2, 22)
	a.VMovB32(3, 13)
	a.SAndB32Lit(23, 14, 0x000FFFFF)
	a.SMovB32Lit(32, 0x10800000)
	a.SOrB32(23, 23, 32)
	a.VMovB32(4, 23)
	a.VMovB32(5, rdna4.SImm(10))
	a.VMovB32(6, rdna4.SImm(0))
	a.VMovB32Lit(7, 0x00011500)

	// s24 = iter = 0
	a.SMovB32(24, rdna4.SImm(0))
	// s25 = aborted = 0
	a.SMovB32(25, rdna4.SImm(0))

	a.Label("loop_start")
	// Check iter >= targetIters
	a.SCmpGeU32(24, 7)
	a.SCBranchSCC1("loop_done")

	// Check *stopFlagAddr != 0
	a.GlobalLoadB32Ex(10, 0, 18, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VCmpNeU32(rdna4.SImm(0), 10)
	a.SCBranchVccNZ("loop_abort")

	// Compute packet slot VA = ringBase + ((idx & ringMask) << 6)
	a.SAndB32(26, 20, 6)              // s26 = slotIdx
	a.SLshlB32(26, 26, rdna4.SImm(6)) // s26 = byteOffset
	a.SAddCoU32(28, 4, 26)
	a.SAddCoCiU32(29, 5, rdna4.SImm(0))

	// Write packet payload dw[1..15] first
	a.GlobalStoreB32Ex(0, 1, 28, 4, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(0, 2, 28, 8, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(0, 3, 28, 12, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(0, 4, 28, 16, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(0, 5, 28, 20, rdna4.THStoreNT, rdna4.ScopeSYS)
	for off := int32(24); off <= 60; off += 4 {
		a.GlobalStoreB32Ex(0, 6, 28, off, rdna4.THStoreNT, rdna4.ScopeSYS)
	}
	a.SWaitStoreCnt(0)

	// Publish packet header dw[0]
	a.GlobalStoreB32Ex(0, 7, 28, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)

	// Advance queue write_dispatch_id = idx + 1 and ring doorbell with idx
	a.SAddCoU32(30, 20, rdna4.SImm(1))
	a.SAddCoCiU32(31, 21, rdna4.SImm(0))
	a.VMovB32(8, 30)
	a.VMovB32(9, 31)
	a.GlobalStoreB64Ex(0, 8, 8, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)

	a.VMovB32(8, 20)
	a.VMovB32(9, 21)
	a.GlobalStoreB64Ex(0, 8, 10, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)

	// Advance local idx = idx + 1, wantDone = iter + 1
	a.SMovB32(20, 30)
	a.SMovB32(21, 31)
	a.SAddCoU32(24, 24, rdna4.SImm(1))

	// Poll *doneCounterAddr >= wantDone (also checking stopFlagAddr)
	a.Label("poll_done")
	a.GlobalLoadB32Ex(10, 0, 16, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.GlobalLoadB32Ex(11, 0, 18, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VCmpLeU32(24, 10) // s24 <= v10 <=> v10 >= s24
	a.SCBranchVccNZ("loop_start")
	a.VCmpNeU32(rdna4.SImm(0), 11)
	a.SCBranchVccNZ("loop_abort")
	a.SSleep(2)
	a.SBranch("poll_done")

	a.Label("loop_abort")
	a.SMovB32(25, rdna4.SImm(1))
	a.Label("loop_done")
	a.VMovB32(10, 24)
	a.VMovB32(11, 25)
	a.GlobalStoreB32Ex(0, 10, 2, 72, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(0, 11, 2, 76, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("buildSelfDispatchCtrlKernel finalize: %v", err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_self_dispatch_ctrl",
		VGPRCount:   16,
		SGPRCount:   40,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("buildSelfDispatchCtrlKernel LoadSpec: %v", err)
	}
	return k
}

func buildIdlePollKernel(t *testing.T, ctx *Context, sleepTicks uint16) *Kernel {
	t.Helper()
	// Spins on *stopFlagAddr != 0 on 1 CU for BW interference measurement.
	a := rdna4.NewAsm()
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLoadB64(2, 0, 0)
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.Label("spin")
	a.GlobalLoadB32Ex(1, 0, 2, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VCmpEqU32(rdna4.SImm(0), 1)
	if sleepTicks > 0 {
		a.SSleep(sleepTicks)
	}
	a.SCBranchVccNZ("spin")
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("buildIdlePollKernel finalize: %v", err)
	}
	k, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_idle_poll",
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("buildIdlePollKernel LoadSpec: %v", err)
	}
	return k
}

// Probe 1B: Verify live AQL queue ring layout and test GPU-side self-dispatch + 1-CU occupancy impact.
func TestProbeGPUCtrl_SelfDispatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	qCtrl, err := ctx.CreateQueue(128, true)
	if err != nil {
		t.Fatalf("CreateQueue qCtrl: %v", err)
	}
	defer qCtrl.Destroy()

	qWork, err := ctx.CreateQueue(128, true)
	if err != nil {
		t.Fatalf("CreateQueue qWork: %v", err)
	}
	defer qWork.Destroy()

	riCtrl, err := qCtrl.RingInfo()
	if err != nil {
		t.Fatalf("qCtrl.RingInfo: %v", err)
	}
	riWork, err := qWork.RingInfo()
	if err != nil {
		t.Fatalf("qWork.RingInfo: %v", err)
	}
	t.Logf("qCtrl: base=0x%x size=%d writeIdx=0x%x readIdx=0x%x dbSig=0x%x dbKind=%d dbPtr=0x%x",
		riCtrl.BaseAddress, riCtrl.Size, riCtrl.WriteDispatchIDAddr, riCtrl.ReadDispatchIDAddr,
		riCtrl.DoorbellSignal, riCtrl.DoorbellKind, riCtrl.DoorbellPtr)
	t.Logf("qWork: base=0x%x size=%d writeIdx=0x%x readIdx=0x%x dbSig=0x%x dbKind=%d dbPtr=0x%x",
		riWork.BaseAddress, riWork.Size, riWork.WriteDispatchIDAddr, riWork.ReadDispatchIDAddr,
		riWork.DoorbellSignal, riWork.DoorbellKind, riWork.DoorbellPtr)

	// Verify live write_dispatch_id / read_dispatch_id offsets using a normal CPU noop dispatch on qWork.
	kNoop := buildNoopKernel(t, ctx)
	defer kNoop.Destroy()
	kInc := buildIncU32Kernel(t, ctx)
	defer kInc.Destroy()
	kCtrl := buildSelfDispatchCtrlKernel(t, ctx)
	defer kCtrl.Destroy()
	kPoll := buildIdlePollKernel(t, ctx, 0)
	defer kPoll.Destroy()
	kPollSleep := buildIdlePollKernel(t, ctx, 8)
	defer kPollSleep.Destroy()

	wPtr := (*uint64)(unsafe.Add(qWork.ptr, 56))
	rPtr := (*uint64)(unsafe.Add(qWork.ptr, 128))
	w0 := atomic.LoadUint64(wPtr)
	r0 := atomic.LoadUint64(rPtr)
	if _, err := qWork.DispatchAQLSync(kNoop, D3(32, 1, 1), D3(uint32(32), uint32(1), uint32(1)), nil, AQLDispatchOpts{Acq: FenceSystem, Rel: FenceSystem}); err != nil {
		t.Fatalf("qWork warmup DispatchAQLSync: %v", err)
	}
	w1 := atomic.LoadUint64(wPtr)
	r1 := atomic.LoadUint64(rPtr)
	t.Logf("qWork index verify: write %d -> %d | read %d -> %d", w0, w1, r0, r1)
	if w1 != w0+1 || r1 != r0+1 {
		t.Fatalf("QueueRingInfo offset mismatch: write %d->%d read %d->%d", w0, w1, r0, r1)
	}

	ctrlBuf, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine ctrlBuf: %v", err)
	}
	defer ctrlBuf.Free()
	ctrlBytes := ctrlBuf.Bytes()
	for i := range ctrlBytes {
		ctrlBytes[i] = 0
	}
	doneAddr := ctrlBuf.Addr + 128
	stopAddr := ctrlBuf.Addr + 192
	donePtr := (*uint32)(unsafe.Add(ctrlBuf.Ptr, 128))
	stopPtr := (*uint32)(unsafe.Add(ctrlBuf.Ptr, 192))

	// Pre-record worker PM4 IB that runs kInc(doneAddr)
	workRec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatalf("NewPM4Recorder workRec: %v", err)
	}
	defer workRec.Free()
	var incArgs struct {
		Addr uint64
		Pad  uint64
	}
	incArgs.Addr = doneAddr
	if err := workRec.DispatchDirectArgs(kInc, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&incArgs), 16); err != nil {
		t.Fatalf("workRec DispatchDirectArgs: %v", err)
	}
	workRec.BarrierCompute(true)
	if err := workRec.Upload(); err != nil {
		t.Fatalf("workRec Upload: %v", err)
	}

	// Verify worker IB runs cleanly from CPU first
	*donePtr = 0
	if _, err := workRec.SubmitAndWait(qWork); err != nil {
		t.Fatalf("workRec CPU test: %v", err)
	}
	if v := atomic.LoadUint32(donePtr); v != 1 {
		t.Fatalf("workRec CPU test mismatch: got %d want 1", v)
	}

	// Now reset done=0 and launch GPU controller on qCtrl to self-dispatch targetIters=100 times on qWork
	const targetIters = 100
	*donePtr = 0
	*stopPtr = 0
	startIdx := atomic.LoadUint64(wPtr)

	type ctrlLayout struct {
		RingBase        uint64
		RingMask        uint32
		TargetIters     uint32
		WriteIdxAddr    uint64
		DoorbellPtr     uint64
		TargetIBAddr    uint64
		TargetIBDwords  uint32
		Pad0            uint32
		DoneCounterAddr uint64
		StopFlagAddr    uint64
		StartIdx        uint64
		ItersCompleted  uint32
		Aborted         uint32
	}
	cl := (*ctrlLayout)(ctrlBuf.Ptr)
	*cl = ctrlLayout{
		RingBase:        riWork.BaseAddress,
		RingMask:        riWork.Size - 1,
		TargetIters:     targetIters,
		WriteIdxAddr:    riWork.WriteDispatchIDAddr,
		DoorbellPtr:     riWork.DoorbellPtr,
		TargetIBAddr:    workRec.IBAddr(),
		TargetIBDwords:  uint32(workRec.Dwords()),
		DoneCounterAddr: doneAddr,
		StopFlagAddr:    stopAddr,
		StartIdx:        startIdx,
	}

	kernarg, err := ctx.AllocKernarg(64)
	if err != nil {
		t.Fatalf("AllocKernarg: %v", err)
	}
	defer kernarg.Free()
	kernarg.U64Slice()[0] = ctrlBuf.Addr

	// Watchdog goroutine prevents GPU hang even if doorbell write does not wake MEC
	doneCh := make(chan struct{})
	go func() {
		select {
		case <-time.After(2 * time.Second):
			atomic.StoreUint32(stopPtr, 1)
		case <-doneCh:
		}
	}()

	ctrlSig, err := ctx.CreateSignal(1)
	if err != nil {
		t.Fatalf("CreateSignal ctrlSig: %v", err)
	}
	defer ctrlSig.Destroy()

	t0 := time.Now()
	if err := qCtrl.DispatchAQLAsync(kCtrl, D3(32, 1, 1), D3(uint32(32), uint32(1), uint32(1)), kernarg.Ptr, AQLDispatchOpts{Barrier: true, Acq: FenceSystem, Rel: FenceSystem, CompSig: ctrlSig}); err != nil {
		close(doneCh)
		t.Fatalf("DispatchAQLAsync kCtrl: %v", err)
	}
	waitErr := ctrlSig.WaitZero(ctx.TimeoutTicks(5), true)
	elapsed := time.Since(t0)
	close(doneCh)

	if waitErr != nil {
		t.Fatalf("GPU controller failed/timed out: %v (done=%d aborted=%d iters=%d)",
			waitErr, atomic.LoadUint32(donePtr), atomic.LoadUint32(&cl.Aborted), atomic.LoadUint32(&cl.ItersCompleted))
	}
	gotDone := atomic.LoadUint32(donePtr)
	gotIters := atomic.LoadUint32(&cl.ItersCompleted)
	gotAbort := atomic.LoadUint32(&cl.Aborted)
	gotReadIdx := atomic.LoadUint64(rPtr)
	gotWriteIdx := atomic.LoadUint64(wPtr)
	t.Logf("[Probe 1B SelfDispatch] elapsed=%v iters=%d/%d done=%d aborted=%d qWork(w=%d r=%d) avg=%.2f us/roundtrip",
		elapsed, gotIters, targetIters, gotDone, gotAbort, gotWriteIdx, gotReadIdx,
		float64(elapsed.Microseconds())/float64(max(gotDone, 1)))
	if gotDone != targetIters || gotAbort != 0 {
		t.Logf("NOTE: GPU-side AQL doorbell self-dispatch did NOT complete all iterations cleanly (likely doorbell MMIO restriction or memory ordering).")
	} else {
		tm, _ := ctrlSig.DispatchTime()
		t.Logf("PASS: GPU-side AQL doorbell self-dispatch succeeded! GPU timer=%.2f us (%.2f us/roundtrip)",
			tm.ElapsedUS, tm.ElapsedUS/float64(targetIters))
	}

	// Cleanly test 1-CU idle-polling controller interference on a 64 MiB GDDR6 read bandwidth kernel
	const bwBytes = 64 * 1024 * 1024
	bwBuf, err := ctx.AllocVRAM(bwBytes)
	if err != nil {
		t.Fatalf("AllocVRAM bwBuf: %v", err)
	}
	defer bwBuf.Free()
	sinkBuf, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatalf("AllocVRAM sinkBuf: %v", err)
	}
	defer sinkBuf.Free()

	// 64 MiB GDDR6 read BW kernel: 256 threads/WG, 8x16B/thread = 32 KiB/WG -> 2048 WGs = 64 MiB
	bwAsm := rdna4.NewAsm()
	bwAsm.SLoadB64(2, 0, 0) // src
	bwAsm.SLoadB64(4, 0, 8) // sink
	bwAsm.SWaitKMCnt(0)
	bwAsm.SLshlB32(6, rdna4.RegTTmp9, rdna4.SImm(15)) // wgid * 32768 B
	bwAsm.SAddCoU32(2, 2, 6)
	bwAsm.SAddCoCiU32(3, 3, rdna4.SImm(0))
	bwAsm.VLshlrevB32(0, rdna4.SImm(4), rdna4.VReg(0)) // tid * 16 (0..4080)
	for i := range 8 {
		bwAsm.GlobalLoadB128(uint32(4+i*4), 0, 2, int32(i*4096))
	}
	bwAsm.SWaitLoadCnt(0)
	bwAsm.VMovB32(1, rdna4.SImm(0))
	for i := range 8 {
		bwAsm.VAddNcU32(1, rdna4.VReg(1), uint32(4+i*4))
	}
	bwAsm.VMovB32Lit(2, 0xDEADBEEF)
	bwAsm.VCmpEqU32(rdna4.VReg(2), 1)
	bwAsm.SCBranchVccZ("skip_st")
	bwAsm.VMovB32(2, rdna4.SImm(0))
	bwAsm.GlobalStoreB32(2, 1, 4, 0)
	bwAsm.Label("skip_st")
	bwAsm.SEndPgm()
	bwCode, err := bwAsm.Finalize()
	if err != nil {
		t.Fatalf("bwAsm Finalize: %v", err)
	}
	kBW, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_bw64m",
		VGPRCount:   40,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   256,
		Code:        bwCode,
	})
	if err != nil {
		t.Fatalf("LoadSpec probe_bw64m: %v", err)
	}
	defer kBW.Destroy()

	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()

	bwArgs := [2]uint64{bwBuf.Addr, sinkBuf.Addr}
	bwRec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatalf("NewPM4Recorder bwRec: %v", err)
	}
	defer bwRec.Free()
	ctx.RecordWriteTimestamp(bwRec, tsPool, 0)
	if err := bwRec.DispatchDirectArgs(kBW, D3(256, 1, 1), D3(bwBytes/32768, 1, 1), unsafe.Pointer(&bwArgs[0]), 16); err != nil {
		t.Fatal(err)
	}
	ctx.RecordWriteTimestamp(bwRec, tsPool, 1)
	if err := bwRec.Upload(); err != nil {
		t.Fatalf("bwRec Upload: %v", err)
	}

	measureBW := func(label string) float64 {
		// Warmup
		_, _ = bwRec.SubmitAndWait(qWork)
		bestUS := 1e9
		for range 15 {
			if _, err := bwRec.SubmitAndWait(qWork); err != nil {
				t.Fatalf("%s bwRec: %v", label, err)
			}
			ts := tsPool.Read(0, 2)
			us := PM4TicksToUS(ts[1] - ts[0])
			if us > 0 && us < bestUS {
				bestUS = us
			}
		}
		gbps := float64(bwBytes) / (bestUS * 1e3)
		t.Logf("[Probe 1B BW] %-28s: %.2f us -> %.1f GB/s", label, bestUS, gbps)
		return gbps
	}

	gbFree := measureBW("64 CUs free")

	runPollBW := func(label string, kp *Kernel) float64 {
		*stopPtr = 0
		kernarg.U64Slice()[0] = stopAddr
		pollSig, err := ctx.CreateSignal(1)
		if err != nil {
			t.Fatalf("CreateSignal pollSig: %v", err)
		}
		defer pollSig.Destroy()
		if err := qCtrl.DispatchAQLAsync(kp, D3(32, 1, 1), D3(uint32(32), uint32(1), uint32(1)), kernarg.Ptr, AQLDispatchOpts{Barrier: true, Acq: FenceSystem, Rel: FenceSystem, CompSig: pollSig}); err != nil {
			t.Fatalf("DispatchAQLAsync %s: %v", label, err)
		}
		time.Sleep(500 * time.Microsecond)
		gb := measureBW(label)
		atomic.StoreUint32(stopPtr, 1)
		if err := pollSig.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
			t.Fatalf("%s exit timeout: %v", label, err)
		}
		t.Logf("[Probe 1B BW] %s delta: %.2f%%", label, (gb/gbFree-1.0)*100.0)
		return gb
	}
	runPollBW("63 CUs + 1 CU tight SYS", kPoll)
	runPollBW("63 CUs + 1 CU sleep(8) SYS", kPollSleep)
}
