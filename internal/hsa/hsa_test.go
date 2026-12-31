package hsa

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

func buildTestKernels() []byte {
	// 1. store_magic: kernarg = { uint64 dst, uint32 magic, uint32 pad }
	a1 := rdna4.NewAsm()
	a1.SLoadB64(2, 0, 0)
	a1.SLoadB32(4, 0, 8)
	a1.SWaitKMCnt(0)
	a1.VCmpEqU32(rdna4.SImm(0), 0)
	a1.SAndSaveExecB32(8, rdna4.RegVccLo)
	a1.SCBranchExecZ("done")
	a1.VMovB32(2, rdna4.SImm(0))
	a1.VMovB32(1, 4)
	a1.GlobalStoreB32Ex(2, 1, 2, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a1.SWaitStoreCnt(0)
	a1.Label("done")
	a1.SEndPgm()
	c1, _ := a1.Finalize()

	// 2. atomic_count: kernarg = { uint64 counterPtr } (1 atomic add per Wave32)
	a2 := rdna4.NewAsm()
	a2.SLoadB64(2, 0, 0)
	a2.SWaitKMCnt(0)
	a2.VAndB32(5, rdna4.SImm(31), 0)
	a2.VCmpEqU32(rdna4.SImm(0), 5)
	a2.SAndSaveExecB32(8, rdna4.RegVccLo)
	a2.SCBranchExecZ("done")
	a2.VMovB32(2, rdna4.SImm(0))
	a2.VMovB32(1, rdna4.SImm(1))
	a2.GlobalAtomicAddU32(3, 2, 1, 2, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeDEV})
	a2.SWaitLoadCnt(0)
	a2.Label("done")
	a2.SEndPgm()
	c2, _ := a2.Finalize()

	// 3. wave32_reduce: kernarg = { uint64 inF32Ptr, uint64 outF32Ptr }
	// Loads 32 floats (1 per lane), computes Wave32 sum -> out[0] and Wave32 max -> out[1].
	a3 := rdna4.NewAsm()
	a3.SLoadB64(2, 0, 0) // s[2:3] = inPtr
	a3.SLoadB64(4, 0, 8) // s[4:5] = outPtr
	a3.SWaitKMCnt(0)
	a3.VLshlrevB32(1, rdna4.SImm(2), 0) // v1 = tid * 4
	a3.GlobalLoadB32(2, 1, 2, 0)        // v2 = in[tid]
	a3.SWaitLoadCnt(0)
	a3.VMovB32(3, rdna4.VReg(2)) // v3 = copy for max
	rdna4.EmitWave32ReduceSumF32(a3, 2, 4)
	rdna4.EmitWave32ReduceMaxF32(a3, 3, 4)
	a3.VCmpEqU32(rdna4.SImm(0), 0)
	a3.SAndSaveExecB32(8, rdna4.RegVccLo)
	a3.SCBranchExecZ("done")
	a3.VMovB32(5, rdna4.SImm(0))
	a3.GlobalStoreB32Ex(5, 2, 4, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a3.GlobalStoreB32Ex(5, 3, 4, 4, rdna4.THDefault, rdna4.ScopeSYS)
	a3.SWaitStoreCnt(0)
	a3.Label("done")
	a3.SEndPgm()
	c3, _ := a3.Finalize()

	// 4. noop: minimal s_endpgm for latency benchmark
	a4 := rdna4.NewAsm()
	a4.SEndPgm()
	c4, _ := a4.Finalize()

	return rdna4.BuildMultiHSACO([]rdna4.KernelSpec{
		{Name: "store_magic", VGPRCount: 16, SGPRCount: 16, KernargSize: 16, MaxWGSize: 256, Code: c1},
		{Name: "atomic_count", VGPRCount: 16, SGPRCount: 16, KernargSize: 16, MaxWGSize: 256, Code: c2},
		{Name: "wave32_reduce", VGPRCount: 16, SGPRCount: 16, KernargSize: 16, MaxWGSize: 32, Code: c3},
		{Name: "noop", VGPRCount: 8, SGPRCount: 16, KernargSize: 16, MaxWGSize: 256, Code: c4},
	})
}

func TestHSARuntimeAndPM4Foundation(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	t.Logf("HSA: %s | GPU=%s CUs=%d Wave=%d VRAM=%.2f GiB Freq=%d Hz SDMA=0x%x DRM=%s",
		ctx.Info.HSASoPath, ctx.Info.GPUName, ctx.Info.CUCount, ctx.Info.WaveSize,
		float64(ctx.Info.VRAMBytes)/(1024*1024*1024), ctx.Info.TimestampFreq,
		ctx.Info.SDMAEngineMask, ctx.Info.DRMCardSysfsDir)

	// 1. Live DRM sysfs VRAM budget query
	budget, err := ctx.QueryVRAMBudget()
	if err != nil {
		t.Fatalf("QueryVRAMBudget: %v", err)
	}
	t.Logf("VRAM Budget: total=%.2f GiB used=%.2f GiB free=%.2f GiB",
		float64(budget.TotalBytes)/(1024*1024*1024),
		float64(budget.UsedBytes)/(1024*1024*1024),
		float64(budget.FreeBytes)/(1024*1024*1024))
	if budget.TotalBytes < 16*1024*1024*1024 {
		t.Fatalf("unexpected VRAM total: %d", budget.TotalBytes)
	}

	// 2. Multi-kernel .hsaco load + symbol resolution
	exec, err := ctx.LoadExecutable(buildTestKernels())
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exec.Destroy()

	kMagic, err := exec.ResolveKernel("store_magic")
	if err != nil {
		t.Fatalf("ResolveKernel store_magic: %v", err)
	}
	kCount, err := exec.ResolveKernel("atomic_count")
	if err != nil {
		t.Fatalf("ResolveKernel atomic_count: %v", err)
	}
	kReduce, err := exec.ResolveKernel("wave32_reduce")
	if err != nil {
		t.Fatalf("ResolveKernel wave32_reduce: %v", err)
	}
	kNoop, err := exec.ResolveKernel("noop")
	if err != nil {
		t.Fatalf("ResolveKernel noop: %v", err)
	}

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	// 3. Wave32 hardware DPP + swizzle + permlanex16 reduction test via AQL
	inBuf, err := ctx.AllocHostFine(256)
	if err != nil {
		t.Fatalf("AllocHostFine inBuf: %v", err)
	}
	defer inBuf.Free()
	outBuf, err := ctx.AllocHostFine(256)
	if err != nil {
		t.Fatalf("AllocHostFine outBuf: %v", err)
	}
	defer outBuf.Free()

	inF := inBuf.F32Slice()[:32]
	var wantSum, wantMax float32
	wantMax = -1e30
	for i := range 32 {
		v := float32(i+1)*0.5 - 4.25
		if i == 19 {
			v = 42.75
		}
		inF[i] = v
		wantSum += v
		if v > wantMax {
			wantMax = v
		}
	}
	kaRed, err := ctx.AllocKernarg(64)
	if err != nil {
		t.Fatalf("AllocKernarg: %v", err)
	}
	defer kaRed.Free()
	kaRed.U64Slice()[0] = inBuf.Addr
	kaRed.U64Slice()[1] = outBuf.Addr

	tmRed, err := q.DispatchAQLSync(kReduce, D3(32, 1, 1), D3(uint32(32), uint32(1), uint32(1)), kaRed.Ptr, AQLDispatchOpts{Acq: FenceSystem, Rel: FenceSystem})
	if err != nil {
		t.Fatalf("DispatchAQLSync wave32_reduce: %v", err)
	}
	gotSum := outBuf.F32Slice()[0]
	gotMax := outBuf.F32Slice()[1]
	t.Logf("Wave32 Reduce: sum=%.6f (want %.6f), max=%.6f (want %.6f), elapsed=%.2f us",
		gotSum, wantSum, gotMax, wantMax, tmRed.ElapsedUS)
	if math.Abs(float64(gotSum-wantSum)) > 1e-4 || gotMax != wantMax {
		t.Fatalf("Wave32 reduce mismatch: got (%f, %f), want (%f, %f)", gotSum, gotMax, wantSum, wantMax)
	}

	// 4. SDMA H2D -> VRAM -> D2H roundtrip
	const copyBytes = 4 * 1024 * 1024
	hSrc, err := ctx.AllocHostFine(copyBytes)
	if err != nil {
		t.Fatalf("AllocHostFine hSrc: %v", err)
	}
	defer hSrc.Free()
	hDst, err := ctx.AllocHostFine(copyBytes)
	if err != nil {
		t.Fatalf("AllocHostFine hDst: %v", err)
	}
	defer hDst.Free()
	dVRAM, err := ctx.AllocVRAM(copyBytes)
	if err != nil {
		t.Fatalf("AllocVRAM: %v", err)
	}
	defer dVRAM.Free()

	srcU32 := hSrc.U32Slice()
	for i := range srcU32 {
		srcU32[i] = uint32(i*2654435761) ^ 0xA5A55A5A
	}
	if err := ctx.SDMACopySync(dVRAM.Ptr, true, hSrc.Ptr, false, copyBytes, ctx.DefaultSDMAEngine()); err != nil {
		t.Fatalf("SDMACopySync H2D: %v", err)
	}
	if err := ctx.SDMACopySync(hDst.Ptr, false, dVRAM.Ptr, true, copyBytes, ctx.DefaultSDMAEngine()); err != nil {
		t.Fatalf("SDMACopySync D2H: %v", err)
	}
	dstU32 := hDst.U32Slice()
	for i := 0; i < len(srcU32); i += 1021 {
		if dstU32[i] != srcU32[i] {
			t.Fatalf("SDMA roundtrip mismatch at %d: got 0x%x want 0x%x", i, dstU32[i], srcU32[i])
		}
	}

	// 4b. LockHostMemory (zero-copy GPU access to caller-owned aligned host pages)
	hostPages := make([]byte, 8192)
	alignedOff := (4096 - (uintptr(unsafe.Pointer(&hostPages[0])) & 4095)) & 4095
	pagePtr := unsafe.Pointer(&hostPages[alignedOff])
	*(*uint32)(pagePtr) = 0
	locked, err := ctx.LockHostMemory(pagePtr, 4096)
	if err != nil {
		t.Fatalf("LockHostMemory: %v", err)
	}
	defer locked.Free()
	kaLock, err := ctx.AllocKernarg(64)
	if err != nil {
		t.Fatalf("AllocKernarg lock: %v", err)
	}
	defer kaLock.Free()
	kaLock.U64Slice()[0] = locked.Addr
	kaLock.U32Slice()[2] = 0x13572468
	if _, err := q.DispatchAQLSync(kMagic, D3(32, 1, 1), D3(uint32(32), uint32(1), uint32(1)), kaLock.Ptr, AQLDispatchOpts{Acq: FenceSystem, Rel: FenceSystem}); err != nil {
		t.Fatalf("DispatchAQLSync LockHostMemory: %v", err)
	}
	if got := *(*uint32)(pagePtr); got != 0x13572468 {
		t.Fatalf("LockHostMemory write mismatch: got 0x%08X, want 0x13572468", got)
	}

	// 5. PM4Recorder: WriteData32 + DispatchDirect + DispatchIndirect + 10 ns WriteTimestamp + 1000x latency
	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	scratch, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine scratch: %v", err)
	}
	defer scratch.Free()
	scU32 := scratch.U32Slice()
	scU64 := scratch.U64Slice()
	for i := range 16 {
		scU32[i] = 0
	}
	// Layout in scratch:
	//   [0]    = CP WRITE_DATA magic (0xCAFEBABE)
	//   [1]    = store_magic output (0xDEADBEEF)
	//   [2]    = atomic_count output (expect 12 from GPU-written DISPATCH_INDIRECT)
	//   [4..6] = indirect args {gridX, gridY, gridZ} initially {1, 1, 1}, patched by GPU to {12, 1, 1}
	//   [8..9]  (U64[4]) = GPU timestamp 0 (before 1000 dispatches)
	//   [10..11](U64[5]) = GPU timestamp 1 (after 1000 dispatches)
	scU32[4], scU32[5], scU32[6] = 1, 1, 1

	type magicArgs struct {
		dst   uint64
		magic uint32
		pad   uint32
	}
	type countArgs struct {
		counter uint64
		pad     uint64
	}

	rec.Reset()
	rec.WriteData32(scratch.Addr+0, 0xCAFEBABE)
	mArg1 := magicArgs{dst: scratch.Addr + 4, magic: 0xDEADBEEF}
	if err := rec.DispatchDirectArgs(kMagic, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&mArg1), 16); err != nil {
		t.Fatalf("DispatchDirectArgs magic: %v", err)
	}
	// Patch indirect args gridX = 12 on the GPU
	mArgPatch := magicArgs{dst: scratch.Addr + 16, magic: 12}
	if err := rec.DispatchDirectArgs(kMagic, D3(32, 1, 1), D3(1, 1, 1), unsafe.Pointer(&mArgPatch), 16); err != nil {
		t.Fatalf("DispatchDirectArgs patch: %v", err)
	}
	rec.BarrierCompute(true)
	cArg := countArgs{counter: scratch.Addr + 8}
	if err := rec.DispatchIndirectArgs(kCount, D3(32, 1, 1), scratch.Addr+16, unsafe.Pointer(&cArg), 16); err != nil {
		t.Fatalf("DispatchIndirectArgs: %v", err)
	}
	rec.BarrierCompute(true)

	// Measure 1,000 back-to-back noop dispatches with L1/K/V barrier via in-IB 10 ns GPU timestamps!
	rec.WriteTimestamp(scratch.Addr + 32) // U64[4]
	dummyArg := countArgs{}
	_, dummyVA, err := rec.Arena.Write(unsafe.Pointer(&dummyArg), 16)
	if err != nil {
		t.Fatalf("Arena.Write: %v", err)
	}
	const nNoop = 1000
	for range nNoop {
		rec.DispatchDirect(kNoop, D3(32, 1, 1), D3(1, 1, 1), dummyVA)
		rec.BarrierCompute(false)
	}
	rec.WriteTimestamp(scratch.Addr + 40) // U64[5]

	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("PM4Recorder SubmitAndWait: %v", err)
	}

	ts0, ts1 := scU64[4], scU64[5]
	noopUS := PM4TicksToUS(ts1 - ts0)
	t.Logf("PM4Recorder: writeData=0x%08X direct=0x%08X indirectWaves=%d (want 12) | in-IB 10ns TS: delta=%d ticks = %.2f us (%.4f us/disp for %d disps, IB=%d dw)",
		scU32[0], scU32[1], scU32[2], ts1-ts0, noopUS, noopUS/nNoop, nNoop, rec.Dwords())

	if scU32[0] != 0xCAFEBABE {
		t.Fatalf("PM4 WriteData32 mismatch: got 0x%08X", scU32[0])
	}
	if scU32[1] != 0xDEADBEEF {
		t.Fatalf("PM4 DispatchDirect mismatch: got 0x%08X", scU32[1])
	}
	if scU32[2] != 12 {
		t.Fatalf("PM4 DispatchIndirect mismatch: got %d waves, want 12", scU32[2])
	}
	if ts0 == 0 || ts1 <= ts0 {
		t.Fatalf("PM4 WriteTimestamp failed: ts0=%d ts1=%d", ts0, ts1)
	}
}

func TestQueuePriorityAndCUMask(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(128, false)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	if err := q.SetPriority(QueuePriorityLow); err != nil {
		t.Fatalf("SetPriority(LOW): %v", err)
	}
	if err := q.SetPriority(QueuePriorityNormal); err != nil {
		t.Fatalf("SetPriority(NORMAL): %v", err)
	}
	// Pin to last 16 CUs of a 64-CU GPU (mask words = [0, 0xFFFF0000]).
	if err := q.SetCUMask([]uint32{0x00000000, 0xFFFF0000}); err != nil {
		t.Fatalf("SetCUMask(16): %v", err)
	}
	// Clear mask back to all CUs.
	if err := q.SetCUMask(nil); err != nil {
		t.Fatalf("SetCUMask(clear): %v", err)
	}
	t.Logf("Queue priority (LOW/NORMAL) & CU mask (16 CUs / clear) OK on %s (%d CUs)", ctx.Info.GPUName, ctx.Info.CUCount)
}

func TestRepeatedContextInitClose(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	const iters = 10
	var baseName string
	var baseVRAM uint64
	host := make([]byte, 4096)

	for i := range iters {
		ctx, err := NewContext()
		if err != nil {
			if i == 0 {
				t.Skipf("HSA unavailable: %v", err)
			}
			t.Fatalf("iter %d: NewContext: %v", i, err)
		}
		if i == 0 {
			baseName = ctx.Info.GPUName
			baseVRAM = ctx.Info.VRAMBytes
		} else if ctx.Info.GPUName != baseName || ctx.Info.VRAMBytes != baseVRAM {
			ctx.Close()
			t.Fatalf("iter %d: GPU info mismatch: got (%q, %d), want (%q, %d)",
				i, ctx.Info.GPUName, ctx.Info.VRAMBytes, baseName, baseVRAM)
		}

		vram, err := ctx.AllocVRAM(4096)
		if err != nil {
			ctx.Close()
			t.Fatalf("iter %d: AllocVRAM: %v", i, err)
		}
		fine, err := ctx.AllocHostFine(4096)
		if err != nil {
			vram.Free()
			ctx.Close()
			t.Fatalf("iter %d: AllocHostFine: %v", i, err)
		}
		locked, err := ctx.LockHostMemory(unsafe.Pointer(&host[0]), uint64(len(host)))
		if err != nil {
			fine.Free()
			vram.Free()
			ctx.Close()
			t.Fatalf("iter %d: LockHostMemory: %v", i, err)
		}
		rec, err := ctx.NewPM4Recorder(4096, 4096)
		if err != nil {
			locked.Free()
			fine.Free()
			vram.Free()
			ctx.Close()
			t.Fatalf("iter %d: NewPM4Recorder: %v", i, err)
		}

		want := uint32(0x12345678 + i)
		fine.U32Slice()[0] = 0
		rec.Reset()
		rec.WriteData32(fine.Addr, want)
		if err := ctx.SubmitAndWait(0, rec); err != nil {
			rec.Free()
			locked.Free()
			fine.Free()
			vram.Free()
			ctx.Close()
			t.Fatalf("iter %d: SubmitAndWait: %v", i, err)
		}
		got := fine.U32Slice()[0]
		rec.Free()
		locked.Free()
		fine.Free()
		vram.Free()
		ctx.Close()

		if got != want {
			t.Fatalf("iter %d: WriteData32 mismatch: got 0x%08X, want 0x%08X", i, got, want)
		}
	}
	t.Logf("Repeated NewContext/Close %d/%d OK on %s (VRAM=%d MiB)", iters, iters, baseName, baseVRAM>>20)
}
