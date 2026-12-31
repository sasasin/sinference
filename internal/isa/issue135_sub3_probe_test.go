package isa

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func buildDeallocProbeKernelReal(vgprs uint32, useDealloc bool, iters uint32) rdna4.KernelSpec {
	// High-VGPR short-compute + multi-B128 GDDR6 store kernel simulating wave turnover
	// when tail stores are in flight (the exact scenario MSG_DEALLOC_VGPRS targets).
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.VAndB32(1, rdna4.SImm(31), 0)
	a.VMovB32(2, 2)
	a.VLshlrevB32(2, rdna4.SImm(5), 2)
	a.VAddNcU32(1, rdna4.VReg(2), 1)   // gid = wg*32 + lane
	a.VLshlrevB32(1, rdna4.SImm(6), 1) // byteOff = gid * 64 (disjoint 4x B128 per lane!)

	// Load 1x B128
	a.GlobalLoadB128(4, 1, 4, 0)
	a.SWaitLoadCnt(0)

	// Light ALU work filling register dependency
	for range iters {
		a.VFmaF32(4, rdna4.VReg(4), rdna4.VReg(5), rdna4.VReg(6))
		a.VFmaF32(7, rdna4.VReg(7), rdna4.VReg(4), rdna4.VReg(5))
	}

	// Emit 4 back-to-back disjoint GDDR6 stores per lane (creates real tail latency without races)
	a.GlobalStoreB128(1, 4, 6, 0)
	a.GlobalStoreB128(1, 4, 6, 16)
	a.GlobalStoreB128(1, 4, 6, 32)
	a.GlobalStoreB128(1, 4, 6, 48)

	if useDealloc {
		rdna4.EmitDeallocVGPRsEpilogue(a, false)
	} else {
		a.SWaitStoreCnt(0)
		a.SEndPgm()
	}

	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_dealloc_%d_%v_%d", vgprs, useDealloc, iters),
		VGPRCount:   vgprs,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildDelayAluTransProbeKernel(useDelay bool, chainLen uint32) rdna4.KernelSpec {
	// Tight dependent TRANS32 (exp2/rcp) + VALU chain simulating Softmax / SiLU epilogue.
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(2), 1)
	a.GlobalLoadB32(2, 1, 4, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32Lit(8, 0x3F000000) // 0.5f
	a.SMovB32Lit(9, 0xBFB8AA3B) // -log2(e)
	a.VMovB32(3, rdna4.SFltPos1)

	for range chainLen {
		a.VMulF32(4, 9, 2)
		if useDelay {
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		}
		a.VExpF32(4, rdna4.VReg(4))
		if useDelay {
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		}
		a.VAddF32(4, rdna4.SFltPos1, 4)
		if useDelay {
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		}
		a.VRcpF32(4, rdna4.VReg(4))
		if useDelay {
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		}
		a.VMulF32(2, rdna4.VReg(2), 4)
		a.VMulF32(2, 8, 2)
		a.VAddF32(2, rdna4.VReg(2), 3)
	}
	a.GlobalStoreB32(1, 2, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_delay_trans_%v_%d", useDelay, chainLen),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildDelayAluValuProbeKernel(useDelay bool, chainLen uint32) rdna4.KernelSpec {
	// Tight dependent VALU chain (100% read-after-write distance 1).
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(2), 1)
	a.GlobalLoadB32(2, 1, 4, 0)
	a.SWaitLoadCnt(0)
	a.VMovB32(3, rdna4.SFltPos1)
	a.VMovB32Lit(4, 0x3F000000)
	for range chainLen {
		if useDelay {
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipNext, rdna4.DelayVALUDep1))
		}
		a.VFmaF32(2, rdna4.VReg(2), rdna4.VReg(4), rdna4.VReg(3))
		a.VFmaF32(2, rdna4.VReg(2), rdna4.VReg(3), rdna4.VReg(4))
		a.VFmaF32(2, rdna4.VReg(2), rdna4.VReg(4), rdna4.VReg(3))
		a.VFmaF32(2, rdna4.VReg(2), rdna4.VReg(3), rdna4.VReg(4))
	}
	a.GlobalStoreB32(1, 2, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_delay_valu_%v_%d", useDelay, chainLen),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildFusedWaitProbeKernel(fused bool, iters uint32) rdna4.KernelSpec {
	// Loops issuing GlobalLoadB32 + DSLoadB32 and waiting on both.
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(2, rdna4.SImm(2), 0) // local byte off
	a.VLshlrevB32(1, rdna4.SImm(2), 1) // global byte off
	a.GlobalLoadB32(3, 1, 4, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB32(2, 3, 0)
	a.SWaitDSCnt(0)
	a.VMovB32(5, rdna4.SImm(0))

	a.SMovB32(8, rdna4.SImm(0))
	a.Label("loop")
	a.GlobalLoadB32(3, 1, 4, 0)
	a.DSLoadB32(4, 2, 0)
	if fused {
		a.SWaitLoadCntDSCnt(0, 0)
	} else {
		a.SWaitLoadCnt(0)
		a.SWaitDSCnt(0)
	}
	a.VAddF32(5, rdna4.VReg(5), 3)
	a.VAddF32(5, rdna4.VReg(5), 4)
	a.SAddCoU32(8, 8, rdna4.SImm(1))
	a.SCmpLtU32(8, rdna4.SImm(iters))
	a.SCBranchSCC1("loop")

	a.GlobalStoreB32(1, 5, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_fused_wait_%v_%d", fused, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		LDSBytes:    128,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func runSub3AB(t *testing.T, ctx *hsa.Context, q *hsa.Queue, rec *hsa.PM4Recorder, tsPool *hsa.TimestampPool,
	kBase, kOpt *hsa.Kernel, args unsafe.Pointer, argsSize uint64, gx uint32, rounds int) (float64, float64) {
	t.Helper()
	var baseVals, optVals []float64
	for r := 0; r <= rounds; r++ {
		order := [2]bool{false, true}
		if r%2 == 1 {
			order = [2]bool{true, false}
		}
		for _, isOpt := range order {
			k := kBase
			if isOpt {
				k = kOpt
			}
			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			_ = ctx.RecordDispatch(rec, k, args, argsSize, hsa.D3(gx, 1, 1))
			rec.CSPartialFlush()
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("SubmitAndWait %s: %v", k.Name, err)
			}
			if r == 0 {
				continue
			}
			ts := tsPool.Read(0, 2)
			us := hsa.PM4TicksToUS(ts[1] - ts[0])
			if isOpt {
				optVals = append(optVals, us)
			} else {
				baseVals = append(baseVals, us)
			}
		}
	}
	_, bMed := medianFloat64(baseVals)
	_, oMed := medianFloat64(optVals)
	return bMed, oMed
}

func TestProbeIssue135Sub3_DeallocVGPRs(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatal(err)
	}
	tsPool, err := ctx.NewTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	const numWG = 4096
	const bytes = uint64(numWG * 32 * 64) // disjoint 64 B/lane (8 MiB)
	src, err := ctx.AllocVRAM(bytes)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dstBase, err := ctx.AllocHostFine(bytes)
	if err != nil {
		t.Fatal(err)
	}
	defer dstBase.Free()
	dstOpt, err := ctx.AllocHostFine(bytes)
	if err != nil {
		t.Fatal(err)
	}
	defer dstOpt.Free()
	srcHost, err := ctx.AllocHostFine(bytes)
	if err != nil {
		t.Fatal(err)
	}
	defer srcHost.Free()
	sSlice := srcHost.F32Slice()
	for i := range sSlice {
		sSlice[i] = float32((i%17)+1) * 0.25
	}

	var argsBase = [2]uint64{srcHost.Addr, dstBase.Addr}
	var argsOpt = [2]uint64{srcHost.Addr, dstOpt.Addr}

	for _, vgprs := range []uint32{128, 192} {
		for _, iters := range []uint32{8, 32} {
			kB, err := ctx.LoadSpec(buildDeallocProbeKernelReal(vgprs, false, iters))
			if err != nil {
				t.Fatal(err)
			}
			kO, err := ctx.LoadSpec(buildDeallocProbeKernelReal(vgprs, true, iters))
			if err != nil {
				kB.Destroy()
				t.Fatal(err)
			}
			// Correctness check first
			bS := dstBase.F32Slice()
			oS := dstOpt.F32Slice()
			for i := range bS {
				bS[i], oS[i] = -1, -2
			}
			rec.Reset()
			_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsBase[0]), 16, hsa.D3(numWG, 1, 1))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("kB: %v", err)
			}
			rec.Reset()
			_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&argsOpt[0]), 16, hsa.D3(numWG, 1, 1))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("kO: %v", err)
			}
			for i := range bS {
				if bS[i] != oS[i] {
					t.Fatalf("dealloc mismatch vgprs=%d iters=%d idx=%d: base=%v opt=%v", vgprs, iters, i, bS[i], oS[i])
				}
			}

			// A/B throughput (7 interleaved rounds)
			bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsOpt[0]), 16, numWG, 7)
			t.Logf("[Probe 3A DeallocVGPRs] vgprs=%3d iters=%2d gx=%d | Base=%.2f us | Dealloc=%.2f us | delta=%+.2f us (%+.2f%%)",
				vgprs, iters, numWG, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
			kB.Destroy()
			kO.Destroy()
		}
	}
}

func TestProbeIssue135Sub3_DelayAlu(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatal(err)
	}
	tsPool, err := ctx.NewTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	const numWG = 2048
	src, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dst, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()
	dstRef, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer dstRef.Free()
	for i := range src.F32Slice() {
		src.F32Slice()[i] = float32(i%13) * 0.1
	}
	argsRef := [2]uint64{src.Addr, dstRef.Addr}
	args := [2]uint64{src.Addr, dst.Addr}

	for _, tc := range []struct {
		name string
		fn   func(bool, uint32) rdna4.KernelSpec
		len  uint32
	}{
		{"TRANS32_64", buildDelayAluTransProbeKernel, 64},
		{"TRANS32_256", buildDelayAluTransProbeKernel, 256},
		{"VALU_128", buildDelayAluValuProbeKernel, 128},
		{"VALU_512", buildDelayAluValuProbeKernel, 512},
	} {
		kB, err := ctx.LoadSpec(tc.fn(false, tc.len))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(tc.fn(true, tc.len))
		if err != nil {
			kB.Destroy()
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsRef[0]), 16, hsa.D3(numWG, 1, 1))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&args[0]), 16, hsa.D3(numWG, 1, 1))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rS, oS := dstRef.F32Slice(), dst.F32Slice()
		for i := range rS {
			if rS[i] != oS[i] {
				t.Fatalf("delay_alu mismatch %s idx=%d: base=%v opt=%v", tc.name, i, rS[i], oS[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&args[0]), 16, numWG, 7)
		t.Logf("[Probe 3B DelayAlu] %-12s | Base=%.2f us | DelayAlu=%.2f us | delta=%+.2f us (%+.2f%%)",
			tc.name, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}
}

func TestProbeIssue135Sub3_FusedWaitCnt(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatal(err)
	}
	tsPool, err := ctx.NewTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	const numWG = 2048
	src, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dstB, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer dstB.Free()
	dstO, err := ctx.AllocHostFine(uint64(numWG * 32 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer dstO.Free()
	for i := range src.F32Slice() {
		src.F32Slice()[i] = float32((i%11)+1) * 0.25
	}
	argsB := [2]uint64{src.Addr, dstB.Addr}
	argsO := [2]uint64{src.Addr, dstO.Addr}

	for _, iters := range []uint32{32, 64} {
		kB, err := ctx.LoadSpec(buildFusedWaitProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildFusedWaitProbeKernel(true, iters))
		if err != nil {
			kB.Destroy()
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsB[0]), 16, hsa.D3(numWG, 1, 1))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&argsO[0]), 16, hsa.D3(numWG, 1, 1))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := range dstB.F32Slice() {
			if dstB.F32Slice()[i] != dstO.F32Slice()[i] {
				t.Fatalf("fused wait mismatch iters=%d idx=%d: base=%v opt=%v", iters, i, dstB.F32Slice()[i], dstO.F32Slice()[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 3C FusedWait] iters=%2d | Base=%.2f us | Fused=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}
}
