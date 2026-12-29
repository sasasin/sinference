package isa

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func buildGlobalLoadTrLayoutKernel(isB128 bool) rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.VAndB32(0, rdna4.SImm(31), 0) // lane 0..31
	if isB128 {
		a.VLshlrevB32(1, rdna4.SImm(4), 0) // lane * 16 (512 B tile = 16x16 u16)
		a.GlobalLoadTrB128(4, 1, 4, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB128(1, 4, 6, 0)
	} else {
		a.VLshlrevB32(1, rdna4.SImm(3), 0) // lane * 8 (256 B tile = 16x16 u8)
		a.GlobalLoadTrB64(4, 1, 4, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB64(1, 4, 6, 0)
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	name := "probe_tr_b64_layout"
	if isB128 {
		name = "probe_tr_b128_layout"
	}
	return rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildGlobalLoadTrBWKernel(useTr bool, iters uint32) rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5)) // wg * 32
	a.VAndB32(0, rdna4.SImm(31), 0)
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 1) // 16 B/lane -> 512 B/WG
	a.VMovB32(8, rdna4.SImm(0))
	a.VMovB32(9, rdna4.SImm(0))
	a.VMovB32(10, rdna4.SImm(0))
	a.VMovB32(11, rdna4.SImm(0))

	a.SMovB32(8, rdna4.SImm(0))
	a.Label("loop")
	if useTr {
		a.GlobalLoadTrB128(4, 1, 4, 0)
	} else {
		a.GlobalLoadB128(4, 1, 4, 0)
	}
	a.SWaitLoadCnt(0)
	a.VAddNcU32(8, rdna4.VReg(8), 4)
	a.VAddNcU32(9, rdna4.VReg(9), 5)
	a.VAddNcU32(10, rdna4.VReg(10), 6)
	a.VAddNcU32(11, rdna4.VReg(11), 7)
	a.SAddCoU32(8, 8, rdna4.SImm(1))
	a.SCmpLtU32Lit(8, iters)
	a.SCBranchSCC1("loop")

	a.GlobalStoreB128(1, 8, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_tr_bw_%v_%d", useTr, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildBufferLoadOOBCheckKernel(width int) rdna4.KernelSpec {
	// args: {src uint64, dst uint64, numRecords uint32, pad uint32}
	// Builds gfx1201 V# in s[8:11] with DW3 = 0x30020000 (verified from hipBLASLt gfx1201).
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SLoadB32(10, 0, 16)
	a.SWaitKMCnt(0)
	a.SMovB32(8, 4)
	a.SAndB32Lit(9, 5, 0xFFFF)
	a.SMovB32Lit(11, 0x30020000)

	a.VAndB32(0, rdna4.SImm(31), 0)
	// Fill v[4:7] with sentinel 0xCAFEBABE so hardware OOB zero-fill is unmistakable.
	for r := uint32(4); r <= 7; r++ {
		a.VMovB32Lit(r, 0xCAFEBABE)
	}
	switch width {
	case 32:
		a.VLshlrevB32(1, rdna4.SImm(2), 0) // lane * 4
		a.BufferLoadB32(4, 1, 8, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB32(1, 4, 6, 0)
	case 64:
		a.VLshlrevB32(1, rdna4.SImm(3), 0) // lane * 8
		a.BufferLoadB64(4, 1, 8, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB64(1, 4, 6, 0)
	case 128:
		a.VLshlrevB32(1, rdna4.SImm(4), 0) // lane * 16
		a.BufferLoadB128(4, 1, 8, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB128(1, 4, 6, 0)
	default:
		panic("unsupported width")
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_buf_oob_b%d", width),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 24,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildBufferLoadLoopKernel(iters uint32) rdna4.KernelSpec {
	// args: {src uint64, dst uint64, numRecords uint32, pad uint32}
	// Branchless BufferLoadB128 loop using gfx1201 V# (DW3=0x30020000).
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SLoadB32(10, 0, 16)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAndB32(0, rdna4.SImm(31), 0)
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 1)
	a.VLshlrevB32(2, rdna4.SImm(4), 0)

	a.SMovB32(8, 4)
	a.SAndB32Lit(9, 5, 0xFFFF)
	a.SMovB32Lit(11, 0x30020000)
	a.VMovB32(8, rdna4.SImm(0))
	a.VMovB32(9, rdna4.SImm(0))
	a.VMovB32(10, rdna4.SImm(0))
	a.VMovB32(11, rdna4.SImm(0))

	a.SMovB32(12, rdna4.SImm(0))
	a.Label("loop")
	a.BufferLoadB128(4, 2, 8, 0)
	a.SWaitLoadCnt(0)
	a.VAddNcU32(8, rdna4.VReg(8), 4)
	a.VAddNcU32(9, rdna4.VReg(9), 5)
	a.VAddNcU32(10, rdna4.VReg(10), 6)
	a.VAddNcU32(11, rdna4.VReg(11), 7)
	a.SAddCoU32(12, 12, rdna4.SImm(1))
	a.SCmpLtU32Lit(12, iters)
	a.SCBranchSCC1("loop")

	a.GlobalStoreB128(1, 8, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_buf_load_%d", iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 24,
		MaxWGSize:   32,
		Code:        code,
	}
}

func TestProbeIssue135Sub6_GlobalLoadTr(t *testing.T) {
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
	src, err := ctx.AllocHostFine(uint64(numWG * 32 * 16))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dst, err := ctx.AllocHostFine(uint64(numWG * 32 * 16))
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()
	args := [2]uint64{src.Addr, dst.Addr}

	// 1. GlobalLoadTrB128 layout (16x16 uint16 = 512 B)
	srcU16 := unsafe.Slice((*uint16)(src.Ptr), 16*16)
	for r := 0; r < 16; r++ {
		for c := 0; c < 16; c++ {
			srcU16[r*16+c] = uint16((r << 8) | c)
		}
	}
	kB128, err := ctx.LoadSpec(buildGlobalLoadTrLayoutKernel(true))
	if err != nil {
		t.Fatal(err)
	}
	rec.Reset()
	_ = ctx.RecordDispatch(rec, kB128, unsafe.Pointer(&args[0]), 16, 1, 1, 1)
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	kB128.Destroy()
	dstU16 := unsafe.Slice((*uint16)(dst.Ptr), 16*16)
	seen := make(map[uint16]bool, 256)
	for _, v := range dstU16 {
		seen[v] = true
	}
	if len(seen) != 256 {
		t.Fatalf("GlobalLoadTrB128 permutation lost elements: unique=%d/256", len(seen))
	}
	var sample128 string
	for lane := 0; lane < 4; lane++ {
		sample128 += fmt.Sprintf(" L%d=[", lane)
		for j := 0; j < 8; j++ {
			v := dstU16[lane*8+j]
			if j > 0 {
				sample128 += ","
			}
			sample128 += fmt.Sprintf("(%d,%d)", v>>8, v&0xFF)
		}
		sample128 += "]"
	}
	t.Logf("[Probe 6A GlobalLoadTrB128] 256/256 unique PASS (row,col):%s", sample128)
	// Also log lane 16..17 to see upper half mapping.
	var sample128Hi string
	for lane := 16; lane < 18; lane++ {
		sample128Hi += fmt.Sprintf(" L%d=[", lane)
		for j := 0; j < 8; j++ {
			v := dstU16[lane*8+j]
			if j > 0 {
				sample128Hi += ","
			}
			sample128Hi += fmt.Sprintf("(%d,%d)", v>>8, v&0xFF)
		}
		sample128Hi += "]"
	}
	t.Logf("[Probe 6A GlobalLoadTrB128] hi lanes:%s", sample128Hi)

	// 2. GlobalLoadTrB64 layout (16x16 uint8 = 256 B)
	srcU8 := unsafe.Slice((*uint8)(src.Ptr), 16*16)
	for r := 0; r < 16; r++ {
		for c := 0; c < 16; c++ {
			srcU8[r*16+c] = uint8((r << 4) | c)
		}
	}
	kB64, err := ctx.LoadSpec(buildGlobalLoadTrLayoutKernel(false))
	if err != nil {
		t.Fatal(err)
	}
	rec.Reset()
	_ = ctx.RecordDispatch(rec, kB64, unsafe.Pointer(&args[0]), 16, 1, 1, 1)
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	kB64.Destroy()
	dstU8 := unsafe.Slice((*uint8)(dst.Ptr), 16*16)
	seen8 := make(map[uint8]bool, 256)
	for _, v := range dstU8 {
		seen8[v] = true
	}
	if len(seen8) != 256 {
		t.Fatalf("GlobalLoadTrB64 permutation lost elements: unique=%d/256", len(seen8))
	}
	var sample64 string
	for lane := 0; lane < 4; lane++ {
		sample64 += fmt.Sprintf(" L%d=[", lane)
		for j := 0; j < 8; j++ {
			v := dstU8[lane*8+j]
			if j > 0 {
				sample64 += ","
			}
			sample64 += fmt.Sprintf("(%d,%d)", v>>4, v&0xF)
		}
		sample64 += "]"
	}
	t.Logf("[Probe 6A GlobalLoadTrB64]  256/256 unique PASS (row,col):%s", sample64)

	// 3. GlobalLoadTrB128 vs GlobalLoadB128 A/B
	srcU32 := unsafe.Slice((*uint32)(src.Ptr), numWG*32*4)
	for i := range srcU32 {
		srcU32[i] = uint32(i*17 + 3)
	}
	for _, iters := range []uint32{64, 256} {
		kReg, err := ctx.LoadSpec(buildGlobalLoadTrBWKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kTr, err := ctx.LoadSpec(buildGlobalLoadTrBWKernel(true, iters))
		if err != nil {
			kReg.Destroy()
			t.Fatal(err)
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kReg, kTr, unsafe.Pointer(&args[0]), 16, numWG, 7)
		t.Logf("[Probe 6A TrB128 vs Reg] iters=%3d | GlobalLoad=%.2f us | GlobalLoadTr=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kReg.Destroy()
		kTr.Destroy()
	}
}

func TestProbeIssue135Sub6_BufferLoadOOB(t *testing.T) {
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
	src, err := ctx.AllocHostFine(uint64(numWG * 32 * 16))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Free()
	dstB, err := ctx.AllocHostFine(uint64(numWG * 32 * 16))
	if err != nil {
		t.Fatal(err)
	}
	defer dstB.Free()
	dstO, err := ctx.AllocHostFine(uint64(numWG * 32 * 16))
	if err != nil {
		t.Fatal(err)
	}
	defer dstO.Free()

	srcU32 := unsafe.Slice((*uint32)(src.Ptr), numWG*32*4)
	for i := range srcU32 {
		srcU32[i] = uint32(0x11000000 + i)
	}

	type bufArgs struct {
		Src        uint64
		Dst        uint64
		NumRecords uint32
		Pad        uint32
	}

	// 1. Exact OOB zero-fill check for B32, B64, B128 (19 valid lanes, 13 OOB lanes)
	for _, width := range []int{32, 64, 128} {
		laneBytes := width / 8
		numRec := uint32(19 * laneBytes)
		k, err := ctx.LoadSpec(buildBufferLoadOOBCheckKernel(width))
		if err != nil {
			t.Fatal(err)
		}
		a := bufArgs{Src: src.Addr, Dst: dstO.Addr, NumRecords: numRec}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, k, unsafe.Pointer(&a), uint64(unsafe.Sizeof(a)), 1, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			k.Destroy()
			t.Fatal(err)
		}
		k.Destroy()
		out := unsafe.Slice((*uint32)(dstO.Ptr), 32*(laneBytes/4))
		dwordsPerLane := laneBytes / 4
		for lane := 0; lane < 32; lane++ {
			for d := 0; d < dwordsPerLane; d++ {
				got := out[lane*dwordsPerLane+d]
				var want uint32
				if lane < 19 {
					want = srcU32[lane*dwordsPerLane+d]
				}
				if got != want {
					t.Fatalf("BufferLoadB%d OOB mismatch lane=%d dw=%d: got=0x%08x want=0x%08x (numRec=%d)",
						width, lane, d, got, want, numRec)
				}
			}
		}
		t.Logf("[Probe 6B BufferLoadB%d OOB] 19 valid + 13 OOB exact zero-fill PASS (numRec=%d B, DW3=0x30020000)", width, numRec)
	}

	// 2. Branchless BufferLoadB128 vs predicated GlobalLoadB128 A/B
	for _, tc := range []struct {
		label  string
		numRec uint32
		iters  uint32
	}{
		{"full_tile", 512, 256},
		{"tail_304B", 304, 256},
	} {
		// Wait: build predicated kernel with proper v_cmp_gt_u32(s10, v2)
		kPred, err := ctx.LoadSpec(buildPredGlobalLoadFixedKernel(tc.iters))
		if err != nil {
			t.Fatal(err)
		}
		kBuf, err := ctx.LoadSpec(buildBufferLoadLoopKernel(tc.iters))
		if err != nil {
			kPred.Destroy()
			t.Fatal(err)
		}
		aB := bufArgs{Src: src.Addr, Dst: dstB.Addr, NumRecords: tc.numRec}
		aO := bufArgs{Src: src.Addr, Dst: dstO.Addr, NumRecords: tc.numRec}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kPred, unsafe.Pointer(&aB), uint64(unsafe.Sizeof(aB)), numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kBuf, unsafe.Pointer(&aO), uint64(unsafe.Sizeof(aO)), numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		bOut := unsafe.Slice((*uint32)(dstB.Ptr), numWG*32*4)
		oOut := unsafe.Slice((*uint32)(dstO.Ptr), numWG*32*4)
		for i := range bOut {
			if bOut[i] != oOut[i] {
				t.Fatalf("BufferLoad vs Pred mismatch %s idx=%d: pred=0x%08x buf=0x%08x", tc.label, i, bOut[i], oOut[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kPred, kBuf, unsafe.Pointer(&aO), uint64(unsafe.Sizeof(aO)), numWG, 7)
		t.Logf("[Probe 6B Buf vs Pred] %-9s iters=%3d | PredGlobal=%.2f us | BufferLoad=%.2f us | delta=%+.2f us (%+.2f%%)",
			tc.label, tc.iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kPred.Destroy()
		kBuf.Destroy()
	}
}

func buildPredGlobalLoadFixedKernel(iters uint32) rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SLoadB32(10, 0, 16)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAndB32(0, rdna4.SImm(31), 0)
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 1)
	a.VLshlrevB32(2, rdna4.SImm(4), 0)
	a.VMovB32(8, rdna4.SImm(0))
	a.VMovB32(9, rdna4.SImm(0))
	a.VMovB32(10, rdna4.SImm(0))
	a.VMovB32(11, rdna4.SImm(0))

	a.SMovB32(12, rdna4.SImm(0))
	a.Label("loop")
	a.VMovB32(4, rdna4.SImm(0))
	a.VMovB32(5, rdna4.SImm(0))
	a.VMovB32(6, rdna4.SImm(0))
	a.VMovB32(7, rdna4.SImm(0))
	// v_cmp_gt_u32 vcc_lo, s10, v2  =>  s10 > v2  <=>  v2 < numRecords
	a.VCmpGtU32(10, 2)
	a.SAndSaveExecB32(13, rdna4.RegVccLo)
	a.GlobalLoadB128(4, 2, 4, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, 13)
	a.VAddNcU32(8, rdna4.VReg(8), 4)
	a.VAddNcU32(9, rdna4.VReg(9), 5)
	a.VAddNcU32(10, rdna4.VReg(10), 6)
	a.VAddNcU32(11, rdna4.VReg(11), 7)
	a.SAddCoU32(12, 12, rdna4.SImm(1))
	a.SCmpLtU32Lit(12, iters)
	a.SCBranchSCC1("loop")

	a.GlobalStoreB128(1, 8, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_pred_global_%d", iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 24,
		MaxWGSize:   32,
		Code:        code,
	}
}

func TestProbeIssue135Sub6_DMADataFillVsZeroBuf(t *testing.T) {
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
	kZero, err := ctx.LoadSpec(ZeroBufSpec())
	if err != nil {
		t.Fatal(err)
	}
	defer kZero.Destroy()

	const maxBytes = 1 << 20
	dst, err := ctx.AllocVRAM(maxBytes)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()

	for _, sz := range []uint32{32, 4 << 10, 64 << 10, 1 << 20} {
		cnt := sz / 4
		pc := ElemPushConst{AAddr: dst.Addr, Count: cnt}
		var zeroVals, dmaVals []float64
		for r := 0; r <= 7; r++ {
			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			_ = ctx.RecordDispatch(rec, kZero, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), (cnt+255)/256, 1, 1)
			rec.CSPartialFlush()
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			tsZ := tsPool.Read(0, 2)
			zUS := hsa.PM4TicksToUS(tsZ[1] - tsZ[0])

			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			rec.DMADataFill(dst.Addr, 0, sz)
			rec.CSPartialFlush()
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			tsD := tsPool.Read(0, 2)
			dUS := hsa.PM4TicksToUS(tsD[1] - tsD[0])

			if r == 0 {
				continue
			}
			zeroVals = append(zeroVals, zUS)
			dmaVals = append(dmaVals, dUS)
		}
		_, zMed := medianFloat64(zeroVals)
		_, dMed := medianFloat64(dmaVals)
		t.Logf("[Probe 6D DMADataFill vs ZeroBuf] sz=%7d B | ZeroBuf=%.2f us | DMADataFill=%.2f us | delta=%+.2f us (%+.2f%%)",
			sz, zMed, dMed, dMed-zMed, (dMed-zMed)/zMed*100)
	}
}
