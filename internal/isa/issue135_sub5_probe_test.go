package isa

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func buildTwoAddrLDSProbeKernel(use2Addr bool, iters uint32) rdna4.KernelSpec {
	// Tests DSStore2AddrB64 (off scaled by 8 B) & DSLoad2AddrB64 (off scaled by 8 B)
	// in a tight LDS round-trip loop across 1024 WGs.
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 1) // global byte off = gid * 16
	a.VLshlrevB32(2, rdna4.SImm(4), 0) // local byte off = lane * 16 (512 B/wave)
	a.GlobalLoadB128(4, 1, 4, 0)       // v[4..7]
	a.SWaitLoadCnt(0)

	a.SMovB32(8, rdna4.SImm(0))
	a.Label("loop")
	if use2Addr {
		// off0=0 (0 B), off1=1 (8 B)
		a.DSStore2AddrB64(2, 4, 6, 0, 1)
		a.SWaitDSCnt(0)
		a.DSLoad2AddrB64(4, 2, 0, 1)
		a.SWaitDSCnt(0)
	} else {
		a.DSStoreB64(2, 4, 0)
		a.DSStoreB64(2, 6, 8)
		a.SWaitDSCnt(0)
		a.DSLoadB64(4, 2, 0)
		a.DSLoadB64(6, 2, 8)
		a.SWaitDSCnt(0)
	}
	a.SAddCoU32(8, 8, rdna4.SImm(1))
	a.SCmpLtU32Lit(8, iters)
	a.SCBranchSCC1("loop")

	a.GlobalStoreB128(1, 4, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_2addr_lds_%v_%d", use2Addr, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		LDSBytes:    1024,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildTwoAddrStride64CheckKernel() rdna4.KernelSpec {
	// Verifies DSLoad2AddrStride64B64 offset unit (512 B) & DSStore2AddrB32 / DSLoad2AddrB32 (4 B).
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.VAndB32(0, rdna4.SImm(31), 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 0) // 16 B/lane
	a.GlobalLoadB128(4, 1, 4, 0)
	a.SWaitLoadCnt(0)
	// Store v4, v5 at 0, 4 B and v6, v7 at 512, 516 B
	a.DSStore2AddrB32(1, 4, 5, 0, 1)
	a.DSStore2AddrB32(1, 6, 7, 128, 129) // 128*4=512 B, 129*4=516 B
	a.SWaitDSCnt(0)
	// Read back v[8:9] from 0 B and v[10:11] from 512 B via Stride64B64!
	a.DSLoad2AddrStride64B64(8, 1, 0, 1)
	a.SWaitDSCnt(0)
	a.GlobalStoreB128(1, 8, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        "probe_2addr_stride64_chk",
		VGPRCount:   16,
		SGPRCount:   16,
		LDSBytes:    1024,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildFusedALU3ProbeKernel(useFused bool, iters uint32) rdna4.KernelSpec {
	// Tight loop exercising VLshlOrB32 + VAdd3U32 vs 4 separate instructions.
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(2), 1)
	a.GlobalLoadB32(2, 1, 4, 0)
	a.SWaitLoadCnt(0)
	a.VMovB32(3, rdna4.SImm(7))
	a.VMovB32(4, rdna4.SImm(13))
	a.VMovB32(5, rdna4.SImm(1))

	for range iters {
		if useFused {
			a.VLshlOrB32(2, rdna4.VReg(2), rdna4.SImm(1), rdna4.VReg(3))
			a.VAdd3U32(2, rdna4.VReg(2), rdna4.VReg(4), rdna4.VReg(5))
		} else {
			a.VLshlrevB32(6, rdna4.SImm(1), 2)
			a.VOrB32(2, rdna4.VReg(6), 3)
			a.VAddNcU32(6, rdna4.VReg(2), 4)
			a.VAddNcU32(2, rdna4.VReg(6), 5)
		}
	}
	a.GlobalStoreB32(1, 2, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_alu3_%v_%d", useFused, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func TestProbeIssue135Sub5(t *testing.T) {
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
		srcU32[i] = uint32(i*31 + 7)
	}
	argsB := [2]uint64{src.Addr, dstB.Addr}
	argsO := [2]uint64{src.Addr, dstO.Addr}

	// 1. Stride64 + B32 offset unit verification
	kChk, err := ctx.LoadSpec(buildTwoAddrStride64CheckKernel())
	if err != nil {
		t.Fatal(err)
	}
	rec.Reset()
	_ = ctx.RecordDispatch(rec, kChk, unsafe.Pointer(&argsO[0]), 16, hsa.D3(1, 1, 1))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	kChk.Destroy()
	oU32 := unsafe.Slice((*uint32)(dstO.Ptr), numWG*32*4)
	for i := range 32 * 4 {
		if oU32[i] != srcU32[i] {
			t.Fatalf("stride64/b32 mismatch at %d: got %d want %d", i, oU32[i], srcU32[i])
		}
	}
	t.Logf("[Probe 5A Stride64+B32] 32 lanes x 16 B exact PASS")

	// 2. 2-addr LDS B64 A/B
	for _, iters := range []uint32{64, 256} {
		kB, err := ctx.LoadSpec(buildTwoAddrLDSProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildTwoAddrLDSProbeKernel(true, iters))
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
		bU32 := unsafe.Slice((*uint32)(dstB.Ptr), numWG*32*4)
		for i := range bU32 {
			if bU32[i] != oU32[i] {
				t.Fatalf("2addr B64 mismatch iters=%d i=%d: base=%d opt=%d", iters, i, bU32[i], oU32[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 5A 2AddrLDS B64] iters=%3d | Pair=%.2f us | 2Addr=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}

	// 3. Fused 3-input ALU A/B
	for _, iters := range []uint32{64, 256} {
		kB, err := ctx.LoadSpec(buildFusedALU3ProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildFusedALU3ProbeKernel(true, iters))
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
		bU32 := unsafe.Slice((*uint32)(dstB.Ptr), numWG*32)
		oU32s := unsafe.Slice((*uint32)(dstO.Ptr), numWG*32)
		for i := range bU32 {
			if bU32[i] != oU32s[i] {
				t.Fatalf("alu3 mismatch iters=%d i=%d: base=%d opt=%d", iters, i, bU32[i], oU32s[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 5B FusedALU3]    iters=%3d | Sep=%.2f us | Fused=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}
}
