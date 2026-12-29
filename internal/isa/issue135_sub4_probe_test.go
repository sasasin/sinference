package isa

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func buildFmaMixProbeKernel(useMix bool, iters uint32) rdna4.KernelSpec {
	// v2 = packed FP16x2 weight pair (lo, hi), v3 = x0 (F32), v4 = x1 (F32), v5 = acc (F32)
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(4), 1) // 16 B per lane
	a.GlobalLoadB128(2, 1, 4, 0)       // v2=f16x2, v3=x0, v4=x1, v5=x2
	a.SWaitLoadCnt(0)
	a.VMovB32(6, rdna4.SImm(0))
	a.VMovB32(7, rdna4.SImm(0))

	for i := uint32(0); i < iters; i++ {
		if useMix {
			a.VFmaMixF32Lo16(6, rdna4.VReg(2), rdna4.VReg(3), rdna4.VReg(6))
			a.VFmaMixF32Hi16(7, rdna4.VReg(2), rdna4.VReg(4), rdna4.VReg(7))
		} else {
			a.VCvtF32F16E64(8, rdna4.VReg(2), false)
			a.VCvtF32F16E64(9, rdna4.VReg(2), true)
			a.VFmacF32(6, rdna4.VReg(8), 3)
			a.VFmacF32(7, rdna4.VReg(9), 4)
		}
		a.VAddF32(3, rdna4.VReg(3), 5)
	}
	a.VAddF32(6, rdna4.VReg(6), 7)
	a.GlobalStoreB32(1, 6, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_fmamix_%v_%d", useMix, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildVPkF16ProbeKernel(usePacked bool, iters uint32) rdna4.KernelSpec {
	// v2 = packed FP16x2 a, v3 = packed FP16x2 b
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0)
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(3), 1)
	a.GlobalLoadB64(2, 1, 4, 0)
	a.SWaitLoadCnt(0)

	if usePacked {
		a.VMovB32(4, rdna4.SImm(0))
		for i := uint32(0); i < iters; i++ {
			a.VPkFmaF16(4, rdna4.VReg(2), rdna4.VReg(3), rdna4.VReg(4))
		}
		a.VCvtF32F16E64(6, rdna4.VReg(4), false)
		a.VCvtF32F16E64(7, rdna4.VReg(4), true)
		a.VAddF32(6, rdna4.VReg(6), 7)
	} else {
		a.VCvtF32F16E64(4, rdna4.VReg(2), false)
		a.VCvtF32F16E64(5, rdna4.VReg(2), true)
		a.VCvtF32F16E64(6, rdna4.VReg(3), false)
		a.VCvtF32F16E64(7, rdna4.VReg(3), true)
		a.VMovB32(8, rdna4.SImm(0))
		a.VMovB32(9, rdna4.SImm(0))
		for i := uint32(0); i < iters; i++ {
			a.VFmacF32(8, rdna4.VReg(4), 6)
			a.VFmacF32(9, rdna4.VReg(5), 7)
		}
		a.VAddF32(6, rdna4.VReg(8), 9)
	}
	a.GlobalStoreB32(1, 6, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_pkf16_%v_%d", usePacked, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func buildSALUFloatProbeKernel(useSALU bool, iters uint32) rdna4.KernelSpec {
	// Wave-uniform FP16 scale conversion + mul + fmac running alongside per-lane VALU FMAs.
	a := rdna4.NewAsm()
	a.SLoadB128(4, 0, 0) // s[4:5]=src, s[6:7]=dst
	a.SWaitKMCnt(0)
	a.SLoadB64(8, 4, 0) // uniform s8=f16ScaleBits, s9=f32FactorBits
	a.SWaitKMCnt(0)
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLshlB32(2, 2, rdna4.SImm(5))
	a.VAddNcU32(1, 2, 0)
	a.VLshlrevB32(1, rdna4.SImm(2), 1)
	a.GlobalLoadB32(2, 1, 4, 0)
	a.SWaitLoadCnt(0)
	a.VMovB32(3, rdna4.SFltPos1)
	a.VMovB32(4, rdna4.SImm(0))

	if useSALU {
		a.SCvtF32F16(10, 8)
		a.SMulF32(10, 10, 9)
		a.SMovB32(11, rdna4.SImm(0))
		for i := uint32(0); i < iters; i++ {
			a.SFmacF32(11, 10, 9)
			a.VFmacF32(4, rdna4.VReg(2), 3)
		}
		a.VAddF32(4, 11, 4)
	} else {
		a.VMovB32(5, 8)
		a.VCvtF32F16E64(5, rdna4.VReg(5), false)
		a.VMulF32(5, 9, 5)
		a.VMovB32(6, rdna4.SImm(0))
		for i := uint32(0); i < iters; i++ {
			a.VFmacF32(6, 9, 5)
			a.VFmacF32(4, rdna4.VReg(2), 3)
		}
		a.VAddF32(4, rdna4.VReg(6), 4)
	}
	a.GlobalStoreB32(1, 4, 6, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        fmt.Sprintf("probe_saluf_%v_%d", useSALU, iters),
		VGPRCount:   16,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	}
}

func TestProbeIssue135Sub4(t *testing.T) {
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

	// 1. v_fma_mix_f32 probe (lo/hi packed FP16x2 weights x FP32 activations)
	srcU32 := unsafe.Slice((*uint32)(src.Ptr), numWG*32*4)
	for i := 0; i < numWG*32; i++ {
		wLo := uint32(f32ToF16Bits(0.25))
		wHi := uint32(f32ToF16Bits(0.5))
		srcU32[i*4+0] = wLo | (wHi << 16)
		srcU32[i*4+1] = math.Float32bits(float32((i%7)+1) * 0.125)
		srcU32[i*4+2] = math.Float32bits(float32((i%5)+1) * 0.25)
		srcU32[i*4+3] = math.Float32bits(0.01)
	}
	argsB := [2]uint64{src.Addr, dstB.Addr}
	argsO := [2]uint64{src.Addr, dstO.Addr}

	for _, iters := range []uint32{64, 256} {
		kB, err := ctx.LoadSpec(buildFmaMixProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildFmaMixProbeKernel(true, iters))
		if err != nil {
			kB.Destroy()
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsB[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		bS, oS := dstB.F32Slice(), dstO.F32Slice()
		for i := 0; i < numWG*32; i++ {
			if bS[i*4] != oS[i*4] {
				t.Fatalf("fmamix mismatch iters=%d i=%d: base=%v opt=%v", iters, i, bS[i*4], oS[i*4])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 4A VFmaMixF32] iters=%3d | Cvt+Fmac=%.2f us | FmaMix=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}

	// 2. VPkFmaF16 probe
	for i := 0; i < numWG*32; i++ {
		a0 := uint32(f32ToF16Bits(0.5))
		a1 := uint32(f32ToF16Bits(0.25))
		b0 := uint32(f32ToF16Bits(0.125))
		b1 := uint32(f32ToF16Bits(0.0625))
		srcU32[i*2+0] = a0 | (a1 << 16)
		srcU32[i*2+1] = b0 | (b1 << 16)
	}
	for _, iters := range []uint32{64, 256} {
		kB, err := ctx.LoadSpec(buildVPkF16ProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildVPkF16ProbeKernel(true, iters))
		if err != nil {
			kB.Destroy()
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsB[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		bS, oS := dstB.F32Slice(), dstO.F32Slice()
		var maxD float64
		for i := 0; i < numWG*32; i++ {
			if d := math.Abs(float64(bS[i*2] - oS[i*2])); d > maxD {
				maxD = d
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 4B VPkFmaF16] iters=%3d | F32Pair=%.2f us | PkFmaF16=%.2f us | delta=%+.2f us (%+.2f%%) maxDiff=%g",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100, maxD)
		kB.Destroy()
		kO.Destroy()
	}

	// 3. SALU Float probe (concurrent with VALU)
	srcU32[0] = uint32(f32ToF16Bits(0.5))
	srcU32[1] = math.Float32bits(0.25)
	for _, iters := range []uint32{64, 256} {
		kB, err := ctx.LoadSpec(buildSALUFloatProbeKernel(false, iters))
		if err != nil {
			t.Fatal(err)
		}
		kO, err := ctx.LoadSpec(buildSALUFloatProbeKernel(true, iters))
		if err != nil {
			kB.Destroy()
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kB, unsafe.Pointer(&argsB[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		_ = ctx.RecordDispatch(rec, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 1, 1)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		bS, oS := dstB.F32Slice(), dstO.F32Slice()
		for i := 0; i < numWG*32; i++ {
			if bS[i] != oS[i] {
				t.Fatalf("saluf mismatch iters=%d i=%d: base=%v opt=%v", iters, i, bS[i], oS[i])
			}
		}
		bMed, oMed := runSub3AB(t, ctx, q, rec, tsPool, kB, kO, unsafe.Pointer(&argsO[0]), 16, numWG, 7)
		t.Logf("[Probe 4C SALUFloat] iters=%3d | VALUOnly=%.2f us | SALU+VALU=%.2f us | delta=%+.2f us (%+.2f%%)",
			iters, bMed, oMed, oMed-bMed, (oMed-bMed)/bMed*100)
		kB.Destroy()
		kO.Destroy()
	}
}
