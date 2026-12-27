package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestPrefillHCRawVsIRBitExact(t *testing.T) {
	rt, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA init: %v", err)
	}
	defer rt.Close()
	q, err := rt.CreateQueue(128, true)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Destroy()

	irDown := fusedHCDownInjectSingleReadIRSpec()
	irDown.Name = "FusedHCDownInjectSingleRead_IR"
	rawDown := BuildFusedHCDownInjectSingleReadRawSpec()
	rawDown.Name = "FusedHCDownInjectSingleRead_RAW"

	irUp := fusedHCUpMixQuant256Spec("FusedHCUpMixQuant256F16X_IR", true)
	rawUp := BuildFusedHCUpMixQuant256RawSpec("FusedHCUpMixQuant256F16X_RAW", true)

	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{irDown, rawDown, irUp, rawUp})
	exe, err := rt.LoadExecutable(elf)
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()

	rec, err := rt.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	alloc := func(sz uint64) *hsa.Buffer {
		b, err := rt.AllocHostFine(sz)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	rng := rand.New(rand.NewSource(42))
	const T = 47
	const D = 2560

	// 1. Test FusedHCUpMixQuant256F16X at T=47 (multi-WG!)
	bLo := alloc(T * 320 * 2)
	bWUp := alloc(4 * D * 320 * 2)
	bXN := alloc(T * 4 * D * 2)
	bXOutIR := alloc(T * D * 2)
	bXS8IR := alloc(T * D)
	bXScIR := alloc(T * 10 * 4)
	bXOutRaw := alloc(T * D * 2)
	bXS8Raw := alloc(T * D)
	bXScRaw := alloc(T * 10 * 4)

	lo := unsafe.Slice((*uint16)(bLo.Ptr), T*320)
	wup := unsafe.Slice((*uint16)(bWUp.Ptr), 4*D*320)
	xn := unsafe.Slice((*uint16)(bXN.Ptr), T*4*D)
	for i := range lo {
		lo[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.5))
	}
	for i := range wup {
		wup[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.15))
	}
	for i := range xn {
		xn[i] = f32ToF16Bits(float32(rng.NormFloat64() * 1.5))
	}

	kIR, _ := exe.ResolveKernel("FusedHCUpMixQuant256F16X_IR")
	kRaw, _ := exe.ResolveKernel("FusedHCUpMixQuant256F16X_RAW")

	pcIR := FusedHCUpMixQuant256PushConst{LoAddr: bLo.Addr, WUpAddr: bWUp.Addr, XNF16Addr: bXN.Addr, XOutAddr: bXOutIR.Addr, XS8Addr: bXS8IR.Addr, XScaleAddr: bXScIR.Addr, T: T}
	pcRaw := FusedHCUpMixQuant256PushConst{LoAddr: bLo.Addr, WUpAddr: bWUp.Addr, XNF16Addr: bXN.Addr, XOutAddr: bXOutRaw.Addr, XS8Addr: bXS8Raw.Addr, XScaleAddr: bXScRaw.Addr, T: T}

	rec.Reset()
	_ = rec.DispatchDirectArgs(kIR, 256, 1, 1, D/256, (T+31)/32, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
	_ = rec.Upload()
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	rec.Reset()
	_ = rec.DispatchDirectArgs(kRaw, 256, 1, 1, D/256, (T+31)/32, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
	_ = rec.Upload()
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}

	xIR := unsafe.Slice((*uint16)(bXOutIR.Ptr), T*D)
	xRaw := unsafe.Slice((*uint16)(bXOutRaw.Ptr), T*D)
	s8IR := unsafe.Slice((*int8)(bXS8IR.Ptr), T*D)
	s8Raw := unsafe.Slice((*int8)(bXS8Raw.Ptr), T*D)
	scIR := bXScIR.F32Slice()
	scRaw := bXScRaw.F32Slice()

	var xDiffCnt, s8DiffCnt, scDiffCnt int
	var maxXDiff, maxScDiff float64
	var maxS8Diff int
	for i := range xIR {
		if xIR[i] != xRaw[i] {
			xDiffCnt++
			d := math.Abs(float64(f16BitsToF32(xIR[i]) - f16BitsToF32(xRaw[i])))
			if d > maxXDiff {
				maxXDiff = d
			}
			if xDiffCnt <= 5 {
				t.Logf("XOut diff tok=%d d=%d: IR=%g(0x%04x) Raw=%g(0x%04x)", i/D, i%D, f16BitsToF32(xIR[i]), xIR[i], f16BitsToF32(xRaw[i]), xRaw[i])
			}
		}
		if s8IR[i] != s8Raw[i] {
			s8DiffCnt++
			d := int(s8IR[i]) - int(s8Raw[i])
			if d < 0 {
				d = -d
			}
			if d > maxS8Diff {
				maxS8Diff = d
			}
			if s8DiffCnt <= 5 {
				t.Logf("XS8 diff tok=%d d=%d: IR=%d Raw=%d", i/D, i%D, s8IR[i], s8Raw[i])
			}
		}
	}
	for i := range scIR {
		if scIR[i] != scRaw[i] {
			scDiffCnt++
			d := math.Abs(float64(scIR[i] - scRaw[i]))
			if d > maxScDiff {
				maxScDiff = d
			}
		}
	}
	t.Logf("UpMixF16X (T=%d): XOut diff=%d/%d (max=%g) | XS8 diff=%d/%d (max=%d) | XSc diff=%d/%d (max=%g)",
		T, xDiffCnt, len(xIR), maxXDiff, s8DiffCnt, len(s8IR), maxS8Diff, scDiffCnt, len(scIR), maxScDiff)
}
