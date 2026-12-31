package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestHCWriteNormBatchRawDiff(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Destroy()
	rec, err := ctx.NewPM4Recorder(1024*1024, 128*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO([]rdna4.KernelSpec{
		BuildHCWriteNormBatchRawSpec(),
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	kRaw, err := exe.ResolveKernel("hc_write_norm_batch")
	if err != nil {
		t.Fatal(err)
	}
	irSpec := hcWriteNormBatchIRUnused()
	irSpec.Name = "hc_write_norm_batch_ir"
	exeIR, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO([]rdna4.KernelSpec{irSpec}))
	if err != nil {
		t.Fatal(err)
	}
	defer exeIR.Destroy()
	kIR, err := exeIR.ResolveKernel("hc_write_norm_batch_ir")
	if err != nil {
		t.Fatal(err)
	}

	const (
		T = 4
		D = 2560
	)
	alloc := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	rng := rand.New(rand.NewSource(42))
	fill := func(b *hsa.Buffer) {
		s := b.F32Slice()
		for i := range s {
			s[i] = float32(rng.Float64()*2 - 1)
		}
	}

	bR0 := alloc(T * 4 * D * 4)
	bR1 := alloc(T * 4 * D * 4)
	bXN0 := alloc(T * 4 * D * 4)
	bXN1 := alloc(T * 4 * D * 4)
	bNW := alloc(4 * D * 4)
	bPrev := alloc(T * D * 4)
	bInj := alloc(T * 4 * 4)
	bEspDir := alloc(D * 4)
	bEspFlg := alloc(64)
	bMiss := alloc(T * D * 4)
	bHdr := alloc(64)

	fill(bR0)
	fill(bNW)
	fill(bPrev)
	fill(bInj)
	fill(bEspDir)
	fill(bMiss)

	cases := []struct {
		name     string
		hasPrev  uint32
		doNorm   uint32
		espScale float32
		espFlag  uint32
		hdrMiss  uint32
	}{
		{"NoPrev_Norm", 0, 1, 0, 0, 0},
		{"HasPrev_Norm", 1, 1, 0, 0, 0},
		{"HasPrev_NoNorm", 1, 0, 0, 0, 0},
		{"HasPrev_AddMiss_Norm", 3, 1, 0, 0, 0},
		{"HasPrev_HdrNoMiss_Norm", 5, 1, 0, 0, 0},
		{"HasPrev_HdrMiss_Norm", 5, 1, 0, 0, 3},
		{"HasPrev_ESPProj_Norm", 1, 1, 0.02, 1, 0},
		{"HasPrev_ESPAdd_Norm", 1, 1, 0.02, 2, 0},
	}

	rInit := append([]float32(nil), bR0.F32Slice()...)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			copy(bR0.F32Slice(), rInit)
			copy(bR1.F32Slice(), rInit)
			for i := range bXN0.F32Slice() {
				bXN0.F32Slice()[i] = 0
				bXN1.F32Slice()[i] = 0
			}
			bEspFlg.U32Slice()[0] = tc.espFlag
			bHdr.U32Slice()[3] = tc.hdrMiss

			pc0 := HCWriteNormBatchPushConst{
				RAddr: bR0.Addr, XNAddr: bXN0.Addr, NormWAddr: bNW.Addr,
				PrevOutAddr: bPrev.Addr, PrevInjAddr: bInj.Addr,
				ESPDirAddr: bEspDir.Addr, ESPFlagAddr: bEspFlg.Addr,
				D: D, HasPrev: tc.hasPrev, DoNorm: tc.doNorm, ESPScale: tc.espScale,
				CPUMissAddr: bMiss.Addr, MoEHdrAddr: bHdr.Addr,
			}
			pc1 := pc0
			pc1.RAddr = bR1.Addr
			pc1.XNAddr = bXN1.Addr

			rec.Reset()
			if err := rec.DispatchDirectArgs(kIR, hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pc0), uint64(unsafe.Sizeof(pc0))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("IR failed: %v", err)
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kRaw, hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pc1), uint64(unsafe.Sizeof(pc1))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("Raw failed: %v", err)
			}
			var maxR, maxXN float64
			for i := range bR0.F32Slice() {
				if d := math.Abs(float64(bR0.F32Slice()[i] - bR1.F32Slice()[i])); d > maxR {
					maxR = d
				}
				if d := math.Abs(float64(bXN0.F32Slice()[i] - bXN1.F32Slice()[i])); d > maxXN {
					maxXN = d
				}
			}
			t.Logf("%s: maxR=%g maxXN=%g", tc.name, maxR, maxXN)
			if maxR > 1e-5 || maxXN > 1e-5 {
				t.Fatalf("mismatch: maxR=%g maxXN=%g", maxR, maxXN)
			}
		})
	}
}
