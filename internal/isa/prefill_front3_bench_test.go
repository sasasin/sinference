package isa

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront3PrefillMicrobench(t *testing.T) {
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
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		PrefillHCWriteNormQ16Spec(),
		FusedHCDownInjectSingleReadSpec(),
		FusedHCUpMixQuant256F16XSpec(),
		PrefillGDNConvL2F16Spec(),
		GDNChunkPrepF16Spec(),
		GDNChunkStateF16Spec(),
		GDNChunkOutNormS8Spec(),
		MoEWaveReduceF16Q16Spec(),
	}
	for _, sp := range specs {
		t.Logf("Spec %-28s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%3d Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, sp.WGPModeZero, sp.MaxWGSize, len(sp.Code))
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	kMap := make(map[string]*hsa.Kernel, len(specs))
	wgMap := make(map[string]uint32, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kMap[sp.Name] = k
		wgMap[sp.Name] = sp.MaxWGSize
	}

	allocVRAM := func(bytes uint64) *hsa.Buffer {
		if bytes < 64 {
			bytes = 64
		}
		b, err := ctx.AllocVRAM(bytes)
		if err != nil {
			t.Fatalf("AllocVRAM(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	benchKernel := func(name string, gridX, gridY, gridZ uint32, pc unsafe.Pointer, pcSize uint64, warmup, iters int) float64 {
		k := kMap[name]
		lx := wgMap[name]
		rec.Reset()
		for i := 0; i < warmup; i++ {
			if err := rec.DispatchDirectArgs(k, lx, 1, 1, gridX, gridY, gridZ, pc, pcSize); err != nil {
				t.Fatalf("DispatchDirectArgs(%s): %v", name, err)
			}
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait warmup(%s): %v", name, err)
		}
		rec.Reset()
		for i := 0; i < iters; i++ {
			if err := rec.DispatchDirectArgs(k, lx, 1, 1, gridX, gridY, gridZ, pc, pcSize); err != nil {
				t.Fatalf("DispatchDirectArgs(%s): %v", name, err)
			}
			rec.BarrierCompute(true)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait(%s): %v", name, err)
		}
		return (float64(time.Since(t0).Microseconds()) / float64(iters)) / 1000.0
	}

	const (
		T       = 18432
		D       = 2560
		HCD     = 10240
		nChunks = (T + 63) / 64 // 288
		nHeads  = 48
		warmup  = 3
		iters   = 10
	)

	// Shared VRAM allocations
	bRFull := allocVRAM(uint64(T) * HCD * 2)     // Q16 (18432 * 10240 * 2 = 377 MB)
	bRSc := allocVRAM(uint64(T) * 320 * 4)       // Q16 scale
	bPrevQ := allocVRAM(uint64(T) * D * 4)       // F32 (also holds Q16/F16)
	bPrevSc := allocVRAM(uint64(T) * 80 * 4)
	bPrevInj := allocVRAM(uint64(T) * 4 * 4)
	bNormW := allocVRAM(HCD * 4)
	bXN := allocVRAM(uint64(T) * HCD * 2)        // FP16
	bWDown := allocVRAM(324 * HCD * 2)
	bLo := allocVRAM(uint64(T) * 320 * 2)
	bWUp := allocVRAM(4 * D * 320 * 2)
	bXOut := allocVRAM(uint64(T) * D * 2)
	bXS8 := allocVRAM(uint64(T) * D)
	bXSc := allocVRAM(uint64(T) * 10 * 4)

	// Init a few small host-uploaded buffers so GDN/WaveReduce have sane values
	rng := rand.New(rand.NewSource(42))
	fillHost := func(dst *hsa.Buffer, fn func(s []byte)) {
		h, err := ctx.AllocHostFine(dst.Size)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", dst.Size, err)
		}
		defer h.Free()
		fn(unsafe.Slice((*byte)(h.Ptr), h.Size))
		if err := ctx.SDMACopySync(dst.Ptr, true, h.Ptr, false, dst.Size, ctx.DefaultSDMAEngine()); err != nil {
			t.Fatalf("SDMACopySync: %v", err)
		}
	}

	// 1. PrefillHCWriteNormQ16
	fillHost(bPrevInj, func(b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
		for i := range f {
			f[i] = float32(rng.Float64()*0.4 - 0.2)
		}
	})
	fillHost(bNormW, func(b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
		for i := range f {
			f[i] = 1.0
		}
	})
	{
		// Clock boost warmup before measuring HCWriteNormQ16
		pc := PrefillHCWriteNormPushConst{
			RFullAddr: bRFull.Addr, RQ16Addr: bRFull.Addr, RQ16ScaleAddr: bRSc.Addr,
			PrevOutAddr: bPrevQ.Addr, PrevScAddr: bPrevSc.Addr, PrevInjAddr: bPrevInj.Addr,
			NormWAddr: bNormW.Addr, XNOutAddr: bXN.Addr, T: T, Flags: 1 | 2 | 4 | 8 | 16 | 64,
		}
		_ = benchKernel("PrefillHCWriteNormQ16", T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 5, 5)

		// Q16 + PrevQ16 (flags = 1|2|4|8|16|64 = 95)
		msQQ := benchKernel("PrefillHCWriteNormQ16", T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytesQQ := float64(T) * (float64(HCD*2+320*4)*2 + float64(D*2+80*4) + float64(HCD*2))
		t.Logf("HCWriteNormQ16(Q16+PrevQ16) : %6.3f ms | %.0f GB/s", msQQ, bytesQQ/(msQQ*1e6))

		// Q16 + PrevF32 (flags = 1|2|4|8|64 = 79)
		pc.Flags = 1 | 2 | 4 | 8 | 64
		msQF := benchKernel("PrefillHCWriteNormQ16", T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytesQF := float64(T) * (float64(HCD*2+320*4)*2 + float64(D*4) + float64(HCD*2))
		t.Logf("HCWriteNormQ16(Q16+PrevF32) : %6.3f ms | %.0f GB/s", msQF, bytesQF/(msQF*1e6))

		// Q16 + PrevF16 (flags = 1|2|4|8|64|256 = 335)
		pc.Flags = 1 | 2 | 4 | 8 | 64 | 256
		msQH := benchKernel("PrefillHCWriteNormQ16", T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytesQH := float64(T) * (float64(HCD*2+320*4)*2 + float64(D*2) + float64(HCD*2))
		t.Logf("HCWriteNormQ16(Q16+PrevF16) : %6.3f ms | %.0f GB/s", msQH, bytesQH/(msQH*1e6))
	}

	// 2. FusedHCDownInjectSingleRead
	{
		pc := PrefillGemmF16XPushConst{
			XAddr: bXN.Addr, WAddr: bWDown.Addr, YAddr: bLo.Addr, Y2Addr: bPrevInj.Addr,
			M: T, N: 324, K: HCD, GScale: 1.0, Flags: 8,
		}
		ms := benchKernel("FusedHCDownInjectSingleRead", (T+63)/64, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		tflops := (2.0 * float64(T) * 324.0 * float64(HCD)) / (ms * 1e9)
		t.Logf("FusedHCDownInjectSingleRead : %6.3f ms | %.1f TFLOPS", ms, tflops)
	}

	// 3. FusedHCUpMixQuant256F16X
	{
		pc := FusedHCUpMixQuant256PushConst{
			LoAddr: bLo.Addr, WUpAddr: bWUp.Addr, XNF16Addr: bXN.Addr,
			XOutAddr: bXOut.Addr, XS8Addr: bXS8.Addr, XScaleAddr: bXSc.Addr, T: T,
		}
		ms := benchKernel("FusedHCUpMixQuant256F16X", D/256, (T+127)/128, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytes := float64(T) * (float64(HCD*2) + float64(D*2) + float64(D))
		t.Logf("FusedHCUpMixQuant256F16X    : %6.3f ms | %.0f GB/s", ms, bytes/(ms*1e6))
	}

	// 4. PrefillGDNConvL2F16
	bQKVIn := allocVRAM(uint64(T) * HCD * 2)
	bQKVOut := allocVRAM(uint64(T) * HCD * 2)
	bHist := allocVRAM(3 * HCD * 4)
	bConvW := allocVRAM(HCD * 4 * 4)
	{
		pc := PrefillGDNConvPushConst{
			QKVInAddr: bQKVIn.Addr, QKVOutAddr: bQKVOut.Addr,
			HistAddr: bHist.Addr, WeightAddr: bConvW.Addr, T: T, Pad: 3,
		}
		ms := benchKernel("PrefillGDNConvL2F16", 80, nChunks, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytes := float64(T) * float64(HCD*2) * 2.0
		t.Logf("PrefillGDNConvL2F16         : %6.3f ms | %.0f GB/s", ms, bytes/(ms*1e6))
	}

	// 5-7. GDNChunkPrepF16 / GDNChunkStateF16 / GDNChunkOutNormS8
	bAlpha := allocVRAM(uint64(T) * nHeads * 4)
	bBeta := allocVRAM(uint64(T) * nHeads * 4)
	bDt := allocVRAM(nHeads * 4)
	bSSMA := allocVRAM(nHeads * 4)
	bW := allocVRAM(uint64(nChunks) * nHeads * 64 * 128 * 2)
	bU := allocVRAM(uint64(nChunks) * nHeads * 64 * 128 * 2)
	bState := allocVRAM(nHeads * 128 * 128 * 4)
	bSHist := allocVRAM(uint64(nChunks) * nHeads * 128 * 128 * 2)
	bZ := allocVRAM(uint64(T) * 6144 * 4)
	bGDNNW := allocVRAM(128 * 4)
	bOutS8 := allocVRAM(uint64(T) * 6144)
	bOutSc := allocVRAM(uint64(T) * 24 * 4)
	fillHost(bDt, func(b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), nHeads)
		for i := range f {
			f[i] = -1.0
		}
	})
	fillHost(bSSMA, func(b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), nHeads)
		for i := range f {
			f[i] = -0.2
		}
	})
	fillHost(bGDNNW, func(b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), 128)
		for i := range f {
			f[i] = 1.0
		}
	})
	{
		pc := GDNChunkPushConst{
			QKVAddr: bQKVOut.Addr, AlphaAddr: bAlpha.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDt.Addr, SSMAAddr: bSSMA.Addr,
			WAddr: bW.Addr, UAddr: bU.Addr,
			StateAddr: bState.Addr, StateHistAddr: bSHist.Addr,
			ZOutAddr: bZ.Addr, NormWAddr: bGDNNW.Addr,
			T: T, NChunks: nChunks, Pad0: 3,
		}
		msPrep := benchKernel("GDNChunkPrepF16", nHeads, nChunks, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		t.Logf("GDNChunkPrepF16             : %6.3f ms", msPrep)

		msState := benchKernel("GDNChunkStateF16", 4, nHeads, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		t.Logf("GDNChunkStateF16            : %6.3f ms", msState)

		pcS8 := pc
		pcS8.WAddr = bOutS8.Addr
		pcS8.BetaAddr = bOutSc.Addr
		msOut := benchKernel("GDNChunkOutNormS8", 24, nChunks, 1, unsafe.Pointer(&pcS8), uint64(unsafe.Sizeof(pcS8)), warmup, iters)
		t.Logf("GDNChunkOutNormS8           : %6.3f ms", msOut)
	}

	// 8. MoEWaveReduceF16Q16 (T=18432, 10 experts/tok, Flags=1)
	{
		const kPerTok = 10
		bMRSrc := allocVRAM(uint64(T*kPerTok) * D * 2)
		bMRDst := allocVRAM(uint64(T) * D * 4)
		bMRQ16 := allocVRAM(uint64(T) * D * 2)
		bMRSc := allocVRAM(uint64(T) * 80 * 4)
		bTokOff := allocVRAM(uint64(T) * 2 * 4)
		bRow := allocVRAM(uint64(T*kPerTok) * 4)
		bWt := allocVRAM(uint64(T*kPerTok) * 4)
		fillHost(bTokOff, func(b []byte) {
			u := unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), T*2)
			for i := 0; i < T; i++ {
				u[i*2+0] = uint32(i)
				u[i*2+1] = uint32((i*kPerTok)<<5) | kPerTok
			}
		})
		fillHost(bRow, func(b []byte) {
			u := unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), T*kPerTok)
			for i := range u {
				u[i] = uint32(i)
			}
		})
		fillHost(bWt, func(b []byte) {
			f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), T*kPerTok)
			for i := range f {
				f[i] = 0.1
			}
		})
		pc := MoEWaveReduceQ16PushConst{
			SrcAddr: bMRSrc.Addr, DstAddr: bMRDst.Addr,
			TokOffAddr: bTokOff.Addr, RowAddr: bRow.Addr, WtAddr: bWt.Addr,
			DmQ16Addr: bMRQ16.Addr, DmQ16ScAddr: bMRSc.Addr,
			UCount: T, Cols: D, Flags: 1,
		}
		ms := benchKernel("MoEWaveReduceF16Q16", (D+1279)/1280, T, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), warmup, iters)
		bytes := float64(T) * (float64(kPerTok*D*2) + float64(D*4) + float64(D*2+80*4))
		t.Logf("MoEWaveReduceF16Q16         : %6.3f ms | %.0f GB/s", ms, bytes/(ms*1e6))
	}
	_ = math.Sqrt(1)
}
