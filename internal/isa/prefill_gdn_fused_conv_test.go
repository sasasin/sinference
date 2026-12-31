package isa

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestGDNChunkPrepF16FusedConvVDiffAndBenchR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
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

	kConv, err := ctx.LoadSpec(PrefillGDNConvL2F16Spec())
	if err != nil {
		t.Fatalf("LoadSpec ConvL2F16: %v", err)
	}
	kPrep, err := ctx.LoadSpec(GDNChunkPrepF16Spec())
	if err != nil {
		t.Fatalf("LoadSpec PrepF16: %v", err)
	}

	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	fp16Bits := func(h uint16) float32 {
		s := uint32(h>>15) & 1
		e := uint32(h>>10) & 0x1f
		m := uint32(h) & 0x3ff
		if e == 0 {
			if m == 0 {
				return math.Float32frombits(s << 31)
			}
			return float32(math.Ldexp(float64(m), -24)) * float32(1-2*int(s))
		}
		if e == 31 {
			return math.Float32frombits((s << 31) | 0x7f800000 | (m << 13))
		}
		return math.Float32frombits((s << 31) | ((e + 112) << 23) | (m << 13))
	}
	f32ToF16 := func(f float32) uint16 {
		b := math.Float32bits(f)
		s := uint16((b >> 16) & 0x8000)
		e := int((b>>23)&0xff) - 127 + 15
		m := b & 0x7fffff
		if e <= 0 {
			return s
		}
		if e >= 31 {
			return s | 0x7bff
		}
		return s | uint16(e<<10) | uint16((m+0x1000)>>13)
	}

	rng := rand.New(rand.NewSource(77))
	bDt, _ := ctx.AllocVRAM(48 * 4)
	defer bDt.Free()
	bA, _ := ctx.AllocVRAM(48 * 4)
	defer bA.Free()
	for i := range 48 {
		bDt.F32Slice()[i] = float32(rng.NormFloat64() * 0.2)
		bA.F32Slice()[i] = -0.15 - rng.Float32()*0.2
	}
	bConvW, _ := ctx.AllocVRAM(10240 * 4 * 4)
	defer bConvW.Free()
	for i := range bConvW.F32Slice() {
		bConvW.F32Slice()[i] = float32(rng.NormFloat64() * 0.25)
	}
	bHist, _ := ctx.AllocVRAM(3 * 10240 * 4)
	defer bHist.Free()
	for i := range bHist.F32Slice() {
		bHist.F32Slice()[i] = float32(rng.NormFloat64() * 0.4)
	}

	runCase := func(T uint32) {
		nChunks := (T + 63) / 64
		qkvBytes := uint64(T) * 10240 * 2
		wuBytes := uint64(nChunks) * 48 * 64 * 128 * 2

		bIn, _ := ctx.AllocVRAM(qkvBytes)
		defer bIn.Free()
		bOut, _ := ctx.AllocVRAM(qkvBytes)
		defer bOut.Free()
		inU16 := unsafe.Slice((*uint16)(bIn.Ptr), T*10240)
		for i := range inU16 {
			inU16[i] = f32ToF16(float32(rng.NormFloat64() * 0.4))
		}

		bAlpha1, _ := ctx.AllocVRAM(uint64(T) * 48 * 4)
		defer bAlpha1.Free()
		bAlpha2, _ := ctx.AllocVRAM(uint64(T) * 48 * 4)
		defer bAlpha2.Free()
		bBeta, _ := ctx.AllocVRAM(uint64(T) * 48 * 4)
		defer bBeta.Free()
		for i := range bAlpha1.F32Slice() {
			a := float32(rng.NormFloat64() * 0.3)
			bAlpha1.F32Slice()[i] = a
			bAlpha2.F32Slice()[i] = a
			bBeta.F32Slice()[i] = float32(rng.NormFloat64() * 0.5)
		}

		bW1, _ := ctx.AllocVRAM(wuBytes)
		defer bW1.Free()
		bU1, _ := ctx.AllocVRAM(wuBytes)
		defer bU1.Free()
		bW2, _ := ctx.AllocVRAM(wuBytes)
		defer bW2.Free()
		bU2, _ := ctx.AllocVRAM(wuBytes)
		defer bU2.Free()

		pcConv := PrefillGDNConvPushConst{
			QKVInAddr: bIn.Addr, QKVOutAddr: bOut.Addr,
			HistAddr: bHist.Addr, WeightAddr: bConvW.Addr, T: T, Pad: 3,
		}
		pcPrepRef := GDNChunkPushConst{
			QKVAddr: bOut.Addr, AlphaAddr: bAlpha1.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDt.Addr, SSMAAddr: bA.Addr, WAddr: bW1.Addr, UAddr: bU1.Addr,
			T: T, NChunks: nChunks, Pad0: 3,
		}
		pcPrepFused := GDNChunkPushConst{
			QKVAddr: bOut.Addr, AlphaAddr: bAlpha2.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDt.Addr, SSMAAddr: bA.Addr, WAddr: bW2.Addr, UAddr: bU2.Addr,
			StateAddr: bIn.Addr, StateHistAddr: bHist.Addr, ZOutAddr: bConvW.Addr,
			T: T, NChunks: nChunks, Pad0: 3 | 4,
		}

		// Reference: Conv(80) -> Prep(Pad0=3)
		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kConv, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv)), hsa.D3(80, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kPrep, unsafe.Pointer(&pcPrepRef), uint64(unsafe.Sizeof(pcPrepRef)), hsa.D3(48, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		// Fused: Conv(32) -> Prep(Pad0=3|4)
		clear(bOut.Bytes())
		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kConv, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv)), hsa.D3(32, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kPrep, unsafe.Pointer(&pcPrepFused), uint64(unsafe.Sizeof(pcPrepFused)), hsa.D3(48, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		chkF16 := func(tag string, p1, p2 unsafe.Pointer, n int) float64 {
			s1 := unsafe.Slice((*uint16)(p1), n)
			s2 := unsafe.Slice((*uint16)(p2), n)
			var maxD float64
			maxI := -1
			for i := range n {
				d := math.Abs(float64(fp16Bits(s1[i]) - fp16Bits(s2[i])))
				if d > maxD {
					maxD = d
					maxI = i
				}
			}
			if maxD > 5e-3 && maxI >= 0 {
				t.Logf("[%s] maxDiff at i=%d: ref=%g got=%g", tag, maxI, fp16Bits(s1[maxI]), fp16Bits(s2[maxI]))
			}
			return maxD
		}
		nWU := int(nChunks * 48 * 64 * 128)
		maxW := chkF16("W", bW1.Ptr, bW2.Ptr, nWU)
		maxU := chkF16("U", bU1.Ptr, bU2.Ptr, nWU)
		if maxW > 1e-4 || maxU > 5e-3 {
			t.Fatalf("[T=%d] mismatch: maxW=%g maxU=%g", T, maxW, maxU)
		}
		t.Logf("[T=%d nChunks=%d] PASS maxW=%g maxU=%g", T, nChunks, maxW, maxU)
	}

	for _, T := range []uint32{1, 3, 64, 65, 192} {
		runCase(T)
	}

	// Benchmark at T=18,432 (36 GDN layers)
	const T = uint32(18432)
	nChunks := (T + 63) / 64
	qkvBytes := uint64(T) * 10240 * 2
	wuBytes := uint64(nChunks) * 48 * 64 * 128 * 2
	bIn, _ := ctx.AllocVRAM(qkvBytes)
	defer bIn.Free()
	bOut, _ := ctx.AllocVRAM(qkvBytes)
	defer bOut.Free()
	bAlpha, _ := ctx.AllocVRAM(uint64(T) * 48 * 4)
	defer bAlpha.Free()
	bBeta, _ := ctx.AllocVRAM(uint64(T) * 48 * 4)
	defer bBeta.Free()
	bW, _ := ctx.AllocVRAM(wuBytes)
	defer bW.Free()
	bU, _ := ctx.AllocVRAM(wuBytes)
	defer bU.Free()

	pcConv := PrefillGDNConvPushConst{QKVInAddr: bIn.Addr, QKVOutAddr: bOut.Addr, HistAddr: bHist.Addr, WeightAddr: bConvW.Addr, T: T, Pad: 3}
	pcRef := GDNChunkPushConst{QKVAddr: bOut.Addr, AlphaAddr: bAlpha.Addr, BetaAddr: bBeta.Addr, DtBiasAddr: bDt.Addr, SSMAAddr: bA.Addr, WAddr: bW.Addr, UAddr: bU.Addr, T: T, NChunks: nChunks, Pad0: 3}
	pcFus := pcRef
	pcFus.StateAddr, pcFus.StateHistAddr, pcFus.ZOutAddr, pcFus.Pad0 = bIn.Addr, bHist.Addr, bConvW.Addr, 3|4

	bench := func(convWGs uint32, pcP GDNChunkPushConst) float64 {
		rec.Reset()
		if err := ctx.RecordDispatch(rec, kConv, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv)), hsa.D3(convWGs, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kPrep, unsafe.Pointer(&pcP), uint64(unsafe.Sizeof(pcP)), hsa.D3(48, nChunks, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		_, _ = rec.SubmitAndWait(q)
		const reps = 8
		var sum time.Duration
		for range reps {
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			sum += time.Since(t0)
		}
		return float64(sum.Microseconds()) / float64(reps) / 1000.0
	}
	msRef := bench(80, pcRef)
	msFus := bench(32, pcFus)
	t.Logf("[BENCH T=18432] Conv(80)+Prep=%.3f ms (x36=%.1f ms) -> Conv(32)+PrepFused=%.3f ms (x36=%.1f ms) | saved %.1f ms/36L (%.2fx!)",
		msRef, msRef*36, msFus, msFus*36, (msRef-msFus)*36, msRef/msFus)
}
