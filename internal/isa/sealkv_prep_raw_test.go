package isa

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestSealKVPrepRawDiffAndBenchR9700(t *testing.T) {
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

	irSpec := qsaNormRoPEKVSealPrepIRSpec()
	rawSpec := BuildQSANormRoPEKVSealPrepRawSpec()
	t.Logf("SealKVPrep IR:  VGPR=%d SGPR=%d LDS=%dB Code=%dB", irSpec.VGPRCount, irSpec.SGPRCount, irSpec.LDSBytes, len(irSpec.Code)*4)
	t.Logf("SealKVPrep Raw: VGPR=%d SGPR=%d LDS=%dB Code=%dB", rawSpec.VGPRCount, rawSpec.SGPRCount, rawSpec.LDSBytes, len(rawSpec.Code)*4)

	kIR, err := ctx.LoadSpec(irSpec)
	if err != nil {
		t.Fatalf("LoadSpec IR: %v", err)
	}
	kRaw, err := ctx.LoadSpec(rawSpec)
	if err != nil {
		t.Fatalf("LoadSpec Raw: %v", err)
	}

	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	rng := rand.New(rand.NewSource(123))
	runCase := func(name string, T, basePos uint32, rotQ, useStage, usePos3D, useBasePosPtr, useInvFreq bool) {
		qInBytes := uint64(T) * 24 * 512 * 4
		kvInBytes := uint64(T) * 2 * 256 * 4
		sinkBytes := uint64(128 * 2 * 2 * 128 * 4)
		winBytes := uint64(512 * 2 * 2 * 128 * 4)
		stgBytes := uint64(T) * 2 * 2 * 128 * 4

		qInit := make([]float32, qInBytes/4)
		for i := range qInit {
			qInit[i] = float32(rng.NormFloat64() * 0.5)
		}
		bKIn, _ := ctx.AllocVRAM(kvInBytes)
		defer bKIn.Free()
		bVIn, _ := ctx.AllocVRAM(kvInBytes)
		defer bVIn.Free()
		for i := range bKIn.F32Slice() {
			bKIn.F32Slice()[i] = float32(rng.NormFloat64() * 0.5)
			bVIn.F32Slice()[i] = float32(rng.NormFloat64() * 0.5)
		}
		bQNorm, _ := ctx.AllocVRAM(256 * 4)
		defer bQNorm.Free()
		bKNorm, _ := ctx.AllocVRAM(256 * 4)
		defer bKNorm.Free()
		for i := range 256 {
			bQNorm.F32Slice()[i] = 0.8 + rng.Float32()*0.4
			bKNorm.F32Slice()[i] = 0.8 + rng.Float32()*0.4
		}
		bInv, _ := ctx.AllocVRAM(32 * 4)
		defer bInv.Free()
		for i := range 32 {
			bInv.F32Slice()[i] = float32(math.Pow(1e7, -2.0*float64(i)/64.0))
		}
		bPos3D, _ := ctx.AllocVRAM(uint64(T) * 3 * 4)
		defer bPos3D.Free()
		for i := range T {
			bPos3D.U32Slice()[i*3+0] = basePos + i
			bPos3D.U32Slice()[i*3+1] = basePos + i + 7
			bPos3D.U32Slice()[i*3+2] = basePos + i + 13
		}
		bBasePtr, _ := ctx.AllocVRAM(4)
		defer bBasePtr.Free()
		bBasePtr.U32Slice()[0] = basePos

		bQIR, _ := ctx.AllocVRAM(qInBytes)
		defer bQIR.Free()
		bQRaw, _ := ctx.AllocVRAM(qInBytes)
		defer bQRaw.Free()
		bSinkIR, _ := ctx.AllocVRAM(sinkBytes)
		defer bSinkIR.Free()
		bSinkRaw, _ := ctx.AllocVRAM(sinkBytes)
		defer bSinkRaw.Free()
		bWinIR, _ := ctx.AllocVRAM(winBytes)
		defer bWinIR.Free()
		bWinRaw, _ := ctx.AllocVRAM(winBytes)
		defer bWinRaw.Free()
		bStgIR, _ := ctx.AllocVRAM(stgBytes)
		defer bStgIR.Free()
		bStgRaw, _ := ctx.AllocVRAM(stgBytes)
		defer bStgRaw.Free()

		copy(bQIR.F32Slice(), qInit)
		copy(bQRaw.F32Slice(), qInit)
		clear(bSinkIR.Bytes())
		clear(bSinkRaw.Bytes())
		clear(bWinIR.Bytes())
		clear(bWinRaw.Bytes())
		clear(bStgIR.Bytes())
		clear(bStgRaw.Bytes())

		mkPC := func(bQ, bSink, bWin, bStg *hsa.Buffer) SealKVPrepPushConst {
			pc := SealKVPrepPushConst{
				QFullAddr: bQ.Addr, KInAddr: bKIn.Addr, VInAddr: bVIn.Addr,
				QNormWAddr: bQNorm.Addr, KNormWAddr: bKNorm.Addr,
				SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr,
				BasePos: basePos, T: T, RoPEMScale: 1.07,
			}
			if rotQ {
				pc.Flags = 1
			}
			if useStage {
				pc.StageKVAddr = bStg.Addr
			}
			if usePos3D {
				pc.Pos3DAddr = bPos3D.Addr
			}
			if useBasePosPtr {
				pc.BasePos = 999999 // must be ignored in favor of bBasePtr
				pc.BasePosPtr = bBasePtr.Addr
			}
			if useInvFreq {
				pc.RoPEInvFreqAddr = bInv.Addr
			}
			return pc
		}
		pcIR := mkPC(bQIR, bSinkIR, bWinIR, bStgIR)
		pcRaw := mkPC(bQRaw, bSinkRaw, bWinRaw, bStgRaw)

		t.Logf("[%s] running: Q=%#x K=%#x V=%#x Sink=%#x Win=%#x Stg=%#x Pos3D=%#x BasePtr=%#x",
			name, bQRaw.Addr, bKIn.Addr, bVIn.Addr, bSinkRaw.Addr, bWinRaw.Addr, bStgRaw.Addr, bPos3D.Addr, bBasePtr.Addr)
		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kIR, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), hsa.D3(4, T, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		t.Logf("[%s] kIR OK", name)
		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kRaw, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), hsa.D3(4, T, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		maxQ := maxAbsDiff(bQIR.F32Slice(), bQRaw.F32Slice())
		if maxQ > 1e-4 {
			t.Fatalf("[%s] Q maxAbsDiff=%g > 1e-4", name, maxQ)
		}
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
		checkFP16 := func(tag string, a, b *hsa.Buffer) {
			if bytes.Equal(a.Bytes(), b.Bytes()) {
				return
			}
			ua, ub := a.U32Slice(), b.U32Slice()
			diffs := 0
			first := -1
			var maxD float64
			maxULP := 0
			for i := range ua {
				if ua[i] != ub[i] {
					if first < 0 {
						first = i
					}
					diffs++
					for sh := 0; sh <= 16; sh += 16 {
						ba, bb := uint16(ua[i]>>sh), uint16(ub[i]>>sh)
						if ba != bb {
							ha := fp16Bits(ba)
							hb := fp16Bits(bb)
							if d := math.Abs(float64(ha - hb)); d > maxD {
								maxD = d
							}
							ulp := int(ba) - int(bb)
							if ulp < 0 {
								ulp = -ulp
							}
							if ulp > maxULP {
								maxULP = ulp
							}
						}
					}
				}
			}
			if maxULP > 2 && maxD > 1e-3 {
				t.Fatalf("[%s] %s mismatch: %d/%d words (first=%d: ir=%#x raw=%#x) maxULP=%d maxF16Diff=%g",
					name, tag, diffs, len(ua), first, ua[first], ub[first], maxULP, maxD)
			}
			t.Logf("[%s] %s FP16 diff: %d/%d words maxULP=%d maxF16Diff=%g", name, tag, diffs, len(ua), maxULP, maxD)
		}
		checkFP16("SinkKV", bSinkIR, bSinkRaw)
		checkFP16("WinKV", bWinIR, bWinRaw)
		if useStage {
			checkFP16("StageKV", bStgIR, bStgRaw)
		}
		t.Logf("[%s] PASS maxQ=%g (Sink/Win/Stage within FP16 tol)", name, maxQ)
	}

	runCase("T1_pos0_noRot", 1, 0, false, false, false, false, true)
	runCase("T1_pos0_rotQ_stg_mrope", 1, 0, true, true, true, false, true)
	runCase("T16_pos120_crossSink_basePtr_fbFreq", 16, 120, true, true, false, true, false)
	runCase("T64_pos983040_rotQ_stg_mrope", 64, 983040, true, true, true, true, true)
	runCase("T1_pos5528_decode_noStg_basePtr", 1, 5528, true, false, false, true, true)

	// R9700 microbenchmark at T = 18,432 (real prefill chunk)
	const T = 18432
	bQ, _ := ctx.AllocVRAM(uint64(T) * 24 * 512 * 4)
	defer bQ.Free()
	bK, _ := ctx.AllocVRAM(uint64(T) * 2 * 256 * 4)
	defer bK.Free()
	bV, _ := ctx.AllocVRAM(uint64(T) * 2 * 256 * 4)
	defer bV.Free()
	bQN, _ := ctx.AllocVRAM(256 * 4)
	defer bQN.Free()
	bKN, _ := ctx.AllocVRAM(256 * 4)
	defer bKN.Free()
	bSink, _ := ctx.AllocVRAM(uint64(128 * 2 * 2 * 128 * 4))
	defer bSink.Free()
	bWin, _ := ctx.AllocVRAM(uint64(512 * 2 * 2 * 128 * 4))
	defer bWin.Free()
	bStg, _ := ctx.AllocVRAM(uint64(T) * 2 * 2 * 128 * 4)
	defer bStg.Free()
	bInv, _ := ctx.AllocVRAM(32 * 4)
	defer bInv.Free()
	for i := range 32 {
		bInv.F32Slice()[i] = float32(math.Pow(1e7, -2.0*float64(i)/64.0))
	}
	pc := SealKVPrepPushConst{
		QFullAddr: bQ.Addr, KInAddr: bK.Addr, VInAddr: bV.Addr,
		QNormWAddr: bQN.Addr, KNormWAddr: bKN.Addr,
		SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr, StageKVAddr: bStg.Addr,
		RoPEInvFreqAddr: bInv.Addr, BasePos: 983040, T: T, RoPEMScale: 1.07, Flags: 1,
	}
	bench := func(k *hsa.Kernel) float64 {
		rec.Reset()
		if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(4, T, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		_, _ = rec.SubmitAndWait(q)
		const reps = 10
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
	msIR := bench(kIR)
	msRaw := bench(kRaw)
	t.Logf("[BENCH T=18432 pos=983040] IR=%.3f ms -> Raw=%.3f ms (%.2fx!)", msIR, msRaw, msIR/msRaw)
}
