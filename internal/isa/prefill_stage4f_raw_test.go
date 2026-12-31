package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestPrefillStage4FRawVsIR(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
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

	irGemm := gemmFP16F16XF32OutIRSpec()
	irGemm.Name = "GemmFP16_IR"
	rawGemm := BuildGemmFP16F16X128x128RawSpec()
	rawGemm.Name = "GemmFP16_RAW"

	irWR := moeWaveReduceF16Q16IRSpec()
	irWR.Name = "WaveReduce_IR"
	rawWR := BuildMoEWaveReduceF16Q16RawSpec()
	rawWR.Name = "WaveReduce_RAW"

	irHC := prefillHCWriteNormQ16IRSpec()
	irHC.Name = "HCWriteNorm_IR"
	rawHC := BuildPrefillHCWriteNormQ16RawSpec()
	rawHC.Name = "HCWriteNorm_RAW"

	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{irGemm, rawGemm, irWR, rawWR, irHC, rawHC})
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

	rng := rand.New(rand.NewSource(2026))

	// =========================================================================
	// 1. GemmFP16_F16X_128x128 across ALL flag modes + non-aligned M/N + >8-group swizzle!
	// =========================================================================
	t.Run("GemmFP16_F16X_128x128", func(t *testing.T) {
		kIR, _ := exe.ResolveKernel("GemmFP16_IR")
		kRaw, _ := exe.ResolveKernel("GemmFP16_RAW")

		type gemmCase struct {
			name    string
			M, N, K uint32
			gScale  float32
			flags   uint32
		}
		cases := []gemmCase{
			{"F32_NT_LargeSwiz", 1157, 293, 128, 0.5, 0}, // gridM=10 (full 8-group + 2-row tail!), non-aligned M,N
			{"F32_Accum", 141, 137, 64, 1.0, 1},          // Y += out
			{"F32_SiLU", 133, 145, 64, 0.75, 2},          // SiLU(0.25 * out)
			{"OutF16_SiLU", 133, 145, 64, 0.8, 6},        // SiLU + FP16 out
			{"RowSc", 141, 137, 96, 1.25, 16},            // out * Y2[gRow]
			{"Split48", 135, 96, 64, 1.0, 32},            // split col 0..47 -> Y, 48..95 -> Y2
		}
		for _, tc := range cases {
			bX := alloc(uint64(tc.M) * uint64(tc.K) * 2)
			bW := alloc(uint64(tc.N) * uint64(tc.K) * 2)
			bYIR := alloc(uint64(tc.M) * uint64(tc.N) * 4)
			bYRaw := alloc(uint64(tc.M) * uint64(tc.N) * 4)
			bY2IR := alloc(uint64(tc.M) * uint64(tc.N) * 4)
			bY2Raw := alloc(uint64(tc.M) * uint64(tc.N) * 4)

			x := unsafe.Slice((*uint16)(bX.Ptr), tc.M*tc.K)
			w := unsafe.Slice((*uint16)(bW.Ptr), tc.N*tc.K)
			for i := range x {
				x[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.5))
			}
			for i := range w {
				w[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.25))
			}
			yIR := bYIR.F32Slice()
			yRaw := bYRaw.F32Slice()
			y2IR := bY2IR.F32Slice()
			y2Raw := bY2Raw.F32Slice()
			for i := range yIR {
				v := float32(rng.NormFloat64())
				yIR[i], yRaw[i] = v, v
				v2 := float32(rng.NormFloat64()*0.5 + 1.0)
				y2IR[i], y2Raw[i] = v2, v2
			}

			pcIR := PrefillGemmF16XPushConst{XAddr: bX.Addr, WAddr: bW.Addr, YAddr: bYIR.Addr, Y2Addr: bY2IR.Addr, M: tc.M, N: tc.N, K: tc.K, GScale: tc.gScale, Flags: tc.flags}
			pcRaw := PrefillGemmF16XPushConst{XAddr: bX.Addr, WAddr: bW.Addr, YAddr: bYRaw.Addr, Y2Addr: bY2Raw.Addr, M: tc.M, N: tc.N, K: tc.K, GScale: tc.gScale, Flags: tc.flags}
			gx := (tc.N + 127) / 128
			gy := (tc.M + 127) / 128

			rec.Reset()
			_ = rec.DispatchDirectArgs(kIR, hsa.D3(256, 1, 1), hsa.D3(gx, gy, 1), unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kRaw, hsa.D3(256, 1, 1), hsa.D3(gx, gy, 1), unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}

			switch {
			case tc.flags&4 != 0:
				uIR := unsafe.Slice((*uint16)(bYIR.Ptr), tc.M*tc.N)
				uRaw := unsafe.Slice((*uint16)(bYRaw.Ptr), tc.M*tc.N)
				var maxD float64
				for i := range uIR {
					d := math.Abs(float64(f16BitsToF32(uIR[i]) - f16BitsToF32(uRaw[i])))
					if d > maxD {
						maxD = d
					}
				}
				if maxD > 1e-3 {
					t.Errorf("%s: F16 maxDiff=%g > 1e-3", tc.name, maxD)
				}
				t.Logf("GemmFP16[%s]: F16 maxDiff=%g", tc.name, maxD)

			case tc.flags&32 != 0:
				var maxD float64
				for i := uint32(0); i < tc.M*48; i++ {
					if d := math.Abs(float64(yIR[i] - yRaw[i])); d > maxD {
						maxD = d
					}
					if d := math.Abs(float64(y2IR[i] - y2Raw[i])); d > maxD {
						maxD = d
					}
				}
				if maxD > 1e-5 {
					t.Errorf("%s: Split48 maxDiff=%g > 1e-5", tc.name, maxD)
				}
				t.Logf("GemmFP16[%s]: Split48 maxDiff=%g", tc.name, maxD)

			default:
				var maxD float64
				for i := uint32(0); i < tc.M*tc.N; i++ {
					if d := math.Abs(float64(yIR[i] - yRaw[i])); d > maxD {
						maxD = d
					}
				}
				if maxD > 1e-4 {
					t.Errorf("%s: F32 maxDiff=%g > 1e-4", tc.name, maxD)
				}
				t.Logf("GemmFP16[%s]: F32 maxDiff=%g", tc.name, maxD)

			}
		}
	})

	// =========================================================================
	// 2. MoEWaveReduceF16Q16 across cnt = 0, 1, 2, 3, 10 & Flags = 0 (F32) and 1 (Q16)
	// =========================================================================
	t.Run("MoEWaveReduceF16Q16", func(t *testing.T) {
		kIR, _ := exe.ResolveKernel("WaveReduce_IR")
		kRaw, _ := exe.ResolveKernel("WaveReduce_RAW")

		const (
			T      = 8
			Cols   = 2560
			UCount = 6
		)
		cnts := []uint32{0, 1, 2, 3, 7, 10}
		toks := []uint32{0, 2, 1, 5, 3, 7}
		totalRows := uint32(0)
		for _, c := range cnts {
			totalRows += c
		}

		bSrc := alloc(uint64(totalRows) * Cols * 2)
		bTokOff := alloc(UCount * 2 * 4)
		bRows := alloc(uint64(totalRows) * 4)
		bWts := alloc(uint64(totalRows) * 4)

		srcU16 := unsafe.Slice((*uint16)(bSrc.Ptr), totalRows*Cols)
		for i := range srcU16 {
			srcU16[i] = f32ToF16Bits(float32(rng.NormFloat64() * 1.2))
		}
		tokOff := bTokOff.U32Slice()
		rows := bRows.U32Slice()
		wts := bWts.F32Slice()
		cur := uint32(0)
		for u := range uint32(UCount) {
			tokOff[u*2+0] = toks[u]
			tokOff[u*2+1] = (cur << 5) | cnts[u]
			for k := uint32(0); k < cnts[u]; k++ {
				rows[cur] = cur
				wts[cur] = float32(rng.Float64()*0.3 + 0.05)
				cur++
			}
		}

		for _, flags := range []uint32{0, 1} {
			bDstIR := alloc(T * Cols * 4)
			bDstRaw := alloc(T * Cols * 4)
			bQ16IR := alloc(T * Cols * 2)
			bQ16Raw := alloc(T * Cols * 2)
			bScIR := alloc(T * (Cols / 32) * 4)
			bScRaw := alloc(T * (Cols / 32) * 4)

			dIR := bDstIR.F32Slice()
			dRaw := bDstRaw.F32Slice()
			for i := range dIR {
				v := float32(rng.NormFloat64() * 0.5)
				dIR[i], dRaw[i] = v, v
			}

			pcIR := MoEWaveReduceQ16PushConst{SrcAddr: bSrc.Addr, DstAddr: bDstIR.Addr, TokOffAddr: bTokOff.Addr, RowAddr: bRows.Addr, WtAddr: bWts.Addr, DmQ16Addr: bQ16IR.Addr, DmQ16ScAddr: bScIR.Addr, UCount: UCount, Cols: Cols, Flags: flags}
			pcRaw := MoEWaveReduceQ16PushConst{SrcAddr: bSrc.Addr, DstAddr: bDstRaw.Addr, TokOffAddr: bTokOff.Addr, RowAddr: bRows.Addr, WtAddr: bWts.Addr, DmQ16Addr: bQ16Raw.Addr, DmQ16ScAddr: bScRaw.Addr, UCount: UCount, Cols: Cols, Flags: flags}

			rec.Reset()
			_ = rec.DispatchDirectArgs(kIR, hsa.D3(160, 1, 1), hsa.D3(2, UCount, 1), unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kRaw, hsa.D3(160, 1, 1), hsa.D3(2, UCount, 1), unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}

			if flags == 0 {
				var maxD float64
				for i := range dIR {
					if d := math.Abs(float64(dIR[i] - dRaw[i])); d > maxD {
						maxD = d
					}
				}
				if maxD > 1e-6 {
					t.Errorf("WaveReduce(F32): maxDiff=%g > 1e-6", maxD)
				}
				t.Logf("WaveReduce(F32): maxDiff=%g", maxD)
			} else {
				qIR := unsafe.Slice((*int16)(bQ16IR.Ptr), T*Cols)
				qRaw := unsafe.Slice((*int16)(bQ16Raw.Ptr), T*Cols)
				sIR := bScIR.F32Slice()
				sRaw := bScRaw.F32Slice()
				var maxQ int
				var maxS float64
				for i := range qIR {
					d := int(qIR[i]) - int(qRaw[i])
					if d < 0 {
						d = -d
					}
					if d > maxQ {
						maxQ = d
					}
				}
				for i := range sIR {
					if d := math.Abs(float64(sIR[i] - sRaw[i])); d > maxS {
						maxS = d
					}
				}
				if maxQ > 1 || maxS > 1e-6 {
					t.Errorf("WaveReduce(Q16): maxQDiff=%d maxScDiff=%g", maxQ, maxS)
				}
				t.Logf("WaveReduce(Q16): maxQDiff=%d maxScDiff=%g", maxQ, maxS)
			}
		}
	})

	// =========================================================================
	// 3. PrefillHCWriteNormQ16 across all flag combinations (F32/Q16 in/out, Prev F32/Q16, ESP proj/add, Norm F32/F16)
	// =========================================================================
	t.Run("PrefillHCWriteNormQ16", func(t *testing.T) {
		kIR, _ := exe.ResolveKernel("HCWriteNorm_IR")
		kRaw, _ := exe.ResolveKernel("HCWriteNorm_RAW")

		const (
			T = 5
			D = 2560
		)
		type hcMode struct {
			name  string
			flags uint32
		}
		modes := []hcMode{
			{"F32_NoPrev_NormF16", 2 | 64},
			{"F32In_Q16Out_PrevF32_NormF16", 1 | 2 | 8 | 64},
			{"Q16In_Q16Out_PrevQ16_NormF16", 1 | 2 | 4 | 8 | 16 | 64},
			{"Q16In_Q16Out_PrevQ16_ESPProj_NormF32", 1 | 2 | 4 | 8 | 16 | 32},
			{"Q16In_F32Out_PrevF32_ESPAdd_NoNorm", 1 | 4 | 32 | 128},
		}

		bNormW := alloc(4 * D * 4)
		bESP := alloc(D * 4)
		bPrevInj := alloc(T * 4 * 4)
		for i, v := range bNormW.F32Slice() {
			_ = v
			bNormW.F32Slice()[i] = float32(rng.NormFloat64()*0.3 + 1.0)
		}
		var espNorm float64
		espSl := bESP.F32Slice()
		for i := range espSl {
			espSl[i] = float32(rng.NormFloat64())
			espNorm += float64(espSl[i]) * float64(espSl[i])
		}
		espNorm = math.Sqrt(espNorm)
		for i := range espSl {
			espSl[i] /= float32(espNorm)
		}
		for i := range bPrevInj.F32Slice() {
			bPrevInj.F32Slice()[i] = float32(rng.NormFloat64() * 2.0)
		}

		for _, mc := range modes {
			bRFullIR := alloc(T * 4 * D * 4)
			bRFullRaw := alloc(T * 4 * D * 4)
			bRQ16IR := alloc(T * 4 * D * 2)
			bRQ16Raw := alloc(T * 4 * D * 2)
			bRScIR := alloc(T * 4 * 80 * 4)
			bRScRaw := alloc(T * 4 * 80 * 4)
			bPrev := alloc(T * D * 4)
			bPrevSc := alloc(T * 80 * 4)
			bXNIR := alloc(T * 4 * D * 4)
			bXNRaw := alloc(T * 4 * D * 4)

			for i := range bRFullIR.F32Slice() {
				v := float32(rng.NormFloat64() * 1.5)
				bRFullIR.F32Slice()[i], bRFullRaw.F32Slice()[i] = v, v
			}
			for i := range unsafe.Slice((*int16)(bRQ16IR.Ptr), T*4*D) {
				v := int16(rng.Intn(60000) - 30000)
				unsafe.Slice((*int16)(bRQ16IR.Ptr), T*4*D)[i] = v
				unsafe.Slice((*int16)(bRQ16Raw.Ptr), T*4*D)[i] = v
			}
			for i := range bRScIR.F32Slice() {
				v := float32(rng.Float64()*0.01 + 0.001)
				bRScIR.F32Slice()[i], bRScRaw.F32Slice()[i] = v, v
			}
			if mc.flags&16 != 0 {
				p16 := unsafe.Slice((*int16)(bPrev.Ptr), T*D)
				for i := range p16 {
					p16[i] = int16(rng.Intn(60000) - 30000)
				}
				for i := range bPrevSc.F32Slice() {
					bPrevSc.F32Slice()[i] = float32(rng.Float64()*0.01 + 0.001)
				}
			} else {
				for i := range bPrev.F32Slice() {
					bPrev.F32Slice()[i] = float32(rng.NormFloat64())
				}
			}

			pcIR := PrefillHCWriteNormPushConst{
				RFullAddr: bRFullIR.Addr, RQ16Addr: bRQ16IR.Addr, RQ16ScaleAddr: bRScIR.Addr,
				PrevOutAddr: bPrev.Addr, PrevScAddr: bPrevSc.Addr, PrevInjAddr: bPrevInj.Addr,
				NormWAddr: bNormW.Addr, XNOutAddr: bXNIR.Addr, ESPDirAddr: bESP.Addr,
				ESPScale: 0.35, T: T, Flags: mc.flags,
			}
			pcRaw := PrefillHCWriteNormPushConst{
				RFullAddr: bRFullRaw.Addr, RQ16Addr: bRQ16Raw.Addr, RQ16ScaleAddr: bRScRaw.Addr,
				PrevOutAddr: bPrev.Addr, PrevScAddr: bPrevSc.Addr, PrevInjAddr: bPrevInj.Addr,
				NormWAddr: bNormW.Addr, XNOutAddr: bXNRaw.Addr, ESPDirAddr: bESP.Addr,
				ESPScale: 0.35, T: T, Flags: mc.flags,
			}

			rec.Reset()
			_ = rec.DispatchDirectArgs(kIR, hsa.D3(160, 1, 1), hsa.D3(T, 1, 1), unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kRaw, hsa.D3(160, 1, 1), hsa.D3(T, 1, 1), unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
			_ = rec.Upload()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}

			var maxRD, maxXND float64
			var maxQDiff int
			if mc.flags&8 != 0 {
				qIR := unsafe.Slice((*int16)(bRQ16IR.Ptr), T*4*D)
				qRaw := unsafe.Slice((*int16)(bRQ16Raw.Ptr), T*4*D)
				for i := range qIR {
					d := int(qIR[i]) - int(qRaw[i])
					if d < 0 {
						d = -d
					}
					if d > maxQDiff {
						maxQDiff = d
					}
				}
				for i := range bRScIR.F32Slice() {
					if d := math.Abs(float64(bRScIR.F32Slice()[i] - bRScRaw.F32Slice()[i])); d > maxRD {
						maxRD = d
					}
				}
			} else {
				for i := range bRFullIR.F32Slice() {
					if d := math.Abs(float64(bRFullIR.F32Slice()[i] - bRFullRaw.F32Slice()[i])); d > maxRD {
						maxRD = d
					}
				}
			}
			if mc.flags&2 != 0 {
				if mc.flags&64 != 0 {
					uIR := unsafe.Slice((*uint16)(bXNIR.Ptr), T*4*D)
					uRaw := unsafe.Slice((*uint16)(bXNRaw.Ptr), T*4*D)
					for i := range uIR {
						if d := math.Abs(float64(f16BitsToF32(uIR[i]) - f16BitsToF32(uRaw[i]))); d > maxXND {
							maxXND = d
						}
					}
				} else {
					for i := range bXNIR.F32Slice() {
						if d := math.Abs(float64(bXNIR.F32Slice()[i] - bXNRaw.F32Slice()[i])); d > maxXND {
							maxXND = d
						}
					}
				}
			}
			if maxQDiff > 1 || maxRD > 1e-4 || maxXND > 2e-3 {
				t.Errorf("HCWriteNorm[%s]: maxQDiff=%d maxRD=%g maxXND=%g", mc.name, maxQDiff, maxRD, maxXND)
			}
			t.Logf("HCWriteNorm[%s]: maxQDiff=%d maxRD=%g maxXND=%g", mc.name, maxQDiff, maxRD, maxXND)
		}
	})
}
