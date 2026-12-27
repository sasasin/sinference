package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestPhase2BPrefillCompileAndVerify(t *testing.T) {
	// Compile ALL 43 Phase 2B kernels (including all active MoE dtype variants) into ONE .hsaco!
	specs := []rdna4.KernelSpec{
		FusedHCDownInjectSingleReadSpec(),
		FusedHCDownInjectSmallTSpec(),
		FusedHCUpMixQuant256Spec(),
		FusedHCUpMixQuant256F16XSpec(),
		PLEDecodeIQ4NLSpec(),
		PLEDecodeQ8_0Spec(),
		PLEDecodeBF16Spec(),
		CompressQ16Spec(),
		PrefillMTPEmbNormF16Spec(),
		PrefillHCWriteNormQ16Spec(),
		PrefillGDNConvHistUpdateSpec(),
		PrefillBroadcastEmbSpec(),
		PrefillBroadcastEmbIQ4XSSpec(),
		PrefillDotRowF16XSigmoidSpec(),
		PrefillSwiGLUF16Spec(),
		GDNChunkPrepSpec(),
		GDNChunkPrepF16Spec(),
		GDNChunkStateSpec(),
		GDNChunkStateF16Spec(),
		GDNChunkOutNormSpec(),
		GDNChunkOutNormF16Spec(),
		GDNChunkOutNormS8Spec(),
		PrefillGDNConvL2Spec(),
		PrefillGDNConvL2F16Spec(),
		GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_S, 32),
		GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_XXS, 32),
		GroupedFusedMoEGateUpS8V2Spec(gguf.TypeQ2_0, 64),
		GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_S, 32),
		GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_XXS, 32),
		GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeQ2_0, 64),
		GroupedFusedMoEDownS8V2Spec(gguf.TypeIQ4_NL),
		GroupedFusedMoEDownS8V2Spec(gguf.TypeQ2_0),
		GroupedFusedMoEDownS8V2Spec(gguf.TypeQ5_0),
		GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_S, 32),
		GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_XXS, 32),
		GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeQ2_0, 64),
		GroupedFusedMoEDownS8V2TailSpec(gguf.TypeIQ4_NL),
		GroupedFusedMoEDownS8V2TailSpec(gguf.TypeQ2_0),
		GroupedFusedMoEDownS8V2TailSpec(gguf.TypeQ5_0),
		MoEWaveReduceF16Q16Spec(),
		PrefillRouterTop10Spec(),
		PrefillPLEPrepSpec(),
		PrefillPLEConvAddSpec(),
	}
	for _, sp := range specs {
		t.Logf("  %-44s VGPR=%3d SGPR=%2d LDS=%5d B Code=%6d B",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code)*4)
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatalf("hsa.NewContext: %v", err)
	}
	defer ctx.Close()

	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	kernels := make(map[string]*hsa.Kernel, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kernels[sp.Name] = k
	}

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

	dispatch := func(name string, lx, gx, gy, gz uint32, pc unsafe.Pointer, pcSize int) {
		k := kernels[name]
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, pc, uint64(pcSize)); err != nil {
			t.Fatalf("DispatchDirectArgs(%s): %v", name, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait(%s): %v", name, err)
		}
	}

	rng := rand.New(rand.NewSource(42))

	// --- 1. CompressQ16 ---
	t.Run("CompressQ16", func(t *testing.T) {
		const rows, cols = 4, 256
		src := make([]float32, rows*cols)
		for i := range src {
			src[i] = (rng.Float32()*2 - 1) * 5.0
		}
		bSrc, _ := ctx.AllocHostFine(uint64(len(src) * 4))
		defer bSrc.Free()
		bQ16, _ := ctx.AllocHostFine(uint64(len(src) * 2))
		defer bQ16.Free()
		bSc, _ := ctx.AllocHostFine(uint64(rows * (cols / 32) * 4))
		defer bSc.Free()
		copy(bSrc.F32Slice(), src)

		pc := Q16PushConst{F32Addr: bSrc.Addr, Q16Addr: bQ16.Addr, ScaleAddr: bSc.Addr, Rows: rows, Cols: cols}
		dispatch("CompressQ16", 32, cols/32, rows, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))

		gotQ := unsafe.Slice((*int16)(bQ16.Ptr), len(src))
		gotSc := bSc.F32Slice()
		maxErr := float32(0)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				recV := float32(gotQ[r*cols+c]) * gotSc[r*(cols/32)+c/32]
				diff := float32(math.Abs(float64(recV - src[r*cols+c])))
				if diff > maxErr {
					maxErr = diff
				}
			}
		}
		if maxErr > 1e-3 {
			t.Fatalf("CompressQ16 maxErr=%g > 1e-3", maxErr)
		}
		t.Logf("CompressQ16 PASS: maxErr=%.7f", maxErr)
	})

	// --- 2. PrefillRouterTop10 ---
	t.Run("PrefillRouterTop10", func(t *testing.T) {
		const T = 8
		logits := make([]float32, T*512)
		for i := range logits {
			logits[i] = float32(rng.NormFloat64())
		}
		logits[5] = 9.5
		logits[200] = 9.5

		bLog, _ := ctx.AllocHostFine(uint64(len(logits) * 4))
		defer bLog.Free()
		bEID, _ := ctx.AllocHostFine(uint64(T * 10 * 4))
		defer bEID.Free()
		bWt, _ := ctx.AllocHostFine(uint64(T * 10 * 4))
		defer bWt.Free()
		copy(bLog.F32Slice(), logits)

		pc := PrefillRouterTop10PushConst{LogitsAddr: bLog.Addr, OutEIDAddr: bEID.Addr, OutWtAddr: bWt.Addr, T: T}
		dispatch("PrefillRouterTop10", 128, T, 1, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))

		gotEID := unsafe.Slice((*uint32)(bEID.Ptr), T*10)
		gotWt := bWt.F32Slice()
		for tok := 0; tok < T; tok++ {
			row := append([]float32(nil), logits[tok*512:(tok+1)*512]...)
			var refID [10]uint32
			var refV [10]float32
			for k := 0; k < 10; k++ {
				bestI := 0
				bestV := float32(-math.MaxFloat32)
				for e := 0; e < 512; e++ {
					if row[e] > bestV {
						bestV = row[e]
						bestI = e
					}
				}
				refID[k] = uint32(bestI)
				refV[k] = bestV
				row[bestI] = -math.MaxFloat32
			}
			var sumE float64
			for k := 0; k < 10; k++ {
				sumE += math.Exp(float64(refV[k] - refV[0]))
			}
			for k := 0; k < 10; k++ {
				if gotEID[tok*10+k] != refID[k] {
					t.Fatalf("tok %d top%d: got EID=%d want %d", tok, k, gotEID[tok*10+k], refID[k])
				}
				wantW := float32(math.Exp(float64(refV[k]-refV[0])) / sumE)
				if diff := math.Abs(float64(gotWt[tok*10+k] - wantW)); diff > 1e-5 {
					t.Fatalf("tok %d top%d: got wt=%g want %g (diff=%g)", tok, k, gotWt[tok*10+k], wantW, diff)
				}
			}
		}
		t.Logf("PrefillRouterTop10 PASS (including exact tie-breaking EID 5 < 200)")
	})

	// --- 3. PrefillSwiGLUF16 & PrefillDotRowF16XSigmoid ---
	t.Run("SwiGLUF16_DotRowF16XSigmoid", func(t *testing.T) {
		const T, D = 4, 2560
		a := make([]float32, T*D)
		b := make([]float32, T*D)
		w := make([]float32, D)
		for i := range a {
			a[i] = (rng.Float32()*2 - 1) * 1.5
			b[i] = (rng.Float32()*2 - 1) * 1.5
		}
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.1
		}
		bA, _ := ctx.AllocHostFine(uint64(len(a) * 4))
		defer bA.Free()
		bB, _ := ctx.AllocHostFine(uint64(len(b) * 4))
		defer bB.Free()
		bC, _ := ctx.AllocHostFine(uint64(len(a) * 2))
		defer bC.Free()
		bW, _ := ctx.AllocHostFine(uint64(len(w) * 4))
		defer bW.Free()
		bDot, _ := ctx.AllocHostFine(uint64(T * 4))
		defer bDot.Free()
		copy(bA.F32Slice(), a)
		copy(bB.F32Slice(), b)
		copy(bW.F32Slice(), w)

		type elemPC struct {
			A, B, C uint64
			Count   uint32
			Pad     uint32
		}
		epc := elemPC{A: bA.Addr, B: bB.Addr, C: bC.Addr, Count: T * D}
		dispatch("PrefillSwiGLUF16", 128, ((T*D)/4+127)/128, 1, 1, unsafe.Pointer(&epc), int(unsafe.Sizeof(epc)))

		type dotPC struct {
			X, W, Dst, P3, P4 uint64
			Count, Cols       uint32
		}
		dpc := dotPC{X: bC.Addr, W: bW.Addr, Dst: bDot.Addr, Count: T, Cols: D}
		dispatch("PrefillDotRowF16XSigmoid", 128, T, 1, 1, unsafe.Pointer(&dpc), int(unsafe.Sizeof(dpc)))

		gotDot := bDot.F32Slice()
		maxDiff := 0.0
		for tok := 0; tok < T; tok++ {
			var acc float64
			for d := 0; d < D; d++ {
				av := float64(a[tok*D+d])
				bv := float64(b[tok*D+d])
				swi := (av / (1.0 + math.Exp(-av))) * bv
				acc += swi * float64(w[d])
			}
			want := 1.0 / (1.0 + math.Exp(-acc))
			if diff := math.Abs(float64(gotDot[tok]) - want); diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > 1e-3 {
			t.Fatalf("SwiGLUF16+DotRowF16XSigmoid maxDiff=%g > 1e-3", maxDiff)
		}
		t.Logf("PrefillSwiGLUF16 + PrefillDotRowF16XSigmoid PASS: maxDiff=%.6f", maxDiff)
	})

	// --- 4. FusedHCDownInjectSingleRead vs FusedHCDownInjectSmallT ---
	t.Run("FusedHCDownInject_SingleRead_vs_SmallT", func(t *testing.T) {
		const M, N, K = 32, 324, 256
		xF16 := make([]uint16, M*K)
		wF16 := make([]uint16, N*K)
		xF32 := make([]float32, M*K)
		wF32 := make([]float32, N*K)
		for i := range xF16 {
			v := (rng.Float32()*2 - 1) * 0.5
			xF16[i] = f32ToF16Bits(v)
			xF32[i] = f16BitsToF32(xF16[i])
		}
		for i := range wF16 {
			v := (rng.Float32()*2 - 1) * 0.25
			wF16[i] = f32ToF16Bits(v)
			wF32[i] = f16BitsToF32(wF16[i])
		}
		bX, _ := ctx.AllocHostFine(uint64(len(xF16) * 2))
		defer bX.Free()
		bW, _ := ctx.AllocHostFine(uint64(len(wF16) * 2))
		defer bW.Free()
		bY1, _ := ctx.AllocHostFine(uint64(M * 320 * 2))
		defer bY1.Free()
		bI1, _ := ctx.AllocHostFine(uint64(M * 4 * 4))
		defer bI1.Free()
		bY2, _ := ctx.AllocHostFine(uint64(M * 320 * 2))
		defer bY2.Free()
		bI2, _ := ctx.AllocHostFine(uint64(M * 4 * 4))
		defer bI2.Free()
		copy(unsafe.Slice((*uint16)(bX.Ptr), len(xF16)), xF16)
		copy(unsafe.Slice((*uint16)(bW.Ptr), len(wF16)), wF16)

		pc1 := PrefillGemmF16XPushConst{XAddr: bX.Addr, WAddr: bW.Addr, YAddr: bY1.Addr, Y2Addr: bI1.Addr, M: M, N: N, K: K, Flags: 8}
		dispatch("FusedHCDownInjectSingleRead", 384, (M+47)/48, 1, 1, unsafe.Pointer(&pc1), int(unsafe.Sizeof(pc1)))

		pc2 := PrefillGemmF16XPushConst{XAddr: bX.Addr, WAddr: bW.Addr, YAddr: bY2.Addr, Y2Addr: bI2.Addr, M: M, N: N, K: K, Flags: 8}
		dispatch("FusedHCDownInjectSmallT", 128, (M+15)/16, 21, 1, unsafe.Pointer(&pc2), int(unsafe.Sizeof(pc2)))

		gotY1 := unsafe.Slice((*uint16)(bY1.Ptr), M*320)
		gotI1 := bI1.F32Slice()
		gotY2 := unsafe.Slice((*uint16)(bY2.Ptr), M*320)
		gotI2 := bI2.F32Slice()
		maxDown1, maxDown2, maxInj1, maxInj2 := 0.0, 0.0, 0.0, 0.0
		for m := 0; m < M; m++ {
			for n := 0; n < 324; n++ {
				var dot float64
				for k := 0; k < K; k++ {
					dot += float64(xF32[m*K+k]) * float64(wF32[n*K+k])
				}
				if n < 320 {
					x4 := dot * 0.25
					want := x4 / (1.0 + math.Exp(-x4))
					d1 := math.Abs(float64(f16BitsToF32(gotY1[m*320+n])) - want)
					d2 := math.Abs(float64(f16BitsToF32(gotY2[m*320+n])) - want)
					if d1 > maxDown1 {
						maxDown1 = d1
					}
					if d2 > maxDown2 {
						maxDown2 = d2
					}
				} else {
					j := n - 320
					d1 := math.Abs(float64(gotI1[m*4+j]) - dot)
					d2 := math.Abs(float64(gotI2[m*4+j]) - dot)
					if d1 > maxInj1 {
						maxInj1 = d1
					}
					if d2 > maxInj2 {
						maxInj2 = d2
					}
				}
			}
		}
		if maxDown1 > 5e-3 || maxDown2 > 5e-3 || maxInj1 > 1e-3 || maxInj2 > 1e-3 {
			t.Fatalf("FusedHCDownInject diff too large: down=(%g,%g) inj=(%g,%g)", maxDown1, maxDown2, maxInj1, maxInj2)
		}
		t.Logf("FusedHCDownInject PASS: SingleRead(down=%.5f inj=%.6f) SmallT(down=%.5f inj=%.6f)", maxDown1, maxInj1, maxDown2, maxInj2)
	})

	// --- 5. PrefillGDNConvL2F16 + PrefillGDNConvHistUpdate ---
	t.Run("PrefillGDNConvL2F16_and_HistUpdate", func(t *testing.T) {
		const T = 8
		const C = 10240
		inF16 := make([]uint16, T*C)
		inF32 := make([]float32, T*C)
		hist := make([]float32, 3*C)
		wt := make([]float32, C*4)
		for i := range inF16 {
			v := (rng.Float32()*2 - 1) * 0.5
			inF16[i] = f32ToF16Bits(v)
			inF32[i] = f16BitsToF32(inF16[i])
		}
		for i := range hist {
			hist[i] = (rng.Float32()*2 - 1) * 0.5
		}
		for i := range wt {
			wt[i] = (rng.Float32()*2 - 1) * 0.25
		}
		bIn, _ := ctx.AllocHostFine(uint64(len(inF16) * 2))
		defer bIn.Free()
		bOut, _ := ctx.AllocHostFine(uint64(len(inF16) * 2))
		defer bOut.Free()
		bHist, _ := ctx.AllocHostFine(uint64(len(hist) * 4))
		defer bHist.Free()
		bWt, _ := ctx.AllocHostFine(uint64(len(wt) * 4))
		defer bWt.Free()
		copy(unsafe.Slice((*uint16)(bIn.Ptr), len(inF16)), inF16)
		copy(bHist.F32Slice(), hist)
		copy(bWt.F32Slice(), wt)

		pc := PrefillGDNConvPushConst{QKVInAddr: bIn.Addr, QKVOutAddr: bOut.Addr, HistAddr: bHist.Addr, WeightAddr: bWt.Addr, T: T, Pad: 3}
		dispatch("PrefillGDNConvL2F16", 128, 80, (T+63)/64, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))
		dispatch("PrefillGDNConvHistUpdate", 128, 80, 1, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))

		gotOut := unsafe.Slice((*uint16)(bOut.Ptr), T*C)
		gotHist := bHist.F32Slice()
		maxConvErr := 0.0
		for tok := 0; tok < T; tok++ {
			for h := 0; h < 80; h++ {
				var vals [128]float64
				var sq float64
				for d := 0; d < 128; d++ {
					ch := h*128 + d
					var acc float64
					for tap := 0; tap < 4; tap++ {
						pos := tok + tap
						var tv float64
						if pos < 3 {
							tv = float64(hist[pos*C+ch])
						} else {
							tv = float64(inF32[(pos-3)*C+ch])
						}
						acc += tv * float64(wt[ch*4+tap])
					}
					v := acc / (1.0 + math.Exp(-acc))
					vals[d] = v
					sq += v * v
				}
				inv := 1.0
				if h < 32 {
					inv = 1.0 / math.Sqrt(sq+1e-6)
				}
				for d := 0; d < 128; d++ {
					ch := h*128 + d
					want := vals[d] * inv
					got := float64(f16BitsToF32(gotOut[tok*C+ch]))
					if diff := math.Abs(got - want); diff > maxConvErr {
						maxConvErr = diff
					}
				}
			}
		}
		maxHistErr := 0.0
		for j := 0; j < 3; j++ {
			for ch := 0; ch < C; ch++ {
				want := inF32[(T-3+j)*C+ch]
				if diff := math.Abs(float64(gotHist[j*C+ch] - want)); diff > maxHistErr {
					maxHistErr = diff
				}
			}
		}
		if maxConvErr > 3e-3 || maxHistErr > 1e-6 {
			t.Fatalf("GDNConvL2F16/HistUpdate err: conv=%g hist=%g", maxConvErr, maxHistErr)
		}
		t.Logf("PrefillGDNConvL2F16 + HistUpdate PASS: maxConvErr=%.6f maxHistErr=%.7f", maxConvErr, maxHistErr)
	})

	// --- 6. Full 3-stage Chunkwise Parallel WY GDN ---
	t.Run("GDNChunk_3Stage_F16_and_S8", func(t *testing.T) {
		const T = 70
		const nChunks = (T + 63) / 64
		const nHeads = 48
		qkvF16 := make([]uint16, T*10240)
		qkvF32 := make([]float32, T*10240)
		for tok := 0; tok < T; tok++ {
			for h := 0; h < 32; h++ {
				var sq float64
				tmp := make([]float64, 128)
				for d := 0; d < 128; d++ {
					tmp[d] = rng.NormFloat64()
					sq += tmp[d] * tmp[d]
				}
				inv := 1.0 / math.Sqrt(sq+1e-6)
				for d := 0; d < 128; d++ {
					idx := tok*10240 + h*128 + d
					qkvF16[idx] = f32ToF16Bits(float32(tmp[d] * inv))
					qkvF32[idx] = f16BitsToF32(qkvF16[idx])
				}
			}
			for h := 32; h < 80; h++ {
				for d := 0; d < 128; d++ {
					idx := tok*10240 + h*128 + d
					qkvF16[idx] = f32ToF16Bits(float32(rng.NormFloat64() * 0.25))
					qkvF32[idx] = f16BitsToF32(qkvF16[idx])
				}
			}
		}
		alpha := make([]float32, T*nHeads)
		beta := make([]float32, T*nHeads)
		dtBias := make([]float32, nHeads)
		ssmA := make([]float32, nHeads)
		normW := make([]float32, 128)
		zBuf := make([]float32, T*6144)
		for i := range alpha {
			alpha[i] = float32(rng.NormFloat64() * 0.5)
			beta[i] = float32(rng.NormFloat64() * 0.5)
		}
		for i := range dtBias {
			dtBias[i] = -1.0
			ssmA[i] = -0.2
		}
		for i := range normW {
			normW[i] = 0.8 + 0.4*rng.Float32()
		}
		for i := range zBuf {
			zBuf[i] = float32(rng.NormFloat64() * 0.5)
		}

		bQKV, _ := ctx.AllocHostFine(uint64(len(qkvF16) * 2))
		defer bQKV.Free()
		bAlpha, _ := ctx.AllocHostFine(uint64(len(alpha) * 4))
		defer bAlpha.Free()
		bBeta, _ := ctx.AllocHostFine(uint64(len(beta) * 4))
		defer bBeta.Free()
		bDt, _ := ctx.AllocHostFine(uint64(len(dtBias) * 4))
		defer bDt.Free()
		bA, _ := ctx.AllocHostFine(uint64(len(ssmA) * 4))
		defer bA.Free()
		bW, _ := ctx.AllocHostFine(uint64(nHeads * nChunks * 64 * 128 * 2))
		defer bW.Free()
		bU, _ := ctx.AllocHostFine(uint64(nHeads * nChunks * 64 * 128 * 2))
		defer bU.Free()
		bState, _ := ctx.AllocHostFine(uint64(nHeads * 128 * 128 * 4))
		defer bState.Free()
		bSHist, _ := ctx.AllocHostFine(uint64(nHeads * nChunks * 128 * 128 * 2))
		defer bSHist.Free()
		bZ, _ := ctx.AllocHostFine(uint64(len(zBuf) * 4))
		defer bZ.Free()
		bNW, _ := ctx.AllocHostFine(uint64(128 * 4))
		defer bNW.Free()
		bOutF16, _ := ctx.AllocHostFine(uint64(T * 6144 * 2))
		defer bOutF16.Free()
		bOutS8, _ := ctx.AllocHostFine(uint64(T * 6144))
		defer bOutS8.Free()
		bOutSc, _ := ctx.AllocHostFine(uint64(T * 24 * 4))
		defer bOutSc.Free()

		copy(unsafe.Slice((*uint16)(bQKV.Ptr), len(qkvF16)), qkvF16)
		copy(bAlpha.F32Slice(), alpha)
		copy(bBeta.F32Slice(), beta)
		copy(bDt.F32Slice(), dtBias)
		copy(bA.F32Slice(), ssmA)
		clear(bState.F32Slice())
		copy(bZ.F32Slice(), zBuf)
		copy(bNW.F32Slice(), normW)

		pc := GDNChunkPushConst{
			QKVAddr: bQKV.Addr, AlphaAddr: bAlpha.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDt.Addr, SSMAAddr: bA.Addr, WAddr: bW.Addr, UAddr: bU.Addr,
			StateAddr: bState.Addr, StateHistAddr: bSHist.Addr, ZOutAddr: bZ.Addr,
			NormWAddr: bNW.Addr, T: T, NChunks: nChunks, Pad0: 3,
		}
		dispatch("GDNChunkPrepF16", 256, nHeads, nChunks, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))
		dispatch("GDNChunkStateF16", 128, nHeads, 4, 1, unsafe.Pointer(&pc), int(unsafe.Sizeof(pc)))

		pcF16 := pc
		pcF16.WAddr = bOutF16.Addr
		dispatch("GDNChunkOutNormF16", 256, nHeads, nChunks, 1, unsafe.Pointer(&pcF16), int(unsafe.Sizeof(pcF16)))

		pcS8 := pc
		pcS8.WAddr = bOutS8.Addr
		pcS8.BetaAddr = bOutSc.Addr
		dispatch("GDNChunkOutNormS8", 256, 24, nChunks, 1, unsafe.Pointer(&pcS8), int(unsafe.Sizeof(pcS8)))

		gotState := bState.F32Slice()
		gotOutF16 := unsafe.Slice((*uint16)(bOutF16.Ptr), T*6144)
		gotOutS8 := unsafe.Slice((*int8)(bOutS8.Ptr), T*6144)
		gotOutSc := bOutSc.F32Slice()
		maxOutErr, maxS8Err, maxStErr := 0.0, 0.0, 0.0
		invSqrt128 := 1.0 / math.Sqrt(128.0)
		for _, h := range []int{0, 1, 17} {
			gIdx := h & 15
			S := make([]float64, 128*128)
			for tok := 0; tok < T; tok++ {
				aRaw := float64(alpha[tok*nHeads+h] + dtBias[h])
				sp := aRaw
				if aRaw <= 20 {
					sp = math.Log(1.0 + math.Exp(aRaw))
				}
				dec := math.Exp(float64(ssmA[h]) * sp)
				bet := 1.0 / (1.0 + math.Exp(-float64(beta[tok*nHeads+h])))
				qOff := tok*10240 + gIdx*128
				kOff := tok*10240 + 2048 + gIdx*128
				vOff := tok*10240 + 4096 + h*128
				var o [128]float64
				var sq float64
				for vi := 0; vi < 128; vi++ {
					var kv float64
					for ki := 0; ki < 128; ki++ {
						S[ki*128+vi] *= dec
						kv += S[ki*128+vi] * float64(qkvF32[kOff+ki])
					}
					delta := (float64(qkvF32[vOff+vi]) - kv) * bet
					var ov float64
					for ki := 0; ki < 128; ki++ {
						S[ki*128+vi] += float64(qkvF32[kOff+ki]) * delta
						ov += S[ki*128+vi] * float64(qkvF32[qOff+ki])
					}
					o[vi] = ov * invSqrt128
					sq += o[vi] * o[vi]
				}
				invRMS := 1.0 / math.Sqrt(sq/128.0+1e-6)
				for vi := 0; vi < 128; vi++ {
					idx := tok*6144 + h*128 + vi
					want := o[vi] * invRMS * float64(normW[vi]) / (1.0 + math.Exp(-float64(zBuf[idx])))
					gotF16 := float64(f16BitsToF32(gotOutF16[idx]))
					gotS8 := float64(gotOutS8[idx]) * float64(gotOutSc[tok*24+h/2])
					if d := math.Abs(gotF16 - want); d > maxOutErr {
						maxOutErr = d
					}
					if d := math.Abs(gotS8 - gotF16); d > maxS8Err {
						if maxS8Err < 0.05 && d >= 0.05 {
							t.Logf("first S8 mismatch tok=%d h=%d vi=%d: gotS8=%d sc=%g prod=%g wantF16=%g",
								tok, h, vi, gotOutS8[idx], gotOutSc[tok*24+h/2], gotS8, gotF16)
						}
						maxS8Err = d
					}
				}
			}
			for i := 0; i < 128*128; i++ {
				if d := math.Abs(float64(gotState[h*16384+i]) - S[i]); d > maxStErr {
					maxStErr = d
				}
			}
		}
		if maxOutErr > 1e-2 || maxS8Err > 2e-2 || maxStErr > 1e-2 {
			t.Fatalf("GDNChunk 3-stage diff too large: outF16=%g s8=%g state=%g", maxOutErr, maxS8Err, maxStErr)
		}
		t.Logf("GDNChunk 3-stage PASS: maxOutF16Err=%.5f maxOutS8vsF16=%.5f maxStateErr=%.5f", maxOutErr, maxS8Err, maxStErr)
	})
}
