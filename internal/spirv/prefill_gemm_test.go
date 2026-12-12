package spirv

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillCoopGemmR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	uploadF32 := func(src []float32) *vk.Buffer {
		bytes := uint64(len(src) * 4)
		stg, _ := ctx.CreateBuffer(bytes, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		defer ctx.DestroyBuffer(stg)
		p, _ := ctx.MapBuffer(stg)
		copy(unsafe.Slice((*float32)(p), len(src)), src)
		dev := allocDev(bytes)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, bytes)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}
	readF32 := func(dev *vk.Buffer, n int) []float32 {
		bytes := uint64(n * 4)
		stg, _ := ctx.CreateBuffer(bytes, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		defer ctx.DestroyBuffer(stg)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, bytes)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		p, _ := ctx.MapBuffer(stg)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}

	t.Run("CompileAllPrefillGemmAndDequant", func(t *testing.T) {
		for _, fn := range []struct {
			name string
			spv  []uint32
			pcSz uint32
		}{
			{"QuantPerRowInt8", QuantizePerRowInt8Shader(), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"QuantPer256Int8", QuantizePer256BlockInt8Shader(), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"QuantPerTokFP8", QuantizePerTokenFP8Shader(), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"DequantQ8PerRow", DequantQ8_0SoAToInt8Shader(false), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"DequantQ8Per256", DequantQ8_0SoAToInt8Shader(true), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"DequantQ6KPerRow", DequantQ6_KToInt8Shader(false), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"DequantQ6KPer256", DequantQ6_KToInt8Shader(true), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"DequantBF16ToI8", DequantBF16ToInt8Shader(), uint32(unsafe.Sizeof(QuantPushConst{}))},
			{"GemmS8PerRow", GemmS8CoopShader(false), uint32(unsafe.Sizeof(PrefillGemmPushConst{}))},
			{"GemmS8Per256", GemmS8CoopShader(true), uint32(unsafe.Sizeof(PrefillGemmPushConst{}))},
			{"GemmFP8", GemmFP8CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{}))},
			{"GemmBF16", GemmBF16CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{}))},
			{"GemmBF16F32W", GemmBF16CoopF32WShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{}))},
			{"GatherRowsFP8", GatherRowsFP8Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{}))},
			{"SwiGLUQuantFP8", SwiGLUQuantFP8Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{}))},
			{"ScatterWeightedAdd", ScatterWeightedAddShader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{}))},
			{"ScaleBySigmoidDot", ScaleBySigmoidDotShader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{}))},
			{"DotRowF32Batch", DotRowF32BatchShader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{}))},
		} {
			p, err := ctx.CreateComputePipeline(fn.spv, fn.pcSz, 32)
			if err != nil {
				t.Fatalf("compile %s: %v", fn.name, err)
			}
			ctx.DestroyComputePipeline(p)
		}
		for _, typ := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
			p, err := ctx.CreateComputePipeline(DequantExpertToFP8Shader(typ), uint32(unsafe.Sizeof(DequantExpertPushConst{})), 32)
			if err != nil {
				t.Fatalf("compile DequantExpertToFP8(%s): %v", typ, err)
			}
			ctx.DestroyComputePipeline(p)
		}
	})

	t.Run("INT8_PerRow_GEMM_AccuracyAndTOPS", func(t *testing.T) {
		pQuant, err := ctx.CreateComputePipeline(QuantizePerRowInt8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pQuant)
		pGemm, err := ctx.CreateComputePipeline(GemmS8CoopShader(false), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pGemm)

		const M, N, K = 4096, 2560, 2560
		xH := make([]float32, M*K)
		wH := make([]float32, N*K)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.013)) * 0.5
		}
		for i := range wH {
			wH[i] = float32(math.Cos(float64(i)*0.017)) * 0.5
		}
		xF := uploadF32(xH)
		defer ctx.DestroyBuffer(xF)
		wF := uploadF32(wH)
		defer ctx.DestroyBuffer(wF)

		xI8 := allocDev(M * K)
		defer ctx.DestroyBuffer(xI8)
		xSc := allocDev(M * 4)
		defer ctx.DestroyBuffer(xSc)
		wI8 := allocDev(N * K)
		defer ctx.DestroyBuffer(wI8)
		wSc := allocDev(N * 4)
		defer ctx.DestroyBuffer(wSc)
		yBuf := allocDev(M * N * 4)
		defer ctx.DestroyBuffer(yBuf)

		pcQX := QuantPushConst{SrcAddr: xF.BDA, DstAddr: xI8.BDA, ScaleAddr: xSc.BDA, Rows: M, Cols: K}
		pcQW := QuantPushConst{SrcAddr: wF.BDA, DstAddr: wI8.BDA, ScaleAddr: wSc.BDA, Rows: N, Cols: K}
		pcG := PrefillGemmPushConst{
			XAddr: xI8.BDA, WAddr: wI8.BDA, YAddr: yBuf.BDA,
			XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA,
			M: M, N: N, K: K, Scale: 1.0, Flags: 0,
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), M, 1, 1)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), N, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// Verify accuracy on sample elements (cosine similarity & max diff vs FP64 reference)
		yGot := readF32(yBuf, 16*N)
		var dotRefGot, normRef, normGot, maxDiff, ref0 float64
		for m := 0; m < 16; m++ {
			for n := 0; n < 16; n++ {
				var ref float64
				for k := 0; k < K; k++ {
					ref += float64(xH[m*K+k]) * float64(wH[n*K+k])
				}
				if m == 0 && n == 0 {
					ref0 = ref
				}
				got := float64(yGot[m*N+n])
				dotRefGot += ref * got
				normRef += ref * ref
				normGot += got * got
				if d := math.Abs(got - ref); d > maxDiff {
					maxDiff = d
				}
			}
		}
		cosSim := dotRefGot / (math.Sqrt(normRef) * math.Sqrt(normGot))
		if cosSim < 0.999 {
			t.Fatalf("INT8 GEMM accuracy error: cosSim=%.6f maxDiff=%.4f (got0=%.4f ref0=%.4f)", cosSim, maxDiff, yGot[0], ref0)
		}

		// Benchmark pure INT8 GEMM TOPS!
		// Warmup GPU boost clocks (40 dispatches)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for it := 0; it < 40; it++ {
			ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		const iters = 30
		t0 := time.Now()
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for it := 0; it < iters; it++ {
			ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		dt := time.Since(t0).Seconds() / float64(iters)
		tops := (2.0 * float64(M) * float64(N) * float64(K)) / dt / 1e12
		t.Logf("INT8 PerRow GEMM [%dx%dx%d]: %.3f ms -> %.1f TOPS (cosSim=%.6f maxDiff=%.4f got0=%.4f ref0=%.4f)", M, N, K, dt*1000, tops, cosSim, maxDiff, yGot[0], ref0)
	})

	t.Run("FP8_E4M3_GEMM_AccuracyAndTFLOPS", func(t *testing.T) {
		pQuant, err := ctx.CreateComputePipeline(QuantizePerTokenFP8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pQuant)
		pGemm, err := ctx.CreateComputePipeline(GemmFP8CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pGemm)

		const M, N, K = 4096, 2560, 2560
		xH := make([]float32, M*K)
		wH := make([]float32, N*K)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.011)) * 0.5
		}
		for i := range wH {
			wH[i] = float32(math.Cos(float64(i)*0.019)) * 0.5
		}
		xF := uploadF32(xH)
		defer ctx.DestroyBuffer(xF)
		wF := uploadF32(wH)
		defer ctx.DestroyBuffer(wF)

		x8 := allocDev(M * K)
		defer ctx.DestroyBuffer(x8)
		xSc := allocDev(M * 4)
		defer ctx.DestroyBuffer(xSc)
		w8 := allocDev(N * K)
		defer ctx.DestroyBuffer(w8)
		wSc := allocDev(N * 4)
		defer ctx.DestroyBuffer(wSc)
		yBuf := allocDev(M * N * 4)
		defer ctx.DestroyBuffer(yBuf)

		pcQX := QuantPushConst{SrcAddr: xF.BDA, DstAddr: x8.BDA, ScaleAddr: xSc.BDA, Rows: M, Cols: K}
		pcQW := QuantPushConst{SrcAddr: wF.BDA, DstAddr: w8.BDA, ScaleAddr: wSc.BDA, Rows: N, Cols: K}
		pcG := PrefillGemmPushConst{
			XAddr: x8.BDA, WAddr: w8.BDA, YAddr: yBuf.BDA,
			XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA,
			M: M, N: N, K: K, Scale: 1.0, Flags: 0,
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), M, 1, 1)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), N, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		yGot := readF32(yBuf, 16*N)
		var dotRefGot, normRef, normGot, maxDiff, ref0 float64
		for m := 0; m < 16; m++ {
			for n := 0; n < 16; n++ {
				var ref float64
				for k := 0; k < K; k++ {
					ref += float64(xH[m*K+k]) * float64(wH[n*K+k])
				}
				if m == 0 && n == 0 {
					ref0 = ref
				}
				got := float64(yGot[m*N+n])
				dotRefGot += ref * got
				normRef += ref * ref
				normGot += got * got
				if d := math.Abs(got - ref); d > maxDiff {
					maxDiff = d
				}
			}
		}
		cosSim := dotRefGot / (math.Sqrt(normRef) * math.Sqrt(normGot))
		if cosSim < 0.99 {
			t.Fatalf("FP8 GEMM accuracy error: cosSim=%.6f maxDiff=%.4f (got0=%.4f ref0=%.4f)", cosSim, maxDiff, yGot[0], ref0)
		}

		// Warmup GPU boost clocks (40 dispatches)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for it := 0; it < 40; it++ {
			ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		const iters = 30
		t0 := time.Now()
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for it := 0; it < iters; it++ {
			ctx.CmdBindDispatch(cb, pGemm, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+63)/64, (M+63)/64, 1)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		dt := time.Since(t0).Seconds() / float64(iters)
		tflops := (2.0 * float64(M) * float64(N) * float64(K)) / dt / 1e12
		t.Logf("FP8 E4M3 GEMM [%dx%dx%d]: %.3f ms -> %.1f TFLOPS (cosSim=%.6f maxDiff=%.4f got0=%.4f ref0=%.4f)", M, N, K, dt*1000, tflops, cosSim, maxDiff, yGot[0], ref0)
	})

	t.Run("FP16_GEMM_AccuracyAndTFLOPS", func(t *testing.T) {
		pFP16, err := ctx.CreateComputePipeline(GemmFP16CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile GemmFP16Coop: %v", err)
		}
		defer ctx.DestroyComputePipeline(pFP16)
		for _, shp := range [][3]uint32{{4096, 2560, 2560}, {2048, 10240, 2560}, {384, 640, 2560}} {
			M, N, K := shp[0], shp[1], shp[2]
			xDev := allocDev(uint64(M) * uint64(K) * 4)
			wDev := allocDev(uint64(N) * uint64(K) * 2)
			yDev := allocDev(uint64(M) * uint64(N) * 4)
			pc := PrefillGemmPushConst{XAddr: xDev.BDA, WAddr: wDev.BDA, YAddr: yDev.BDA, M: M, N: N, K: K, Scale: 1.0}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pFP16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+63)/64, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			const iters = 10
			t0 := time.Now()
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for it := 0; it < iters; it++ {
				ctx.CmdBindDispatch(cb, pFP16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+63)/64, 1)
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			dt := time.Since(t0).Seconds() / float64(iters)
			tflops := (2.0 * float64(M) * float64(N) * float64(K)) / dt / 1e12
			t.Logf("FP16 Coop GEMM [%dx%dx%d]: %.3f ms -> %.1f TFLOPS", M, N, K, dt*1000, tflops)
			ctx.DestroyBuffer(xDev)
			ctx.DestroyBuffer(wDev)
			ctx.DestroyBuffer(yDev)
		}
	})

	t.Run("MoEBucketHelperOps_R9700", func(t *testing.T) {
		pQuantFP8, err := ctx.CreateComputePipeline(QuantizePerTokenFP8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pQuantFP8)
		pGather, err := ctx.CreateComputePipeline(GatherRowsFP8Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pGather)
		pSwiGLU, err := ctx.CreateComputePipeline(SwiGLUQuantFP8Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pSwiGLU)
		pScatter, err := ctx.CreateComputePipeline(ScatterWeightedAddShader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pScatter)
		pScaleSh, err := ctx.CreateComputePipeline(ScaleBySigmoidDotShader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pScaleSh)
		pGemmFP8, err := ctx.CreateComputePipeline(GemmFP8CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pGemmFP8)

		const T, D, H = 32, 256, 128
		const B = 8
		xH := make([]float32, T*D)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.031)) * 0.6
		}
		wGateH := make([]float32, H*D)
		wUpH := make([]float32, H*D)
		wDownH := make([]float32, D*H)
		for i := range wGateH {
			wGateH[i] = float32(math.Cos(float64(i)*0.019)) * 0.4
			wUpH[i] = float32(math.Sin(float64(i)*0.023)) * 0.4
		}
		for i := range wDownH {
			wDownH[i] = float32(math.Cos(float64(i)*0.029)) * 0.3
		}
		idxH := []uint32{2, 5, 7, 11, 15, 19, 23, 30}
		wtH := []float32{0.35, 0.25, 0.5, 0.15, 0.4, 0.6, 0.2, 0.45}
		shDotH := make([]float32, T)
		prevInitH := make([]float32, T*D)
		for i := 0; i < T; i++ {
			shDotH[i] = float32(i-16) * 0.1
			for d := 0; d < D; d++ {
				prevInitH[i*D+d] = float32(math.Sin(float64(i*D+d)*0.01)) * 0.25
			}
		}

		xF := uploadF32(xH)
		defer ctx.DestroyBuffer(xF)
		wGF := uploadF32(wGateH)
		defer ctx.DestroyBuffer(wGF)
		wUF := uploadF32(wUpH)
		defer ctx.DestroyBuffer(wUF)
		wDF := uploadF32(wDownH)
		defer ctx.DestroyBuffer(wDF)
		prevBuf := uploadF32(prevInitH)
		defer ctx.DestroyBuffer(prevBuf)
		shDotBuf := uploadF32(shDotH)
		defer ctx.DestroyBuffer(shDotBuf)
		wtBuf := uploadF32(wtH)
		defer ctx.DestroyBuffer(wtBuf)

		// Upload idxH
		idxStg, _ := ctx.CreateBuffer(uint64(len(idxH)*4), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		defer ctx.DestroyBuffer(idxStg)
		pIdx, _ := ctx.MapBuffer(idxStg)
		copy(unsafe.Slice((*uint32)(pIdx), len(idxH)), idxH)
		idxBuf := allocDev(uint64(len(idxH) * 4))
		defer ctx.DestroyBuffer(idxBuf)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, idxStg, 0, idxBuf, 0, uint64(len(idxH)*4))
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)

		x8 := allocDev(T * D)
		defer ctx.DestroyBuffer(x8)
		xSc := allocDev(T * 4)
		defer ctx.DestroyBuffer(xSc)
		g8 := allocDev(B * D)
		defer ctx.DestroyBuffer(g8)
		gSc := allocDev(B * 4)
		defer ctx.DestroyBuffer(gSc)
		wG8 := allocDev(H * D)
		defer ctx.DestroyBuffer(wG8)
		wGSc := allocDev(H * 4)
		defer ctx.DestroyBuffer(wGSc)
		wU8 := allocDev(H * D)
		defer ctx.DestroyBuffer(wU8)
		wUSc := allocDev(H * 4)
		defer ctx.DestroyBuffer(wUSc)
		wD8 := allocDev(D * H)
		defer ctx.DestroyBuffer(wD8)
		wDSc := allocDev(D * 4)
		defer ctx.DestroyBuffer(wDSc)
		gateOut := allocDev(B * H * 4)
		defer ctx.DestroyBuffer(gateOut)
		upOut := allocDev(B * H * 4)
		defer ctx.DestroyBuffer(upOut)
		hid8 := allocDev(B * H)
		defer ctx.DestroyBuffer(hid8)
		hidSc := allocDev(B * 4)
		defer ctx.DestroyBuffer(hidSc)
		expOut := allocDev(B * D * 4)
		defer ctx.DestroyBuffer(expOut)

		pcQX := QuantPushConst{SrcAddr: xF.BDA, DstAddr: x8.BDA, ScaleAddr: xSc.BDA, Rows: T, Cols: D}
		pcQWG := QuantPushConst{SrcAddr: wGF.BDA, DstAddr: wG8.BDA, ScaleAddr: wGSc.BDA, Rows: H, Cols: D}
		pcQWU := QuantPushConst{SrcAddr: wUF.BDA, DstAddr: wU8.BDA, ScaleAddr: wUSc.BDA, Rows: H, Cols: D}
		pcQWD := QuantPushConst{SrcAddr: wDF.BDA, DstAddr: wD8.BDA, ScaleAddr: wDSc.BDA, Rows: D, Cols: H}
		pcScaleSh := MoEBucketOpPushConst{SrcAddr: prevBuf.BDA, Src2Addr: shDotBuf.BDA, Count: T, Cols: D}
		pcGather := MoEBucketOpPushConst{SrcAddr: x8.BDA, Src2Addr: xSc.BDA, DstAddr: g8.BDA, Dst2Addr: gSc.BDA, IdxAddr: idxBuf.BDA, Count: B, Cols: D}
		pcGate := PrefillGemmPushConst{XAddr: g8.BDA, WAddr: wG8.BDA, YAddr: gateOut.BDA, XScaleAddr: gSc.BDA, WScaleAddr: wGSc.BDA, M: B, N: H, K: D, Scale: 1.0}
		pcUp := PrefillGemmPushConst{XAddr: g8.BDA, WAddr: wU8.BDA, YAddr: upOut.BDA, XScaleAddr: gSc.BDA, WScaleAddr: wUSc.BDA, M: B, N: H, K: D, Scale: 1.0}
		pcSwi := MoEBucketOpPushConst{SrcAddr: gateOut.BDA, Src2Addr: upOut.BDA, DstAddr: hid8.BDA, Dst2Addr: hidSc.BDA, Count: B, Cols: H}
		pcDown := PrefillGemmPushConst{XAddr: hid8.BDA, WAddr: wD8.BDA, YAddr: expOut.BDA, XScaleAddr: hidSc.BDA, WScaleAddr: wDSc.BDA, M: B, N: D, K: H, Scale: 1.0}
		pcScat := MoEBucketOpPushConst{SrcAddr: expOut.BDA, Src2Addr: idxBuf.BDA, DstAddr: prevBuf.BDA, Dst2Addr: wtBuf.BDA, Count: B, Cols: D}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQuantFP8, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), T, 1, 1)
		ctx.CmdBindDispatch(cb, pQuantFP8, unsafe.Pointer(&pcQWG), uint32(unsafe.Sizeof(pcQWG)), H, 1, 1)
		ctx.CmdBindDispatch(cb, pQuantFP8, unsafe.Pointer(&pcQWU), uint32(unsafe.Sizeof(pcQWU)), H, 1, 1)
		ctx.CmdBindDispatch(cb, pQuantFP8, unsafe.Pointer(&pcQWD), uint32(unsafe.Sizeof(pcQWD)), D, 1, 1)
		ctx.CmdBindDispatch(cb, pScaleSh, unsafe.Pointer(&pcScaleSh), uint32(unsafe.Sizeof(pcScaleSh)), (D+127)/128, T, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGather, unsafe.Pointer(&pcGather), uint32(unsafe.Sizeof(pcGather)), B, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGemmFP8, unsafe.Pointer(&pcGate), uint32(unsafe.Sizeof(pcGate)), (H+63)/64, (B+63)/64, 1)
		ctx.CmdBindDispatch(cb, pGemmFP8, unsafe.Pointer(&pcUp), uint32(unsafe.Sizeof(pcUp)), (H+63)/64, (B+63)/64, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pSwiGLU, unsafe.Pointer(&pcSwi), uint32(unsafe.Sizeof(pcSwi)), B, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGemmFP8, unsafe.Pointer(&pcDown), uint32(unsafe.Sizeof(pcDown)), (D+63)/64, (B+63)/64, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pScatter, unsafe.Pointer(&pcScat), uint32(unsafe.Sizeof(pcScat)), (D+127)/128, B, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		gotPrev := readF32(prevBuf, T*D)
		// Compute FP64 reference
		refPrev := make([]float64, T*D)
		for ti := 0; ti < T; ti++ {
			sg := 1.0 / (1.0 + math.Exp(-float64(shDotH[ti])))
			for d := 0; d < D; d++ {
				refPrev[ti*D+d] = float64(prevInitH[ti*D+d]) * sg
			}
		}
		for bi := 0; bi < B; bi++ {
			tok := int(idxH[bi])
			wt := float64(wtH[bi])
			hid := make([]float64, H)
			for h := 0; h < H; h++ {
				var g, u float64
				for d := 0; d < D; d++ {
					xv := float64(xH[tok*D+d])
					g += xv * float64(wGateH[h*D+d])
					u += xv * float64(wUpH[h*D+d])
				}
				silu := g / (1.0 + math.Exp(-g))
				hid[h] = silu * u
			}
			for d := 0; d < D; d++ {
				var o float64
				for h := 0; h < H; h++ {
					o += hid[h] * float64(wDownH[d*H+h])
				}
				refPrev[tok*D+d] += wt * o
			}
		}
		var dot, nRef, nGot, maxDiff, maxRef float64
		for i := range gotPrev {
			if math.IsNaN(float64(gotPrev[i])) || math.IsInf(float64(gotPrev[i]), 0) {
				t.Fatalf("NaN/Inf at %d", i)
			}
			r, g := refPrev[i], float64(gotPrev[i])
			dot += r * g
			nRef += r * r
			nGot += g * g
			if a := math.Abs(r); a > maxRef {
				maxRef = a
			}
			if d := math.Abs(r - g); d > maxDiff {
				maxDiff = d
			}
		}
		cosSim := dot / (math.Sqrt(nRef) * math.Sqrt(nGot))
		t.Logf("MoE bucket pipeline (ScaleSh+Gather+FP8Gate/Up+SwiGLUQuantFP8+FP8Down+Scatter): cosSim=%.6f maxDiff=%.4f maxRef=%.4f relMax=%.4f (got[2*D]=%.4f ref=%.4f, got[0]=%.4f ref=%.4f)",
			cosSim, maxDiff, maxRef, maxDiff/maxRef, gotPrev[2*D], refPrev[2*D], gotPrev[0], refPrev[0])
		if cosSim < 0.99 {
			t.Fatalf("MoE bucket pipeline accuracy error: cosSim=%.6f maxDiff=%.4f", cosSim, maxDiff)
		}
	})

	t.Run("DequantQ6K_And_DequantExpertFP8_RealModelAccuracy", func(t *testing.T) {
		const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
		f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
		if err != nil {
			t.Skipf("model shard2 not available: %v", err)
		}
		defer f.Close()

		uploadBytes := func(b []byte) *vk.Buffer {
			sz := uint64((len(b) + 63) &^ 63)
			stg, _ := ctx.CreateBuffer(sz, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			defer ctx.DestroyBuffer(stg)
			p, _ := ctx.MapBuffer(stg)
			copy(unsafe.Slice((*byte)(p), len(b)), b)
			dev := allocDev(sz)
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, sz)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			return dev
		}
		readBytes := func(dev *vk.Buffer, n int) []byte {
			sz := uint64((n + 63) &^ 63)
			stg, _ := ctx.CreateBuffer(sz, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
			defer ctx.DestroyBuffer(stg)
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, sz)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			p, _ := ctx.MapBuffer(stg)
			out := make([]byte, n)
			copy(out, unsafe.Slice((*byte)(p), n))
			return out
		}
		lutXXS := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8))
		defer ctx.DestroyBuffer(lutXXS)
		lutS := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8))
		defer ctx.DestroyBuffer(lutS)
		lutSigns := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128))
		defer ctx.DestroyBuffer(lutSigns)
		lutIQ4 := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16))
		defer ctx.DestroyBuffer(lutIQ4)

		// 1. Test DequantQ6_KToInt8Shader (per-row and per-256) against quant.DequantizeRow on blk.0.attn_gate.weight!
		tiQ6 := f.TensorMap["blk.0.attn_gate.weight"]
		rawQ6, _ := f.RawBytes(tiQ6)
		rbQ6, _ := tiQ6.RowBytes()
		const testRows = 16
		colsQ6 := int(tiQ6.Dims[0])
		wDevQ6 := uploadBytes(rawQ6[:uint64(testRows)*rbQ6])
		defer ctx.DestroyBuffer(wDevQ6)
		dstI8 := allocDev(uint64(testRows * colsQ6))
		defer ctx.DestroyBuffer(dstI8)
		dstSc := allocDev(uint64(testRows * (colsQ6 / 256) * 4))
		defer ctx.DestroyBuffer(dstSc)

		for _, per256 := range []bool{false, true} {
			pDQ, err := ctx.CreateComputePipeline(DequantQ6_KToInt8Shader(per256), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			pc := QuantPushConst{SrcAddr: wDevQ6.BDA, DstAddr: dstI8.BDA, ScaleAddr: dstSc.BDA, Rows: testRows, Cols: uint32(colsQ6)}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			if per256 {
				ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(colsQ6/256), testRows, 1)
			} else {
				ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), testRows, 1, 1)
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ctx.DestroyComputePipeline(pDQ)

			gotI8 := readBytes(dstI8, testRows*colsQ6)
			gotSc := readF32(dstSc, testRows*(colsQ6/256))
			var dot, nR, nG float64
			refRow := make([]float32, colsQ6)
			for r := 0; r < testRows; r++ {
				_ = quant.DequantizeRow(gguf.TypeQ6_K, rawQ6[uint64(r)*rbQ6:uint64(r+1)*rbQ6], refRow)
				for c := 0; c < colsQ6; c++ {
					sc := gotSc[r]
					if per256 {
						sc = gotSc[r*(colsQ6/256)+c/256]
					}
					gv := float64(int8(gotI8[r*colsQ6+c])) * float64(sc)
					rv := float64(refRow[c])
					dot += rv * gv
					nR += rv * rv
					nG += gv * gv
				}
			}
			cos := dot / (math.Sqrt(nR) * math.Sqrt(nG))
			t.Logf("DequantQ6_KToInt8(per256=%v): cosSim=%.6f", per256, cos)
			if cos < 0.999 {
				t.Fatalf("DequantQ6_KToInt8(per256=%v) mismatch: cosSim=%.6f", per256, cos)
			}
		}

		// 2. Test DequantExpertToFP8Shader on ALL 5 real MoE expert tensor types!
		fp8ToF32 := func(b byte) float64 {
			sign := 1.0
			if b&0x80 != 0 {
				sign = -1.0
			}
			exp := int((b >> 3) & 0x0F)
			mant := int(b & 0x07)
			if exp == 0 {
				return sign * math.Ldexp(float64(mant), -9)
			}
			if exp == 15 && mant == 7 {
				return math.NaN()
			}
			return sign * math.Ldexp(1.0+float64(mant)/8.0, exp-7)
		}
		testedTypes := map[gguf.TensorType]bool{}
		for _, tname := range []string{
			"blk.0.ffn_gate_exps.weight", "blk.3.ffn_gate_exps.weight",
			"blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight", "blk.4.ffn_down_exps.weight",
		} {
			ti := f.TensorMap[tname]
			if ti == nil || testedTypes[ti.Type] {
				continue
			}
			testedTypes[ti.Type] = true
			raw, _ := f.RawBytes(ti)
			cols := int(ti.Dims[0])
			rb, _ := ti.RowBytes()
			wDev := uploadBytes(raw[:uint64(testRows)*rb])
			dst8 := allocDev(uint64(testRows * cols))
			dstS := allocDev(uint64(testRows * 4))
			pDQ, err := ctx.CreateComputePipeline(DequantExpertToFP8Shader(ti.Type), uint32(unsafe.Sizeof(DequantExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			var l1, l2 uint64
			switch ti.Type {
			case gguf.TypeIQ2_XXS:
				l1, l2 = lutXXS.BDA, lutSigns.BDA
			case gguf.TypeIQ2_S:
				l1 = lutS.BDA
			case gguf.TypeIQ4_NL:
				l1 = lutIQ4.BDA
			}
			pc := DequantExpertPushConst{SrcAddr: wDev.BDA, DstAddr: dst8.BDA, ScaleAddr: dstS.BDA, LutAddr: l1, Lut2Addr: l2, Rows: testRows, Cols: uint32(cols)}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), testRows, 1, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ctx.DestroyComputePipeline(pDQ)

			got8 := readBytes(dst8, testRows*cols)
			gotS := readF32(dstS, testRows)
			ctx.DestroyBuffer(wDev)
			ctx.DestroyBuffer(dst8)
			ctx.DestroyBuffer(dstS)

			var dot, nR, nG float64
			refRow := make([]float32, cols)
			for r := 0; r < testRows; r++ {
				_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], refRow)
				for c := 0; c < cols; c++ {
					gv := fp8ToF32(got8[r*cols+c]) * float64(gotS[r])
					rv := float64(refRow[c])
					dot += rv * gv
					nR += rv * rv
					nG += gv * gv
				}
			}
			cos := dot / (math.Sqrt(nR) * math.Sqrt(nG))
			t.Logf("DequantExpertToFP8(%s on %s, cols=%d): cosSim=%.6f", ti.Type, tname, cols, cos)
			if cos < 0.99 {
				t.Errorf("DequantExpertToFP8(%s) MISMATCH: cosSim=%.6f!", ti.Type, cos)
			}
		}

		// 3. Test GemmS8CoopShader(per256=true) and GemmBF16CoopF32WShader accuracy!
		pQ256, _ := ctx.CreateComputePipeline(QuantizePer256BlockInt8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		defer ctx.DestroyComputePipeline(pQ256)
		pG256, _ := ctx.CreateComputePipeline(GemmS8CoopShader(true), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		defer ctx.DestroyComputePipeline(pG256)
		pBF32, _ := ctx.CreateComputePipeline(GemmBF16CoopF32WShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		defer ctx.DestroyComputePipeline(pBF32)

		const tM, tN, tK = 52, 512, 2560
		xH := make([]float32, tM*tK)
		wH := make([]float32, tN*tK)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.7
		}
		for i := range wH {
			wH[i] = float32(math.Cos(float64(i)*0.023)) * 0.5
		}
		xD := uploadF32(xH)
		defer ctx.DestroyBuffer(xD)
		wD := uploadF32(wH)
		defer ctx.DestroyBuffer(wD)
		xI8 := allocDev(tM * tK)
		defer ctx.DestroyBuffer(xI8)
		xSc := allocDev(tM * (tK / 256) * 4)
		defer ctx.DestroyBuffer(xSc)
		wI8 := allocDev(tN * tK)
		defer ctx.DestroyBuffer(wI8)
		wSc := allocDev(tN * (tK / 256) * 4)
		defer ctx.DestroyBuffer(wSc)
		y256 := allocDev(tM * tN * 4)
		defer ctx.DestroyBuffer(y256)
		yBF := allocDev(tM * tN * 4)
		defer ctx.DestroyBuffer(yBF)

		pcQX := QuantPushConst{SrcAddr: xD.BDA, DstAddr: xI8.BDA, ScaleAddr: xSc.BDA, Rows: tM, Cols: tK}
		pcQW := QuantPushConst{SrcAddr: wD.BDA, DstAddr: wI8.BDA, ScaleAddr: wSc.BDA, Rows: tN, Cols: tK}
		pcG2 := PrefillGemmPushConst{XAddr: xI8.BDA, WAddr: wI8.BDA, YAddr: y256.BDA, XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA, M: tM, N: tN, K: tK, Scale: 1.0}
		pcBF := PrefillGemmPushConst{XAddr: xD.BDA, WAddr: wD.BDA, YAddr: yBF.BDA, M: tM, N: tN, K: tK, Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), tK/256, tM, 1)
		ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), tK/256, tN, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pG256, unsafe.Pointer(&pcG2), uint32(unsafe.Sizeof(pcG2)), (tN+63)/64, (tM+63)/64, 1)
		ctx.CmdBindDispatch(cb, pBF32, unsafe.Pointer(&pcBF), uint32(unsafe.Sizeof(pcBF)), (tN+63)/64, (tM+63)/64, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)

		got256 := readF32(y256, tM*tN)
		gotBF := readF32(yBF, tM*tN)
		var d256, dBF, nR, n256, nBF, max256, maxBF float64
		for m := 0; m < tM; m++ {
			for n := 0; n < 32; n++ {
				var ref float64
				for k := 0; k < tK; k++ {
					ref += float64(xH[m*tK+k]) * float64(wH[n*tK+k])
				}
				g1, g2 := float64(got256[m*tN+n]), float64(gotBF[m*tN+n])
				d256 += ref * g1
				dBF += ref * g2
				nR += ref * ref
				n256 += g1 * g1
				nBF += g2 * g2
				if d := math.Abs(ref - g1); d > max256 {
					max256 = d
				}
				if d := math.Abs(ref - g2); d > maxBF {
					maxBF = d
				}
			}
		}
		c256 := d256 / (math.Sqrt(nR) * math.Sqrt(n256))
		cBF := dBF / (math.Sqrt(nR) * math.Sqrt(nBF))
		t.Logf("GemmS8Per256 [52x512x2560]: cosSim=%.6f maxDiff=%.4f | GemmBF16F32W: cosSim=%.6f maxDiff=%.4f", c256, max256, cBF, maxBF)
		if c256 < 0.999 || cBF < 0.999 {
			t.Fatalf("GEMM mismatch: c256=%.6f cBF=%.6f", c256, cBF)
		}

		// 4. Test DequantQ8_0SoAToInt8Shader(false & true) on REAL repacked blk.0.ssm_out.weight!
		tiQ8 := f.TensorMap["blk.0.ssm_out.weight"]
		rawQ8, _ := f.RawBytes(tiQ8)
		colsQ8 := int(tiQ8.Dims[0])
		rbQ8, _ := tiQ8.RowBytes()
		repackedQ8, err := quant.RepackQ8_0ToSoA(rawQ8[:uint64(testRows)*rbQ8], testRows, colsQ8)
		if err != nil {
			t.Fatal(err)
		}
		wDevQ8 := uploadBytes(repackedQ8)
		defer ctx.DestroyBuffer(wDevQ8)
		dstQ8I8 := allocDev(uint64(testRows * colsQ8))
		defer ctx.DestroyBuffer(dstQ8I8)
		dstQ8Sc := allocDev(uint64(testRows * (colsQ8 / 256) * 4))
		defer ctx.DestroyBuffer(dstQ8Sc)
		for _, per256 := range []bool{false, true} {
			pDQ, err := ctx.CreateComputePipeline(DequantQ8_0SoAToInt8Shader(per256), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			pc := QuantPushConst{SrcAddr: wDevQ8.BDA, DstAddr: dstQ8I8.BDA, ScaleAddr: dstQ8Sc.BDA, Rows: testRows, Cols: uint32(colsQ8)}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			if per256 {
				ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(colsQ8/256), testRows, 1)
			} else {
				ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), testRows, 1, 1)
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ctx.DestroyComputePipeline(pDQ)

			gotI8 := readBytes(dstQ8I8, testRows*colsQ8)
			gotSc := readF32(dstQ8Sc, testRows*(colsQ8/256))
			var dot, nR, nG float64
			refRow := make([]float32, colsQ8)
			for r := 0; r < testRows; r++ {
				_ = quant.DequantizeRow(gguf.TypeQ8_0, rawQ8[uint64(r)*rbQ8:uint64(r+1)*rbQ8], refRow)
				for c := 0; c < colsQ8; c++ {
					sc := gotSc[r]
					if per256 {
						sc = gotSc[r*(colsQ8/256)+c/256]
					}
					gv := float64(int8(gotI8[r*colsQ8+c])) * float64(sc)
					rv := float64(refRow[c])
					dot += rv * gv
					nR += rv * rv
					nG += gv * gv
				}
			}
			cos := dot / (math.Sqrt(nR) * math.Sqrt(nG))
			t.Logf("DequantQ8_0SoAToInt8(per256=%v, cols=%d): cosSim=%.6f", per256, colsQ8, cos)
			if cos < 0.999 {
				t.Fatalf("DequantQ8_0SoAToInt8(per256=%v) MISMATCH: cosSim=%.6f", per256, cos)
			}
		}

		// 5. Test GemmBF16CoopShader (wIsF32=false) on REAL blk.0.hc_attn_inject.weight [4 x 10240]!
		tiInj := f.TensorMap["blk.0.hc_attn_inject.weight"]
		rawInj, _ := f.RawBytes(tiInj)
		wInjDev := uploadBytes(rawInj)
		defer ctx.DestroyBuffer(wInjDev)
		const injM, injN, injK = 52, 4, 10240
		xInjH := make([]float32, injM*injK)
		for i := range xInjH {
			xInjH[i] = float32(math.Sin(float64(i)*0.007)) * 0.5
		}
		xInjD := uploadF32(xInjH)
		defer ctx.DestroyBuffer(xInjD)
		yInjD := allocDev(injM * injN * 4)
		defer ctx.DestroyBuffer(yInjD)
		pBF16, err := ctx.CreateComputePipeline(GemmBF16CoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pBF16)
		pcInj := PrefillGemmPushConst{XAddr: xInjD.BDA, WAddr: wInjDev.BDA, YAddr: yInjD.BDA, M: injM, N: injN, K: injK, Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pBF16, unsafe.Pointer(&pcInj), uint32(unsafe.Sizeof(pcInj)), 1, 1, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		gotInj := readF32(yInjD, injM*injN)
		wInjF := make([]float32, injN*injK)
		_ = quant.DequantizeRow(gguf.TypeBF16, rawInj, wInjF)
		var di, nRi, nGi, mDi float64
		for m := 0; m < injM; m++ {
			for n := 0; n < injN; n++ {
				var ref float64
				for k := 0; k < injK; k++ {
					ref += float64(xInjH[m*injK+k]) * float64(wInjF[n*injK+k])
				}
				g := float64(gotInj[m*injN+n])
				di += ref * g; nRi += ref * ref; nGi += g * g
				if d := math.Abs(ref - g); d > mDi { mDi = d }
			}
		}
		cosInj := di / (math.Sqrt(nRi) * math.Sqrt(nGi))
		t.Logf("GemmBF16Coop (BF16 W, hc_attn_inject [52x4x10240]): cosSim=%.6f maxDiff=%.4f (got0=%.4f)", cosInj, mDi, gotInj[0])
		if cosInj < 0.999 {
			t.Fatalf("GemmBF16Coop BF16 W MISMATCH: cosSim=%.6f maxDiff=%.4f", cosInj, mDi)
		}

		// 6. Test DequantExpertToFP16 (all 5 types) + ConvertF32ToFP16 + GemmFP16F16XCoop on REAL shard-2 weights!
		pConvF16, err := ctx.CreateComputePipeline(ConvertF32ToFP16Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pConvF16)
		pFP16, err := ctx.CreateComputePipeline(GemmFP16F16XCoopShader(), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pFP16)
		// Also verify MoEWaveReduceShader + SwiGLUF32ToFP16Shader + GatherRowsFP16Shader compile cleanly!
		if p, err := ctx.CreateComputePipeline(MoEWaveReduceShader(), uint32(unsafe.Sizeof(MoEWaveReducePushConst{})), 32); err != nil {
			t.Fatalf("compile MoEWaveReduce: %v", err)
		} else {
			ctx.DestroyComputePipeline(p)
		}
		if p, err := ctx.CreateComputePipeline(SwiGLUF32ToFP16Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32); err != nil {
			t.Fatalf("compile SwiGLUF32ToFP16: %v", err)
		} else {
			ctx.DestroyComputePipeline(p)
		}
		if p, err := ctx.CreateComputePipeline(GatherRowsFP16Shader(), uint32(unsafe.Sizeof(MoEBucketOpPushConst{})), 32); err != nil {
			t.Fatalf("compile GatherRowsFP16: %v", err)
		} else {
			ctx.DestroyComputePipeline(p)
		}
		testedFP16 := map[gguf.TensorType]bool{}
		for _, tname := range []string{
			"blk.0.ffn_gate_exps.weight", "blk.3.ffn_gate_exps.weight",
			"blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight", "blk.4.ffn_down_exps.weight",
		} {
			ti := f.TensorMap[tname]
			if ti == nil || testedFP16[ti.Type] {
				continue
			}
			testedFP16[ti.Type] = true
			raw, _ := f.RawBytes(ti)
			cols := int(ti.Dims[0])
			rb, _ := ti.RowBytes()
			wDev := uploadBytes(raw[:uint64(testRows)*rb])
			dst16 := allocDev(uint64(testRows * cols * 2))
			pDQ, err := ctx.CreateComputePipeline(DequantExpertToFP16Shader(ti.Type), uint32(unsafe.Sizeof(DequantExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			var l1, l2 uint64
			switch ti.Type {
			case gguf.TypeIQ2_XXS:
				l1, l2 = lutXXS.BDA, lutSigns.BDA
			case gguf.TypeIQ2_S:
				l1 = lutS.BDA
			case gguf.TypeIQ4_NL:
				l1 = lutIQ4.BDA
			}
			pc := DequantExpertPushConst{SrcAddr: wDev.BDA, DstAddr: dst16.BDA, LutAddr: l1, Lut2Addr: l2, Rows: testRows, Cols: uint32(cols)}
			const testM = 17
			xH := make([]float32, testM*cols)
			for i := range xH {
				xH[i] = float32(math.Sin(float64(i)*0.013)) * 2.5
			}
			xDev := uploadF32(xH)
			x16Dev := allocDev(uint64(testM * cols * 2))
			yDev := allocDev(uint64(testM * testRows * 4))
			pcC := QuantPushConst{SrcAddr: xDev.BDA, DstAddr: x16Dev.BDA, Rows: testM, Cols: uint32(cols)}
			pcG := PrefillGemmPushConst{XAddr: x16Dev.BDA, WAddr: dst16.BDA, YAddr: yDev.BDA, M: testM, N: testRows, K: uint32(cols), Scale: 1.0}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pConvF16, unsafe.Pointer(&pcC), uint32(unsafe.Sizeof(pcC)), uint32((testM*cols+511)/512), 1, 1)
			ctx.CmdBindDispatch(cb, pDQ, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), testRows, 1, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pFP16, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (testRows+63)/64, (testM+63)/64, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ctx.DestroyComputePipeline(pDQ)

			gotY := readF32(yDev, testM*testRows)
			ctx.DestroyBuffer(wDev)
			ctx.DestroyBuffer(dst16)
			ctx.DestroyBuffer(xDev)
			ctx.DestroyBuffer(x16Dev)
			ctx.DestroyBuffer(yDev)

			var dot, nR, nG, md float64
			wRef := make([]float32, testRows*cols)
			for r := 0; r < testRows; r++ {
				_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], wRef[r*cols:(r+1)*cols])
			}
			for m := 0; m < testM; m++ {
				for n := 0; n < testRows; n++ {
					var ref float64
					for k := 0; k < cols; k++ {
						ref += float64(xH[m*cols+k]) * float64(wRef[n*cols+k])
					}
					g := float64(gotY[m*testRows+n])
					dot += ref * g; nR += ref * ref; nG += g * g
					if d := math.Abs(ref - g); d > md { md = d }
				}
			}
			cos := dot / (math.Sqrt(nR) * math.Sqrt(nG))
			t.Logf("DequantExpertToFP16+GemmFP16(%s on %s, cols=%d): cosSim=%.7f maxDiff=%.5f", ti.Type, tname, cols, cos, md)
			if cos < 0.9999 {
				t.Errorf("DequantExpertToFP16+GemmFP16(%s) MISMATCH: cosSim=%.7f maxDiff=%.5f!", ti.Type, cos, md)
			}
		}
	})
}
