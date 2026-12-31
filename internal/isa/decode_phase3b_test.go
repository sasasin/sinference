package isa

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestSealKVCodebookL10SHA256(t *testing.T) {
	if got := VerifySealKVCodebookL10Digest(); got != SealKVCodebookL10SHA256 {
		t.Fatalf("SealKV L=10 codebook digest mismatch: got %s want %s", got, SealKVCodebookL10SHA256)
	}
}

func phase3BSpecs() []rdna4.KernelSpec {
	return []rdna4.KernelSpec{
		// Vision
		ViTLayerNormSpec(),
		ViTBF16GemmSpec(),
		ViT2DRoPESpec(),
		ViTAttentionSpec(),
		ViTSpatialMergeSpec(),
		// GPU Sampling
		SamplePenaltySpec(),
		SampleTopKStage1Spec(),
		SampleVerifyStage2Spec(false),
		SampleVerifyStage2Spec(true),
		MTPSampleStage2GateSpec(true),
		// Decode QSA Indexer
		QSADecodeIdxNormQSpec(),
		QSADecodePoolTailS8Spec(),
		QSADecodeScorerS8Spec(),
		QSADecodeScorerSDotSpec(),
		QSADecodeTopKHistSpec(),
		QSADecodeTopKFilterSpec(),
		QSADecodeTopKFinishSpec(),
		// KV Stream
		KVPageScatterSpec(),
		KVPageGatherSpec(),
		KVCompactEvictedPagesSpec(),
		QSANormRoPEKVQuantSpec(),
		QSAAttentionQuantSpec(),
		// Decode QSA Attention
		QSANormRoPEKVSpec(),
		QSANormRoPEKVBatchSpec(),
		QSAAttentionSpec(),
		QSAAttentionBatchV2Spec(),
		QSAAttentionGQASplitKVStage1Spec(),
		QSAAttentionGQASplitKVReduceSpec(),
		// SealKV
		QSANormRoPEKVSealPrepSpec(),
		SealKVBlockMeanSpec(),
		SealKVViterbiEncodeV3FastSpec(4),
		SealKVViterbiEncodeV3FastSpec(2),
		QSAAttentionSealKVSpec(4, 4),
		QSAAttentionSealKVSpec(2, 2),
		QSAPrefillAttnSealKV_V5Spec(4, 4),
		QSAPrefillAttnSealKV_V5Spec(2, 2),
		SealStageToFP16RotSpec(4, 4),
		SealStageToINT8RotSpec(4, 4),
		QSAPrefillAttnF16RotSpec(),
		QSAAttentionSealKVGQASplitKVStage1Spec(4, 4),
		QSAAttentionSealKVSplitKVReduceSpec(),
	}
}

func TestPhase3BCompileAndLoadAll(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	specs := phase3BSpecs()
	maxVGPR := uint32(0)
	for _, sp := range specs {
		if sp.VGPRCount > maxVGPR {
			maxVGPR = sp.VGPRCount
		}
		if sp.VGPRCount > 256 {
			t.Errorf("kernel %s VGPRCount=%d > 256", sp.Name, sp.VGPRCount)
		}
	}
	elf := rdna4.BuildMultiHSACO(specs)
	t.Logf("Phase 3B compiled %d kernels -> single .hsaco %d bytes (maxVGPR=%d)", len(specs), len(elf), maxVGPR)

	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		if k.KernelObject == 0 {
			t.Fatalf("kernel %s has zero KernelObject", sp.Name)
		}
	}
}

func TestPhase3BVisionKernelsR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		ViTLayerNormSpec(),
		ViTBF16GemmSpec(),
		ViT2DRoPESpec(),
		ViTAttentionSpec(),
		ViTSpatialMergeSpec(),
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	// 1. ViTLayerNorm (N=4, D=1152)
	{
		const N, D = 4, 1152
		const eps = float32(1e-6)
		src, _ := ctx.AllocHostFine(N * D * 4)
		defer src.Free()
		dst, _ := ctx.AllocHostFine(N * D * 4)
		defer dst.Free()
		w, _ := ctx.AllocHostFine(D * 4)
		defer w.Free()
		b, _ := ctx.AllocHostFine(D * 4)
		defer b.Free()
		sf, wf, bf := src.F32Slice(), w.F32Slice(), b.F32Slice()
		for i := range sf {
			sf[i] = float32(math.Sin(float64(i)*0.13)) * 2.0
		}
		for i := range wf {
			wf[i] = 1.0 + 0.1*float32(math.Cos(float64(i)*0.07))
			bf[i] = 0.05 * float32(math.Sin(float64(i)*0.11))
		}
		k, err := exe.ResolveKernel("vit_layer_norm")
		if err != nil {
			t.Fatalf("ResolveKernel(vit_layer_norm): %v", err)
		}
		pc := ViTLayerNormPushConst{SrcAddr: src.Addr, DstAddr: dst.Addr, WAddr: w.Addr, BAddr: b.Addr, N: N, D: D, Eps: eps}
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3(N, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ViTLayerNorm submit: %v", err)
		}
		df := dst.F32Slice()
		maxDiff := float32(0)
		for row := range N {
			var sum, sq float64
			for d := range D {
				v := float64(sf[row*D+d])
				sum += v
				sq += v * v
			}
			mean := sum / D
			inv := 1.0 / math.Sqrt(math.Max(sq/D-mean*mean, 0)+float64(eps))
			for d := range D {
				ref := float32((float64(sf[row*D+d])-mean)*inv)*wf[d] + bf[d]
				diff := float32(math.Abs(float64(df[row*D+d] - ref)))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("ViTLayerNorm maxDiff=%.6g > 1e-4", maxDiff)
		}
		t.Logf("ViTLayerNorm PASS (maxDiff=%.6g)", maxDiff)
	}

	// 2. ViTBF16Gemm (+bias + GELU + residual, M=4, N=64, K=128)
	{
		const M, N, K = 4, 64, 128
		xBuf, _ := ctx.AllocHostFine(M * K * 4)
		defer xBuf.Free()
		wBuf, _ := ctx.AllocHostFine(N * K * 2)
		defer wBuf.Free()
		bBuf, _ := ctx.AllocHostFine(N * 4)
		defer bBuf.Free()
		rBuf, _ := ctx.AllocHostFine(M * N * 4)
		defer rBuf.Free()
		yBuf, _ := ctx.AllocHostFine(M * N * 4)
		defer yBuf.Free()
		xf, bf, rf := xBuf.F32Slice(), bBuf.F32Slice(), rBuf.F32Slice()
		wu16 := unsafe.Slice((*uint16)(wBuf.Ptr), N*K)
		for i := range xf {
			xf[i] = float32(math.Sin(float64(i)*0.17)) * 0.5
		}
		for i := range wu16 {
			f := float32(math.Cos(float64(i)*0.09)) * 0.25
			wu16[i] = uint16(math.Float32bits(f) >> 16)
		}
		for i := range bf {
			bf[i] = 0.03 * float32(i%7-3)
		}
		for i := range rf {
			rf[i] = 0.1 * float32(math.Sin(float64(i)*0.23))
		}
		k, _ := exe.ResolveKernel("vit_bf16_gemm")
		pc := ViTBF16GemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, BAddr: bBuf.Addr, ResAddr: rBuf.Addr, YAddr: yBuf.Addr,
			M: M, N: N, K: K, Flags: 7, // bias + GELU + residual
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3((N+63)/64, (M+63)/64, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ViTBF16Gemm submit: %v", err)
		}
		yf := yBuf.F32Slice()
		maxDiff := float32(0)
		for m := range M {
			for n := range N {
				var acc float64
				for kk := range K {
					wv := float64(math.Float32frombits(uint32(wu16[n*K+kk]) << 16))
					acc += float64(xf[m*K+kk]) * wv
				}
				acc += float64(bf[n])
				// GELU(tanh approx)
				g := 0.5 * acc * (1.0 + math.Tanh(0.7978845608028654*(acc+0.044715*acc*acc*acc)))
				ref := float32(g) + rf[m*N+n]
				diff := float32(math.Abs(float64(yf[m*N+n] - ref)))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
		}
		if maxDiff > 2e-3 {
			t.Fatalf("ViTBF16Gemm maxDiff=%.6g > 2e-3", maxDiff)
		}
		t.Logf("ViTBF16Gemm(+bias+GELU+res) PASS (maxDiff=%.6g)", maxDiff)
	}

	// 3. ViT2DRoPE + ViTAttention + ViTSpatialMerge (Grid=4x4 -> N=16, D=144, HeadDim=72 -> 2 heads)
	{
		const gridW, gridH, D, headDim, SM = 4, 4, 144, 72, 2
		const N = gridW * gridH
		qkv, _ := ctx.AllocHostFine(N * 3 * D * 4)
		defer qkv.Free()
		out, _ := ctx.AllocHostFine(N * D * 4)
		defer out.Free()
		merged, _ := ctx.AllocHostFine((N / (SM * SM)) * SM * SM * D * 4)
		defer merged.Free()
		qkvf := qkv.F32Slice()
		for i := range qkvf {
			qkvf[i] = float32(math.Sin(float64(i)*0.073)) * 0.4
		}
		kRope, _ := exe.ResolveKernel("vit_2d_rope")
		kAttn, _ := exe.ResolveKernel("vit_attention")
		kMerge, _ := exe.ResolveKernel("vit_spatial_merge")

		pcRope := ViT2DRoPEPushConst{
			QKVAddr: qkv.Addr, N: N, GridW: gridW, D: D, HeadDim: headDim,
			ThetaLog: float32(-2.0 * math.Log(10000.0) / 36.0),
		}
		pcAttn := ViTAttentionPushConst{
			QKVAddr: qkv.Addr, OutAddr: out.Addr, N: N, D: D, HeadDim: headDim,
			Scale: float32(1.0 / math.Sqrt(float64(headDim))),
		}
		pcMerge := ViTSpatialMergePushConst{
			SrcAddr: out.Addr, DstAddr: merged.Addr,
			GridW: gridW, MergedW: gridW / SM, MergedN: N / (SM * SM), D: D, SM: SM,
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kRope, hsa.D3(64, 1, 1), hsa.D3(N, D/headDim, 1), unsafe.Pointer(&pcRope), uint64(unsafe.Sizeof(pcRope))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kAttn, hsa.D3(32, 1, 1), hsa.D3(N, D/headDim, 1), unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kMerge, hsa.D3(256, 1, 1), hsa.D3(N/(SM*SM), 1, 1), unsafe.Pointer(&pcMerge), uint64(unsafe.Sizeof(pcMerge))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ViT pipeline submit: %v", err)
		}
		// Verify ViTAttention against CPU reference using post-RoPE QKV
		of := out.F32Slice()
		maxDiff := float32(0)
		scale := 1.0 / math.Sqrt(float64(headDim))
		for qi := range N {
			for h := range D / headDim {
				scores := make([]float64, N)
				mx := -1e30
				for ki := range N {
					var s float64
					for d := range headDim {
						qv := float64(qkvf[qi*3*D+h*headDim+d])
						kv := float64(qkvf[ki*3*D+D+h*headDim+d])
						s += qv * kv
					}
					s *= scale
					scores[ki] = s
					if s > mx {
						mx = s
					}
				}
				var sumW float64
				for ki := range N {
					scores[ki] = math.Exp(scores[ki] - mx)
					sumW += scores[ki]
				}
				for d := range headDim {
					var acc float64
					for ki := range N {
						acc += scores[ki] * float64(qkvf[ki*3*D+2*D+h*headDim+d])
					}
					ref := float32(acc / sumW)
					diff := float32(math.Abs(float64(of[qi*D+h*headDim+d] - ref)))
					if diff > maxDiff {
						maxDiff = diff
					}
				}
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("ViTAttention maxDiff=%.6g > 1e-4", maxDiff)
		}
		// Verify ViTSpatialMerge layout
		mf := merged.F32Slice()
		for my := range gridH / SM {
			for mx := range gridW / SM {
				mIdx := my*(gridW/SM) + mx
				for sy := range SM {
					for sx := range SM {
						srcTok := (my*SM+sy)*gridW + (mx*SM + sx)
						dstSub := (sy*SM + sx) * D
						for d := range D {
							if mf[mIdx*SM*SM*D+dstSub+d] != of[srcTok*D+d] {
								t.Fatalf("ViTSpatialMerge mismatch at m=%d sy=%d sx=%d d=%d", mIdx, sy, sx, d)
							}
						}
					}
				}
			}
		}
		t.Logf("ViT2DRoPE + ViTAttention + ViTSpatialMerge PASS (attn maxDiff=%.6g)", maxDiff)
	}
}

func TestPhase3BGPUSamplingR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		SamplePenaltySpec(),
		SampleTopKStage1Spec(),
		SampleVerifyStage2Spec(true),
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	const vocab = 4096
	const topK = 16
	logitsBuf, _ := ctx.AllocHostFine(vocab * 4)
	defer logitsBuf.Free()
	partBuf, _ := ctx.AllocHostFine(GPUSamplePartStride * 8)
	defer partBuf.Free()
	paramBuf, _ := ctx.AllocHostFine(256)
	defer paramBuf.Free()
	penBuf, _ := ctx.AllocHostFine(64 * 8)
	defer penBuf.Free()
	outBuf, _ := ctx.AllocHostFine(256)
	defer outBuf.Free()

	lf := logitsBuf.F32Slice()
	for i := range vocab {
		lf[i] = float32(math.Sin(float64(i)*0.31)) * 2.0
	}
	// Make token 1234 highest, and token 2345 second highest, then penalize 1234!
	lf[1234] = 8.0
	lf[2345] = 7.5
	penU32 := penBuf.U32Slice()
	penU32[0] = 1234 // token ID
	penU32[1] = 2    // count=2

	param := (*GPUSampleParam)(paramBuf.Ptr)
	*param = GPUSampleParam{
		Temperature:       0.0, // greedy
		TopP:              1.0,
		PresencePenalty:   1.0,
		FrequencyPenalty:  0.5,
		RepetitionPenalty: 1.0,
		Seed:              42,
		StartPos:          10,
		VocabSize:         vocab,
		BatchT:            1,
		TopK:              topK,
		Flags:             GPUSampleFlagHasPenalties,
		PenaltyCount:      1,
	}

	kPen, err := exe.ResolveKernel("sample_penalty")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	kS1, err := exe.ResolveKernel("sample_topk_stage1")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	kS2, err := exe.ResolveKernel("sample_verify_stage2_f64exp")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	pc := GPUSamplePushConst{
		LogitsAddr: logitsBuf.Addr, PartAddr: partBuf.Addr,
		ParamAddr: paramBuf.Addr, PenaltyAddr: penBuf.Addr, OutAddr: outBuf.Addr,
	}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kPen, hsa.D3(64, 1, 1), hsa.D3(64, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kS1, hsa.D3(256, 1, 1), hsa.D3(GPUSampleStage1WGs, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kS2, hsa.D3(256, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("GPU sampling submit: %v", err)
	}
	out := (*GPUSampleOut)(outBuf.Ptr)
	// Token 1234 penalized: 8.0 - (1.0 + 0.5*2) = 6.0 < 7.5 -> winner must be 2345!
	if out.EmittedCount != 1 || out.EmittedTokens[0] != 2345 {
		t.Fatalf("GPUSampling greedy+penalty got count=%d tok=%d (want 1, 2345), penLogit=%.3f",
			out.EmittedCount, out.EmittedTokens[0], lf[1234])
	}
	t.Logf("GPUSampling(Penalty+TopKStage1+VerifyStage2_f64) PASS (tok=%d, penalized 1234->%.2f)", out.EmittedTokens[0], lf[1234])
}

func TestPhase3BDecodeQSAAttnAndSplitKVR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		QSANormRoPEKVBatchSpec(),
		QSAAttentionBatchV2Spec(),
		QSAAttentionGQASplitKVStage1Spec(),
		QSAAttentionGQASplitKVReduceSpec(),
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	const T = 32
	const numSplits = 4
	qFull, _ := ctx.AllocHostFine(T * 24 * 512 * 4)
	defer qFull.Free()
	kIn, _ := ctx.AllocHostFine(T * 2 * 256 * 4)
	defer kIn.Free()
	vIn, _ := ctx.AllocHostFine(T * 2 * 256 * 4)
	defer vIn.Free()
	qNorm, _ := ctx.AllocHostFine(256 * 4)
	defer qNorm.Free()
	kNorm, _ := ctx.AllocHostFine(256 * 4)
	defer kNorm.Free()
	kCache, _ := ctx.AllocHostFine(T * 2 * 256)
	defer kCache.Free()
	vCache, _ := ctx.AllocHostFine(T * 2 * 256)
	defer vCache.Free()
	kSc, _ := ctx.AllocHostFine(T * 2 * 4)
	defer kSc.Free()
	vSc, _ := ctx.AllocHostFine(T * 2 * 4)
	defer vSc.Free()
	selBuf, _ := ctx.AllocHostFine(T * T * 4)
	defer selBuf.Free()
	widthsBuf, _ := ctx.AllocHostFine(T * 4)
	defer widthsBuf.Free()
	outRef, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outRef.Free()
	outSplit, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outSplit.Free()
	partBuf, _ := ctx.AllocHostFine(T * 24 * numSplits * QSAAttentionSplitPartStrideF32 * 4)
	defer partBuf.Free()

	for i, f := range qFull.F32Slice() {
		_ = f
		qFull.F32Slice()[i] = float32(math.Sin(float64(i)*0.037)) * 0.6
	}
	for i := range kIn.F32Slice() {
		kIn.F32Slice()[i] = float32(math.Cos(float64(i)*0.053)) * 0.5
		vIn.F32Slice()[i] = float32(math.Sin(float64(i)*0.089)) * 0.5
	}
	for i := range 256 {
		qNorm.F32Slice()[i] = 1.0
		kNorm.F32Slice()[i] = 1.0
	}
	selU32 := selBuf.U32Slice()
	widU32 := widthsBuf.U32Slice()
	for tok := range T {
		widU32[tok] = uint32(tok + 1)
		for s := 0; s <= tok; s++ {
			selU32[tok*T+s] = uint32(s)
		}
	}

	kPrep, err := exe.ResolveKernel("qsa_norm_rope_kv_batch")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	kAttnV2, err := exe.ResolveKernel("qsa_attention_batch_v2")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	kSplitS1, err := exe.ResolveKernel("qsa_attn_gqa_splitkv_s1")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	kSplitS2, err := exe.ResolveKernel("qsa_attn_gqa_splitkv_reduce")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}

	pcPrep := QSANormRoPEKVBatchPushConst{
		QFullAddr: qFull.Addr, KInAddr: kIn.Addr, VInAddr: vIn.Addr,
		QNormWAddr: qNorm.Addr, KNormWAddr: kNorm.Addr,
		KCacheAddr: kCache.Addr, VCacheAddr: vCache.Addr, KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		BasePos: 0, ResidentCells: T,
	}
	pcAttn := QSAAttentionBatchPushConst{
		QFullAddr: qFull.Addr, KCacheAddr: kCache.Addr, VCacheAddr: vCache.Addr,
		KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		SelAddr: selBuf.Addr, WidthsAddr: widthsBuf.Addr, OutAddr: outRef.Addr,
		SelStride: T,
	}
	pcS1 := pcAttn
	pcS1.OutAddr = partBuf.Addr
	pcS1.Pad = numSplits
	pcS2 := QSAAttentionSplitReducePushConst{
		PartAddr: partBuf.Addr, QFullAddr: qFull.Addr, OutAddr: outSplit.Addr, NumSplits: numSplits,
	}

	rec.Reset()
	if err := rec.DispatchDirectArgs(kPrep, hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pcPrep), uint64(unsafe.Sizeof(pcPrep))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kAttnV2, hsa.D3(256, 1, 1), hsa.D3(24, T, 1), unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kSplitS1, hsa.D3(384, 1, 1), hsa.D3(2, T, numSplits), unsafe.Pointer(&pcS1), uint64(unsafe.Sizeof(pcS1))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kSplitS2, hsa.D3(32, 1, 1), hsa.D3(24, T, 1), unsafe.Pointer(&pcS2), uint64(unsafe.Sizeof(pcS2))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("DecodeQSA submit: %v", err)
	}

	rF, sF := outRef.F32Slice(), outSplit.F32Slice()
	maxDiff := float32(0)
	for i := range rF {
		d := float32(math.Abs(float64(rF[i] - sF[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-4 {
		t.Fatalf("DecodeQSA BatchV2 vs SplitKV maxDiff=%.6g > 1e-4", maxDiff)
	}
	t.Logf("DecodeQSA(NormRoPEKVBatch + BatchV2 vs SplitKV) PASS (maxDiff=%.6g)", maxDiff)
}

func TestPhase3BSealKVEndToEndR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		QSANormRoPEKVSealPrepSpec(),
		SealKVBlockMeanSpec(),
		SealKVViterbiEncodeV3FastSpec(4),
		QSAAttentionSealKVSpec(4, 4),
		QSAPrefillAttnSealKV_V5Spec(4, 4),
		SealStageToFP16RotSpec(4, 4),
		QSAPrefillAttnF16RotSpec(),
		QSAAttentionSealKVGQASplitKVStage1Spec(4, 4),
		QSAAttentionSealKVSplitKVReduceSpec(),
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()
	rec, err := ctx.NewPM4Recorder(512*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	// 176 tokens: [0..127] Sink, [128..159] Sealed (2 blocks of 16), [160..175] Window!
	const (
		T         = 176
		sealedBeg = 128
		sealedEnd = 160
		numBlocks = (sealedEnd - sealedBeg) / 16 // 2 blocks
		maxPages  = T / 4                        // 44 pages
		numSplits = 4
	)
	qFull, _ := ctx.AllocHostFine(T * 24 * 512 * 4)
	defer qFull.Free()
	qFullRot, _ := ctx.AllocHostFine(T * 24 * 512 * 4)
	defer qFullRot.Free()
	kIn, _ := ctx.AllocHostFine(T * 2 * 256 * 4)
	defer kIn.Free()
	vIn, _ := ctx.AllocHostFine(T * 2 * 256 * 4)
	defer vIn.Free()
	qNorm, _ := ctx.AllocHostFine(256 * 4)
	defer qNorm.Free()
	kNorm, _ := ctx.AllocHostFine(256 * 4)
	defer kNorm.Free()
	sinkKV, _ := ctx.AllocHostFine(SealKVSinkTokens * 2 * 2 * 128 * 4)
	defer sinkKV.Free()
	winKV, _ := ctx.AllocHostFine(SealKVRingTokens * 2 * 2 * 128 * 4)
	defer winKV.Free()
	meanBuf, _ := ctx.AllocHostFine((T / 16) * 2 * SealKVMeanU32PerH * 4)
	defer meanBuf.Free()
	resNorm, _ := ctx.AllocHostFine((sealedEnd - sealedBeg) * 2 * 2 * 256 * 4)
	defer resNorm.Free()
	resSc, _ := ctx.AllocHostFine((sealedEnd - sealedBeg) * 2 * 2 * 4)
	defer resSc.Free()
	cbBuf, _ := ctx.AllocHostFine(1024 * 4)
	defer cbBuf.Free()
	cbVals, _ := BuildSealKVCodebookL10()
	copy(cbBuf.F32Slice(), cbVals[:])

	// 4-bit SealKV paged cache: 32 u32/cellHead
	kCode, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 32 * 4)
	defer kCode.Free()
	vCode, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 32 * 4)
	defer vCode.Free()
	kSc, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 4)
	defer kSc.Free()
	vSc, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 4)
	defer vSc.Free()
	p2s, _ := ctx.AllocHostFine(maxPages * 4)
	defer p2s.Free()
	for p := range maxPages {
		p2s.U32Slice()[p] = uint32(p)
	}

	// Stage FP16Rot buffers (linear identity dstSlot = logPage)
	stgK, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 128 * 4)
	defer stgK.Free()
	stgV, _ := ctx.AllocHostFine(maxPages * 2 * 4 * 128 * 4)
	defer stgV.Free()
	dstDesc, _ := ctx.AllocHostFine(4 * 8)
	defer dstDesc.Free()
	descU64 := unsafe.Slice((*uint64)(dstDesc.Ptr), 4)
	descU64[0] = stgK.Addr
	descU64[1] = stgV.Addr

	// Test last token (tok = T-1 = 175) attending to all 176 tokens (Sink + Sealed + Window)
	selBuf, _ := ctx.AllocHostFine(T * T * 4)
	defer selBuf.Free()
	widBuf, _ := ctx.AllocHostFine(T * 4)
	defer widBuf.Free()
	for tok := range T {
		widBuf.U32Slice()[tok] = uint32(tok + 1)
		for s := 0; s <= tok; s++ {
			selBuf.U32Slice()[tok*T+s] = uint32(s)
		}
	}

	outRef, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outRef.Free()
	outV5, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outV5.Free()
	outF16Rot, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outF16Rot.Free()
	outSplit, _ := ctx.AllocHostFine(T * 24 * 256 * 4)
	defer outSplit.Free()
	partBuf, _ := ctx.AllocHostFine(T * 24 * numSplits * QSAAttentionSplitPartStrideF32 * 4)
	defer partBuf.Free()

	for i := range qFull.F32Slice() {
		v := float32(math.Sin(float64(i)*0.029)) * 0.5
		qFull.F32Slice()[i] = v
		qFullRot.F32Slice()[i] = v
	}
	for i := range kIn.F32Slice() {
		kIn.F32Slice()[i] = float32(math.Cos(float64(i)*0.041)) * 0.45
		vIn.F32Slice()[i] = float32(math.Sin(float64(i)*0.067)) * 0.45
	}
	for i := range 256 {
		qNorm.F32Slice()[i] = 1.0
		kNorm.F32Slice()[i] = 1.0
	}

	kPrep, _ := exe.ResolveKernel("qsa_norm_rope_kv_seal_prep")
	kBMS, _ := exe.ResolveKernel("sealkv_block_mean")
	kVit4, err := exe.ResolveKernel("sealkv_viterbi_v3fast_mw_4b")
	if err != nil {
		t.Fatal(err)
	}
	kAttn, _ := exe.ResolveKernel("qsa_attention_sealkv_k4v4")
	kV5, _ := exe.ResolveKernel("qsa_prefill_attn_sealkv_v5_k4v4")
	kStg, _ := exe.ResolveKernel("seal_stage_to_fp16_rot_k4v4")
	kF16, _ := exe.ResolveKernel("qsa_prefill_attn_f16_rot")
	kSpl1, _ := exe.ResolveKernel("qsa_attn_sealkv_splitkv_s1_k4v4")
	kSpl2, _ := exe.ResolveKernel("qsa_attn_sealkv_splitkv_reduce")

	pcPrep := SealKVPrepPushConst{
		QFullAddr: qFull.Addr, KInAddr: kIn.Addr, VInAddr: vIn.Addr,
		QNormWAddr: qNorm.Addr, KNormWAddr: kNorm.Addr,
		SinkKVAddr: sinkKV.Addr, WinKVAddr: winKV.Addr,
		BasePos: 0, T: T,
	}
	pcPrepRot := pcPrep
	pcPrepRot.QFullAddr = qFullRot.Addr
	pcPrepRot.Flags = 1 // pre-rotate Q for SplitKV

	pcBMS := SealKVBlockMeanPushConst{
		WinKVAddr: winKV.Addr, MeanAddr: meanBuf.Addr,
		ResNormAddr: resNorm.Addr, ResScaleAddr: resSc.Addr,
		StartBlock: sealedBeg / 16,
	}
	pcVitK := SealKVViterbiPushConst{
		ResNormAddr: resNorm.Addr, ResScaleAddr: resSc.Addr, CodebookAddr: cbBuf.Addr,
		CacheCodeAddr: kCode.Addr, CacheScaleAddr: kSc.Addr, PageToSlotAddr: p2s.Addr,
		StartTok: sealedBeg, Side: 0,
	}
	pcVitV := pcVitK
	pcVitV.CacheCodeAddr = vCode.Addr
	pcVitV.CacheScaleAddr = vSc.Addr
	pcVitV.Side = 1

	pcAttn := SealKVAttnPushConst{
		QFullAddr: qFull.Addr, KCacheAddr: kCode.Addr, VCacheAddr: vCode.Addr,
		KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		SelAddr: selBuf.Addr, WidthsAddr: widBuf.Addr, OutAddr: outRef.Addr,
		PageToSlotAddr: p2s.Addr, SinkKVAddr: sinkKV.Addr, WinKVAddr: winKV.Addr,
		MeanAddr: meanBuf.Addr, CodebookAddr: cbBuf.Addr,
		SelStride: T, SealedEnd: sealedEnd,
	}
	pcV5 := SealKVAttnV5PushConst{
		QFullAddr: qFull.Addr, KCacheAddr: kCode.Addr, VCacheAddr: vCode.Addr,
		KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		SelAddr: selBuf.Addr, WidthsAddr: widBuf.Addr, OutAddr: outV5.Addr,
		PageToSlotAddr: p2s.Addr, SinkKVAddr: sinkKV.Addr, WinKVAddr: winKV.Addr,
		MeanAddr: meanBuf.Addr, CodebookAddr: cbBuf.Addr,
		SelStrideAndFlags: PackSealV5StrideFlags(T, 0, false), SealedEnd: sealedEnd,
	}
	pcStg := SealStageToFP16RotPushConst{
		KCacheAddr: kCode.Addr, VCacheAddr: vCode.Addr, KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		PageToSlotAddr: p2s.Addr, SinkKVAddr: sinkKV.Addr, WinKVAddr: winKV.Addr,
		MeanAddr: meanBuf.Addr, CodebookAddr: cbBuf.Addr, DstDescAddr: dstDesc.Addr,
		StartPageOrDst: 0, PageCount: maxPages, SealedEnd: sealedEnd, Flags: 1,
	}
	pcF16 := SealAttnF16RotPushConst{
		QFullAddr: qFull.Addr, StageKAddr: stgK.Addr, StageVAddr: stgV.Addr,
		SelAddr: selBuf.Addr, WidthsAddr: widBuf.Addr, OutAddr: outF16Rot.Addr,
		SelStrideAndFlags: PackSealV5StrideFlags(T, 0, false),
	}
	pcSpl1 := SealKVSplitS1PushConst{
		QFullAddr: qFullRot.Addr, KCacheAddr: kCode.Addr, VCacheAddr: vCode.Addr,
		KScaleAddr: kSc.Addr, VScaleAddr: vSc.Addr,
		SelAddr: selBuf.Addr, WidthsAddr: widBuf.Addr, PartAddr: partBuf.Addr,
		PageToSlotAddr: p2s.Addr, SinkKVAddr: sinkKV.Addr, WinKVAddr: winKV.Addr,
		MeanAddr: meanBuf.Addr, CodebookAddr: cbBuf.Addr,
		SelStrideAndSplit: PackSealSplitStrideNum(T, numSplits), SealedEnd: sealedEnd,
	}
	pcSpl2 := QSAAttentionSplitReducePushConst{
		PartAddr: partBuf.Addr, QFullAddr: qFull.Addr, OutAddr: outSplit.Addr, NumSplits: numSplits,
	}

	rec.Reset()
	if err := rec.DispatchDirectArgs(kPrep, hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pcPrep), uint64(unsafe.Sizeof(pcPrep))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kPrep, hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pcPrepRot), uint64(unsafe.Sizeof(pcPrepRot))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kBMS, hsa.D3(256, 1, 1), hsa.D3(numBlocks, 2, 2), unsafe.Pointer(&pcBMS), uint64(unsafe.Sizeof(pcBMS))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kVit4, hsa.D3(64, 1, 1), hsa.D3((sealedEnd-sealedBeg)*4, 1, 1), unsafe.Pointer(&pcVitK), uint64(unsafe.Sizeof(pcVitK))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kVit4, hsa.D3(64, 1, 1), hsa.D3((sealedEnd-sealedBeg)*4, 1, 1), unsafe.Pointer(&pcVitV), uint64(unsafe.Sizeof(pcVitV))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kAttn, hsa.D3(256, 1, 1), hsa.D3(24, T, 1), unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kV5, hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcV5), uint64(unsafe.Sizeof(pcV5))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kStg, hsa.D3(256, 1, 1), hsa.D3(maxPages, 1, 1), unsafe.Pointer(&pcStg), uint64(unsafe.Sizeof(pcStg))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kF16, hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcF16), uint64(unsafe.Sizeof(pcF16))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kSpl1, hsa.D3(384, 1, 1), hsa.D3(2, T, numSplits), unsafe.Pointer(&pcSpl1), uint64(unsafe.Sizeof(pcSpl1))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kSpl2, hsa.D3(32, 1, 1), hsa.D3(24, T, 1), unsafe.Pointer(&pcSpl2), uint64(unsafe.Sizeof(pcSpl2))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("SealKV E2E submit: %v", err)
	}

	// Compare last token (attending to all 3 regions: Sink + Sealed + Window) across all 4 attention kernels!
	base := (T - 1) * 24 * 256
	n := 24 * 256
	checkVs := func(name string, got []float32, tol float32) {
		ref := outRef.F32Slice()[base : base+n]
		g := got[base : base+n]
		var maxDiff float32
		var dot, nr, ng float64
		for i := range n {
			d := float32(math.Abs(float64(ref[i] - g[i])))
			if d > maxDiff {
				maxDiff = d
			}
			dot += float64(ref[i]) * float64(g[i])
			nr += float64(ref[i]) * float64(ref[i])
			ng += float64(g[i]) * float64(g[i])
		}
		cos := dot / math.Sqrt(nr*ng)
		if math.IsNaN(cos) || cos < 0.9999 || maxDiff > tol {
			t.Fatalf("SealKV %s mismatch: cos=%.7f maxDiff=%.6g (tol=%.4g)", name, cos, maxDiff, tol)
		}
		t.Logf("SealKV %s PASS (cos=%.7f, maxDiff=%.6g)", name, cos, maxDiff)
	}
	checkVs("PrefillV5(WMMA)", outV5.F32Slice(), 2e-3)
	checkVs("StageFP16Rot+F16Rot(WMMA)", outF16Rot.F32Slice(), 2e-3)
	checkVs("SplitKV(Stage1+Reduce)", outSplit.F32Slice(), 5e-4)
}
