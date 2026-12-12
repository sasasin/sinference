package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/vk"
)

func TestBatchDecodeShadersR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	allocF32 := func(n int) (*vk.Buffer, []float32) {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		sl := unsafe.Slice((*float32)(p), n)
		clear(sl)
		return b, sl
	}

	// 1. Compile check ALL batched decode pipelines (including Q2_0 for MTP!)
	t.Run("CompileAll", func(t *testing.T) {
		for _, bt := range []int{1, 2, 3, 4} {
			for _, pair := range []struct {
				name string
				code []uint32
			}{
				{"Q8_0_SoA", MatVecQ8_0_SoA_BatchShader(bt)},
				{"Q6_K", MatVecQ6_K_BatchShader(bt)},
				{"BF16", MatVecBF16_BatchShader(bt)},
				{"F32", MatVecF32_BatchShader(bt)},
			} {
				p, err := ctx.CreateComputePipeline(pair.code, uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
				if err != nil {
					t.Fatalf("compile %s(T=%d): %v", pair.name, bt, err)
				}
				ctx.DestroyComputePipeline(p)
			}
		}
		for _, gt := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeQ2_0} {
			p, err := ctx.CreateComputePipeline(BatchMultiExpertGateUpSwiGLUShader(gt), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatalf("compile BatchGateUp(%s): %v", gt, err)
			}
			ctx.DestroyComputePipeline(p)
		}
		for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
			p, err := ctx.CreateComputePipeline(BatchMultiExpertDownAccumShader(dt), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatalf("compile BatchDown(%s): %v", dt, err)
			}
			ctx.DestroyComputePipeline(p)
		}
	})

	// 2. Verify GDNRecurrenceBatch(T=4) + GDNStateCommit(acceptedK=2) is bit-identical to running 2 sequential T=1 steps!
	t.Run("GDNBatchAndPartialRollback", func(t *testing.T) {
		pRec, err := ctx.CreateComputePipeline(GDNRecurrenceBatchShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pRec)
		pCom, err := ctx.CreateComputePipeline(GDNStateCommitShader(), 24, 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pCom)

		const T = 4
		const K = 2
		qkvB, qkvH := allocF32(T * 10240)
		defer ctx.DestroyBuffer(qkvB)
		zB, zH := allocF32(T * 6144)
		defer ctx.DestroyBuffer(zB)
		aB, aH := allocF32(T * 48)
		defer ctx.DestroyBuffer(aB)
		bB, bH := allocF32(T * 48)
		defer ctx.DestroyBuffer(bB)
		dtB, dtH := allocF32(48)
		defer ctx.DestroyBuffer(dtB)
		ssmAB, ssmAH := allocF32(48)
		defer ctx.DestroyBuffer(ssmAB)
		nwB, nwH := allocF32(128)
		defer ctx.DestroyBuffer(nwB)

		stRefB, stRefH := allocF32(48 * 128 * 128)
		defer ctx.DestroyBuffer(stRefB)
		stBatB, stBatH := allocF32(48 * 128 * 128)
		defer ctx.DestroyBuffer(stBatB)
		stWrkB, _ := allocF32(48 * 128 * 128)
		defer ctx.DestroyBuffer(stWrkB)
		logB, _ := allocF32(T * 48 * 257)
		defer ctx.DestroyBuffer(logB)
		outRefB, outRefH := allocF32(T * 6144)
		defer ctx.DestroyBuffer(outRefB)
		outBatB, outBatH := allocF32(T * 6144)
		defer ctx.DestroyBuffer(outBatB)

		for i := range qkvH {
			qkvH[i] = float32(((i*17)%29)-14) * 0.02
		}
		for i := range zH {
			zH[i] = float32(((i*13)%19)-9) * 0.05
		}
		for i := range aH {
			aH[i] = float32(((i*7)%11)-5) * 0.1
			bH[i] = float32(((i*5)%11)-5) * 0.1
		}
		for i := range dtH {
			dtH[i] = -0.2
			ssmAH[i] = -0.5
		}
		for i := range nwH {
			nwH[i] = 1.0 + float32(i)*0.001
		}
		for i := range stRefH {
			v := float32(((i*23)%17)-8) * 0.01
			stRefH[i] = v
			stBatH[i] = v
		}

		// Reference: run K=2 sequential T=1 steps in-place on stRefB
		for step := 0; step < K; step++ {
			pc := GDNRecurrenceBatchPushConst{
				QKVAddr: qkvB.BDA + uint64(step*10240*4), ZAddr: zB.BDA + uint64(step*6144*4),
				AlphaAddr: aB.BDA + uint64(step*48*4), BetaAddr: bB.BDA + uint64(step*48*4),
				DtBiasAddr: dtB.BDA, SSMAAdr: ssmAB.BDA, NormWAddr: nwB.BDA,
				StateAddr: stRefB.BDA, WorkStateAddr: stRefB.BDA, LogAddr: logB.BDA,
				OutAddr: outRefB.BDA + uint64(step*6144*4),
				BatchT: 1, CommitMode: 1,
			}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pRec, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 48, 1, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
		}

		// Batched speculative verify: run T=4 with CommitMode=0, then commit acceptedK=2 onto stBatB
		pcBat := GDNRecurrenceBatchPushConst{
			QKVAddr: qkvB.BDA, ZAddr: zB.BDA, AlphaAddr: aB.BDA, BetaAddr: bB.BDA,
			DtBiasAddr: dtB.BDA, SSMAAdr: ssmAB.BDA, NormWAddr: nwB.BDA,
			StateAddr: stBatB.BDA, WorkStateAddr: stWrkB.BDA, LogAddr: logB.BDA,
			OutAddr: outBatB.BDA, BatchT: T, CommitMode: 0,
		}
		var pcCom struct {
			StateAddr uint64
			LogAddr   uint64
			AcceptedK uint32
			Pad       uint32
		}
		pcCom.StateAddr = stBatB.BDA
		pcCom.LogAddr = logB.BDA
		pcCom.AcceptedK = K

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRec, unsafe.Pointer(&pcBat), uint32(unsafe.Sizeof(pcBat)), 48, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pCom, unsafe.Pointer(&pcCom), 24, 48, 4, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// Verify outputs for steps 0..K-1 AND committed state are BIT-EXACT (maxDiff == 0)!
		maxOutDiff := 0.0
		for i := 0; i < K*6144; i++ {
			if d := math.Abs(float64(outBatH[i] - outRefH[i])); d > maxOutDiff {
				maxOutDiff = d
			}
		}
		maxStDiff := 0.0
		for i := range stRefH {
			if d := math.Abs(float64(stBatH[i] - stRefH[i])); d > maxStDiff {
				maxStDiff = d
			}
		}
		if maxOutDiff > 0 || maxStDiff > 0 {
			t.Fatalf("GDN rollback drift: maxOutDiff=%e maxStDiff=%e", maxOutDiff, maxStDiff)
		}
		t.Logf("GDN T=4 -> Commit K=2: maxOutDiff=%.1e, maxStateDiff=%.1e (0-ULP BIT-EXACT!)", maxOutDiff, maxStDiff)
	})
}

func TestPhase4FastShadersR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	allocHost := func(bytes uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		clear(unsafe.Slice((*byte)(p), bytes))
		return b, p
	}

	t.Run("CompileAllNewPipelines", func(t *testing.T) {
		for bt := 1; bt <= 4; bt++ {
			p, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_SmallRowsBatchShader(bt), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
			if err != nil {
				t.Fatalf("MatVecQ8_0_SoA_SmallRowsBatch(%d): %v", bt, err)
			}
			ctx.DestroyComputePipeline(p)
		}
		for _, gt := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeQ2_0} {
			p, err := ctx.CreateComputePipeline(BatchUniqueExpertGateUpSwiGLUShader(gt), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatalf("BatchUniqueGateUp(%s): %v", gt, err)
			}
			ctx.DestroyComputePipeline(p)
		}
		for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
			p, err := ctx.CreateComputePipeline(BatchUniqueExpertDownShader(dt), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatalf("BatchUniqueDown(%s): %v", dt, err)
			}
			ctx.DestroyComputePipeline(p)
		}
		pRed, err := ctx.CreateComputePipeline(ReduceExpertDownShader(), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
		if err != nil {
			t.Fatalf("ReduceExpertDown: %v", err)
		}
		ctx.DestroyComputePipeline(pRed)

		pPLE, err := ctx.CreateComputePipeline(PLEApplyBatchShader(), uint32(unsafe.Sizeof(PLEBatchPushConst{})), 32)
		if err != nil {
			t.Fatalf("PLEApplyBatch: %v", err)
		}
		ctx.DestroyComputePipeline(pPLE)

		pPLECom, err := ctx.CreateComputePipeline(PLECommitShader(), uint32(unsafe.Sizeof(PLEBatchPushConst{})), 32)
		if err != nil {
			t.Fatalf("PLECommit: %v", err)
		}
		ctx.DestroyComputePipeline(pPLECom)
	})

	t.Run("MTPRouterTop10_And_ArgmaxTop1Prob", func(t *testing.T) {
		pRouter, err := ctx.CreateComputePipeline(MTPRouterTop10Shader(), uint32(unsafe.Sizeof(MTPRouterTop10PushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pRouter)
		pArgmax, err := ctx.CreateComputePipeline(ArgmaxTop1ProbShader(), uint32(unsafe.Sizeof(ArgmaxTop1ProbPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pArgmax)

		rB, rP := allocHost(512 * 4)
		defer ctx.DestroyBuffer(rB)
		rH := unsafe.Slice((*float32)(rP), 512)
		for i := range rH {
			rH[i] = float32(math.Sin(float64(i)*1.37)) * 3.0
		}
		rH[42] = 5.5
		rH[100] = 5.5 // tie with 42 -> 42 must win first!

		xB, xP := allocHost(2560 * 4)
		defer ctx.DestroyBuffer(xB)
		wB, wP := allocHost(2560 * 4)
		defer ctx.DestroyBuffer(wB)
		xH := unsafe.Slice((*float32)(xP), 2560)
		wH := unsafe.Slice((*float32)(wP), 2560)
		var wantDot float64
		for i := range xH {
			xH[i] = float32((i%13)-6) * 0.05
			wH[i] = float32((i%7)-3) * 0.02
			wantDot += float64(xH[i]) * float64(wH[i])
		}
		wantSG := float32(1.0 / (1.0 + math.Exp(-wantDot)))

		planB, planP := allocHost(10 * 32)
		defer ctx.DestroyBuffer(planB)
		rngB, rngP := allocHost(16)
		defer ctx.DestroyBuffer(rngB)
		planH := unsafe.Slice((*BatchHitPlanEntry)(planP), 10)
		rngH := unsafe.Slice((*BatchTokenRange)(rngP), 1)

		pcR := MTPRouterTop10PushConst{
			RouterAddr: rB.BDA, XAddr: xB.BDA, ShGateWAddr: wB.BDA,
			PlanAddr: planB.BDA, RangesAddr: rngB.BDA,
			ExpGateUpBDA: 0x10000, ExpDownBDA: 0x20000,
			ExpGUStride: 1000, ExpUpOff: 500, ExpDnStride: 400, D: 2560,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRouter, unsafe.Pointer(&pcR), uint32(unsafe.Sizeof(pcR)), 1, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		if planH[0].BDAGate != 0x10000+42*1000 || planH[1].BDAGate != 0x10000+100*1000 {
			t.Fatalf("tie-break/top-2 mismatch: got [0]=%x [1]=%x", planH[0].BDAGate, planH[1].BDAGate)
		}
		if math.Abs(float64(rngH[0].SharedScale-wantSG)) > 1e-5 {
			t.Fatalf("SharedScale mismatch: got %f want %f", rngH[0].SharedScale, wantSG)
		}
		var sumW float32
		for k := 0; k < 10; k++ {
			sumW += planH[k].Weight
		}
		if math.Abs(float64(sumW-1.0)) > 1e-5 {
			t.Fatalf("weights sum != 1: %f", sumW)
		}
		t.Logf("MTPRouterTop10 PASS: top0=42, top1=100, sg=%.6f (want %.6f), sumW=%.6f", rngH[0].SharedScale, wantSG, sumW)

		// Test ArgmaxTop1Prob over 58,625 logits
		const nLog = 58625
		lB, lP := allocHost(nLog * 4)
		defer ctx.DestroyBuffer(lB)
		oB, oP := allocHost(8)
		defer ctx.DestroyBuffer(oB)
		lH := unsafe.Slice((*float32)(lP), nLog)
		for i := range lH {
			lH[i] = float32(math.Sin(float64(i)*0.11)) * 2.0
		}
		lH[31415] = 12.345
		var wantSumP float64
		for _, v := range lH {
			d := float64(v - 12.345)
			if d > -20.0 {
				wantSumP += math.Exp(d)
			}
		}
		wantProb := float32(1.0 / wantSumP)

		pcA := ArgmaxTop1ProbPushConst{LogitsAddr: lB.BDA, OutAddr: oB.BDA, Count: nLog}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pArgmax, unsafe.Pointer(&pcA), uint32(unsafe.Sizeof(pcA)), 1, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		gotIdx := *(*uint32)(oP)
		gotProb := *(*float32)(unsafe.Add(oP, 4))
		if gotIdx != 31415 || math.Abs(float64(gotProb-wantProb)) > 1e-5 {
			t.Fatalf("ArgmaxTop1Prob mismatch: got (%d, %f) want (31415, %f)", gotIdx, gotProb, wantProb)
		}
		t.Logf("ArgmaxTop1Prob PASS: idx=%d, prob=%.6f (want %.6f)", gotIdx, gotProb, wantProb)
	})

	t.Run("PLEApplyBatch_And_Commit_MatchesCPU", func(t *testing.T) {
		pApply, err := ctx.CreateComputePipeline(PLEApplyBatchShader(), uint32(unsafe.Sizeof(PLEBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pApply)
		pCom, err := ctx.CreateComputePipeline(PLECommitShader(), uint32(unsafe.Sizeof(PLEBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pCom)

		const T = 4
		const K = 2
		rB, rP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(rB)
		kB, kP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(kB)
		vB, vP := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(vB)
		nkB, nkP := allocHost(10240 * 4)
		defer ctx.DestroyBuffer(nkB)
		nqB, nqP := allocHost(10240 * 4)
		defer ctx.DestroyBuffer(nqB)
		ncB, ncP := allocHost(10240 * 4)
		defer ctx.DestroyBuffer(ncB)
		cwB, cwP := allocHost(10240 * 4 * 4)
		defer ctx.DestroyBuffer(cwB)
		hB, hP := allocHost(9 * 10240 * 4)
		defer ctx.DestroyBuffer(hB)
		pB, pP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(pB)

		rH := unsafe.Slice((*float32)(rP), T*10240)
		kH := unsafe.Slice((*float32)(kP), T*10240)
		vH := unsafe.Slice((*float32)(vP), T*2560)
		nkH := unsafe.Slice((*float32)(nkP), 10240)
		nqH := unsafe.Slice((*float32)(nqP), 10240)
		ncH := unsafe.Slice((*float32)(ncP), 10240)
		cwH := unsafe.Slice((*float32)(cwP), 10240*4)
		hH := unsafe.Slice((*float32)(hP), 9*10240)
		_ = pP

		for i := range rH {
			rH[i] = float32(math.Sin(float64(i)*0.013)) * 0.5
			kH[i] = float32(math.Cos(float64(i)*0.017)) * 0.5
		}
		for i := range vH {
			vH[i] = float32(math.Sin(float64(i)*0.029)) * 0.4
		}
		for i := 0; i < 10240; i++ {
			nkH[i] = 1.0 + float32(i%5)*0.05
			nqH[i] = 1.0 - float32(i%7)*0.03
			ncH[i] = 0.9 + float32(i%3)*0.1
			for j := 0; j < 4; j++ {
				cwH[i*4+j] = 0.25 * float32(j+1) * 0.3
			}
		}
		for i := range hH {
			hH[i] = float32(math.Sin(float64(i)*0.007)) * 0.2
		}

		// CPU reference
		rRef := append([]float32(nil), rH...)
		var histRef [9][]float32
		for i := 0; i < 9; i++ {
			histRef[i] = append([]float32(nil), hH[i*10240:(i+1)*10240]...)
		}
		var pendRef [T][]float32
		rmsCPU := func(dst, src, w []float32) {
			var ss float64
			for _, x := range src {
				ss += float64(x) * float64(x)
			}
			inv := float32(1.0 / math.Sqrt(ss/float64(len(src))+1e-6))
			for i, x := range src {
				dst[i] = x * inv * w[i]
			}
		}
		invSqrtD := 1.0 / math.Sqrt(2560.0)
		var histWork [9][]float32
		copy(histWork[:], histRef[:])
		for step := 0; step < T; step++ {
			kn := make([]float32, 10240)
			qn := make([]float32, 10240)
			gated := make([]float32, 10240)
			normed := make([]float32, 10240)
			for c := 0; c < 4; c++ {
				off := c * 2560
				rmsCPU(kn[off:off+2560], kH[step*10240+off:step*10240+off+2560], nkH[off:off+2560])
				rmsCPU(qn[off:off+2560], rRef[step*10240+off:step*10240+off+2560], nqH[off:off+2560])
				var dot float64
				for d := 0; d < 2560; d++ {
					dot += float64(kn[off+d]) * float64(qn[off+d])
				}
				sc := dot * invSqrtD
				absSc := math.Abs(sc)
				if absSc < 1e-6 {
					absSc = 1e-6
				}
				ss := math.Sqrt(absSc)
				if sc < 0 {
					ss = -ss
				}
				g := float32(1.0 / (1.0 + math.Exp(-ss)))
				for d := 0; d < 2560; d++ {
					gated[off+d] = vH[step*2560+d] * g
				}
				rmsCPU(normed[off:off+2560], gated[off:off+2560], ncH[off:off+2560])
			}
			for ch := 0; ch < 10240; ch++ {
				wb := ch * 4
				conv := cwH[wb+0]*histWork[0][ch] + cwH[wb+1]*histWork[3][ch] + cwH[wb+2]*histWork[6][ch] + cwH[wb+3]*normed[ch]
				siluConv := float32(float64(conv) / (1.0 + math.Exp(-float64(conv))))
				rRef[step*10240+ch] += gated[ch] + siluConv
			}
			pendRef[step] = normed
			for i := 0; i < 8; i++ {
				histWork[i] = histWork[i+1]
			}
			histWork[8] = normed
		}
		for step := 0; step < K; step++ {
			for i := 0; i < 8; i++ {
				histRef[i] = histRef[i+1]
			}
			histRef[8] = pendRef[step]
		}

		pc := PLEBatchPushConst{
			RAddr: rB.BDA, KeyAddr: kB.BDA, ValAddr: vB.BDA,
			NormKeyAddr: nkB.BDA, NormQAddr: nqB.BDA, NormConvAddr: ncB.BDA,
			ConvWAddr: cwB.BDA, HistAddr: hB.BDA, PendingAddr: pB.BDA, BatchT: T,
		}
		pcCom := pc
		pcCom.BatchT = K
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pApply, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 4, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pCom, unsafe.Pointer(&pcCom), uint32(unsafe.Sizeof(pcCom)), 10240/128, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		maxRDiff := 0.0
		for i := range rRef {
			if d := math.Abs(float64(rH[i] - rRef[i])); d > maxRDiff {
				maxRDiff = d
			}
		}
		maxHDiff := 0.0
		for s := 0; s < 9; s++ {
			for ch := 0; ch < 10240; ch++ {
				if d := math.Abs(float64(hH[s*10240+ch] - histRef[s][ch])); d > maxHDiff {
					maxHDiff = d
				}
			}
		}
		if maxRDiff > 1e-5 || maxHDiff > 1e-5 {
			t.Fatalf("PLE GPU mismatch: maxRDiff=%e maxHDiff=%e", maxRDiff, maxHDiff)
		}
		t.Logf("PLEApplyBatch(T=4)+Commit(K=2) PASS: maxRDiff=%.2e, maxHDiff=%.2e", maxRDiff, maxHDiff)
	})
}
