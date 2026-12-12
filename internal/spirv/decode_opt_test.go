package spirv

import (
	"math"
	"os"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestPhase4DecodeOptimizedKernels(t *testing.T) {
	const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)
	qp, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qp)

	upload := func(src []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(src)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		copy(unsafe.Slice((*byte)(p), len(src)), src)
		return b
	}

	// 1. Benchmark & verify Q8_0 T32-SoA on blk.0.attn_qkv.weight (26.56 MB)
	t.Run("Q8_0_SoA_attn_qkv", func(t *testing.T) {
		ti := f.TensorMap["blk.0.attn_qkv.weight"]
		raw, _ := f.RawBytes(ti)
		cols, rows := int(ti.Dims[0]), int(ti.Dims[1])
		repacked, err := quant.RepackQ8_0ToSoA(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		pipe, err := ctx.CreateComputePipeline(MatVecQ8_0_SoAShader(), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		wBuf := upload(repacked)
		defer ctx.DestroyBuffer(wBuf)
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(((i*31)%19)-9) * 0.05
		}
		xBuf := upload(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), cols*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := upload(make([]byte, rows*4))
		defer ctx.DestroyBuffer(yBuf)
		yGot := unsafe.Slice((*float32)(yBuf.Mapped), rows)

		pc := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+3)/4), 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		var bestUs float64 = 1e18
		for w := 0; w < 60; w++ {
			_ = ctx.SubmitAndWait(0, cb)
			if w >= 20 {
				ts, _ := ctx.GetTimestamps(qp, 0, 2)
				u := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
				if u < bestUs {
					bestUs = u
				}
			}
		}
		us := bestUs
		gbps := (float64(len(repacked)) / 1e9) / (us / 1e6)

		yRef := make([]float32, rows)
		quant.MatVecF32(gguf.TypeQ8_0, raw, rows, cols, x, yRef)
		maxDiff := 0.0
		for i := range yRef {
			if d := math.Abs(float64(yGot[i] - yRef[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("Q8_0_SoA mismatch: maxDiff=%v", maxDiff)
		}
		t.Logf("Q8_0_SoA [10240x2560] (26.56 MB): maxDiff=%.2e, GPU=%.1f us -> %.1f GB/s", maxDiff, us, gbps)
	})

	uploadDeviceLocal := func(src []byte) *vk.Buffer {
		stage := upload(src)
		defer ctx.DestroyBuffer(stage)
		dst, err := ctx.CreateBuffer(uint64(len(src)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			t.Fatal(err)
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stage, 0, dst, 0, uint64(len(src)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dst
	}

	// 2. Benchmark & verify Q6_K_Fast on output.weight (521.47 MB, 248,320 rows!)
	t.Run("Q6_K_Fast_lm_head", func(t *testing.T) {
		ti := f.TensorMap["output.weight"]
		raw, _ := f.RawBytes(ti)
		cols, rows := int(ti.Dims[0]), int(ti.Dims[1])
		pipe, err := ctx.CreateComputePipeline(MatVecQ6_K_FastShader(), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		wBuf := uploadDeviceLocal(raw)
		defer ctx.DestroyBuffer(wBuf)
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(((i*17)%23)-11) * 0.05
		}
		xBuf := upload(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), cols*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := upload(make([]byte, rows*4))
		defer ctx.DestroyBuffer(yBuf)
		yGot := unsafe.Slice((*float32)(yBuf.Mapped), rows)

		pc := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+3)/4), 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		var bestUs float64 = 1e18
		for w := 0; w < 60; w++ {
			_ = ctx.SubmitAndWait(0, cb)
			if w >= 20 {
				ts, _ := ctx.GetTimestamps(qp, 0, 2)
				u := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
				if u < bestUs {
					bestUs = u
				}
			}
		}
		us := bestUs
		gbps := (float64(len(raw)) / 1e9) / (us / 1e6)

		// Verify first 256 rows against CPU reference
		yRef := make([]float32, 256)
		rb, _ := ti.RowBytes()
		quant.MatVecF32(gguf.TypeQ6_K, raw[:256*rb], 256, cols, x, yRef)
		maxDiff := 0.0
		for i := 0; i < 256; i++ {
			if d := math.Abs(float64(yGot[i] - yRef[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("Q6_K_Fast mismatch: maxDiff=%v", maxDiff)
		}
		t.Logf("Q6_K_Fast lm_head [248320x2560] (521.5 MB): maxDiff=%.2e, GPU=%.1f us (%.2f ms) -> %.1f GB/s", maxDiff, us, us/1000.0, gbps)

		// Also benchmark Batch T=4 (4 tokens verified in ONE single pass over output.weight!)
		pipeB4, err := ctx.CreateComputePipeline(MatVecQ6_K_BatchShader(4), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pipeB4)
		x4 := make([]float32, 4*cols)
		for b := 0; b < 4; b++ {
			for i := 0; i < cols; i++ {
				x4[b*cols+i] = float32(((i*(17+b*2))%23)-11) * 0.05
			}
		}
		x4Buf := upload(unsafe.Slice((*byte)(unsafe.Pointer(&x4[0])), 4*cols*4))
		defer ctx.DestroyBuffer(x4Buf)
		y4Buf := upload(make([]byte, 4*rows*4))
		defer ctx.DestroyBuffer(y4Buf)
		y4Got := unsafe.Slice((*float32)(y4Buf.Mapped), 4*rows)
		pc4 := MatVecPushConst{WAddr: wBuf.BDA, XAddr: x4Buf.BDA, YAddr: y4Buf.BDA, Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pipeB4, unsafe.Pointer(&pc4), uint32(unsafe.Sizeof(pc4)), uint32((rows+3)/4), 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		var bestUs4 float64 = 1e18
		for w := 0; w < 40; w++ {
			_ = ctx.SubmitAndWait(0, cb)
			if w >= 10 {
				ts4, _ := ctx.GetTimestamps(qp, 0, 2)
				u := float64(ts4[1]-ts4[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
				if u < bestUs4 {
					bestUs4 = u
				}
			}
		}
		us4 := bestUs4
		gbps4 := (float64(len(raw)) / 1e9) / (us4 / 1e6)
		maxDiff4 := 0.0
		for b := 0; b < 4; b++ {
			quant.MatVecF32(gguf.TypeQ6_K, raw[:64*rb], 64, cols, x4[b*cols:(b+1)*cols], yRef[:64])
			for i := 0; i < 64; i++ {
				if d := math.Abs(float64(y4Got[b*rows+i] - yRef[i])); d > maxDiff4 {
					maxDiff4 = d
				}
			}
		}
		if maxDiff4 > 1e-4 {
			t.Fatalf("Q6_K_Batch4 mismatch: maxDiff=%v", maxDiff4)
		}
		t.Logf("Q6_K_Batch4 lm_head [4 x 248320x2560]: maxDiff=%.2e, GPU=%.1f us (%.2f ms total = %.2f ms/tok) -> %.1f GB/s",
			maxDiff4, us4, us4/1000.0, us4/4000.0, gbps4)
	})

	// 3. Benchmark & verify MultiExpertGateUpSwiGLU + MultiExpertDownAccum (8 experts fused in 2 dispatches!)
	t.Run("MultiExpert_8Hits_IQ2S_IQ4NL", func(t *testing.T) {
		gTi := f.TensorMap["blk.3.ffn_gate_exps.weight"]
		uTi := f.TensorMap["blk.3.ffn_up_exps.weight"]
		dTi := f.TensorMap["blk.3.ffn_down_exps.weight"]
		gRaw, _ := f.RawBytes(gTi)
		uRaw, _ := f.RawBytes(uTi)
		dRaw, _ := f.RawBytes(dTi)
		gSz := gTi.SizeBytes / 512
		uSz := uTi.SizeBytes / 512
		dSz := dTi.SizeBytes / 512

		pGU, err := ctx.CreateComputePipeline(MultiExpertGateUpSwiGLUShader(gguf.TypeIQ2_S), uint32(unsafe.Sizeof(MultiExpertPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pGU)
		pDn, err := ctx.CreateComputePipeline(MultiExpertDownAccumShader(gguf.TypeIQ4_NL), uint32(unsafe.Sizeof(MultiExpertPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pDn)

		lutS := upload(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8))
		defer ctx.DestroyBuffer(lutS)
		lutIQ4 := upload(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16))
		defer ctx.DestroyBuffer(lutIQ4)

		const nHits = 8
		const D, FFN = 2560, 640
		x := make([]float32, D)
		for i := range x {
			x[i] = float32(((i*13)%17)-8) * 0.05
		}
		xBuf := upload(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), D*4))
		defer ctx.DestroyBuffer(xBuf)
		hidBuf := upload(make([]byte, nHits*FFN*4))
		defer ctx.DestroyBuffer(hidBuf)
		outBuf := upload(make([]byte, D*4))
		defer ctx.DestroyBuffer(outBuf)
		outGot := unsafe.Slice((*float32)(outBuf.Mapped), D)

		var plan [nHits]HitPlanEntry
		var wBufs []*vk.Buffer
		refOut := make([]float32, D)
		for h := 0; h < nHits; h++ {
			gb := uploadDeviceLocal(gRaw[uint64(h)*gSz : uint64(h+1)*gSz])
			ub := uploadDeviceLocal(uRaw[uint64(h)*uSz : uint64(h+1)*uSz])
			db := uploadDeviceLocal(dRaw[uint64(h)*dSz : uint64(h+1)*dSz])
			wBufs = append(wBufs, gb, ub, db)
			wt := float32(1.0) / float32(nHits)
			plan[h] = HitPlanEntry{BDAGate: gb.BDA, BDAUp: ub.BDA, BDADown: db.BDA, Weight: wt}

			gv := make([]float32, FFN)
			uv := make([]float32, FFN)
			dv := make([]float32, D)
			quant.MatVecF32(gguf.TypeIQ2_S, gRaw[uint64(h)*gSz:uint64(h+1)*gSz], FFN, D, x, gv)
			quant.MatVecF32(gguf.TypeIQ2_S, uRaw[uint64(h)*uSz:uint64(h+1)*uSz], FFN, D, x, uv)
			for i := 0; i < FFN; i++ {
				gv[i] = float32(float64(gv[i])/(1.0+math.Exp(-float64(gv[i])))) * uv[i]
			}
			quant.MatVecF32(gguf.TypeIQ4_NL, dRaw[uint64(h)*dSz:uint64(h+1)*dSz], D, FFN, gv, dv)
			for i := 0; i < D; i++ {
				refOut[i] += wt * dv[i]
			}
		}
		defer func() {
			for _, b := range wBufs {
				ctx.DestroyBuffer(b)
			}
		}()

		planBuf := upload(unsafe.Slice((*byte)(unsafe.Pointer(&plan[0])), nHits*int(unsafe.Sizeof(HitPlanEntry{}))))
		defer ctx.DestroyBuffer(planBuf)

		pcGU := MultiExpertPushConst{PlanAddr: planBuf.BDA, XAddr: xBuf.BDA, OutAddr: hidBuf.BDA, LutAddr: lutS.BDA, NumHits: nHits, Rows: FFN, Cols: D}
		pcDn := MultiExpertPushConst{PlanAddr: planBuf.BDA, XAddr: hidBuf.BDA, OutAddr: outBuf.BDA, LutAddr: lutIQ4.BDA, NumHits: nHits, Rows: D, Cols: FFN}

		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pGU, unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), FFN/4, nHits, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pDn, unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), D/4, 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)

		// Warmup + measure (resetting outBuf before final verify run)
		var bestUs float64 = 1e18
		for w := 0; w < 100; w++ {
			clear(outGot)
			_ = ctx.SubmitAndWait(0, cb)
			if w >= 40 {
				ts, _ := ctx.GetTimestamps(qp, 0, 2)
				u := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
				if u < bestUs {
					bestUs = u
				}
			}
		}
		us := bestUs
		totalBytes := float64(nHits) * float64(gSz+uSz+dSz)
		gbps := (totalBytes / 1e9) / (us / 1e6)

		maxDiff := 0.0
		for i := 0; i < D; i++ {
			if d := math.Abs(float64(outGot[i] - refOut[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("MultiExpert mismatch: maxDiff=%v", maxDiff)
		}
		t.Logf("MultiExpert 8 hits (%.2f MB, ONLY 2 dispatches): maxDiff=%.2e, GPU=%.1f us -> %.1f GB/s",
			totalBytes/(1<<20), maxDiff, us, gbps)
	})
}
