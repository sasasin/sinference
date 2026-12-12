package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestVisionKernelsAndMRoPE3D(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	mkPipe := func(name string, spv []uint32, pcSz uint32) *vk.ComputePipeline {
		validateSPIRVIfToolAvailable(t, name, spv)
		p, err := ctx.CreateComputePipeline(spv, pcSz, 32)
		if err != nil {
			t.Fatalf("compile %s: %v", name, err)
		}
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "Spilled VGPRs":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				}
			}
			t.Logf("[RADV] %-22s VGPR=%d Spill=%d Code=%dB LDS=%dB", name, vgpr, spill, code, lds)
			if spill > 0 {
				t.Errorf("%s has VGPR spill: %d", name, spill)
			}
		}
		return p
	}

	pLN := mkPipe("ViTLayerNorm", ViTLayerNormShader(), uint32(unsafe.Sizeof(ViTLayerNormPushConst{})))
	defer ctx.DestroyComputePipeline(pLN)
	pGemm := mkPipe("ViTBF16Gemm", ViTBF16GemmShader(), uint32(unsafe.Sizeof(ViTBF16GemmPushConst{})))
	defer ctx.DestroyComputePipeline(pGemm)
	pRoPE := mkPipe("ViT2DRoPE", ViT2DRoPEShader(), uint32(unsafe.Sizeof(ViT2DRoPEPushConst{})))
	defer ctx.DestroyComputePipeline(pRoPE)
	pAttn := mkPipe("ViTAttention", ViTAttentionShader(), uint32(unsafe.Sizeof(ViTAttentionPushConst{})))
	defer ctx.DestroyComputePipeline(pAttn)
	pMerge := mkPipe("ViTSpatialMerge", ViTSpatialMergeShader(), uint32(unsafe.Sizeof(ViTSpatialMergePushConst{})))
	defer ctx.DestroyComputePipeline(pMerge)

	// Also verify updated M-RoPE shaders compile cleanly with 0 spills!
	pPrefillNorm := mkPipe("PrefillQSANormRoPEKV", PrefillQSANormRoPEKVShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pPrefillNorm)
	pBatchNorm := mkPipe("QSANormRoPEKVBatch", QSANormRoPEKVBatchShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pBatchNorm)
	pQuantNorm := mkPipe("QSANormRoPEKVQuant", QSANormRoPEKVQuantShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pQuantNorm)
	pIdxPool := mkPipe("QSAIdxPoolK", QSAIdxPoolKShader(), uint32(unsafe.Sizeof(QSAIdxPoolPushConst{})))
	defer ctx.DestroyComputePipeline(pIdxPool)
	pIdxQ := mkPipe("QSAIdxNormQ", QSAIdxNormQShader(), uint32(unsafe.Sizeof(QSAIdxPoolPushConst{})))
	defer ctx.DestroyComputePipeline(pIdxQ)

	// Numerical parity test for 3D Interleaved M-RoPE [11, 11, 10, 0] in PrefillQSANormRoPEKV & QSANormRoPEKVBatch!
	const T = 4
	flags := vk.BufUsageStorage | vk.BufUsageBDA
	props := vk.MemPropHostVisible | vk.MemPropHostCoherent

	qBuf1, _ := ctx.CreateBuffer(T*24*512*4, flags, props, 0)
	defer ctx.DestroyBuffer(qBuf1)
	qBuf2, _ := ctx.CreateBuffer(T*24*512*4, flags, props, 0)
	defer ctx.DestroyBuffer(qBuf2)
	kInBuf, _ := ctx.CreateBuffer(T*2*256*4, flags, props, 0)
	defer ctx.DestroyBuffer(kInBuf)
	vInBuf, _ := ctx.CreateBuffer(T*2*256*4, flags, props, 0)
	defer ctx.DestroyBuffer(vInBuf)
	qnBuf, _ := ctx.CreateBuffer(256*4, flags, props, 0)
	defer ctx.DestroyBuffer(qnBuf)
	knBuf, _ := ctx.CreateBuffer(256*4, flags, props, 0)
	defer ctx.DestroyBuffer(knBuf)
	kcBuf, _ := ctx.CreateBuffer(16*2*256, flags, props, 0)
	defer ctx.DestroyBuffer(kcBuf)
	vcBuf, _ := ctx.CreateBuffer(16*2*256, flags, props, 0)
	defer ctx.DestroyBuffer(vcBuf)
	ksBuf, _ := ctx.CreateBuffer(16*2*4, flags, props, 0)
	defer ctx.DestroyBuffer(ksBuf)
	vsBuf, _ := ctx.CreateBuffer(16*2*4, flags, props, 0)
	defer ctx.DestroyBuffer(vsBuf)
	p3Buf, _ := ctx.CreateBuffer(T*3*4, flags, props, 0)
	defer ctx.DestroyBuffer(p3Buf)

	pQ1, _ := ctx.MapBuffer(qBuf1)
	pQ2, _ := ctx.MapBuffer(qBuf2)
	pQN, _ := ctx.MapBuffer(qnBuf)
	pKN, _ := ctx.MapBuffer(knBuf)
	pP3, _ := ctx.MapBuffer(p3Buf)
	hQ1 := unsafe.Slice((*float32)(pQ1), T*24*512)
	hQ2 := unsafe.Slice((*float32)(pQ2), T*24*512)
	hQN := unsafe.Slice((*float32)(pQN), 256)
	hKN := unsafe.Slice((*float32)(pKN), 256)
	hP3 := unsafe.Slice((*uint32)(pP3), T*3)

	for i := 0; i < 256; i++ {
		hQN[i] = 1.0
		hKN[i] = 1.0
	}
	for i := range hQ1 {
		v := float32(math.Sin(float64(i)*0.13 + 0.7))
		hQ1[i] = v
		hQ2[i] = v
	}
	// Distinct 3D (T, H, W) positions per token (simulating a 2x2 image at baseT=10!)
	pos3D := [T][3]uint32{{10, 10, 10}, {10, 10, 11}, {10, 11, 10}, {10, 11, 11}}
	for tIdx := 0; tIdx < T; tIdx++ {
		hP3[tIdx*3+0] = pos3D[tIdx][0]
		hP3[tIdx*3+1] = pos3D[tIdx][1]
		hP3[tIdx*3+2] = pos3D[tIdx][2]
	}

	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	pc1 := QSANormRoPEKVBatchPushConst{
		QFullAddr: qBuf1.BDA, KInAddr: kInBuf.BDA, VInAddr: vInBuf.BDA,
		QNormWAddr: qnBuf.BDA, KNormWAddr: knBuf.BDA,
		KCacheAddr: kcBuf.BDA, VCacheAddr: vcBuf.BDA, KScaleAddr: ksBuf.BDA, VScaleAddr: vsBuf.BDA,
		BasePos: 0, ResidentCells: 16, Pos3DAddr: p3Buf.BDA,
	}
	ctx.CmdBindDispatch(cb, pPrefillNorm, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), 4, T, 1)
	pc2 := pc1
	pc2.QFullAddr = qBuf2.BDA
	ctx.CmdBindDispatch(cb, pBatchNorm, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), 26, T, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("submit: %v", err)
	}

	// Verify exact CPU 3D Interleaved M-RoPE [11, 11, 10, 0] vs BOTH PrefillQSANormRoPEKV and QSANormRoPEKVBatch!
	var maxDiff1, maxDiff2 float64
	for tok := 0; tok < T; tok++ {
		base := tok * 24 * 512
		var orig [256]float32
		var sq float64
		for d := 0; d < 256; d++ {
			v := float32(math.Sin(float64(base+d)*0.13 + 0.7))
			orig[d] = v
			sq += float64(v) * float64(v)
		}
		invRMS := float32(1.0 / math.Sqrt(sq/256.0+1e-6))
		for d := 0; d < 256; d++ {
			orig[d] *= invRMS
		}
		for i := 0; i < 32; i++ {
			axis := i % 3
			p := float64(pos3D[tok][axis])
			theta := p * math.Pow(1e7, -2.0*float64(i)/64.0)
			c, s := float32(math.Cos(theta)), float32(math.Sin(theta))
			x0, x1 := orig[i], orig[i+32]
			orig[i] = x0*c - x1*s
			orig[i+32] = x0*s + x1*c
		}
		for d := 0; d < 64; d++ {
			if diff := math.Abs(float64(hQ1[base+d] - orig[d])); diff > maxDiff1 {
				maxDiff1 = diff
			}
			if diff := math.Abs(float64(hQ2[base+d] - orig[d])); diff > maxDiff2 {
				maxDiff2 = diff
			}
		}
	}
	t.Logf("3D Interleaved M-RoPE [11,11,10,0]: PrefillNorm maxDiff=%.2e | BatchNorm maxDiff=%.2e", maxDiff1, maxDiff2)
	if maxDiff1 > 1e-5 || maxDiff2 > 1e-5 {
		t.Fatalf("3D M-RoPE mismatch: prefill=%.2e batch=%.2e", maxDiff1, maxDiff2)
	}
}
