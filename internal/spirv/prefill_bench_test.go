package spirv

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillKernelProfileR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}

	// 1. Compare GEMM throughput at M=4096, N=6144, K=2560
	const M, N, K = 4096, 6144, 2560
	xB := allocDev(M * K * 4)
	wB := allocDev(N * K * 2)
	yB := allocDev(M * N * 4)
	xSc := allocDev(M * 40 * 4)
	wSc := allocDev(N * 40 * 4)
	defer func() {
		ctx.DestroyBuffer(xB); ctx.DestroyBuffer(wB); ctx.DestroyBuffer(yB)
		ctx.DestroyBuffer(xSc); ctx.DestroyBuffer(wSc)
	}()

	benchGemmTile := func(name string, spv []uint32, tileM uint32) {
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		defer ctx.DestroyComputePipeline(p)
		pc := PrefillGemmPushConst{XAddr: xB.BDA, WAddr: wB.BDA, YAddr: yB.BDA, XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA, M: M, N: N, K: K, Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+tileM-1)/tileM, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		const iters = 8
		t0 := time.Now()
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for i := 0; i < iters; i++ {
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+tileM-1)/tileM, 1)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ms := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		tflops := (2.0 * float64(M) * float64(N) * float64(K)) / (ms * 1e9)
		t.Logf("%-18s [%dx%dx%d]: %6.3f ms -> %6.1f TFLOPS", name, M, N, K, ms, tflops)
	}
	benchGemmTile("Warmup", GemmFP8CoopShader(), 64)
	benchGemmTile("GemmS8Row", GemmS8CoopShader(false), 64)
	benchGemmTile("GemmS8Blk256", GemmS8CoopShader(true), 64)
	benchGemmTile("GemmFP8", GemmFP8CoopShader(), 64)
	benchGemmTile("GemmFP16(F32X)", GemmFP16CoopShader(), 64)
	benchGemmTile("GemmFP16(F16X)", GemmFP16F16XCoopShader(), 64)

	// 2. Benchmark PrefillGDNScan (T=4096) -> extrapolate to 18432 x 36 layers!
	const gT = 4096
	qkvB := allocDev(gT * 10240 * 4)
	zB := allocDev(gT * 6144 * 4)
	aB := allocDev(gT * 48 * 4)
	bB := allocDev(gT * 48 * 4)
	dtB := allocDev(48 * 4)
	sAB := allocDev(48 * 4)
	nwB := allocDev(128 * 4)
	stB := allocDev(48 * 128 * 128 * 4)
	outB := allocDev(gT * 6144 * 4)
	defer func() {
		ctx.DestroyBuffer(qkvB); ctx.DestroyBuffer(zB); ctx.DestroyBuffer(aB); ctx.DestroyBuffer(bB)
		ctx.DestroyBuffer(dtB); ctx.DestroyBuffer(sAB); ctx.DestroyBuffer(nwB); ctx.DestroyBuffer(stB); ctx.DestroyBuffer(outB)
	}()
	pScan, _ := ctx.CreateComputePipeline(PrefillGDNScanShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pScan)
	pNorm, _ := ctx.CreateComputePipeline(PrefillGDNOutNormShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pNorm)
	pcGDN := GDNRecurrenceBatchPushConst{
		QKVAddr: qkvB.BDA, ZAddr: zB.BDA, AlphaAddr: aB.BDA, BetaAddr: bB.BDA,
		DtBiasAddr: dtB.BDA, SSMAAdr: sAB.BDA, NormWAddr: nwB.BDA, StateAddr: stB.BDA, OutAddr: outB.BDA,
		BatchT: gT, CommitMode: 1,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pScan, unsafe.Pointer(&pcGDN), uint32(unsafe.Sizeof(pcGDN)), 48, 4, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pNorm, unsafe.Pointer(&pcGDN), uint32(unsafe.Sizeof(pcGDN)), 48, gT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	t0 := time.Now()
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pScan, unsafe.Pointer(&pcGDN), uint32(unsafe.Sizeof(pcGDN)), 48, 4, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pNorm, unsafe.Pointer(&pcGDN), uint32(unsafe.Sizeof(pcGDN)), 48, gT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	gdnMS := float64(time.Since(t0).Microseconds()) / 1000.0
	t.Logf("PrefillGDNScan+Norm (T=%d): %.2f ms/layer -> 18K x 36 layers est = %.0f ms", gT, gdnMS, gdnMS*4.5*36)

	// 3. Benchmark QSAPrefillAttnCoop (T=2048, width=2048) -> extrapolate to 18432 x 12 layers!
	const qT = 2048
	const qW = 2048
	qFullB := allocDev(qT * 12288 * 4)
	kCB := allocDev(qW * 2 * 256)
	vCB := allocDev(qW * 2 * 256)
	kSB := allocDev(qW * 2 * 4)
	vSB := allocDev(qW * 2 * 4)
	selB, err := ctx.CreateBuffer(qT*2064*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	wBuf, err := ctx.CreateBuffer(qT*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	pSel, _ := ctx.MapBuffer(selB)
	pW, _ := ctx.MapBuffer(wBuf)
	sSl := unsafe.Slice((*uint32)(pSel), qT*2064)
	wSl := unsafe.Slice((*uint32)(pW), qT)
	for i := 0; i < qT; i++ {
		wSl[i] = qW
		for j := 0; j < qW; j++ {
			sSl[i*2064+j] = uint32(j)
		}
	}
	qOutB := allocDev(qT * 6144 * 4)
	defer func() {
		ctx.DestroyBuffer(qFullB); ctx.DestroyBuffer(kCB); ctx.DestroyBuffer(vCB)
		ctx.DestroyBuffer(kSB); ctx.DestroyBuffer(vSB); ctx.DestroyBuffer(selB); ctx.DestroyBuffer(wBuf); ctx.DestroyBuffer(qOutB)
	}()
	pQSA, _ := ctx.CreateComputePipeline(QSAPrefillAttnCoopShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pQSA)
	pcQ := QSAAttentionBatchPushConst{
		QFullAddr: qFullB.BDA, KCacheAddr: kCB.BDA, VCacheAddr: vCB.BDA,
		KScaleAddr: kSB.BDA, VScaleAddr: vSB.BDA, SelAddr: selB.BDA, WidthsAddr: wBuf.BDA,
		OutAddr: qOutB.BDA, SelStride: 2064,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQSA, unsafe.Pointer(&pcQ), uint32(unsafe.Sizeof(pcQ)), 2, qT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	t0 = time.Now()
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQSA, unsafe.Pointer(&pcQ), uint32(unsafe.Sizeof(pcQ)), 2, qT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	qsaMS := float64(time.Since(t0).Microseconds()) / 1000.0
	t.Logf("QSAPrefillAttnCoop (T=%d, W=%d): %.2f ms/layer -> 18K x 12 layers est = %.0f ms", qT, qW, qsaMS, qsaMS*9.0*12)
}
