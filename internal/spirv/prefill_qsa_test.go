package spirv

import (
	"math"
	"sort"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillQSAScorerTopKAndCoopAttnR9700(t *testing.T) {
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

	t.Run("QSABlockScorer_And_2PassTopK_With8BlockPruning", func(t *testing.T) {
		pScore, err := ctx.CreateComputePipeline(QSABlockScorerShader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pScore)
		pTopK, err := ctx.CreateComputePipeline(QSATopKSelectShader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pTopK)

		// Test long context: 4096 blocks (16,384 KV tokens) -> Top-512 blocks (= 2048 tokens) + 2 trailing tokens!
		const T = 4
		const nBlocks = 4096
		const basePos = 16382 // token 0 has nKV = 16383 -> 4095 valid blocks + 3 trailing; token 3 has nKV = 16386 -> 4096 blocks + 2 trailing
		const selStride = 2056
		const resCells = 32768

		qB, qP := allocHost(T * 512 * 4)
		defer ctx.DestroyBuffer(qB)
		kB, kP := allocHost(nBlocks * 128 * 4)
		defer ctx.DestroyBuffer(kB)
		scB, scP := allocHost(T * nBlocks * 4)
		defer ctx.DestroyBuffer(scB)
		gmB, _ := allocHost(T * (nBlocks / 8) * 4)
		defer ctx.DestroyBuffer(gmB)
		selB, selP := allocHost(T * selStride * 4)
		defer ctx.DestroyBuffer(selB)
		wB, wP := allocHost(T * 4)
		defer ctx.DestroyBuffer(wB)

		qH := unsafe.Slice((*float32)(qP), T*512)
		kH := unsafe.Slice((*float32)(kP), nBlocks*128)
		scH := unsafe.Slice((*float32)(scP), T*nBlocks)
		selH := unsafe.Slice((*uint32)(selP), T*selStride)
		wH := unsafe.Slice((*uint32)(wP), T)

		for i := range qH {
			qH[i] = float32(math.Sin(float64(i)*0.037)) * 0.6
		}
		for i := range kH {
			kH[i] = float32(math.Cos(float64(i)*0.023)) * 0.6
		}

		pc := QSAScorerPushConst{
			IdxQAddr: qB.BDA, PooledKAddr: kB.BDA, ScoresAddr: scB.BDA, GroupMaxAddr: gmB.BDA,
			SelAddr: selB.BDA, WidthsAddr: wB.BDA,
			BasePos: basePos, T: T, NBlocks: nBlocks, ResidentCells: resCells, SelStride: selStride, TopKBlocks: 512,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pScore, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (nBlocks+7)/8, T, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pTopK, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), T, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// Verify token 0 scores & Top-512 recall vs CPU exact sort!
		nValid0 := (basePos + 1) / 4 // 4095
		type bSc struct {
			b int
			s float32
		}
		cpuSc := make([]bSc, nValid0)
		maxScDiff := 0.0
		for b := 0; b < nValid0; b++ {
			var s float32
			for h := 0; h < 4; h++ {
				var dot float32
				for d := 0; d < 128; d++ {
					dot += qH[h*128+d] * kH[b*128+d]
				}
				if dot > 0 {
					s += dot
				}
			}
			cpuSc[b] = bSc{b: b, s: s}
			if diff := math.Abs(float64(scH[b] - s)); diff > maxScDiff {
				maxScDiff = diff
			}
		}
		if maxScDiff > 1e-4 {
			t.Fatalf("QSABlockScorer maxScDiff=%e", maxScDiff)
		}
		sort.Slice(cpuSc, func(i, j int) bool {
			if cpuSc[i].s != cpuSc[j].s {
				return cpuSc[i].s > cpuSc[j].s
			}
			return cpuSc[i].b < cpuSc[j].b
		})
		wantSet := make(map[uint32]bool, 512)
		for i := 0; i < 512; i++ {
			wantSet[uint32(cpuSc[i].b)] = true
		}
		if wH[0] != 2051 {
			t.Fatalf("token 0 width=%d want 2051", wH[0])
		}
		// Check selected blocks are strictly ascending and match Top-512!
		hits := 0
		for i := 0; i < 512; i++ {
			blk := selH[i*4] / 4
			if i > 0 && blk <= selH[(i-1)*4]/4 {
				t.Fatalf("selected blocks not strictly ascending at %d: %d <= %d", i, blk, selH[(i-1)*4]/4)
			}
			if wantSet[blk] {
				hits++
			}
		}
		if hits < 508 {
			t.Fatalf("2-pass radix Top-512 recall too low: %d/512", hits)
		}
		t.Logf("QSABlockScorer+2PassTopK(4096->512): maxScDiff=%.2e, recall=%d/512 (%.2f%%), width=%d", maxScDiff, hits, float64(hits)*100/512, wH[0])
	})

	t.Run("QSAPrefillAttnCoop_S8QK_U8RintfPV_MatchesDecode", func(t *testing.T) {
		pCoop, err := ctx.CreateComputePipeline(QSAPrefillAttnCoopShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pCoop)
		pRef, err := ctx.CreateComputePipeline(QSAAttentionBatchShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pRef)

		const T = 4
		const nKV = 67 // non-multiple of 16 to test tail masking!
		const selStride = 128

		qB, qP := allocHost(T * 24 * 512 * 4)
		defer ctx.DestroyBuffer(qB)
		kB, kP := allocHost(nKV * 2 * 256)
		defer ctx.DestroyBuffer(kB)
		vB, vP := allocHost(nKV * 2 * 256)
		defer ctx.DestroyBuffer(vB)
		ksB, ksP := allocHost(nKV * 2 * 4)
		defer ctx.DestroyBuffer(ksB)
		vsB, vsP := allocHost(nKV * 2 * 4)
		defer ctx.DestroyBuffer(vsB)
		selB, selP := allocHost(T * selStride * 4)
		defer ctx.DestroyBuffer(selB)
		wB, wP := allocHost(T * 4)
		defer ctx.DestroyBuffer(wB)
		outCoopB, outCoopP := allocHost(T * 6144 * 4)
		defer ctx.DestroyBuffer(outCoopB)
		outRefB, outRefP := allocHost(T * 6144 * 4)
		defer ctx.DestroyBuffer(outRefB)

		qH := unsafe.Slice((*float32)(qP), T*24*512)
		kH := unsafe.Slice((*int8)(kP), nKV*2*256)
		vH := unsafe.Slice((*int8)(vP), nKV*2*256)
		ksH := unsafe.Slice((*float32)(ksP), nKV*2)
		vsH := unsafe.Slice((*float32)(vsP), nKV*2)
		selH := unsafe.Slice((*uint32)(selP), T*selStride)
		wH := unsafe.Slice((*uint32)(wP), T)
		outCoopH := unsafe.Slice((*float32)(outCoopP), T*6144)
		outRefH := unsafe.Slice((*float32)(outRefP), T*6144)

		for i := range qH {
			qH[i] = float32(math.Sin(float64(i)*0.017)) * 0.8
		}
		for i := range kH {
			kH[i] = int8((i*37)%251 - 125)
			vH[i] = int8((i*53)%251 - 125)
		}
		for i := range ksH {
			ksH[i] = 0.01 + float32(i%7)*0.003
			vsH[i] = 0.01 + float32(i%5)*0.004
		}
		for tok := 0; tok < T; tok++ {
			w := nKV - T + 1 + tok
			wH[tok] = uint32(w)
			for p := 0; p < w; p++ {
				selH[tok*selStride+p] = uint32(p)
			}
		}

		pcRef := QSAAttentionBatchPushConst{
			QFullAddr: qB.BDA, KCacheAddr: kB.BDA, VCacheAddr: vB.BDA,
			KScaleAddr: ksB.BDA, VScaleAddr: vsB.BDA,
			SelAddr: selB.BDA, WidthsAddr: wB.BDA, OutAddr: outRefB.BDA, SelStride: selStride,
		}
		pcCoop := pcRef
		pcCoop.OutAddr = outCoopB.BDA

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), 24, T, 1)
		ctx.CmdBindDispatch(cb, pCoop, unsafe.Pointer(&pcCoop), uint32(unsafe.Sizeof(pcCoop)), 2, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		var dotRG, nR, nG, maxDiff float64
		for i := range outRefH {
			r, g := float64(outRefH[i]), float64(outCoopH[i])
			dotRG += r * g
			nR += r * r
			nG += g * g
			if d := math.Abs(g - r); d > maxDiff {
				maxDiff = d
			}
		}
		cosSim := dotRG / (math.Sqrt(nR) * math.Sqrt(nG))
		if cosSim < 0.999 || maxDiff > 0.05 {
			t.Fatalf("QSAPrefillAttnCoop mismatch: cosSim=%.6f maxDiff=%.4f (got0=%.4f ref0=%.4f)", cosSim, maxDiff, outCoopH[0], outRefH[0])
		}
		t.Logf("QSAPrefillAttnCoop (12:1 GQA S8xS8 QK + U8 rintf PV, nKV=%d): cosSim=%.6f, maxDiff=%.4f (got0=%.4f ref0=%.4f)", nKV, cosSim, maxDiff, outCoopH[0], outRefH[0])
	})
}
