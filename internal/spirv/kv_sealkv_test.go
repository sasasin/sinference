package spirv

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestSealKVCodebookDigest(t *testing.T) {
	got := VerifySealKVCodebookL10Digest()
	if got != SealKVCodebookL10SHA256 {
		t.Fatalf("SealKV L=10 codebook SHA-256 mismatch:\n got: %s\nwant: %s", got, SealKVCodebookL10SHA256)
	}
	t.Logf("SealKV L=10 codebook SHA-256 verified BIT-EXACT: %s", got)
}

func TestKVStreamSealKV(t *testing.T) {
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

	pNormInt8, err := ctx.CreateComputePipeline(PrefillQSANormRoPEKVShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("PrefillQSANormRoPEKV: %v", err)
	}
	defer ctx.DestroyComputePipeline(pNormInt8)
	pAttnV2, err := ctx.CreateComputePipeline(QSAAttentionBatchV2Shader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSAAttentionBatchV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttnV2)
	pNormQ4, err := ctx.CreateComputePipeline(QSANormRoPEKVQuantShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSANormRoPEKVQuant: %v", err)
	}
	defer ctx.DestroyComputePipeline(pNormQ4)
	pAttnQ4, err := ctx.CreateComputePipeline(QSAAttentionQuantShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSAAttentionQuant: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttnQ4)

	pSealPrep, err := ctx.CreateComputePipeline(QSANormRoPEKVSealPrepShader(), uint32(unsafe.Sizeof(SealKVPrepPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSANormRoPEKVSealPrep: %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealPrep)
	pSealMean, err := ctx.CreateComputePipeline(SealKVBlockMeanShader(), uint32(unsafe.Sizeof(SealKVBlockMeanPushConst{})), 32)
	if err != nil {
		t.Fatalf("SealKVBlockMean: %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealMean)
	pSealEnc4, err := ctx.CreateComputePipeline(SealKVViterbiEncodeShader(4), uint32(unsafe.Sizeof(SealKVViterbiPushConst{})), 32)
	if err != nil {
		t.Fatalf("SealKVViterbiEncode(4): %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealEnc4)
	pSealEnc2, err := ctx.CreateComputePipeline(SealKVViterbiEncodeShader(2), uint32(unsafe.Sizeof(SealKVViterbiPushConst{})), 32)
	if err != nil {
		t.Fatalf("SealKVViterbiEncode(2): %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealEnc2)
	pSealAttn44, err := ctx.CreateComputePipeline(QSAAttentionSealKVShader(4, 4), uint32(unsafe.Sizeof(SealKVAttnPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSAAttentionSealKV(4,4): %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealAttn44)
	pSealAttn42, err := ctx.CreateComputePipeline(QSAAttentionSealKVShader(4, 2), uint32(unsafe.Sizeof(SealKVAttnPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSAAttentionSealKV(4,2): %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealAttn42)
	pSealAttn22, err := ctx.CreateComputePipeline(QSAAttentionSealKVShader(2, 2), uint32(unsafe.Sizeof(SealKVAttnPushConst{})), 32)
	if err != nil {
		t.Fatalf("QSAAttentionSealKV(2,2): %v", err)
	}
	defer ctx.DestroyComputePipeline(pSealAttn22)

	mkHost := func(sz uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer((sz+63)&^63, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	// Test realistic 64 tokens starting at pos=128 (4 complete sealed 16-token blocks!) with strong shared channel offset + outliers!
	const T = 64
	const basePos = 128
	const numBlocks = T / 16
	const nResPages = 64
	const nLogPages = (basePos+T+3)/4 + 1

	cbF32, _ := BuildSealKVCodebookL10()
	cbBuf := mkHost(1024 * 4)
	copy(unsafe.Slice((*float32)(cbBuf.Mapped), 1024), cbF32[:])

	rng := rand.New(rand.NewSource(20261225))
	invFreq, mscale := computeYaRNTestFreq(64, 1e7, 262144, 1048576)
	invBuf := mkHost(32 * 4)
	copy(unsafe.Slice((*float32)(invBuf.Mapped), 32), invFreq)

	qOrig := mkHost(T * 24 * 512 * 4)
	qInt8 := mkHost(T * 24 * 512 * 4)
	qQ4 := mkHost(T * 24 * 512 * 4)
	qSeal := mkHost(T * 24 * 512 * 4)
	kIn := mkHost(T * 512 * 4)
	vIn := mkHost(T * 512 * 4)
	qNorm := mkHost(256 * 4)
	kNorm := mkHost(256 * 4)
	p2s := mkHost(uint64(nLogPages) * 4)
	sel := mkHost(T * 64 * 4)
	wid := mkHost(T * 4)

	kC8, vC8, kS8, vS8 := mkHost(nResPages*2048), mkHost(nResPages*2048), mkHost(nResPages*32), mkHost(nResPages*32)
	outInt8 := mkHost(T * 6144 * 4)
	kCQ4, vCQ4, kSQ4, vSQ4 := mkHost(nResPages*1024), mkHost(nResPages*1024), mkHost(nResPages*128), mkHost(nResPages*128)
	outQ4 := mkHost(T * 6144 * 4)

	sinkKV := mkHost(SealKVSinkTokens * 2 * 2 * 128 * 4)
	winKV := mkHost(SealKVRingTokens * 2 * 2 * 128 * 4)
	stageKV := mkHost(T * 2 * 2 * 128 * 4)
	meanBuf := mkHost(uint64((basePos/16)+numBlocks) * 2 * SealKVMeanU32PerH * 4)
	resNorm := mkHost(T * 2 * 2 * 256 * 4)
	resSc := mkHost(T * 2 * 2 * 4)

	kC4, vC4, kS4, vS4 := mkHost(nResPages*1024), mkHost(nResPages*1024), mkHost(nResPages*32), mkHost(nResPages*32)
	kC2, vC2, kS2, vS2 := mkHost(nResPages*512), mkHost(nResPages*512), mkHost(nResPages*32), mkHost(nResPages*32)
	outK4V4 := mkHost(T * 6144 * 4)
	outK4V2 := mkHost(T * 6144 * 4)
	outK2V2 := mkHost(T * 6144 * 4)

	defer func() {
		for _, b := range []*vk.Buffer{
			cbBuf, invBuf, qOrig, qInt8, qQ4, qSeal, kIn, vIn, qNorm, kNorm, p2s, sel, wid,
			kC8, vC8, kS8, vS8, outInt8, kCQ4, vCQ4, kSQ4, vSQ4, outQ4,
			sinkKV, winKV, stageKV, meanBuf, resNorm, resSc,
			kC4, vC4, kS4, vS4, kC2, vC2, kS2, vS2, outK4V4, outK4V2, outK2V2,
		} {
			ctx.DestroyBuffer(b)
		}
	}()

	// Realistic LLM K/V with BOTH strong outlier channels AND shared per-channel block bias (what BMS removes!)
	var chanBiasK, chanBiasV [256]float64
	for d := 0; d < 256; d++ {
		chanBiasK[d] = rng.NormFloat64() * 1.2
		chanBiasV[d] = rng.NormFloat64() * 0.8
	}
	fillQ := func(b *vk.Buffer) []float32 {
		s := unsafe.Slice((*float32)(b.Mapped), T*24*512)
		for i := range s {
			v := rng.NormFloat64() * 0.5
			if (i % 256) < 5 {
				v *= 4.0
			}
			s[i] = float32(v)
		}
		return s
	}
	q0S := fillQ(qOrig)
	copy(unsafe.Slice((*float32)(qInt8.Mapped), T*24*512), q0S)
	copy(unsafe.Slice((*float32)(qQ4.Mapped), T*24*512), q0S)
	copy(unsafe.Slice((*float32)(qSeal.Mapped), T*24*512), q0S)

	kS := unsafe.Slice((*float32)(kIn.Mapped), T*512)
	vS := unsafe.Slice((*float32)(vIn.Mapped), T*512)
	for ti := 0; ti < T; ti++ {
		for h := 0; h < 2; h++ {
			for d := 0; d < 256; d++ {
				mul := 1.0
				if d < 5 {
					mul = 12.0
				}
				kS[(ti*2+h)*256+d] = float32(chanBiasK[d]*mul + rng.NormFloat64()*0.5*mul)
				vS[(ti*2+h)*256+d] = float32(chanBiasV[d] + rng.NormFloat64()*0.5)
			}
		}
	}
	qnS := unsafe.Slice((*float32)(qNorm.Mapped), 256)
	knS := unsafe.Slice((*float32)(kNorm.Mapped), 256)
	for d := 0; d < 256; d++ {
		qnS[d] = float32(1.0 + 0.2*rng.NormFloat64())
		knS[d] = float32(1.0 + 0.2*rng.NormFloat64())
	}

	p2sS := unsafe.Slice((*uint32)(p2s.Mapped), nLogPages)
	for i := range p2sS {
		p2sS[i] = 0xFFFFFFFF
	}
	pStart, pEnd := basePos/4, (basePos+T-1)/4
	perm := rng.Perm(nResPages)
	for p := pStart; p <= pEnd; p++ {
		p2sS[p] = uint32(perm[p-pStart])
	}
	selS := unsafe.Slice((*uint32)(sel.Mapped), T*64)
	widS := unsafe.Slice((*uint32)(wid.Mapped), T)
	for ti := 0; ti < T; ti++ {
		widS[ti] = uint32(ti + 1)
		for j := 0; j <= ti; j++ {
			selS[ti*64+j] = uint32(basePos + j)
		}
	}

	pcN8 := QSANormRoPEKVBatchPushConst{
		QFullAddr: qInt8.BDA, KInAddr: kIn.BDA, VInAddr: vIn.BDA, QNormWAddr: qNorm.BDA, KNormWAddr: kNorm.BDA,
		KCacheAddr: kC8.BDA, VCacheAddr: vC8.BDA, KScaleAddr: kS8.BDA, VScaleAddr: vS8.BDA,
		BasePos: basePos, ResidentCells: nResPages * 4,
		PageToSlotAddr: p2s.BDA, RoPEInvFreqAddr: invBuf.BDA, RoPEMScale: mscale, KVFlags: 1,
	}
	pcNQ4 := pcN8
	pcNQ4.QFullAddr = qQ4.BDA
	pcNQ4.KCacheAddr, pcNQ4.VCacheAddr, pcNQ4.KScaleAddr, pcNQ4.VScaleAddr = kCQ4.BDA, vCQ4.BDA, kSQ4.BDA, vSQ4.BDA
	pcNQ4.KVFlags = 1 | (2 << 1)

	pcPrep := SealKVPrepPushConst{
		QFullAddr: qSeal.BDA, KInAddr: kIn.BDA, VInAddr: vIn.BDA, QNormWAddr: qNorm.BDA, KNormWAddr: kNorm.BDA,
		SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, StageKVAddr: stageKV.BDA,
		RoPEInvFreqAddr: invBuf.BDA, BasePos: basePos, T: T, RoPEMScale: mscale,
	}
	pcMean := SealKVBlockMeanPushConst{
		WinKVAddr: winKV.BDA, StageKVAddr: stageKV.BDA, MeanAddr: meanBuf.BDA,
		ResNormAddr: resNorm.BDA, ResScaleAddr: resSc.BDA,
		StartBlock: basePos / 16, StageBasePos: basePos, StageT: T,
	}
	pcEncK4 := SealKVViterbiPushConst{
		ResNormAddr: resNorm.BDA, ResScaleAddr: resSc.BDA, CodebookAddr: cbBuf.BDA,
		CacheCodeAddr: kC4.BDA, CacheScaleAddr: kS4.BDA, PageToSlotAddr: p2s.BDA, StartTok: basePos, Side: 0,
	}
	pcEncV4 := pcEncK4
	pcEncV4.CacheCodeAddr, pcEncV4.CacheScaleAddr, pcEncV4.Side = vC4.BDA, vS4.BDA, 1
	pcEncK2 := pcEncK4
	pcEncK2.CacheCodeAddr, pcEncK2.CacheScaleAddr, pcEncK2.Side = kC2.BDA, kS2.BDA, 0
	pcEncV2 := pcEncK4
	pcEncV2.CacheCodeAddr, pcEncV2.CacheScaleAddr, pcEncV2.Side = vC2.BDA, vS2.BDA, 1

	pcA8 := QSAAttentionBatchPushConst{
		QFullAddr: qInt8.BDA, KCacheAddr: kC8.BDA, VCacheAddr: vC8.BDA, KScaleAddr: kS8.BDA, VScaleAddr: vS8.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outInt8.BDA, SelStride: 64, PageToSlotAddr: p2s.BDA, KVFlags: 1,
	}
	pcAQ4 := pcA8
	pcAQ4.QFullAddr, pcAQ4.KCacheAddr, pcAQ4.VCacheAddr, pcAQ4.KScaleAddr, pcAQ4.VScaleAddr, pcAQ4.OutAddr = qQ4.BDA, kCQ4.BDA, vCQ4.BDA, kSQ4.BDA, vSQ4.BDA, outQ4.BDA
	pcAQ4.KVFlags = 1 | (2 << 1)

	pcAS44 := SealKVAttnPushConst{
		QFullAddr: qSeal.BDA, KCacheAddr: kC4.BDA, VCacheAddr: vC4.BDA, KScaleAddr: kS4.BDA, VScaleAddr: vS4.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outK4V4.BDA, PageToSlotAddr: p2s.BDA,
		SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
		SelStride: 64, SealedEnd: basePos + T, // force 100% sealed middle!
	}
	pcAS42 := pcAS44
	pcAS42.VCacheAddr, pcAS42.VScaleAddr, pcAS42.OutAddr = vC2.BDA, vS2.BDA, outK4V2.BDA
	pcAS22 := pcAS44
	pcAS22.KCacheAddr, pcAS22.KScaleAddr, pcAS22.VCacheAddr, pcAS22.VScaleAddr, pcAS22.OutAddr = kC2.BDA, kS2.BDA, vC2.BDA, vS2.BDA, outK2V2.BDA

	t0 := time.Now()
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pNormInt8, unsafe.Pointer(&pcN8), uint32(unsafe.Sizeof(pcN8)), 4, T, 1)
	ctx.CmdBindDispatch(cb, pNormQ4, unsafe.Pointer(&pcNQ4), uint32(unsafe.Sizeof(pcNQ4)), 4, T, 1)
	ctx.CmdBindDispatch(cb, pSealPrep, unsafe.Pointer(&pcPrep), uint32(unsafe.Sizeof(pcPrep)), 4, T, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pSealMean, unsafe.Pointer(&pcMean), uint32(unsafe.Sizeof(pcMean)), numBlocks, 2, 2)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pSealEnc4, unsafe.Pointer(&pcEncK4), uint32(unsafe.Sizeof(pcEncK4)), T*4, 1, 1)
	ctx.CmdBindDispatch(cb, pSealEnc4, unsafe.Pointer(&pcEncV4), uint32(unsafe.Sizeof(pcEncV4)), T*4, 1, 1)
	ctx.CmdBindDispatch(cb, pSealEnc2, unsafe.Pointer(&pcEncK2), uint32(unsafe.Sizeof(pcEncK2)), T*4, 1, 1)
	ctx.CmdBindDispatch(cb, pSealEnc2, unsafe.Pointer(&pcEncV2), uint32(unsafe.Sizeof(pcEncV2)), T*4, 1, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pAttnV2, unsafe.Pointer(&pcA8), uint32(unsafe.Sizeof(pcA8)), 24, T, 1)
	ctx.CmdBindDispatch(cb, pAttnQ4, unsafe.Pointer(&pcAQ4), uint32(unsafe.Sizeof(pcAQ4)), 24, T, 1)
	ctx.CmdBindDispatch(cb, pSealAttn44, unsafe.Pointer(&pcAS44), uint32(unsafe.Sizeof(pcAS44)), 24, T, 1)
	ctx.CmdBindDispatch(cb, pSealAttn42, unsafe.Pointer(&pcAS42), uint32(unsafe.Sizeof(pcAS42)), 24, T, 1)
	ctx.CmdBindDispatch(cb, pSealAttn22, unsafe.Pointer(&pcAS22), uint32(unsafe.Sizeof(pcAS22)), 24, T, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(t0)

	cosRelL2 := func(ref, got []float32) (cos, relL2 float64) {
		var dot, nr, ng, diff2 float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			diff2 += (r - g) * (r - g)
		}
		return dot / math.Sqrt(nr*ng), math.Sqrt(diff2 / nr)
	}
	ref8 := unsafe.Slice((*float32)(outInt8.Mapped), T*6144)
	cQ4, eQ4 := cosRelL2(ref8, unsafe.Slice((*float32)(outQ4.Mapped), T*6144))
	c44, e44 := cosRelL2(ref8, unsafe.Slice((*float32)(outK4V4.Mapped), T*6144))
	c42, e42 := cosRelL2(ref8, unsafe.Slice((*float32)(outK4V2.Mapped), T*6144))
	c22, e22 := cosRelL2(ref8, unsafe.Slice((*float32)(outK2V2.Mapped), T*6144))

	t.Logf("All 5 kernels completed in %v", elapsed)
	t.Logf("vs INT8 (64 sealed tokens with outliers + channel bias):")
	t.Logf("  Q4_0         (4.50b): cos=%.6f relL2=%.4f", cQ4, eQ4)
	t.Logf("  SealKV K4V4  (4.32b): cos=%.6f relL2=%.4f", c44, e44)
	t.Logf("  SealKV K4V2  (3.32b): cos=%.6f relL2=%.4f", c42, e42)
	t.Logf("  SealKV K2V2  (2.32b): cos=%.6f relL2=%.4f", c22, e22)

	if c44 < 0.995 {
		t.Fatalf("SealKV K4V4 cosine vs INT8 too low: %.6f", c44)
	}
	if c42 < 0.97 {
		t.Fatalf("SealKV K4V2 cosine vs INT8 too low: %.6f", c42)
	}
}
