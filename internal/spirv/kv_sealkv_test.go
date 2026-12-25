package spirv

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/rand"
	"os"
	"os/exec"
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

	// Layer-1 Reference Golden Digests (exp/sealkv-eval 55ed808 bit-exact reference):
	// Any lossless rewrite of SealBlockMean or SealViterbiEncode must preserve these exact digests!
	const (
		wantMeanSHA = "a6d098cac3054692064c04a290dd4b8824fb6434d3aa8624206febac24bb46d3"
		wantK4SHA   = "b70aafbf9a71be76c64958bde9530f0411ff5464f05389596cbdad1b1b9d1442"
		wantV4SHA   = "15c54b3cab191de0a960d29da2251a501148882763fe21e4c9c193585ab9a528"
		wantK2SHA   = "1c092ae890d13d8faa1290eb40af88539079399be8b0e607fb8c9539a5036a03"
		wantV2SHA   = "c5a1cc8cd4583189f0d13d90925a0d35e7c7e9347585a59cf930374952bdba2d"
	)
	shaBuf := func(b *vk.Buffer, nBytes int) string {
		s := sha256.Sum256(unsafe.Slice((*byte)(b.Mapped), nBytes))
		return hex.EncodeToString(s[:])
	}
	gotK4 := shaBuf(kC4, nResPages*1024)
	gotV4 := shaBuf(vC4, nResPages*1024)
	gotK2 := shaBuf(kC2, nResPages*512)
	gotV2 := shaBuf(vC2, nResPages*512)
	gotMean := shaBuf(meanBuf, ((basePos/16)+numBlocks)*2*SealKVMeanU32PerH*4)
	t.Logf("Layer-1 Reference Digests:\n  mean=%s\n  kC4 =%s\n  vC4 =%s\n  kC2 =%s\n  vC2 =%s",
		gotMean, gotK4, gotV4, gotK2, gotV2)
	if gotMean != wantMeanSHA {
		t.Errorf("Layer-1 SealBlockMean digest mismatch: got %s want %s", gotMean, wantMeanSHA)
	}
	if gotK4 != wantK4SHA || gotV4 != wantV4SHA {
		t.Errorf("Layer-1 SealViterbi4 digest mismatch: k4=%s v4=%s", gotK4, gotV4)
	}
	if gotK2 != wantK2SHA || gotV2 != wantV2SHA {
		t.Errorf("Layer-1 SealViterbi2 digest mismatch: k2=%s v2=%s", gotK2, gotV2)
	}

	// Log RADV ACO compiler stats (VGPR, SGPR, Spill, CodeB, LDS, Waves/SIMD) for every SealKV shader
	for _, item := range []struct {
		name string
		pipe *vk.ComputePipeline
	}{
		{"SealPrep", pSealPrep},
		{"SealBlockMean", pSealMean},
		{"SealViterbi4", pSealEnc4},
		{"SealViterbi2", pSealEnc2},
		{"SealAttn44", pSealAttn44},
		{"SealAttn42", pSealAttn42},
		{"SealAttn22", pSealAttn22},
	} {
		stats, _, err := ctx.GetPipelineStats(item.pipe)
		if err == nil && len(stats) > 0 {
			var vgpr, sgpr, spill, codeB, lds, wsm float64
			for _, st := range stats {
				switch st.Name {
				case "VGPRs":
					vgpr = st.ValueFloat()
				case "SGPRs":
					sgpr = st.ValueFloat()
				case "Spilled VGPRs", "Scratch size":
					if v := st.ValueFloat(); v > spill {
						spill = v
					}
				case "Code size":
					codeB = st.ValueFloat()
				case "LDS size":
					lds = st.ValueFloat()
				case "Subgroups per SIMD", "Max Waves":
					if v := st.ValueFloat(); v > wsm {
						wsm = v
					}
				}
			}
			t.Logf("[Stats %-15s] VGPR=%3.0f SGPR=%3.0f Spill=%3.0f CodeB=%5.0f LDS=%5.0f W/SM=%2.0f",
				item.name, vgpr, sgpr, spill, codeB, lds, wsm)
		}
	}
}

// TestSealKVFastKernelsEquivalenceAndBench validates Layer-1 equivalence (bit-exact ViterbiV2 Golden SHA-256
// + QSAPrefillAttnSealKV_V5 vs reference QSAAttentionSealKV across Sink+Sealed+Win and Pad=0/1/2)
// and microbenchmarks Before vs After on R9700 GDDR6 VRAM!
func TestSealKVFastKernelsEquivalenceAndBench(t *testing.T) {
	spvV4 := SealKVViterbiEncodeV2Shader(4)
	spvV2 := SealKVViterbiEncodeV2Shader(2)
	spvV4Fast := SealKVViterbiEncodeV3FastShader(4)
	spvV2Fast := SealKVViterbiEncodeV3FastShader(2)
	spvA44 := QSAPrefillAttnSealKV_V5Shader(4, 4)
	spvA42 := QSAPrefillAttnSealKV_V5Shader(4, 2)
	spvA22 := QSAPrefillAttnSealKV_V5Shader(2, 2)

	for name, words := range map[string][]uint32{
		"SealViterbiV2_4":   spvV4,
		"SealViterbiV2_2":   spvV2,
		"SealViterbiV3F_4":  spvV4Fast,
		"SealViterbiV3F_2":  spvV2Fast,
		"SealPrefV5_4_4":    spvA44,
		"SealPrefV5_4_2":    spvA42,
		"SealPrefV5_2_2":    spvA22,
	} {
		if _, err := exec.LookPath("spirv-val"); err == nil {
			f, err := os.CreateTemp("", name+"-*.spv")
			if err != nil {
				t.Fatalf("CreateTemp: %v", err)
			}
			raw := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(raw[i*4:], w)
			}
			_, _ = f.Write(raw)
			_ = f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			_ = os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	mkPipe := func(name string, spv []uint32, pcSz uint32) *vk.ComputePipeline {
		p, err := ctx.CreateComputePipeline(spv, pcSz, 32)
		if err != nil {
			t.Fatalf("CreateComputePipeline(%s): %v", name, err)
		}
		stats, _, err := ctx.GetPipelineStats(p)
		if err == nil && len(stats) > 0 {
			var vgpr, sgpr, spill, codeB, lds, wsm float64
			for _, st := range stats {
				switch st.Name {
				case "VGPRs":
					vgpr = st.ValueFloat()
				case "SGPRs":
					sgpr = st.ValueFloat()
				case "Spilled VGPRs", "Scratch size":
					if v := st.ValueFloat(); v > spill {
						spill = v
					}
				case "Code size":
					codeB = st.ValueFloat()
				case "LDS size":
					lds = st.ValueFloat()
				case "Subgroups per SIMD", "Max Waves":
					if v := st.ValueFloat(); v > wsm {
						wsm = v
					}
				}
			}
			t.Logf("[Stats %-16s] VGPR=%3.0f SGPR=%3.0f Spill=%3.0f CodeB=%5.0f LDS=%5.0f W/SM=%2.0f",
				name, vgpr, sgpr, spill, codeB, lds, wsm)
			if spill > 0 {
				t.Errorf("%s has VGPR spill=%.0f", name, spill)
			}
		}
		return p
	}

	pPrep := mkPipe("SealPrep", QSANormRoPEKVSealPrepShader(), uint32(unsafe.Sizeof(SealKVPrepPushConst{})))
	defer ctx.DestroyComputePipeline(pPrep)
	pMean := mkPipe("SealBlockMean", SealKVBlockMeanShader(), uint32(unsafe.Sizeof(SealKVBlockMeanPushConst{})))
	defer ctx.DestroyComputePipeline(pMean)
	pEnc4Ref := mkPipe("SealViterbi4Ref", SealKVViterbiEncodeShader(4), uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc4Ref)
	pEnc2Ref := mkPipe("SealViterbi2Ref", SealKVViterbiEncodeShader(2), uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc2Ref)
	pEnc4V2 := mkPipe("SealViterbiV2_4", spvV4, uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc4V2)
	pEnc2V2 := mkPipe("SealViterbiV2_2", spvV2, uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc2V2)
	pEnc4V3 := mkPipe("SealViterbiV3F_4", spvV4Fast, uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc4V3)
	pEnc2V3 := mkPipe("SealViterbiV3F_2", spvV2Fast, uint32(unsafe.Sizeof(SealKVViterbiPushConst{})))
	defer ctx.DestroyComputePipeline(pEnc2V3)

	pAttn44Ref := mkPipe("SealAttn44Ref", QSAAttentionSealKVShader(4, 4), uint32(unsafe.Sizeof(SealKVAttnPushConst{})))
	defer ctx.DestroyComputePipeline(pAttn44Ref)
	pAttn42Ref := mkPipe("SealAttn42Ref", QSAAttentionSealKVShader(4, 2), uint32(unsafe.Sizeof(SealKVAttnPushConst{})))
	defer ctx.DestroyComputePipeline(pAttn42Ref)
	pAttn22Ref := mkPipe("SealAttn22Ref", QSAAttentionSealKVShader(2, 2), uint32(unsafe.Sizeof(SealKVAttnPushConst{})))
	defer ctx.DestroyComputePipeline(pAttn22Ref)

	pAttn44V5 := mkPipe("SealPrefV5_4_4", spvA44, uint32(unsafe.Sizeof(SealKVAttnV5PushConst{})))
	defer ctx.DestroyComputePipeline(pAttn44V5)
	pAttn42V5 := mkPipe("SealPrefV5_4_2", spvA42, uint32(unsafe.Sizeof(SealKVAttnV5PushConst{})))
	defer ctx.DestroyComputePipeline(pAttn42V5)
	pAttn22V5 := mkPipe("SealPrefV5_2_2", spvA22, uint32(unsafe.Sizeof(SealKVAttnV5PushConst{})))
	defer ctx.DestroyComputePipeline(pAttn22V5)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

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

	// 1. Test 3-region accuracy (Sink 0..127 + Sealed 128..191 + Window 192..223) AND bit-exact ViterbiV2!
	const totalT = 224
	const sealedEnd = 192
	const nResPages = 64
	const nLogPages = (totalT+3)/4 + 1
	cbF32, _ := BuildSealKVCodebookL10()
	cbBuf := mkHost(1024 * 4)
	copy(unsafe.Slice((*float32)(cbBuf.Mapped), 1024), cbF32[:])
	invFreq, mscale := computeYaRNTestFreq(64, 1e7, 262144, 1048576)
	invBuf := mkHost(32 * 4)
	copy(unsafe.Slice((*float32)(invBuf.Mapped), 32), invFreq)

	rng := rand.New(rand.NewSource(20261226))
	qBuf := mkHost(totalT * 24 * 512 * 4)
	qBufRot := mkHost(totalT * 24 * 512 * 4)
	kIn := mkHost(totalT * 512 * 4)
	vIn := mkHost(totalT * 512 * 4)
	qNorm := mkHost(256 * 4)
	kNorm := mkHost(256 * 4)
	p2s := mkHost(uint64(nLogPages) * 4)
	sel := mkHost(totalT * 256 * 4)
	wid := mkHost(totalT * 4)
	sinkKV := mkHost(SealKVSinkTokens * 2 * 2 * 128 * 4)
	winKV := mkHost(SealKVRingTokens * 2 * 2 * 128 * 4)
	stageKV := mkHost(totalT * 2 * 2 * 128 * 4)
	meanBuf := mkHost(uint64(sealedEnd/16) * 2 * SealKVMeanU32PerH * 4)
	resNorm := mkHost(64 * 2 * 2 * 256 * 4)
	resSc := mkHost(64 * 2 * 2 * 4)

	kC4Ref, vC4Ref, kS4Ref, vS4Ref := mkHost(nResPages*1024), mkHost(nResPages*1024), mkHost(nResPages*32), mkHost(nResPages*32)
	kC2Ref, vC2Ref, kS2Ref, vS2Ref := mkHost(nResPages*512), mkHost(nResPages*512), mkHost(nResPages*32), mkHost(nResPages*32)
	kC4V2, vC4V2, kS4V2, vS4V2 := mkHost(nResPages*1024), mkHost(nResPages*1024), mkHost(nResPages*32), mkHost(nResPages*32)
	kC2V2, vC2V2, kS2V2, vS2V2 := mkHost(nResPages*512), mkHost(nResPages*512), mkHost(nResPages*32), mkHost(nResPages*32)
	kC4V3, vC4V3, kS4V3, vS4V3 := mkHost(nResPages*1024), mkHost(nResPages*1024), mkHost(nResPages*32), mkHost(nResPages*32)
	kC2V3, vC2V3, kS2V3, vS2V3 := mkHost(nResPages*512), mkHost(nResPages*512), mkHost(nResPages*32), mkHost(nResPages*32)
	outRef := mkHost(totalT * 6144 * 4)
	outV5 := mkHost(totalT * 6144 * 4)
	outV5S8 := mkHost(totalT * 6144)
	outV5Sc := mkHost(totalT * 24 * 4)

	defer func() {
		for _, b := range []*vk.Buffer{
			cbBuf, invBuf, qBuf, qBufRot, kIn, vIn, qNorm, kNorm, p2s, sel, wid,
			sinkKV, winKV, stageKV, meanBuf, resNorm, resSc,
			kC4Ref, vC4Ref, kS4Ref, vS4Ref, kC2Ref, vC2Ref, kS2Ref, vS2Ref,
			kC4V2, vC4V2, kS4V2, vS4V2, kC2V2, vC2V2, kS2V2, vS2V2,
			kC4V3, vC4V3, kS4V3, vS4V3, kC2V3, vC2V3, kS2V3, vS2V3,
			outRef, outV5, outV5S8, outV5Sc,
		} {
			ctx.DestroyBuffer(b)
		}
	}()

	qS := unsafe.Slice((*float32)(qBuf.Mapped), totalT*24*512)
	for i := range qS {
		qS[i] = float32(rng.NormFloat64() * 0.4)
	}
	copy(unsafe.Slice((*float32)(qBufRot.Mapped), totalT*24*512), qS)
	kS := unsafe.Slice((*float32)(kIn.Mapped), totalT*512)
	vS := unsafe.Slice((*float32)(vIn.Mapped), totalT*512)
	for i := range kS {
		kS[i] = float32(rng.NormFloat64() * 0.6)
		vS[i] = float32(rng.NormFloat64() * 0.5)
	}
	for d := 0; d < 256; d++ {
		unsafe.Slice((*float32)(qNorm.Mapped), 256)[d] = float32(1.0 + 0.2*rng.NormFloat64())
		unsafe.Slice((*float32)(kNorm.Mapped), 256)[d] = float32(1.0 + 0.2*rng.NormFloat64())
	}
	p2sS := unsafe.Slice((*uint32)(p2s.Mapped), nLogPages)
	for i := range p2sS {
		p2sS[i] = 0xFFFFFFFF
	}
	perm := rng.Perm(nResPages)
	for p := 32; p < sealedEnd/4; p++ {
		p2sS[p] = uint32(perm[p-32])
	}
	selS := unsafe.Slice((*uint32)(sel.Mapped), totalT*256)
	widS := unsafe.Slice((*uint32)(wid.Mapped), totalT)
	for ti := 0; ti < totalT; ti++ {
		widS[ti] = uint32(ti + 1)
		for j := 0; j <= ti; j++ {
			selS[ti*256+j] = uint32(j)
		}
	}

	pcPrep := SealKVPrepPushConst{
		QFullAddr: qBuf.BDA, KInAddr: kIn.BDA, VInAddr: vIn.BDA, QNormWAddr: qNorm.BDA, KNormWAddr: kNorm.BDA,
		SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, StageKVAddr: stageKV.BDA,
		RoPEInvFreqAddr: invBuf.BDA, BasePos: 0, T: totalT, RoPEMScale: mscale,
	}
	pcMean := SealKVBlockMeanPushConst{
		WinKVAddr: winKV.BDA, StageKVAddr: stageKV.BDA, MeanAddr: meanBuf.BDA,
		ResNormAddr: resNorm.BDA, ResScaleAddr: resSc.BDA,
		StartBlock: 128 / 16, StageBasePos: 0, StageT: totalT,
	}
	runEnc := func(p4, p2 *vk.ComputePipeline, w4, w2 uint32, kc4, vc4, ks4, vs4, kc2, vc2, ks2, vs2 *vk.Buffer) {
		pcK4 := SealKVViterbiPushConst{ResNormAddr: resNorm.BDA, ResScaleAddr: resSc.BDA, CodebookAddr: cbBuf.BDA, CacheCodeAddr: kc4.BDA, CacheScaleAddr: ks4.BDA, PageToSlotAddr: p2s.BDA, StartTok: 128, Side: 0}
		pcV4 := pcK4
		pcV4.CacheCodeAddr, pcV4.CacheScaleAddr, pcV4.Side = vc4.BDA, vs4.BDA, 1
		pcK2 := pcK4
		pcK2.CacheCodeAddr, pcK2.CacheScaleAddr, pcK2.Side = kc2.BDA, ks2.BDA, 0
		pcV2 := pcK4
		pcV2.CacheCodeAddr, pcV2.CacheScaleAddr, pcV2.Side = vc2.BDA, vs2.BDA, 1
		ctx.CmdBindDispatch(cb, p4, unsafe.Pointer(&pcK4), uint32(unsafe.Sizeof(pcK4)), (64*4)/w4, 1, 1)
		ctx.CmdBindDispatch(cb, p4, unsafe.Pointer(&pcV4), uint32(unsafe.Sizeof(pcV4)), (64*4)/w4, 1, 1)
		ctx.CmdBindDispatch(cb, p2, unsafe.Pointer(&pcK2), uint32(unsafe.Sizeof(pcK2)), (64*4)/w2, 1, 1)
		ctx.CmdBindDispatch(cb, p2, unsafe.Pointer(&pcV2), uint32(unsafe.Sizeof(pcV2)), (64*4)/w2, 1, 1)
	}

	pcPrepRot := pcPrep
	pcPrepRot.QFullAddr = qBufRot.BDA
	pcPrepRot.Flags = 1
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcPrepRot), uint32(unsafe.Sizeof(pcPrepRot)), 4, totalT, 1)
	ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcPrep), uint32(unsafe.Sizeof(pcPrep)), 4, totalT, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pMean, unsafe.Pointer(&pcMean), uint32(unsafe.Sizeof(pcMean)), 4, 2, 2)
	ctx.CmdBarrierCompute(cb)
	runEnc(pEnc4Ref, pEnc2Ref, 1, 1, kC4Ref, vC4Ref, kS4Ref, vS4Ref, kC2Ref, vC2Ref, kS2Ref, vS2Ref)
	runEnc(pEnc4V2, pEnc2V2, SealKVViterbiEncodeV2WavesPerWG(4), SealKVViterbiEncodeV2WavesPerWG(2), kC4V2, vC4V2, kS4V2, vS4V2, kC2V2, vC2V2, kS2V2, vS2V2)
	runEnc(pEnc4V3, pEnc2V3, SealKVViterbiEncodeV2WavesPerWG(4), SealKVViterbiEncodeV2WavesPerWG(2), kC4V3, vC4V3, kS4V3, vS4V3, kC2V3, vC2V3, kS2V3, vS2V3)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	sha := func(b *vk.Buffer, n int) string {
		s := sha256.Sum256(unsafe.Slice((*byte)(b.Mapped), n))
		return hex.EncodeToString(s[:])
	}
	if sha(kC4Ref, nResPages*1024) != sha(kC4V2, nResPages*1024) || sha(vC4Ref, nResPages*1024) != sha(vC4V2, nResPages*1024) {
		t.Fatalf("SealViterbiV2(4) NOT bit-exact with reference!")
	}
	if sha(kC2Ref, nResPages*512) != sha(kC2V2, nResPages*512) || sha(vC2Ref, nResPages*512) != sha(vC2V2, nResPages*512) {
		t.Fatalf("SealViterbiV2(2) NOT bit-exact with reference!")
	}
	t.Logf("[BIT-EXACT PASS] SealKVViterbiEncodeV2(4) & (2) match reference SHA-256 100%%!")
	diffBytes := func(a, b *vk.Buffer, n int) int {
		sa := unsafe.Slice((*byte)(a.Mapped), n)
		sb := unsafe.Slice((*byte)(b.Mapped), n)
		d := 0
		for i := 0; i < n; i++ {
			if sa[i] != sb[i] {
				d++
			}
		}
		return d
	}
	t.Logf("[V3Fast vs V2 byte diffs] k4=%d/%d v4=%d/%d k2=%d/%d v2=%d/%d",
		diffBytes(kC4V2, kC4V3, nResPages*1024), nResPages*1024,
		diffBytes(vC4V2, vC4V3, nResPages*1024), nResPages*1024,
		diffBytes(kC2V2, kC2V3, nResPages*512), nResPages*512,
		diffBytes(vC2V2, vC2V3, nResPages*512), nResPages*512)
	// Compare attention output using V3Fast codes directly against V2 reference codes!
	checkV3VsV2 := func(name string, pRef *vk.ComputePipeline, kc2, vc2, ks2, vs2, kc3, vc3, ks3, vs3 *vk.Buffer) {
		pc2 := SealKVAttnPushConst{
			QFullAddr: qBuf.BDA, KCacheAddr: kc2.BDA, VCacheAddr: vc2.BDA, KScaleAddr: ks2.BDA, VScaleAddr: vs2.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outRef.BDA, PageToSlotAddr: p2s.BDA,
			SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
			SelStride: 256, SealedEnd: sealedEnd, PadOutF16: 0,
		}
		pc3 := pc2
		pc3.KCacheAddr, pc3.VCacheAddr, pc3.KScaleAddr, pc3.VScaleAddr, pc3.OutAddr = kc3.BDA, vc3.BDA, ks3.BDA, vs3.BDA, outV5.BDA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), 24, totalT, 1)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pc3), uint32(unsafe.Sizeof(pc3)), 24, totalT, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		ref := unsafe.Slice((*float32)(outRef.Mapped), totalT*6144)
		got := unsafe.Slice((*float32)(outV5.Mapped), totalT*6144)
		var dot, nr, ng, diff2, maxD float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			d := math.Abs(r - g)
			diff2 += d * d
			if d > maxD {
				maxD = d
			}
		}
		t.Logf("[V3Fast vs V2 Attn %-6s] cos=%.7f relL2=%.5f maxDiff=%.5f", name, dot/math.Sqrt(nr*ng), math.Sqrt(diff2/nr), maxD)
	}
	checkV3VsV2("K4V4", pAttn44Ref, kC4V2, vC4V2, kS4V2, vS4V2, kC4V3, vC4V3, kS4V3, vS4V3)
	checkV3VsV2("K4V2", pAttn42Ref, kC4V2, vC2V2, kS4V2, vS2V2, kC4V3, vC2V3, kS4V3, vS2V3)
	checkV3VsV2("K2V2", pAttn22Ref, kC2V2, vC2V2, kS2V2, vS2V2, kC2V3, vC2V3, kS2V3, vS2V3)

	// 2. Verify QSAPrefillAttnSealKV_V5 vs reference across all 3 modes (4,4 / 4,2 / 2,2) + Sink/Sealed/Window + Pad=2 S8!
	checkMode := func(name string, pRef, pV5 *vk.ComputePipeline, kc, vc, ks, vs *vk.Buffer) {
		pcRef := SealKVAttnPushConst{
			QFullAddr: qBuf.BDA, KCacheAddr: kc.BDA, VCacheAddr: vc.BDA, KScaleAddr: ks.BDA, VScaleAddr: vs.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outRef.BDA, PageToSlotAddr: p2s.BDA,
			SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
			SelStride: 256, SealedEnd: sealedEnd, PadOutF16: 0,
		}
		pcV5 := SealKVAttnV5PushConst{
			QFullAddr: qBuf.BDA, KCacheAddr: kc.BDA, VCacheAddr: vc.BDA, KScaleAddr: ks.BDA, VScaleAddr: vs.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outV5.BDA, PageToSlotAddr: p2s.BDA,
			SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
			SelStrideAndFlags: PackSealV5StrideFlags(256, 0, false), SealedEnd: sealedEnd,
		}
		pcV5S8 := pcV5
		pcV5S8.OutAddr = outV5S8.BDA
		pcV5S8.OutScaleAddr = outV5Sc.BDA
		pcV5S8.SelStrideAndFlags = PackSealV5StrideFlags(256, 2, false)

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), 24, totalT, 1)
		ctx.CmdBindDispatch(cb, pV5, unsafe.Pointer(&pcV5), uint32(unsafe.Sizeof(pcV5)), 2, totalT, 1)
		ctx.CmdBindDispatch(cb, pV5, unsafe.Pointer(&pcV5S8), uint32(unsafe.Sizeof(pcV5S8)), 2, totalT, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		ref := unsafe.Slice((*float32)(outRef.Mapped), totalT*6144)
		got := unsafe.Slice((*float32)(outV5.Mapped), totalT*6144)
		var dot, nr, ng, diff2, maxD float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			d := math.Abs(r - g)
			diff2 += d * d
			if d > maxD {
				maxD = d
			}
		}
		cos := dot / math.Sqrt(nr*ng)
		relL2 := math.Sqrt(diff2 / nr)

		// Also check Pad=2 S8 dequantized against ref
		s8Bytes := unsafe.Slice((*int8)(outV5S8.Mapped), totalT*6144)
		s8Sc := unsafe.Slice((*float32)(outV5Sc.Mapped), totalT*24)
		var s8Diff2 float64
		for ti := 0; ti < totalT; ti++ {
			for qh := 0; qh < 24; qh++ {
				sc := float64(s8Sc[ti*24+qh])
				base := ti*6144 + qh*256
				for d := 0; d < 256; d++ {
					dq := float64(s8Bytes[base+d]) * sc
					df := float64(ref[base+d]) - dq
					s8Diff2 += df * df
				}
			}
		}
		s8RelL2 := math.Sqrt(s8Diff2 / nr)
		t.Logf("[3-Region Equiv %-8s] FP32: cos=%.7f relL2=%.5f maxDiff=%.5f | Pad=2 S8: relL2=%.5f", name, cos, relL2, maxD, s8RelL2)
		if cos < 0.9999 || relL2 > 0.005 {
			t.Fatalf("%s FP32 V5 mismatch vs ref: cos=%.7f relL2=%.5f maxDiff=%.5f", name, cos, relL2, maxD)
		}
		if s8RelL2 > 0.015 {
			t.Fatalf("%s Pad=2 S8 V5 mismatch vs ref: relL2=%.5f", name, s8RelL2)
		}
	}
	checkMode("K4V4", pAttn44Ref, pAttn44V5, kC4V2, vC4V2, kS4V2, vS4V2)
	checkMode("K4V2", pAttn42Ref, pAttn42V5, kC4V2, vC2V2, kS4V2, vS2V2)
	checkMode("K2V2", pAttn22Ref, pAttn22V5, kC2V2, vC2V2, kS2V2, vS2V2)
	checkMode("K4V4_V3", pAttn44Ref, pAttn44V5, kC4V3, vC4V3, kS4V3, vS4V3)
	checkMode("K4V2_V3", pAttn42Ref, pAttn42V5, kC4V3, vC2V3, kS4V3, vS2V3)
	checkMode("K2V2_V3", pAttn22Ref, pAttn22V5, kC2V3, vC2V3, kS2V3, vS2V3)

	// 3. GDDR6 VRAM Microbenchmark: Viterbi Ref vs V2 (4096 tok) & Prefill Attn Ref vs V5 (1024 tok x 2048 KV)!
	mkDev := func(sz uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer((sz+63)&^63, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const bTok = 4096
	dRes := mkDev(bTok * 2 * 2 * 256 * 4)
	dResSc := mkDev(bTok * 2 * 2 * 4)
	dKC4 := mkDev(1024 * 1024)
	dKC2 := mkDev(1024 * 512)
	dKS := mkDev(1024 * 32)
	dP2S := mkDev(2048 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dRes, dResSc, dKC4, dKC2, dKS, dP2S} {
			ctx.DestroyBuffer(b)
		}
	}()
	benchVit := func(name string, pipe *vk.ComputePipeline, wavesPerWG uint32, dstC *vk.Buffer) float64 {
		pc := SealKVViterbiPushConst{
			ResNormAddr: dRes.BDA, ResScaleAddr: dResSc.BDA, CodebookAddr: cbBuf.BDA,
			CacheCodeAddr: dstC.BDA, CacheScaleAddr: dKS.BDA, PageToSlotAddr: dP2S.BDA, StartTok: 0, Side: 0,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		for it := 0; it < 4; it++ {
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (bTok*4)/wavesPerWG, 1, 1)
			ctx.CmdBarrierCompute(cb)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		t0 := time.Now()
		_ = ctx.SubmitAndWait(0, cb)
		ms := float64(time.Since(t0).Microseconds()) / 4000.0
		t.Logf("[Bench GDDR6 Viterbi %-12s 4096 tok] %.2f ms (18K x 12L proj = %.1f ms)", name, ms, ms*(18432.0/4096.0)*12.0)
		return ms
	}
	v4RefMS := benchVit("V4_Ref", pEnc4Ref, 1, dKC4)
	v4V2MS := benchVit("V4_V2", pEnc4V2, SealKVViterbiEncodeV2WavesPerWG(4), dKC4)
	v4V3MS := benchVit("V4_V3Fast", pEnc4V3, SealKVViterbiEncodeV2WavesPerWG(4), dKC4)
	v2RefMS := benchVit("V2_Ref", pEnc2Ref, 1, dKC2)
	v2V2MS := benchVit("V2_V2", pEnc2V2, SealKVViterbiEncodeV2WavesPerWG(2), dKC2)
	v2V3MS := benchVit("V2_V3Fast", pEnc2V3, SealKVViterbiEncodeV2WavesPerWG(2), dKC2)
	t.Logf("Viterbi Speedup: 4-bit V2=%.2fx V3F=%.2fx (%.2f -> %.2f -> %.2f ms) | 2-bit V2=%.2fx V3F=%.2fx (%.2f -> %.2f -> %.2f ms)",
		v4RefMS/v4V2MS, v4RefMS/v4V3MS, v4RefMS, v4V2MS, v4V3MS, v2RefMS/v2V2MS, v2RefMS/v2V3MS, v2RefMS, v2V2MS, v2V3MS)

	// Bench Prefill Attn 4_2: 1024 query tokens x 2048 sealed KV tokens!
	const aT = 1024
	const aW = 2048
	dQ := mkDev(aT * 24 * 512 * 4)
	dOut := mkDev(aT * 6144 * 4)
	dOutSc := mkDev(aT * 24 * 4)
	dMean := mkDev(512 * 2 * SealKVMeanU32PerH * 4)
	dSink := mkDev(SealKVSinkTokens * 2 * 2 * 128 * 4)
	dWin := mkDev(SealKVRingTokens * 2 * 2 * 128 * 4)
	hSel := mkHost(aT * 2064 * 4)
	hWid := mkHost(aT * 4)
	hP2S := mkHost(2048 * 4)
	for i := 0; i < 2048; i++ {
		unsafe.Slice((*uint32)(hP2S.Mapped), 2048)[i] = uint32(i & 511)
	}
	hSelS := unsafe.Slice((*uint32)(hSel.Mapped), aT*2064)
	hWidS := unsafe.Slice((*uint32)(hWid.Mapped), aT)
	for ti := 0; ti < aT; ti++ {
		hWidS[ti] = aW
		for j := 0; j < aW; j++ {
			hSelS[ti*2064+j] = uint32(128 + j) // 100% sealed!
		}
	}
	defer func() {
		for _, b := range []*vk.Buffer{dQ, dOut, dOutSc, dMean, dSink, dWin, hSel, hWid, hP2S} {
			ctx.DestroyBuffer(b)
		}
	}()
	pcAR := SealKVAttnPushConst{
		QFullAddr: dQ.BDA, KCacheAddr: dKC4.BDA, VCacheAddr: dKC2.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dKS.BDA,
		SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, OutAddr: dOut.BDA, PageToSlotAddr: hP2S.BDA,
		SinkKVAddr: dSink.BDA, WinKVAddr: dWin.BDA, MeanAddr: dMean.BDA, CodebookAddr: cbBuf.BDA,
		SelStride: 2064, SealedEnd: 4096, PadOutF16: 1,
	}
	pcAV := SealKVAttnV5PushConst{
		QFullAddr: dQ.BDA, KCacheAddr: dKC4.BDA, VCacheAddr: dKC2.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dKS.BDA,
		SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, OutAddr: dOut.BDA, OutScaleAddr: dOutSc.BDA, PageToSlotAddr: hP2S.BDA,
		SinkKVAddr: dSink.BDA, WinKVAddr: dWin.BDA, MeanAddr: dMean.BDA, CodebookAddr: cbBuf.BDA,
		SelStrideAndFlags: PackSealV5StrideFlags(2064, 2, false), SealedEnd: 4096,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	ctx.CmdBindDispatch(cb, pAttn42Ref, unsafe.Pointer(&pcAR), uint32(unsafe.Sizeof(pcAR)), 24, aT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tA0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	refAttnMS := float64(time.Since(tA0).Microseconds()) / 1000.0

	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pAttn42V5, unsafe.Pointer(&pcAV), uint32(unsafe.Sizeof(pcAV)), 2, aT, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tA1 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	v5AttnMS := float64(time.Since(tA1).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 PrefillAttn_4_2 1024x2048] Ref=%.2f ms -> V5=%.2f ms (%.2fx faster! 18K x 12L proj: %.0f -> %.0f ms)",
		refAttnMS, v5AttnMS, refAttnMS/v5AttnMS, refAttnMS*18.0*12.0, v5AttnMS*18.0*12.0)

	// 4. Verify & Bench SealStageToFP16Rot(4,2) + QSAPrefillAttnF16Rot + QSAPrefillAttnSealKV_V5(CompactStageFP16)!
	spvStg42 := SealStageToFP16RotShader(4, 2)
	spvF16Rot := QSAPrefillAttnF16RotShader()
	for name, words := range map[string][]uint32{
		"SealStageFP16_42": spvStg42,
		"SealAttnF16Rot":   spvF16Rot,
	} {
		if _, err := exec.LookPath("spirv-val"); err == nil {
			f, _ := os.CreateTemp("", name+"-*.spv")
			raw := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(raw[i*4:], w)
			}
			_, _ = f.Write(raw)
			_ = f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			_ = os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}
	pStg42 := mkPipe("SealStageFP16_42", spvStg42, uint32(unsafe.Sizeof(SealStageToFP16RotPushConst{})))
	defer ctx.DestroyComputePipeline(pStg42)
	pAttnF16Rot := mkPipe("SealAttnF16Rot", spvF16Rot, uint32(unsafe.Sizeof(SealAttnF16RotPushConst{})))
	defer ctx.DestroyComputePipeline(pAttnF16Rot)

	// Accuracy test on the 224-token 3-region setup (Sink + Sealed + Win): both pure F16Rot AND V5-CompactStageFP16!
	stK := mkHost(nLogPages * 4096)
	stV := mkHost(nLogPages * 4096)
	stDesc := mkHost(128)
	stP2Stg := mkHost(nLogPages * 4)
	outStgF16 := mkHost(totalT * 6144 * 4)
	outV5Stg := mkHost(totalT * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{stK, stV, stDesc, stP2Stg, outStgF16, outV5Stg} {
			ctx.DestroyBuffer(b)
		}
	}()
	p2StgS := unsafe.Slice((*uint32)(stP2Stg.Mapped), nLogPages)
	for i := range p2StgS {
		// Stage even pages, leave odd pages as 0xFFFFFFFF to stress-test V5 mixed StageFP16-hit + CPTC-fallback!
		if i%2 == 0 {
			p2StgS[i] = uint32(i)
		} else {
			p2StgS[i] = 0xFFFFFFFF
		}
	}
	descS := unsafe.Slice((*uint64)(stDesc.Mapped), 16)
	clear(descS)
	descS[0], descS[1], descS[2], descS[3] = stK.BDA, stV.BDA, stP2Stg.BDA, 0
	pcStg := SealStageToFP16RotPushConst{
		KCacheAddr: kC4V2.BDA, VCacheAddr: vC2V2.BDA, KScaleAddr: kS4V2.BDA, VScaleAddr: vS2V2.BDA,
		PageToSlotAddr: p2s.BDA, SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA,
		CodebookAddr: cbBuf.BDA, DstDescAddr: stDesc.BDA, StartPageOrDst: 0, PageCount: totalT / 4,
		SealedEnd: sealedEnd, Flags: 1,
	}
	pcF16Rot := SealAttnF16RotPushConst{
		QFullAddr: qBuf.BDA, StageKAddr: stK.BDA, StageVAddr: stV.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outStgF16.BDA,
		SelStrideAndFlags: PackSealV5StrideFlags(256, 0, false),
	}
	pcV5Mix := SealKVAttnV5PushConst{
		QFullAddr: qBuf.BDA, KCacheAddr: kC4V2.BDA, VCacheAddr: vC2V2.BDA, KScaleAddr: kS4V2.BDA, VScaleAddr: vS2V2.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outV5Stg.BDA, PageToSlotAddr: p2s.BDA,
		SysOrDescAddr: stDesc.BDA, SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA,
		CodebookAddr: cbBuf.BDA, SelStrideAndFlags: PackSealV5StrideFlags(256, 0, true), SealedEnd: sealedEnd,
	}
	pcRef42 := SealKVAttnPushConst{
		QFullAddr: qBuf.BDA, KCacheAddr: kC4V2.BDA, VCacheAddr: vC2V2.BDA, KScaleAddr: kS4V2.BDA, VScaleAddr: vS2V2.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outRef.BDA, PageToSlotAddr: p2s.BDA,
		SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
		SelStride: 256, SealedEnd: sealedEnd, PadOutF16: 0,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pAttn42Ref, unsafe.Pointer(&pcRef42), uint32(unsafe.Sizeof(pcRef42)), 24, totalT, 1)
	ctx.CmdBindDispatch(cb, pStg42, unsafe.Pointer(&pcStg), uint32(unsafe.Sizeof(pcStg)), totalT/4, 1, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pAttnF16Rot, unsafe.Pointer(&pcF16Rot), uint32(unsafe.Sizeof(pcF16Rot)), 2, totalT, 1)
	ctx.CmdBindDispatch(cb, pAttn42V5, unsafe.Pointer(&pcV5Mix), uint32(unsafe.Sizeof(pcV5Mix)), 2, totalT, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	checkCos := func(label string, gotBuf *vk.Buffer) {
		ref := unsafe.Slice((*float32)(outRef.Mapped), totalT*6144)
		got := unsafe.Slice((*float32)(gotBuf.Mapped), totalT*6144)
		var dot, nr, ng, diff2 float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			diff2 += (r - g) * (r - g)
		}
		cos := dot / math.Sqrt(nr*ng)
		relL2 := math.Sqrt(diff2 / nr)
		t.Logf("[3-Region Equiv %-26s] cos=%.7f relL2=%.6f", label, cos, relL2)
		if cos < 0.99999 || relL2 > 0.002 {
			t.Fatalf("%s mismatch: cos=%.7f relL2=%.6f", label, cos, relL2)
		}
	}
	checkCos("SealStageFP16+F16Rot K4V2", outStgF16)
	checkCos("SealV5+50%StageFP16  K4V2", outV5Stg)

	// Microbench SealStageToFP16Rot (1024 pages) + QSAPrefillAttnF16Rot (1024x2048) + V5(100% StageFP16 hit)!
	dStK := mkDev(4608 * 4096)
	dStV := mkDev(4608 * 4096)
	dP2Stg := mkHost(2048 * 4)
	for i := 0; i < 2048; i++ {
		unsafe.Slice((*uint32)(dP2Stg.Mapped), 2048)[i] = uint32(i)
	}
	defer func() {
		for _, b := range []*vk.Buffer{dStK, dStV, dP2Stg} {
			ctx.DestroyBuffer(b)
		}
	}()
	descS[0], descS[1], descS[2], descS[3] = dStK.BDA, dStV.BDA, dP2Stg.BDA, 0
	pcStgBench := SealStageToFP16RotPushConst{
		KCacheAddr: dKC4.BDA, VCacheAddr: dKC2.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dKS.BDA,
		PageToSlotAddr: hP2S.BDA, SinkKVAddr: dSink.BDA, WinKVAddr: dWin.BDA, MeanAddr: dMean.BDA,
		CodebookAddr: cbBuf.BDA, DstDescAddr: stDesc.BDA, StartPageOrDst: 32, PageCount: 1024,
		SealedEnd: 16384, Flags: 0,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pStg42, unsafe.Pointer(&pcStgBench), uint32(unsafe.Sizeof(pcStgBench)), 1024, 1, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tS0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	stg1KMS := float64(time.Since(tS0).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 SealStageFP16 1024 pages (4K tok)] %.3f ms (18K=4608p x 12L = %.1f ms!)", stg1KMS, stg1KMS*4.5*12.0)

	pcF16Bench := SealAttnF16RotPushConst{
		QFullAddr: dQ.BDA, StageKAddr: dStK.BDA, StageVAddr: dStV.BDA,
		SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, OutAddr: dOut.BDA, OutScaleAddr: dOutSc.BDA,
		SelStrideAndFlags: PackSealV5StrideFlags(2064, 2, false),
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pAttnF16Rot, unsafe.Pointer(&pcF16Bench), uint32(unsafe.Sizeof(pcF16Bench)), 2, aT, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tF0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	f16RotMS := float64(time.Since(tF0).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 SealAttnF16Rot 1024x2048] %.2f ms (18K x 12L proj: %.0f ms -> %.1fx vs Ref!)",
		f16RotMS, f16RotMS*18.0*12.0, refAttnMS/f16RotMS)

	pcV5Hit := pcAV
	pcV5Hit.SysOrDescAddr = stDesc.BDA
	pcV5Hit.SelStrideAndFlags = PackSealV5StrideFlags(2064, 2, true)
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pAttn42V5, unsafe.Pointer(&pcV5Hit), uint32(unsafe.Sizeof(pcV5Hit)), 2, aT, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tV0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	v5HitMS := float64(time.Since(tV0).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 SealAttnV5+StageHit 1024x2048] %.2f ms (18K x 12L proj: %.0f ms -> %.1fx vs Ref!)",
		v5HitMS, v5HitMS*18.0*12.0, refAttnMS/v5HitMS)

	// 5. Verify & Bench SealStageToINT8Rot(4,2) + 396-TOPS QSAPrefillAttnV5Rot!
	spvStgI8R := SealStageToINT8RotShader(4, 2)
	spvV5Rot := QSAPrefillAttnV5RotShader()
	for name, words := range map[string][]uint32{
		"SealStageI8Rot42": spvStgI8R,
		"QSAPrefAttnV5Rot": spvV5Rot,
	} {
		if _, err := exec.LookPath("spirv-val"); err == nil {
			f, _ := os.CreateTemp("", name+"-*.spv")
			raw := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(raw[i*4:], w)
			}
			_, _ = f.Write(raw)
			_ = f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			_ = os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}
	pStgI8R := mkPipe("SealStageI8Rot42", spvStgI8R, uint32(unsafe.Sizeof(SealStageToFP16RotPushConst{})))
	defer ctx.DestroyComputePipeline(pStgI8R)
	pAttnV5Rot := mkPipe("QSAPrefAttnV5Rot", spvV5Rot, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pAttnV5Rot)

	stI8K := mkHost(nLogPages * 2048)
	stI8V := mkHost(nLogPages * 2048)
	stI8KSc := mkHost(nLogPages * 32)
	stI8VSc := mkHost(nLogPages * 32)
	outI8Rot := mkHost(totalT * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{stI8K, stI8V, stI8KSc, stI8VSc, outI8Rot} {
			ctx.DestroyBuffer(b)
		}
	}()
	clear(descS)
	descS[0], descS[1], descS[2], descS[3] = stI8K.BDA, stI8V.BDA, stI8KSc.BDA, stI8VSc.BDA
	pcI8Rot := QSAAttentionBatchPushConst{
		QFullAddr: qBufRot.BDA, KCacheAddr: stI8K.BDA, VCacheAddr: stI8V.BDA, KScaleAddr: stI8KSc.BDA, VScaleAddr: stI8VSc.BDA,
		SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outI8Rot.BDA, SelStride: 256, Pad: 0, KVFlags: 1,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pStgI8R, unsafe.Pointer(&pcStg), uint32(unsafe.Sizeof(pcStg)), totalT/4, 1, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pAttnV5Rot, unsafe.Pointer(&pcI8Rot), uint32(unsafe.Sizeof(pcI8Rot)), 2, totalT, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	{
		ref := unsafe.Slice((*float32)(outRef.Mapped), totalT*6144)
		got := unsafe.Slice((*float32)(outI8Rot.Mapped), totalT*6144)
		var dot, nr, ng, diff2 float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			diff2 += (r - g) * (r - g)
		}
		cos := dot / math.Sqrt(nr*ng)
		relL2 := math.Sqrt(diff2 / nr)
		t.Logf("[3-Region Equiv SealStageI8Rot+V5Rot K4V2 ] cos=%.7f relL2=%.6f", cos, relL2)
		if cos < 0.9995 {
			t.Fatalf("SealStageI8Rot+V5Rot cosine too low: %.7f", cos)
		}
	}

	// Verify 2-tier Stage-1 + Stage-2 (bit-31 MSB in PageToStage) exactness vs Stage-1-only!
	{
		cap1 := uint32(totalT / 8) // split 50/50 across Stage-1 and Stage-2!
		st2K := mkHost(nLogPages * 2048)
		st2V := mkHost(nLogPages * 2048)
		st2KSc := mkHost(nLogPages * 32)
		st2VSc := mkHost(nLogPages * 32)
		p2Stg2 := mkHost(nLogPages * 4)
		out2Tier := mkHost(totalT * 6144 * 4)
		defer func() {
			for _, b := range []*vk.Buffer{st2K, st2V, st2KSc, st2VSc, p2Stg2, out2Tier} {
				ctx.DestroyBuffer(b)
			}
		}()
		clear(descS)
		descS[0], descS[1], descS[2], descS[3] = stI8K.BDA, stI8V.BDA, stI8KSc.BDA, stI8VSc.BDA
		descS[4], descS[5], descS[6], descS[7] = st2K.BDA, st2V.BDA, st2KSc.BDA, st2VSc.BDA
		descS[9] = uint64(cap1) << 32
		pcStg2 := pcStg
		pcStg2.PageToStageAddr = p2Stg2.BDA
		pcI8Rot2 := pcI8Rot
		pcI8Rot2.OutAddr = out2Tier.BDA
		pcI8Rot2.PageToSlotAddr = p2Stg2.BDA
		pcI8Rot2.SysKCacheAddr = st2K.BDA
		pcI8Rot2.SysVCacheAddr = st2V.BDA
		pcI8Rot2.SysKScaleAddr = st2KSc.BDA
		pcI8Rot2.SysVScaleAddr = st2VSc.BDA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pStgI8R, unsafe.Pointer(&pcStg2), uint32(unsafe.Sizeof(pcStg2)), totalT/4, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pAttnV5Rot, unsafe.Pointer(&pcI8Rot2), uint32(unsafe.Sizeof(pcI8Rot2)), 2, totalT, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		ref1 := unsafe.Slice((*float32)(outI8Rot.Mapped), totalT*6144)
		got2 := unsafe.Slice((*float32)(out2Tier.Mapped), totalT*6144)
		var maxDiff float64
		for i := range ref1 {
			if d := math.Abs(float64(ref1[i] - got2[i])); d > maxDiff {
				maxDiff = d
			}
		}
		t.Logf("[2-Tier Stage1+Stage2 Equiv V5Rot K4V2    ] maxDiff=%.7f (cap1=%d/%d)", maxDiff, cap1, totalT/4)
		if maxDiff > 1e-5 {
			t.Fatalf("2-Tier Stage1+Stage2 mismatch vs Stage1-only: maxDiff=%.7f", maxDiff)
		}
	}

	dI8K := mkDev(4608 * 2048)
	dI8V := mkDev(4608 * 2048)
	dI8KSc := mkDev(4608 * 32)
	dI8VSc := mkDev(4608 * 32)
	defer func() {
		for _, b := range []*vk.Buffer{dI8K, dI8V, dI8KSc, dI8VSc} {
			ctx.DestroyBuffer(b)
		}
	}()
	clear(descS)
	descS[0], descS[1], descS[2], descS[3] = dI8K.BDA, dI8V.BDA, dI8KSc.BDA, dI8VSc.BDA
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pStgI8R, unsafe.Pointer(&pcStgBench), uint32(unsafe.Sizeof(pcStgBench)), 1024, 1, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tSI0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	stgI8MS := float64(time.Since(tSI0).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 SealStageI8Rot 1024 pages (4K tok)] %.3f ms (18K=4608p x 12L = %.1f ms!)", stgI8MS, stgI8MS*4.5*12.0)

	pcV5RBench := QSAAttentionBatchPushConst{
		QFullAddr: dQ.BDA, KCacheAddr: dI8K.BDA, VCacheAddr: dI8V.BDA, KScaleAddr: dI8KSc.BDA, VScaleAddr: dI8VSc.BDA,
		SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, OutAddr: dOut.BDA, OutScaleAddr: dOutSc.BDA,
		SelStride: 2064, Pad: 2, KVFlags: 1,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
	for it := 0; it < 4; it++ {
		ctx.CmdBindDispatch(cb, pAttnV5Rot, unsafe.Pointer(&pcV5RBench), uint32(unsafe.Sizeof(pcV5RBench)), 2, aT, 1)
		ctx.CmdBarrierCompute(cb)
	}
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	tVR0 := time.Now()
	_ = ctx.SubmitAndWait(0, cb)
	v5RotMS := float64(time.Since(tVR0).Microseconds()) / 4000.0
	t.Logf("[Bench GDDR6 QSAPrefAttnV5Rot 1024x2048] %.2f ms (18K x 12L proj: %.0f ms -> %.1fx vs Ref!)",
		v5RotMS, v5RotMS*18.0*12.0, refAttnMS/v5RotMS)

	// 6. Verify & Bench SealKV 12:1 GQA Split-KV Decode (T=1 & T=4, 2048 sealed KV tokens)!
	spvDecS1_44 := QSAAttentionSealKVGQASplitKVStage1Shader(4, 4)
	spvDecS1_42 := QSAAttentionSealKVGQASplitKVStage1Shader(4, 2)
	spvDecS1_22 := QSAAttentionSealKVGQASplitKVStage1Shader(2, 2)
	spvDecS2 := QSAAttentionSealKVSplitKVReduceShader()
	for name, words := range map[string][]uint32{
		"SealDecSplitS1_44": spvDecS1_44,
		"SealDecSplitS1_42": spvDecS1_42,
		"SealDecSplitS1_22": spvDecS1_22,
		"SealDecSplitS2":    spvDecS2,
	} {
		if _, err := exec.LookPath("spirv-val"); err == nil {
			f, _ := os.CreateTemp("", name+"-*.spv")
			raw := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(raw[i*4:], w)
			}
			_, _ = f.Write(raw)
			_ = f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			_ = os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}
	pDecS1_44 := mkPipe("SealDecSplitS1_44", spvDecS1_44, uint32(unsafe.Sizeof(SealKVSplitS1PushConst{})))
	defer ctx.DestroyComputePipeline(pDecS1_44)
	pDecS1_42 := mkPipe("SealDecSplitS1_42", spvDecS1_42, uint32(unsafe.Sizeof(SealKVSplitS1PushConst{})))
	defer ctx.DestroyComputePipeline(pDecS1_42)
	pDecS1_22 := mkPipe("SealDecSplitS1_22", spvDecS1_22, uint32(unsafe.Sizeof(SealKVSplitS1PushConst{})))
	defer ctx.DestroyComputePipeline(pDecS1_22)
	pDecS2 := mkPipe("SealDecSplitS2", spvDecS2, uint32(unsafe.Sizeof(QSAAttentionSplitReducePushConst{})))
	defer ctx.DestroyComputePipeline(pDecS2)

	// 3-Region Accuracy check (Sink + Sealed + Win) for T=4 tokens across all 3 modes (with Live SealedEndPtr!)
	const decTestT = 4
	partBuf := mkHost(decTestT * 24 * 32 * QSAAttentionSplitPartStrideF32 * 4)
	liveSE := mkHost(64)
	outDecSplit := mkHost(decTestT * 6144 * 4)
	outDecRef := mkHost(decTestT * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{partBuf, liveSE, outDecSplit, outDecRef} {
			ctx.DestroyBuffer(b)
		}
	}()
	unsafe.Slice((*uint32)(liveSE.Mapped), 1)[0] = sealedEnd
	checkDecMode := func(name string, pRef, pS1 *vk.ComputePipeline, kc, vc, ks, vs *vk.Buffer) {
		// Use the last 4 tokens of our 224-token 3-region setup (width = 221..224 -> hits Sink+Sealed+Win!)
		qOff := uint64(totalT-decTestT) * 24 * 512 * 4
		selOff := uint64(totalT-decTestT) * 256 * 4
		widOff := uint64(totalT-decTestT) * 4
		pcR := SealKVAttnPushConst{
			QFullAddr: qBuf.BDA + qOff, KCacheAddr: kc.BDA, VCacheAddr: vc.BDA, KScaleAddr: ks.BDA, VScaleAddr: vs.BDA,
			SelAddr: sel.BDA + selOff, WidthsAddr: wid.BDA + widOff, OutAddr: outDecRef.BDA, PageToSlotAddr: p2s.BDA,
			SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
			SelStride: 256, SealedEnd: sealedEnd,
		}
		pcS1 := SealKVSplitS1PushConst{
			QFullAddr: qBufRot.BDA + qOff, KCacheAddr: kc.BDA, VCacheAddr: vc.BDA, KScaleAddr: ks.BDA, VScaleAddr: vs.BDA,
			SelAddr: sel.BDA + selOff, WidthsAddr: wid.BDA + widOff, PartAddr: partBuf.BDA, PageToSlotAddr: p2s.BDA,
			SinkKVAddr: sinkKV.BDA, WinKVAddr: winKV.BDA, MeanAddr: meanBuf.BDA, CodebookAddr: cbBuf.BDA,
			SealedEndPtr: liveSE.BDA, SelStrideAndSplit: PackSealSplitStrideNum(256, 16), SealedEnd: 0,
		}
		pcS2 := QSAAttentionSplitReducePushConst{
			PartAddr: partBuf.BDA, QFullAddr: qBufRot.BDA + qOff, OutAddr: outDecSplit.BDA, NumSplits: 16,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pcR), uint32(unsafe.Sizeof(pcR)), 24, decTestT, 1)
		ctx.CmdBindDispatch(cb, pS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), 2, decTestT, 16)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pDecS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), 24, decTestT, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		ref := unsafe.Slice((*float32)(outDecRef.Mapped), decTestT*6144)
		got := unsafe.Slice((*float32)(outDecSplit.Mapped), decTestT*6144)
		var dot, nr, ng, diff2, maxD float64
		for i := range ref {
			r, g := float64(ref[i]), float64(got[i])
			dot += r * g
			nr += r * r
			ng += g * g
			d := math.Abs(r - g)
			diff2 += d * d
			if d > maxD {
				maxD = d
			}
		}
		cos := dot / math.Sqrt(nr*ng)
		relL2 := math.Sqrt(diff2 / nr)
		t.Logf("[Decode SplitKV 3-Reg %-4s] cos=%.7f relL2=%.6f maxDiff=%.6f", name, cos, relL2, maxD)
		if cos < 0.99999 || relL2 > 0.002 {
			t.Fatalf("Decode SplitKV %s mismatch: cos=%.7f relL2=%.6f", name, cos, relL2)
		}
	}
	checkDecMode("K4V4", pAttn44Ref, pDecS1_44, kC4V2, vC4V2, kS4V2, vS4V2)
	checkDecMode("K4V2", pAttn42Ref, pDecS1_42, kC4V2, vC2V2, kS4V2, vS2V2)
	checkDecMode("K2V2", pAttn22Ref, pDecS1_22, kC2V2, vC2V2, kS2V2, vS2V2)

	// GDDR6 Microbench Decode K4V2: T=1 (32 splits) & T=4 (16 splits) vs Ref!
	dPart := mkDev(4 * 24 * 32 * QSAAttentionSplitPartStrideF32 * 4)
	defer ctx.DestroyBuffer(dPart)
	for _, bt := range []uint32{1, 4} {
		nSp := uint32(32)
		if bt > 2 {
			nSp = 16
		}
		pcDR := SealKVAttnPushConst{
			QFullAddr: dQ.BDA, KCacheAddr: dKC4.BDA, VCacheAddr: dKC2.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dKS.BDA,
			SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, OutAddr: dOut.BDA, PageToSlotAddr: hP2S.BDA,
			SinkKVAddr: dSink.BDA, WinKVAddr: dWin.BDA, MeanAddr: dMean.BDA, CodebookAddr: cbBuf.BDA,
			SelStride: 2064, SealedEnd: 4096,
		}
		pcDS1 := SealKVSplitS1PushConst{
			QFullAddr: dQ.BDA, KCacheAddr: dKC4.BDA, VCacheAddr: dKC2.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dKS.BDA,
			SelAddr: hSel.BDA, WidthsAddr: hWid.BDA, PartAddr: dPart.BDA, PageToSlotAddr: hP2S.BDA,
			SinkKVAddr: dSink.BDA, WinKVAddr: dWin.BDA, MeanAddr: dMean.BDA, CodebookAddr: cbBuf.BDA,
			SelStrideAndSplit: PackSealSplitStrideNum(2064, nSp), SealedEnd: 4096,
		}
		pcDS2 := QSAAttentionSplitReducePushConst{
			PartAddr: dPart.BDA, QFullAddr: dQ.BDA, OutAddr: dOut.BDA, NumSplits: nSp,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		for it := 0; it < 20; it++ {
			ctx.CmdBindDispatch(cb, pAttn42Ref, unsafe.Pointer(&pcDR), uint32(unsafe.Sizeof(pcDR)), 24, bt, 1)
			ctx.CmdBarrierCompute(cb)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		t0 := time.Now()
		_ = ctx.SubmitAndWait(0, cb)
		refUS := float64(time.Since(t0).Microseconds()) / 20.0

		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		for it := 0; it < 20; it++ {
			ctx.CmdBindDispatch(cb, pDecS1_42, unsafe.Pointer(&pcDS1), uint32(unsafe.Sizeof(pcDS1)), 2, bt, nSp)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pDecS2, unsafe.Pointer(&pcDS2), uint32(unsafe.Sizeof(pcDS2)), 24, bt, 1)
			ctx.CmdBarrierCompute(cb)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		t1 := time.Now()
		_ = ctx.SubmitAndWait(0, cb)
		spUS := float64(time.Since(t1).Microseconds()) / 20.0
		t.Logf("[Bench GDDR6 Decode_4_2 T=%d W=2048] Ref=%.1f us/L (%.2f ms/12L) -> SplitKV=%.1f us/L (%.2f ms/12L) | %.2fx faster!",
			bt, refUS, refUS*12.0/1000.0, spUS, spUS*12.0/1000.0, refUS/spUS)
	}
}
