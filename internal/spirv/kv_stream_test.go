package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func computeYaRNTestFreq(ropeDim int, freqBase float64, origCtx, maxCtx int) ([]float32, float32) {
	half := ropeDim / 2
	invFreq := make([]float32, half)
	factor := float64(maxCtx) / float64(origCtx)
	if factor <= 1.0 {
		for i := 0; i < half; i++ {
			invFreq[i] = float32(math.Pow(freqBase, -2.0*float64(i)/float64(ropeDim)))
		}
		return invFreq, 1.0
	}
	const betaFast, betaSlow = 32.0, 1.0
	findCorr := func(nRot float64) float64 {
		return float64(ropeDim) * math.Log(float64(origCtx)/(nRot*2.0*math.Pi)) / (2.0 * math.Log(freqBase))
	}
	low := math.Max(math.Floor(findCorr(betaFast)), 0.0)
	high := math.Min(math.Ceil(findCorr(betaSlow)), float64(half-1))
	if high <= low {
		high = low + 0.001
	}
	for i := 0; i < half; i++ {
		extrap := math.Pow(freqBase, -2.0*float64(i)/float64(ropeDim))
		interp := extrap / factor
		ramp := (float64(i) - low) / (high - low)
		if ramp < 0 {
			ramp = 0
		} else if ramp > 1 {
			ramp = 1
		}
		gamma := 1.0 - ramp
		invFreq[i] = float32(interp*(1.0-gamma) + extrap*gamma)
	}
	mscale := float32(0.1*math.Log(factor) + 1.0)
	return invFreq, mscale
}

func TestKVStreamingYaRNAndQuantShaders(t *testing.T) {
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

	logStats := func(name string, p *vk.ComputePipeline) {
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds, waves int64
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
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats %-24s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
			if spill > 0 {
				t.Errorf("%s has %d VGPR spills", name, spill)
			}
			if code > 32768 {
				t.Errorf("%s CodeB=%d exceeds 32KB L0-I$", name, code)
			}
		}
	}

	mkPipe := func(name string, spv []uint32, pcBytes uint32) *vk.ComputePipeline {
		validateSPIRVIfToolAvailable(t, name, spv)
		p, err := ctx.CreateComputePipeline(spv, pcBytes, 32)
		if err != nil {
			t.Fatalf("compile %s: %v", name, err)
		}
		logStats(name, p)
		return p
	}

	pScatter := mkPipe("KVPageScatter", KVPageScatterShader(), uint32(unsafe.Sizeof(KVPageTransferPushConst{})))
	defer ctx.DestroyComputePipeline(pScatter)
	pGather := mkPipe("KVPageGather", KVPageGatherShader(), uint32(unsafe.Sizeof(KVPageTransferPushConst{})))
	defer ctx.DestroyComputePipeline(pGather)
	pCompactEv := mkPipe("KVCompactEvictedPages", KVCompactEvictedPagesShader(), uint32(unsafe.Sizeof(KVCompactEvictedPushConst{})))
	defer ctx.DestroyComputePipeline(pCompactEv)
	pNormQuant := mkPipe("QSANormRoPEKVQuant", QSANormRoPEKVQuantShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pNormQuant)
	pAttnQuant := mkPipe("QSAAttentionQuant", QSAAttentionQuantShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pAttnQuant)
	pNormInt8 := mkPipe("PrefillQSANormRoPEKV", PrefillQSANormRoPEKVShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pNormInt8)
	pNormBatch := mkPipe("QSANormRoPEKVBatch", QSANormRoPEKVBatchShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pNormBatch)
	pAttnV2 := mkPipe("QSAAttentionBatchV2", QSAAttentionBatchV2Shader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pAttnV2)
	pAttnV5 := mkPipe("QSAPrefillAttnV5", QSAPrefillAttnV5Shader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})))
	defer ctx.DestroyComputePipeline(pAttnV5)
	pTopKV2 := mkPipe("QSATopKSelectV2", QSATopKSelectV2Shader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})))
	defer ctx.DestroyComputePipeline(pTopKV2)

	mkHost := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	rng := rand.New(rand.NewSource(202614))

	// 1. Test KVPageScatter + KVPageGather bit-exact roundtrip across permuted VRAM slots!
	t.Run("ScatterGatherRoundtrip", func(t *testing.T) {
		const nPages, nResPages = 17, 32
		stK := mkHost(nPages * 2048)
		stV := mkHost(nPages * 2048)
		stKS := mkHost(nPages * 32)
		stVS := mkHost(nPages * 32)
		gtK := mkHost(nPages * 2048)
		gtV := mkHost(nPages * 2048)
		gtKS := mkHost(nPages * 32)
		gtVS := mkHost(nPages * 32)
		caK := mkHost(nResPages * 2048)
		caV := mkHost(nResPages * 2048)
		caKS := mkHost(nResPages * 32)
		caVS := mkHost(nResPages * 32)
		slotMap := mkHost(nPages * 4)
		defer func() {
			for _, b := range []*vk.Buffer{stK, stV, stKS, stVS, gtK, gtV, gtKS, gtVS, caK, caV, caKS, caVS, slotMap} {
				ctx.DestroyBuffer(b)
			}
		}()

		sK := unsafe.Slice((*uint32)(stK.Mapped), nPages*512)
		sV := unsafe.Slice((*uint32)(stV.Mapped), nPages*512)
		sKS := unsafe.Slice((*uint32)(stKS.Mapped), nPages*8)
		sVS := unsafe.Slice((*uint32)(stVS.Mapped), nPages*8)
		for i := range sK {
			sK[i] = rng.Uint32()
			sV[i] = rng.Uint32()
		}
		for i := range sKS {
			sKS[i] = rng.Uint32()
			sVS[i] = rng.Uint32()
		}
		perm := rng.Perm(nResPages)
		sm := unsafe.Slice((*uint32)(slotMap.Mapped), nPages)
		for i := 0; i < nPages; i++ {
			sm[i] = uint32(perm[i])
		}

		pcScat := KVPageTransferPushConst{
			StageKAddr: stK.BDA, StageVAddr: stV.BDA, StageKScAddr: stKS.BDA, StageVScAddr: stVS.BDA,
			CacheKAddr: caK.BDA, CacheVAddr: caV.BDA, CacheKScAddr: caKS.BDA, CacheVScAddr: caVS.BDA,
			SlotMapAddr: slotMap.BDA, Count: nPages,
			KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
		}
		pcGath := pcScat
		pcGath.StageKAddr, pcGath.StageVAddr, pcGath.StageKScAddr, pcGath.StageVScAddr = gtK.BDA, gtV.BDA, gtKS.BDA, gtVS.BDA

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pScatter, unsafe.Pointer(&pcScat), uint32(unsafe.Sizeof(pcScat)), nPages, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), nPages, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		gK := unsafe.Slice((*uint32)(gtK.Mapped), nPages*512)
		gV := unsafe.Slice((*uint32)(gtV.Mapped), nPages*512)
		gKS := unsafe.Slice((*uint32)(gtKS.Mapped), nPages*8)
		gVS := unsafe.Slice((*uint32)(gtVS.Mapped), nPages*8)
		for i := range sK {
			if gK[i] != sK[i] || gV[i] != sV[i] {
				t.Fatalf("scatter/gather data mismatch at %d", i)
			}
		}
		for i := range sKS {
			if gKS[i] != sKS[i] || gVS[i] != sVS[i] {
				t.Fatalf("scatter/gather scale mismatch at %d", i)
			}
		}
	})

	// 2. Test Paged INT8 + YaRN (factor=4) + PageToSlot indirection vs K8V4 & Q4_0 Hadamard Attention!
	t.Run("PagedYaRN_INT8_vs_K8V4_Q4_0", func(t *testing.T) {
		const T = 36
		const basePos = 300000 // > 262K to exercise 1M YaRN!
		const nLogPages = (basePos+T+3)/4 + 1
		const nResPages = 32

		invFreq, mscale := computeYaRNTestFreq(64, 1e7, 262144, 1048576)
		invBuf := mkHost(32 * 4)
		copy(unsafe.Slice((*float32)(invBuf.Mapped), 32), invFreq)

		qOrig := mkHost(T * 24 * 512 * 4)
		qInt8 := mkHost(T * 24 * 512 * 4)
		qK8V4 := mkHost(T * 24 * 512 * 4)
		qQ4 := mkHost(T * 24 * 512 * 4)
		kIn := mkHost(T * 512 * 4)
		vIn := mkHost(T * 512 * 4)
		qNorm := mkHost(256 * 4)
		kNorm := mkHost(256 * 4)
		p2s := mkHost(uint64(nLogPages) * 4)
		sel := mkHost(T * 64 * 4)
		wid := mkHost(T * 4)

		// INT8 paged cache
		kC8 := mkHost(nResPages * 2048)
		vC8 := mkHost(nResPages * 2048)
		kS8 := mkHost(nResPages * 32)
		vS8 := mkHost(nResPages * 32)
		outInt8V2 := mkHost(T * 6144 * 4)
		outInt8V5 := mkHost(T * 6144 * 4)

		// K8V4 paged cache
		kCK8V4 := mkHost(nResPages * 2048)
		vCK8V4 := mkHost(nResPages * 1024)
		kSK8V4 := mkHost(nResPages * 32)
		vSK8V4 := mkHost(nResPages * 128)
		outK8V4 := mkHost(T * 6144 * 4)

		// Q4_0 paged cache
		kCQ4 := mkHost(nResPages * 1024)
		vCQ4 := mkHost(nResPages * 1024)
		kSQ4 := mkHost(nResPages * 128)
		vSQ4 := mkHost(nResPages * 128)
		outQ4 := mkHost(T * 6144 * 4)

		defer func() {
			for _, b := range []*vk.Buffer{
				invBuf, qOrig, qInt8, qK8V4, qQ4, kIn, vIn, qNorm, kNorm, p2s, sel, wid,
				kC8, vC8, kS8, vS8, outInt8V2, outInt8V5,
				kCK8V4, vCK8V4, kSK8V4, vSK8V4, outK8V4,
				kCQ4, vCQ4, kSQ4, vSQ4, outQ4,
			} {
				ctx.DestroyBuffer(b)
			}
		}()

		fillRand := func(b *vk.Buffer, n int) []float32 {
			s := unsafe.Slice((*float32)(b.Mapped), n)
			for i := range s {
				s[i] = float32(rng.NormFloat64() * 0.5)
			}
			return s
		}
		q0S := fillRand(qOrig, T*24*512)
		copy(unsafe.Slice((*float32)(qInt8.Mapped), T*24*512), q0S)
		copy(unsafe.Slice((*float32)(qK8V4.Mapped), T*24*512), q0S)
		copy(unsafe.Slice((*float32)(qQ4.Mapped), T*24*512), q0S)
		fillRand(kIn, T*512)
		fillRand(vIn, T*512)
		qnS := fillRand(qNorm, 256)
		fillRand(kNorm, 256)

		// Assign non-trivial permuted VRAM pages for logical pages [basePos/4 .. (basePos+T-1)/4]!
		p2sS := unsafe.Slice((*uint32)(p2s.Mapped), nLogPages)
		pStart := basePos / 4
		pEnd := (basePos + T - 1) / 4
		perm := rng.Perm(nResPages)
		for p := pStart; p <= pEnd; p++ {
			p2sS[p] = uint32(perm[p-pStart])
		}
		selS := unsafe.Slice((*uint32)(sel.Mapped), T*64)
		widS := unsafe.Slice((*uint32)(wid.Mapped), T)
		for ti := 0; ti < T; ti++ {
			widS[ti] = uint32(ti + 1)
			for j := 0; j <= ti; j++ {
				selS[ti*64+j] = uint32(basePos + j) // raw logical cell ID!
			}
		}

		pcN8 := QSANormRoPEKVBatchPushConst{
			QFullAddr: qInt8.BDA, KInAddr: kIn.BDA, VInAddr: vIn.BDA, QNormWAddr: qNorm.BDA, KNormWAddr: kNorm.BDA,
			KCacheAddr: kC8.BDA, VCacheAddr: vC8.BDA, KScaleAddr: kS8.BDA, VScaleAddr: vS8.BDA,
			BasePos: basePos, ResidentCells: nResPages * 4,
			PageToSlotAddr: p2s.BDA, RoPEInvFreqAddr: invBuf.BDA, RoPEMScale: mscale, KVFlags: 1, // paged INT8
		}
		pcNK8V4 := pcN8
		pcNK8V4.QFullAddr = qK8V4.BDA
		pcNK8V4.KCacheAddr, pcNK8V4.VCacheAddr, pcNK8V4.KScaleAddr, pcNK8V4.VScaleAddr = kCK8V4.BDA, vCK8V4.BDA, kSK8V4.BDA, vSK8V4.BDA
		pcNK8V4.KVFlags = 1 | (1 << 1) // paged K8V4

		pcNQ4 := pcN8
		pcNQ4.QFullAddr = qQ4.BDA
		pcNQ4.KCacheAddr, pcNQ4.VCacheAddr, pcNQ4.KScaleAddr, pcNQ4.VScaleAddr = kCQ4.BDA, vCQ4.BDA, kSQ4.BDA, vSQ4.BDA
		pcNQ4.KVFlags = 1 | (2 << 1) // paged Q4_0

		pcA8V2 := QSAAttentionBatchPushConst{
			QFullAddr: qInt8.BDA, KCacheAddr: kC8.BDA, VCacheAddr: vC8.BDA, KScaleAddr: kS8.BDA, VScaleAddr: vS8.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outInt8V2.BDA, SelStride: 64,
			PageToSlotAddr: p2s.BDA, KVFlags: 1,
		}
		pcA8V5 := pcA8V2
		pcA8V5.OutAddr = outInt8V5.BDA

		pcAK8V4 := QSAAttentionBatchPushConst{
			QFullAddr: qK8V4.BDA, KCacheAddr: kCK8V4.BDA, VCacheAddr: vCK8V4.BDA, KScaleAddr: kSK8V4.BDA, VScaleAddr: vSK8V4.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outK8V4.BDA, SelStride: 64,
			PageToSlotAddr: p2s.BDA, KVFlags: 1 | (1 << 1),
		}
		pcAQ4 := QSAAttentionBatchPushConst{
			QFullAddr: qQ4.BDA, KCacheAddr: kCQ4.BDA, VCacheAddr: vCQ4.BDA, KScaleAddr: kSQ4.BDA, VScaleAddr: vSQ4.BDA,
			SelAddr: sel.BDA, WidthsAddr: wid.BDA, OutAddr: outQ4.BDA, SelStride: 64,
			PageToSlotAddr: p2s.BDA, KVFlags: 1 | (2 << 1),
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pNormInt8, unsafe.Pointer(&pcN8), uint32(unsafe.Sizeof(pcN8)), 4, T, 1)
		ctx.CmdBindDispatch(cb, pNormQuant, unsafe.Pointer(&pcNK8V4), uint32(unsafe.Sizeof(pcNK8V4)), 4, T, 1)
		ctx.CmdBindDispatch(cb, pNormQuant, unsafe.Pointer(&pcNQ4), uint32(unsafe.Sizeof(pcNQ4)), 4, T, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pAttnV2, unsafe.Pointer(&pcA8V2), uint32(unsafe.Sizeof(pcA8V2)), 24, T, 1)
		ctx.CmdBindDispatch(cb, pAttnV5, unsafe.Pointer(&pcA8V5), uint32(unsafe.Sizeof(pcA8V5)), 2, T, 1)
		ctx.CmdBindDispatch(cb, pAttnQuant, unsafe.Pointer(&pcAK8V4), uint32(unsafe.Sizeof(pcAK8V4)), 24, T, 1)
		ctx.CmdBindDispatch(cb, pAttnQuant, unsafe.Pointer(&pcAQ4), uint32(unsafe.Sizeof(pcAQ4)), 24, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// Verify YaRN RoPE output on Q[t=35, h=0] vs exact CPU YaRN!
		gotQ := unsafe.Slice((*float32)(qInt8.Mapped), T*24*512)
		refQ := make([]float32, 256)
		copy(refQ, q0S[35*24*512:35*24*512+256])
		var sq float64
		for d := 0; d < 256; d++ {
			sq += float64(refQ[d]) * float64(refQ[d])
		}
		invRMS := float32(1.0 / math.Sqrt(sq/256.0+1e-6))
		for d := 0; d < 256; d++ {
			refQ[d] = refQ[d] * qnS[d] * invRMS
		}
		for i := 0; i < 32; i++ {
			th := float64(float32(basePos+35) * invFreq[i])
			c := float32(math.Cos(th)) * mscale
			s := float32(math.Sin(th)) * mscale
			x0, x1 := refQ[i], refQ[i+32]
			refQ[i], refQ[i+32] = x0*c-x1*s, x0*s+x1*c
		}
		maxQDiff := 0.0
		for d := 0; d < 256; d++ {
			if diff := math.Abs(float64(gotQ[35*24*512+d] - refQ[d])); diff > maxQDiff {
				maxQDiff = diff
			}
		}
		if maxQDiff > 1e-4 {
			t.Fatalf("YaRN RoPE mismatch: maxQDiff=%.3e", maxQDiff)
		}

		cosSim := func(a, b []float32) float64 {
			var dot, na, nb float64
			for i := range a {
				dot += float64(a[i]) * float64(b[i])
				na += float64(a[i]) * float64(a[i])
				nb += float64(b[i]) * float64(b[i])
			}
			return dot / (math.Sqrt(na*nb) + 1e-12)
		}
		oRef := unsafe.Slice((*float32)(outInt8V2.Mapped), T*6144)
		oV5 := unsafe.Slice((*float32)(outInt8V5.Mapped), T*6144)
		oK8V4 := unsafe.Slice((*float32)(outK8V4.Mapped), T*6144)
		oQ4 := unsafe.Slice((*float32)(outQ4.Mapped), T*6144)
		cV5 := cosSim(oRef, oV5)
		cK8V4 := cosSim(oRef, oK8V4)
		cQ4 := cosSim(oRef, oQ4)
		t.Logf("Paged+YaRN(300K) maxQDiff=%.2e | V5_vs_V2 cos=%.6f | K8V4 cos=%.6f | Q4_0 cos=%.6f", maxQDiff, cV5, cK8V4, cQ4)
		if cV5 < 0.999 || cK8V4 < 0.990 || cQ4 < 0.975 {
			t.Fatalf("Paged/Quant attention accuracy too low: V5=%.6f K8V4=%.6f Q4=%.6f", cV5, cK8V4, cQ4)
		}
	})

	// 3. Test QSATopKSelectV2 raw logical cell IDs + UsedBitsAddr + ChosenBlocksAddr!
	t.Run("TopKV2RawLogicalAndUsedBits", func(t *testing.T) {
		const sT, sB, basePos, selStride = 8, 640, 2400, 2052
		sG := (sB + 7) / 8
		nBitWords := (sB + 32) / 32
		sc := mkHost(uint64(sT) * uint64(sG*8) * 2)
		gm := mkHost(uint64(sT) * uint64(sG) * 4)
		sel := mkHost(uint64(sT) * selStride * 4)
		wid := mkHost(sT * 4)
		usedBits := mkHost(uint64(nBitWords) * 4)
		chosen := mkHost(sT * 512 * 4)
		defer func() {
			for _, b := range []*vk.Buffer{sc, gm, sel, wid, usedBits, chosen} {
				ctx.DestroyBuffer(b)
			}
		}()

		// Put simple monotonic scores so blocks 0..511 are deterministic? No, put block b score = float32(b+1)
		// packed as FP16 in sc and max in gm!
		scU16 := unsafe.Slice((*uint16)(sc.Mapped), sT*sG*8)
		gmF := unsafe.Slice((*float32)(gm.Mapped), sT*sG)
		f32ToF16 := func(f float32) uint16 {
			// Simple exact conversion for small positive integers 0..2047
			if f == 0 {
				return 0
			}
			bits := math.Float32bits(f)
			exp := int((bits>>23)&0xFF) - 127 + 15
			mant := (bits >> 13) & 0x3FF
			return uint16((exp << 10) | int(mant))
		}
		for ti := 0; ti < sT; ti++ {
			for g := 0; g < sG; g++ {
				var mx float32
				for j := 0; j < 8; j++ {
					b := g*8 + j
					if b < sB {
						v := float32(b + 1)
						scU16[ti*sG*8+b] = f32ToF16(v)
						if v > mx {
							mx = v
						}
					}
				}
				gmF[ti*sG+g] = mx
			}
		}
		ubS := unsafe.Slice((*uint32)(usedBits.Mapped), nBitWords)
		for i := range ubS {
			ubS[i] = 0
		}

		pc := QSAScorerPushConst{
			ScoresAddr: sc.BDA, GroupMaxAddr: gm.BDA, SelAddr: sel.BDA, WidthsAddr: wid.BDA,
			BasePos: basePos, T: sT, NBlocks: sB, ResidentCells: 0, // 0 => raw logical cells!
			SelStride: selStride, TopKBlocks: 512,
			UsedBitsAddr: usedBits.BDA, ChosenBlocksAddr: chosen.BDA,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pTopKV2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), sT, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		selS := unsafe.Slice((*uint32)(sel.Mapped), sT*selStride)
		chS := unsafe.Slice((*uint32)(chosen.Mapped), sT*512)
		widS := unsafe.Slice((*uint32)(wid.Mapped), sT)
		for ti := 0; ti < sT; ti++ {
			nKV := basePos + ti + 1
			nValid := nKV / 4
			rem := nKV % 4
			if int(widS[ti]) != 2048+rem {
				t.Fatalf("tok %d width=%d want %d", ti, widS[ti], 2048+rem)
			}
			for i := 0; i < 512; i++ {
				b := chS[ti*512+i]
				if selS[ti*selStride+i*4] != b*4 {
					t.Fatalf("tok %d raw logical cell mismatch: sel=%d chosen*4=%d", ti, selS[ti*selStride+i*4], b*4)
				}
				if (ubS[b>>5] & (1 << (b & 31))) == 0 {
					t.Fatalf("tok %d chosen block %d missing from UsedBits!", ti, b)
				}
			}
			if rem > 0 {
				if (ubS[nValid>>5] & (1 << (nValid & 31))) == 0 {
					t.Fatalf("tok %d trailing partial block %d missing from UsedBits!", ti, nValid)
				}
			}
		}
		t.Logf("TopKV2 RawLogical + UsedBits + ChosenBlocks PASS!")
	})

	t.Run("CompactEvictedAndSegmentedScatter", func(t *testing.T) {
		const pStart = KVSysSegPages + 128 // spans 2 segments (seg 0 + seg 1)!
		const nWords = (pStart + 31) / 32
		usedBits := mkHost(uint64(nWords) * 4)
		p2s := mkHost(uint64(pStart) * 4)
		outLog := mkHost(uint64(pStart) * 4)
		indBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(indBuf); err != nil {
			t.Fatal(err)
		}
		seg0K := mkHost(uint64(KVSysSegPages) * 2048)
		seg0V := mkHost(uint64(KVSysSegPages) * 2048)
		seg0KSc := mkHost(uint64(KVSysSegPages) * 32)
		seg0VSc := mkHost(uint64(KVSysSegPages) * 32)
		seg1K := mkHost(uint64(128) * 2048)
		seg1V := mkHost(uint64(128) * 2048)
		seg1KSc := mkHost(uint64(128) * 32)
		seg1VSc := mkHost(uint64(128) * 32)
		dirBuf := mkHost(uint64(KVSysMaxSegs*4) * 8)
		dstK := mkHost(uint64(pStart) * 2048)
		dstV := mkHost(uint64(pStart) * 2048)
		dstKSc := mkHost(uint64(pStart) * 32)
		dstVSc := mkHost(uint64(pStart) * 32)
		defer func() {
			for _, b := range []*vk.Buffer{usedBits, p2s, outLog, indBuf, seg0K, seg0V, seg0KSc, seg0VSc, seg1K, seg1V, seg1KSc, seg1VSc, dirBuf, dstK, dstV, dstKSc, dstVSc} {
				ctx.DestroyBuffer(b)
			}
		}()
		dirU64 := unsafe.Slice((*uint64)(dirBuf.Mapped), KVSysMaxSegs*4)
		dirU64[0], dirU64[1], dirU64[2], dirU64[3] = seg0K.BDA, seg0V.BDA, seg0KSc.BDA, seg0VSc.BDA
		dirU64[4], dirU64[5], dirU64[6], dirU64[7] = seg1K.BDA, seg1V.BDA, seg1KSc.BDA, seg1VSc.BDA

		ubS := unsafe.Slice((*uint32)(usedBits.Mapped), nWords)
		p2sS := unsafe.Slice((*uint32)(p2s.Mapped), pStart)
		clear(ubS)
		for i := range p2sS {
			p2sS[i] = 0xFFFFFFFF
		}
		// Mark 5 pages used: 7 (resident -> must skip), 42 (evicted seg 0), 8191 (evicted seg 0 tail), 8192 (evicted seg 1 head), 8250 (evicted seg 1)
		p2sS[7] = 3
		wantEvicted := map[uint32]bool{42: true, 8191: true, 8192: true, 8250: true}
		for _, p := range []uint32{7, 42, 8191, 8192, 8250} {
			ubS[p>>5] |= 1 << (p & 31)
		}
		s0K := unsafe.Slice((*uint32)(seg0K.Mapped), KVSysSegPages*512)
		s1K := unsafe.Slice((*uint32)(seg1K.Mapped), 128*512)
		s0K[42*512+5] = 0xCAFE0042
		s0K[8191*512+5] = 0xCAFE8191
		s1K[0*512+5] = 0xCAFE8192
		s1K[(8250-KVSysSegPages)*512+5] = 0xCAFE8250

		pcCmp := KVCompactEvictedPushConst{
			UsedBitsAddr: usedBits.BDA, PageToSlotAddr: p2s.BDA, OutLogPages: outLog.BDA, IndirectCmd: indBuf.BDA, PStart: pStart,
		}
		pcSc := KVPageTransferPushConst{
			StageKAddr: dirBuf.BDA, CacheKAddr: dstK.BDA, CacheVAddr: dstV.BDA, CacheKScAddr: dstKSc.BDA, CacheVScAddr: dstVSc.BDA,
			SlotMapAddr: outLog.BDA, Count: pStart, KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
			LogPageMapAddr: outLog.BDA, Flags: KVTransferFlagSegmented,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pCompactEv, unsafe.Pointer(&pcCmp), uint32(unsafe.Sizeof(pcCmp)), 1, 1, 1)
		ctx.CmdBarrierComputeIndirect(cb)
		ctx.CmdBindDispatchIndirect(cb, pScatter, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), indBuf, 0, pStart, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		indS := unsafe.Slice((*uint32)(indBuf.Mapped), 3)
		if indS[0] != 4 || indS[1] != 1 || indS[2] != 1 {
			t.Fatalf("indirect cmd=%v want [4 1 1]", indS)
		}
		outS := unsafe.Slice((*uint32)(outLog.Mapped), 4)
		for _, p := range outS {
			if !wantEvicted[p] {
				t.Fatalf("unexpected compacted page %d", p)
			}
		}
		dK := unsafe.Slice((*uint32)(dstK.Mapped), pStart*512)
		if dK[42*512+5] != 0xCAFE0042 || dK[8191*512+5] != 0xCAFE8191 || dK[8192*512+5] != 0xCAFE8192 || dK[8250*512+5] != 0xCAFE8250 {
			t.Fatalf("segmented selective scatter mismatch: %x %x %x %x", dK[42*512+5], dK[8191*512+5], dK[8192*512+5], dK[8250*512+5])
		}
		t.Logf("CompactEvictedPages + Segmented Indirect KVPageScatter PASS! (U=%d across 2 segments)", indS[0])
	})

	t.Run("CompactStageTwoPassAndOverflowAttnV5", func(t *testing.T) {
		// Exercises Issue #36 two-pass compact staging (Pass 1 MaxWGs=2 + Pass 2 disjoint SkipBits + BaseSlotPtr)
		// WITH deliberate StageCapP=4 overflow (< 5 evicted pages: Pass 1 takes slots 0..2, Pass 2 takes slot 3 + 1 overflow!)
		// and verifies QSAPrefillAttnV5 (KVFlagSysCompactStage) matches direct segmented SysRAM GTT (KVFlagSysSegmented) bit-for-bit!
		const pStart = KVSysSegPages + 64 // 2 segments
		const nWords = (pStart + 31) / 32
		const stageCapP = 4
		const nResPages = 8

		ub1 := mkHost(uint64(nWords) * 4)
		ub2 := mkHost(uint64(nWords) * 4)
		p2s := mkHost(uint64(pStart) * 4)
		p2st := mkHost(uint64(pStart) * 4)
		out1 := mkHost(uint64(pStart) * 4)
		out2 := mkHost(uint64(pStart) * 4)
		mkInd := func() *vk.Buffer {
			b, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := ctx.MapBuffer(b); err != nil {
				t.Fatal(err)
			}
			return b
		}
		ind1 := mkInd()
		ind2 := mkInd()
		descBuf := mkHost(128)

		seg0K := mkHost(uint64(KVSysSegPages) * 2048)
		seg0V := mkHost(uint64(KVSysSegPages) * 2048)
		seg0KSc := mkHost(uint64(KVSysSegPages) * 32)
		seg0VSc := mkHost(uint64(KVSysSegPages) * 32)
		seg1K := mkHost(uint64(64) * 2048)
		seg1V := mkHost(uint64(64) * 2048)
		seg1KSc := mkHost(uint64(64) * 32)
		seg1VSc := mkHost(uint64(64) * 32)
		dirBuf := mkHost(uint64(KVSysMaxSegs*4) * 8)

		stK := mkHost(uint64(stageCapP) * 2048)
		stV := mkHost(uint64(stageCapP) * 2048)
		stKSc := mkHost(uint64(stageCapP) * 32)
		stVSc := mkHost(uint64(stageCapP) * 32)

		vramK := mkHost(uint64(nResPages) * 2048)
		vramV := mkHost(uint64(nResPages) * 2048)
		vramKSc := mkHost(uint64(nResPages) * 32)
		vramVSc := mkHost(uint64(nResPages) * 32)

		qBuf := mkHost(24 * 512 * 4)
		selBuf := mkHost(64 * 4)
		widBuf := mkHost(4)
		outCompact := mkHost(6144 * 4)
		outDirect := mkHost(6144 * 4)

		defer func() {
			for _, b := range []*vk.Buffer{
				ub1, ub2, p2s, p2st, out1, out2, ind1, ind2, descBuf,
				seg0K, seg0V, seg0KSc, seg0VSc, seg1K, seg1V, seg1KSc, seg1VSc, dirBuf,
				stK, stV, stKSc, stVSc, vramK, vramV, vramKSc, vramVSc,
				qBuf, selBuf, widBuf, outCompact, outDirect,
			} {
				ctx.DestroyBuffer(b)
			}
		}()

		dirU64 := unsafe.Slice((*uint64)(dirBuf.Mapped), KVSysMaxSegs*4)
		dirU64[0], dirU64[1], dirU64[2], dirU64[3] = seg0K.BDA, seg0V.BDA, seg0KSc.BDA, seg0VSc.BDA
		dirU64[4], dirU64[5], dirU64[6], dirU64[7] = seg1K.BDA, seg1V.BDA, seg1KSc.BDA, seg1VSc.BDA
		descU64 := unsafe.Slice((*uint64)(descBuf.Mapped), 16)
		descU64[0], descU64[1], descU64[2], descU64[3] = stK.BDA, stV.BDA, stKSc.BDA, stVSc.BDA
		descU64[4], descU64[5] = p2st.BDA, dirBuf.BDA
		descU64[6], descU64[7], descU64[8], descU64[9] = stK.BDA, stV.BDA, stKSc.BDA, stVSc.BDA

		ub1S := unsafe.Slice((*uint32)(ub1.Mapped), nWords)
		ub2S := unsafe.Slice((*uint32)(ub2.Mapped), nWords)
		p2sS := unsafe.Slice((*uint32)(p2s.Mapped), pStart)
		p2stS := unsafe.Slice((*uint32)(p2st.Mapped), pStart)
		clear(ub1S)
		clear(ub2S)
		for i := range p2sS {
			p2sS[i] = 0xFFFFFFFF
			p2stS[i] = 0xFFFFFFFF
		}

		// 1 VRAM-resident page (p=5 -> slot 2), 3 evicted pages in Pass 1 (10, 8191, 8192),
		// and Pass 2 references overlapping (8191) + 2 brand-new evicted pages (20, 8210) that overflow stageCapP=3!
		p2sS[5] = 2
		for _, p := range []uint32{5, 10, 8191, 8192} {
			ub1S[p>>5] |= 1 << (p & 31)
		}
		for _, p := range []uint32{5, 20, 8191, 8210} {
			ub2S[p>>5] |= 1 << (p & 31)
		}

		// Populate deterministic INT8 KV + scales for all 6 active logical pages (5 in VRAM; 10,20,8191,8192,8210 in SysRAM)
		fillKVPage := func(kBuf, vBuf, kScBuf, vScBuf *vk.Buffer, pageIdx int, seed int64) {
			r := rand.New(rand.NewSource(seed))
			kb := unsafe.Slice((*int8)(kBuf.Mapped), (pageIdx+1)*2048)[pageIdx*2048 : (pageIdx+1)*2048]
			vb := unsafe.Slice((*int8)(vBuf.Mapped), (pageIdx+1)*2048)[pageIdx*2048 : (pageIdx+1)*2048]
			ks := unsafe.Slice((*float32)(kScBuf.Mapped), (pageIdx+1)*8)[pageIdx*8 : (pageIdx+1)*8]
			vs := unsafe.Slice((*float32)(vScBuf.Mapped), (pageIdx+1)*8)[pageIdx*8 : (pageIdx+1)*8]
			for i := range kb {
				kb[i] = int8(r.Intn(200) - 100)
				vb[i] = int8(r.Intn(200) - 100)
			}
			for i := range ks {
				ks[i] = 0.01 + float32(r.Float64())*0.02
				vs[i] = 0.01 + float32(r.Float64())*0.02
			}
		}
		fillKVPage(vramK, vramV, vramKSc, vramVSc, 2, 105)
		fillKVPage(seg0K, seg0V, seg0KSc, seg0VSc, 10, 110)
		fillKVPage(seg0K, seg0V, seg0KSc, seg0VSc, 20, 120)
		fillKVPage(seg0K, seg0V, seg0KSc, seg0VSc, 8191, 8191)
		fillKVPage(seg1K, seg1V, seg1KSc, seg1VSc, 0, 8192)
		fillKVPage(seg1K, seg1V, seg1KSc, seg1VSc, 8210-KVSysSegPages, 8210)

		qS := unsafe.Slice((*float32)(qBuf.Mapped), 24*512)
		for i := range qS {
			qS[i] = float32(rng.NormFloat64() * 0.5)
		}
		selS := unsafe.Slice((*uint32)(selBuf.Mapped), 64)
		allPages := []uint32{5, 10, 20, 8191, 8192, 8210}
		for i, p := range allPages {
			for c := uint32(0); c < 4; c++ {
				selS[i*4+int(c)] = p*4 + c
			}
		}
		unsafe.Slice((*uint32)(widBuf.Mapped), 1)[0] = uint32(len(allPages) * 4)

		// Pass 1: Compact (MaxWGs=2, StageCapP=4) -> Persistent-Grid Indirect Scatter with LinearSlot into stage1 [0..2]
		pcCmp1 := KVCompactEvictedPushConst{
			UsedBitsAddr: ub1.BDA, PageToSlotAddr: p2s.BDA, OutLogPages: out1.BDA, IndirectCmd: ind1.BDA,
			PStart: pStart, MaxWGs: 2, PageToStageAddr: p2st.BDA, StageCapP: stageCapP,
		}
		pcSc1 := KVPageTransferPushConst{
			StageKAddr: dirBuf.BDA, StageVAddr: ind1.BDA,
			CacheKAddr: stK.BDA, CacheVAddr: stV.BDA, CacheKScAddr: stKSc.BDA, CacheVScAddr: stVSc.BDA,
			SlotMapAddr: p2st.BDA, Count: pStart, KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
			LogPageMapAddr: out1.BDA, Flags: KVTransferFlagSegmented | KVTransferFlagIndirectCount | KVTransferFlagLinearSlot,
		}
		// Pass 2: Compact disjoint tail (ub2 \ ub1) with Stage-2 MSB tag (0x80000000) -> 1 staged (slot 3 | MSB), 1 overflow!
		pcCmp2 := KVCompactEvictedPushConst{
			UsedBitsAddr: ub2.BDA, PageToSlotAddr: p2s.BDA, OutLogPages: out2.BDA, IndirectCmd: ind2.BDA,
			PStart: pStart, SkipBitsAddr: ub1.BDA, PageToStageAddr: p2st.BDA, BaseSlotPtr: ind1.BDA, StageCapP: stageCapP,
		}
		pcSc2 := KVPageTransferPushConst{
			StageKAddr: dirBuf.BDA,
			CacheKAddr: stK.BDA, CacheVAddr: stV.BDA, CacheKScAddr: stKSc.BDA, CacheVScAddr: stVSc.BDA,
			SlotMapAddr: p2st.BDA, Count: pStart, KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
			LogPageMapAddr: out2.BDA, Flags: KVTransferFlagSegmented | KVTransferFlagStageSlotByLogPage,
		}
		pcAttnCompact := QSAAttentionBatchPushConst{
			QFullAddr: qBuf.BDA, KCacheAddr: vramK.BDA, VCacheAddr: vramV.BDA, KScaleAddr: vramKSc.BDA, VScaleAddr: vramVSc.BDA,
			SelAddr: selBuf.BDA, WidthsAddr: widBuf.BDA, OutAddr: outCompact.BDA, SelStride: 64,
			PageToSlotAddr: p2s.BDA, SysKCacheAddr: descBuf.BDA, KVFlags: 1 | KVFlagSysCompactStage,
		}
		pcAttnDirect := QSAAttentionBatchPushConst{
			QFullAddr: qBuf.BDA, KCacheAddr: vramK.BDA, VCacheAddr: vramV.BDA, KScaleAddr: vramKSc.BDA, VScaleAddr: vramVSc.BDA,
			SelAddr: selBuf.BDA, WidthsAddr: widBuf.BDA, OutAddr: outDirect.BDA, SelStride: 64,
			PageToSlotAddr: p2s.BDA, SysKCacheAddr: dirBuf.BDA, KVFlags: 1 | KVFlagSysSegmented,
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pCompactEv, unsafe.Pointer(&pcCmp1), uint32(unsafe.Sizeof(pcCmp1)), 1, 1, 1)
		ctx.CmdBarrierComputeIndirect(cb)
		ctx.CmdBindDispatchIndirect(cb, pScatter, unsafe.Pointer(&pcSc1), uint32(unsafe.Sizeof(pcSc1)), ind1, 0, pStart, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pCompactEv, unsafe.Pointer(&pcCmp2), uint32(unsafe.Sizeof(pcCmp2)), 1, 1, 1)
		ctx.CmdBarrierComputeIndirect(cb)
		ctx.CmdBindDispatchIndirect(cb, pScatter, unsafe.Pointer(&pcSc2), uint32(unsafe.Sizeof(pcSc2)), ind2, 0, pStart, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pAttnV5, unsafe.Pointer(&pcAttnCompact), uint32(unsafe.Sizeof(pcAttnCompact)), 2, 1, 1)
		ctx.CmdBindDispatch(cb, pAttnV5, unsafe.Pointer(&pcAttnDirect), uint32(unsafe.Sizeof(pcAttnDirect)), 2, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		i1 := unsafe.Slice((*uint32)(ind1.Mapped), 4)
		i2 := unsafe.Slice((*uint32)(ind2.Mapped), 4)
		if i1[0] != 2 || i1[3] != 3 {
			t.Fatalf("Pass 1 indirect=%v want groupCountX=2 totalU=3", i1)
		}
		// Pass 2 has 2 disjoint pages (20, 8210), but only stageCapP - U1 = 4 - 3 = 1 slot remains -> 1 staged, 1 overflow!
		if i2[0] != 1 || i2[3] != 1 {
			t.Fatalf("Pass 2 disjoint indirect=%v want groupCountX=1 totalU=1 (1 remaining slot, 1 overflow)", i2)
		}
		for _, p := range []uint32{10, 8191, 8192} {
			if p2stS[p] >= 3 {
				t.Fatalf("Pass-1 page %d stageSlot=%d want < 3", p, p2stS[p])
			}
		}
		stagedP2, overflowP2 := 0, 0
		for _, p := range []uint32{20, 8210} {
			if p2stS[p] == 3 {
				stagedP2++
			} else if p2stS[p] == 0xFFFFFFFF {
				overflowP2++
			} else {
				t.Fatalf("Pass-2 page %d unexpected stageSlot=0x%08x", p, p2stS[p])
			}
		}
		if stagedP2 != 1 || overflowP2 != 1 {
			t.Fatalf("Pass-2 staged=%d overflow=%d want 1, 1", stagedP2, overflowP2)
		}
		oC := unsafe.Slice((*float32)(outCompact.Mapped), 6144)
		oD := unsafe.Slice((*float32)(outDirect.Mapped), 6144)
		maxDiff := 0.0
		for i := range oC {
			if d := math.Abs(float64(oC[i] - oD[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 0 {
			t.Fatalf("CompactStage+Overflow AttnV5 vs Direct Segmented mismatch: maxDiff=%.3e", maxDiff)
		}
		t.Logf("CompactStage TwoPass + MaxWGs + StageCapP Overflow + AttnV5 PASS! (maxDiff=%.1e, U1=%d U2=%d)", maxDiff, i1[3], i2[3])

		// Also verify MinRefs=8 + Multi-WG (NumWGs=4) compaction + Custom-Stride Gather (2 WGs for 4 pages):
		refBuf := mkHost(uint64(pStart) * 4)
		defer ctx.DestroyBuffer(refBuf)
		refS := unsafe.Slice((*uint32)(refBuf.Mapped), pStart)
		// Mark pages 10 and 8192 as hot (>= 8 refs), pages 8191, 20, 8210 as cold (< 8 refs)
		refS[10] = 8
		refS[8191] = 3
		refS[8192] = 12
		refS[20] = 1
		refS[8210] = 7
		ubAll := mkHost(uint64((pStart+31)/32) * 4)
		defer ctx.DestroyBuffer(ubAll)
		ubAllS := unsafe.Slice((*uint32)(ubAll.Mapped), (pStart+31)/32)
		for _, p := range []uint32{10, 8191, 8192, 20, 8210} {
			ubAllS[p/32] |= 1 << (p % 32)
		}
		indM := mkHost(64)
		defer ctx.DestroyBuffer(indM)
		outM := mkHost(uint64(pStart) * 4)
		defer ctx.DestroyBuffer(outM)
		outHot := mkHost(2 * 24 * 128 * 4)
		defer ctx.DestroyBuffer(outHot)
		for i := range p2stS {
			p2stS[i] = 0xDEADBEEF
		}
		pcCmpM := KVCompactEvictedPushConst{
			UsedBitsAddr: ubAll.BDA, PageToSlotAddr: p2s.BDA, OutLogPages: outM.BDA, IndirectCmd: indM.BDA,
			PStart: pStart, PageToStageAddr: p2st.BDA, StageCapP: stageCapP,
			MinRefs: 8, RefCntAddr: refBuf.BDA, NumWGs: 4,
		}
		pcScM := KVPageTransferPushConst{
			StageKAddr: dirBuf.BDA,
			CacheKAddr: stK.BDA, CacheVAddr: stV.BDA, CacheKScAddr: stKSc.BDA, CacheVScAddr: stVSc.BDA,
			SlotMapAddr: outM.BDA, Count: pStart, KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
			LogPageMapAddr: outM.BDA, Flags: KVTransferFlagSegmented | KVTransferFlagLinearSlot,
		}
		pcAttnHot := pcAttnCompact
		pcAttnHot.OutAddr = outHot.BDA

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pCompactEv, unsafe.Pointer(&pcCmpM), uint32(unsafe.Sizeof(pcCmpM)), 4, 1, 1)
		ctx.CmdBarrierComputeIndirect(cb)
		ctx.CmdBindDispatchIndirect(cb, pScatter, unsafe.Pointer(&pcScM), uint32(unsafe.Sizeof(pcScM)), indM, 0, pStart, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pAttnV5, unsafe.Pointer(&pcAttnHot), uint32(unsafe.Sizeof(pcAttnHot)), 2, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		iM := unsafe.Slice((*uint32)(indM.Mapped), 6)
		if iM[0] != 2 || iM[3] != 2 || iM[4] != 0 || iM[5] != 0 {
			t.Fatalf("MultiWG MinRefs=8 indirect=%v want [2 1 1 2 0 0]", iM)
		}
		if p2stS[10] >= 2 || p2stS[8192] >= 2 {
			t.Fatalf("hot pages not staged: p10=%d p8192=%d", p2stS[10], p2stS[8192])
		}
		for _, cp := range []uint32{8191, 20, 8210} {
			if p2stS[cp] != 0xFFFFFFFF {
				t.Fatalf("cold page %d stageSlot=0x%08x want 0xFFFFFFFF", cp, p2stS[cp])
			}
		}
		oH := unsafe.Slice((*float32)(outHot.Mapped), 6144)
		maxHDiff := 0.0
		for i := range oH {
			if d := math.Abs(float64(oH[i] - oD[i])); d > maxHDiff {
				maxHDiff = d
			}
		}
		if maxHDiff > 0 {
			t.Fatalf("HotPage MinRefs=8 + MultiWG AttnV5 vs Direct mismatch: maxDiff=%.3e", maxHDiff)
		}

		// Verify custom-stride (2 WGs for 4 pages) persistent KVPageGather bit-for-bit!
		gathSlotMap := mkHost(16)
		defer ctx.DestroyBuffer(gathSlotMap)
		gsS := unsafe.Slice((*uint32)(gathSlotMap.Mapped), 4)
		gsS[0], gsS[1], gsS[2], gsS[3] = 0, 1, 2, 3
		gathDstK := mkHost(4 * 2048)
		defer ctx.DestroyBuffer(gathDstK)
		gathDstV := mkHost(4 * 2048)
		defer ctx.DestroyBuffer(gathDstV)
		gathDstKSc := mkHost(4 * 32)
		defer ctx.DestroyBuffer(gathDstKSc)
		gathDstVSc := mkHost(4 * 32)
		defer ctx.DestroyBuffer(gathDstVSc)
		pcGathStr := KVPageTransferPushConst{
			StageKAddr: gathDstK.BDA, StageVAddr: gathDstV.BDA, StageKScAddr: gathDstKSc.BDA, StageVScAddr: gathDstVSc.BDA,
			CacheKAddr: vramK.BDA, CacheVAddr: vramV.BDA, CacheKScAddr: vramKSc.BDA, CacheVScAddr: vramVSc.BDA,
			SlotMapAddr: gathSlotMap.BDA, Count: 4, KU32PerPage: 512, VU32PerPage: 512, KScU32PerPage: 8, VScU32PerPage: 8,
			Flags: 2 << 16,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pGather, unsafe.Pointer(&pcGathStr), uint32(unsafe.Sizeof(pcGathStr)), 2, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		srcK := unsafe.Slice((*uint32)(vramK.Mapped), 4*512)
		dstK := unsafe.Slice((*uint32)(gathDstK.Mapped), 4*512)
		for i := range srcK {
			if srcK[i] != dstK[i] {
				t.Fatalf("CustomStride KVPageGather mismatch at K[%d]: got=0x%08x want=0x%08x", i, dstK[i], srcK[i])
			}
		}
		t.Logf("HotPage MinRefs=8 + MultiWG(4) + CustomStride(2) KVPageGather + AttnV5 0-ULP PASS! (maxDiff=%.1e)", maxHDiff)
	})
}
