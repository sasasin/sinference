package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillQSAv2R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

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
			t.Logf("RADV Stats %-22s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
		}
	}

	poolKSPV := QSAIdxPoolKShader()
	validateSPIRVIfToolAvailable(t, "QSAIdxPoolK", poolKSPV)
	pPoolK, err := ctx.CreateComputePipeline(poolKSPV, uint32(unsafe.Sizeof(QSAIdxPoolPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAIdxPoolK: %v", err)
	}
	defer ctx.DestroyComputePipeline(pPoolK)
	logStats("QSAIdxPoolK", pPoolK)

	normQSPV := QSAIdxNormQShader()
	validateSPIRVIfToolAvailable(t, "QSAIdxNormQ", normQSPV)
	pNormQ, err := ctx.CreateComputePipeline(normQSPV, uint32(unsafe.Sizeof(QSAIdxPoolPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAIdxNormQ: %v", err)
	}
	defer ctx.DestroyComputePipeline(pNormQ)
	logStats("QSAIdxNormQ", pNormQ)

	scV1, _ := ctx.CreateComputePipeline(QSABlockScorerShader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	defer ctx.DestroyComputePipeline(scV1)
	scV2SPV := QSABlockScorerCoopShader()
	validateSPIRVIfToolAvailable(t, "QSABlockScorerCoop", scV2SPV)
	pScV2, err := ctx.CreateComputePipeline(scV2SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSABlockScorerCoop: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScV2)
	logStats("QSABlockScorerCoop", pScV2)

	attV1, _ := ctx.CreateComputePipeline(QSAPrefillAttnCoopShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(attV1)
	attV2SPV := QSAPrefillAttnV2Shader()
	validateSPIRVIfToolAvailable(t, "QSAPrefillAttnV2", attV2SPV)
	pAttV2, err := ctx.CreateComputePipeline(attV2SPV, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttV2)
	logStats("QSAPrefillAttnV2", pAttV2)

	attV3SPV := QSAPrefillAttnV3Shader()
	validateSPIRVIfToolAvailable(t, "QSAPrefillAttnV3", attV3SPV)
	pAttV3, err := ctx.CreateComputePipeline(attV3SPV, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV3: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttV3)
	logStats("QSAPrefillAttnV3", pAttV3)

	attV4SPV := QSAPrefillAttnV4Shader()
	validateSPIRVIfToolAvailable(t, "QSAPrefillAttnV4", attV4SPV)
	pAttV4, err := ctx.CreateComputePipeline(attV4SPV, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV4: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttV4)
	logStats("QSAPrefillAttnV4", pAttV4)

	attV5SPV := QSAPrefillAttnV5Shader()
	validateSPIRVIfToolAvailable(t, "QSAPrefillAttnV5", attV5SPV)
	pAttV5, err := ctx.CreateComputePipeline(attV5SPV, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV5: %v", err)
	}
	defer ctx.DestroyComputePipeline(pAttV5)
	logStats("QSAPrefillAttnV5", pAttV5)

	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	// 1. Verify QSAIdxPoolK + QSAIdxNormQ vs exact CPU math!
	rng := rand.New(rand.NewSource(77))
	const iT = 32
	const iB = iT / 4
	rawK := mkHost(iT * 128 * 4)
	poolK := mkHost(iB * 128 * 4)
	rawQ := mkHost(iT * 4 * 128 * 4)
	normW := mkHost(128 * 4)
	defer func() { ctx.DestroyBuffer(rawK); ctx.DestroyBuffer(poolK); ctx.DestroyBuffer(rawQ); ctx.DestroyBuffer(normW) }()
	rkS := unsafe.Slice((*float32)(rawK.Mapped), iT*128)
	rqS := unsafe.Slice((*float32)(rawQ.Mapped), iT*4*128)
	nwS := unsafe.Slice((*float32)(normW.Mapped), 128)
	for i := range rkS {
		rkS[i] = float32(rng.NormFloat64())
	}
	for i := range rqS {
		rqS[i] = float32(rng.NormFloat64())
	}
	for i := range nwS {
		nwS[i] = float32(0.8 + rng.Float64()*0.4)
	}
	refQ := append([]float32(nil), rqS...)
	neg2LnFB := float32(-2.0 * math.Log(1e7) / 64.0)
	pcPK := QSAIdxPoolPushConst{SrcAddr: rawK.BDA, DstAddr: poolK.BDA, NormWAddr: normW.BDA, BasePos: 12, FirstBlock: 0, Count: iB, Eps: 1e-6, NegTwoLnFB: neg2LnFB}
	pcNQ := QSAIdxPoolPushConst{SrcAddr: rawQ.BDA, NormWAddr: normW.BDA, BasePos: 12, Count: iT, Eps: 1e-6, NegTwoLnFB: neg2LnFB}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pPoolK, unsafe.Pointer(&pcPK), uint32(unsafe.Sizeof(pcPK)), iB, 1, 1)
	ctx.CmdBindDispatch(cb, pNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, iT, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	gotPK := unsafe.Slice((*float32)(poolK.Mapped), iB*128)
	maxDiffK, maxDiffQ := 0.0, 0.0
	for b := 0; b < iB; b++ {
		var m [128]float32
		var sq float64
		for d := 0; d < 128; d++ {
			m[d] = 0.25 * (rkS[(b*4)*128+d] + rkS[(b*4+1)*128+d] + rkS[(b*4+2)*128+d] + rkS[(b*4+3)*128+d])
			sq += float64(m[d]) * float64(m[d])
		}
		inv := float32(1.0 / math.Sqrt(sq/128.0+1e-6))
		for d := 0; d < 128; d++ {
			m[d] = m[d] * inv * nwS[d]
		}
		pos := float64(12 + b*4)
		for i := 0; i < 32; i++ {
			th := pos * math.Pow(1e7, -2.0*float64(i)/64.0)
			c, s := float32(math.Cos(th)), float32(math.Sin(th))
			x0, x1 := m[i], m[i+32]
			m[i], m[i+32] = x0*c-x1*s, x0*s+x1*c
		}
		for d := 0; d < 128; d++ {
			if diff := math.Abs(float64(gotPK[b*128+d] - m[d])); diff > maxDiffK {
				maxDiffK = diff
			}
		}
	}
	for ti := 0; ti < iT; ti++ {
		for h := 0; h < 4; h++ {
			var v [128]float32
			var sq float64
			for d := 0; d < 128; d++ {
				v[d] = refQ[(ti*4+h)*128+d]
				sq += float64(v[d]) * float64(v[d])
			}
			inv := float32(1.0 / math.Sqrt(sq/128.0+1e-6))
			for d := 0; d < 128; d++ {
				v[d] = v[d] * inv * nwS[d]
			}
			pos := float64(12 + ti)
			for i := 0; i < 32; i++ {
				th := pos * math.Pow(1e7, -2.0*float64(i)/64.0)
				c, s := float32(math.Cos(th)), float32(math.Sin(th))
				x0, x1 := v[i], v[i+32]
				v[i], v[i+32] = x0*c-x1*s, x0*s+x1*c
			}
			for d := 0; d < 128; d++ {
				if diff := math.Abs(float64(rqS[(ti*4+h)*128+d] - v[d])); diff > maxDiffQ {
					maxDiffQ = diff
				}
			}
		}
	}
	t.Logf("QSAIdxPoolK maxDiff=%.2e | QSAIdxNormQ maxDiff=%.2e", maxDiffK, maxDiffQ)
	if maxDiffK > 1e-4 || maxDiffQ > 1e-4 {
		t.Fatalf("Indexer GPU mismatch: maxDiffK=%v maxDiffQ=%v", maxDiffK, maxDiffQ)
	}

	// 2. Verify QSABlockScorerCoop vs v1 scalar QSABlockScorer (T=150, NBlocks=140, BasePos=500)!
	const sT, sB = 150, 140
	sG := (sB + 7) / 8
	sQ := mkHost(sT * 512 * 4)
	sK := mkHost(sB * 128 * 4)
	sc1 := mkHost(sT * sB * 4)
	gm1 := mkHost(sT * sG * 4)
	sc2 := mkHost(sT * sB * 4)
	gm2 := mkHost(sT * sG * 4)
	defer func() {
		for _, b := range []*vk.Buffer{sQ, sK, sc1, gm1, sc2, gm2} {
			ctx.DestroyBuffer(b)
		}
	}()
	sqF := unsafe.Slice((*float32)(sQ.Mapped), sT*512)
	skF := unsafe.Slice((*float32)(sK.Mapped), sB*128)
	for i := range sqF {
		sqF[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i := range skF {
		skF[i] = float32(rng.NormFloat64() * 0.5)
	}
	pc1 := QSAScorerPushConst{IdxQAddr: sQ.BDA, PooledKAddr: sK.BDA, ScoresAddr: sc1.BDA, GroupMaxAddr: gm1.BDA, BasePos: 500, T: sT, NBlocks: sB}
	pc2 := QSAScorerPushConst{IdxQAddr: sQ.BDA, PooledKAddr: sK.BDA, ScoresAddr: sc2.BDA, GroupMaxAddr: gm2.BDA, BasePos: 500, T: sT, NBlocks: sB}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, scV1, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), uint32(sG), sT, 1)
	ctx.CmdBindDispatch(cb, pScV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), (sB+63)/64, (sT+63)/64, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	gotS1 := unsafe.Slice((*float32)(sc1.Mapped), sT*sB)
	gotS2 := unsafe.Slice((*float32)(sc2.Mapped), sT*sB)
	gotG1 := unsafe.Slice((*float32)(gm1.Mapped), sT*sG)
	gotG2 := unsafe.Slice((*float32)(gm2.Mapped), sT*sG)
	maxScDiff, maxGmDiff := 0.0, 0.0
	for ti := 0; ti < sT; ti++ {
		nValid := (500 + ti + 1) / 4
		if nValid > sB {
			nValid = sB
		}
		for b := 0; b < nValid; b++ {
			if d := math.Abs(float64(gotS1[ti*sB+b] - gotS2[ti*sB+b])); d > maxScDiff {
				maxScDiff = d
			}
		}
		nValidG := (nValid + 7) / 8
		for g := 0; g < nValidG; g++ {
			if d := math.Abs(float64(gotG1[ti*sG+g] - gotG2[ti*sG+g])); d > maxGmDiff {
				maxGmDiff = d
			}
		}
	}
	t.Logf("QSABlockScorerCoop vs v1: maxScoreDiff=%.4f maxGroupMaxDiff=%.4f", maxScDiff, maxGmDiff)
	if maxScDiff > 0.05 || maxGmDiff > 0.05 {
		t.Fatalf("QSABlockScorerCoop mismatch: sc=%v gm=%v", maxScDiff, maxGmDiff)
	}

	// 3. Verify QSAPrefillAttnV2 vs v1 (T=8, width=300 non-multiple of 64!)
	const aT, aW = 8, 300
	const aRes = 512
	const aStride = 512
	qFull := mkHost(aT * 12288 * 4)
	kCache := mkHost(aRes * 2 * 256)
	vCache := mkHost(aRes * 2 * 256)
	kSc := mkHost(aRes * 2 * 4)
	vSc := mkHost(aRes * 2 * 4)
	sel := mkHost(aT * aStride * 4)
	widths := mkHost(aT * 4)
	out1 := mkHost(aT * 6144 * 4)
	out2 := mkHost(aT * 6144 * 4)
	out3 := mkHost(aT * 6144 * 4)
	out4 := mkHost(aT * 6144 * 4)
	out5 := mkHost(aT * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{qFull, kCache, vCache, kSc, vSc, sel, widths, out1, out2, out3, out4, out5} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i, s := 0, unsafe.Slice((*float32)(qFull.Mapped), aT*12288); i < len(s); i++ {
		s[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i, s := 0, unsafe.Slice((*int8)(kCache.Mapped), aRes*2*256); i < len(s); i++ {
		s[i] = int8(rng.Intn(255) - 127)
	}
	for i, s := 0, unsafe.Slice((*int8)(vCache.Mapped), aRes*2*256); i < len(s); i++ {
		s[i] = int8(rng.Intn(255) - 127)
	}
	for i, s := 0, unsafe.Slice((*float32)(kSc.Mapped), aRes*2); i < len(s); i++ {
		s[i] = float32(0.01 + rng.Float64()*0.02)
	}
	for i, s := 0, unsafe.Slice((*float32)(vSc.Mapped), aRes*2); i < len(s); i++ {
		s[i] = float32(0.01 + rng.Float64()*0.02)
	}
	selS := unsafe.Slice((*uint32)(sel.Mapped), aT*aStride)
	wS := unsafe.Slice((*uint32)(widths.Mapped), aT)
	for ti := 0; ti < aT; ti++ {
		if ti == 0 {
			wS[ti] = 1
		} else if ti == 1 {
			wS[ti] = 47
		} else {
			wS[ti] = uint32(aW - ti*17)
		}
		for j := 0; j < int(wS[ti]); j++ {
			selS[ti*aStride+j] = uint32((j*7 + ti*3) % aRes)
		}
	}
	pcA1 := QSAAttentionBatchPushConst{QFullAddr: qFull.BDA, KCacheAddr: kCache.BDA, VCacheAddr: vCache.BDA, KScaleAddr: kSc.BDA, VScaleAddr: vSc.BDA, SelAddr: sel.BDA, WidthsAddr: widths.BDA, OutAddr: out1.BDA, SelStride: aStride}
	pcA2 := pcA1
	pcA2.OutAddr = out2.BDA
	pcA3 := pcA1
	pcA3.OutAddr = out3.BDA
	pcA4 := pcA1
	pcA4.OutAddr = out4.BDA
	pcA5 := pcA1
	pcA5.OutAddr = out5.BDA
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, attV1, unsafe.Pointer(&pcA1), uint32(unsafe.Sizeof(pcA1)), 2, aT, 1)
	ctx.CmdBindDispatch(cb, pAttV2, unsafe.Pointer(&pcA2), uint32(unsafe.Sizeof(pcA2)), 2, aT, 1)
	ctx.CmdBindDispatch(cb, pAttV3, unsafe.Pointer(&pcA3), uint32(unsafe.Sizeof(pcA3)), 2, aT, 1)
	ctx.CmdBindDispatch(cb, pAttV4, unsafe.Pointer(&pcA4), uint32(unsafe.Sizeof(pcA4)), 2, aT, 1)
	ctx.CmdBindDispatch(cb, pAttV5, unsafe.Pointer(&pcA5), uint32(unsafe.Sizeof(pcA5)), 2, aT, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	o1 := unsafe.Slice((*float32)(out1.Mapped), aT*6144)
	o2 := unsafe.Slice((*float32)(out2.Mapped), aT*6144)
	o3 := unsafe.Slice((*float32)(out3.Mapped), aT*6144)
	o4 := unsafe.Slice((*float32)(out4.Mapped), aT*6144)
	o5 := unsafe.Slice((*float32)(out5.Mapped), aT*6144)
	cosVec := func(a, b []float32) float64 {
		var dot, n1, n2 float64
		for i := range a {
			x, y := float64(a[i]), float64(b[i])
			dot += x * y
			n1 += x * x
			n2 += y * y
		}
		return dot / (math.Sqrt(n1) * math.Sqrt(n2))
	}
	cosA := cosVec(o1, o2)
	cosA3 := cosVec(o1, o3)
	cosA4 := cosVec(o1, o4)
	cosA5 := cosVec(o1, o5)
	t.Logf("QSAPrefillAttnV2 vs v1: cos=%.7f | V3: cos=%.7f | V4: cos=%.7f | V5: cos=%.7f", cosA, cosA3, cosA4, cosA5)
	if cosA < 0.9999 || cosA3 < 0.9995 || cosA4 < 0.9995 || cosA5 < 0.9995 {
		t.Fatalf("QSAPrefillAttn mismatch: v2=%.7f v3=%.7f v4=%.7f v5=%.7f", cosA, cosA3, cosA4, cosA5)
	}
	// Verify V5 Pad=2 fused per-256 S8 output matches V5 Pad=1 + QuantizePerBlock256FP16ToS8 bit-for-bit (within FP16 rounding)!
	pQuantF16S8, err := ctx.CreateComputePipeline(QuantizePerBlock256FP16ToS8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQuantF16S8)
	out5F16 := mkHost(aT * 6144 * 2)
	out5RefS8 := mkHost(aT * 6144)
	out5RefSc := mkHost(aT * 24 * 4)
	out5S8 := mkHost(aT*6144 + aT*24*4 + 64)
	defer func() {
		ctx.DestroyBuffer(out5F16)
		ctx.DestroyBuffer(out5RefS8)
		ctx.DestroyBuffer(out5RefSc)
		ctx.DestroyBuffer(out5S8)
	}()
	pcA5F16 := pcA1
	pcA5F16.OutAddr = out5F16.BDA
	pcA5F16.Pad = 1
	pcQ := QuantPushConst{SrcAddr: out5F16.BDA, DstAddr: out5RefS8.BDA, ScaleAddr: out5RefSc.BDA, Rows: aT, Cols: 6144}
	pcA5S8 := pcA1
	pcA5S8.OutAddr = out5S8.BDA
	pcA5S8.OutScaleAddr = out5S8.BDA + aT*6144
	pcA5S8.Pad = 2
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pAttV5, unsafe.Pointer(&pcA5F16), uint32(unsafe.Sizeof(pcA5F16)), 2, aT, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pQuantF16S8, unsafe.Pointer(&pcQ), uint32(unsafe.Sizeof(pcQ)), 24, aT, 1)
	ctx.CmdBindDispatch(cb, pAttV5, unsafe.Pointer(&pcA5S8), uint32(unsafe.Sizeof(pcA5S8)), 2, aT, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	s8Out := unsafe.Slice((*int8)(out5S8.Mapped), aT*6144)
	scOut := unsafe.Slice((*float32)(unsafe.Add(out5S8.Mapped, aT*6144)), aT*24)
	s8Ref := unsafe.Slice((*int8)(out5RefS8.Mapped), aT*6144)
	scRef := unsafe.Slice((*float32)(out5RefSc.Mapped), aT*24)
	maxScDiffS8 := float32(0)
	maxS8Diff := 0
	for i := range scOut {
		d := scOut[i] - scRef[i]
		if d < 0 {
			d = -d
		}
		if d > maxScDiffS8 {
			maxScDiffS8 = d
		}
	}
	for i := range s8Out {
		d := int(s8Out[i]) - int(s8Ref[i])
		if d < 0 {
			d = -d
		}
		if d > maxS8Diff {
			maxS8Diff = d
		}
	}
	t.Logf("QSAPrefillAttnV5 Pad=2 vs Pad=1+Quant: maxScDiff=%g maxS8Diff=%d", maxScDiffS8, maxS8Diff)
	if maxScDiffS8 > 1e-4 || maxS8Diff > 1 {
		t.Fatalf("QSAPrefillAttnV5 Pad=2 mismatch: maxScDiff=%g maxS8Diff=%d", maxScDiffS8, maxS8Diff)
	}

	// 4. Speed benchmark at 18K (12 layers extrapolated!): Scorer (T=2048, NBlocks=4608) & Attn (T=18432, width=2048)!
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	qp, _ := ctx.CreateTimestampPool(4)
	defer ctx.DestroyQueryPool(qp)

	const bScT, bScB = 2048, 4608
	dIQ := allocDev(bScT * 512 * 4)
	dPK := allocDev(bScB * 128 * 4)
	dSc := allocDev(bScT * bScB * 4)
	dGm := allocDev(bScT * ((bScB + 7) / 8) * 4)
	defer func() { ctx.DestroyBuffer(dIQ); ctx.DestroyBuffer(dPK); ctx.DestroyBuffer(dSc); ctx.DestroyBuffer(dGm) }()
	pcBS := QSAScorerPushConst{IdxQAddr: dIQ.BDA, PooledKAddr: dPK.BDA, ScoresAddr: dSc.BDA, GroupMaxAddr: dGm.BDA, BasePos: 16384, T: bScT, NBlocks: bScB}
	benchSc := func(p *vk.ComputePipeline, gx, gy uint32) float64 {
		run := func() float64 {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 4)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pcBS), uint32(unsafe.Sizeof(pcBS)), gx, gy, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		run()
		return run()
	}
	msS1 := benchSc(scV1, (bScB+7)/8, bScT)
	msS2 := benchSc(pScV2, (bScB+63)/64, (bScT+63)/64)
	t.Logf("Bench QSAScorer (2048x4608): v1=%.2f ms -> v2=%.2f ms (%.1fx faster! Est 18K 12-layer=%.0f ms!)", msS1, msS2, msS1/msS2, msS2*9.0*12.0*0.55)

	// Attn bench: T=4096 x 2048 KV (x4.5 for 18K, x12 layers)
	const bAT = 4096
	dQF := allocDev(bAT * 12288 * 4)
	dKC := allocDev(4096 * 2 * 256)
	dVC := allocDev(4096 * 2 * 256)
	dKS := allocDev(4096 * 2 * 4)
	dVS := allocDev(4096 * 2 * 4)
	allocReBAR := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}
	dSel := allocReBAR(bAT * 2052 * 4)
	dWid := allocReBAR(bAT * 4)
	dOut := allocDev(bAT * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dQF, dKC, dVC, dKS, dVS, dSel, dWid, dOut} {
			ctx.DestroyBuffer(b)
		}
	}()
	dsS := unsafe.Slice((*uint32)(dSel.Mapped), bAT*2052)
	dwS := unsafe.Slice((*uint32)(dWid.Mapped), bAT)
	for ti := 0; ti < bAT; ti++ {
		dwS[ti] = 2048
		for j := 0; j < 2048; j++ {
			dsS[ti*2052+j] = uint32(j)
		}
	}
	pcBA := QSAAttentionBatchPushConst{QFullAddr: dQF.BDA, KCacheAddr: dKC.BDA, VCacheAddr: dVC.BDA, KScaleAddr: dKS.BDA, VScaleAddr: dVS.BDA, SelAddr: dSel.BDA, WidthsAddr: dWid.BDA, OutAddr: dOut.BDA, SelStride: 2052}
	benchAtt := func(p *vk.ComputePipeline) float64 {
		run := func() float64 {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 4)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pcBA), uint32(unsafe.Sizeof(pcBA)), 2, bAT, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		run()
		return run()
	}
	_ = benchAtt(attV1)
	_ = benchAtt(pAttV2)
	msA3 := benchAtt(pAttV3)
	msA4 := benchAtt(pAttV4)
	msA5 := benchAtt(pAttV5)
	t.Logf("Bench QSAAttn (4096 tok x 2048 KV): v3=%.2f (est=%.0f) -> v4=%.2f (est=%.0f) -> v5=%.2f ms (%.2fx vs v3! Est 18K 12-layer=%.0f ms!)",
		msA3, msA3*4.5*12.0, msA4, msA4*4.5*12.0, msA5, msA3/msA5, msA5*4.5*12.0)
}

func TestPrefillQSAScorerAndTopKV2(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	scV1SPV := QSABlockScorerCoopShader()
	tkV1SPV := QSATopKSelectShader()
	scV2SPV := QSABlockScorerCoopV2Shader()
	tkV2SPV := QSATopKSelectV2Shader()
	validateSPIRVIfToolAvailable(t, "QSABlockScorerCoopV2", scV2SPV)
	validateSPIRVIfToolAvailable(t, "QSATopKSelectV2", tkV2SPV)
	pScV1, err := ctx.CreateComputePipeline(scV1SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline scV1: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScV1)
	pTkV1, err := ctx.CreateComputePipeline(tkV1SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline tkV1: %v", err)
	}
	defer ctx.DestroyComputePipeline(pTkV1)
	pScV2, err := ctx.CreateComputePipeline(scV2SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline scV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScV2)
	pTkV2, err := ctx.CreateComputePipeline(tkV2SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline tkV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pTkV2)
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
			t.Logf("RADV Stats %-22s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
		}
	}
	logStats("QSABlockScorerCoopV2", pScV2)
	logStats("QSATopKSelectV2", pTkV2)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	mkHost := func(n uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(n, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	// Non-multiple-of-128 T (140), non-multiple-of-8 NBlocks (701), long context BasePos=2400 (>2051)
	const sT, sB, basePos, resCells, selStride = 140, 701, 2400, 4096, 2052
	sG := (sB + 7) / 8
	sQ := mkHost(uint64(sT * 512 * 4))
	sK := mkHost(uint64(sB * 128 * 4))
	sc1 := mkHost(uint64(sT * sB * 4))
	gm1 := mkHost(uint64(sT * sG * 4))
	sel1 := mkHost(uint64(sT * selStride * 4))
	wid1 := mkHost(uint64(sT * 4))
	sc2 := mkHost(uint64(sT) * uint64(sG*8) * 2)
	gm2 := mkHost(uint64(sT * sG * 4))
	sel2 := mkHost(uint64(sT * selStride * 4))
	wid2 := mkHost(uint64(sT * 4))
	defer func() {
		for _, b := range []*vk.Buffer{sQ, sK, sc1, gm1, sel1, wid1, sc2, gm2, sel2, wid2} {
			ctx.DestroyBuffer(b)
		}
	}()

	rng := rand.New(rand.NewSource(1337))
	sqF := unsafe.Slice((*float32)(sQ.Mapped), sT*512)
	skF := unsafe.Slice((*float32)(sK.Mapped), sB*128)
	for i := range sqF {
		sqF[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i := range skF {
		skF[i] = float32(rng.NormFloat64() * 0.5)
	}
	// Edge case: token 139 has all-zero query -> tests totalNonZero == 0 fallback in QSATopKSelectV2Shader!
	for d := 0; d < 512; d++ {
		sqF[139*512+d] = 0
	}

	pc1 := QSAScorerPushConst{
		IdxQAddr: sQ.BDA, PooledKAddr: sK.BDA, ScoresAddr: sc1.BDA, GroupMaxAddr: gm1.BDA,
		SelAddr: sel1.BDA, WidthsAddr: wid1.BDA,
		BasePos: basePos, T: sT, NBlocks: sB, ResidentCells: resCells, SelStride: selStride, TopKBlocks: 512,
	}
	pc2 := QSAScorerPushConst{
		IdxQAddr: sQ.BDA, PooledKAddr: sK.BDA, ScoresAddr: sc2.BDA, GroupMaxAddr: gm2.BDA,
		SelAddr: sel2.BDA, WidthsAddr: wid2.BDA,
		BasePos: basePos, T: sT, NBlocks: sB, ResidentCells: resCells, SelStride: selStride, TopKBlocks: 512,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pScV1, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), (sB+63)/64, (sT+63)/64, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pTkV1, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), sT, 1, 1)
	ctx.CmdBindDispatch(cb, pScV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), (sB+63)/64, (sT+127)/128, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pTkV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), sT, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	gotGM1 := unsafe.Slice((*float32)(gm1.Mapped), sT*sG)
	gotGM2 := unsafe.Slice((*float32)(gm2.Mapped), sT*sG)
	gotSel1 := unsafe.Slice((*uint32)(sel1.Mapped), sT*selStride)
	gotSel2 := unsafe.Slice((*uint32)(sel2.Mapped), sT*selStride)
	gotWid1 := unsafe.Slice((*uint32)(wid1.Mapped), sT)
	gotWid2 := unsafe.Slice((*uint32)(wid2.Mapped), sT)

	maxGmDiff := 0.0
	for ti := 0; ti < sT; ti++ {
		if gotWid1[ti] != gotWid2[ti] {
			t.Fatalf("tok %d width mismatch: v1=%d v2=%d", ti, gotWid1[ti], gotWid2[ti])
		}
		nValid := (basePos + ti + 1) / 4
		nVG := (nValid + 7) / 8
		for g := 0; g < nVG; g++ {
			if d := math.Abs(float64(gotGM1[ti*sG+g] - gotGM2[ti*sG+g])); d > maxGmDiff {
				maxGmDiff = d
			}
		}
		// Verify strictly sorted unique selected cells + high overlap with V1 (>99.5%)
		w := int(gotWid2[ti])
		for j := 1; j < w; j++ {
			if gotSel2[ti*selStride+j] <= gotSel2[ti*selStride+j-1] {
				t.Fatalf("tok %d not strictly ascending at j=%d: prev=%d cur=%d", ti, j, gotSel2[ti*selStride+j-1], gotSel2[ti*selStride+j])
			}
		}
		if ti < 139 {
			m1 := make(map[uint32]struct{}, w)
			for j := 0; j < w; j++ {
				m1[gotSel1[ti*selStride+j]] = struct{}{}
			}
			overlap := 0
			for j := 0; j < w; j++ {
				if _, ok := m1[gotSel2[ti*selStride+j]]; ok {
					overlap++
				}
			}
			if float64(overlap)/float64(w) < 0.995 {
				t.Fatalf("tok %d TopK overlap too low: %d/%d (%.4f)", ti, overlap, w, float64(overlap)/float64(w))
			}
		}
	}
	t.Logf("QSABlockScorerCoopV2 + QSATopKSelectV2 PASS: maxGmDiff=%.3e, all %d tokens strictly sorted & >99.5%% match (incl. all-zero fallback)!", maxGmDiff, sT)
	if maxGmDiff > 0.05 {
		t.Fatalf("maxGmDiff too large: %v", maxGmDiff)
	}
}

func TestPrefillQSAScorerS8V3R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	scV2SPV := QSABlockScorerCoopV2Shader()
	scV3SPV := QSABlockScorerS8CoopV3Shader()
	tkV2SPV := QSATopKSelectV2Shader()
	validateSPIRVIfToolAvailable(t, "QSABlockScorerS8CoopV3", scV3SPV)

	pScV2, err := ctx.CreateComputePipeline(scV2SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile scV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScV2)
	pScV3, err := ctx.CreateComputePipeline(scV3SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile scV3: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScV3)
	pTkV2, err := ctx.CreateComputePipeline(tkV2SPV, uint32(unsafe.Sizeof(QSAScorerPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile tkV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pTkV2)

	for _, pair := range []struct {
		name string
		p    *vk.ComputePipeline
	}{
		{"QSABlockScorerCoopV2", pScV2},
		{"QSABlockScorerS8CoopV3", pScV3},
	} {
		if stats, _, err := ctx.GetPipelineStats(pair.p); err == nil {
			var vgpr, spill, code, lds, waves int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "VGPR spills":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats %-24s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d",
				pair.name, vgpr, spill, code, lds, waves)
		}
	}

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)

	// 1. Accuracy check: compare S8 V3 against FP16 V2 (scores, GroupMax, Top-512 overlap)
	mkHost := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}
	const sT, sB = 140, 1200
	const basePos = 4000
	const sG = (sB + 7) / 8
	const selStride = 2064
	rng := rand.New(rand.NewSource(777))

	idxQ := mkHost(sT * 512 * 4)
	idxQS8 := mkHost(sT * 132 * 4)
	poolK := mkHost(sB * 128 * 4)
	sc2 := mkHost(sT * sG * 16)
	gm2 := mkHost(sT * sG * 4)
	sel2 := mkHost(sT * selStride * 4)
	wid2 := mkHost(sT * 4)
	sc3 := mkHost(sT * sG * 16)
	gm3 := mkHost(sT * sG * 4)
	sel3 := mkHost(sT * selStride * 4)
	wid3 := mkHost(sT * 4)
	defer func() {
		for _, b := range []*vk.Buffer{idxQ, idxQS8, poolK, sc2, gm2, sel2, wid2, sc3, gm3, sel3, wid3} {
			ctx.DestroyBuffer(b)
		}
	}()

	iqF32 := unsafe.Slice((*float32)(idxQ.Mapped), sT*512)
	iqU32 := unsafe.Slice((*uint32)(idxQS8.Mapped), sT*132)
	iqScF32 := unsafe.Slice((*float32)(idxQS8.Mapped), sT*132)
	for ti := 0; ti < sT; ti++ {
		for h := 0; h < 4; h++ {
			maxA := 0.0
			for d := 0; d < 128; d++ {
				v := float32(rng.NormFloat64())
				if ti == 139 {
					v = 0
				}
				iqF32[ti*512+h*128+d] = v
				if a := math.Abs(float64(v)); a > maxA {
					maxA = a
				}
			}
			sc := float32(maxA / 127.0)
			invSc := float32(0)
			if maxA > 1e-30 {
				invSc = float32(127.0 / maxA)
			}
			iqScF32[ti*132+128+h] = sc
			for q := 0; q < 32; q++ {
				var pk uint32
				for j := 0; j < 4; j++ {
					v := iqF32[ti*512+h*128+q*4+j] * invSc
					r := int32(math.RoundToEven(float64(v)))
					if r > 127 {
						r = 127
					} else if r < -127 {
						r = -127
					}
					pk |= (uint32(r) & 0xFF) << (j * 8)
				}
				iqU32[ti*132+h*32+q] = pk
			}
		}
	}
	pkF32 := unsafe.Slice((*float32)(poolK.Mapped), sB*128)
	for i := range pkF32 {
		pkF32[i] = float32(rng.NormFloat64())
	}

	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	pc2 := QSAScorerPushConst{
		IdxQAddr: idxQ.BDA, PooledKAddr: poolK.BDA, ScoresAddr: sc2.BDA, GroupMaxAddr: gm2.BDA,
		SelAddr: sel2.BDA, WidthsAddr: wid2.BDA, BasePos: basePos, T: sT, NBlocks: sB,
		SelStride: selStride, TopKBlocks: 512,
	}
	pc3 := QSAScorerPushConst{
		IdxQAddr: idxQS8.BDA, PooledKAddr: poolK.BDA, ScoresAddr: sc3.BDA, GroupMaxAddr: gm3.BDA,
		SelAddr: sel3.BDA, WidthsAddr: wid3.BDA, BasePos: basePos, T: sT, NBlocks: sB,
		SelStride: selStride, TopKBlocks: 512,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pScV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), (sB+63)/64, (sT+127)/128, 1)
	ctx.CmdBindDispatch(cb, pScV3, unsafe.Pointer(&pc3), uint32(unsafe.Sizeof(pc3)), (sB+127)/128, (sT+63)/64, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pTkV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), sT, 1, 1)
	ctx.CmdBindDispatch(cb, pTkV2, unsafe.Pointer(&pc3), uint32(unsafe.Sizeof(pc3)), sT, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	gotGM2 := unsafe.Slice((*float32)(gm2.Mapped), sT*sG)
	gotGM3 := unsafe.Slice((*float32)(gm3.Mapped), sT*sG)
	gotSel2 := unsafe.Slice((*uint32)(sel2.Mapped), sT*selStride)
	gotSel3 := unsafe.Slice((*uint32)(sel3.Mapped), sT*selStride)
	gotWid3 := unsafe.Slice((*uint32)(wid3.Mapped), sT)
	var dot, n2, n3 float64
	minOverlap := 1.0
	avgOverlap := 0.0
	for ti := 0; ti < sT; ti++ {
		nValid := (basePos + ti + 1) / 4
		nVG := (nValid + 7) / 8
		for g := 0; g < nVG; g++ {
			a, b := float64(gotGM2[ti*sG+g]), float64(gotGM3[ti*sG+g])
			dot += a * b
			n2 += a * a
			n3 += b * b
		}
		w := int(gotWid3[ti])
		for j := 1; j < w; j++ {
			if gotSel3[ti*selStride+j] <= gotSel3[ti*selStride+j-1] {
				t.Fatalf("V3 tok %d not strictly ascending at j=%d", ti, j)
			}
		}
		if ti < 139 {
			m2 := make(map[uint32]struct{}, w)
			for j := 0; j < w; j++ {
				m2[gotSel2[ti*selStride+j]] = struct{}{}
			}
			ov := 0
			for j := 0; j < w; j++ {
				if _, ok := m2[gotSel3[ti*selStride+j]]; ok {
					ov++
				}
			}
			r := float64(ov) / float64(w)
			avgOverlap += r
			if r < minOverlap {
				minOverlap = r
			}
		}
	}
	cosGM := dot / (math.Sqrt(n2) * math.Sqrt(n3))
	t.Logf("QSABlockScorerS8CoopV3 vs FP16 V2: GroupMax cos=%.7f | Top512 overlap avg=%.4f min=%.4f", cosGM, avgOverlap/139.0, minOverlap)
	if cosGM < 0.999 {
		t.Fatalf("S8 Scorer V3 GroupMax cosine too low: %.7f", cosGM)
	}

	// 2. Exact 164K+18K speed benchmark (T=1024 batch, NBlocks=46592 -> x216 calls across 12 layers!)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const bT, bB = 1024, 46592
	const bG = (bB + 7) / 8
	dQ := allocDev(bT * 512 * 4)
	dK := allocDev(bB * 128 * 4)
	dSc := allocDev(bT * bG * 16)
	dGm := allocDev(bT * bG * 4)
	defer func() { ctx.DestroyBuffer(dQ); ctx.DestroyBuffer(dK); ctx.DestroyBuffer(dSc); ctx.DestroyBuffer(dGm) }()
	qp, _ := ctx.CreateTimestampPool(4)
	defer ctx.DestroyQueryPool(qp)

	runOnce := func(p *vk.ComputePipeline, gx, gy, flags uint32) float64 {
		pc := QSAScorerPushConst{
			IdxQAddr: dQ.BDA, PooledKAddr: dK.BDA, ScoresAddr: dSc.BDA, GroupMaxAddr: dGm.BDA,
			BasePos: 167936, T: bT, NBlocks: bB, Flags: flags,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 4)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), gx, gy, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 2)
		return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	}
	// Warm GPU to peak clock, then interleave!
	for i := 0; i < 30; i++ {
		runOnce(pScV2, (bB+63)/64, (bT+127)/128, 1)
		runOnce(pScV3, (bB+127)/128, (bT+63)/64, 2)
	}
	var sumF32, sumF16, sumS8F32K, sumS8S8K float64
	const reps = 15
	for i := 0; i < reps; i++ {
		sumF32 += runOnce(pScV2, (bB+63)/64, (bT+127)/128, 0)
		sumF16 += runOnce(pScV2, (bB+63)/64, (bT+127)/128, 1)
		sumS8F32K += runOnce(pScV3, (bB+127)/128, (bT+63)/64, 0)
		sumS8S8K += runOnce(pScV3, (bB+127)/128, (bT+63)/64, 2)
	}
	msV2F32, msV2F16, msV3F32K, msV3S8K := sumF32/reps, sumF16/reps, sumS8F32K/reps, sumS8S8K/reps
	t.Logf("164K Peak-Clock (1024x46592, x216): V2_F32=%.3f (%.1f ms) | V2_F16Q=%.3f (%.1f ms) | V3_S8_64x128_F32K=%.3f (%.1f ms) | V3_S8_64x128_S8K=%.3f (%.1f ms) -> %.2fx FASTER!",
		msV2F32, msV2F32*216, msV2F16, msV2F16*216, msV3F32K, msV3F32K*216, msV3S8K, msV3S8K*216, msV2F16/msV3S8K)
}

// TestQSAPrefillAttnV5SmemScDeterminismR9700 is a regression test for the smemSc[0..11] LDS data race
// across QSAPrefillAttnCoop/V2/V3/V4/V5/V5Rot, where Wave 0 zeroed smemSc[0..11] concurrently with
// Waves 1..5 writing qSc[2..11]. Saturates all 64 CUs across 6 back-to-back runs and asserts 0-bit
// determinism and full agreement across all 24 query heads.
func TestQSAPrefillAttnV5SmemScDeterminismR9700(t *testing.T) {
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

	pcSz := uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{}))
	pV5, err := ctx.CreateComputePipeline(QSAPrefillAttnV5Shader(), pcSz, 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV5: %v", err)
	}
	defer ctx.DestroyComputePipeline(pV5)
	pV5Rot, err := ctx.CreateComputePipeline(QSAPrefillAttnV5RotShader(), pcSz, 32)
	if err != nil {
		t.Fatalf("compile QSAPrefillAttnV5Rot: %v", err)
	}
	defer ctx.DestroyComputePipeline(pV5Rot)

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

	const (
		T      = 256
		res    = 512
		width  = 256
		stride = 260
	)
	qFull := mkHost(T * 12288 * 4)
	kCache := mkHost(res * 2 * 256)
	vCache := mkHost(res * 2 * 256)
	kSc := mkHost(res * 2 * 4)
	vSc := mkHost(res * 2 * 4)
	sel := mkHost(T * stride * 4)
	widths := mkHost(T * 4)
	outA := mkHost(T * 6144 * 4)
	outB := mkHost(T * 6144 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{qFull, kCache, vCache, kSc, vSc, sel, widths, outA, outB} {
			ctx.DestroyBuffer(b)
		}
	}()

	rng := rand.New(rand.NewSource(9700))
	for i, s := 0, unsafe.Slice((*float32)(qFull.Mapped), T*12288); i < len(s); i++ {
		s[i] = float32(rng.NormFloat64() * 0.6)
	}
	for i, s := 0, unsafe.Slice((*int8)(kCache.Mapped), res*2*256); i < len(s); i++ {
		s[i] = int8(rng.Intn(255) - 127)
	}
	for i, s := 0, unsafe.Slice((*int8)(vCache.Mapped), res*2*256); i < len(s); i++ {
		s[i] = int8(rng.Intn(255) - 127)
	}
	for i, s := 0, unsafe.Slice((*float32)(kSc.Mapped), res*2); i < len(s); i++ {
		s[i] = float32(0.015 + rng.Float64()*0.02)
	}
	for i, s := 0, unsafe.Slice((*float32)(vSc.Mapped), res*2); i < len(s); i++ {
		s[i] = float32(0.015 + rng.Float64()*0.02)
	}
	selS := unsafe.Slice((*uint32)(sel.Mapped), T*stride)
	wS := unsafe.Slice((*uint32)(widths.Mapped), T)
	for ti := 0; ti < T; ti++ {
		wS[ti] = width
		for j := 0; j < width; j++ {
			selS[ti*stride+j] = uint32((j*3 + ti*5) % res)
		}
	}

	for _, tc := range []struct {
		name string
		pipe *vk.ComputePipeline
	}{
		{"V5", pV5},
		{"V5Rot", pV5Rot},
	} {
		pcA := QSAAttentionBatchPushConst{
			QFullAddr: qFull.BDA, KCacheAddr: kCache.BDA, VCacheAddr: vCache.BDA,
			KScaleAddr: kSc.BDA, VScaleAddr: vSc.BDA, SelAddr: sel.BDA, WidthsAddr: widths.BDA,
			OutAddr: outA.BDA, SelStride: stride,
		}
		pcB := pcA
		pcB.OutAddr = outB.BDA

		// Reference run into outA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, tc.pipe, unsafe.Pointer(&pcA), pcSz, 2, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		refBits := append([]uint32(nil), unsafe.Slice((*uint32)(outA.Mapped), T*6144)...)

		// Verify all 24 query heads have non-zero output (zeroed qSc would collapse output to uniform mean / 0 variance)
		refF32 := unsafe.Slice((*float32)(outA.Mapped), T*6144)
		for h := 0; h < 24; h++ {
			var norm2 float64
			for d := 0; d < 256; d++ {
				v := float64(refF32[h*256+d])
				norm2 += v * v
			}
			if norm2 < 1e-6 || math.IsNaN(norm2) {
				t.Fatalf("%s head %d collapsed (norm2=%g)", tc.name, h, norm2)
			}
		}

		// Repeat 6 times back-to-back into outB and assert 0 bit differences
		for rep := 0; rep < 6; rep++ {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, tc.pipe, unsafe.Pointer(&pcB), pcSz, 2, T, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			gotBits := unsafe.Slice((*uint32)(outB.Mapped), T*6144)
			diffs := 0
			for i := range refBits {
				if refBits[i] != gotBits[i] {
					diffs++
				}
			}
			if diffs > 0 {
				t.Fatalf("%s rep %d non-deterministic smemSc race: %d/%d bit diffs", tc.name, rep, diffs, len(refBits))
			}
		}
		t.Logf("QSAPrefillAttn%s T=%d x 6 reps: 0/%d bit diffs (smemSc DETERMINISM PASS)", tc.name, T, len(refBits))
	}
}
