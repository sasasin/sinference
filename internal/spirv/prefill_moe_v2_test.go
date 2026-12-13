package spirv

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillMoEV2R9700(t *testing.T) {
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
			t.Logf("RADV Stats %-24s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
		}
	}

	v2Sz := uint32(unsafe.Sizeof(GroupedFusedMoEV2PushConst{}))
	v1Sz := uint32(unsafe.Sizeof(GroupedFusedMoEPushConst{}))

	guV1, _ := ctx.CreateComputePipeline(GroupedFusedMoEGateUpS8Shader(gguf.TypeIQ2_S), v1Sz, 32)
	defer ctx.DestroyComputePipeline(guV1)
	dnV1, _ := ctx.CreateComputePipeline(GroupedFusedMoEDownS8Shader(gguf.TypeIQ4_NL), v1Sz, 32)
	defer ctx.DestroyComputePipeline(dnV1)
	dnQ2V1, _ := ctx.CreateComputePipeline(GroupedFusedMoEDownS8Shader(gguf.TypeQ2_0), v1Sz, 32)
	defer ctx.DestroyComputePipeline(dnQ2V1)
	q32P, _ := ctx.CreateComputePipeline(QuantizePerBlock32S8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	defer ctx.DestroyComputePipeline(q32P)

	guV2SPV := GroupedFusedMoEGateUpS8V2Shader(gguf.TypeIQ2_S, 32)
	validateSPIRVIfToolAvailable(t, "FusedMoEGuS8V2_IQ2_S_32", guV2SPV)
	guV2, err := ctx.CreateComputePipeline(guV2SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile guV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(guV2)
	logStats("FusedMoEGuS8V2_IQ2_S_32", guV2)

	guV264SPV := GroupedFusedMoEGateUpS8V2Shader(gguf.TypeIQ2_S, 64)
	validateSPIRVIfToolAvailable(t, "FusedMoEGuS8V2_IQ2_S_64", guV264SPV)
	guV264, _ := ctx.CreateComputePipeline(guV264SPV, v2Sz, 32)
	defer ctx.DestroyComputePipeline(guV264)

	dnV2SPV := GroupedFusedMoEDownS8V2Shader(gguf.TypeIQ4_NL)
	validateSPIRVIfToolAvailable(t, "FusedMoEDnS8V2_IQ4_NL", dnV2SPV)
	dnV2, err := ctx.CreateComputePipeline(dnV2SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile dnV2: %v", err)
	}
	defer ctx.DestroyComputePipeline(dnV2)
	logStats("FusedMoEDnS8V2_IQ4_NL", dnV2)

	dnQ2V2SPV := GroupedFusedMoEDownS8V2Shader(gguf.TypeQ2_0)
	validateSPIRVIfToolAvailable(t, "FusedMoEDnS8V2_Q2_0", dnQ2V2SPV)
	dnQ2V2, err := ctx.CreateComputePipeline(dnQ2V2SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile dnQ2V2: %v", err)
	}
	defer ctx.DestroyComputePipeline(dnQ2V2)
	logStats("FusedMoEDnS8V2_Q2_0", dnQ2V2)

	wrF16SPV := MoEWaveReduceF16Shader()
	validateSPIRVIfToolAvailable(t, "MoEWaveReduceF16", wrF16SPV)
	pWRF16, err := ctx.CreateComputePipeline(wrF16SPV, uint32(unsafe.Sizeof(MoEWaveReducePushConst{})), 32)
	if err != nil {
		t.Fatalf("compile MoEWaveReduceF16: %v", err)
	}
	defer ctx.DestroyComputePipeline(pWRF16)
	logStats("MoEWaveReduceF16", pWRF16)

	rtSPV := PrefillRouterTop10Shader()
	validateSPIRVIfToolAvailable(t, "PrefillRouterTop10", rtSPV)
	pRT, err := ctx.CreateComputePipeline(rtSPV, uint32(unsafe.Sizeof(PrefillRouterTop10PushConst{})), 32)
	if err != nil {
		t.Fatalf("compile PrefillRouterTop10: %v", err)
	}
	defer ctx.DestroyComputePipeline(pRT)
	logStats("PrefillRouterTop10", pRT)

	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	// 1. Verify PrefillRouterTop10 exact match vs CPU!
	rng := rand.New(rand.NewSource(42))
	const rT = 64
	rLogB := mkHost(rT * 512 * 4)
	rEIDB := mkHost(rT * 10 * 4)
	rWtB := mkHost(rT * 10 * 4)
	defer func() { ctx.DestroyBuffer(rLogB); ctx.DestroyBuffer(rEIDB); ctx.DestroyBuffer(rWtB) }()
	rLog := unsafe.Slice((*float32)(rLogB.Mapped), rT*512)
	for i := range rLog {
		rLog[i] = float32(rng.NormFloat64() * 2.0)
	}
	pcRT := PrefillRouterTop10PushConst{LogitsAddr: rLogB.BDA, OutEIDAddr: rEIDB.BDA, OutWtAddr: rWtB.BDA, T: rT}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pRT, unsafe.Pointer(&pcRT), uint32(unsafe.Sizeof(pcRT)), rT, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	gEID := unsafe.Slice((*uint32)(rEIDB.Mapped), rT*10)
	gWt := unsafe.Slice((*float32)(rWtB.Mapped), rT*10)
	maxWtDiff := 0.0
	for ti := 0; ti < rT; ti++ {
		row := rLog[ti*512 : (ti+1)*512]
		type kv struct {
			id int
			v  float32
		}
		var top10 [10]kv
		for k := 0; k < 10; k++ {
			top10[k] = kv{-1, -1e30}
		}
		for eid := 0; eid < 512; eid++ {
			v := row[eid]
			if v > top10[9].v {
				pos := 9
				for pos > 0 && v > top10[pos-1].v {
					top10[pos] = top10[pos-1]
					pos--
				}
				top10[pos] = kv{eid, v}
			}
		}
		var sumE float64
		for k := 0; k < 10; k++ {
			sumE += math.Exp(float64(top10[k].v - top10[0].v))
		}
		for k := 0; k < 10; k++ {
			if int(gEID[ti*10+k]) != top10[k].id {
				t.Fatalf("RouterTop10 tok=%d k=%d: got eid=%d want=%d", ti, k, gEID[ti*10+k], top10[k].id)
			}
			wantW := math.Exp(float64(top10[k].v-top10[0].v)) / sumE
			d := math.Abs(float64(gWt[ti*10+k]) - wantW)
			if d > maxWtDiff {
				maxWtDiff = d
			}
		}
	}
	t.Logf("PrefillRouterTop10 exact EID match 64/64! maxWtDiff=%.2e", maxWtDiff)
	if maxWtDiff > 1e-5 {
		t.Fatalf("RouterTop10 weight drift: %.2e", maxWtDiff)
	}

	// 2. Verify GateUpV2 + DownV2 + WaveReduceF16 vs V1 pipeline!
	const M, N, K = 160, 640, 2560
	const D = 2560
	lutGridB := mkHost(1024 * 8)
	copy(unsafe.Slice((*byte)(lutGridB.Mapped), 1024*8), unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8))
	lutNLB := mkHost(16)
	copy(unsafe.Slice((*int8)(lutNLB.Mapped), 16), quant.KValuesIQ4NL()[:])
	defer func() { ctx.DestroyBuffer(lutGridB); ctx.DestroyBuffer(lutNLB) }()

	gateB := mkHost(N * (K / 256) * 82)
	upB := mkHost(N * (K / 256) * 82)
	downB := mkHost(D * (N / 32) * 18)
	xS8B := mkHost(M * K)
	xScB := mkHost(M * (K / 256) * 4)
	bktB := mkHost(M * 4)
	jobsB := mkHost(48)
	tilesB := mkHost(2 * 8)
	hidF32B := mkHost(M * N * 4)
	hidS8V1B := mkHost(M * N)
	hidScV1B := mkHost(M * (N / 32) * 4)
	hidS8V2B := mkHost(M * N)
	hidScV2B := mkHost(M * (N / 32) * 4)
	outV1B := mkHost(M * D * 4)
	outV2F16B := mkHost(M * D * 2)
	wrDstB := mkHost(M * D * 4)
	wrTokB := mkHost(M * 2 * 4)
	wrRowB := mkHost(M * 4)
	wrWtB := mkHost(M * 4)
	defer func() {
		for _, b := range []*vk.Buffer{gateB, upB, downB, xS8B, xScB, bktB, jobsB, tilesB, hidF32B, hidS8V1B, hidScV1B, hidS8V2B, hidScV2B, outV1B, outV2F16B, wrDstB, wrTokB, wrRowB, wrWtB} {
			ctx.DestroyBuffer(b)
		}
	}()
	fillRandBytes := func(b *vk.Buffer, sz int) {
		s := unsafe.Slice((*byte)(b.Mapped), sz)
		for i := range s {
			s[i] = byte(rng.Intn(256))
		}
	}
	fillRandBytes(gateB, N*(K/256)*82)
	fillRandBytes(upB, N*(K/256)*82)
	fillRandBytes(downB, D*(N/32)*18)
	// Set valid FP16 block scales (0x3400 = 0.25) so no NaN/Inf in random blocks!
	for _, pair := range []struct {
		b  *vk.Buffer
		bs int
		nb int
	}{{gateB, 82, N * (K / 256)}, {upB, 82, N * (K / 256)}, {downB, 18, D * (N / 32)}} {
		s := unsafe.Slice((*byte)(pair.b.Mapped), pair.nb*pair.bs)
		for i := 0; i < pair.nb; i++ {
			s[i*pair.bs] = 0x00
			s[i*pair.bs+1] = 0x20 // realistic FP16 scale (~0.00098) so Down outputs are O(1..10)!
		}
	}
	for i, s := 0, unsafe.Slice((*int8)(xS8B.Mapped), M*K); i < len(s); i++ {
		s[i] = int8(rng.Intn(255) - 127)
	}
	for i, s := 0, unsafe.Slice((*float32)(xScB.Mapped), M*(K/256)); i < len(s); i++ {
		s[i] = 0.02
	}
	for i, s := 0, unsafe.Slice((*uint32)(bktB.Mapped), M); i < len(s); i++ {
		s[i] = uint32(i)
	}
	job := (*MoEGroupJob)(jobsB.Mapped)
	*job = MoEGroupJob{BDAGate: gateB.BDA, BDAUp: upB.BDA, BDADown: downB.BDA, TokOff: 0, TokCnt: M, OutOff: 0}
	tm := unsafe.Slice((*uint32)(tilesB.Mapped), 4)
	tm[0], tm[1], tm[2], tm[3] = 0, 0, 0, 128
	for i := 0; i < M; i++ {
		unsafe.Slice((*uint32)(wrTokB.Mapped), M*2)[i*2] = uint32(i)
		unsafe.Slice((*uint32)(wrTokB.Mapped), M*2)[i*2+1] = uint32((i << 5) | 1)
		unsafe.Slice((*uint32)(wrRowB.Mapped), M)[i] = uint32(i)
		unsafe.Slice((*float32)(wrWtB.Mapped), M)[i] = 1.0
	}

	pcG1 := GroupedFusedMoEPushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XFP8Addr: xS8B.BDA, XScaleAddr: xScB.BDA, BucketIdxAddr: bktB.BDA, OutAddr: hidF32B.BDA, LutAddr: lutGridB.BDA, N: N, K: K, WScale: 1.0, TotalMTiles: 2}
	pcQ1 := QuantPushConst{SrcAddr: hidF32B.BDA, DstAddr: hidS8V1B.BDA, ScaleAddr: hidScV1B.BDA, Rows: M, Cols: N}
	pcD1 := GroupedFusedMoEPushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XFP8Addr: hidS8V1B.BDA, XScaleAddr: hidScV1B.BDA, OutAddr: outV1B.BDA, LutAddr: lutNLB.BDA, N: D, K: N, WScale: 1.0, TotalMTiles: 2}

	pcG2 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: xS8B.BDA, XScAddr: xScB.BDA, BucketIdx: bktB.BDA, OutAddr: hidS8V2B.BDA, OutScAddr: hidScV2B.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: 2}
	pcD2 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidS8V2B.BDA, XScAddr: hidScV2B.BDA, OutAddr: outV2F16B.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: 2}
	pcWR := MoEWaveReducePushConst{SrcAddr: outV2F16B.BDA, DstAddr: wrDstB.BDA, TokOffAddr: wrTokB.BDA, RowAddr: wrRowB.BDA, WtAddr: wrWtB.BDA, UCount: M, Cols: D}

	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, guV1, unsafe.Pointer(&pcG1), v1Sz, N/32, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, q32P, unsafe.Pointer(&pcQ1), uint32(unsafe.Sizeof(pcQ1)), N/32, M, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, dnV1, unsafe.Pointer(&pcD1), v1Sz, D/64, 2, 1)
	ctx.CmdBindDispatch(cb, guV2, unsafe.Pointer(&pcG2), v2Sz, N/64, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, dnV2, unsafe.Pointer(&pcD2), v2Sz, D/128, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pWRF16, unsafe.Pointer(&pcWR), uint32(unsafe.Sizeof(pcWR)), (D+1023)/1024, M, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	h1 := unsafe.Slice((*int8)(hidS8V1B.Mapped), M*N)
	h2 := unsafe.Slice((*int8)(hidS8V2B.Mapped), M*N)
	s1 := unsafe.Slice((*float32)(hidScV1B.Mapped), M*(N/32))
	s2 := unsafe.Slice((*float32)(hidScV2B.Mapped), M*(N/32))
	var hd, hn1, hn2 float64
	for r := 0; r < M; r++ {
		for c := 0; c < N; c++ {
			a := float64(h1[r*N+c]) * float64(s1[r*(N/32)+c/32])
			b := float64(h2[r*N+c]) * float64(s2[r*(N/32)+c/32])
			hd += a * b
			hn1 += a * a
			hn2 += b * b
		}
	}
	t.Logf("GateUpV2 HidS8*Sc vs V1: cos=%.7f (first 4 sc1=%.4f %.4f %.4f %.4f vs sc2=%.4f %.4f %.4f %.4f)",
		hd/(math.Sqrt(hn1)*math.Sqrt(hn2)), s1[0], s1[1], s1[2], s1[3], s2[0], s2[1], s2[2], s2[3])
	o1 := unsafe.Slice((*float32)(outV1B.Mapped), M*D)
	o2 := unsafe.Slice((*float32)(wrDstB.Mapped), M*D)
	var dot, n1, n2 float64
	for i := range o1 {
		a, b := float64(o1[i]), float64(o2[i])
		dot += a * b
		n1 += a * a
		n2 += b * b
	}
	cosM := dot / (math.Sqrt(n1) * math.Sqrt(n2))
	t.Logf("MoE V2 (GateUpV2+DownV2+WaveReduceF16) vs V1: cos=%.7f", cosM)
	if cosM < 0.9999 {
		t.Fatalf("MoE V2 mismatch: cos=%.7f", cosM)
	}

	// 3. Speed benchmark: 64 experts x 384 tokens = 24,576 tokens (192 M-tiles) on R9700!
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	qp, _ := ctx.CreateTimestampPool(6)
	defer ctx.DestroyQueryPool(qp)

	const nExp, tokPerExp = 64, 384
	const totTok = nExp * tokPerExp
	const nTiles = nExp * (tokPerExp / 128) // 192 tiles
	dXS8 := allocDev(18432 * K)
	dXSc := allocDev(18432 * (K / 256) * 4)
	dBkt := mkHost(totTok * 4)
	dJobs := mkHost(nExp * 48)
	dTiles := mkHost(nTiles * 8)
	dGate := allocDev(nExp * N * (K / 256) * 82)
	dUp := allocDev(nExp * N * (K / 256) * 82)
	dDown := allocDev(nExp * D * (N / 32) * 18)
	dHidF32 := allocDev(totTok * N * 4)
	dHidS8 := allocDev(totTok * N)
	dHidSc := allocDev(totTok * (N / 32) * 4)
	dOut := allocDev(totTok * D * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dXS8, dXSc, dBkt, dJobs, dTiles, dGate, dUp, dDown, dHidF32, dHidS8, dHidSc, dOut} {
			ctx.DestroyBuffer(b)
		}
	}()
	jbS := unsafe.Slice((*MoEGroupJob)(dJobs.Mapped), nExp)
	tmS := unsafe.Slice((*uint32)(dTiles.Mapped), nTiles*2)
	bkS := unsafe.Slice((*uint32)(dBkt.Mapped), totTok)
	for i := range bkS {
		bkS[i] = uint32((i * 13) % 18432)
	}
	ti := 0
	for e := 0; e < nExp; e++ {
		jbS[e] = MoEGroupJob{
			BDAGate: dGate.BDA + uint64(e*N*(K/256)*82),
			BDAUp:   dUp.BDA + uint64(e*N*(K/256)*82),
			BDADown: dDown.BDA + uint64(e*D*(N/32)*18),
			TokOff:  uint32(e * tokPerExp), TokCnt: tokPerExp, OutOff: uint32(e * tokPerExp),
		}
		for m := 0; m < tokPerExp; m += 128 {
			tmS[ti*2] = uint32(e)
			tmS[ti*2+1] = uint32(m)
			ti++
		}
	}

	bG1 := GroupedFusedMoEPushConst{JobsAddr: dJobs.BDA, TileMapAddr: dTiles.BDA, XFP8Addr: dXS8.BDA, XScaleAddr: dXSc.BDA, BucketIdxAddr: dBkt.BDA, OutAddr: dHidF32.BDA, LutAddr: lutGridB.BDA, N: N, K: K, WScale: 1.0, TotalMTiles: nTiles}
	bQ1 := QuantPushConst{SrcAddr: dHidF32.BDA, DstAddr: dHidS8.BDA, ScaleAddr: dHidSc.BDA, Rows: totTok, Cols: N}
	bD1 := GroupedFusedMoEPushConst{JobsAddr: dJobs.BDA, TileMapAddr: dTiles.BDA, XFP8Addr: dHidS8.BDA, XScaleAddr: dHidSc.BDA, OutAddr: dOut.BDA, LutAddr: lutNLB.BDA, N: D, K: N, WScale: 1.0, TotalMTiles: nTiles}
	bG2 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs.BDA, TileMapAddr: dTiles.BDA, XS8Addr: dXS8.BDA, XScAddr: dXSc.BDA, BucketIdx: dBkt.BDA, OutAddr: dHidS8.BDA, OutScAddr: dHidSc.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: nTiles}
	bD2 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs.BDA, TileMapAddr: dTiles.BDA, XS8Addr: dHidS8.BDA, XScAddr: dHidSc.BDA, OutAddr: dOut.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: nTiles}

	benchV1 := func() (guMS, dnMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, guV1, unsafe.Pointer(&bG1), v1Sz, N/32, nTiles, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, q32P, unsafe.Pointer(&bQ1), uint32(unsafe.Sizeof(bQ1)), N/32, totTok, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, dnV1, unsafe.Pointer(&bD1), v1Sz, D/64, nTiles, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 3)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns
	}
	benchV2 := func() (guMS, dnMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, guV2, unsafe.Pointer(&bG2), v2Sz, N/64, nTiles, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, dnV2, unsafe.Pointer(&bD2), v2Sz, D/128, nTiles, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 3)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns
	}
	benchQ2 := func() float64 {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, dnQ2V2, unsafe.Pointer(&bD2), v2Sz, D/128, nTiles, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 2)
		return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	}
	for i := 0; i < 5; i++ {
		benchV1()
		benchV2()
		benchQ2()
	}
	g1, d1 := benchV1()
	g2, d2 := benchV2()
	dq2 := benchQ2()
	t.Logf("Bench 64-exp MoE (24,576 tok): GateUp+Quant %.2f -> %.2f ms (%.2fx!) | Down_IQ4NL %.2f -> %.2f ms (%.2fx!) | Down_Q2_0=%.2f ms | Total %.2f -> %.2f ms (%.2fx FASTER!)",
		g1, g2, g1/g2, d1, d2, d1/d2, dq2, g1+d1, g2+d2, (g1+d1)/(g2+d2))

	// 3b. Verify & Benchmark M_tile=256 (localX=512, 4 threads/weight-row) GateUpS8V2 & DownS8V2!
	for _, gSpec := range []struct {
		name  string
		gType gguf.TensorType
		qBlk  int
	}{
		{"FusedMoEGuS8V2M256_IQ2_S_32", gguf.TypeIQ2_S, 32},
		{"FusedMoEGuS8V2M256_IQ2_S_64", gguf.TypeIQ2_S, 64},
		{"FusedMoEGuS8V2M256_IQ2_XXS_32", gguf.TypeIQ2_XXS, 32},
		{"FusedMoEGuS8V2M256_IQ2_XXS_64", gguf.TypeIQ2_XXS, 64},
		{"FusedMoEGuS8V2M256_Q2_0_32", gguf.TypeQ2_0, 32},
		{"FusedMoEGuS8V2M256_Q2_0_64", gguf.TypeQ2_0, 64},
	} {
		spv := GroupedFusedMoEGateUpS8V2M256Shader(gSpec.gType, gSpec.qBlk)
		validateSPIRVIfToolAvailable(t, gSpec.name, spv)
		pp, err := ctx.CreateComputePipeline(spv, v2Sz, 32)
		if err != nil {
			t.Fatalf("compile %s: %v", gSpec.name, err)
		}
		logStats(gSpec.name, pp)
		ctx.DestroyComputePipeline(pp)
	}
	guM256SPV := GroupedFusedMoEGateUpS8V2M256Shader(gguf.TypeIQ2_S, 32)
	guM256, err := ctx.CreateComputePipeline(guM256SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile FusedMoEGuS8V2M256: %v", err)
	}
	defer ctx.DestroyComputePipeline(guM256)

	dnNLM256SPV := GroupedFusedMoEDownS8V2M256Shader(gguf.TypeIQ4_NL)
	validateSPIRVIfToolAvailable(t, "FusedMoEDnS8V2M256_IQ4_NL", dnNLM256SPV)
	dnNLM256, err := ctx.CreateComputePipeline(dnNLM256SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile FusedMoEDnS8V2M256_IQ4_NL: %v", err)
	}
	defer ctx.DestroyComputePipeline(dnNLM256)
	logStats("FusedMoEDnS8V2M256_IQ4_NL", dnNLM256)

	dnQ2M256SPV := GroupedFusedMoEDownS8V2M256Shader(gguf.TypeQ2_0)
	validateSPIRVIfToolAvailable(t, "FusedMoEDnS8V2M256_Q2_0", dnQ2M256SPV)
	dnQ2M256, err := ctx.CreateComputePipeline(dnQ2M256SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile FusedMoEDnS8V2M256_Q2_0: %v", err)
	}
	defer ctx.DestroyComputePipeline(dnQ2M256)
	logStats("FusedMoEDnS8V2M256_Q2_0", dnQ2M256)

	// Accuracy check on M=160 tokens (1 partial M256 tile!) for GateUp, Down_IQ4_NL, and Down_Q2_0!
	tmM256Acc := mkHost(2 * 4)
	defer ctx.DestroyBuffer(tmM256Acc)
	unsafe.Slice((*uint32)(tmM256Acc.Mapped), 2)[0] = 0
	unsafe.Slice((*uint32)(tmM256Acc.Mapped), 2)[1] = 0
	hidS8M256B := mkHost(M * N)
	hidScM256B := mkHost(M * (N / 32) * 4)
	outNLM256B := mkHost(M * D * 2)
	outQ2RefB := mkHost(M * D * 2)
	outQ2M256B := mkHost(M * D * 2)
	defer func() {
		for _, b := range []*vk.Buffer{hidS8M256B, hidScM256B, outNLM256B, outQ2RefB, outQ2M256B} {
			ctx.DestroyBuffer(b)
		}
	}()
	pcGM256 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tmM256Acc.BDA, XS8Addr: xS8B.BDA, XScAddr: xScB.BDA, BucketIdx: bktB.BDA, OutAddr: hidS8M256B.BDA, OutScAddr: hidScM256B.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: 1}
	pcDNLM256 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tmM256Acc.BDA, XS8Addr: hidS8V2B.BDA, XScAddr: hidScV2B.BDA, OutAddr: outNLM256B.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: 1}
	pcDQ2Ref := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidS8V2B.BDA, XScAddr: hidScV2B.BDA, OutAddr: outQ2RefB.BDA, N: D, K: N, TotalMTiles: 2}
	pcDQ2M256 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tmM256Acc.BDA, XS8Addr: hidS8V2B.BDA, XScAddr: hidScV2B.BDA, OutAddr: outQ2M256B.BDA, N: D, K: N, TotalMTiles: 1}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, guM256, unsafe.Pointer(&pcGM256), v2Sz, N/64, 1, 1)
	ctx.CmdBindDispatch(cb, dnNLM256, unsafe.Pointer(&pcDNLM256), v2Sz, D/128, 1, 1)
	ctx.CmdBindDispatch(cb, dnQ2V2, unsafe.Pointer(&pcDQ2Ref), v2Sz, D/128, 2, 1)
	ctx.CmdBindDispatch(cb, dnQ2M256, unsafe.Pointer(&pcDQ2M256), v2Sz, D/128, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	s8Ref := unsafe.Slice((*int8)(hidS8V2B.Mapped), M*N)
	s8New := unsafe.Slice((*int8)(hidS8M256B.Mapped), M*N)
	scRef := unsafe.Slice((*float32)(hidScV2B.Mapped), M*(N/32))
	scNew := unsafe.Slice((*float32)(hidScM256B.Mapped), M*(N/32))
	var dotM, n1M, n2M float64
	for r := 0; r < M; r++ {
		for c := 0; c < N; c++ {
			a := float64(s8Ref[r*N+c]) * float64(scRef[r*(N/32)+c/32])
			b := float64(s8New[r*N+c]) * float64(scNew[r*(N/32)+c/32])
			dotM += a * b
			n1M += a * a
			n2M += b * b
		}
	}
	cosM256 := dotM / (math.Sqrt(n1M) * math.Sqrt(n2M))
	t.Logf("GateUpV2 M256 vs M128 (T=%d): cos=%.7f", M, cosM256)
	if cosM256 < 0.999999 {
		t.Fatalf("GateUpV2 M256 mismatch: cos=%.7f", cosM256)
	}
	checkF16Exact := func(label string, refB, newB *vk.Buffer) {
		rS := unsafe.Slice((*uint16)(refB.Mapped), M*D)
		nS := unsafe.Slice((*uint16)(newB.Mapped), M*D)
		mism := 0
		for i := range rS {
			if rS[i] != nS[i] {
				mism++
			}
		}
		t.Logf("%s M256 vs M128 (T=%d): exactDiff=%d/%d", label, M, mism, len(rS))
		if mism > 0 {
			t.Fatalf("%s M256 mismatch: %d/%d", label, mism, len(rS))
		}
	}
	checkF16Exact("Down_IQ4_NL", outV2F16B, outNLM256B)
	checkF16Exact("Down_Q2_0", outQ2RefB, outQ2M256B)

	// Speed check on 64 experts x 512 tok/exp = 32,768 tok (256 M128 tiles vs 128 M256 tiles!)
	const m256TokPerExp = 512
	const m256TotTok = nExp * m256TokPerExp
	dJobs512 := mkHost(nExp * 48)
	dTm128 := mkHost(nExp * (m256TokPerExp / 128) * 8)
	dTm256 := mkHost(nExp * (m256TokPerExp / 256) * 8)
	dBkt512 := mkHost(m256TotTok * 4)
	dHidS8512 := allocDev(m256TotTok * N)
	dHidSc512 := allocDev(m256TotTok * (N / 32) * 4)
	dOut512 := allocDev(m256TotTok * D * 2)
	defer func() {
		for _, b := range []*vk.Buffer{dJobs512, dTm128, dTm256, dBkt512, dHidS8512, dHidSc512, dOut512} {
			ctx.DestroyBuffer(b)
		}
	}()
	bk512 := unsafe.Slice((*uint32)(dBkt512.Mapped), m256TotTok)
	for i := range bk512 {
		bk512[i] = uint32((i * 13) % 18432)
	}
	jb512 := unsafe.Slice((*MoEGroupJob)(dJobs512.Mapped), nExp)
	t128S := unsafe.Slice((*uint32)(dTm128.Mapped), nExp*(m256TokPerExp/128)*2)
	t256S := unsafe.Slice((*uint32)(dTm256.Mapped), nExp*(m256TokPerExp/256)*2)
	i128, i256 := 0, 0
	for e := 0; e < nExp; e++ {
		jb512[e] = MoEGroupJob{
			BDAGate: dGate.BDA + uint64(e*N*(K/256)*82),
			BDAUp:   dUp.BDA + uint64(e*N*(K/256)*82),
			BDADown: dDown.BDA + uint64(e*D*(N/32)*18),
			TokOff:  uint32(e * m256TokPerExp), TokCnt: m256TokPerExp, OutOff: uint32(e * m256TokPerExp),
		}
		for m := 0; m < m256TokPerExp; m += 128 {
			t128S[i128*2], t128S[i128*2+1] = uint32(e), uint32(m)
			i128++
		}
		for m := 0; m < m256TokPerExp; m += 256 {
			t256S[i256*2], t256S[i256*2+1] = uint32(e), uint32(m)
			i256++
		}
	}
	pcB128 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs512.BDA, TileMapAddr: dTm128.BDA, XS8Addr: dXS8.BDA, XScAddr: dXSc.BDA, BucketIdx: dBkt512.BDA, OutAddr: dHidS8512.BDA, OutScAddr: dHidSc512.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: uint32(i128)}
	pcB256 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs512.BDA, TileMapAddr: dTm256.BDA, XS8Addr: dXS8.BDA, XScAddr: dXSc.BDA, BucketIdx: dBkt512.BDA, OutAddr: dHidS8512.BDA, OutScAddr: dHidSc512.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: uint32(i256)}
	pcD128 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs512.BDA, TileMapAddr: dTm128.BDA, XS8Addr: dHidS8512.BDA, XScAddr: dHidSc512.BDA, OutAddr: dOut512.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: uint32(i128)}
	pcD256 := GroupedFusedMoEV2PushConst{JobsAddr: dJobs512.BDA, TileMapAddr: dTm256.BDA, XS8Addr: dHidS8512.BDA, XScAddr: dHidSc512.BDA, OutAddr: dOut512.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: uint32(i256)}
	runKernel := func(p *vk.ComputePipeline, pc *GroupedFusedMoEV2PushConst, gx uint32) float64 {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, p, unsafe.Pointer(pc), v2Sz, gx, pc.TotalMTiles, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 2)
		return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	}
	for i := 0; i < 4; i++ {
		runKernel(guV2, &pcB128, N/64)
		runKernel(guM256, &pcB256, N/64)
		runKernel(dnV2, &pcD128, D/128)
		runKernel(dnNLM256, &pcD256, D/128)
		runKernel(dnQ2V2, &pcD128, D/128)
		runKernel(dnQ2M256, &pcD256, D/128)
	}
	msGU128, msGU256 := runKernel(guV2, &pcB128, N/64), runKernel(guM256, &pcB256, N/64)
	msNL128, msNL256 := runKernel(dnV2, &pcD128, D/128), runKernel(dnNLM256, &pcD256, D/128)
	msQ2128, msQ2256 := runKernel(dnQ2V2, &pcD128, D/128), runKernel(dnQ2M256, &pcD256, D/128)
	t.Logf("Bench 64-exp (32,768 tok): GateUp %.2f -> %.2f ms (%.2fx) | Down_IQ4NL %.2f -> %.2f ms (%.2fx) | Down_Q2_0 %.2f -> %.2f ms (%.2fx)",
		msGU128, msGU256, msGU128/msGU256, msNL128, msNL256, msNL128/msNL256, msQ2128, msQ2256, msQ2128/msQ2256)

	// 3c. Verify & Benchmark Common-Scale 64-elem Down_IQ4_NL (v_mad_u32_u24 SWAR, 1 flush/64 instead of 2)!
	gu64SPV := GroupedFusedMoEGateUpS8V2Shader(gguf.TypeIQ2_S, 64)
	gu64P, err := ctx.CreateComputePipeline(gu64SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile gu64: %v", err)
	}
	defer ctx.DestroyComputePipeline(gu64P)
	dnNL64SPV := GroupedFusedMoEDownS8V2IQ4NL64Shader()
	validateSPIRVIfToolAvailable(t, "FusedMoEDnS8V2_IQ4_NL_64", dnNL64SPV)
	dnNL64P, err := ctx.CreateComputePipeline(dnNL64SPV, v2Sz, 32)
	if err != nil {
		t.Fatalf("compile FusedMoEDnS8V2_IQ4_NL_64: %v", err)
	}
	defer ctx.DestroyComputePipeline(dnNL64P)
	logStats("FusedMoEDnS8V2_IQ4_NL_64", dnNL64P)

	hidS8NL64B := mkHost(M * N)
	hidScNL64B := mkHost(M * (N / 64) * 4)
	outNL64B := mkHost(M * D * 2)
	wrDst64B := mkHost(M * D * 4)
	defer func() {
		for _, b := range []*vk.Buffer{hidS8NL64B, hidScNL64B, outNL64B, wrDst64B} {
			ctx.DestroyBuffer(b)
		}
	}()
	pcG64 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: xS8B.BDA, XScAddr: xScB.BDA, BucketIdx: bktB.BDA, OutAddr: hidS8NL64B.BDA, OutScAddr: hidScNL64B.BDA, LUTAddr: lutGridB.BDA, N: N, K: K, TotalMTiles: 2}
	pcD64 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidS8NL64B.BDA, XScAddr: hidScNL64B.BDA, OutAddr: outNL64B.BDA, LUTAddr: lutNLB.BDA, N: D, K: N, TotalMTiles: 2}
	pcWR64 := MoEWaveReducePushConst{SrcAddr: outNL64B.BDA, DstAddr: wrDst64B.BDA, TokOffAddr: wrTokB.BDA, RowAddr: wrRowB.BDA, WtAddr: wrWtB.BDA, UCount: M, Cols: D}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, gu64P, unsafe.Pointer(&pcG64), v2Sz, N/64, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, dnNL64P, unsafe.Pointer(&pcD64), v2Sz, D/128, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pWRF16, unsafe.Pointer(&pcWR64), uint32(unsafe.Sizeof(pcWR64)), (D+1023)/1024, M, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	o64 := unsafe.Slice((*float32)(wrDst64B.Mapped), M*D)
	var dot64, n164, n264 float64
	for i := range o1 {
		a, b := float64(o1[i]), float64(o64[i])
		dot64 += a * b
		n164 += a * a
		n264 += b * b
	}
	cosNL64 := dot64 / (math.Sqrt(n164) * math.Sqrt(n264))
	t.Logf("MoE V2 IQ4_NL_64 (GateUp64 + Down_IQ4NL_64 common-scale) vs V1: cos=%.7f", cosNL64)
	if cosNL64 < 0.999 {
		t.Fatalf("IQ4_NL_64 accuracy too low: cos=%.7f", cosNL64)
	}
	for i := 0; i < 12; i++ {
		runKernel(guV2, &pcB128, N/64)
		runKernel(gu64P, &pcB128, N/64)
		runKernel(dnV2, &pcD128, D/128)
		runKernel(dnNL64P, &pcD128, D/128)
		runKernel(dnQ2V2, &pcD128, D/128)
	}
	var sumGU32, sumGU64, sumNL32, sumNL64, sumQ2 float64
	const reps = 8
	for i := 0; i < reps; i++ {
		sumGU32 += runKernel(guV2, &pcB128, N/64)
		sumGU64 += runKernel(gu64P, &pcB128, N/64)
		sumNL32 += runKernel(dnV2, &pcD128, D/128)
		sumNL64 += runKernel(dnNL64P, &pcD128, D/128)
		sumQ2 += runKernel(dnQ2V2, &pcD128, D/128)
	}
	t.Logf("Bench 64-exp interleaved (32,768 tok): GateUp32=%.2f -> GateUp64=%.2f ms (%.2fx) | Down_IQ4NL32=%.2f -> Down_IQ4NL64=%.2f ms (%.2fx FASTER!) | Down_Q2_0=%.2f ms",
		sumGU32/reps, sumGU64/reps, sumGU32/sumGU64, sumNL32/reps, sumNL64/reps, sumNL32/sumNL64, sumQ2/reps)

	// 4. Verify DownV2(Q2_0) vs DownV1(Q2_0), DownV2(Q5_0) vs DownV1(Q5_0), GateUpV2(IQ2_XXS) vs GateUpV1(IQ2_XXS),
	//    PrefillQSANormRoPEKV vs QSANormRoPEKVBatch, and QuantizePerRowFP16ToS8 vs QuantizePerRowS8Fast!
	_ = dnQ2V1
	q64P, _ := ctx.CreateComputePipeline(QuantizePerBlock64S8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	defer ctx.DestroyComputePipeline(q64P)
	dnQ5V1, _ := ctx.CreateComputePipeline(GroupedFusedMoEDownS8Shader(gguf.TypeQ5_0), v1Sz, 32)
	defer ctx.DestroyComputePipeline(dnQ5V1)
	dnQ5V2, _ := ctx.CreateComputePipeline(GroupedFusedMoEDownS8V2Shader(gguf.TypeQ5_0), v2Sz, 32)
	defer ctx.DestroyComputePipeline(dnQ5V2)
	guXXSV1, _ := ctx.CreateComputePipeline(GroupedFusedMoEGateUpS8Shader(gguf.TypeIQ2_XXS), v1Sz, 32)
	defer ctx.DestroyComputePipeline(guXXSV1)
	guXXSV2, _ := ctx.CreateComputePipeline(GroupedFusedMoEGateUpS8V2Shader(gguf.TypeIQ2_XXS, 32), v2Sz, 32)
	defer ctx.DestroyComputePipeline(guXXSV2)

	// Q2_0 Down check
	downQ2B := mkHost(D * (N / 64) * 18)
	fillRandBytes(downQ2B, D*(N/64)*18)
	for i := 0; i < D*(N/64); i++ {
		s := unsafe.Slice((*byte)(downQ2B.Mapped), D*(N/64)*18)
		s[i*18] = 0x00
		s[i*18+1] = 0x24
	}
	hidSc64B := mkHost(M * (N / 64) * 4)
	defer func() { ctx.DestroyBuffer(downQ2B); ctx.DestroyBuffer(hidSc64B) }()
	job.BDADown = downQ2B.BDA
	pcQ64 := QuantPushConst{SrcAddr: hidF32B.BDA, DstAddr: hidS8V1B.BDA, ScaleAddr: hidSc64B.BDA, Rows: M, Cols: N}
	pcDQ2_1 := GroupedFusedMoEPushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XFP8Addr: hidS8V1B.BDA, XScaleAddr: hidSc64B.BDA, OutAddr: outV1B.BDA, N: D, K: N, WScale: 1.0, TotalMTiles: 2}
	pcDQ2_2 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidS8V1B.BDA, XScAddr: hidSc64B.BDA, OutAddr: outV2F16B.BDA, N: D, K: N, TotalMTiles: 2}
	clear(unsafe.Slice((*float32)(wrDstB.Mapped), M*D))
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, q64P, unsafe.Pointer(&pcQ64), uint32(unsafe.Sizeof(pcQ64)), N/64, M, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, dnQ2V1, unsafe.Pointer(&pcDQ2_1), v1Sz, D/64, 2, 1)
	ctx.CmdBindDispatch(cb, dnQ2V2, unsafe.Pointer(&pcDQ2_2), v2Sz, D/128, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pWRF16, unsafe.Pointer(&pcWR), uint32(unsafe.Sizeof(pcWR)), (D+1023)/1024, M, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	dot, n1, n2 = 0, 0, 0
	for i := range o1 {
		a, b := float64(o1[i]), float64(o2[i])
		dot += a * b
		n1 += a * a
		n2 += b * b
	}
	t.Logf("DownV2_Q2_0 vs V1: cos=%.7f", dot/(math.Sqrt(n1)*math.Sqrt(n2)))
	if dot/(math.Sqrt(n1)*math.Sqrt(n2)) < 0.9999 {
		t.Fatalf("DownV2_Q2_0 MISMATCH: cos=%.7f", dot/(math.Sqrt(n1)*math.Sqrt(n2)))
	}

	// Q5_0 Down check
	downQ5B := mkHost(D * (N / 32) * 22)
	fillRandBytes(downQ5B, D*(N/32)*22)
	for i := 0; i < D*(N/32); i++ {
		s := unsafe.Slice((*byte)(downQ5B.Mapped), D*(N/32)*22)
		s[i*22] = 0x00
		s[i*22+1] = 0x24
	}
	defer ctx.DestroyBuffer(downQ5B)
	job.BDADown = downQ5B.BDA
	pcDQ5_1 := GroupedFusedMoEPushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XFP8Addr: hidS8V2B.BDA, XScaleAddr: hidScV2B.BDA, OutAddr: outV1B.BDA, N: D, K: N, WScale: 1.0, TotalMTiles: 2}
	pcDQ5_2 := GroupedFusedMoEV2PushConst{JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidS8V2B.BDA, XScAddr: hidScV2B.BDA, OutAddr: outV2F16B.BDA, N: D, K: N, TotalMTiles: 2}
	clear(unsafe.Slice((*float32)(wrDstB.Mapped), M*D))
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, dnQ5V1, unsafe.Pointer(&pcDQ5_1), v1Sz, D/64, 2, 1)
	ctx.CmdBindDispatch(cb, dnQ5V2, unsafe.Pointer(&pcDQ5_2), v2Sz, D/128, 2, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pWRF16, unsafe.Pointer(&pcWR), uint32(unsafe.Sizeof(pcWR)), (D+1023)/1024, M, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	dot, n1, n2 = 0, 0, 0
	for i := range o1 {
		a, b := float64(o1[i]), float64(o2[i])
		dot += a * b
		n1 += a * a
		n2 += b * b
	}
	t.Logf("DownV2_Q5_0 vs V1: cos=%.7f", dot/(math.Sqrt(n1)*math.Sqrt(n2)))
	if dot/(math.Sqrt(n1)*math.Sqrt(n2)) < 0.9999 {
		t.Fatalf("DownV2_Q5_0 MISMATCH: cos=%.7f", dot/(math.Sqrt(n1)*math.Sqrt(n2)))
	}

	// PrefillQSANormRoPEKV vs QSANormRoPEKVBatch check!
	pQOld, _ := ctx.CreateComputePipeline(QSANormRoPEKVBatchShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pQOld)
	pQNew, _ := ctx.CreateComputePipeline(PrefillQSANormRoPEKVShader(), uint32(unsafe.Sizeof(QSANormRoPEKVBatchPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pQNew)
	const qT = 16
	q1B := mkHost(qT * 24 * 512 * 4)
	q2B := mkHost(qT * 24 * 512 * 4)
	kiB := mkHost(qT * 512 * 4)
	viB := mkHost(qT * 512 * 4)
	qnB := mkHost(256 * 4)
	knB := mkHost(256 * 4)
	kc1B := mkHost(qT * 512)
	vc1B := mkHost(qT * 512)
	ks1B := mkHost(qT * 2 * 4)
	vs1B := mkHost(qT * 2 * 4)
	kc2B := mkHost(qT * 512)
	vc2B := mkHost(qT * 512)
	ks2B := mkHost(qT * 2 * 4)
	vs2B := mkHost(qT * 2 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{q1B, q2B, kiB, viB, qnB, knB, kc1B, vc1B, ks1B, vs1B, kc2B, vc2B, ks2B, vs2B} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i, s := 0, unsafe.Slice((*float32)(q1B.Mapped), qT*24*512); i < len(s); i++ {
		v := float32(rng.NormFloat64())
		s[i] = v
		unsafe.Slice((*float32)(q2B.Mapped), qT*24*512)[i] = v
	}
	for i, s := 0, unsafe.Slice((*float32)(kiB.Mapped), qT*512); i < len(s); i++ {
		s[i] = float32(rng.NormFloat64())
		unsafe.Slice((*float32)(viB.Mapped), qT*512)[i] = float32(rng.NormFloat64())
	}
	for i := 0; i < 256; i++ {
		unsafe.Slice((*float32)(qnB.Mapped), 256)[i] = float32(0.5 + rng.Float64())
		unsafe.Slice((*float32)(knB.Mapped), 256)[i] = float32(0.5 + rng.Float64())
	}
	pcOld := QSANormRoPEKVBatchPushConst{QFullAddr: q1B.BDA, KInAddr: kiB.BDA, VInAddr: viB.BDA, QNormWAddr: qnB.BDA, KNormWAddr: knB.BDA, KCacheAddr: kc1B.BDA, VCacheAddr: vc1B.BDA, KScaleAddr: ks1B.BDA, VScaleAddr: vs1B.BDA, BasePos: 7, ResidentCells: qT}
	pcNew := QSANormRoPEKVBatchPushConst{QFullAddr: q2B.BDA, KInAddr: kiB.BDA, VInAddr: viB.BDA, QNormWAddr: qnB.BDA, KNormWAddr: knB.BDA, KCacheAddr: kc2B.BDA, VCacheAddr: vc2B.BDA, KScaleAddr: ks2B.BDA, VScaleAddr: vs2B.BDA, BasePos: 7, ResidentCells: qT}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQOld, unsafe.Pointer(&pcOld), uint32(unsafe.Sizeof(pcOld)), 26, qT, 1)
	ctx.CmdBindDispatch(cb, pQNew, unsafe.Pointer(&pcNew), uint32(unsafe.Sizeof(pcNew)), 4, qT, 1)
	_ = ctx.EndCmd(cb)
	_ = ctx.SubmitAndWait(0, cb)
	maxQDiff := 0.0
	qs1 := unsafe.Slice((*float32)(q1B.Mapped), qT*24*512)
	qs2 := unsafe.Slice((*float32)(q2B.Mapped), qT*24*512)
	for i := range qs1 {
		if d := math.Abs(float64(qs1[i] - qs2[i])); d > maxQDiff {
			maxQDiff = d
		}
	}
	kMism := 0
	for i := 0; i < qT*512; i++ {
		if unsafe.Slice((*int8)(kc1B.Mapped), qT*512)[i] != unsafe.Slice((*int8)(kc2B.Mapped), qT*512)[i] {
			kMism++
		}
		if unsafe.Slice((*int8)(vc1B.Mapped), qT*512)[i] != unsafe.Slice((*int8)(vc2B.Mapped), qT*512)[i] {
			kMism++
		}
	}
	t.Logf("PrefillQSANormRoPEKV vs Batch: maxQDiff=%.2e kvByteMism=%d/%d", maxQDiff, kMism, qT*1024)
	if maxQDiff > 1e-4 || kMism > 8 {
		t.Fatalf("PrefillQSANormRoPEKV MISMATCH: maxQDiff=%.2e kvByteMism=%d", maxQDiff, kMism)
	}
}

func TestPrefillMoEV2TailR9700(t *testing.T) {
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
			t.Logf("RADV Stats %-28s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
			if spill > 0 {
				t.Errorf("%s has %d VGPR spills!", name, spill)
			}
			if code > 32768 {
				t.Errorf("%s CodeB=%d > 32768!", name, code)
			}
			if waves < 8 {
				t.Errorf("%s W/SM=%d < 8!", name, waves)
			}
		}
	}

	pcSz := uint32(unsafe.Sizeof(GroupedFusedMoEV2PushConst{}))
	pGuRef := make(map[string]*vk.ComputePipeline)
	pGuTail := make(map[string]*vk.ComputePipeline)
	for _, tc := range []struct {
		name string
		typ  gguf.TensorType
		q    int
	}{
		{"IQ2_S_32", gguf.TypeIQ2_S, 32},
		{"IQ2_S_64", gguf.TypeIQ2_S, 64},
		{"IQ2_XXS_32", gguf.TypeIQ2_XXS, 32},
		{"IQ2_XXS_64", gguf.TypeIQ2_XXS, 64},
		{"Q2_0_32", gguf.TypeQ2_0, 32},
		{"Q2_0_64", gguf.TypeQ2_0, 64},
	} {
		spvR := GroupedFusedMoEGateUpS8V2Shader(tc.typ, tc.q)
		pR, err := ctx.CreateComputePipeline(spvR, pcSz, 32)
		if err != nil {
			t.Fatalf("compile ref %s: %v", tc.name, err)
		}
		defer ctx.DestroyComputePipeline(pR)
		pGuRef[tc.name] = pR

		spvT := GroupedFusedMoEGateUpS8V2TailShader(tc.typ, tc.q)
		validateSPIRVIfToolAvailable(t, "FusedMoEGuTail_"+tc.name, spvT)
		pT, err := ctx.CreateComputePipeline(spvT, pcSz, 32)
		if err != nil {
			t.Fatalf("compile tail %s: %v", tc.name, err)
		}
		defer ctx.DestroyComputePipeline(pT)
		logStats("FusedMoEGuTail_"+tc.name, pT)
		pGuTail[tc.name] = pT
	}

	pDnRef := make(map[gguf.TensorType]*vk.ComputePipeline)
	pDnTail := make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, tc := range []struct {
		name string
		typ  gguf.TensorType
	}{
		{"IQ4_NL", gguf.TypeIQ4_NL},
		{"Q2_0", gguf.TypeQ2_0},
		{"Q5_0", gguf.TypeQ5_0},
	} {
		pR, err := ctx.CreateComputePipeline(GroupedFusedMoEDownS8V2Shader(tc.typ), pcSz, 32)
		if err != nil {
			t.Fatalf("compile dn ref %s: %v", tc.name, err)
		}
		defer ctx.DestroyComputePipeline(pR)
		pDnRef[tc.typ] = pR

		spvT := GroupedFusedMoEDownS8V2TailShader(tc.typ)
		validateSPIRVIfToolAvailable(t, "FusedMoEDnTail_"+tc.name, spvT)
		pT, err := ctx.CreateComputePipeline(spvT, pcSz, 32)
		if err != nil {
			t.Fatalf("compile dn tail %s: %v", tc.name, err)
		}
		defer ctx.DestroyComputePipeline(pT)
		logStats("FusedMoEDnTail_"+tc.name, pT)
		pDnTail[tc.typ] = pT
	}

	mkHost := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}
	rng := rand.New(rand.NewSource(123))
	const D, F = 2560, 640
	const T = 53 // non-multiple of 16, <= 64!

	lutIQ2S := mkHost(1024 * 8)
	lutIQ2XXS := mkHost(256 * 8)
	lutSgn := mkHost(128)
	lutIQ4 := mkHost(16)
	defer func() {
		for _, b := range []*vk.Buffer{lutIQ2S, lutIQ2XXS, lutSgn, lutIQ4} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i, v := range quant.IQ2SGrid() {
		binary.LittleEndian.PutUint64(unsafe.Slice((*byte)(lutIQ2S.Mapped), 1024*8)[i*8:], v)
	}
	for i, v := range quant.IQ2XXSGrid() {
		binary.LittleEndian.PutUint64(unsafe.Slice((*byte)(lutIQ2XXS.Mapped), 256*8)[i*8:], v)
	}
	copy(unsafe.Slice((*byte)(lutSgn.Mapped), 128), quant.KSignsIQ2XS()[:])
	for i, v := range quant.KValuesIQ4NL() {
		unsafe.Slice((*int8)(lutIQ4.Mapped), 16)[i] = v
	}

	xS8 := mkHost(T * D)
	xSc := mkHost(T * (D / 256) * 4)
	bkt := mkHost(T * 4)
	jobsB := mkHost(48)
	tilesB := mkHost(8)
	wG := mkHost(F * 820)
	wU := mkHost(F * 820)
	wD := mkHost(D * 440)
	hidRef := mkHost(T * F)
	hidTail := mkHost(T * F)
	scRef := mkHost(T * (F / 32) * 4)
	scTail := mkHost(T * (F / 32) * 4)
	outRef := mkHost(T * D * 2)
	outTail := mkHost(T * D * 2)
	defer func() {
		for _, b := range []*vk.Buffer{xS8, xSc, bkt, jobsB, tilesB, wG, wU, wD, hidRef, hidTail, scRef, scTail, outRef, outTail} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i := range unsafe.Slice((*byte)(xS8.Mapped), T*D) {
		unsafe.Slice((*byte)(xS8.Mapped), T*D)[i] = byte(rng.Intn(256))
	}
	for i := range unsafe.Slice((*float32)(xSc.Mapped), T*(D/256)) {
		unsafe.Slice((*float32)(xSc.Mapped), T*(D/256))[i] = 0.01 + float32(rng.Float64()*0.05)
	}
	for i := 0; i < T; i++ {
		unsafe.Slice((*uint32)(bkt.Mapped), T)[i] = uint32(T - 1 - i)
	}
	for i := range unsafe.Slice((*byte)(wG.Mapped), F*820) {
		unsafe.Slice((*byte)(wG.Mapped), F*820)[i] = byte(rng.Intn(256))
		unsafe.Slice((*byte)(wU.Mapped), F*820)[i] = byte(rng.Intn(256))
	}
	// Set clean FP16 scales in wG/wU/wD so no NaN/Inf
	for r := 0; r < F; r++ {
		for b := 0; b < 10; b++ {
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wG.Mapped), F*820)[r*820+b*82:], 0x3400)
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wU.Mapped), F*820)[r*820+b*82:], 0x3400)
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wG.Mapped), F*820)[r*660+b*66:], 0x3400)
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wU.Mapped), F*820)[r*660+b*66:], 0x3400)
		}
		for b := 0; b < 40; b++ {
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wG.Mapped), F*820)[r*720+b*18:], 0x3400)
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wU.Mapped), F*820)[r*720+b*18:], 0x3400)
		}
	}
	for i := range unsafe.Slice((*byte)(wD.Mapped), D*440) {
		unsafe.Slice((*byte)(wD.Mapped), D*440)[i] = byte(rng.Intn(256))
	}
	for r := 0; r < D; r++ {
		for b := 0; b < 20; b++ {
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wD.Mapped), D*440)[r*360+b*18:], 0x3400)
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wD.Mapped), D*440)[r*440+b*22:], 0x3400)
		}
		for b := 0; b < 10; b++ {
			binary.LittleEndian.PutUint16(unsafe.Slice((*byte)(wD.Mapped), D*440)[r*180+b*18:], 0x3400)
		}
	}
	unsafe.Slice((*MoEGroupJob)(jobsB.Mapped), 1)[0] = MoEGroupJob{
		BDAGate: wG.BDA, BDAUp: wU.BDA, BDADown: wD.BDA,
		TokOff: 0, TokCnt: T, OutOff: 0,
	}
	unsafe.Slice((*uint32)(tilesB.Mapped), 2)[0] = 0
	unsafe.Slice((*uint32)(tilesB.Mapped), 2)[1] = 0

	// 1. Verify bit-exact GateUp Tail vs Ref across all 6 variants
	for _, tc := range []struct {
		name      string
		l1, l2    uint64
		q         int
	}{
		{"IQ2_S_32", lutIQ2S.BDA, 0, 32},
		{"IQ2_S_64", lutIQ2S.BDA, 0, 64},
		{"IQ2_XXS_32", lutIQ2XXS.BDA, lutSgn.BDA, 32},
		{"IQ2_XXS_64", lutIQ2XXS.BDA, lutSgn.BDA, 64},
		{"Q2_0_32", 0, 0, 32},
		{"Q2_0_64", 0, 0, 64},
	} {
		pcR := GroupedFusedMoEV2PushConst{
			JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: xS8.BDA, XScAddr: xSc.BDA,
			BucketIdx: bkt.BDA, OutAddr: hidRef.BDA, OutScAddr: scRef.BDA, LUTAddr: tc.l1, LUT2Addr: tc.l2,
			N: F, K: D, TotalMTiles: 1,
		}
		pcT := pcR
		pcT.OutAddr = hidTail.BDA
		pcT.OutScAddr = scTail.BDA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pGuRef[tc.name], unsafe.Pointer(&pcR), pcSz, F/64, 1, 1)
		ctx.CmdBindDispatch(cb, pGuTail[tc.name], unsafe.Pointer(&pcT), pcSz, F/128, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		s1 := unsafe.Slice((*int8)(hidRef.Mapped), T*F)
		s2 := unsafe.Slice((*int8)(hidTail.Mapped), T*F)
		mism := 0
		for i := range s1 {
			if s1[i] != s2[i] {
				mism++
			}
		}
		nSc := T * (F / tc.q)
		sc1 := unsafe.Slice((*float32)(scRef.Mapped), nSc)
		sc2 := unsafe.Slice((*float32)(scTail.Mapped), nSc)
		scMism := 0
		for i := 0; i < nSc; i++ {
			if math.Abs(float64(sc1[i]-sc2[i])) > 1e-6 {
				scMism++
			}
		}
		t.Logf("GateUpTail %-10s vs M128 (T=%d): s8Mism=%d/%d scMism=%d/%d", tc.name, T, mism, T*F, scMism, nSc)
		if mism > 0 || scMism > 0 {
			t.Fatalf("GateUpTail %s MISMATCH!", tc.name)
		}
	}

	// 2. Verify bit-exact Down Tail vs Ref across all 3 variants
	for _, tc := range []struct {
		name string
		typ  gguf.TensorType
		l1   uint64
		q    int
	}{
		{"IQ4_NL", gguf.TypeIQ4_NL, lutIQ4.BDA, 32},
		{"Q2_0", gguf.TypeQ2_0, 0, 64},
		{"Q5_0", gguf.TypeQ5_0, 0, 32},
	} {
		// Populate hidRef + scRef with valid random S8 & scales
		for i := range unsafe.Slice((*byte)(hidRef.Mapped), T*F) {
			unsafe.Slice((*byte)(hidRef.Mapped), T*F)[i] = byte(rng.Intn(256))
		}
		for i := range unsafe.Slice((*float32)(scRef.Mapped), T*(F/tc.q)) {
			unsafe.Slice((*float32)(scRef.Mapped), T*(F/tc.q))[i] = 0.01 + float32(rng.Float64()*0.05)
		}
		pcR := GroupedFusedMoEV2PushConst{
			JobsAddr: jobsB.BDA, TileMapAddr: tilesB.BDA, XS8Addr: hidRef.BDA, XScAddr: scRef.BDA,
			OutAddr: outRef.BDA, LUTAddr: tc.l1, N: D, K: F, TotalMTiles: 1,
		}
		pcT := pcR
		pcT.OutAddr = outTail.BDA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pDnRef[tc.typ], unsafe.Pointer(&pcR), pcSz, D/128, 1, 1)
		ctx.CmdBindDispatch(cb, pDnTail[tc.typ], unsafe.Pointer(&pcT), pcSz, D/MoEDownTailNTile(tc.typ), 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		o1 := unsafe.Slice((*uint16)(outRef.Mapped), T*D)
		o2 := unsafe.Slice((*uint16)(outTail.Mapped), T*D)
		mism := 0
		for i := range o1 {
			if o1[i] != o2[i] {
				mism++
			}
		}
		t.Logf("DownTail %-6s vs M128 (T=%d): exactDiff=%d/%d", tc.name, T, mism, T*D)
		if mism > 0 {
			t.Fatalf("DownTail %s MISMATCH!", tc.name)
		}
	}

	// 3. Interleaved speed benchmark: 256 tail experts x 48 tokens (realistic 16K prefill tail workload!)
	allocDev := func(n uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(n, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const nExp, tokPerExp = 256, 48
	const totTok = nExp * tokPerExp
	dX := allocDev(16384 * D)
	dXSc := allocDev(16384 * 10 * 4)
	dW := allocDev(nExp * F * 820)
	dWD := allocDev(nExp * D * 360)
	dHid := allocDev(totTok * F)
	dHidSc := allocDev(totTok * (F / 32) * 4)
	dOut := allocDev(totTok * D * 2)
	bktB := mkHost(totTok * 4)
	jB := mkHost(nExp * 48)
	tB := mkHost(nExp * 8)
	defer func() {
		for _, b := range []*vk.Buffer{dX, dXSc, dW, dWD, dHid, dHidSc, dOut, bktB, jB, tB} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i := 0; i < totTok; i++ {
		unsafe.Slice((*uint32)(bktB.Mapped), totTok)[i] = uint32((i * 131) % 16384)
	}
	js := unsafe.Slice((*MoEGroupJob)(jB.Mapped), nExp)
	ts := unsafe.Slice((*uint32)(tB.Mapped), nExp*2)
	for e := 0; e < nExp; e++ {
		js[e] = MoEGroupJob{
			BDAGate: dW.BDA + uint64(e)*F*820,
			BDAUp:   dW.BDA + uint64((e+1)%nExp)*F*820,
			BDADown: dWD.BDA + uint64(e)*D*360,
			TokOff:  uint32(e * tokPerExp),
			TokCnt:  tokPerExp,
			OutOff:  uint32(e * tokPerExp),
		}
		ts[e*2+0] = uint32(e)
		ts[e*2+1] = 0
	}
	qp, _ := ctx.CreateTimestampPool(4)
	defer ctx.DestroyQueryPool(qp)
	bench := func(p *vk.ComputePipeline, pc GroupedFusedMoEV2PushConst, gx, gy uint32) float64 {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), pcSz, gx, gy, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		qv, _ := ctx.GetTimestamps(qp, 0, 2)
		return float64(qv[1]-qv[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	}
	pcGU := GroupedFusedMoEV2PushConst{
		JobsAddr: jB.BDA, TileMapAddr: tB.BDA, XS8Addr: dX.BDA, XScAddr: dXSc.BDA,
		BucketIdx: bktB.BDA, OutAddr: dHid.BDA, OutScAddr: dHidSc.BDA, LUTAddr: lutIQ2S.BDA,
		N: F, K: D, TotalMTiles: nExp,
	}
	pcDn := GroupedFusedMoEV2PushConst{
		JobsAddr: jB.BDA, TileMapAddr: tB.BDA, XS8Addr: dHid.BDA, XScAddr: dHidSc.BDA,
		OutAddr: dOut.BDA, LUTAddr: lutIQ4.BDA, N: D, K: F, TotalMTiles: nExp,
	}
	var guR, guT, dnIR, dnIT, dnQR, dnQT float64
	const iters = 6
	for i := 0; i < iters+2; i++ {
		a := bench(pGuRef["IQ2_S_32"], pcGU, F/64, nExp)
		b := bench(pGuTail["IQ2_S_32"], pcGU, F/128, nExp)
		c := bench(pDnRef[gguf.TypeIQ4_NL], pcDn, D/128, nExp)
		d := bench(pDnTail[gguf.TypeIQ4_NL], pcDn, D/MoEDownTailNTile(gguf.TypeIQ4_NL), nExp)
		e := bench(pDnRef[gguf.TypeQ2_0], pcDn, D/128, nExp)
		f := bench(pDnTail[gguf.TypeQ2_0], pcDn, D/MoEDownTailNTile(gguf.TypeQ2_0), nExp)
		if i >= 2 {
			guR += a; guT += b; dnIR += c; dnIT += d; dnQR += e; dnQT += f
		}
	}
	t.Logf("Bench 256 tail exp x %d tok (avg %d): GU_IQ2S %.3f -> %.3f ms (%.2fx!) | Dn_IQ4NL %.3f -> %.3f ms (%.2fx!) | Dn_Q2_0 %.3f -> %.3f ms (%.2fx!)",
		tokPerExp, iters,
		guR/iters, guT/iters, guR/guT,
		dnIR/iters, dnIT/iters, dnIR/dnIT,
		dnQR/iters, dnQT/iters, dnQR/dnQT)
}

func TestPrefillPLER9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	pcSz := uint32(unsafe.Sizeof(PLEBatchPushConst{}))
	prepSPV := PrefillPLEPrepShader()
	validateSPIRVIfToolAvailable(t, "PrefillPLEPrep", prepSPV)
	convSPV := PrefillPLEConvAddShader()
	validateSPIRVIfToolAvailable(t, "PrefillPLEConvAdd", convSPV)

	pPrep, err := ctx.CreateComputePipeline(prepSPV, pcSz, 32)
	if err != nil {
		t.Fatalf("compile PrefillPLEPrep: %v", err)
	}
	defer ctx.DestroyComputePipeline(pPrep)
	pConv, err := ctx.CreateComputePipeline(convSPV, pcSz, 32)
	if err != nil {
		t.Fatalf("compile PrefillPLEConvAdd: %v", err)
	}
	defer ctx.DestroyComputePipeline(pConv)
	pRef, _ := ctx.CreateComputePipeline(PLEApplyBatchShader(), pcSz, 32)
	defer ctx.DestroyComputePipeline(pRef)
	pCommit, _ := ctx.CreateComputePipeline(PLECommitShader(), pcSz, 32)
	defer ctx.DestroyComputePipeline(pCommit)

	mk := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	const T = 37
	const HCD = 10240
	const D = 2560
	rRef := mk(T * HCD)
	rFast := mk(T * HCD)
	keyB := mk(T * HCD)
	valB := mk(T * D)
	nKeyB := mk(HCD)
	nQB := mk(HCD)
	nConvB := mk(HCD)
	convWB := mk(HCD * 4)
	histRef := mk(9 * HCD)
	histFast := mk(9 * HCD)
	pendRef := mk(16 * HCD)
	pendFast := mk(T * HCD)
	defer func() {
		for _, b := range []*vk.Buffer{rRef, rFast, keyB, valB, nKeyB, nQB, nConvB, convWB, histRef, histFast, pendRef, pendFast} {
			ctx.DestroyBuffer(b)
		}
	}()

	rng := rand.New(rand.NewSource(77))
	fill := func(b *vk.Buffer, n int) {
		s := unsafe.Slice((*float32)(b.Mapped), n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.5)
		}
	}
	fill(rRef, T*HCD)
	copy(unsafe.Slice((*float32)(rFast.Mapped), T*HCD), unsafe.Slice((*float32)(rRef.Mapped), T*HCD))
	fill(keyB, T*HCD)
	fill(valB, T*D)
	fill(nKeyB, HCD)
	fill(nQB, HCD)
	fill(nConvB, HCD)
	fill(convWB, HCD*4)
	fill(histRef, 9*HCD)
	copy(unsafe.Slice((*float32)(histFast.Mapped), 9*HCD), unsafe.Slice((*float32)(histRef.Mapped), 9*HCD))

	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	for tOff := 0; tOff < T; tOff += 16 {
		bt := T - tOff
		if bt > 16 {
			bt = 16
		}
		pc := PLEBatchPushConst{
			RAddr: rRef.BDA + uint64(tOff*HCD*4), KeyAddr: keyB.BDA + uint64(tOff*HCD*4), ValAddr: valB.BDA + uint64(tOff*D*4),
			NormKeyAddr: nKeyB.BDA, NormQAddr: nQB.BDA, NormConvAddr: nConvB.BDA, ConvWAddr: convWB.BDA,
			HistAddr: histRef.BDA, PendingAddr: pendRef.BDA, BatchT: uint32(bt),
		}
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pc), pcSz, 4, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pCommit, unsafe.Pointer(&pc), pcSz, HCD/128, 1, 1)
		ctx.CmdBarrierCompute(cb)
	}
	pcFast := PLEBatchPushConst{
		RAddr: rFast.BDA, KeyAddr: keyB.BDA, ValAddr: valB.BDA,
		NormKeyAddr: nKeyB.BDA, NormQAddr: nQB.BDA, NormConvAddr: nConvB.BDA, ConvWAddr: convWB.BDA,
		HistAddr: histFast.BDA, PendingAddr: pendFast.BDA, BatchT: T,
	}
	ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcFast), pcSz, 4, T, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pConv, unsafe.Pointer(&pcFast), pcSz, HCD/128, T, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pCommit, unsafe.Pointer(&pcFast), pcSz, HCD/128, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	maxR := 0.0
	aR := unsafe.Slice((*float32)(rRef.Mapped), T*HCD)
	bR := unsafe.Slice((*float32)(rFast.Mapped), T*HCD)
	for i := range aR {
		if d := math.Abs(float64(aR[i] - bR[i])); d > maxR {
			maxR = d
		}
	}
	maxH := 0.0
	aH := unsafe.Slice((*float32)(histRef.Mapped), 9*HCD)
	bH := unsafe.Slice((*float32)(histFast.Mapped), 9*HCD)
	for i := range aH {
		if d := math.Abs(float64(aH[i] - bH[i])); d > maxH {
			maxH = d
		}
	}
	t.Logf("Parallel PLE vs serial PLEApplyBatch (T=%d): maxRDiff=%.2e maxHistDiff=%.2e", T, maxR, maxH)
	if maxR > 1e-5 || maxH > 1e-5 {
		t.Fatalf("PLE mismatch: maxR=%.2e maxH=%.2e", maxR, maxH)
	}
}

func TestCoopMatrixExtractLayoutR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	// Build a tiny shader that loads 16x16 S32 [r*100+c] via CoopMatrixLoadKHR and extracts e=0..7 via OpCompositeExtract!
	kb := NewKernelBuilder(32, []uint32{PCTypeU64, PCTypeU64}, []uint32{0, 8}, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")
	c16 := kb.M.ConstantU32(kb.TU32, 16)
	cUseAcc := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	tMatS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseAcc)
	smem, ptrS := kb.DeclareWorkgroupU32(256)
	kb.BeginMain(32)
	lane := kb.SubLane()
	inBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	for e := uint32(0); e < 8; e++ {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
		kb.StoreSharedU32(smem, ptrS, idx, kb.LoadU32(inBuf, idx))
	}
	kb.WorkgroupBarrier()
	ptr0 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrS, ptr0, smem, kb.C0)
	mat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, tMatS32, mat, ptr0, cRowMajor, c16)
	for e := uint32(0); e < 8; e++ {
		v := kb.Extract(kb.TS32, mat, e)
		kb.StoreU32(outBuf, kb.IAdd(kb.IMul(lane, kb.C8), kb.M.ConstantU32(kb.TU32, e)), kb.BitcastU32(v))
	}
	spv := kb.EndMain()
	validateSPIRVIfToolAvailable(t, "CoopExtractProbe", spv)
	pipe, err := ctx.CreateComputePipeline(spv, 16, 32)
	if err != nil {
		t.Fatalf("compile probe: %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	inB, _ := ctx.CreateBuffer(256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	outB, _ := ctx.CreateBuffer(256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	_, _ = ctx.MapBuffer(inB)
	_, _ = ctx.MapBuffer(outB)
	defer func() { ctx.DestroyBuffer(inB); ctx.DestroyBuffer(outB) }()
	inS := unsafe.Slice((*uint32)(inB.Mapped), 256)
	for r := 0; r < 16; r++ {
		for c := 0; c < 16; c++ {
			inS[r*16+c] = uint32(r*100 + c)
		}
	}
	pc := [2]uint64{inB.BDA, outB.BDA}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), 16, 1, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	outS := unsafe.Slice((*uint32)(outB.Mapped), 256)
	for _, lane := range []int{0, 1, 15, 16, 17, 31} {
		t.Logf("lane=%2d: %v", lane, outS[lane*8:(lane+1)*8])
	}
}
