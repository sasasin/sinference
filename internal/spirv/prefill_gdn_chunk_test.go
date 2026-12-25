package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillGDNChunkR9700(t *testing.T) {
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

	pScanRef, err := ctx.CreateComputePipeline(PrefillGDNScanShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile PrefillGDNScan: %v", err)
	}
	defer ctx.DestroyComputePipeline(pScanRef)
	pNormRef, err := ctx.CreateComputePipeline(PrefillGDNOutNormShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile PrefillGDNOutNorm: %v", err)
	}
	defer ctx.DestroyComputePipeline(pNormRef)

	prepSPV := GDNChunkPrepShader()
	validateSPIRVIfToolAvailable(t, "GDNChunkPrep", prepSPV)
	pPrep, err := ctx.CreateComputePipeline(prepSPV, uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GDNChunkPrep: %v", err)
	}
	defer ctx.DestroyComputePipeline(pPrep)
	logStats("GDNChunkPrep", pPrep)

	stSPV := GDNChunkStateShader()
	validateSPIRVIfToolAvailable(t, "GDNChunkState", stSPV)
	pState, err := ctx.CreateComputePipeline(stSPV, uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GDNChunkState: %v", err)
	}
	defer ctx.DestroyComputePipeline(pState)
	logStats("GDNChunkState", pState)

	outSPV := GDNChunkOutNormShader()
	validateSPIRVIfToolAvailable(t, "GDNChunkOutNorm", outSPV)
	pOut, err := ctx.CreateComputePipeline(outSPV, uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GDNChunkOutNorm: %v", err)
	}
	defer ctx.DestroyComputePipeline(pOut)
	logStats("GDNChunkOutNorm", pOut)

	pPrepF16, _ := ctx.CreateComputePipeline(GDNChunkPrepF16Shader(), uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pPrepF16)
	logStats("GDNChunkPrepF16", pPrepF16)
	pStateF16, _ := ctx.CreateComputePipeline(GDNChunkStateF16Shader(), uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pStateF16)
	logStats("GDNChunkStateF16", pStateF16)
	pOutF16, _ := ctx.CreateComputePipeline(GDNChunkOutNormF16Shader(), uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	defer ctx.DestroyComputePipeline(pOutF16)
	logStats("GDNChunkOutNormF16", pOutF16)

	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	// 1. Verify exact agreement (including fused RMSNorm * sigmoid(Z)!) vs PrefillGDNScan + PrefillGDNOutNorm!
	for _, tc := range []struct {
		name string
		T    int
	}{
		{"T40_Partial1Chunk", 40},
		{"T256_4Chunks", 256},
		{"T500_NonAligned8Chunks", 500},
	} {
		t.Run(tc.name, func(t *testing.T) {
			T := tc.T
			nChunks := (T + 63) / 64
			rng := rand.New(rand.NewSource(int64(100 + T)))
			qkvB := mkHost(T * 10240 * 4)
			zRefB := mkHost(T * 6144 * 4)
			zChkB := mkHost(T * 6144 * 4)
			nwB := mkHost(128 * 4)
			alphaRefB := mkHost(T * 48 * 4)
			alphaChkB := mkHost(T * 48 * 4)
			betaB := mkHost(T * 48 * 4)
			dtBiasB := mkHost(48 * 4)
			ssmAB := mkHost(48 * 4)
			stRefB := mkHost(48 * 128 * 128 * 4)
			stChkB := mkHost(48 * 128 * 128 * 4)
			outRefB := mkHost(T * 6144 * 4)
			wB := mkHost(48 * nChunks * 64 * 128 * 2)
			uB := mkHost(48 * nChunks * 64 * 128 * 2)
			sHistB := mkHost(48 * nChunks * 128 * 128 * 2)
			defer func() {
				for _, b := range []*vk.Buffer{qkvB, zRefB, zChkB, nwB, alphaRefB, alphaChkB, betaB, dtBiasB, ssmAB, stRefB, stChkB, outRefB, wB, uB, sHistB} {
					ctx.DestroyBuffer(b)
				}
			}()

			qkv := unsafe.Slice((*float32)(qkvB.Mapped), T*10240)
			for ti := 0; ti < T; ti++ {
				base := ti * 10240
				for g := 0; g < 16; g++ {
					var nq, nk float64
					for d := 0; d < 128; d++ {
						qv := rng.NormFloat64()
						kv := rng.NormFloat64()
						qkv[base+g*128+d] = float32(qv)
						qkv[base+2048+g*128+d] = float32(kv)
						nq += qv * qv
						nk += kv * kv
					}
					iq := float32(1.0 / math.Sqrt(nq+1e-6))
					ik := float32(1.0 / math.Sqrt(nk+1e-6))
					for d := 0; d < 128; d++ {
						qkv[base+g*128+d] *= iq
						qkv[base+2048+g*128+d] *= ik
					}
				}
				for d := 0; d < 6144; d++ {
					qkv[base+4096+d] = float32(rng.NormFloat64() * 0.5)
				}
			}
			zR := unsafe.Slice((*float32)(zRefB.Mapped), T*6144)
			zC := unsafe.Slice((*float32)(zChkB.Mapped), T*6144)
			for i := range zR {
				v := float32(rng.NormFloat64())
				zR[i] = v
				zC[i] = v
			}
			nwS := unsafe.Slice((*float32)(nwB.Mapped), 128)
			for i := range nwS {
				nwS[i] = float32(0.8 + rng.Float64()*0.4)
			}
			aR := unsafe.Slice((*float32)(alphaRefB.Mapped), T*48)
			aC := unsafe.Slice((*float32)(alphaChkB.Mapped), T*48)
			bS := unsafe.Slice((*float32)(betaB.Mapped), T*48)
			for i := range aR {
				v := float32(rng.NormFloat64()*1.5 - 1.0)
				aR[i] = v
				aC[i] = v
				bS[i] = float32(rng.NormFloat64()*1.5 - 0.5)
			}
			dtS := unsafe.Slice((*float32)(dtBiasB.Mapped), 48)
			smS := unsafe.Slice((*float32)(ssmAB.Mapped), 48)
			for h := 0; h < 48; h++ {
				dtS[h] = float32(-2.0 + rng.Float64()*2.0)
				smS[h] = float32(-0.05 - rng.Float64()*0.8)
			}
			stR := unsafe.Slice((*float32)(stRefB.Mapped), 48*128*128)
			stC := unsafe.Slice((*float32)(stChkB.Mapped), 48*128*128)
			stInit := make([]float32, len(stR))
			for i := range stR {
				v := float32(rng.NormFloat64() * 0.1)
				stR[i] = v
				stC[i] = v
				stInit[i] = v
			}

			pcRef := GDNRecurrenceBatchPushConst{
				QKVAddr: qkvB.BDA, ZAddr: zRefB.BDA, AlphaAddr: alphaRefB.BDA, BetaAddr: betaB.BDA,
				DtBiasAddr: dtBiasB.BDA, SSMAAdr: ssmAB.BDA, NormWAddr: nwB.BDA,
				StateAddr: stRefB.BDA, OutAddr: outRefB.BDA, BatchT: uint32(T), CommitMode: 1,
			}
			pcChk := GDNChunkPushConst{
				QKVAddr: qkvB.BDA, AlphaAddr: alphaChkB.BDA, BetaAddr: betaB.BDA,
				DtBiasAddr: dtBiasB.BDA, SSMAAddr: ssmAB.BDA, WAddr: wB.BDA, UAddr: uB.BDA,
				StateAddr: stChkB.BDA, StateHistAddr: sHistB.BDA, ZOutAddr: zChkB.BDA, NormWAddr: nwB.BDA,
				T: uint32(T), NChunks: uint32(nChunks),
			}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pScanRef, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), 48, 4, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pNormRef, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), 48, uint32(T), 1)
			ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcChk), uint32(unsafe.Sizeof(pcChk)), 48, uint32(nChunks), 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pState, unsafe.Pointer(&pcChk), uint32(unsafe.Sizeof(pcChk)), 48, 4, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pOut, unsafe.Pointer(&pcChk), uint32(unsafe.Sizeof(pcChk)), 48, uint32(nChunks), 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}

			oR := unsafe.Slice((*float32)(outRefB.Mapped), T*6144)
			check := func(a, b []float32) (maxDiff, cos float64) {
				var dot, n1, n2 float64
				for i := range a {
					x, y := float64(a[i]), float64(b[i])
					if math.IsNaN(y) || math.IsInf(y, 0) {
						t.Fatalf("NaN/Inf at idx %d", i)
					}
					d := math.Abs(x - y)
					if d > maxDiff {
						maxDiff = d
					}
					dot += x * y
					n1 += x * x
					n2 += y * y
				}
				cos = dot / (math.Sqrt(n1) * math.Sqrt(n2))
				return
			}
			maxO, cosO := check(oR, zC)
			maxS, cosS := check(stR, stC)
			t.Logf("%s: fusedOutNorm maxDiff=%.5f cos=%.7f | state maxDiff=%.5f cos=%.7f", tc.name, maxO, cosO, maxS, cosS)
			if cosO < 0.99995 || cosS < 0.99995 {
				t.Fatalf("GDNChunk3Stage mismatch: cosO=%.7f cosS=%.7f maxO=%.5f maxS=%.5f", cosO, cosS, maxO, maxS)
			}

			// Also verify Pad0=5 (F32 QKV + FP16 Z -> FP16 Out, our active Gate-B-exact mode!) against Ref!
			zF16B := mkHost(T * 6144 * 2)
			stF16B := mkHost(48 * 128 * 128 * 4)
			defer func() {
				for _, b := range []*vk.Buffer{zF16B, stF16B} {
					ctx.DestroyBuffer(b)
				}
			}()
			zU16 := unsafe.Slice((*uint16)(zF16B.Mapped), T*6144)
			for i, v := range zR {
				zU16[i] = f32ToF16Bits(v)
			}
			stF16 := unsafe.Slice((*float32)(stF16B.Mapped), 48*128*128)
			copy(stF16, stInit)
			pcF16 := GDNChunkPushConst{
				QKVAddr: qkvB.BDA, AlphaAddr: alphaRefB.BDA, BetaAddr: betaB.BDA,
				DtBiasAddr: dtBiasB.BDA, SSMAAddr: ssmAB.BDA, WAddr: wB.BDA, UAddr: uB.BDA,
				StateAddr: stF16B.BDA, StateHistAddr: sHistB.BDA, ZOutAddr: zF16B.BDA, NormWAddr: nwB.BDA,
				T: uint32(T), NChunks: uint32(nChunks), Pad0: 5,
			}
			// alphaRefB is untouched by pScanRef!
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcF16), uint32(unsafe.Sizeof(pcF16)), 48, uint32(nChunks), 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pState, unsafe.Pointer(&pcF16), uint32(unsafe.Sizeof(pcF16)), 48, 4, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pOut, unsafe.Pointer(&pcF16), uint32(unsafe.Sizeof(pcF16)), 48, uint32(nChunks), 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			outF16U16 := unsafe.Slice((*uint16)(wB.Mapped), T*6144)
			outF16F32 := make([]float32, T*6144)
			for i, h16 := range outF16U16 {
				sign := uint32(h16>>15) << 31
				exp := uint32((h16 >> 10) & 0x1F)
				mant := uint32(h16 & 0x3FF)
				var f32 uint32
				if exp == 0 {
					f32 = sign
				} else if exp == 31 {
					f32 = sign | 0x7F800000 | (mant << 13)
				} else {
					f32 = sign | ((exp + 112) << 23) | (mant << 13)
				}
				outF16F32[i] = math.Float32frombits(f32)
			}
			maxOF, cosOF := check(oR, outF16F32)
			maxSF, cosSF := check(stR, stF16)
			t.Logf("%s [FP16 QKV/Z]: fusedOutNorm maxDiff=%.5f cos=%.7f | state maxDiff=%.5f cos=%.7f", tc.name, maxOF, cosOF, maxSF, cosSF)
			if cosOF < 0.9999 || cosSF < 0.9999 {
				t.Fatalf("GDNChunk3Stage FP16 mismatch: cosOF=%.7f cosSF=%.7f", cosOF, cosSF)
			}
		})
	}

	// 2. Speed benchmark at T=18432 (FULL 18K single layer -> x36 layers! Including fused GDNOutNorm!)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	qp, _ := ctx.CreateTimestampPool(8)
	defer ctx.DestroyQueryPool(qp)

	const bT = 18432
	const bNC = bT / 64
	dQKV := allocDev(bT * 10240 * 4)
	dZ := allocDev(bT * 6144 * 4)
	dNW := allocDev(128 * 4)
	dAlp := allocDev(bT * 48 * 4)
	dBet := allocDev(bT * 48 * 4)
	dDt := allocDev(48 * 4)
	dSm := allocDev(48 * 4)
	dSt := allocDev(48 * 128 * 128 * 4)
	dOut := allocDev(bT * 6144 * 4)
	dW := allocDev(48 * bNC * 64 * 128 * 2)
	dU := allocDev(48 * bNC * 64 * 128 * 2)
	dSH := allocDev(48 * bNC * 128 * 128 * 2)
	defer func() {
		for _, b := range []*vk.Buffer{dQKV, dZ, dNW, dAlp, dBet, dDt, dSm, dSt, dOut, dW, dU, dSH} {
			ctx.DestroyBuffer(b)
		}
	}()
	pcBRef := GDNRecurrenceBatchPushConst{
		QKVAddr: dQKV.BDA, ZAddr: dZ.BDA, AlphaAddr: dAlp.BDA, BetaAddr: dBet.BDA,
		DtBiasAddr: dDt.BDA, SSMAAdr: dSm.BDA, NormWAddr: dNW.BDA,
		StateAddr: dSt.BDA, OutAddr: dOut.BDA, BatchT: bT, CommitMode: 1,
	}
	pcBChk := GDNChunkPushConst{
		QKVAddr: dQKV.BDA, AlphaAddr: dAlp.BDA, BetaAddr: dBet.BDA,
		DtBiasAddr: dDt.BDA, SSMAAddr: dSm.BDA, WAddr: dW.BDA, UAddr: dU.BDA,
		StateAddr: dSt.BDA, StateHistAddr: dSH.BDA, ZOutAddr: dZ.BDA, NormWAddr: dNW.BDA,
		T: bT, NChunks: bNC,
	}
	runRef := func() float64 {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 8)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pScanRef, unsafe.Pointer(&pcBRef), uint32(unsafe.Sizeof(pcBRef)), 48, 4, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pNormRef, unsafe.Pointer(&pcBRef), uint32(unsafe.Sizeof(pcBRef)), 48, bT, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 2)
		return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	}
	runChk := func() (prepMS, stMS, outMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 8)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pPrep, unsafe.Pointer(&pcBChk), uint32(unsafe.Sizeof(pcBChk)), 48, bNC, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pState, unsafe.Pointer(&pcBChk), uint32(unsafe.Sizeof(pcBChk)), 48, 4, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, pOut, unsafe.Pointer(&pcBChk), uint32(unsafe.Sizeof(pcBChk)), 48, bNC, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns, float64(ts[3]-ts[2]) * ns
	}
	runRef()
	refMS := runRef()
	runChk()
	prepMS, stMS, outMS := runChk()
	totMS := prepMS + stMS + outMS
	t.Logf("Bench GDN 18K (T=%d, 1 layer, incl OutNorm): Ref=%.2f ms (36L=%.0f ms) -> ChunkWY3=%.2f ms (Prep=%.2f + State=%.2f + OutNorm=%.2f, 36L=%.0f ms -> %.2fx FASTER!)",
		bT, refMS, refMS*36, totMS, prepMS, stMS, outMS, totMS*36, refMS/totMS)

	pcBF16 := pcBChk
	pcBF16.Pad0 = 3
	runChkF16 := func() (prepMS, stMS, outMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 8)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pPrepF16, unsafe.Pointer(&pcBF16), uint32(unsafe.Sizeof(pcBF16)), 48, bNC, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pStateF16, unsafe.Pointer(&pcBF16), uint32(unsafe.Sizeof(pcBF16)), 48, 4, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, pOutF16, unsafe.Pointer(&pcBF16), uint32(unsafe.Sizeof(pcBF16)), 48, bNC, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns, float64(ts[3]-ts[2]) * ns
	}
	for w := 0; w < 4; w++ {
		runChkF16()
	}
	pF16, sF16, oF16 := runChkF16()
	t.Logf("Bench GDN 18K F16 (Pad0=3, 1L): %.2f ms (Prep=%.2f + StateF16=%.2f + OutNormF16=%.2f, 36L=%.0f ms)",
		pF16+sF16+oF16, pF16, sF16, oF16, (pF16+sF16+oF16)*36)
}

func TestPrefillGDNOutNormS8R9700(t *testing.T) {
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

	s8SPV := GDNChunkOutNormS8Shader()
	validateSPIRVIfToolAvailable(t, "GDNChunkOutNormS8", s8SPV)
	pOutS8, err := ctx.CreateComputePipeline(s8SPV, uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GDNChunkOutNormS8: %v", err)
	}
	defer ctx.DestroyComputePipeline(pOutS8)
	logStats("GDNChunkOutNormS8", pOutS8)

	pOutF16, err := ctx.CreateComputePipeline(GDNChunkOutNormF16Shader(), uint32(unsafe.Sizeof(GDNChunkPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pOutF16)
	logStats("GDNChunkOutNormF16", pOutF16)

	pQuantF16S8, err := ctx.CreateComputePipeline(QuantizePerBlock256FP16ToS8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQuantF16S8)

	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	// 1. Bit-exact parity test on T=150 (3 chunks, non-aligned tail!)
	const T = 150
	const nChunks = (T + 63) / 64
	rng := rand.New(rand.NewSource(42))
	qkvB := mkHost(T * 10240 * 2)
	gB := mkHost(T * 48 * 4)
	uB := mkHost(nChunks * 48 * 64 * 128 * 2)
	sHistB := mkHost(nChunks * 48 * 128 * 128 * 2)
	zB := mkHost(T * 6144 * 4)
	nwB := mkHost(128 * 4)
	outF16B := mkHost(T * 6144 * 2)
	refS8B := mkHost(T * 6144)
	refScB := mkHost(T * 24 * 4)
	outS8B := mkHost(T * 6144)
	outScB := mkHost(T * 24 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{qkvB, gB, uB, sHistB, zB, nwB, outF16B, refS8B, refScB, outS8B, outScB} {
			ctx.DestroyBuffer(b)
		}
	}()
	for i, s := 0, unsafe.Slice((*uint16)(qkvB.Mapped), T*10240); i < len(s); i++ {
		s[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.25))
	}
	for i, s := 0, unsafe.Slice((*float32)(gB.Mapped), T*48); i < len(s); i++ {
		s[i] = -float32(i%64) * 0.02
	}
	for i, s := 0, unsafe.Slice((*uint16)(uB.Mapped), nChunks*48*64*128); i < len(s); i++ {
		s[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.25))
	}
	for i, s := 0, unsafe.Slice((*uint16)(sHistB.Mapped), nChunks*48*128*128); i < len(s); i++ {
		s[i] = f32ToF16Bits(float32(rng.NormFloat64() * 0.15))
	}
	for i, s := 0, unsafe.Slice((*float32)(zB.Mapped), T*6144); i < len(s); i++ {
		s[i] = float32(rng.NormFloat64() * 1.5)
	}
	for i, s := 0, unsafe.Slice((*float32)(nwB.Mapped), 128); i < len(s); i++ {
		s[i] = 0.8 + float32(rng.Float64()*0.4)
	}

	pcRef := GDNChunkPushConst{
		QKVAddr: qkvB.BDA, AlphaAddr: gB.BDA, WAddr: outF16B.BDA, UAddr: uB.BDA,
		StateHistAddr: sHistB.BDA, ZOutAddr: zB.BDA, NormWAddr: nwB.BDA,
		T: T, NChunks: nChunks, Pad0: 3,
	}
	pcQ := QuantPushConst{SrcAddr: outF16B.BDA, DstAddr: refS8B.BDA, ScaleAddr: refScB.BDA, Rows: T, Cols: 6144}
	pcS8 := GDNChunkPushConst{
		QKVAddr: qkvB.BDA, AlphaAddr: gB.BDA, BetaAddr: outScB.BDA, WAddr: outS8B.BDA, UAddr: uB.BDA,
		StateHistAddr: sHistB.BDA, ZOutAddr: zB.BDA, NormWAddr: nwB.BDA,
		T: T, NChunks: nChunks, Pad0: 3,
	}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pOutF16, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), 48, nChunks, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pQuantF16S8, unsafe.Pointer(&pcQ), uint32(unsafe.Sizeof(pcQ)), 24, T, 1)
	ctx.CmdBindDispatch(cb, pOutS8, unsafe.Pointer(&pcS8), uint32(unsafe.Sizeof(pcS8)), 24, nChunks, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	refS8 := unsafe.Slice((*int8)(refS8B.Mapped), T*6144)
	refSc := unsafe.Slice((*float32)(refScB.Mapped), T*24)
	gotS8 := unsafe.Slice((*int8)(outS8B.Mapped), T*6144)
	gotSc := unsafe.Slice((*float32)(outScB.Mapped), T*24)
	maxScDiff := float32(0)
	maxS8Diff := 0
	nDiff := 0
	for i := range refSc {
		d := gotSc[i] - refSc[i]
		if d < 0 {
			d = -d
		}
		if d > maxScDiff {
			maxScDiff = d
		}
	}
	for i := range refS8 {
		d := int(gotS8[i]) - int(refS8[i])
		if d < 0 {
			d = -d
		}
		if d > 0 {
			nDiff++
		}
		if d > maxS8Diff {
			maxS8Diff = d
		}
	}
	t.Logf("GDNChunkOutNormS8 vs OutNormF16+Quant (T=%d): maxScDiff=%g maxS8Diff=%d diffs=%d/%d", T, maxScDiff, maxS8Diff, nDiff, len(refS8))
	if maxScDiff > 1e-6 || maxS8Diff > 0 {
		t.Fatalf("GDNChunkOutNormS8 mismatch: maxScDiff=%g maxS8Diff=%d diffs=%d", maxScDiff, maxS8Diff, nDiff)
	}

	// 2. Speed benchmark at T=16384 (16K x 36 layers!)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const bT = 16384
	const bNC = bT / 64
	dQKV := allocDev(bT * 10240 * 2)
	dG := allocDev(bT * 48 * 4)
	dU := allocDev(bNC * 48 * 64 * 128 * 2)
	dSH := allocDev(bNC * 48 * 128 * 128 * 2)
	dZ := allocDev(bT * 6144 * 4)
	dNW := allocDev(128 * 4)
	dOutF16 := allocDev(bT * 6144 * 2)
	dOutS8 := allocDev(bT * 6144)
	dOutSc := allocDev(bT * 24 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dQKV, dG, dU, dSH, dZ, dNW, dOutF16, dOutS8, dOutSc} {
			ctx.DestroyBuffer(b)
		}
	}()
	qp, _ := ctx.CreateTimestampPool(6)
	defer ctx.DestroyQueryPool(qp)
	pcBRef := GDNChunkPushConst{QKVAddr: dQKV.BDA, AlphaAddr: dG.BDA, WAddr: dOutF16.BDA, UAddr: dU.BDA, StateHistAddr: dSH.BDA, ZOutAddr: dZ.BDA, NormWAddr: dNW.BDA, T: bT, NChunks: bNC, Pad0: 3}
	pcBQ := QuantPushConst{SrcAddr: dOutF16.BDA, DstAddr: dOutS8.BDA, ScaleAddr: dOutSc.BDA, Rows: bT, Cols: 6144}
	pcBS8 := GDNChunkPushConst{QKVAddr: dQKV.BDA, AlphaAddr: dG.BDA, BetaAddr: dOutSc.BDA, WAddr: dOutS8.BDA, UAddr: dU.BDA, StateHistAddr: dSH.BDA, ZOutAddr: dZ.BDA, NormWAddr: dNW.BDA, T: bT, NChunks: bNC, Pad0: 3}
	runPair := func() (refMS, s8MS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pOutF16, unsafe.Pointer(&pcBRef), uint32(unsafe.Sizeof(pcBRef)), 48, bNC, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pQuantF16S8, unsafe.Pointer(&pcBQ), uint32(unsafe.Sizeof(pcBQ)), 24, bT, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, pOutS8, unsafe.Pointer(&pcBS8), uint32(unsafe.Sizeof(pcBS8)), 24, bNC, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[3]-ts[2]) * ns
	}
	for w := 0; w < 3; w++ {
		runPair()
	}
	refMS, s8MS := runPair()
	t.Logf("Bench GDN OutNorm+Quant 16K (1L -> 36L): OutF16+Quant=%.2f ms (36L=%.1f ms) -> FusedS8=%.2f ms (36L=%.1f ms) | SAVED=%.1f ms (%.2fx)!",
		refMS, refMS*36, s8MS, s8MS*36, (refMS-s8MS)*36, refMS/s8MS)
}

func TestPrefillGDNConvL2F16ExactR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	pcSz := uint32(unsafe.Sizeof(PrefillGDNConvPushConst{}))
	pRef, err := ctx.CreateComputePipeline(PrefillGDNConvL2Shader(), pcSz, 32)
	if err != nil {
		t.Fatalf("compile PrefillGDNConvL2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pRef)

	spvF16 := PrefillGDNConvL2F16Shader()
	validateSPIRVIfToolAvailable(t, "PrefillGDNConvL2F16", spvF16)
	pF16, err := ctx.CreateComputePipeline(spvF16, pcSz, 32)
	if err != nil {
		t.Fatalf("compile PrefillGDNConvL2F16: %v", err)
	}
	defer ctx.DestroyComputePipeline(pF16)

	if stats, _, err := ctx.GetPipelineStats(pF16); err == nil {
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
		t.Logf("RADV Stats PrefillGDNConvL2F16: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", vgpr, spill, code, lds, waves)
		if spill > 0 {
			t.Fatalf("PrefillGDNConvL2F16 has %d VGPR spills", spill)
		}
	}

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

	f32ToF16 := func(f float32) uint16 {
		bits := math.Float32bits(f)
		sign := uint16((bits >> 16) & 0x8000)
		exp := int((bits>>23)&0xFF) - 127
		frac := bits & 0x7FFFFF
		if exp > 15 {
			return sign | 0x7C00
		}
		if exp < -14 {
			return sign
		}
		return sign | uint16((exp+15)<<10) | uint16(frac>>13)
	}

	rng := rand.New(rand.NewSource(20261226))
	for _, T := range []uint32{1, 17, 64, 277} {
		inB := mkHost(uint64(T) * 10240 * 2)
		outRefB := mkHost(uint64(T) * 10240 * 2)
		outF16B := mkHost(uint64(T) * 10240 * 2)
		histB := mkHost(3 * 10240 * 4)
		wB := mkHost(10240 * 4 * 4)

		inS := unsafe.Slice((*uint16)(inB.Mapped), T*10240)
		for i := range inS {
			inS[i] = f32ToF16(float32(rng.NormFloat64() * 0.75))
		}
		histS := unsafe.Slice((*float32)(histB.Mapped), 3*10240)
		for i := range histS {
			histS[i] = float32(rng.NormFloat64() * 0.5)
		}
		wS := unsafe.Slice((*float32)(wB.Mapped), 10240*4)
		for i := range wS {
			wS[i] = float32(rng.NormFloat64() * 0.4)
		}

		pcRef := PrefillGDNConvPushConst{
			QKVInAddr: inB.BDA, QKVOutAddr: outRefB.BDA, HistAddr: histB.BDA, WeightAddr: wB.BDA, T: T, Pad: 3,
		}
		pcF16 := PrefillGDNConvPushConst{
			QKVInAddr: inB.BDA, QKVOutAddr: outF16B.BDA, HistAddr: histB.BDA, WeightAddr: wB.BDA, T: T, Pad: 0,
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pRef, unsafe.Pointer(&pcRef), pcSz, 80, (T+15)/16, 1)
		ctx.CmdBindDispatch(cb, pF16, unsafe.Pointer(&pcF16), pcSz, 80, (T+63)/64, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		gotRef := unsafe.Slice((*uint16)(outRefB.Mapped), T*10240)
		gotF16 := unsafe.Slice((*uint16)(outF16B.Mapped), T*10240)
		diffs := 0
		for i := range gotRef {
			if gotRef[i] != gotF16[i] {
				if diffs < 5 {
					t.Errorf("T=%d idx=%d (tok=%d ch=%d): ref=0x%04x got=0x%04x", T, i, i/10240, i%10240, gotRef[i], gotF16[i])
				}
				diffs++
			}
		}
		for _, b := range []*vk.Buffer{inB, outRefB, outF16B, histB, wB} {
			ctx.DestroyBuffer(b)
		}
		if diffs > 0 {
			t.Fatalf("PrefillGDNConvL2F16 T=%d: %d/%d bit diffs vs PrefillGDNConvL2(Pad=3)", T, diffs, T*10240)
		}
		t.Logf("PrefillGDNConvL2F16 T=%d: 0/%d bit diffs (0-ULP BIT-EXACT PASS)", T, T*10240)
	}
}
