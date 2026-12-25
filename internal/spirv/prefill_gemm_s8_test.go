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

func TestGemmS8Coop128x128R9700(t *testing.T) {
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

	qRowSPV := QuantizePerRowS8FastShader()
	validateSPIRVIfToolAvailable(t, "QuantizePerRowS8Fast", qRowSPV)
	pQRow, err := ctx.CreateComputePipeline(qRowSPV, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QuantizePerRowS8Fast: %v", err)
	}
	defer ctx.DestroyComputePipeline(pQRow)
	logStats("QuantPerRowS8Fast", pQRow)

	pQ256, err := ctx.CreateComputePipeline(QuantizePerBlock256S8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ256)

	gRowSPV := GemmS8Coop128x128Shader(false)
	validateSPIRVIfToolAvailable(t, "GemmS8Coop128x128_Row", gRowSPV)
	pGRow, err := ctx.CreateComputePipeline(gRowSPV, uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GemmS8Coop128x128(false): %v", err)
	}
	defer ctx.DestroyComputePipeline(pGRow)
	logStats("GemmS8_128x128_Row", pGRow)

	g256SPV := GemmS8Coop128x128Shader(true)
	validateSPIRVIfToolAvailable(t, "GemmS8Coop128x128_256", g256SPV)
	pG256, err := ctx.CreateComputePipeline(g256SPV, uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile GemmS8Coop128x128(true): %v", err)
	}
	defer ctx.DestroyComputePipeline(pG256)
	logStats("GemmS8_128x128_256", pG256)

	mkHost := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	// 1. Accuracy test with non-multiple-of-128 M and N (M=300, N=290, K=1024)
	const M, N, K = 300, 290, 1024
	rng := rand.New(rand.NewSource(7))
	xBuf := mkHost(M * K * 4)
	wBuf := mkHost(N * K * 4)
	xS8 := mkHost(M * K)
	wS8 := mkHost(N * K)
	xSc := mkHost(M * (K / 256) * 4)
	wSc := mkHost(N * (K / 256) * 4)
	yRow := mkHost(M * N * 4)
	y256 := mkHost(M * N * 4)
	defer func() {
		for _, b := range []*vk.Buffer{xBuf, wBuf, xS8, wS8, xSc, wSc, yRow, y256} {
			ctx.DestroyBuffer(b)
		}
	}()
	xF := unsafe.Slice((*float32)(xBuf.Mapped), M*K)
	wF := unsafe.Slice((*float32)(wBuf.Mapped), N*K)
	for i := range xF {
		xF[i] = float32(rng.NormFloat64())
	}
	for i := range wF {
		wF[i] = float32(rng.NormFloat64() * 0.1)
	}

	// Per-row test (with SiLU flag=2 check too? Test plain scale=0.5 first)
	pcQX := QuantPushConst{SrcAddr: xBuf.BDA, DstAddr: xS8.BDA, ScaleAddr: xSc.BDA, Rows: M, Cols: K}
	pcQW := QuantPushConst{SrcAddr: wBuf.BDA, DstAddr: wS8.BDA, ScaleAddr: wSc.BDA, Rows: N, Cols: K}
	pcG := PrefillGemmPushConst{XAddr: xS8.BDA, WAddr: wS8.BDA, YAddr: yRow.BDA, XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA, M: M, N: N, K: K, Scale: 0.5, Flags: 0}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQRow, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), M, 1, 1)
	ctx.CmdBindDispatch(cb, pQRow, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), N, 1, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pGRow, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (N+127)/128, (M+127)/128, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	// Per-256 test
	pcG2 := PrefillGemmPushConst{XAddr: xS8.BDA, WAddr: wS8.BDA, YAddr: y256.BDA, XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA, M: M, N: N, K: K, Scale: 0.5, Flags: 0}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), K/256, M, 1)
	ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), K/256, N, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pG256, unsafe.Pointer(&pcG2), uint32(unsafe.Sizeof(pcG2)), (N+127)/128, (M+127)/128, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	gotRow := unsafe.Slice((*float32)(yRow.Mapped), M*N)
	got256 := unsafe.Slice((*float32)(y256.Mapped), M*N)
	var dR, nGR, nR, d2, nG2 float64
	for _, m := range []int{0, 63, 127, 128, 299} {
		for n := 0; n < N; n++ {
			var s float64
			for k := 0; k < K; k++ {
				s += float64(xF[m*K+k]) * float64(wF[n*K+k])
			}
			ref := 0.5 * s
			gr := float64(gotRow[m*N+n])
			g2 := float64(got256[m*N+n])
			dR += gr * ref
			nGR += gr * gr
			d2 += g2 * ref
			nG2 += g2 * g2
			nR += ref * ref
		}
	}
	cosRow := dR / (math.Sqrt(nGR) * math.Sqrt(nR))
	cos256 := d2 / (math.Sqrt(nG2) * math.Sqrt(nR))
	t.Logf("Accuracy (300x290x1024): per-row cos=%.7f | per-256 cos=%.7f", cosRow, cos256)
	if cosRow < 0.9998 || cos256 < 0.9998 {
		t.Fatalf("accuracy too low: cosRow=%.7f cos256=%.7f", cosRow, cos256)
	}

	// Verify Flags=4 (packed FP16 output) matches F32 output!
	yF16 := mkHost(M * N * 2)
	defer ctx.DestroyBuffer(yF16)
	pcG2F16 := pcG2
	pcG2F16.YAddr = yF16.BDA
	pcG2F16.Flags = 4
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pG256, unsafe.Pointer(&pcG2F16), uint32(unsafe.Sizeof(pcG2F16)), (N+127)/128, (M+127)/128, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	y16 := unsafe.Slice((*uint16)(yF16.Mapped), M*N)
	var maxF16D float64
	for i := 0; i < M*N; i++ {
		h16 := y16[i]
		sign := uint32(h16>>15) << 31
		exp := uint32((h16 >> 10) & 0x1F)
		mant := uint32(h16 & 0x3FF)
		var u uint32
		if exp == 0 {
			u = sign
		} else if exp == 31 {
			u = sign | 0x7F800000 | (mant << 13)
		} else {
			u = sign | ((exp + 112) << 23) | (mant << 13)
		}
		if d := math.Abs(float64(math.Float32frombits(u) - got256[i])); d > maxF16D {
			maxF16D = d
		}
	}
	t.Logf("GemmS8 Flags=4 (FP16 out) maxDiff vs F32 = %.5f", maxF16D)
	if maxF16D > 0.05 {
		t.Fatalf("GemmS8 Flags=4 mismatch: maxDiff=%.5f", maxF16D)
	}

	// 2. Speed benchmark at real 18K shapes: (18432 x 10240 x 2560) and (18432 x 2560 x 6144)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	qp, _ := ctx.CreateTimestampPool(4)
	defer ctx.DestroyQueryPool(qp)

	allocDevF32 := func(n int, val float32) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			b = mkHost(n * 4)
		} else if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		sl := unsafe.Slice((*float32)(b.Mapped), n)
		for i := range sl {
			sl[i] = val
		}
		return b
	}
	bench := func(name string, p *vk.ComputePipeline, bm, bn, bk, fl uint32) {
		dX := allocDev(uint64(bm) * uint64(bk))
		dW := allocDev(uint64(bn) * uint64(bk))
		dY := allocDev(uint64(bm) * uint64(bn) * 4)
		dXS := allocDevF32(int(bm*(bk/256)), 0.01)
		dWS := allocDevF32(int(bn*(bk/256)), 0.01)
		defer func() {
			ctx.DestroyBuffer(dX); ctx.DestroyBuffer(dW); ctx.DestroyBuffer(dY); ctx.DestroyBuffer(dXS); ctx.DestroyBuffer(dWS)
		}()
		pc := PrefillGemmPushConst{XAddr: dX.BDA, WAddr: dW.BDA, YAddr: dY.BDA, XScaleAddr: dXS.BDA, WScaleAddr: dWS.BDA, M: bm, N: bn, K: bk, Scale: 1.0, Flags: fl}
		run := func() float64 {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 4)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (bn+127)/128, (bm+127)/128, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		run()
		run()
		run()
		ms := run()
		tops := (2.0 * float64(bm) * float64(bn) * float64(bk)) / (ms * 1e9)
		t.Logf("Bench %-22s (%dx%dx%d): %.2f ms -> %.1f TOPS!", name, bm, bn, bk, ms, tops)
	}
	bench("128x128_256 attnQKV_F16", pG256, 18432, 10240, 2560, 4)
	bench("128x128_Row attnQKV_F16", pGRow, 18432, 10240, 2560, 4)
	bench("128x128_256 ssmOut", pG256, 18432, 2560, 6144, 0)
	bench("128x128_Row ssmOut", pGRow, 18432, 2560, 6144, 0)
	bench("128x128_256 attnGate", pG256, 18432, 6144, 2560, 0)
	bench("128x128_Row attnGate", pGRow, 18432, 6144, 2560, 0)
	bench("128x128_Row ffnDnSh", pGRow, 18432, 2560, 1280, 0)

	g512SPV := GemmS8Coop128x128BlockShader(512)
	validateSPIRVIfToolAvailable(t, "GemmS8_128x128_512", g512SPV)
	pG512, err := ctx.CreateComputePipeline(g512SPV, uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile 512: %v", err)
	}
	defer ctx.DestroyComputePipeline(pG512)
	logStats("GemmS8_128x128_512", pG512)
	bench("128x128_512 attnQKV_F16", pG512, 18432, 10240, 2560, 4)
	bench("128x128_512 ssmOut", pG512, 18432, 2560, 6144, 0)
	bench("128x128_512 attnGate", pG512, 18432, 6144, 2560, 0)

	g64SPV := GemmS8Coop64x128Per256Shader()
	validateSPIRVIfToolAvailable(t, "GemmS8_64x128_256", g64SPV)
	pG64, err := ctx.CreateComputePipeline(g64SPV, uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile 64x128: %v", err)
	}
	defer ctx.DestroyComputePipeline(pG64)
	logStats("GemmS8_64x128_256", pG64)

	bench64 := func(name string, bm, bn, bk, fl uint32) {
		dX := allocDev(uint64(bm) * uint64(bk))
		dW := allocDev(uint64(bn) * uint64(bk))
		dY := allocDev(uint64(bm) * uint64(bn) * 4)
		dXS := allocDev(uint64(bm) * uint64(bk/256) * 4)
		dWS := allocDev(uint64(bn) * uint64(bk/256) * 4)
		defer func() {
			ctx.DestroyBuffer(dX); ctx.DestroyBuffer(dW); ctx.DestroyBuffer(dY); ctx.DestroyBuffer(dXS); ctx.DestroyBuffer(dWS)
		}()
		pc := PrefillGemmPushConst{XAddr: dX.BDA, WAddr: dW.BDA, YAddr: dY.BDA, XScaleAddr: dXS.BDA, WScaleAddr: dWS.BDA, M: bm, N: bn, K: bk, Scale: 1.0, Flags: fl}
		run := func() float64 {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 4)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, pG64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (bn+127)/128, (bm+63)/64, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		run(); run(); run()
		ms := run()
		tops := (2.0 * float64(bm) * float64(bn) * float64(bk)) / (ms * 1e9)
		t.Logf("Bench %-22s (%dx%dx%d): %.2f ms -> %.1f TOPS!", name, bm, bn, bk, ms, tops)
	}
	bench64("64x128_256 attnQKV_F16", 18432, 10240, 2560, 4)
	bench64("64x128_256 attnQKV_F32", 18432, 10240, 2560, 0)
	bench64("64x128_256 ssmOut", 18432, 2560, 6144, 0)
	bench64("64x128_256 attnGate", 18432, 6144, 2560, 0)
}

func TestGemmS8Coop128x128EdgeShapesR9700(t *testing.T) {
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

	pQRow, err := ctx.CreateComputePipeline(QuantizePerRowS8FastShader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQRow)
	pQ256, err := ctx.CreateComputePipeline(QuantizePerBlock256S8Shader(), uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ256)
	pGRow, err := ctx.CreateComputePipeline(GemmS8Coop128x128Shader(false), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pGRow)
	pG256, err := ctx.CreateComputePipeline(GemmS8Coop128x128Shader(true), uint32(unsafe.Sizeof(PrefillGemmPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pG256)

	mkHost := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	cases := []struct {
		name   string
		M, N, K int
		flags  uint32
		per256 bool
	}{
		{"HC_Down_M40_N320_K10240_SiLU", 40, 320, 10240, 2, true},
		{"HC_Up_M40_N10240_K320", 40, 10240, 320, 0, false},
		{"QKV_M40_N10240_K2560_256", 40, 10240, 2560, 0, true},
		{"SSMOut_M40_N2560_K6144_256", 40, 2560, 6144, 0, true},
	}
	rng := rand.New(rand.NewSource(99))
	for _, tc := range cases {
		xBuf := mkHost(tc.M * tc.K * 4)
		wBuf := mkHost(tc.N * tc.K * 4)
		xS8 := mkHost(tc.M * tc.K)
		wS8 := mkHost(tc.N * tc.K)
		nb := 1
		if tc.per256 {
			nb = tc.K / 256
		}
		xSc := mkHost(tc.M * nb * 4)
		wSc := mkHost(tc.N * nb * 4)
		yBuf := mkHost(tc.M * tc.N * 4)

		xF := unsafe.Slice((*float32)(xBuf.Mapped), tc.M*tc.K)
		wF := unsafe.Slice((*float32)(wBuf.Mapped), tc.N*tc.K)
		for i := range xF {
			xF[i] = float32(rng.NormFloat64() * 0.5)
		}
		for i := range wF {
			wF[i] = float32(rng.NormFloat64() * 0.05)
		}

		pcQX := QuantPushConst{SrcAddr: xBuf.BDA, DstAddr: xS8.BDA, ScaleAddr: xSc.BDA, Rows: uint32(tc.M), Cols: uint32(tc.K)}
		pcQW := QuantPushConst{SrcAddr: wBuf.BDA, DstAddr: wS8.BDA, ScaleAddr: wSc.BDA, Rows: uint32(tc.N), Cols: uint32(tc.K)}
		pcG := PrefillGemmPushConst{
			XAddr: xS8.BDA, WAddr: wS8.BDA, YAddr: yBuf.BDA,
			XScaleAddr: xSc.BDA, WScaleAddr: wSc.BDA,
			M: uint32(tc.M), N: uint32(tc.N), K: uint32(tc.K),
			Scale: 1.0, Flags: tc.flags,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		if tc.per256 {
			ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), uint32(tc.K/256), uint32(tc.M), 1)
			ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), uint32(tc.K/256), uint32(tc.N), 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pG256, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), uint32((tc.N+127)/128), uint32((tc.M+127)/128), 1)
		} else {
			ctx.CmdBindDispatch(cb, pQRow, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), uint32(tc.M), 1, 1)
			ctx.CmdBindDispatch(cb, pQRow, unsafe.Pointer(&pcQW), uint32(unsafe.Sizeof(pcQW)), uint32(tc.N), 1, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pGRow, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), uint32((tc.N+127)/128), uint32((tc.M+127)/128), 1)
		}
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		got := unsafe.Slice((*float32)(yBuf.Mapped), tc.M*tc.N)
		var dot, nG, nR float64
		for _, m := range []int{0, 17, 39} {
			for n := 0; n < tc.N; n++ {
				var s float64
				for k := 0; k < tc.K; k++ {
					s += float64(xF[m*tc.K+k]) * float64(wF[n*tc.K+k])
				}
				ref := s
				if tc.flags == 2 {
					v := ref * 0.25
					ref = v / (1.0 + math.Exp(-v))
				}
				g := float64(got[m*tc.N+n])
				dot += g * ref
				nG += g * g
				nR += ref * ref
			}
		}
		cos := dot / (math.Sqrt(nG) * math.Sqrt(nR))
		t.Logf("%-30s: cos=%.7f", tc.name, cos)
		if cos < 0.9995 {
			t.Errorf("%s failed: cos=%.7f", tc.name, cos)
		}
		for _, b := range []*vk.Buffer{xBuf, wBuf, xS8, wS8, xSc, wSc, yBuf} {
			ctx.DestroyBuffer(b)
		}
	}
}

func TestDequantQ8Q6Int8R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	mkHost := func(data []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		return b
	}

	// Test Q8_0_SoA -> S8 (per-row and per-256) and Q6_K -> S8 (per-row and per-256)
	const rows, cols = 64, 512
	rng := rand.New(rand.NewSource(123))

	// 1. Q8_0_SoA
	nb32 := cols / 32
	rawQ8 := make([]byte, rows*nb32*34)
	refQ8 := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		rb := rawQ8[r*nb32*34 : (r+1)*nb32*34]
		for b := 0; b < nb32; b++ {
			binary.LittleEndian.PutUint16(rb[b*34:], uint16(0x2400+rng.Intn(0x0C00)))
			for j := 0; j < 32; j++ {
				rb[b*34+2+j] = byte(rng.Intn(256))
			}
		}
		if err := quant.DequantizeRow(gguf.TypeQ8_0, rb, refQ8[r*cols:(r+1)*cols]); err != nil {
			t.Fatal(err)
		}
	}
	soaQ8, err := quant.RepackQ8_0ToSoA(rawQ8, rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	// 2. Q6_K
	nb256 := cols / 256
	rawQ6 := make([]byte, rows*nb256*210)
	refQ6 := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		rb := rawQ6[r*nb256*210 : (r+1)*nb256*210]
		for b := 0; b < nb256; b++ {
			for i := 0; i < 208; i++ {
				rb[b*210+i] = byte(rng.Intn(256))
			}
			binary.LittleEndian.PutUint16(rb[b*210+208:], uint16(0x2000+rng.Intn(0x0800)))
		}
		if err := quant.DequantizeRow(gguf.TypeQ6_K, rb, refQ6[r*cols:(r+1)*cols]); err != nil {
			t.Fatal(err)
		}
	}

	check := func(name string, spv []uint32, src []byte, ref []float32, per256 bool) {
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
		if err != nil {
			t.Fatalf("%s compile: %v", name, err)
		}
		defer ctx.DestroyComputePipeline(p)
		bSrc := mkHost(src)
		bDst := mkHost(make([]byte, rows*cols))
		nSc := rows
		if per256 {
			nSc = rows * nb256
		}
		bSc := mkHost(make([]byte, nSc*4))
		defer func() { ctx.DestroyBuffer(bSrc); ctx.DestroyBuffer(bDst); ctx.DestroyBuffer(bSc) }()
		pc := QuantPushConst{SrcAddr: bSrc.BDA, DstAddr: bDst.BDA, ScaleAddr: bSc.BDA, Rows: rows, Cols: cols}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		if per256 {
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(nb256), rows, 1)
		} else {
			ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), rows, 1, 1)
		}
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		qs := unsafe.Slice((*int8)(bDst.Mapped), rows*cols)
		sc := unsafe.Slice((*float32)(bSc.Mapped), nSc)
		var dot, nG, nR float64
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				s := sc[r]
				if per256 {
					s = sc[r*nb256+c/256]
				}
				g := float64(qs[r*cols+c]) * float64(s)
				rf := float64(ref[r*cols+c])
				dot += g * rf
				nG += g * g
				nR += rf * rf
			}
		}
		cos := dot / (math.Sqrt(nG) * math.Sqrt(nR))
		t.Logf("%-20s: cos=%.7f", name, cos)
		if cos < 0.999 {
			t.Errorf("%s failed: cos=%.7f", name, cos)
		}
	}
	check("Q8_0SoA_Row", DequantQ8_0SoAToInt8Shader(false), soaQ8, refQ8, false)
	check("Q8_0SoA_256", DequantQ8_0SoAToInt8Shader(true), soaQ8, refQ8, true)
	check("Q6_K_Row", DequantQ6_KToInt8Shader(false), rawQ6, refQ6, false)
	check("Q6_K_256", DequantQ6_KToInt8Shader(true), rawQ6, refQ6, true)
}
