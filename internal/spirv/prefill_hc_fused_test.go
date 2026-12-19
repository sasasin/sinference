package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func TestPrefillHCFusedR9700(t *testing.T) {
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
		}
	}

	gSz := uint32(unsafe.Sizeof(PrefillGemmF16XPushConst{}))
	uSz := uint32(unsafe.Sizeof(FusedHCUpMixQuant256PushConst{}))
	mqSz := uint32(unsafe.Sizeof(PrefillHCMixUpQuant256PushConst{}))

	dnSPV := FusedHCDownInjectSingleReadShader()
	validateSPIRVIfToolAvailable(t, "FusedHCDownInjectSingleRead", dnSPV)
	pDnNew, err := ctx.CreateComputePipeline(dnSPV, gSz, 32)
	if err != nil {
		t.Fatalf("compile FusedHCDownInjectSingleRead: %v", err)
	}
	defer ctx.DestroyComputePipeline(pDnNew)
	logStats("FusedHCDownInjectSingleRead", pDnNew)

	upSPV := FusedHCUpMixQuant256Shader()
	validateSPIRVIfToolAvailable(t, "FusedHCUpMixQuant256", upSPV)
	pUpNew, err := ctx.CreateComputePipeline(upSPV, uSz, 32)
	if err != nil {
		t.Fatalf("compile FusedHCUpMixQuant256: %v", err)
	}
	defer ctx.DestroyComputePipeline(pUpNew)
	logStats("FusedHCUpMixQuant256", pUpNew)

	pOldGemm, _ := ctx.CreateComputePipeline(GemmFP16F16XCoop128x128Shader(), gSz, 32)
	defer ctx.DestroyComputePipeline(pOldGemm)
	logStats("Old_GemmFP16_F16X_128x128", pOldGemm)
	pOldMQ, _ := ctx.CreateComputePipeline(PrefillHCMixUpQuant256Shader(), mqSz, 32)
	defer ctx.DestroyComputePipeline(pOldMQ)

	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}

	// 1. Accuracy test (T = 47 -> exercises non-32-aligned tail!)
	const T = 47
	const HCD = 10240
	const D = 2560
	rng := rand.New(rand.NewSource(123))
	fillF16 := func(b *vk.Buffer, n int, scale float64) {
		s := unsafe.Slice((*uint16)(b.Mapped), n)
		for i := range s {
			s[i] = f32ToF16Bits(float32(rng.NormFloat64() * scale))
		}
	}

	xnB := mkHost(T * HCD * 2)
	wDnB := mkHost(324 * HCD * 2)
	wUpB := mkHost(HCD * 320 * 2)
	loOld := mkHost(T * 320 * 2)
	injOld := mkHost(T * 4 * 4)
	upOld := mkHost(T * HCD * 2)
	xOld := mkHost(T * D * 4)
	xs8Old := mkHost(T * D)
	xscOld := mkHost(T * 10 * 4)

	loNew := mkHost(T * 320 * 2)
	injNew := mkHost(T * 4 * 4)
	xNew := mkHost(T * D * 4)
	xs8New := mkHost(T * D)
	xscNew := mkHost(T * 10 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{xnB, wDnB, wUpB, loOld, injOld, upOld, xOld, xs8Old, xscOld, loNew, injNew, xNew, xs8New, xscNew} {
			ctx.DestroyBuffer(b)
		}
	}()
	fillF16(xnB, T*HCD, 0.2)
	fillF16(wDnB, 324*HCD, 0.02)
	fillF16(wUpB, HCD*320, 0.05)

	pcDnOld := PrefillGemmF16XPushConst{XAddr: xnB.BDA, WAddr: wDnB.BDA, YAddr: loOld.BDA, Y2Addr: injOld.BDA, M: T, N: 324, K: HCD, GScale: 1.0, Flags: 8}
	pcUpOld := PrefillGemmF16XPushConst{XAddr: loOld.BDA, WAddr: wUpB.BDA, YAddr: upOld.BDA, M: T, N: HCD, K: 320, GScale: 1.0, Flags: 4}
	pcMQOld := PrefillHCMixUpQuant256PushConst{XNF16Addr: xnB.BDA, UpF16Addr: upOld.BDA, XOutAddr: xOld.BDA, XS8Addr: xs8Old.BDA, XScaleAddr: xscOld.BDA, T: T}

	pcDnNew := PrefillGemmF16XPushConst{XAddr: xnB.BDA, WAddr: wDnB.BDA, YAddr: loNew.BDA, Y2Addr: injNew.BDA, M: T, N: 324, K: HCD, GScale: 1.0, Flags: 8}
	pcUpNew := FusedHCUpMixQuant256PushConst{LoAddr: loNew.BDA, WUpAddr: wUpB.BDA, XNF16Addr: xnB.BDA, XOutAddr: xNew.BDA, XS8Addr: xs8New.BDA, XScaleAddr: xscNew.BDA, T: T}

	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pOldGemm, unsafe.Pointer(&pcDnOld), gSz, (324+127)/128, (T+127)/128, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pOldGemm, unsafe.Pointer(&pcUpOld), gSz, (HCD+127)/128, (T+127)/128, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pOldMQ, unsafe.Pointer(&pcMQOld), mqSz, D/256, T, 1)
	ctx.CmdBindDispatch(cb, pDnNew, unsafe.Pointer(&pcDnNew), gSz, (T+47)/48, 1, 1)
	ctx.CmdBarrierCompute(cb)
	ctx.CmdBindDispatch(cb, pUpNew, unsafe.Pointer(&pcUpNew), uSz, D/256, (T+31)/32, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	cosF32 := func(a, b []float32) (float64, float64) {
		var dot, n1, n2, maxD float64
		for i := range a {
			x, y := float64(a[i]), float64(b[i])
			dot += x * y
			n1 += x * x
			n2 += y * y
			if d := math.Abs(x - y); d > maxD {
				maxD = d
			}
		}
		return dot / (math.Sqrt(n1) * math.Sqrt(n2)), maxD
	}
	cosInj, maxInj := cosF32(unsafe.Slice((*float32)(injOld.Mapped), T*4), unsafe.Slice((*float32)(injNew.Mapped), T*4))
	cosX, maxX := cosF32(unsafe.Slice((*float32)(xOld.Mapped), T*D), unsafe.Slice((*float32)(xNew.Mapped), T*D))
	cosSc, maxSc := cosF32(unsafe.Slice((*float32)(xscOld.Mapped), T*10), unsafe.Slice((*float32)(xscNew.Mapped), T*10))
	s1 := unsafe.Slice((*int8)(xs8Old.Mapped), T*D)
	s2 := unsafe.Slice((*int8)(xs8New.Mapped), T*D)
	maxS8 := 0
	for i := range s1 {
		d := int(s1[i]) - int(s2[i])
		if d < 0 {
			d = -d
		}
		if d > maxS8 {
			maxS8 = d
		}
	}
	t.Logf("Accuracy (T=%d): Inj cos=%.7f max=%.2e | X cos=%.7f max=%.2e | XSc cos=%.7f max=%.2e | maxS8Diff=%d",
		T, cosInj, maxInj, cosX, maxX, cosSc, maxSc, maxS8)
	if cosInj < 0.99999 || cosX < 0.99999 || cosSc < 0.99999 || maxS8 > 1 {
		t.Fatalf("Fused HC accuracy mismatch!")
	}

	// 2. Speed benchmark at FULL T = 18,432 (one HC pass x 96 layers!)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const BT = 18432
	dXN := allocDev(BT * HCD * 2)
	dWDn := allocDev(324 * HCD * 2)
	dWUp := allocDev(HCD * 320 * 2)
	dLo := allocDev(BT * 320 * 2)
	dInj := allocDev(BT * 4 * 4)
	dUp := allocDev(BT * HCD * 2)
	dX := allocDev(BT * D * 4)
	dXS8 := allocDev(BT * D)
	dXSc := allocDev(BT * 10 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dXN, dWDn, dWUp, dLo, dInj, dUp, dX, dXS8, dXSc} {
			ctx.DestroyBuffer(b)
		}
	}()
	qp, _ := ctx.CreateTimestampPool(6)
	defer ctx.DestroyQueryPool(qp)

	bDn := PrefillGemmF16XPushConst{XAddr: dXN.BDA, WAddr: dWDn.BDA, YAddr: dLo.BDA, Y2Addr: dInj.BDA, M: BT, N: 324, K: HCD, GScale: 1.0, Flags: 8}
	bUpOld := PrefillGemmF16XPushConst{XAddr: dLo.BDA, WAddr: dWUp.BDA, YAddr: dUp.BDA, M: BT, N: HCD, K: 320, GScale: 1.0, Flags: 4}
	bMQOld := PrefillHCMixUpQuant256PushConst{XNF16Addr: dXN.BDA, UpF16Addr: dUp.BDA, XOutAddr: dX.BDA, XS8Addr: dXS8.BDA, XScaleAddr: dXSc.BDA, T: BT}
	bUpNew := FusedHCUpMixQuant256PushConst{LoAddr: dLo.BDA, WUpAddr: dWUp.BDA, XNF16Addr: dXN.BDA, XOutAddr: dX.BDA, XS8Addr: dXS8.BDA, XScaleAddr: dXSc.BDA, T: BT}

	runOld := func() (dnMS, upMQMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pOldGemm, unsafe.Pointer(&bDn), gSz, (324+127)/128, (BT+127)/128, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pOldGemm, unsafe.Pointer(&bUpOld), gSz, (HCD+127)/128, (BT+127)/128, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pOldMQ, unsafe.Pointer(&bMQOld), mqSz, D/256, BT, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 3)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns
	}
	runNew := func() (dnMS, upMQMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pDnNew, unsafe.Pointer(&bDn), gSz, (BT+47)/48, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pUpNew, unsafe.Pointer(&bUpNew), uSz, D/256, (BT+31)/32, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 3)
		ns := float64(ctx.Info.TimestampPeriodNS) / 1e6
		return float64(ts[1]-ts[0]) * ns, float64(ts[2]-ts[1]) * ns
	}
	for i := 0; i < 4; i++ {
		runOld()
		runNew()
	}
	od, ou := runOld()
	nd, nu := runNew()
	t.Logf("Bench 18K HC (x96 layers): Down %.2f -> %.2f ms (%.0f -> %.0f ms) | Up+MixQuant %.2f -> %.2f ms (%.0f -> %.0f ms) | Total 96x: %.0f -> %.0f ms (SAVED %.0f ms!)",
		od, nd, od*96, nd*96, ou, nu, ou*96, nu*96, (od+ou)*96, (nd+nu)*96, ((od+ou)-(nd+nu))*96)
}

func TestFusedHCDownInjectSmallTR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	gSz := uint32(unsafe.Sizeof(PrefillGemmF16XPushConst{}))
	spvBig := FusedHCDownInjectSingleReadShader()
	spvSmall := FusedHCDownInjectSmallTShader()
	validateSPIRVIfToolAvailable(t, "FusedHCDownInjectSmallT", spvSmall)

	pBig, err := ctx.CreateComputePipeline(spvBig, gSz, 32)
	if err != nil {
		t.Fatalf("compile Big: %v", err)
	}
	defer ctx.DestroyComputePipeline(pBig)
	pSmall, err := ctx.CreateComputePipeline(spvSmall, gSz, 32)
	if err != nil {
		t.Fatalf("compile Small: %v", err)
	}
	defer ctx.DestroyComputePipeline(pSmall)

	if stats, _, err := ctx.GetPipelineStats(pSmall); err == nil {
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
		t.Logf("RADV Stats FusedHCDownInjectSmallT: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", vgpr, spill, code, lds, waves)
	}

	const HCD = 10240
	mkHost := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = ctx.MapBuffer(b)
		return b
	}
	f16ToF32 := func(h uint16) float32 {
		s := uint32(h>>15) << 31
		e := int((h >> 10) & 0x1F)
		m := uint32(h & 0x3FF)
		if e == 0 {
			return math.Float32frombits(s)
		}
		if e == 31 {
			return math.Float32frombits(s | 0x7F800000 | (m << 13))
		}
		return math.Float32frombits(s | uint32(e-15+127)<<23 | (m << 13))
	}

	// 1. Accuracy check (T = 101, non-16-aligned, with and without inject)
	const accT = 101
	rng := rand.New(rand.NewSource(456))
	xnH := mkHost(accT * HCD * 2)
	wH := mkHost(324 * HCD * 2)
	loBig := mkHost(accT * 320 * 2)
	injBig := mkHost(accT * 4 * 4)
	loSmall := mkHost(accT * 320 * 2)
	injSmall := mkHost(accT * 4 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{xnH, wH, loBig, injBig, loSmall, injSmall} {
			ctx.DestroyBuffer(b)
		}
	}()
	for _, b := range []*vk.Buffer{xnH, wH} {
		n := int(b.Size / 2)
		s := unsafe.Slice((*uint16)(b.Mapped), n)
		sc := 0.2
		if b == wH {
			sc = 0.02
		}
		for i := range s {
			s[i] = f32ToF16Bits(float32(rng.NormFloat64() * sc))
		}
	}

	pcBig := PrefillGemmF16XPushConst{XAddr: xnH.BDA, WAddr: wH.BDA, YAddr: loBig.BDA, Y2Addr: injBig.BDA, M: accT, N: 324, K: HCD, GScale: 1.0, Flags: 8}
	pcSmall := PrefillGemmF16XPushConst{XAddr: xnH.BDA, WAddr: wH.BDA, YAddr: loSmall.BDA, Y2Addr: injSmall.BDA, M: accT, N: 324, K: HCD, GScale: 1.0, Flags: 8}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pBig, unsafe.Pointer(&pcBig), gSz, (accT+47)/48, 1, 1)
	ctx.CmdBindDispatch(cb, pSmall, unsafe.Pointer(&pcSmall), gSz, (accT+15)/16, 21, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}
	sLoBig := unsafe.Slice((*uint16)(loBig.Mapped), accT*320)
	sLoSmall := unsafe.Slice((*uint16)(loSmall.Mapped), accT*320)
	maxLoDiff := 0.0
	for i := range sLoBig {
		if d := math.Abs(float64(f16ToF32(sLoBig[i]) - f16ToF32(sLoSmall[i]))); d > maxLoDiff {
			maxLoDiff = d
		}
	}
	sInjBig := unsafe.Slice((*float32)(injBig.Mapped), accT*4)
	sInjSmall := unsafe.Slice((*float32)(injSmall.Mapped), accT*4)
	maxInjDiff := 0.0
	for i := range sInjBig {
		if d := math.Abs(float64(sInjBig[i] - sInjSmall[i])); d > maxInjDiff {
			maxInjDiff = d
		}
	}
	t.Logf("Accuracy (T=%d): maxLoDiff=%.2e maxInjDiff=%.2e", accT, maxLoDiff, maxInjDiff)
	if maxLoDiff > 2e-3 || maxInjDiff > 1e-3 {
		t.Fatalf("accuracy mismatch: maxLoDiff=%.2e maxInjDiff=%.2e", maxLoDiff, maxInjDiff)
	}

	// 2. Speed sweep across T = 64, 100, 200, 500, 1024, 1500, 2048 in pure DEVICE_LOCAL VRAM
	const maxT = 2048
	allocDev := func(bytes int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(bytes), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	dXN := allocDev(maxT * HCD * 2)
	dW := allocDev(324 * HCD * 2)
	dLo := allocDev(maxT * 320 * 2)
	dInj := allocDev(maxT * 4 * 4)
	defer func() {
		for _, b := range []*vk.Buffer{dXN, dW, dLo, dInj} {
			ctx.DestroyBuffer(b)
		}
	}()
	qp, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qp)

	for _, bt := range []uint32{64, 100, 200, 500, 1024, 1500, 2048} {
		pc := PrefillGemmF16XPushConst{XAddr: dXN.BDA, WAddr: dW.BDA, YAddr: dLo.BDA, Y2Addr: dInj.BDA, M: bt, N: 324, K: HCD, GScale: 1.0, Flags: 8}
		bench := func(pipe *vk.ComputePipeline, gx, gy uint32) float64 {
			const reps = 16
			for w := 0; w < 3; w++ {
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), gSz, gx, gy, 1)
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
			}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			for r := 0; r < reps; r++ {
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), gSz, gx, gy, 1)
				ctx.CmdBarrierCompute(cb)
			}
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1000.0 / float64(reps)
		}
		usBig := bench(pBig, (bt+47)/48, 1)
		usSmall := bench(pSmall, (bt+15)/16, 21)
		t.Logf("  [T=%4d] SingleRead=%6.1f us (x97=%5.1fms) | SmallT=%6.1f us (x97=%5.1fms) | speedup=%.2fx",
			bt, usBig, usBig*97/1000, usSmall, usSmall*97/1000, usBig/usSmall)
	}
}
