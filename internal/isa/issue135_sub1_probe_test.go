package isa

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func medianFloat64(xs []float64) (minVal, medVal float64) {
	cp := make([]float64, len(xs))
	copy(cp, xs)
	sort.Float64s(cp)
	return cp[0], cp[len(cp)/2]
}

func fillPseudoBytes(buf []byte, seed int64) {
	rng := rand.New(rand.NewSource(seed))
	for i := 0; i < len(buf); i += 4 {
		v := rng.Uint32()
		buf[i] = byte(v)
		if i+1 < len(buf) {
			buf[i+1] = byte(v >> 8)
		}
		if i+2 < len(buf) {
			buf[i+2] = byte(v >> 16)
		}
		if i+3 < len(buf) {
			buf[i+3] = byte(v >> 24)
		}
	}
}

func benchPM4(t *testing.T, ctx *hsa.Context, q *hsa.Queue, rec *hsa.PM4Recorder, tsPool *hsa.TimestampPool,
	setup func(), warmup, reps int) (minUS, medUS float64) {
	t.Helper()
	rec.Reset()
	ctx.RecordWriteTimestamp(rec, tsPool, 0)
	setup()
	ctx.RecordWriteTimestamp(rec, tsPool, 1)
	for i := 0; i < warmup; i++ {
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup SubmitAndWait: %v", err)
		}
	}
	samples := make([]float64, reps)
	for i := 0; i < reps; i++ {
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("rep %d SubmitAndWait: %v", i, err)
		}
		ts := tsPool.Read(0, 2)
		samples[i] = hsa.PM4TicksToUS(ts[1] - ts[0])
	}
	return medianFloat64(samples)
}

func compareF32Exact(t *testing.T, label string, got, ref []float32) {
	t.Helper()
	if len(got) != len(ref) {
		t.Fatalf("%s: length mismatch %d vs %d", label, len(got), len(ref))
	}
	for i := range ref {
		gb := math.Float32bits(got[i])
		rb := math.Float32bits(ref[i])
		if gb != rb {
			t.Fatalf("%s: bit mismatch at [%d]: got %g (0x%08x) want %g (0x%08x)", label, i, got[i], gb, ref[i], rb)
		}
	}
}

func thName(th uint32) string {
	switch th {
	case rdna4.THDefault:
		return "RT"
	case rdna4.THLoadNT:
		return "NT"
	case rdna4.THLoadHT:
		return "HT"
	case rdna4.THLoadLU:
		return "LU"
	case rdna4.THLoadNTRT:
		return "NT_RT"
	case rdna4.THLoadRTNT:
		return "RT_NT"
	case rdna4.THLoadNTHT:
		return "NT_HT"
	default:
		return fmt.Sprintf("TH%d", th)
	}
}

func TestProbeIssue135Sub1_Interleave(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(16*1024, 16*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	kProd256, err := ctx.LoadSpec(BuildGemmS8ProdSpec(true))
	if err != nil {
		t.Fatalf("LoadSpec GemmS8Prod(true): %v", err)
	}
	defer kProd256.Destroy()

	rowNoSwizSpec, err := BuildGemmS8RowSpec("GemmS8_Row_NoSwiz", GemmS8ISAOpts{
		VGPRCount: 144, SchedMode: SchedSplit144, UseClause: true, UseL2Swiz: false, WGPModeZero: true, SkipWaitDS0: true,
	})
	if err != nil {
		t.Fatalf("BuildGemmS8RowSpec noSwiz: %v", err)
	}
	kRowNoSwiz, err := ctx.LoadSpec(rowNoSwizSpec)
	if err != nil {
		t.Fatalf("LoadSpec kRowNoSwiz: %v", err)
	}
	defer kRowNoSwiz.Destroy()

	rowSwizSpec, err := BuildGemmS8RowSpec("GemmS8_Row_Swiz8", GemmS8ISAOpts{
		VGPRCount: 144, SchedMode: SchedSplit144, UseClause: true, UseL2Swiz: true, WGPModeZero: true, SkipWaitDS0: true,
	})
	if err != nil {
		t.Fatalf("BuildGemmS8RowSpec swiz8: %v", err)
	}
	kRowSwiz, err := ctx.LoadSpec(rowSwizSpec)
	if err != nil {
		t.Fatalf("LoadSpec kRowSwiz: %v", err)
	}
	defer kRowSwiz.Destroy()

	type ilvCfg struct {
		name  string
		set   bool
		ilv   uint32
		is2D  bool
		order bool
	}
	cfgs := []ilvCfg{
		{name: "default_start", set: false},
		{name: "order=1(1D=64)", set: true, ilv: hsa.MakeDispatchInterleave1D(64), order: true},
		{name: "1D=8", set: true, ilv: hsa.MakeDispatchInterleave1D(8)},
		{name: "1D=16", set: true, ilv: hsa.MakeDispatchInterleave1D(16)},
		{name: "1D=32", set: true, ilv: hsa.MakeDispatchInterleave1D(32)},
		{name: "1D=64", set: true, ilv: hsa.MakeDispatchInterleave1D(64)},
		{name: "1D=128", set: true, ilv: hsa.MakeDispatchInterleave1D(128)},
		{name: "2D=(0,0)", set: true, ilv: hsa.MakeDispatchInterleave2D(0, 0), is2D: true},
		{name: "2D=(1,1)", set: true, ilv: hsa.MakeDispatchInterleave2D(1, 1), is2D: true},
		{name: "2D=(2,2)", set: true, ilv: hsa.MakeDispatchInterleave2D(2, 2), is2D: true},
		{name: "2D=(2,3)", set: true, ilv: hsa.MakeDispatchInterleave2D(2, 3), is2D: true},
		{name: "2D=(3,2)", set: true, ilv: hsa.MakeDispatchInterleave2D(3, 2), is2D: true},
		{name: "2D=(3,3)", set: true, ilv: hsa.MakeDispatchInterleave2D(3, 3), is2D: true},
		{name: "2D=(4,2)", set: true, ilv: hsa.MakeDispatchInterleave2D(4, 2), is2D: true},
		{name: "2D=(2,4)", set: true, ilv: hsa.MakeDispatchInterleave2D(2, 4), is2D: true},
		{name: "2D=(2,2)+ord", set: true, ilv: hsa.MakeDispatchInterleave2D(2, 2), is2D: true, order: true},
		{name: "default_end", set: false},
	}

	const maxM, maxN, maxK = 18432, 10240, 2560
	xBuf, err := ctx.AllocVRAM(uint64(maxM) * maxK)
	if err != nil {
		t.Fatalf("AllocVRAM x: %v", err)
	}
	defer xBuf.Free()
	wBuf, err := ctx.AllocVRAM(uint64(maxN) * maxK)
	if err != nil {
		t.Fatalf("AllocVRAM w: %v", err)
	}
	defer wBuf.Free()
	yBuf, err := ctx.AllocHostFine(256 * 256 * 4)
	if err != nil {
		t.Fatalf("AllocHostFine ySmall: %v", err)
	}
	defer yBuf.Free()
	yBig, err := ctx.AllocVRAM(uint64(maxM) * maxN * 4)
	if err != nil {
		t.Fatalf("AllocVRAM yBig: %v", err)
	}
	defer yBig.Free()
	xsBuf, err := ctx.AllocVRAM(uint64(maxM) * (maxK / 256) * 4)
	if err != nil {
		t.Fatalf("AllocVRAM xs: %v", err)
	}
	defer xsBuf.Free()
	wsBuf, err := ctx.AllocVRAM(uint64(maxN) * (maxK / 256) * 4)
	if err != nil {
		t.Fatalf("AllocVRAM ws: %v", err)
	}
	defer wsBuf.Free()

	// Sanity check on 256x256x256 first (zero GPU fault / bit-exact verification)
	{
		hInit, err := ctx.AllocHostFine(256 * 256)
		if err != nil {
			t.Fatalf("AllocHostFine hInit: %v", err)
		}
		defer hInit.Free()
		fillPseudoBytes(hInit.Bytes(), 42)
		if err := ctx.SDMACopySync(xBuf.Ptr, true, hInit.Ptr, false, 256*256, ctx.DefaultSDMAEngine()); err != nil {
			t.Fatalf("SDMA x: %v", err)
		}
		if err := ctx.SDMACopySync(wBuf.Ptr, true, hInit.Ptr, false, 256*256, ctx.DefaultSDMAEngine()); err != nil {
			t.Fatalf("SDMA w: %v", err)
		}
		hSc, err := ctx.AllocHostFine(256 * 16 * 4)
		if err != nil {
			t.Fatalf("AllocHostFine hSc: %v", err)
		}
		defer hSc.Free()
		scF32 := hSc.F32Slice()
		for i := range scF32 {
			scF32[i] = 0.01
		}
		_ = ctx.SDMACopySync(xsBuf.Ptr, true, hSc.Ptr, false, uint64(len(scF32)*4), ctx.DefaultSDMAEngine())
		_ = ctx.SDMACopySync(wsBuf.Ptr, true, hSc.Ptr, false, uint64(len(scF32)*4), ctx.DefaultSDMAEngine())

		pc := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBuf.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: 256, N: 256, K: 256, Scale: 1.0,
		}
		var ref []float32
		for _, c := range cfgs {
			benchPM4(t, ctx, q, rec, tsPool, func() {
				if c.set {
					rec.SetDispatchInterleave(c.ilv, c.is2D, c.order)
				}
				_ = ctx.RecordDispatch(rec, kProd256, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 2, 2, 1)
				if c.set {
					rec.ResetDispatchInterleave()
				}
			}, 0, 1)
			got := make([]float32, 256*256)
			copy(got, yBuf.F32Slice()[:256*256])
			if ref == nil {
				ref = got
			} else {
				compareF32Exact(t, "sanity/"+c.name, got, ref)
			}
		}
		t.Logf("[Probe 1A Sanity] 256x256x256 PASS (all %d interleave configs bit-exact)", len(cfgs))
	}

	// Warm up GPU boost clocks thoroughly before timing!
	{
		pcWarm := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBig.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: 18432, N: 10240, K: 2560, Scale: 1.0,
		}
		benchPM4(t, ctx, q, rec, tsPool, func() {
			_ = ctx.RecordDispatch(rec, kProd256, unsafe.Pointer(&pcWarm), uint64(unsafe.Sizeof(pcWarm)), 80, 144, 1)
		}, 12, 1)
	}

	shapes := []struct {
		label   string
		M, N, K uint32
	}{
		{"18432x2560x2560", 18432, 2560, 2560},
		{"18432x10240x2560", 18432, 10240, 2560},
		{"4096x10240x2560", 4096, 10240, 2560},
	}

	for _, s := range shapes {
		gx, gy := (s.N+127)/128, (s.M+127)/128
		ops := 2.0 * float64(s.M) * float64(s.N) * float64(s.K)
		pc := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBig.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: s.M, N: s.N, K: s.K, Scale: 1.0,
		}
		t.Logf("=== [Probe 1A Interleave] Prod256 %s (grid=%dx%d) ===", s.label, gx, gy)
		var baseMed float64
		for _, c := range cfgs {
			minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
				if c.set {
					rec.SetDispatchInterleave(c.ilv, c.is2D, c.order)
				}
				_ = ctx.RecordDispatch(rec, kProd256, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, gy, 1)
				if c.set {
					rec.ResetDispatchInterleave()
				}
			}, 2, 7)
			if baseMed == 0 {
				baseMed = medUS
			}
			tops := (ops / 1e12) / (medUS / 1e6)
			t.Logf("  %-14s | min=%8.1f us med=%8.1f us | %6.1f TOPS | %+6.2f%%",
				c.name, minUS, medUS, tops, (medUS-baseMed)/baseMed*100)
		}
	}

	// Compare SW swizzle vs HW 2D interleave on Row GEMM (18432x10240x2560)
	{
		const M, N, K = uint32(18432), uint32(10240), uint32(2560)
		gx, gy := (N+127)/128, (M+127)/128
		ops := 2.0 * float64(M) * float64(N) * float64(K)
		pc := GemmS8Kernarg{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBig.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: M, N: N, K: K, Scale: 1.0, GridN: gx, GridM: gy,
		}
		t.Logf("=== [Probe 1A SW-Swiz vs HW-2D] Row GEMM 18432x10240x2560 ===")
		for _, k := range []struct {
			label  string
			kern   *hsa.Kernel
			lgx, lgy uint32
		}{
			{"SW_Swiz8", kRowSwiz, gx * 8, (gy + 7) / 8},
			{"SW_NoSwiz", kRowNoSwiz, gx, gy},
		} {
			for _, c := range []ilvCfg{
				cfgs[0], cfgs[1], cfgs[8], cfgs[9], cfgs[10], cfgs[11], cfgs[12], cfgs[15],
			} {
				minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
					if c.set {
						rec.SetDispatchInterleave(c.ilv, c.is2D, c.order)
					}
					_ = ctx.RecordDispatch(rec, k.kern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), k.lgx, k.lgy, 1)
					if c.set {
						rec.ResetDispatchInterleave()
					}
				}, 2, 7)
				tops := (ops / 1e12) / (medUS / 1e6)
				t.Logf("  %-9s %-14s | min=%8.1f us med=%8.1f us | %6.1f TOPS",
					k.label, c.name, minUS, medUS, tops)
			}
		}
	}
}

func TestProbeIssue135Sub1_ResourceLimits(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(16*1024, 16*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	kProd256, err := ctx.LoadSpec(BuildGemmS8ProdSpec(true))
	if err != nil {
		t.Fatalf("LoadSpec GemmS8Prod(true): %v", err)
	}
	defer kProd256.Destroy()
	kQ6K, err := ctx.LoadSpec(BuildMatVecQ6KT1FastSpec(4))
	if err != nil {
		t.Fatalf("LoadSpec Q6K_T1_16R: %v", err)
	}
	defer kQ6K.Destroy()
	kQ8, err := ctx.LoadSpec(BuildMatVecQ8SoABatchRawSpec(1))
	if err != nil {
		t.Fatalf("LoadSpec Q8_B1: %v", err)
	}
	defer kQ8.Destroy()

	const maxM, maxN, maxK = 18432, 10240, 2560
	wAllocBytes := uint64(maxN) * (maxK / 32) * 34 // >= both S8 and Q8_0 SoA
	xBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxK)
	defer xBuf.Free()
	wBuf, _ := ctx.AllocVRAM(wAllocBytes)
	defer wBuf.Free()
	yBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxN * 4)
	defer yBuf.Free()
	xsBuf, _ := ctx.AllocVRAM(uint64(maxM) * (maxK / 256) * 4)
	defer xsBuf.Free()
	wsBuf, _ := ctx.AllocVRAM(uint64(maxN) * (maxK / 256) * 4)
	defer wsBuf.Free()
	mvX, _ := ctx.AllocVRAM(uint64(maxK) * 4)
	defer mvX.Free()
	mvY, _ := ctx.AllocVRAM(uint64(maxN) * 4)
	defer mvY.Free()

	limCfgs := []struct {
		name             string
		wavesSH, tgPerCU uint32
	}{
		{"default(0,0)", 0, 0},
		{"tgPerCU=1", 0, 1},
		{"tgPerCU=2", 0, 2},
		{"tgPerCU=3", 0, 3},
		{"tgPerCU=4", 0, 4},
		{"tgPerCU=6", 0, 6},
		{"wavesSH=64", 64, 0},
		{"wavesSH=96", 96, 0},
		{"wavesSH=128", 128, 0},
		{"wavesSH=160", 160, 0},
		{"wavesSH=192", 192, 0},
	}

	for _, s := range []struct {
		label   string
		M, N, K uint32
	}{
		{"18432x2560x2560", 18432, 2560, 2560},
		{"4096x10240x2560", 4096, 10240, 2560},
	} {
		gx, gy := (s.N+127)/128, (s.M+127)/128
		ops := 2.0 * float64(s.M) * float64(s.N) * float64(s.K)
		pc := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBuf.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: s.M, N: s.N, K: s.K, Scale: 1.0,
		}
		t.Logf("=== [Probe 1B ResourceLimits] Prod256 %s ===", s.label)
		var baseMed float64
		for _, lc := range limCfgs {
			lim := hsa.MakeResourceLimits(lc.wavesSH, lc.tgPerCU)
			minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
				rec.SetResourceLimits(lim)
				_ = ctx.RecordDispatch(rec, kProd256, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, gy, 1)
				rec.SetResourceLimits(0)
			}, 2, 7)
			if baseMed == 0 {
				baseMed = medUS
			}
			tops := (ops / 1e12) / (medUS / 1e6)
			t.Logf("  %-14s | min=%8.1f us med=%8.1f us | %6.1f TOPS | %+6.2f%%",
				lc.name, minUS, medUS, tops, (medUS-baseMed)/baseMed*100)
		}
	}

	// Decode MatVec BW probes (N=10240, K=2560)
	const mvN, mvK = uint32(10240), uint32(2560)
	mvPC := MatVecPushConst{
		WAddr: wBuf.Addr, XAddr: mvX.Addr, YAddr: mvY.Addr,
		Rows: mvN, Cols: mvK, Scale: 1.0,
	}
	for _, mk := range []struct {
		name string
		kern *hsa.Kernel
		gx   uint32
		bytes float64
	}{
		{"Q6K_T1_16R", kQ6K, (mvN + 15) / 16, float64(mvN) * float64(mvK/256) * 210},
		{"Q8_B1", kQ8, (mvN + 7) / 8, float64(mvN) * float64(mvK/32) * 34},
	} {
		t.Logf("=== [Probe 1B ResourceLimits] %s (%dx%d, %.1f MiB) ===", mk.name, mvN, mvK, mk.bytes/(1024*1024))
		var baseMed float64
		for _, lc := range limCfgs {
			lim := hsa.MakeResourceLimits(lc.wavesSH, lc.tgPerCU)
			minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
				rec.SetResourceLimits(lim)
				_ = ctx.RecordDispatch(rec, mk.kern, unsafe.Pointer(&mvPC), uint64(unsafe.Sizeof(mvPC)), mk.gx, 1, 1)
				rec.SetResourceLimits(0)
			}, 3, 15)
			if baseMed == 0 {
				baseMed = medUS
			}
			gbps := (mk.bytes / 1e9) / (medUS / 1e6)
			t.Logf("  %-14s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
				lc.name, minUS, medUS, gbps, (medUS-baseMed)/baseMed*100)
		}
	}
}

func TestProbeIssue135Sub1_TemporalHints(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(16*1024, 16*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	const maxM, maxN, maxK = 18432, 10240, 2560
	wAllocBytes := uint64(maxN) * (maxK / 32) * 34 // >= both S8 and Q8_0 SoA
	xBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxK)
	defer xBuf.Free()
	wBuf, _ := ctx.AllocVRAM(wAllocBytes)
	defer wBuf.Free()
	yBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxN * 4)
	defer yBuf.Free()
	xsBuf, _ := ctx.AllocVRAM(uint64(maxM) * (maxK / 256) * 4)
	defer xsBuf.Free()
	wsBuf, _ := ctx.AllocVRAM(uint64(maxN) * (maxK / 256) * 4)
	defer wsBuf.Free()
	mvX, _ := ctx.AllocVRAM(16 * uint64(maxK) * 4)
	defer mvX.Free()
	mvY, _ := ctx.AllocVRAM(16 * uint64(maxN) * 4)
	defer mvY.Free()

	// 1. GemmS8 Prod256 (TH_X, TH_W)
	thPairs := [][2]uint32{
		{rdna4.THDefault, rdna4.THDefault},
		{rdna4.THLoadHT, rdna4.THLoadNT},
		{rdna4.THLoadHT, rdna4.THLoadLU},
		{rdna4.THLoadNTHT, rdna4.THLoadNT},
		{rdna4.THLoadNTHT, rdna4.THLoadLU},
		{rdna4.THDefault, rdna4.THLoadNT},
		{rdna4.THDefault, rdna4.THLoadLU},
		{rdna4.THLoadRTNT, rdna4.THLoadNT},
		{rdna4.THLoadNTRT, rdna4.THLoadNT},
		{rdna4.THLoadHT, rdna4.THDefault},
	}
	gemmKerns := make([]*hsa.Kernel, len(thPairs))
	for i, p := range thPairs {
		k, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, p[0], p[1]))
		if err != nil {
			t.Fatalf("LoadSpec GemmS8 TH(%s,%s): %v", thName(p[0]), thName(p[1]), err)
		}
		gemmKerns[i] = k
		defer k.Destroy()
	}

	for _, s := range []struct {
		label   string
		M, N, K uint32
	}{
		{"18432x2560x2560", 18432, 2560, 2560},
		{"18432x10240x2560", 18432, 10240, 2560},
		{"4096x10240x2560", 4096, 10240, 2560},
	} {
		gx, gy := (s.N+127)/128, (s.M+127)/128
		ops := 2.0 * float64(s.M) * float64(s.N) * float64(s.K)
		pc := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wBuf.Addr, YAddr: yBuf.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: s.M, N: s.N, K: s.K, Scale: 1.0,
		}
		t.Logf("=== [Probe 1C TH] GemmS8Prod256 %s ===", s.label)
		var baseMed float64
		for i, p := range thPairs {
			minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
				_ = ctx.RecordDispatch(rec, gemmKerns[i], unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, gy, 1)
			}, 2, 7)
			if baseMed == 0 {
				baseMed = medUS
			}
			tops := (ops / 1e12) / (medUS / 1e6)
			t.Logf("  X=%-5s W=%-5s | min=%8.1f us med=%8.1f us | %6.1f TOPS | %+6.2f%%",
				thName(p[0]), thName(p[1]), minUS, medUS, tops, (medUS-baseMed)/baseMed*100)
		}
	}

	// 2. MatVec Q6K_T1_16R (currently THDefault on QL/QH/X!)
	const mvN, mvK = uint32(10240), uint32(2560)
	mvPC := MatVecPushConst{
		WAddr: wBuf.Addr, XAddr: mvX.Addr, YAddr: mvY.Addr,
		Rows: mvN, Cols: mvK, Scale: 1.0,
	}
	mvBytesQ6K := float64(mvN) * float64(mvK/256) * 210
	mvBytesQ8 := float64(mvN) * float64(mvK/32) * 34
	q6kTH := [][2]uint32{
		{rdna4.THDefault, rdna4.THDefault},
		{rdna4.THLoadNT, rdna4.THDefault},
		{rdna4.THLoadLU, rdna4.THDefault},
		{rdna4.THLoadRTNT, rdna4.THDefault},
		{rdna4.THLoadNTRT, rdna4.THDefault},
		{rdna4.THLoadNT, rdna4.THLoadHT},
		{rdna4.THLoadLU, rdna4.THLoadHT},
		{rdna4.THLoadNT, rdna4.THLoadNTHT},
		{rdna4.THLoadLU, rdna4.THLoadNTHT},
	}
	t.Logf("=== [Probe 1C TH] MatVecQ6K_T1_16R (%dx%d, %.1f MiB) ===", mvN, mvK, mvBytesQ6K/(1024*1024))
	var baseQ6K float64
	for _, p := range q6kTH {
		k, err := ctx.LoadSpec(buildMatVecQ6K2RT1RawCoreTH(fmt.Sprintf("Q6K_16R_%s_%s", thName(p[0]), thName(p[1])), 4, p[0], p[1]))
		if err != nil {
			t.Fatalf("LoadSpec Q6K: %v", err)
		}
		minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
			_ = ctx.RecordDispatch(rec, k, unsafe.Pointer(&mvPC), uint64(unsafe.Sizeof(mvPC)), (mvN+15)/16, 1, 1)
		}, 3, 15)
		k.Destroy()
		if baseQ6K == 0 {
			baseQ6K = medUS
		}
		t.Logf("  W=%-5s X=%-5s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			thName(p[0]), thName(p[1]), minUS, medUS, (mvBytesQ6K/1e9)/(medUS/1e6), (medUS-baseQ6K)/baseQ6K*100)
	}

	// 3. MatVec Q6K_CoopV2_4W_4R (BatchT=4, currently THDefault!)
	t.Logf("=== [Probe 1C TH] MatVecQ6K_CoopV2_4W_4R BatchT=4 (%dx%d) ===", mvN, mvK)
	coopPC := MatVecCoopPushConst{
		WAddr: wBuf.Addr, XAddr: mvX.Addr, YAddr: mvY.Addr,
		Rows: mvN, Cols: mvK, Scale: 1.0, BatchT: 4,
	}
	var baseQ6KC float64
	for _, wTH := range []uint32{rdna4.THDefault, rdna4.THLoadNT, rdna4.THLoadLU, rdna4.THLoadRTNT, rdna4.THLoadNTRT} {
		k, err := ctx.LoadSpec(buildMatVecQ6K2RCoopRawCoreTH(fmt.Sprintf("Q6K_Coop_%s", thName(wTH)), 4, wTH, rdna4.THDefault))
		if err != nil {
			t.Fatalf("LoadSpec Q6K_Coop: %v", err)
		}
		minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
			_ = ctx.RecordDispatch(rec, k, unsafe.Pointer(&coopPC), uint64(unsafe.Sizeof(coopPC)), (mvN+15)/16, 1, 1)
		}, 3, 15)
		k.Destroy()
		if baseQ6KC == 0 {
			baseQ6KC = medUS
		}
		t.Logf("  W=%-5s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			thName(wTH), minUS, medUS, (mvBytesQ6K/1e9)/(medUS/1e6), (medUS-baseQ6KC)/baseQ6KC*100)
	}

	// 4. MatVec Q8_SoA_B1 (currently THLoadNT on W, THDefault on X)
	t.Logf("=== [Probe 1C TH] MatVecQ8_SoA_B1 (%dx%d, %.1f MiB) ===", mvN, mvK, mvBytesQ8/(1024*1024))
	var baseQ8 float64
	for _, p := range [][2]uint32{
		{rdna4.THLoadNT, rdna4.THDefault},
		{rdna4.THDefault, rdna4.THDefault},
		{rdna4.THLoadLU, rdna4.THDefault},
		{rdna4.THLoadRTNT, rdna4.THDefault},
		{rdna4.THLoadNTRT, rdna4.THDefault},
		{rdna4.THLoadNT, rdna4.THLoadHT},
		{rdna4.THLoadLU, rdna4.THLoadHT},
		{rdna4.THLoadNT, rdna4.THLoadNTHT},
	} {
		k, err := ctx.LoadSpec(buildMatVecQ8SoARawCoreTH(fmt.Sprintf("Q8_B1_%s_%s", thName(p[0]), thName(p[1])), 2, 1, false, p[0], p[1]))
		if err != nil {
			t.Fatalf("LoadSpec Q8_B1: %v", err)
		}
		minUS, medUS := benchPM4(t, ctx, q, rec, tsPool, func() {
			_ = ctx.RecordDispatch(rec, k, unsafe.Pointer(&mvPC), uint64(unsafe.Sizeof(mvPC)), (mvN+7)/8, 1, 1)
		}, 3, 15)
		k.Destroy()
		if baseQ8 == 0 {
			baseQ8 = medUS
		}
		t.Logf("  W=%-5s X=%-5s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			thName(p[0]), thName(p[1]), minUS, medUS, (mvBytesQ8/1e9)/(medUS/1e6), (medUS-baseQ8)/baseQ8*100)
	}
}

// TestProbeIssue135Sub1_Verify runs strict interleaved A/B confirmation with:
//   - 3-round interleaved ordering (eliminates thermal/clock drift bias)
//   - > 200 MiB rotating cold weight buffers for Decode MatVec (eliminates 64 MB L2 repeat bias!)
func TestProbeIssue135Sub1_Verify(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(64)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	const maxM, maxN, maxK = 18432, 10240, 2560
	xBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxK)
	defer xBuf.Free()
	yBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxN * 4)
	defer yBuf.Free()
	xsBuf, _ := ctx.AllocVRAM(uint64(maxM) * (maxK / 256) * 4)
	defer xsBuf.Free()
	wsBuf, _ := ctx.AllocVRAM(uint64(maxN) * (maxK / 256) * 4)
	defer wsBuf.Free()

	// 8 distinct matrices totaling ~223 MiB (> 3x 64 MB Infinity Cache!)
	const nSlots = 8
	slotBytes := (uint64(maxN)*(maxK/32)*34 + 4095) &^ 4095
	wRing, err := ctx.AllocVRAM(slotBytes * nSlots)
	if err != nil {
		t.Fatalf("AllocVRAM wRing: %v", err)
	}
	defer wRing.Free()
	mvX, _ := ctx.AllocVRAM(16 * uint64(maxK) * 4)
	defer mvX.Free()
	mvY, _ := ctx.AllocVRAM(16 * uint64(maxN) * 4)
	defer mvY.Free()

	// Thorough clock warmup
	kProdRT, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, rdna4.THDefault, rdna4.THDefault))
	if err != nil {
		t.Fatalf("LoadSpec kProdRT: %v", err)
	}
	defer kProdRT.Destroy()
	kProdHTW, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, rdna4.THDefault, rdna4.THLoadHT))
	if err != nil {
		t.Fatalf("LoadSpec kProdHTW: %v", err)
	}
	defer kProdHTW.Destroy()
	kProdHTXW, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, rdna4.THLoadHT, rdna4.THLoadHT))
	if err != nil {
		t.Fatalf("LoadSpec kProdHTXW: %v", err)
	}
	defer kProdHTXW.Destroy()
	kProdHTX, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, rdna4.THLoadHT, rdna4.THDefault))
	if err != nil {
		t.Fatalf("LoadSpec kProdHTX: %v", err)
	}
	defer kProdHTX.Destroy()
	kProdNTHX, err := ctx.LoadSpec(buildGemmS8ProdSpecTH(true, rdna4.THLoadNTHT, rdna4.THDefault))
	if err != nil {
		t.Fatalf("LoadSpec kProdNTHX: %v", err)
	}
	defer kProdNTHX.Destroy()

	{
		pcW := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wRing.Addr, YAddr: yBuf.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: 18432, N: 10240, K: 2560, Scale: 1.0,
		}
		benchPM4(t, ctx, q, rec, tsPool, func() {
			_ = ctx.RecordDispatch(rec, kProdRT, unsafe.Pointer(&pcW), uint64(unsafe.Sizeof(pcW)), 80, 144, 1)
		}, 10, 1)
	}

	// 1. Interleaved A/B: GemmS8Prod256 wavesSH / Interleave / TH
	type gemmCfg struct {
		name  string
		kern  *hsa.Kernel
		lim   uint32
		ilv   uint32
		hasI  bool
		is2D  bool
		order bool
	}
	gemmCfgs := []gemmCfg{
		{name: "base(RT,RT,0)", kern: kProdRT},
		{name: "wavesSH=128", kern: kProdRT, lim: hsa.MakeResourceLimits(128, 0)},
		{name: "wavesSH=144", kern: kProdRT, lim: hsa.MakeResourceLimits(144, 0)},
		{name: "wavesSH=160", kern: kProdRT, lim: hsa.MakeResourceLimits(160, 0)},
		{name: "wavesSH=176", kern: kProdRT, lim: hsa.MakeResourceLimits(176, 0)},
		{name: "wavesSH=192", kern: kProdRT, lim: hsa.MakeResourceLimits(192, 0)},
		{name: "wavesSH=224", kern: kProdRT, lim: hsa.MakeResourceLimits(224, 0)},
		{name: "wavesSH=256", kern: kProdRT, lim: hsa.MakeResourceLimits(256, 0)},
		{name: "tgPerCU=2", kern: kProdRT, lim: hsa.MakeResourceLimits(0, 2)},
		{name: "tgPerCU=3", kern: kProdRT, lim: hsa.MakeResourceLimits(0, 3)},
		{name: "2D=(2,2)", kern: kProdRT, ilv: hsa.MakeDispatchInterleave2D(2, 2), hasI: true, is2D: true},
		{name: "2D=(2,3)", kern: kProdRT, ilv: hsa.MakeDispatchInterleave2D(2, 3), hasI: true, is2D: true},
		{name: "2D=(3,2)", kern: kProdRT, ilv: hsa.MakeDispatchInterleave2D(3, 2), hasI: true, is2D: true},
		{name: "1D=64", kern: kProdRT, ilv: hsa.MakeDispatchInterleave1D(64), hasI: true},
		{name: "TH(RT,HT)", kern: kProdHTW},
		{name: "TH(HT,HT)", kern: kProdHTXW},
		{name: "TH(HT,RT)", kern: kProdHTX},
		{name: "TH(NT_HT,RT)", kern: kProdNTHX},
	}

	for _, s := range []struct {
		label   string
		M, N, K uint32
	}{
		{"18432x2560x2560", 18432, 2560, 2560},
		{"4096x10240x2560", 4096, 10240, 2560},
		{"18432x10240x2560", 18432, 10240, 2560},
	} {
		gx, gy := (s.N+127)/128, (s.M+127)/128
		ops := 2.0 * float64(s.M) * float64(s.N) * float64(s.K)
		pc := PrefillGemmPushConst{
			XAddr: xBuf.Addr, WAddr: wRing.Addr, YAddr: yBuf.Addr,
			XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
			M: s.M, N: s.N, K: s.K, Scale: 1.0,
		}
		samples := make([][]float64, len(gemmCfgs))
		for round := 0; round < 5; round++ {
			for idx, c := range gemmCfgs {
				// Forward on even rounds, reverse on odd rounds to cancel thermal drift
				ci := idx
				if round%2 == 1 {
					ci = len(gemmCfgs) - 1 - idx
					c = gemmCfgs[ci]
				}
				rec.Reset()
				ctx.RecordWriteTimestamp(rec, tsPool, 0)
				if c.lim != 0 {
					rec.SetResourceLimits(c.lim)
				}
				if c.hasI {
					rec.SetDispatchInterleave(c.ilv, c.is2D, c.order)
				}
				_ = ctx.RecordDispatch(rec, c.kern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, gy, 1)
				if c.hasI {
					rec.ResetDispatchInterleave()
				}
				if c.lim != 0 {
					rec.SetResourceLimits(0)
				}
				ctx.RecordWriteTimestamp(rec, tsPool, 1)
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("gemm verify %s %s: %v", s.label, c.name, err)
				}
				ts := tsPool.Read(0, 2)
				samples[ci] = append(samples[ci], hsa.PM4TicksToUS(ts[1]-ts[0]))
			}
		}
		t.Logf("=== [Verify Interleaved 5r] GemmS8Prod256 %s ===", s.label)
		_, baseMed := medianFloat64(samples[0])
		for i, c := range gemmCfgs {
			minUS, medUS := medianFloat64(samples[i])
			tops := (ops / 1e12) / (medUS / 1e6)
			t.Logf("  %-14s | min=%8.1f us med=%8.1f us | %6.1f TOPS | %+6.2f%%",
				c.name, minUS, medUS, tops, (medUS-baseMed)/baseMed*100)
		}
	}

	// 2. Cold-streaming Decode MatVec (> 200 MiB ring, zero L2 repeat hits!)
	const mvN, mvK = uint32(10240), uint32(2560)
	runColdRing := func(label string, kern *hsa.Kernel, gx uint32, bytes float64, lim uint32, isCoop bool) (minUS, medUS float64) {
		var perSlot []float64
		for round := 0; round < 3; round++ {
			rec.Reset()
			if lim != 0 {
				rec.SetResourceLimits(lim)
			}
			for sl := 0; sl < nSlots; sl++ {
				ctx.RecordWriteTimestamp(rec, tsPool, uint32(sl*2))
				wAddr := wRing.Addr + uint64(sl)*slotBytes
				if isCoop {
					pc := MatVecCoopPushConst{WAddr: wAddr, XAddr: mvX.Addr, YAddr: mvY.Addr, Rows: mvN, Cols: mvK, Scale: 1.0, BatchT: 4}
					_ = ctx.RecordDispatch(rec, kern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, 1, 1)
				} else {
					pc := MatVecPushConst{WAddr: wAddr, XAddr: mvX.Addr, YAddr: mvY.Addr, Rows: mvN, Cols: mvK, Scale: 1.0}
					_ = ctx.RecordDispatch(rec, kern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, 1, 1)
				}
				ctx.RecordWriteTimestamp(rec, tsPool, uint32(sl*2+1))
				rec.CSPartialFlush()
			}
			if lim != 0 {
				rec.SetResourceLimits(0)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("cold %s: %v", label, err)
			}
			ts := tsPool.Read(0, nSlots*2)
			for sl := 0; sl < nSlots; sl++ {
				perSlot = append(perSlot, hsa.PM4TicksToUS(ts[sl*2+1]-ts[sl*2]))
			}
		}
		return medianFloat64(perSlot)
	}

	mvBytesQ6K := float64(mvN) * float64(mvK/256) * 210
	mvBytesQ8 := float64(mvN) * float64(mvK/32) * 34

	t.Logf("=== [Verify Cold 223MiB Ring] MatVecQ6K_T1_16R (10240x2560) ===")
	var baseColdQ6K float64
	for _, tc := range []struct {
		name     string
		wTH, xTH uint32
		lim      uint32
	}{
		{"RT/RT lim=0", rdna4.THDefault, rdna4.THDefault, 0},
		{"NT/RT lim=0", rdna4.THLoadNT, rdna4.THDefault, 0},
		{"LU/RT lim=0", rdna4.THLoadLU, rdna4.THDefault, 0},
		{"RT_NT/RT lim=0", rdna4.THLoadRTNT, rdna4.THDefault, 0},
		{"NT_RT/RT lim=0", rdna4.THLoadNTRT, rdna4.THDefault, 0},
		{"NT/HT lim=0", rdna4.THLoadNT, rdna4.THLoadHT, 0},
		{"LU/HT lim=0", rdna4.THLoadLU, rdna4.THLoadHT, 0},
		{"RT/HT lim=0", rdna4.THDefault, rdna4.THLoadHT, 0},
		{"RT/RT tg=3", rdna4.THDefault, rdna4.THDefault, hsa.MakeResourceLimits(0, 3)},
		{"RT/RT wSH=160", rdna4.THDefault, rdna4.THDefault, hsa.MakeResourceLimits(160, 0)},
	} {
		k, err := ctx.LoadSpec(buildMatVecQ6K2RT1RawCoreTH("ColdQ6K", 4, tc.wTH, tc.xTH))
		if err != nil {
			t.Fatalf("LoadSpec ColdQ6K: %v", err)
		}
		minUS, medUS := runColdRing(tc.name, k, (mvN+15)/16, mvBytesQ6K, tc.lim, false)
		k.Destroy()
		if baseColdQ6K == 0 {
			baseColdQ6K = medUS
		}
		t.Logf("  %-15s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			tc.name, minUS, medUS, (mvBytesQ6K/1e9)/(medUS/1e6), (medUS-baseColdQ6K)/baseColdQ6K*100)
	}

	t.Logf("=== [Verify Cold 223MiB Ring] MatVecQ6K_CoopV2_4W_4R BatchT=4 ===")
	var baseColdQ6KC float64
	for _, tc := range []struct {
		name string
		wTH  uint32
		lim  uint32
	}{
		{"RT lim=0", rdna4.THDefault, 0},
		{"NT lim=0", rdna4.THLoadNT, 0},
		{"LU lim=0", rdna4.THLoadLU, 0},
		{"RT_NT lim=0", rdna4.THLoadRTNT, 0},
		{"NT_RT lim=0", rdna4.THLoadNTRT, 0},
		{"RT tg=3", rdna4.THDefault, hsa.MakeResourceLimits(0, 3)},
	} {
		k, err := ctx.LoadSpec(buildMatVecQ6K2RCoopRawCoreTH("ColdQ6KCoop", 4, tc.wTH, rdna4.THDefault))
		if err != nil {
			t.Fatalf("LoadSpec ColdQ6KCoop: %v", err)
		}
		minUS, medUS := runColdRing(tc.name, k, (mvN+15)/16, mvBytesQ6K, tc.lim, true)
		k.Destroy()
		if baseColdQ6KC == 0 {
			baseColdQ6KC = medUS
		}
		t.Logf("  %-15s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			tc.name, minUS, medUS, (mvBytesQ6K/1e9)/(medUS/1e6), (medUS-baseColdQ6KC)/baseColdQ6KC*100)
	}

	t.Logf("=== [Verify Cold 223MiB Ring] MatVecQ8_SoA_B1 (10240x2560) ===")
	var baseColdQ8 float64
	for _, tc := range []struct {
		name     string
		wTH, xTH uint32
		lim      uint32
	}{
		{"NT/RT lim=0", rdna4.THLoadNT, rdna4.THDefault, 0},
		{"RT/RT lim=0", rdna4.THDefault, rdna4.THDefault, 0},
		{"LU/RT lim=0", rdna4.THLoadLU, rdna4.THDefault, 0},
		{"RT_NT/RT lim=0", rdna4.THLoadRTNT, rdna4.THDefault, 0},
		{"NT_RT/RT lim=0", rdna4.THLoadNTRT, rdna4.THDefault, 0},
		{"NT/HT lim=0", rdna4.THLoadNT, rdna4.THLoadHT, 0},
		{"LU/HT lim=0", rdna4.THLoadLU, rdna4.THLoadHT, 0},
		{"NT/RT tg=3", rdna4.THLoadNT, rdna4.THDefault, hsa.MakeResourceLimits(0, 3)},
		{"NT/RT wSH=160", rdna4.THLoadNT, rdna4.THDefault, hsa.MakeResourceLimits(160, 0)},
	} {
		k, err := ctx.LoadSpec(buildMatVecQ8SoARawCoreTH("ColdQ8", 2, 1, false, tc.wTH, tc.xTH))
		if err != nil {
			t.Fatalf("LoadSpec ColdQ8: %v", err)
		}
		minUS, medUS := runColdRing(tc.name, k, (mvN+7)/8, mvBytesQ8, tc.lim, false)
		k.Destroy()
		if baseColdQ8 == 0 {
			baseColdQ8 = medUS
		}
		t.Logf("  %-15s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
			tc.name, minUS, medUS, (mvBytesQ8/1e9)/(medUS/1e6), (medUS-baseColdQ8)/baseColdQ8*100)
	}
}

func TestProbeIssue135Sub1_DeepDive(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(64)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	const maxM, maxN, maxK = 18432, 10240, 2560
	xBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxK)
	defer xBuf.Free()
	yBuf, _ := ctx.AllocVRAM(uint64(maxM) * maxN * 4)
	defer yBuf.Free()
	xsBuf, _ := ctx.AllocVRAM(uint64(maxM) * (maxK / 256) * 4)
	defer xsBuf.Free()
	wsBuf, _ := ctx.AllocVRAM(uint64(maxN) * (maxK / 256) * 4)
	defer wsBuf.Free()
	const nSlots = 8
	slotBytes := (uint64(maxN)*(maxK/32)*34 + 4095) &^ 4095
	wRing, _ := ctx.AllocVRAM(slotBytes * nSlots)
	defer wRing.Free()
	mvX, _ := ctx.AllocVRAM(16 * uint64(maxK) * 4)
	defer mvX.Free()
	mvY, _ := ctx.AllocVRAM(16 * uint64(maxN) * 4)
	defer mvY.Free()

	// 1. Fine-grained wavesSH sweep on GemmS8Prod256 (18432x10240x2560) — interleaved 7 rounds!
	kProd, _ := ctx.LoadSpec(BuildGemmS8ProdSpec(true))
	defer kProd.Destroy()
	pcG := PrefillGemmPushConst{
		XAddr: xBuf.Addr, WAddr: wRing.Addr, YAddr: yBuf.Addr,
		XScaleAddr: xsBuf.Addr, WScaleAddr: wsBuf.Addr,
		M: 18432, N: 10240, K: 2560, Scale: 1.0,
	}
	benchPM4(t, ctx, q, rec, tsPool, func() {
		_ = ctx.RecordDispatch(rec, kProd, unsafe.Pointer(&pcG), uint64(unsafe.Sizeof(pcG)), 80, 144, 1)
	}, 10, 1)

	wVals := []uint32{0, 128, 160, 192, 208, 224, 232, 240, 256, 288, 320, 512, 1023}
	gSamples := make([][]float64, len(wVals))
	for r := 0; r < 7; r++ {
		for idx := range wVals {
			ci := idx
			if r%2 == 1 {
				ci = len(wVals) - 1 - idx
			}
			lim := hsa.MakeResourceLimits(wVals[ci], 0)
			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			if wVals[ci] != 0 {
				rec.SetResourceLimits(lim)
			}
			_ = ctx.RecordDispatch(rec, kProd, unsafe.Pointer(&pcG), uint64(unsafe.Sizeof(pcG)), 80, 144, 1)
			if wVals[ci] != 0 {
				rec.SetResourceLimits(0)
			}
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("wavesSH=%d: %v", wVals[ci], err)
			}
			ts := tsPool.Read(0, 2)
			gSamples[ci] = append(gSamples[ci], hsa.PM4TicksToUS(ts[1]-ts[0]))
		}
	}
	t.Log("=== [DeepDive 1] GemmS8Prod256 18432x10240x2560 wavesSH (7r interleaved) ===")
	ops := 2.0 * 18432 * 10240 * 2560
	_, baseG := medianFloat64(gSamples[0])
	for i, w := range wVals {
		mn, md := medianFloat64(gSamples[i])
		t.Logf("  wSH=%4d | min=%8.1f us med=%8.1f us | %6.1f TOPS | %+6.2f%%", w, mn, md, (ops/1e12)/(md/1e6), (md-baseG)/baseG*100)
	}

	// 2. Verify TH x ResourceLimits strictly with 10-slot cold ring (discard round 0, measure rounds 1..4)
	mvN, mvK := uint32(10240), uint32(2560)
	runStrictCold := func(kern *hsa.Kernel, gx uint32, lim uint32) (minUS, medUS float64) {
		var vals []float64
		for r := 0; r < 5; r++ {
			rec.Reset()
			if lim != 0 {
				rec.SetResourceLimits(lim)
			}
			for sl := 0; sl < nSlots; sl++ {
				ctx.RecordWriteTimestamp(rec, tsPool, uint32(sl*2))
				pc := MatVecPushConst{WAddr: wRing.Addr + uint64(sl)*slotBytes, XAddr: mvX.Addr, YAddr: mvY.Addr, Rows: mvN, Cols: mvK, Scale: 1.0}
				_ = ctx.RecordDispatch(rec, kern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), gx, 1, 1)
				ctx.RecordWriteTimestamp(rec, tsPool, uint32(sl*2+1))
				rec.CSPartialFlush()
			}
			if lim != 0 {
				rec.SetResourceLimits(0)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("strictCold: %v", err)
			}
			if r == 0 {
				continue // discard warmup round
			}
			ts := tsPool.Read(0, nSlots*2)
			for sl := 0; sl < nSlots; sl++ {
				vals = append(vals, hsa.PM4TicksToUS(ts[sl*2+1]-ts[sl*2]))
			}
		}
		return medianFloat64(vals)
	}

	mvBytesQ6K := float64(mvN) * float64(mvK/256) * 210
	mvBytesQ8 := float64(mvN) * float64(mvK/32) * 34

	for _, kind := range []string{"Q6K_16R", "Q8_B1"} {
		t.Logf("=== [DeepDive 2] Strict Cold 223MiB %s ===", kind)
		combos := []struct {
			name string
			wTH  uint32
			lim  uint32
		}{
			{"RT lim=0", rdna4.THDefault, 0},
			{"NT lim=0", rdna4.THLoadNT, 0},
			{"RT_NT lim=0", rdna4.THLoadRTNT, 0},
			{"NT_RT lim=0", rdna4.THLoadNTRT, 0},
			{"RT tg=3", rdna4.THDefault, hsa.MakeResourceLimits(0, 3)},
			{"NT tg=3", rdna4.THLoadNT, hsa.MakeResourceLimits(0, 3)},
			{"RT_NT tg=3", rdna4.THLoadRTNT, hsa.MakeResourceLimits(0, 3)},
			{"RT_NT wSH=224", rdna4.THLoadRTNT, hsa.MakeResourceLimits(224, 0)},
			{"NT wSH=160", rdna4.THLoadNT, hsa.MakeResourceLimits(160, 0)},
			{"RT_NT wSH=160", rdna4.THLoadRTNT, hsa.MakeResourceLimits(160, 0)},
		}
		var base float64
		for _, c := range combos {
			var spec rdna4.KernelSpec
			var gx uint32
			var bytes float64
			if kind == "Q6K_16R" {
				spec = buildMatVecQ6K2RT1RawCoreTH("DD_Q6K", 4, c.wTH, rdna4.THDefault)
				gx, bytes = (mvN+15)/16, mvBytesQ6K
			} else {
				spec = buildMatVecQ8SoARawCoreTH("DD_Q8", 2, 1, false, c.wTH, rdna4.THDefault)
				gx, bytes = (mvN+7)/8, mvBytesQ8
			}
			k, err := ctx.LoadSpec(spec)
			if err != nil {
				t.Fatalf("LoadSpec %s: %v", kind, err)
			}
			mn, md := runStrictCold(k, gx, c.lim)
			k.Destroy()
			if base == 0 {
				base = md
			}
			t.Logf("  %-14s | min=%6.1f us med=%6.1f us | %6.1f GB/s | %+6.2f%%",
				c.name, mn, md, (bytes/1e9)/(md/1e6), (md-base)/base*100)
		}
	}
}
