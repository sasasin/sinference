package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront4BDecodeMicrobench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(1024*1024, 256*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		BuildMoEUniqGateUpV2IQ2S16RRawSpec(),
		BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4),
		BuildMoEUniqDownV2IQ4NLRawSpec(),
		BuildMoEUniqDownV2IQ4NLFastRawSpec(8),
		BuildMoEUniqDownV2Q20RawSpec(),
		BuildMoEUniqDownV2Q20FastRawSpec(4, true),
		DecodeHCUpMixWMMADynSpec(false),
		DecodeHCUpMixWMMADynSpec(true),
		DecodeRouterShDotDynSpec(),
		DecodeHCDownSiLUSpec(1),
		DecodeHCDownSiLUSpec(4),
		DecodeHCDownSiLUSpec(6),
		DecodeHCUpMixSpec(1, false),
		DecodeHCUpMixSpec(4, false),
		DecodeHCUpMixSpec(8, false),
		DecodeHCUpMixSpec(8, true),
		DecodeRouterShDotSpec(1),
		DecodeRouterShDotSpec(4),
		DecodeRouterShDotSpec(8),
		MatVecQ8_0_SoA_BatchV2Spec(1),
		MatVecQ8_0_SoA_CoopFP16V3Spec(),
		MatVecQ8_0_SoA_CoopFP16V4Spec(),
		GPURouterPlanSpec(4),
		GPURouterPlanSpec(8),
		GPURouterPlanSpec(0),
	}
	for _, sp := range specs {
		t.Logf("Spec %-28s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%3d Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, sp.WGPModeZero, sp.MaxWGSize, len(sp.Code)*4)
	}

	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	kMap := make(map[string]*hsa.Kernel, len(specs))
	wgMap := make(map[string]uint32, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kMap[sp.Name] = k
		wgMap[sp.Name] = sp.MaxWGSize
	}

	// Allocate VRAM buffers large enough for all tests (no OOM).
	const (
		nExperts = 48
		ffnDim   = 640
		modelD   = 2560
		hcD      = 10240
		hcLR     = 320
	)
	// Per-expert weight stride (aligned to 4 KB): max(IQ2_S 640*820, IQ4_NL 2560*360) = 921,600 B
	const expStride = 1024 * 1024
	bW, err := ctx.AllocVRAM(nExperts * 2 * expStride)
	if err != nil {
		t.Fatalf("AllocVRAM W: %v", err)
	}
	defer bW.Free()

	hPat, err := ctx.AllocHostFine(16 << 20)
	if err != nil {
		t.Fatalf("AllocHostFine: %v", err)
	}
	defer hPat.Free()
	pb := hPat.Bytes()
	for i := 0; i < len(pb); i += 4 {
		pb[i] = 0x11
		pb[i+1] = 0x22
		pb[i+2] = 0x33
		pb[i+3] = 0x00
	}
	eng := ctx.DefaultSDMAEngine()
	for off := uint64(0); off < bW.Size; off += hPat.Size {
		n := hPat.Size
		if off+n > bW.Size {
			n = bW.Size - off
		}
		if err := ctx.SDMACopySync(unsafe.Add(bW.Ptr, off), true, hPat.Ptr, false, n, eng); err != nil {
			t.Fatalf("SDMACopySync W: %v", err)
		}
	}

	bX, err := ctx.AllocVRAM(16 * hcD * 4)
	if err != nil {
		t.Fatalf("AllocVRAM X: %v", err)
	}
	defer bX.Free()
	xf := hPat.F32Slice()[:16*hcD]
	for i := range xf {
		xf[i] = 0.01
	}
	if err := ctx.SDMACopySync(bX.Ptr, true, hPat.Ptr, false, 16*hcD*4, eng); err != nil {
		t.Fatalf("SDMACopySync X: %v", err)
	}

	bY, err := ctx.AllocVRAM(160 * modelD * 4)
	if err != nil {
		t.Fatalf("AllocVRAM Y: %v", err)
	}
	defer bY.Free()

	bXHost, err := ctx.AllocHostFine(16 * modelD * 4)
	if err != nil {
		t.Fatalf("AllocHostFine XHost: %v", err)
	}
	defer bXHost.Free()

	// LUTs (iq2s_grid_f16: 1024*16=16KB, iq2xxs_grid_f16: 256*16=4KB, iq2xxs_sign_f16: 128*16=2KB, iq4nl: 16B)
	bLut1, err := ctx.AllocVRAM(16384)
	if err != nil {
		t.Fatal(err)
	}
	defer bLut1.Free()
	bLut2, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatal(err)
	}
	defer bLut2.Free()

	// Host-accessible MoE plan + header + router buffers
	hPlan, err := ctx.AllocHostFine(160 * 64)
	if err != nil {
		t.Fatal(err)
	}
	defer hPlan.Free()
	hHdr, err := ctx.AllocHostFine(256)
	if err != nil {
		t.Fatal(err)
	}
	defer hHdr.Free()
	hExpTab, err := ctx.AllocHostFine(512 * 32)
	if err != nil {
		t.Fatal(err)
	}
	defer hExpTab.Free()
	hRed, err := ctx.AllocHostFine(160 * 8)
	if err != nil {
		t.Fatal(err)
	}
	defer hRed.Free()
	hRng, err := ctx.AllocHostFine(16 * 16)
	if err != nil {
		t.Fatal(err)
	}
	defer hRng.Free()
	hRouteOut, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatal(err)
	}
	defer hRouteOut.Free()
	hRouter, err := ctx.AllocVRAM(16 * 512 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer hRouter.Free()
	hShDot, err := ctx.AllocVRAM(16 * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer hShDot.Free()

	// Fill MoE plans for unique counts
	type uniqPlan struct {
		G, U, D uint64
		Count   uint32
		Pad     uint32
		Tok     [4]uint32
		Hid     [4]uint32
	}
	setupPlans := func(numUniq uint32, cnt uint32) {
		plans := unsafe.Slice((*uniqPlan)(hPlan.Ptr), nExperts)
		for u := uint32(0); u < numUniq; u++ {
			base := bW.Addr + uint64(u)*2*expStride
			plans[u] = uniqPlan{
				G: base, U: base + expStride, D: base,
				Count: cnt,
				Tok:   [4]uint32{0, 1, 2, 3},
				Hid:   [4]uint32{u * 4, u*4 + 1, u*4 + 2, u*4 + 3},
			}
		}
		hdr := hHdr.U32Slice()
		hdr[0] = numUniq * cnt
		hdr[1] = numUniq
	}

	// Fill expert table for GPURouterPlan (all VRAM hits)
	{
		type expEnt struct{ G, U, D, Pad uint64 }
		ents := unsafe.Slice((*expEnt)(hExpTab.Ptr), 512)
		for i := range ents {
			if i%5 != 0 {
				base := bW.Addr + uint64(i%nExperts)*2*expStride
				ents[i] = expEnt{G: base, U: base + expStride, D: base}
			}
		}
	}

	// Warm up GPU clocks (~100 ms sustained load)
	{
		kWarm := kMap["MatVecQ8SoAV2_B1"]
		pcWarm := MatVecPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: hcD, Cols: modelD, Scale: 1.0}
		rec.Reset()
		for i := 0; i < 400; i++ {
			_ = rec.DispatchDirectArgs(kWarm, 128, 1, 1, hcD/8, 1, 1, unsafe.Pointer(&pcWarm), uint64(unsafe.Sizeof(pcWarm)))
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup: %v", err)
		}
	}

	bench := func(label, kName string, gx, gy uint32, pc unsafe.Pointer, pcSz uint64, weightBytes uint64, iters int) {
		k := kMap[kName]
		lx := wgMap[kName]
		rec.Reset()
		for i := 0; i < 10; i++ {
			if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, 1, pc, pcSz); err != nil {
				t.Fatalf("warmup dispatch(%s): %v", label, err)
			}
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup(%s): %v", label, err)
		}
		rec.Reset()
		for i := 0; i < iters; i++ {
			if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, 1, pc, pcSz); err != nil {
				t.Fatalf("dispatch(%s): %v", label, err)
			}
			rec.BarrierCompute(true)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("timed(%s): %v", label, err)
		}
		us := float64(time.Since(t0).Microseconds()) / float64(iters)
		gbps := 0.0
		if weightBytes > 0 {
			gbps = (float64(weightBytes) / 1e9) / (us / 1e6)
		}
		t.Logf("%-42s: %7.2f us | %6.1f GB/s | %6.2f MB", label, us, gbps, float64(weightBytes)/1e6)
	}

	t.Log("=== Live Q8_0 SoA Roofline ===")
	{
		pc := MatVecPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: 10240, Cols: 2560, Scale: 1.0}
		wb := uint64(10240) * uint64(2560/32) * 34
		bench("Q8_T1_8R [10240x2560]", "MatVecQ8SoAV2_B1", 10240/8, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb, 100)
	}

	t.Log("=== MatVecQ8SoA CoopV3 vs CoopV4 ===")
	for _, shape := range [][2]uint32{{10240, 2560}, {6144, 2560}} {
		rows, cols := shape[0], shape[1]
		wb := uint64(rows) * uint64(cols/32) * 34
		for _, bt := range []uint32{4, 6, 8, 9, 10, 12, 16} {
			pc := MatVecCoopPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: rows, Cols: cols, Scale: 1.0, BatchT: bt}
			bench(fmtLabel("CoopV3", rows, cols, bt), "MatVecQ8SoA_CoopV3", rows/16, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb, 80)
			bench(fmtLabel("CoopV4", rows, cols, bt), "MatVecQ8SoA_CoopV4", rows/16, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), wb, 80)
		}
	}

	t.Log("=== MoE Unique Kernels (numUniq=32, cnt=1..4) ===")
	for _, cnt := range []uint32{1, 2, 4} {
		const numUniq = 32
		setupPlans(numUniq, cnt)
		pcGU := BatchMultiExpertPushConst{
			PlanAddr: hPlan.Addr, RangesAddr: hHdr.Addr, XAddr: bX.Addr, OutAddr: bY.Addr,
			LutAddr: bLut1.Addr, Lut2Addr: bLut2.Addr, TotalHits: 0xFFFFFFFF, Rows: ffnDim, Cols: modelD,
		}
		pcDn := BatchMultiExpertPushConst{
			PlanAddr: hPlan.Addr, RangesAddr: hHdr.Addr, XAddr: bX.Addr, OutAddr: bY.Addr,
			LutAddr: bLut1.Addr, Lut2Addr: bLut2.Addr, TotalHits: 0xFFFFFFFF, Rows: modelD, Cols: ffnDim,
		}
		wbIQ2S := uint64(numUniq) * 2 * uint64(ffnDim) * uint64(modelD/256) * 82
		wbIQ4 := uint64(numUniq) * uint64(modelD) * uint64(ffnDim/32) * 18
		wbQ20 := uint64(numUniq) * uint64(modelD) * uint64(ffnDim/64) * 18
		bench(fmtLabelCnt("UniqGU_IQ2_S_16R (old)", cnt), "MoE_UniqGateUpV2_22_16R", ffnDim/16, numUniq, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), wbIQ2S, 40)
		bench(fmtLabelCnt("UniqGU_IQ2_S_VX_16R (new)", cnt), "MoE_UniqGateUpV2_22_VX_16R", ffnDim/16, numUniq, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), wbIQ2S, 40)
		bench(fmtLabelCnt("UniqDn_IQ4_NL_16R (old)", cnt), "MoE_UniqDownV2_20", modelD/16, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbIQ4, 40)
		bench(fmtLabelCnt("UniqDn_IQ4_NL_64R (new)", cnt), "MoE_UniqDownV2_20_64R", modelD/64, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbIQ4, 40)
		bench(fmtLabelCnt("UniqDn_Q2_0_16R (old)", cnt), "MoE_UniqDownV2_42", modelD/16, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbQ20, 40)
		bench(fmtLabelCnt("UniqDn_Q2_0_64R_VU (new)", cnt), "MoE_UniqDownV2_42_64R_VU", modelD/64, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbQ20, 40)
	}
	_ = gguf.TypeIQ2_S
	_ = math.Float32bits

	t.Log("=== Decode HC & Router Kernels (old vs new dyn) ===")
	wbHCDn := uint64(hcLR) * uint64(hcD/32) * 34
	wbHCUp := uint64(hcD) * uint64(hcLR/32) * 34
	wbRtr := uint64(512) * uint64(modelD) * 4
	for _, bt := range []int{1, 4, 6} {
		pcDn := DecodeHCDownSiLUPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: hcLR, Cols: hcD}
		bench(fmtLabelT("HCDownSiLU", bt), DecodeHCDownSiLUSpec(bt).Name, hcLR, 1, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbHCDn, 100)
	}
	for _, bt := range []int{1, 4, 8, 10, 12} {
		pcUpD := DecodeHCUpMixDynPushConst{WUpAddr: bW.Addr, LoAddr: bX.Addr, XNAddr: bX.Addr, XAddr: bY.Addr, XHostAddr: bXHost.Addr, BatchT: uint32(bt)}
		if bt <= 8 {
			pcUp := DecodeHCUpMixPushConst{WUpAddr: bW.Addr, LoAddr: bX.Addr, XNAddr: bX.Addr, XAddr: bY.Addr, XHostAddr: bXHost.Addr}
			bench(fmtLabelT("HCUpMix (old)", bt), DecodeHCUpMixSpec(bt, false).Name, modelD/16, 1, unsafe.Pointer(&pcUp), uint64(unsafe.Sizeof(pcUp)), wbHCUp, 100)
			if bt == 8 {
				bench(fmtLabelT("HCUpMixHost (old)", bt), DecodeHCUpMixSpec(bt, true).Name, modelD/16, 1, unsafe.Pointer(&pcUp), uint64(unsafe.Sizeof(pcUp)), wbHCUp, 100)
			}
		}
		bench(fmtLabelT("HCUpMixWMMA_Dyn (new)", bt), "decode_hc_up_mix_wmma_dyn", modelD/16, 1, unsafe.Pointer(&pcUpD), uint64(unsafe.Sizeof(pcUpD)), wbHCUp, 100)
		if bt == 8 || bt == 10 {
			bench(fmtLabelT("HCUpMixWMMA_Host_Dyn (new)", bt), "decode_hc_up_mix_wmma_dyn_host", modelD/16, 1, unsafe.Pointer(&pcUpD), uint64(unsafe.Sizeof(pcUpD)), wbHCUp, 100)
		}
		pcRtD := DecodeRouterShDotDynPushConst{XAddr: bX.Addr, WRouterAddr: bW.Addr, RouterOutAddr: bY.Addr, WShDotAddr: bW.Addr, ShDotOutAddr: bY.Addr + 16384, BatchT: uint32(bt)}
		if bt <= 8 {
			pcRt := DecodeRouterShDotPushConst{XAddr: bX.Addr, WRouterAddr: bW.Addr, RouterOutAddr: bY.Addr, WShDotAddr: bW.Addr, ShDotOutAddr: bY.Addr + 16384}
			bench(fmtLabelT("RouterShDot (old)", bt), DecodeRouterShDotSpec(bt).Name, 512/4, 1, unsafe.Pointer(&pcRt), uint64(unsafe.Sizeof(pcRt)), wbRtr, 100)
		}
		bench(fmtLabelT("RouterShDot_Dyn (new)", bt), "decode_router_shdot_dyn", 512/4, 1, unsafe.Pointer(&pcRtD), uint64(unsafe.Sizeof(pcRtD)), wbRtr, 100)
	}

	t.Log("=== GPURouterPlan ===")
	for _, bt := range []uint32{4, 8, 10} {
		kName := "GPURouterPlan_B0"
		if bt == 4 {
			kName = "GPURouterPlan_B4"
		} else if bt == 8 {
			kName = "GPURouterPlan_B8"
		}
		pcRt := GPURouterPushConst{
			RouterAddr: hRouter.Addr, ShGateDotAddr: hShDot.Addr, ExpTableAddr: hExpTab.Addr,
			HitPlanAddr: hPlan.Addr, HitReduceAddr: hRed.Addr, HitRangeAddr: hRng.Addr,
			MoEHeaderAddr: hHdr.Addr, RouteOutAddr: hRouteOut.Addr,
			BatchT: bt, Flags: GPURouterFlagIndirect | 1, XHostAddr: bXHost.Addr,
		}
		bench(fmtLabelT("GPURouterPlan", int(bt)), kName, 1, 1, unsafe.Pointer(&pcRt), uint64(unsafe.Sizeof(pcRt)), 0, 100)
	}
}

func fmtLabel(name string, rows, cols, bt uint32) string {
	return name + " [" + itoaU(rows) + "x" + itoaU(cols) + "] T=" + itoaU(bt)
}
func fmtLabelCnt(name string, cnt uint32) string { return name + " cnt=" + itoaU(cnt) }
func fmtLabelT(name string, bt int) string       { return name + " T=" + itoaU(uint32(bt)) }
func itoaU(v uint32) string {
	if v == 0 {
		return "0"
	}
	var buf [12]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}

func TestFront4BMoEAB(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Destroy()
	rec, err := ctx.NewPM4Recorder(1024*1024, 256*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		BuildMoEUniqGateUpV2IQ2S16RRawSpec(),
		BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4),
		BuildMoEUniqGateUpV2IQ2SVDotRawSpec(8),
		BuildMoEUniqDownV2IQ4NLRawSpec(),
		BuildMoEUniqDownV2IQ4NLFastRawSpec(8),
		BuildMoEUniqDownV2Q20RawSpec(),
		BuildMoEUniqDownV2Q20FastRawSpec(4, true),
		MatVecQ8_0_SoA_BatchV2Spec(1),
	}
	for _, sp := range specs {
		t.Logf("Spec %-30s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v", sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, sp.WGPModeZero)
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	kMap := make(map[string]*hsa.Kernel, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatal(err)
		}
		kMap[sp.Name] = k
	}

	const (
		nExperts  = 48
		ffnDim    = 640
		modelD    = 2560
		expStride = 1024 * 1024
	)
	bW, err := ctx.AllocVRAM(nExperts * 2 * expStride)
	if err != nil {
		t.Fatal(err)
	}
	defer bW.Free()
	hPat, err := ctx.AllocHostFine(16 << 20)
	if err != nil {
		t.Fatal(err)
	}
	defer hPat.Free()
	pb := hPat.Bytes()
	for i := 0; i < len(pb); i += 4 {
		pb[i], pb[i+1], pb[i+2], pb[i+3] = 0x11, 0x22, 0x33, 0x00
	}
	eng := ctx.DefaultSDMAEngine()
	for off := uint64(0); off < bW.Size; off += hPat.Size {
		n := hPat.Size
		if off+n > bW.Size {
			n = bW.Size - off
		}
		_ = ctx.SDMACopySync(unsafe.Add(bW.Ptr, off), true, hPat.Ptr, false, n, eng)
	}
	bX, err := ctx.AllocVRAM(16 * modelD * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bX.Free()
	xf := hPat.F32Slice()[:16*modelD]
	for i := range xf {
		xf[i] = 0.01
	}
	_ = ctx.SDMACopySync(bX.Ptr, true, hPat.Ptr, false, 16*modelD*4, eng)
	bY, err := ctx.AllocVRAM(160 * modelD * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bY.Free()
	bLut1, err := ctx.AllocVRAM(16384)
	if err != nil {
		t.Fatal(err)
	}
	defer bLut1.Free()
	bLut2, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatal(err)
	}
	defer bLut2.Free()
	hPlan, err := ctx.AllocHostFine(160 * 64)
	if err != nil {
		t.Fatal(err)
	}
	defer hPlan.Free()
	hHdr, err := ctx.AllocHostFine(256)
	if err != nil {
		t.Fatal(err)
	}
	defer hHdr.Free()

	type uniqPlan struct {
		G, U, D    uint64
		Count, Pad uint32
		Tok, Hid   [4]uint32
	}
	setupPlans := func(numUniq, cnt uint32) {
		plans := unsafe.Slice((*uniqPlan)(hPlan.Ptr), nExperts)
		for u := uint32(0); u < numUniq; u++ {
			base := bW.Addr + uint64(u)*2*expStride
			plans[u] = uniqPlan{G: base, U: base + expStride, D: base, Count: cnt, Tok: [4]uint32{0, 1, 2, 3}, Hid: [4]uint32{u * 4, u*4 + 1, u*4 + 2, u*4 + 3}}
		}
		hHdr.U32Slice()[0], hHdr.U32Slice()[1] = numUniq*cnt, numUniq
	}

	// Clock warmup
	{
		kW := kMap["MatVecQ8SoAV2_B1"]
		pcW := MatVecPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: 10240, Cols: modelD, Scale: 1.0}
		rec.Reset()
		for i := 0; i < 400; i++ {
			_ = rec.DispatchDirectArgs(kW, 128, 1, 1, 10240/8, 1, 1, unsafe.Pointer(&pcW), uint64(unsafe.Sizeof(pcW)))
			rec.BarrierCompute(true)
		}
		_, _ = rec.SubmitAndWait(q)
	}

	bench := func(label, kName string, gx, gy uint32, pc unsafe.Pointer, pcSz, wb uint64) {
		k := kMap[kName]
		rec.Reset()
		for i := 0; i < 10; i++ {
			_ = rec.DispatchDirectArgs(k, 128, 1, 1, gx, gy, 1, pc, pcSz)
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup %s: %v", label, err)
		}
		const iters = 40
		rec.Reset()
		for i := 0; i < iters; i++ {
			_ = rec.DispatchDirectArgs(k, 128, 1, 1, gx, gy, 1, pc, pcSz)
			rec.BarrierCompute(true)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("timed %s: %v", label, err)
		}
		us := float64(time.Since(t0).Microseconds()) / iters
		t.Logf("%-38s: %7.2f us | %6.1f GB/s", label, us, (float64(wb)/1e9)/(us/1e6))
	}

	const numUniq = 32
	wbIQ2S := uint64(numUniq) * 2 * uint64(ffnDim) * uint64(modelD/256) * 82
	wbIQ2X := uint64(numUniq) * 2 * uint64(ffnDim) * uint64(modelD/256) * 66
	wbIQ4 := uint64(numUniq) * uint64(modelD) * uint64(ffnDim/32) * 18
	wbQ20 := uint64(numUniq) * uint64(modelD) * uint64(ffnDim/64) * 18
	for _, cnt := range []uint32{1, 2, 4} {
		setupPlans(numUniq, cnt)
		pcGU := BatchMultiExpertPushConst{PlanAddr: hPlan.Addr, RangesAddr: hHdr.Addr, XAddr: bX.Addr, OutAddr: bY.Addr, LutAddr: bLut1.Addr, Lut2Addr: bLut2.Addr, TotalHits: 0xFFFFFFFF, Rows: ffnDim, Cols: modelD}
		pcDn := BatchMultiExpertPushConst{PlanAddr: hPlan.Addr, RangesAddr: hHdr.Addr, XAddr: bX.Addr, OutAddr: bY.Addr, LutAddr: bLut1.Addr, Lut2Addr: bLut2.Addr, TotalHits: 0xFFFFFFFF, Rows: modelD, Cols: ffnDim}
		t.Logf("--- cnt=%d (numUniq=%d) ---", cnt, numUniq)
		bench("IQ2_S_16R (cur LDS)", "MoE_UniqGateUpV2_22_16R", ffnDim/16, numUniq, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), wbIQ2S)
		bench("IQ2_S_VX_16R (smemX+VDot2)", "MoE_UniqGateUpV2_22_VX_16R", ffnDim/16, numUniq, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), wbIQ2S)
		bench("IQ2_S_VX_32R (smemX+VDot2)", "MoE_UniqGateUpV2_22_VX_32R", ffnDim/32, numUniq, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), wbIQ2S)
		_ = wbIQ2X

		bench("IQ4_NL_16R (cur)", "MoE_UniqDownV2_20", modelD/16, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbIQ4)
		bench("IQ4_NL_64R_F (pingpong)", "MoE_UniqDownV2_20_64R", modelD/64, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbIQ4)

		bench("Q2_0_16R (cur)", "MoE_UniqDownV2_42", modelD/16, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbQ20)
		bench("Q2_0_64R_VU (pingpong VALU)", "MoE_UniqDownV2_42_64R_VU", modelD/64, numUniq, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), wbQ20)
	}
}
