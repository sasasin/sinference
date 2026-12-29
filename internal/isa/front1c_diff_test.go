package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront1CDiffAndBenchOnR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	routerBTs := []int{0, 1, 2, 4, 5, 6, 7, 8}
	kvPairs := [][2]int{{4, 4}, {4, 2}, {2, 4}, {2, 2}}

	var rawSpecs, irSpecs []rdna4.KernelSpec
	addPair := func(rawSp, irSp rdna4.KernelSpec) {
		rawSpecs = append(rawSpecs, rawSp)
		irSpecs = append(irSpecs, irSp)
		t.Logf("%-32s RAW: VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB | IR: VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB",
			rawSp.Name, rawSp.VGPRCount, rawSp.SGPRCount, rawSp.LDSBytes, len(rawSp.Code)*4,
			irSp.VGPRCount, irSp.SGPRCount, irSp.LDSBytes, len(irSp.Code)*4)
	}

	addPair(BuildMTPRouterTop10RawSpec(), MTPRouterTop10IRSpec())
	for _, bt := range routerBTs {
		addPair(BuildGPURouterPlanRawSpec(bt), GPURouterPlanIRSpec(bt))
	}
	for _, p := range kvPairs {
		addPair(BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(p[0], p[1]), QSAAttentionSealKVGQASplitKVStage1IRSpec(p[0], p[1]))
	}
	addPair(BuildQSAAttentionSealKVSplitKVReduceRawSpec(), QSAAttentionSealKVSplitKVReduceIRSpec())

	loadAll := func(specs []rdna4.KernelSpec, tag string) (*hsa.Executable, map[string]*hsa.Kernel) {
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable(%s): %v", tag, err)
		}
		km := make(map[string]*hsa.Kernel, len(specs))
		for _, sp := range specs {
			k, err := exe.ResolveKernel(sp.Name)
			if err != nil {
				t.Fatalf("ResolveKernel(%s/%s): %v", tag, sp.Name, err)
			}
			km[sp.Name] = k
		}
		return exe, km
	}
	exeRaw, kRaw := loadAll(rawSpecs, "RAW")
	defer exeRaw.Destroy()
	exeIR, kIR := loadAll(irSpecs, "IR")
	defer exeIR.Destroy()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()
	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	allocHost := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(bytes)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocVRAM := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(bytes)
		if err != nil {
			return allocHost(bytes)
		}
		if err := b.AllowCPUAccess(); err != nil {
			b.Free()
			return allocHost(bytes)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	bufBytes := func(b *hsa.Buffer) []byte { return unsafe.Slice((*byte)(b.Ptr), b.Size) }
	f32Slice := func(b *hsa.Buffer, n uint64) []float32 { return unsafe.Slice((*float32)(b.Ptr), n) }
	u32Slice := func(b *hsa.Buffer, n uint64) []uint32 { return unsafe.Slice((*uint32)(b.Ptr), n) }
	u64Slice := func(b *hsa.Buffer, n uint64) []uint64 { return unsafe.Slice((*uint64)(b.Ptr), n) }

	run3D := func(k *hsa.Kernel, lx, gx, gy, gz uint32, pc unsafe.Pointer, pcSize uint64) {
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, pc, pcSize); err != nil {
			t.Fatalf("DispatchDirectArgs(%s): %v", k.Name, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait(%s): %v", k.Name, err)
		}
	}
	bench3D := func(k *hsa.Kernel, lx, gx, gy, gz uint32, pc unsafe.Pointer, pcSize uint64, iters int) float64 {
		run3D(k, lx, gx, gy, gz, pc, pcSize)
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			rec.Reset()
			_ = rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, pc, pcSize)
			_, _ = rec.SubmitAndWait(q)
		}
		return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1000.0
	}
	benchBatch3D := func(k *hsa.Kernel, lx, gx, gy, gz uint32, pc unsafe.Pointer, pcSize uint64, iters int) float64 {
		// Warmup
		run3D(k, lx, gx, gy, gz, pc, pcSize)
		rec.Reset()
		for i := 0; i < iters; i++ {
			_ = rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, pc, pcSize)
			rec.BarrierCompute(false)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("benchBatch SubmitAndWait(%s): %v", k.Name, err)
		}
		return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1000.0
	}
	_ = bench3D

	routerLX := func(bt int) uint32 {
		switch bt {
		case 0, 8:
			return 256
		case 5:
			return 160
		case 6:
			return 192
		case 7:
			return 224
		default:
			return 128
		}
	}

	absDiff := func(a, b float32) float32 {
		if a > b {
			return a - b
		}
		return b - a
	}

	seed := uint64(0x123456789ABCDEF)
	nextU32 := func() uint32 {
		seed = seed*6364136223846793005 + 1442695040888963407
		return uint32(seed >> 32)
	}
	nextF32 := func(scale float32) float32 {
		return (float32(int32(nextU32()%2001)-1000) / 1000.0) * scale
	}

	// =====================================================================
	// 1. MTPRouterTop10
	// =====================================================================
	t.Run("MTPRouterTop10", func(t *testing.T) {
		const D = 2560
		bRouter := allocVRAM(512 * 4)
		bX := allocVRAM(D * 4)
		bShW := allocVRAM(D * 4)
		bPlanIR := allocVRAM(10 * uint64(unsafe.Sizeof(BatchHitPlanEntry{})))
		bPlanRaw := allocVRAM(10 * uint64(unsafe.Sizeof(BatchHitPlanEntry{})))
		bRangeIR := allocVRAM(uint64(unsafe.Sizeof(BatchTokenRange{})))
		bRangeRaw := allocVRAM(uint64(unsafe.Sizeof(BatchTokenRange{})))

		logits := f32Slice(bRouter, 512)
		for i := range logits {
			logits[i] = nextF32(5.0)
		}
		// Force exact ties to verify strict lower-ID tie-break.
		logits[37] = 4.25
		logits[192] = 4.25
		logits[401] = 4.25
		logits[5] = 3.5
		logits[509] = 3.5

		xs := f32Slice(bX, D)
		ws := f32Slice(bShW, D)
		for i := 0; i < D; i++ {
			xs[i] = 0.15 + nextF32(0.5)
			ws[i] = 0.03 + nextF32(0.2)
		}

		pcIR := MTPRouterTop10PushConst{
			RouterAddr: bRouter.Addr, XAddr: bX.Addr, ShGateWAddr: bShW.Addr,
			PlanAddr: bPlanIR.Addr, RangesAddr: bRangeIR.Addr,
			ExpGateUpBDA: 0x100000000, ExpDownBDA: 0x200000000,
			ExpGUStride: 0x120000, ExpUpOff: 0x90000, ExpDnStride: 0x80000,
			D: D,
		}
		pcRaw := pcIR
		pcRaw.PlanAddr = bPlanRaw.Addr
		pcRaw.RangesAddr = bRangeRaw.Addr

		run3D(kIR["mtp_router_top10"], 256, 1, 1, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
		run3D(kRaw["mtp_router_top10"], 256, 1, 1, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))

		planIR := unsafe.Slice((*BatchHitPlanEntry)(bPlanIR.Ptr), 10)
		planRaw := unsafe.Slice((*BatchHitPlanEntry)(bPlanRaw.Ptr), 10)
		for i := 0; i < 10; i++ {
			if planIR[i].BDAGate != planRaw[i].BDAGate || planIR[i].BDAUp != planRaw[i].BDAUp || planIR[i].BDADown != planRaw[i].BDADown || planIR[i].TokenIdx != planRaw[i].TokenIdx {
				t.Fatalf("plan[%d] ptr mismatch: IR=%+v RAW=%+v", i, planIR[i], planRaw[i])
			}
			if d := absDiff(planIR[i].Weight, planRaw[i].Weight); d > 1e-6 {
				t.Fatalf("plan[%d] weight mismatch: IR=%g RAW=%g diff=%g", i, planIR[i].Weight, planRaw[i].Weight, d)
			}
		}
		rIR := (*BatchTokenRange)(bRangeIR.Ptr)
		rRaw := (*BatchTokenRange)(bRangeRaw.Ptr)
		if rIR.StartHit != rRaw.StartHit || rIR.EndHit != rRaw.EndHit || rIR.Pad != rRaw.Pad {
			t.Fatalf("range mismatch: IR=%+v RAW=%+v", *rIR, *rRaw)
		}
		if d := absDiff(rIR.SharedScale, rRaw.SharedScale); d > 1e-6 {
			t.Fatalf("range SharedScale mismatch: IR=%g RAW=%g diff=%g", rIR.SharedScale, rRaw.SharedScale, d)
		}

		usIR := benchBatch3D(kIR["mtp_router_top10"], 256, 1, 1, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 200)
		usRaw := benchBatch3D(kRaw["mtp_router_top10"], 256, 1, 1, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 200)
		t.Logf("BENCH MTPRouterTop10: IR=%.2f us -> RAW=%.2f us (%.2fx)", usIR, usRaw, usIR/usRaw)
	})

	// =====================================================================
	// 2. GPURouterPlan (all batchT, modes, GTT promotion, X->XHost, 0-miss)
	// =====================================================================
	t.Run("GPURouterPlan", func(t *testing.T) {
		const maxT = 16
		const maxSlots = maxT * 10
		bRouter := allocVRAM(maxT * 512 * 4)
		bShDot := allocVRAM(maxT * 4)
		bExpTab := allocVRAM(512 * uint64(unsafe.Sizeof(ExpertTableEntry{})))
		bX := allocVRAM(maxT * 2560 * 4)

		bPlanIR := allocVRAM(maxSlots * 64)
		bPlanRaw := allocVRAM(maxSlots * 64)
		bRedIR := allocVRAM(maxSlots * uint64(unsafe.Sizeof(HitReduceEntry{})))
		bRedRaw := allocVRAM(maxSlots * uint64(unsafe.Sizeof(HitReduceEntry{})))
		bRangeIR := allocVRAM(maxT * uint64(unsafe.Sizeof(BatchTokenRange{})))
		bRangeRaw := allocVRAM(maxT * uint64(unsafe.Sizeof(BatchTokenRange{})))
		bHdrIR := allocVRAM(uint64(unsafe.Sizeof(MegaMoEHeader{})))
		bHdrRaw := allocVRAM(uint64(unsafe.Sizeof(MegaMoEHeader{})))
		bOutIR := allocHost(uint64(unsafe.Sizeof(MegaRouteOut{})))
		bOutRaw := allocHost(uint64(unsafe.Sizeof(MegaRouteOut{})))
		bXHostIR := allocHost(maxT * 2560 * 4)
		bXHostRaw := allocHost(maxT * 2560 * 4)
		bWinIR := allocHost(4096)
		bWinRaw := allocHost(4096)

		xData := f32Slice(bX, maxT*2560)
		for i := range xData {
			xData[i] = nextF32(1.0)
		}
		shData := f32Slice(bShDot, maxT)
		for i := range shData {
			shData[i] = nextF32(2.0)
		}

		fillExpTable := func(mode string) {
			tab := unsafe.Slice((*ExpertTableEntry)(bExpTab.Ptr), 512)
			for e := 0; e < 512; e++ {
				switch mode {
				case "nomiss":
					tab[e] = ExpertTableEntry{
						BDAGate: 0x100000000 + uint64(e)*0x4000,
						BDAUp:   0x200000000 + uint64(e)*0x4000,
						BDADown: 0x300000000 + uint64(e)*0x4000,
					}
				case "mixed":
					if e%5 == 0 {
						tab[e] = ExpertTableEntry{} // CPU-only miss
					} else if e%5 == 1 {
						tab[e] = ExpertTableEntry{
							BDAGate: (0x400000000 + uint64(e)*0x4000) | 1, // GTT-pinned
							BDAUp:   0x500000000 + uint64(e)*0x4000,
							BDADown: 0x600000000 + uint64(e)*0x4000,
						}
					} else {
						tab[e] = ExpertTableEntry{
							BDAGate: 0x100000000 + uint64(e)*0x4000,
							BDAUp:   0x200000000 + uint64(e)*0x4000,
							BDADown: 0x300000000 + uint64(e)*0x4000,
						}
					}
				}
			}
		}

		fillLogits := func(forceDup bool) {
			r := f32Slice(bRouter, maxT*512)
			for tok := 0; tok < maxT; tok++ {
				for e := 0; e < 512; e++ {
					r[tok*512+e] = nextF32(3.0)
				}
				if forceDup {
					r[tok*512+1] = 10.0
					r[tok*512+6] = 9.5
					r[tok*512+2] = 9.0
					r[tok*512+5] = 8.5
					if tok%2 == 0 {
						r[tok*512+11] = 8.2
						r[tok*512+0] = 8.1
					}
				}
			}
			// Inject exact tie on token 0.
			r[7] = 12.0
			r[123] = 12.0
		}

		type routerCase struct {
			name   string
			specBT int
			dynT   uint32
			flags  uint32
			tab    string
			dup    bool
			useWin bool
			copyX  bool
		}
		cases := []routerCase{
			{"B1_ReadySeq_mixed", 1, 1, 3 | (2 << GPURouterMaxGTTShift), "mixed", true, false, true},
			{"B1_Sparse_nomiss_last", 1, 1, 47 | GPURouterFlagSparse | GPURouterFlagLastLayer, "nomiss", false, true, false},
			{"B1_FastPacked_nomiss", 1, 1, 12 | GPURouterFlagFastPacked | GPURouterFlagIndirect, "nomiss", false, true, false},
			{"B1_FastPacked_mixed", 1, 1, 12 | GPURouterFlagFastPacked | GPURouterFlagIndirect, "mixed", true, true, true},
			{"B2_mixed_maxGTT2", 2, 2, 5 | (2 << GPURouterMaxGTTShift), "mixed", true, false, true},
			{"B4_Sparse_mixed", 4, 4, 9 | GPURouterFlagSparse | GPURouterFlagIndirect, "mixed", true, true, true},
			{"B4_nomiss_fast", 4, 4, 9, "nomiss", false, false, false},
			{"B5_FastPacked_mixed", 5, 5, 19 | GPURouterFlagFastPacked | (8 << GPURouterMaxGTTShift), "mixed", true, true, true},
			{"B6_mixed_maxGTT0", 6, 6, 20, "mixed", true, false, true},
			{"B7_Sparse_nomiss_last", 7, 7, 47 | GPURouterFlagSparse | GPURouterFlagLastLayer, "nomiss", false, true, false},
			{"B8_mixed_maxGTT2", 8, 8, 33 | (2 << GPURouterMaxGTTShift) | GPURouterFlagIndirect, "mixed", true, true, true},
			{"B0_dynT3_mixed", 0, 3, 7 | (2 << GPURouterMaxGTTShift) | GPURouterFlagFastPacked, "mixed", true, true, true},
			{"B0_dynT12_mixed", 0, 12, 11 | (8 << GPURouterMaxGTTShift) | GPURouterFlagSparse, "mixed", true, true, true},
			{"B0_dynT12_nomiss", 0, 12, 11, "nomiss", false, false, false},
		}

		for _, tc := range cases {
			fillExpTable(tc.tab)
			fillLogits(tc.dup)

			clear(bufBytes(bPlanIR))
			clear(bufBytes(bPlanRaw))
			clear(bufBytes(bRedIR))
			clear(bufBytes(bRedRaw))
			clear(bufBytes(bRangeIR))
			clear(bufBytes(bRangeRaw))
			clear(bufBytes(bHdrIR))
			clear(bufBytes(bHdrRaw))
			clear(bufBytes(bOutIR))
			clear(bufBytes(bOutRaw))
			clear(bufBytes(bXHostIR))
			clear(bufBytes(bXHostRaw))
			clear(bufBytes(bWinIR))
			clear(bufBytes(bWinRaw))
			u32Slice(bWinIR, 1)[0] = 77
			u32Slice(bWinRaw, 1)[0] = 77
			u32Slice(bOutIR, 1)[0] = 10
			u32Slice(bOutRaw, 1)[0] = 10

			pcIR := GPURouterPushConst{
				RouterAddr: bRouter.Addr, ShGateDotAddr: bShDot.Addr, ExpTableAddr: bExpTab.Addr,
				HitPlanAddr: bPlanIR.Addr, HitReduceAddr: bRedIR.Addr, HitRangeAddr: bRangeIR.Addr,
				MoEHeaderAddr: bHdrIR.Addr, RouteOutAddr: bOutIR.Addr,
				BatchT: tc.dynT, Flags: tc.flags,
			}
			pcRaw := pcIR
			pcRaw.HitPlanAddr = bPlanRaw.Addr
			pcRaw.HitReduceAddr = bRedRaw.Addr
			pcRaw.HitRangeAddr = bRangeRaw.Addr
			pcRaw.MoEHeaderAddr = bHdrRaw.Addr
			pcRaw.RouteOutAddr = bOutRaw.Addr
			if tc.copyX {
				pcIR.XAddr, pcIR.XHostAddr = bX.Addr, bXHostIR.Addr
				pcRaw.XAddr, pcRaw.XHostAddr = bX.Addr, bXHostRaw.Addr
			}
			if tc.useWin {
				pcIR.WinSeqAddr = bWinIR.Addr
				pcRaw.WinSeqAddr = bWinRaw.Addr
			}

			name := "GPURouterPlan_B" + string(rune('0'+tc.specBT))
			lx := routerLX(tc.specBT)
			run3D(kIR[name], lx, 1, 1, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
			run3D(kRaw[name], lx, 1, 1, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))

			// Compare MegaMoEHeader (skip FenceSink).
			hIR := (*MegaMoEHeader)(bHdrIR.Ptr)
			hRaw := (*MegaMoEHeader)(bHdrRaw.Ptr)
			hIRC := *hIR
			hRawC := *hRaw
			hIRC.FenceSink, hRawC.FenceSink = 0, 0
			if hIRC != hRawC {
				t.Fatalf("%s: hdr mismatch:\n IR =%+v\n RAW=%+v", tc.name, hIRC, hRawC)
			}

			// Compare MegaRouteOut summary, ChosenEID, Misses.
			oIR := (*MegaRouteOut)(bOutIR.Ptr)
			oRaw := (*MegaRouteOut)(bOutRaw.Ptr)
			if oIR.ReadySeq != oRaw.ReadySeq || oIR.MissCount != oRaw.MissCount || oIR.TotalHits != oRaw.TotalHits || oIR.NumUnique != oRaw.NumUnique {
				t.Fatalf("%s: out summary mismatch: IR=(%d,%d,%d,%d) RAW=(%d,%d,%d,%d)",
					tc.name, oIR.ReadySeq, oIR.MissCount, oIR.TotalHits, oIR.NumUnique,
					oRaw.ReadySeq, oRaw.MissCount, oRaw.TotalHits, oRaw.NumUnique)
			}
			slots := int(tc.dynT) * 10
			for i := 0; i < slots; i++ {
				if oIR.ChosenEID[i] != oRaw.ChosenEID[i] {
					t.Fatalf("%s: ChosenEID[%d] IR=%d RAW=%d", tc.name, i, oIR.ChosenEID[i], oRaw.ChosenEID[i])
				}
			}
			for m := 0; m < int(oIR.MissCount); m++ {
				mIR, mRaw := oIR.Misses[m], oRaw.Misses[m]
				if mIR.ExpertID != mRaw.ExpertID || mIR.TokenIdx != mRaw.TokenIdx || mIR.Pad != mRaw.Pad || absDiff(mIR.Weight, mRaw.Weight) > 1e-6 {
					t.Fatalf("%s: Miss[%d] IR=%+v RAW=%+v", tc.name, m, mIR, mRaw)
				}
			}

			// Compare HitRange.
			rngIR := unsafe.Slice((*BatchTokenRange)(bRangeIR.Ptr), tc.dynT)
			rngRaw := unsafe.Slice((*BatchTokenRange)(bRangeRaw.Ptr), tc.dynT)
			for tok := 0; tok < int(tc.dynT); tok++ {
				if rngIR[tok].StartHit != rngRaw[tok].StartHit || rngIR[tok].EndHit != rngRaw[tok].EndHit || absDiff(rngIR[tok].SharedScale, rngRaw[tok].SharedScale) > 1e-6 {
					t.Fatalf("%s: range[%d] IR=%+v RAW=%+v", tc.name, tok, rngIR[tok], rngRaw[tok])
				}
			}

			// Compare HitPlan / UniqPlan & HitReduce.
			if tc.specBT == 1 {
				pIR := unsafe.Slice((*BatchHitPlanEntry)(bPlanIR.Ptr), hIR.TotalHits)
				pRaw := unsafe.Slice((*BatchHitPlanEntry)(bPlanRaw.Ptr), hRaw.TotalHits)
				for i := range pIR {
					if pIR[i].BDAGate != pRaw[i].BDAGate || pIR[i].BDAUp != pRaw[i].BDAUp || pIR[i].BDADown != pRaw[i].BDADown || pIR[i].TokenIdx != pRaw[i].TokenIdx || absDiff(pIR[i].Weight, pRaw[i].Weight) > 1e-6 {
						t.Fatalf("%s: HitPlan[%d] IR=%+v RAW=%+v", tc.name, i, pIR[i], pRaw[i])
					}
				}
			} else {
				uIR := unsafe.Slice((*UniqueExpertPlanEntry)(bPlanIR.Ptr), hIR.NumUnique)
				uRaw := unsafe.Slice((*UniqueExpertPlanEntry)(bPlanRaw.Ptr), hRaw.NumUnique)
				for i := range uIR {
					if uIR[i] != uRaw[i] {
						t.Fatalf("%s: UniqPlan[%d] IR=%+v RAW=%+v", tc.name, i, uIR[i], uRaw[i])
					}
				}
				rIR := unsafe.Slice((*HitReduceEntry)(bRedIR.Ptr), hIR.TotalHits)
				rRaw := unsafe.Slice((*HitReduceEntry)(bRedRaw.Ptr), hRaw.TotalHits)
				for i := range rIR {
					if rIR[i].HidSlot != rRaw[i].HidSlot || absDiff(rIR[i].Weight, rRaw[i].Weight) > 1e-6 {
						t.Fatalf("%s: HitReduce[%d] IR=%+v RAW=%+v", tc.name, i, rIR[i], rRaw[i])
					}
				}
			}

			if tc.useWin {
				wIR := u32Slice(bWinIR, 1024)
				wRaw := u32Slice(bWinRaw, 1024)
				for i := range wIR {
					if wIR[i] != wRaw[i] {
						t.Fatalf("%s: winSeq[%d] IR=0x%x RAW=0x%x", tc.name, i, wIR[i], wRaw[i])
					}
				}
			}

			if tc.copyX {
				xhIR := u32Slice(bXHostIR, uint64(tc.dynT)*2560)
				xhRaw := u32Slice(bXHostRaw, uint64(tc.dynT)*2560)
				for i := range xhIR {
					if xhIR[i] != xhRaw[i] {
						t.Fatalf("%s: xHost[%d] IR=0x%x RAW=0x%x", tc.name, i, xhIR[i], xhRaw[i])
					}
				}
			}
		}

		// Microbench batchT = 1, 4, 8, 0(dynT=4).
		fillExpTable("mixed")
		fillLogits(true)
		for _, bc := range []struct {
			bt   int
			dynT uint32
		}{{1, 1}, {4, 4}, {8, 8}, {0, 4}} {
			name := "GPURouterPlan_B" + string(rune('0'+bc.bt))
			lx := routerLX(bc.bt)
			pcIR := GPURouterPushConst{
				RouterAddr: bRouter.Addr, ShGateDotAddr: bShDot.Addr, ExpTableAddr: bExpTab.Addr,
				HitPlanAddr: bPlanIR.Addr, HitReduceAddr: bRedIR.Addr, HitRangeAddr: bRangeIR.Addr,
				MoEHeaderAddr: bHdrIR.Addr, RouteOutAddr: bOutIR.Addr,
				BatchT: bc.dynT, Flags: 5 | GPURouterFlagFastPacked | GPURouterFlagIndirect | (2 << GPURouterMaxGTTShift),
				XAddr: bX.Addr, XHostAddr: bXHostIR.Addr, WinSeqAddr: bWinIR.Addr,
			}
			pcRaw := pcIR
			pcRaw.HitPlanAddr = bPlanRaw.Addr
			pcRaw.HitReduceAddr = bRedRaw.Addr
			pcRaw.HitRangeAddr = bRangeRaw.Addr
			pcRaw.MoEHeaderAddr = bHdrRaw.Addr
			pcRaw.RouteOutAddr = bOutRaw.Addr
			pcRaw.XHostAddr = bXHostRaw.Addr
			pcRaw.WinSeqAddr = bWinRaw.Addr

			usIR := benchBatch3D(kIR[name], lx, 1, 1, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 200)
			usRaw := benchBatch3D(kRaw[name], lx, 1, 1, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 200)
			t.Logf("BENCH %s (dynT=%d): IR=%.2f us -> RAW=%.2f us (%.2fx)", name, bc.dynT, usIR, usRaw, usIR/usRaw)
		}
	})

	// =====================================================================
	// 3. QSAAttentionSealKVGQASplitKVStage1 (all 4 bit combos, 3 regions)
	// =====================================================================
	t.Run("SealKVSplitKVStage1", func(t *testing.T) {
		const (
			maxT       = 4
			maxSplits  = 16
			selStride  = 512
			nLogPages  = 128
			nBlocks    = 32
			sealedEnd  = 384
			sinkSlots  = 128
			winRing    = 512
			slotStride = QSAAttentionSplitPartStrideF32
		)
		bQ := allocVRAM(maxT * 24 * 512 * 4)
		bSel := allocVRAM(maxT * selStride * 4)
		bWidths := allocVRAM(maxT * 4)
		bP2S := allocVRAM(nLogPages * 4)
		bSysDir := allocVRAM(KVSysMaxSegs * 32)
		bSink := allocVRAM(sinkSlots * 2 * 64 * 16)
		bWin := allocVRAM(winRing * 2 * 64 * 16)
		bMean := allocVRAM(nBlocks * 2 * SealKVMeanU32PerH * 4)
		bCB := allocVRAM(1024 * 4)
		bSealedPtr := allocVRAM(4)
		bPartIR := allocVRAM(maxT * 24 * maxSplits * slotStride * 4)
		bPartRaw := allocVRAM(maxT * 24 * maxSplits * slotStride * 4)

		bKVram := allocVRAM(nLogPages * 2 * 4 * 32 * 4)
		bVVram := allocVRAM(nLogPages * 2 * 4 * 32 * 4)
		bKScVram := allocVRAM(nLogPages * 2 * 4 * 4)
		bVScVram := allocVRAM(nLogPages * 2 * 4 * 4)

		bKSys := allocHost(nLogPages * 2 * 4 * 32 * 4)
		bVSys := allocHost(nLogPages * 2 * 4 * 32 * 4)
		bKScSys := allocHost(nLogPages * 2 * 4 * 4)
		bVScSys := allocHost(nLogPages * 2 * 4 * 4)

		qf := f32Slice(bQ, maxT*24*512)
		for i := range qf {
			qf[i] = nextF32(0.5)
		}
		cb := f32Slice(bCB, 1024)
		for i := range cb {
			cb[i] = nextF32(1.0)
		}
		fillFP16 := func(buf *hsa.Buffer) {
			u := u32Slice(buf, buf.Size/4)
			for i := range u {
				h0 := float32ToF16Bits(nextF32(0.5))
				h1 := float32ToF16Bits(nextF32(0.5))
				u[i] = uint32(h0) | (uint32(h1) << 16)
			}
		}
		fillFP16(bSink)
		fillFP16(bWin)
		fillFP16(bKScVram)
		fillFP16(bVScVram)
		fillFP16(bKScSys)
		fillFP16(bVScSys)
		for _, buf := range []*hsa.Buffer{bKVram, bVVram, bKSys, bVSys} {
			u := u32Slice(buf, buf.Size/4)
			for i := range u {
				u[i] = nextU32()
			}
		}
		mU := u32Slice(bMean, nBlocks*2*SealKVMeanU32PerH)
		for blk := 0; blk < nBlocks; blk++ {
			for kvh := 0; kvh < 2; kvh++ {
				base := (blk*2 + kvh) * SealKVMeanU32PerH
				for j := 0; j < 64; j++ {
					mU[base+j] = nextU32()
				}
				mU[base+64] = math.Float32bits(nextF32(0.1))
				mU[base+65] = math.Float32bits(nextF32(0.1))
			}
		}

		p2s := u32Slice(bP2S, nLogPages)
		for p := 0; p < nLogPages; p++ {
			if p%3 == 1 {
				p2s[p] = 0xFFFFFFFF
			} else {
				p2s[p] = uint32(p)
			}
		}
		sd := u64Slice(bSysDir, KVSysMaxSegs*4)
		sd[0] = bKSys.Addr
		sd[1] = bVSys.Addr
		sd[2] = bKScSys.Addr
		sd[3] = bVScSys.Addr

		sel := u32Slice(bSel, maxT*selStride)
		for tok := 0; tok < maxT; tok++ {
			for i := 0; i < selStride; i++ {
				switch i % 4 {
				case 0:
					sel[tok*selStride+i] = uint32(i % 128)
				case 1:
					sel[tok*selStride+i] = uint32(128 + (i % (sealedEnd - 128)))
				case 2:
					sel[tok*selStride+i] = uint32(sealedEnd + (i % 128))
				case 3:
					sel[tok*selStride+i] = uint32(128 + ((i * 7) % (sealedEnd - 128)))
				}
			}
		}
		u32Slice(bSealedPtr, 1)[0] = sealedEnd

		for _, p := range kvPairs {
			kBits, vBits := p[0], p[1]
			name := "qsa_attn_sealkv_splitkv_s1_k" + string(rune('0'+kBits)) + "v" + string(rune('0'+vBits))
			for _, tc := range []struct {
				T         uint32
				numSplits uint32
				width     uint32
				usePtr    bool
			}{
				{1, 1, 73, false},
				{1, 4, 97, true},
				{1, 8, 256, true},
				{4, 8, 30, true},
				{2, 16, 200, false},
			} {
				ws := u32Slice(bWidths, maxT)
				for tok := 0; tok < int(tc.T); tok++ {
					w := tc.width
					if tok == 1 && tc.width > 12 {
						w -= 5
					}
					ws[tok] = w
				}
				clear(bufBytes(bPartIR))
				clear(bufBytes(bPartRaw))

				pcIR := SealKVSplitS1PushConst{
					QFullAddr: bQ.Addr, KCacheAddr: bKVram.Addr, VCacheAddr: bVVram.Addr,
					KScaleAddr: bKScVram.Addr, VScaleAddr: bVScVram.Addr,
					SelAddr: bSel.Addr, WidthsAddr: bWidths.Addr, PartAddr: bPartIR.Addr,
					PageToSlotAddr: bP2S.Addr, SysDirAddr: bSysDir.Addr,
					SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr, MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
					SelStrideAndSplit: PackSealSplitStrideNum(selStride, tc.numSplits),
					SealedEnd:         sealedEnd,
				}
				if tc.usePtr {
					pcIR.SealedEndPtr = bSealedPtr.Addr
					pcIR.SealedEnd = 0
				}
				pcRaw := pcIR
				pcRaw.PartAddr = bPartRaw.Addr

				run3D(kIR[name], 384, 2, tc.T, tc.numSplits, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
				run3D(kRaw[name], 384, 2, tc.T, tc.numSplits, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))

				nCheck := int(tc.T) * 24 * int(tc.numSplits)
				pIR := f32Slice(bPartIR, uint64(nCheck*slotStride))
				pRaw := f32Slice(bPartRaw, uint64(nCheck*slotStride))
				var maxDiff float32
				for slot := 0; slot < nCheck; slot++ {
					base := slot * slotStride
					for d := 0; d < 258; d++ {
						diff := absDiff(pIR[base+d], pRaw[base+d])
						if math.IsNaN(float64(pRaw[base+d])) || diff > 1e-4 {
							t.Fatalf("%s T=%d splits=%d width=%d ptr=%v slot=%d d=%d: IR=%g RAW=%g diff=%g",
								name, tc.T, tc.numSplits, tc.width, tc.usePtr, slot, d, pIR[base+d], pRaw[base+d], diff)
						}
						if diff > maxDiff {
							maxDiff = diff
						}
					}
				}
				if tc.T == 1 && tc.numSplits == 8 {
					t.Logf("DIFF %s (T=1,splits=8,w=%d): maxDiff=%.3e", name, tc.width, maxDiff)
				}
			}
		}

		ws := u32Slice(bWidths, maxT)
		for tok := 0; tok < maxT; tok++ {
			ws[tok] = 256
		}
		for _, bc := range []struct {
			T         uint32
			numSplits uint32
		}{{1, 8}, {4, 8}} {
			name := "qsa_attn_sealkv_splitkv_s1_k4v2"
			pcIR := SealKVSplitS1PushConst{
				QFullAddr: bQ.Addr, KCacheAddr: bKVram.Addr, VCacheAddr: bVVram.Addr,
				KScaleAddr: bKScVram.Addr, VScaleAddr: bVScVram.Addr,
				SelAddr: bSel.Addr, WidthsAddr: bWidths.Addr, PartAddr: bPartIR.Addr,
				PageToSlotAddr: bP2S.Addr, SysDirAddr: bSysDir.Addr,
				SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr, MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
				SealedEndPtr: bSealedPtr.Addr, SelStrideAndSplit: PackSealSplitStrideNum(selStride, bc.numSplits),
			}
			pcRaw := pcIR
			pcRaw.PartAddr = bPartRaw.Addr
			usIR := benchBatch3D(kIR[name], 384, 2, bc.T, bc.numSplits, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 100)
			usRaw := benchBatch3D(kRaw[name], 384, 2, bc.T, bc.numSplits, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 100)
			t.Logf("BENCH %s (T=%d,splits=%d,w=256): IR=%.2f us -> RAW=%.2f us (%.2fx)", name, bc.T, bc.numSplits, usIR, usRaw, usIR/usRaw)
		}
	})

	// =====================================================================
	// 4. QSAAttentionSealKVSplitKVReduce
	// =====================================================================
	t.Run("SealKVSplitKVReduce", func(t *testing.T) {
		const (
			maxT       = 4
			maxSplits  = 16
			slotStride = QSAAttentionSplitPartStrideF32
		)
		bPart := allocVRAM(maxT * 24 * maxSplits * slotStride * 4)
		bQ := allocVRAM(maxT * 24 * 512 * 4)
		bOutIR := allocVRAM(maxT * 24 * 256 * 4)
		bOutRaw := allocVRAM(maxT * 24 * 256 * 4)

		qf := f32Slice(bQ, maxT*24*512)
		for i := range qf {
			qf[i] = nextF32(2.0)
		}
		pf := f32Slice(bPart, maxT*24*maxSplits*slotStride)
		for tok := 0; tok < maxT; tok++ {
			for qh := 0; qh < 24; qh++ {
				for s := 0; s < maxSplits; s++ {
					base := ((tok*24+qh)*maxSplits + s) * slotStride
					for d := 0; d < 256; d++ {
						pf[base+d] = nextF32(1.0)
					}
					if s%3 == 2 {
						pf[base+256] = -1e30
						pf[base+257] = 0.0
					} else {
						pf[base+256] = nextF32(4.0)
						pf[base+257] = 0.5 + float32(s)*0.25
					}
				}
			}
		}

		name := "qsa_attn_sealkv_splitkv_reduce"
		for _, tc := range []struct {
			T         uint32
			numSplits uint32
		}{{1, 1}, {1, 4}, {1, 8}, {4, 8}, {4, 16}} {
			pcIR := QSAAttentionSplitReducePushConst{
				PartAddr: bPart.Addr, QFullAddr: bQ.Addr, OutAddr: bOutIR.Addr, NumSplits: tc.numSplits,
			}
			pcRaw := pcIR
			pcRaw.OutAddr = bOutRaw.Addr

			run3D(kIR[name], 32, 24, tc.T, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
			run3D(kRaw[name], 32, 24, tc.T, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))

			oIR := f32Slice(bOutIR, uint64(tc.T)*24*256)
			oRaw := f32Slice(bOutRaw, uint64(tc.T)*24*256)
			var maxDiff float32
			for i := range oIR {
				diff := absDiff(oIR[i], oRaw[i])
				if math.IsNaN(float64(oRaw[i])) || diff > 1e-5 {
					t.Fatalf("%s T=%d splits=%d idx=%d: IR=%g RAW=%g diff=%g", name, tc.T, tc.numSplits, i, oIR[i], oRaw[i], diff)
				}
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			t.Logf("DIFF %s (T=%d,splits=%d): maxDiff=%.3e", name, tc.T, tc.numSplits, maxDiff)
		}

		for _, T := range []uint32{1, 4} {
			pcIR := QSAAttentionSplitReducePushConst{
				PartAddr: bPart.Addr, QFullAddr: bQ.Addr, OutAddr: bOutIR.Addr, NumSplits: 8,
			}
			pcRaw := pcIR
			pcRaw.OutAddr = bOutRaw.Addr
			usIR := benchBatch3D(kIR[name], 32, 24, T, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 200)
			usRaw := benchBatch3D(kRaw[name], 32, 24, T, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 200)
			t.Logf("BENCH %s (T=%d,splits=8): IR=%.2f us -> RAW=%.2f us (%.2fx)", name, T, usIR, usRaw, usIR/usRaw)
		}
	})
}

func float32ToF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := uint16((u >> 16) & 0x8000)
	exp := int((u>>23)&0xFF) - 127 + 15
	mant := u & 0x007FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}
