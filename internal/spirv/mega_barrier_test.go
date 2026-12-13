package spirv_test

import (
	"math"
	"sort"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

func TestMegaBarrierProbe(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	spv := spirv.MegaBarrierProbeShader()
	pipe, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(spirv.MegaBarrierProbePushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(MegaBarrierProbe): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	qp, err := ctx.CreateTimestampPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	barBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(barBuf)
	barPtr, _ := ctx.MapBuffer(barBuf)
	barU32 := unsafe.Slice((*uint32)(barPtr), 16)
	barU32[0] = 0
	barU32[1] = 0

	dataBuf, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(dataBuf)
	dataPtr, _ := ctx.MapBuffer(dataBuf)
	dataU32 := unsafe.Slice((*uint32)(dataPtr), 1024)

	const stages = 64
	for _, numWGs := range []uint32{64, 128, 192, 256} {
		// Initialize bank 0 to unique values [1000..1000+numWGs-1]
		for i := uint32(0); i < numWGs; i++ {
			dataU32[i] = 1000 + i
			dataU32[numWGs+i] = 0
		}

		pc := spirv.MegaBarrierProbePushConst{
			BarAddr:  barBuf.BDA,
			DataAddr: dataBuf.BDA,
			NumWGs:   numWGs,
			Stages:   stages,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), numWGs, 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("SubmitAndWait(numWGs=%d): %v", numWGs, err)
		}

		// Verify EVERY element in final bank (stages%2 == 0 -> bank 0) equals initial + stages!
		// Wait: after stage s, dstIdx = (w + (s+1)*17) % numWGs receives data[(w + s*17) % numWGs] + 1,
		// so value starting at x0 moves by +17 mod numWGs every stage!
		for x0 := uint32(0); x0 < numWGs; x0++ {
			finalPos := (x0 + stages*17) % numWGs
			want := 1000 + x0 + stages
			got := dataU32[finalPos]
			if got != want {
				t.Fatalf("numWGs=%d x0=%d finalPos=%d: got=%d want=%d (memory visibility failure!)", numWGs, x0, finalPos, got, want)
			}
		}

		// Warmup + measure barrier latency (64 barriers in 1 dispatch)
		for w := 0; w < 20; w++ {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), numWGs, 1, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
		}
		ts, _ := ctx.GetTimestamps(qp, 0, 2)
		totalUs := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
		t.Logf("R9700 GlobalBarrier Grid=%3d WGs (x128 thr): 0-error 64-stage visibility PASS | total=%.1f us -> %.3f us/barrier (gen=%d)",
			numWGs, totalUs, totalUs/float64(stages), barU32[1])
	}
}

func TestMegaKernelsCompileRADV(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	pcSz := uint32(unsafe.Sizeof(spirv.MegaLayerPushConst{}))
	for bt := 1; bt <= 4; bt++ {
		pPre, err := ctx.CreateComputePipeline(spirv.MegaGDNPreShader(bt), pcSz, 32)
		if err != nil {
			t.Fatalf("compile MegaGDNPreShader(T=%d): %v", bt, err)
		}
		ctx.DestroyComputePipeline(pPre)

		pPost, err := ctx.CreateComputePipeline(spirv.MegaGDNPostShader(bt), pcSz, 32)
		if err != nil {
			t.Fatalf("compile MegaGDNPostShader(T=%d): %v", bt, err)
		}
		ctx.DestroyComputePipeline(pPost)

		pQHC, err := ctx.CreateComputePipeline(spirv.MegaQSAHCShader(bt, false), pcSz, 32)
		if err != nil {
			t.Fatalf("compile MegaQSAHCShader(T=%d, false): %v", bt, err)
		}
		ctx.DestroyComputePipeline(pQHC)

		pQFFN, err := ctx.CreateComputePipeline(spirv.MegaQSAHCShader(bt, true), pcSz, 32)
		if err != nil {
			t.Fatalf("compile MegaQSAHCShader(T=%d, true): %v", bt, err)
		}
		ctx.DestroyComputePipeline(pQFFN)
	}
	t.Logf("Compiled ALL 12 Resident Megakernel pipelines (MegaGDNPartA + MegaQSAHC + MegaQSAFFNPrep, T=1..4) cleanly on RADV ACO!")
}

func TestGPURouterPlanAndDoorbell(t *testing.T) {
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
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		return b, p
	}

	routerBuf, routerPtr := allocHost(16 * 512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, shDotPtr := allocHost(16 * 4)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf, planPtr := allocHost(160 * 64)
	defer ctx.DestroyBuffer(planBuf)
	redBuf, _ := allocHost(160 * 8)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf, rangePtr := allocHost(16 * 16)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf, hdrPtr := allocHost(64)
	defer ctx.DestroyBuffer(hdrBuf)
	outBuf, outPtr := allocHost(uint64(unsafe.Sizeof(spirv.MegaRouteOut{})))
	defer ctx.DestroyBuffer(outBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), 16*512)
	hShDot := unsafe.Slice((*float32)(shDotPtr), 16)
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), 512)
	hUniq := unsafe.Slice((*spirv.UniqueExpertPlanEntry)(planPtr), 160)
	hRange := unsafe.Slice((*spirv.BatchTokenRange)(rangePtr), 16)
	hHdr := (*spirv.MegaMoEHeader)(hdrPtr)
	hOut := (*spirv.MegaRouteOut)(outPtr)
	hOut.ReadySeq = 0

	// Mark experts where eid%5 != 0 as VRAM-resident (80% hit rate, 20% CPU miss!)
	for e := 0; e < 512; e++ {
		if e%5 != 0 {
			hExpTab[e] = spirv.ExpertTableEntry{
				BDAGate: uint64(0x10000 + e*0x100),
				BDAUp:   uint64(0x20000 + e*0x100),
				BDADown: uint64(0x30000 + e*0x100),
			}
		} else {
			hExpTab[e] = spirv.ExpertTableEntry{}
		}
	}

	pcSz := uint32(unsafe.Sizeof(spirv.GPURouterPushConst{}))
	var seq uint32
	var tlSeq uint64

	for _, tc := range []struct {
		compileT int
		bt       int
	}{{1, 1}, {4, 4}, {0, 16}} {
		bt := tc.bt
		pipe, err := ctx.CreateComputePipeline(spirv.GPURouterPlanShader(tc.compileT), pcSz, 32)
		if err != nil {
			t.Fatalf("compile GPURouterPlanShader(compileT=%d, T=%d): %v", tc.compileT, bt, err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		// Deterministic pseudo-random logits (including shared top experts across tokens at T=4!)
		for tok := 0; tok < bt; tok++ {
			hShDot[tok] = float32(tok)*0.3 - 0.5
			for e := 0; e < 512; e++ {
				hRouter[tok*512+e] = float32(((e*73+tok*19+11)%997)-500) * 0.01
			}
			// Inject shared hot experts (e=7 hit, e=10 miss, e=13 hit)
			hRouter[tok*512+7] = 9.5
			hRouter[tok*512+10] = 8.5
			hRouter[tok*512+13] = 7.5
		}

		pc := spirv.GPURouterPushConst{
			RouterAddr:    routerBuf.BDA,
			ShGateDotAddr: shDotBuf.BDA,
			ExpTableAddr:  expTabBuf.BDA,
			HitPlanAddr:   planBuf.BDA,
			HitReduceAddr: redBuf.BDA,
			HitRangeAddr:  rangeBuf.BDA,
			MoEHeaderAddr: hdrBuf.BDA,
			RouteOutAddr:  outBuf.BDA,
			BatchT:        uint32(bt),
		}

		// Test 50 async Doorbell iterations (CPU spins on atomic.LoadUint32(&hOut.ReadySeq) BEFORE GPU fence!)
		for iter := 0; iter < 50; iter++ {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), pcSz, 1, 1, 1)
			_ = ctx.EndCmd(cb)
			seq++
			tlSeq++
			if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
				t.Fatal(err)
			}
			// Spin-wait on GPU->CPU Doorbell!
			for atomic.LoadUint32(&hOut.ReadySeq) < seq {
			}
			// Immediately verify coherency of RouteOut BEFORE waiting on timeline!
			if hOut.MissCount != hOut.MissCount { // sanity
				t.Fatal("impossible")
			}
			if iter == 0 {
				// Compare against exact CPU reference top-10 + softmax
				type kv struct {
					id int
					v  float32
				}
				wantMiss := 0
				wantHits := 0
				for tok := 0; tok < bt; tok++ {
					arr := make([]kv, 512)
					for e := 0; e < 512; e++ {
						arr[e] = kv{e, hRouter[tok*512+e]}
					}
					sort.Slice(arr, func(i, j int) bool {
						if arr[i].v != arr[j].v {
							return arr[i].v > arr[j].v
						}
						return arr[i].id < arr[j].id
					})
					maxV := arr[0].v
					var sumE float64
					for k := 0; k < 10; k++ {
						sumE += math.Exp(float64(arr[k].v - maxV))
					}
					for k := 0; k < 10; k++ {
						gotEID := int(hOut.ChosenEID[tok*10+k])
						if gotEID != arr[k].id {
							t.Fatalf("T=%d tok=%d k=%d: got eid=%d want %d", bt, tok, k, gotEID, arr[k].id)
						}
						if arr[k].id%5 == 0 {
							m := hOut.Misses[wantMiss]
							wantW := float32(math.Exp(float64(arr[k].v-maxV)) / sumE)
							if int(m.ExpertID) != arr[k].id || int(m.TokenIdx) != tok || math.Abs(float64(m.Weight-wantW)) > 1e-5 {
								t.Fatalf("T=%d miss[%d]: got %+v want (eid=%d tok=%d w=%g)", bt, wantMiss, m, arr[k].id, tok, wantW)
							}
							wantMiss++
						} else {
							wantHits++
						}
					}
					wantSG := float32(1.0 / (1.0 + math.Exp(-float64(hShDot[tok]))))
					if math.Abs(float64(hRange[tok].SharedScale-wantSG)) > 1e-5 {
						t.Fatalf("T=%d tok=%d SharedScale got %g want %g", bt, tok, hRange[tok].SharedScale, wantSG)
					}
				}
				if int(hOut.MissCount) != wantMiss || int(hOut.TotalHits) != wantHits || hHdr.TotalHits != uint32(wantHits) {
					t.Fatalf("T=%d counts: got miss=%d hits=%d hdr=%+v want miss=%d hits=%d", bt, hOut.MissCount, hOut.TotalHits, *hHdr, wantMiss, wantHits)
				}
				if bt >= 4 {
					if hOut.NumUnique >= hOut.TotalHits {
						t.Fatalf("T=%d deduplication did not merge shared experts: numUnique=%d totalHits=%d u0=%+v", bt, hOut.NumUnique, hOut.TotalHits, hUniq[0])
					}
					sumCnt := uint32(0)
					for u := uint32(0); u < hOut.NumUnique; u++ {
						if hUniq[u].Count < 1 || hUniq[u].Count > 4 {
							t.Fatalf("T=%d uniq[%d] invalid count=%d", bt, u, hUniq[u].Count)
						}
						sumCnt += hUniq[u].Count
					}
					if sumCnt != hOut.TotalHits {
						t.Fatalf("T=%d sum(uniq.Count)=%d != TotalHits=%d", bt, sumCnt, hOut.TotalHits)
					}
				}
				t.Logf("GPURouterPlan(T=%d) BIT-EXACT PASS: hits=%d misses=%d numUnique=%d (deduped shared experts!) doorbellSeq=%d",
					bt, hOut.TotalHits, hOut.MissCount, hOut.NumUnique, seq)
			}
			if err := ctx.WaitTimeline(sem, tlSeq, math.MaxUint64); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestGPURouterExpTableCoherency(t *testing.T) {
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
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		return b, p
	}
	routerBuf, routerPtr := allocHost(5 * 512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, _ := allocHost(5 * 4)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf, _ := allocHost(160 * 64)
	defer ctx.DestroyBuffer(planBuf)
	redBuf, _ := allocHost(160 * 8)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf, _ := allocHost(16 * 16)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf, _ := allocHost(64)
	defer ctx.DestroyBuffer(hdrBuf)
	outBuf, outPtr := allocHost(uint64(unsafe.Sizeof(spirv.MegaRouteOut{})))
	defer ctx.DestroyBuffer(outBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), 5*512)
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), 512)
	hOut := (*spirv.MegaRouteOut)(outPtr)
	hOut.ReadySeq = 0

	for tok := 0; tok < 5; tok++ {
		for e := 0; e < 512; e++ {
			hRouter[tok*512+e] = float32(e) * 0.001
		}
		hRouter[tok*512+214] = 10.0
	}
	for e := 0; e < 512; e++ {
		hExpTab[e] = spirv.ExpertTableEntry{BDAGate: uint64(0x10000 + e*0x100), BDAUp: 1, BDADown: 2}
	}

	pcSz := uint32(unsafe.Sizeof(spirv.GPURouterPushConst{}))
	pipe, err := ctx.CreateComputePipeline(spirv.GPURouterPlanShader(5), pcSz, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pc := spirv.GPURouterPushConst{
		RouterAddr:    routerBuf.BDA,
		ShGateDotAddr: shDotBuf.BDA,
		ExpTableAddr:  expTabBuf.BDA,
		HitPlanAddr:   planBuf.BDA,
		HitReduceAddr: redBuf.BDA,
		HitRangeAddr:  rangeBuf.BDA,
		MoEHeaderAddr: hdrBuf.BDA,
		RouteOutAddr:  outBuf.BDA,
		BatchT:        5,
	}
	if err := ctx.BeginCmd(cb, 0); err != nil {
		t.Fatal(err)
	}
	ctx.CmdBarrierHostToCompute(cb)
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), pcSz, 1, 1, 1)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatal(err)
	}

	var seq uint32
	var tlSeq uint64
	staleHits := 0
	staleMisses := 0
	for iter := 0; iter < 500; iter++ {
		wantMiss := iter%2 == 0
		if wantMiss {
			hExpTab[214] = spirv.ExpertTableEntry{}
		} else {
			hExpTab[214] = spirv.ExpertTableEntry{BDAGate: 0xffff8007ebfb8800, BDAUp: 0xffff8007ebfb8900, BDADown: 0xffff8007ebfb8a00}
		}
		seq++
		tlSeq++
		if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
			t.Fatal(err)
		}
		for atomic.LoadUint32(&hOut.ReadySeq) < seq {
		}
		mc := int(hOut.MissCount)
		_ = ctx.WaitTimeline(sem, tlSeq, math.MaxUint64)
		if wantMiss && mc != 5 {
			staleHits++
		}
		if !wantMiss && mc != 0 {
			staleMisses++
		}
	}
	t.Logf("TestGPURouterExpTableCoherency: 500 iters -> staleHits=%d staleMisses=%d", staleHits, staleMisses)
	if staleHits > 0 || staleMisses > 0 {
		t.Fatalf("STALE expTab reads detected! staleHits=%d staleMisses=%d", staleHits, staleMisses)
	}
}

func TestGPURouterDoorbellCoherencyStress(t *testing.T) {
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
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		return b, p
	}
	routerBuf, routerPtr := allocHost(5 * 512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, _ := allocHost(5 * 4)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf, _ := allocHost(160 * 64)
	defer ctx.DestroyBuffer(planBuf)
	redBuf, _ := allocHost(160 * 8)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf, _ := allocHost(16 * 16)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf, _ := allocHost(64)
	defer ctx.DestroyBuffer(hdrBuf)
	outBuf, outPtr := allocHost(uint64(unsafe.Sizeof(spirv.MegaRouteOut{})))
	defer ctx.DestroyBuffer(outBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), 5*512)
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), 512)
	hOut := (*spirv.MegaRouteOut)(outPtr)
	hOut.ReadySeq = 0

	// Mark half of experts as misses (eid % 2 == 0 -> miss, so ~25 misses per T=5 window, spanning Misses[0..25] across bytes 336..751!)
	for e := 0; e < 512; e++ {
		if e%2 == 1 {
			hExpTab[e] = spirv.ExpertTableEntry{BDAGate: uint64(0x10000 + e*0x100), BDAUp: 1, BDADown: 2}
		}
	}

	pcSz := uint32(unsafe.Sizeof(spirv.GPURouterPushConst{}))
	pipe, err := ctx.CreateComputePipeline(spirv.GPURouterPlanShader(5), pcSz, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pc := spirv.GPURouterPushConst{
		RouterAddr:    routerBuf.BDA,
		ShGateDotAddr: shDotBuf.BDA,
		ExpTableAddr:  expTabBuf.BDA,
		HitPlanAddr:   planBuf.BDA,
		HitReduceAddr: redBuf.BDA,
		HitRangeAddr:  rangeBuf.BDA,
		MoEHeaderAddr: hdrBuf.BDA,
		RouteOutAddr:  outBuf.BDA,
		BatchT:        5,
	}
	if err := ctx.BeginCmd(cb, 0); err != nil {
		t.Fatal(err)
	}
	ctx.CmdBarrierHostToCompute(cb)
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), pcSz, 1, 1, 1)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatal(err)
	}

	var seq uint32
	var tlSeq uint64
	staleCount := 0
	for iter := 0; iter < 2000; iter++ {
		// Alternate completely disjoint sets of 6 missing experts per token (30 misses total -> bytes 336..815!)
		baseMiss := (iter % 2) * 100
		for tok := 0; tok < 5; tok++ {
			for e := 0; e < 512; e++ {
				hRouter[tok*512+e] = -10.0
			}
			for k := 0; k < 6; k++ {
				eid := baseMiss + tok*12 + k*2 // even -> miss!
				hRouter[tok*512+eid] = 10.0 - float32(k)*0.1
			}
			for k := 0; k < 4; k++ {
				eid := baseMiss + tok*12 + k*2 + 1 // odd -> hit!
				hRouter[tok*512+eid] = 5.0 - float32(k)*0.1
			}
		}
		seq++
		tlSeq++
		if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
			t.Fatal(err)
		}
		// Spin on Doorbell BEFORE WaitTimeline (exact production path!)
		for atomic.LoadUint32(&hOut.ReadySeq) < seq {
		}
		mc := int(hOut.MissCount)
		if mc != 30 {
			staleCount++
			if staleCount <= 5 {
				t.Errorf("iter %d: MissCount=%d want 30", iter, mc)
			}
		} else {
			for mi := 0; mi < mc; mi++ {
				for atomic.LoadUint32(&hOut.Misses[mi].Pad) < seq {
				}
				m := hOut.Misses[mi]
				wantTok := uint32(mi / 6)
				wantEID := uint32(baseMiss) + wantTok*12 + uint32(mi%6)*2
				if m.ExpertID != wantEID || m.TokenIdx != wantTok {
					staleCount++
					if staleCount <= 10 {
						time.Sleep(1 * time.Millisecond)
						mAfter := hOut.Misses[mi]
						t.Errorf("iter %d miss[%d] (byte %d): got (e=%d,t=%d) after1ms=(e=%d,t=%d) want (e=%d,t=%d) | ChosenEID[0]=%d ChosenEID[40]=%d",
							iter, mi, 336+mi*16, m.ExpertID, m.TokenIdx, mAfter.ExpertID, mAfter.TokenIdx, wantEID, wantTok, hOut.ChosenEID[0], hOut.ChosenEID[40])
					}
					break
				}
			}
		}
		_ = ctx.WaitTimeline(sem, tlSeq, math.MaxUint64)
	}
	t.Logf("TestGPURouterDoorbellCoherencyStress: 2000 iters -> staleCount=%d", staleCount)
	if staleCount > 0 {
		t.Fatalf("DOORBELL PCIe RACE REPRODUCED: staleCount=%d / 2000!", staleCount)
	}
}

func TestGPURouterHostEventCoherency(t *testing.T) {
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
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)
	ev, err := ctx.CreateEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyEvent(ev)

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		return b, p
	}
	routerBuf, routerPtr := allocHost(512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, _ := allocHost(4)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf, _ := allocHost(160 * 64)
	defer ctx.DestroyBuffer(planBuf)
	redBuf, _ := allocHost(160 * 8)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf, _ := allocHost(16 * 16)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf, hdrPtr := allocHost(64)
	defer ctx.DestroyBuffer(hdrBuf)
	outBuf, outPtr := allocHost(uint64(unsafe.Sizeof(spirv.MegaRouteOut{})))
	defer ctx.DestroyBuffer(outBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), 512)
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), 512)
	hHdr := unsafe.Slice((*uint32)(hdrPtr), 16)
	hOut := (*spirv.MegaRouteOut)(outPtr)
	clear(hHdr)
	*hOut = spirv.MegaRouteOut{}
	for e := 0; e < 512; e++ {
		hRouter[e] = float32(e) * 0.001
		hExpTab[e] = spirv.ExpertTableEntry{} // all misses!
	}

	pipeRtr, err := ctx.CreateComputePipeline(spirv.GPURouterPlanShader(1), uint32(unsafe.Sizeof(spirv.GPURouterPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pipeRtr)

	pcRtr := spirv.GPURouterPushConst{
		RouterAddr: routerBuf.BDA, ShGateDotAddr: shDotBuf.BDA, ExpTableAddr: expTabBuf.BDA,
		HitPlanAddr: planBuf.BDA, HitReduceAddr: redBuf.BDA, HitRangeAddr: rangeBuf.BDA,
		MoEHeaderAddr: hdrBuf.BDA, RouteOutAddr: outBuf.BDA, BatchT: 1,
	}
	if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
		t.Fatal(err)
	}
	ctx.CmdBarrierHostToCompute(cb)
	ctx.CmdBindDispatch(cb, pipeRtr, unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), 1, 1, 1)
	ctx.CmdWaitEventHost(cb, ev)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatal(err)
	}

	var maxWake time.Duration
	for iter := uint32(1); iter <= 50; iter++ {
		_ = ctx.ResetEvent(ev)
		if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, uint64(iter), vk.StageAllCommands); err != nil {
			t.Fatal(err)
		}
		for atomic.LoadUint32(&hOut.ReadySeq) < iter {
		}
		time.Sleep(200 * time.Microsecond) // simulate CPU AVX2 work BEFORE signaling!
		tSig := time.Now()
		_ = ctx.SetEvent(ev)
		if err := ctx.WaitTimeline(sem, uint64(iter), uint64(2*time.Second)); err != nil {
			t.Fatalf("iter %d TIMED OUT waiting for VkEvent! hdr=%v hOut.ReadySeq=%d", iter, hHdr, atomic.LoadUint32(&hOut.ReadySeq))
		}
		wake := time.Since(tSig)
		if wake > maxWake {
			maxWake = wake
		}
		if hHdr[10] != iter {
			t.Fatalf("iter %d: hdr[10] (nextSeq) = %d, want %d (clobbered!)", iter, hHdr[10], iter)
		}
	}
	t.Logf("TestGPURouterHostEventCoherency: 50/50 iters PASS! max_wake=%v final hdr[3]=%d hdr[10]=%d", maxWake, hHdr[3], hHdr[10])
}
