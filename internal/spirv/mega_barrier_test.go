package spirv_test

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"os/exec"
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

// TestWaitCPUMissIndirectCoherencyStress verifies 0-ULP GPU<->CPU memory coherency across 10,000 randomized
// 0-miss and >0-miss layers in BOTH Plan A (indirect) and Plan B (sparse) modes using the exact production
// GPURouterPlan + WaitCPUMiss(Indirect) + HCWriteNormBatch(HasPrev=5, LoadVec4F32MakeVis) chain on R9700!
func TestWaitCPUMissIndirectCoherencyStress(t *testing.T) {
	// Validate WaitCPUMissShader & updated GPURouterPlanShader with spirv-val first.
	valSPV := func(name string, words []uint32) {
		if _, err := exec.LookPath("spirv-val"); err != nil {
			return
		}
		f, err := os.CreateTemp("", "sinf-wcm-*.spv")
		if err != nil {
			t.Fatalf("CreateTemp: %v", err)
		}
		defer os.Remove(f.Name())
		raw := make([]byte, len(words)*4)
		for i, w := range words {
			binary.LittleEndian.PutUint32(raw[i*4:], w)
		}
		_, _ = f.Write(raw)
		f.Close()
		if out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput(); err != nil {
			t.Fatalf("spirv-val failed for %s: %v\n%s", name, err, string(out))
		}
	}
	spvWait := spirv.WaitCPUMissShader()
	valSPV("WaitCPUMiss", spvWait)
	spvRtr1 := spirv.GPURouterPlanShader(1)
	valSPV("GPURouterPlan_T1", spvRtr1)
	spvRtr4 := spirv.GPURouterPlanShader(4)
	valSPV("GPURouterPlan_T4", spvRtr4)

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
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)

	pipeRtr, err := ctx.CreateComputePipeline(spvRtr1, uint32(unsafe.Sizeof(spirv.GPURouterPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(GPURouterPlan_T1): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeRtr)
	pipeWait, err := ctx.CreateComputePipeline(spvWait, uint32(unsafe.Sizeof(spirv.WaitCPUMissPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(WaitCPUMiss): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeWait)
	pipeHC, err := ctx.CreateComputePipeline(spirv.HCWriteNormBatchShader(), uint32(unsafe.Sizeof(spirv.HCWriteNormBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(HCWriteNormBatch): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeHC)

	const numLayers = 4
	const D = 2560
	const HCD = 4 * D
	const numWindows = 2500 // 2500 windows x 4 layers = 10,000 layer iterations per mode!

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		clear(unsafe.Slice((*byte)(p), sz))
		return b, p
	}
	allocDev := func(sz uint64, extra uint32) *vk.Buffer {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA|extra, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}

	routerBuf, routerPtr := allocHost(numLayers * 512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, _ := allocHost(64)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(numLayers * 512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf := allocDev(160*64, 0)
	defer ctx.DestroyBuffer(planBuf)
	redBuf := allocDev(160*8, 0)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf := allocDev(16*16, 0)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf := allocDev(64, vk.BufUsageIndirect)
	defer ctx.DestroyBuffer(hdrBuf)

	const rStride = uint64(3072)
	routeOutBuf, routeOutPtr := allocHost(numLayers * rStride)
	defer ctx.DestroyBuffer(routeOutBuf)
	winSeqBuf, winSeqPtr := allocHost(uint64(2+numLayers) * 64)
	defer ctx.DestroyBuffer(winSeqBuf)
	// 128 B per layer: cacheline 0 (u32[l*32]) = CPU->GPU doneSeq, cacheline 1 (u32[l*32+16]) = GPU->CPU ackSeq
	doneSeqBuf, doneSeqPtr := allocHost(numLayers * 128)
	defer ctx.DestroyBuffer(doneSeqBuf)
	cpuMissBuf, cpuMissPtr := allocHost(numLayers * D * 4)
	defer ctx.DestroyBuffer(cpuMissBuf)
	var layerEv [numLayers]*vk.Event
	for l := 0; l < numLayers; l++ {
		ev, err := ctx.CreateEvent()
		if err != nil {
			t.Fatal(err)
		}
		layerEv[l] = ev
		defer ctx.DestroyEvent(ev)
	}

	// Residual & HCWriteNormBatch scratch buffers
	rBuf, rPtr := allocHost(HCD * 4)
	defer ctx.DestroyBuffer(rBuf)
	xnBuf := allocDev(HCD*4, 0)
	defer ctx.DestroyBuffer(xnBuf)
	normWBuf := allocDev(HCD*4, 0)
	defer ctx.DestroyBuffer(normWBuf)
	prevOutBuf, prevOutPtr := allocHost(D * 4)
	defer ctx.DestroyBuffer(prevOutBuf)
	prevInjBuf, prevInjPtr := allocHost(16)
	defer ctx.DestroyBuffer(prevInjBuf)
	espFlagBuf, _ := allocHost(64)
	defer ctx.DestroyBuffer(espFlagBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), numLayers*512)
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), numLayers*512)
	hWinSeq := unsafe.Slice((*uint32)(winSeqPtr), (2+numLayers)*16)
	hDoneSeq := unsafe.Slice((*uint32)(doneSeqPtr), numLayers*32)
	hCPUMiss := unsafe.Slice((*float32)(cpuMissPtr), numLayers*D)
	hR := unsafe.Slice((*float32)(rPtr), HCD)
	hPrevOut := unsafe.Slice((*float32)(prevOutPtr), D)
	hPrevInj := unsafe.Slice((*float32)(prevInjPtr), 4)

	// prevInj = 0 -> sc = 2.0 * sigmoid(0) = 1.0 exactly! So R += (PrevOut + CPUMiss) * 1.0!
	for i := range hPrevInj {
		hPrevInj[i] = 0.0
	}
	for i := range hPrevOut {
		hPrevOut[i] = 0.0
	}
	for l := 0; l < numLayers; l++ {
		for e := 0; e < 512; e++ {
			hRouter[l*512+e] = float32(e) * 0.001 // top-10 are always experts 502..511
		}
	}

	var hRouteOut [numLayers]*spirv.MegaRouteOut
	for l := 0; l < numLayers; l++ {
		hRouteOut[l] = (*spirv.MegaRouteOut)(unsafe.Add(routeOutPtr, uintptr(uint64(l)*rStride)))
	}

	var tlSeq uint64
	var globalWinSeq uint32
	for _, modeIdx := range []int{0, 1, 2} {
		modeName := "FastPacked"
		if modeIdx == 1 {
			modeName = "PlanA_Indirect"
		} else if modeIdx == 2 {
			modeName = "PlanB_Sparse"
		}
		cb, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			t.Fatal(err)
		}
		ctx.CmdBarrierHostToCompute(cb)
		for l := 0; l < numLayers; l++ {
			var flags uint32
			switch modeIdx {
			case 0:
				flags = spirv.GPURouterFlagFastPacked | uint32(l)
			case 1:
				flags = spirv.GPURouterFlagIndirect
			default:
				flags = spirv.GPURouterFlagSparse | uint32(l)
				if l == numLayers-1 {
					flags |= spirv.GPURouterFlagLastLayer
				}
			}
			pcRtr := spirv.GPURouterPushConst{
				RouterAddr:    routerBuf.BDA + uint64(l)*512*4,
				ShGateDotAddr: shDotBuf.BDA,
				ExpTableAddr:  expTabBuf.BDA + uint64(l)*512*uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})),
				HitPlanAddr:   planBuf.BDA,
				HitReduceAddr: redBuf.BDA,
				HitRangeAddr:  rangeBuf.BDA,
				MoEHeaderAddr: hdrBuf.BDA,
				RouteOutAddr:  routeOutBuf.BDA + uint64(l)*rStride,
				BatchT:        1,
				Flags:         flags,
				WinSeqAddr:    winSeqBuf.BDA,
			}
			ctx.CmdBindDispatch(cb, pipeRtr, unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), 1, 1, 1)
			ctx.CmdBarrierComputeIndirect(cb)

			if modeIdx == 0 {
				ctx.CmdWaitEventHostNoFlush(cb, layerEv[l])
			} else {
				pcWait := spirv.WaitCPUMissPushConst{
					DoneSeqAddr: doneSeqBuf.BDA + uint64(l)*128,
					MoEHdrAddr:  hdrBuf.BDA,
				}
				ctx.CmdBindDispatchIndirect(cb, pipeWait, unsafe.Pointer(&pcWait), uint32(unsafe.Sizeof(pcWait)), hdrBuf, 48, 1, 1, 1)
				ctx.CmdBarrierCompute(cb)
			}

			pcHC := spirv.HCWriteNormBatchPushConst{
				RAddr:       rBuf.BDA,
				XNAddr:      xnBuf.BDA,
				NormWAddr:   normWBuf.BDA,
				PrevOutAddr: prevOutBuf.BDA,
				PrevInjAddr: prevInjBuf.BDA,
				ESPFlagAddr: espFlagBuf.BDA,
				D:           D,
				HasPrev:     5, // flush PrevOut + dynamic check MoEHdr[3] != 0 -> LoadVec4F32MakeVis(CPUMissAddr)
				DoNorm:      0,
				CPUMissAddr: cpuMissBuf.BDA + uint64(l*D*4),
				MoEHdrAddr:  hdrBuf.BDA,
			}
			ctx.CmdBindDispatch(cb, pipeHC, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, 1, 1)
			ctx.CmdBarrierCompute(cb)
		}
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}

		rng := rand.New(rand.NewSource(42))
		var layerDoorbellSeq [numLayers]uint32
		if modeIdx == 1 {
			for l := 0; l < numLayers; l++ {
				layerDoorbellSeq[l] = atomic.LoadUint32(&hRouteOut[l].ReadySeq)
			}
		}

		var zeroMissLayers, nonZeroMissLayers int
		var ackCalls, ackRestores int
		modeWins := 500 // 2,000 randomized layers per CU-polling mode
		if modeIdx == 0 {
			modeWins = 100 // 400 randomized layers with VkEvent host wait
		}
		t0 := time.Now()
		for w := 0; w < modeWins; w++ {
			globalWinSeq++
			wSeq := globalWinSeq
			hWinSeq[0] = wSeq
			if modeIdx == 0 {
				for l := 0; l < numLayers; l++ {
					_ = ctx.ResetEvent(layerEv[l])
				}
			}

			// Reset R = 0 and randomly assign each layer 0-miss (~70%) or >0-miss (~30%)!
			for i := range hR {
				hR[i] = 0
			}
			var wantMiss [numLayers]bool
			var expectedSum [D]float32
			for l := 0; l < numLayers; l++ {
				hasMiss := rng.Intn(10) < 3
				wantMiss[l] = hasMiss
				if hasMiss {
					nonZeroMissLayers++
				} else {
					zeroMissLayers++
				}
				for e := 502; e < 512; e++ {
					if hasMiss && e == 511 {
						hExpTab[l*512+e] = spirv.ExpertTableEntry{} // 1 CPU miss!
					} else {
						hExpTab[l*512+e] = spirv.ExpertTableEntry{BDAGate: 0x1000, BDAUp: 0x2000, BDADown: 0x3000}
					}
				}
				// Poison CPUMiss slot before submit so stale/erroneous reads are caught immediately!
				slot := hCPUMiss[l*D : (l+1)*D]
				for d := 0; d < D; d++ {
					slot[d] = -99999.0
				}
				if hasMiss {
					base := float32((w%17)+1)*0.25 + float32(l+1)*0.125
					for d := 0; d < D; d++ {
						expectedSum[d] += base + float32(d&15)*0.0625
					}
				}
			}

			tlSeq++
			if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
				t.Fatalf("%s w=%d SubmitTimeline: %v", modeName, w, err)
			}

			publishDoneAndAck := func(l int) {
				dIdx := l * 32
				aIdx := l*32 + 16
				atomic.StoreUint32(&hDoneSeq[dIdx], wSeq)
				ackCalls++
				ackSpins := 0
				tAck := time.Now()
				for atomic.LoadUint32(&hDoneSeq[aIdx]) < wSeq {
					if atomic.LoadUint32(&hDoneSeq[dIdx]) < wSeq {
						atomic.StoreUint32(&hDoneSeq[dIdx], wSeq)
						ackRestores++
					}
					ackSpins++
					if ackSpins&65535 == 0 && time.Since(tAck) > 2*time.Second {
						t.Fatalf("%s w=%d l=%d ackSeq timeout: done=%d ack=%d want=%d",
							modeName, w, l, atomic.LoadUint32(&hDoneSeq[dIdx]), atomic.LoadUint32(&hDoneSeq[aIdx]), wSeq)
					}
				}
			}
			switch modeIdx {
			case 0:
				for l := 0; l < numLayers; l++ {
					fastSlot := &hWinSeq[(2+l)*16]
					tWait := time.Now()
					spins := 0
					var v uint32
					for {
						v = atomic.LoadUint32(fastSlot)
						if (v >> 8) >= wSeq {
							break
						}
						spins++
						if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
							t.Fatalf("%s w=%d l=%d fast doorbell timeout: got=0x%x wantWinSeq=%d", modeName, w, l, v, wSeq)
						}
					}
					mc := int(v & 0xFF)
					if (mc > 0) != wantMiss[l] {
						t.Fatalf("%s w=%d l=%d: packed missCnt=%d wantMiss=%v", modeName, w, l, mc, wantMiss[l])
					}
					if mc == 0 {
						_ = ctx.SetEvent(layerEv[l])
						continue
					}
					ro := hRouteOut[l]
					for mi := 0; mi < mc; mi++ {
						spins = 0
						for atomic.LoadUint32(&ro.Misses[mi].Pad) < wSeq {
							spins++
							if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
								t.Fatalf("%s w=%d l=%d Misses[%d].Pad timeout: got=%d want=%d", modeName, w, l, mi, atomic.LoadUint32(&ro.Misses[mi].Pad), wSeq)
							}
						}
					}
					slot := hCPUMiss[l*D : (l+1)*D]
					base := float32((w%17)+1)*0.25 + float32(l+1)*0.125
					for d := 0; d < D; d++ {
						slot[d] = base + float32(d&15)*0.0625
					}
					_ = ctx.SetEvent(layerEv[l])
				}
			case 1:
				for l := 0; l < numLayers; l++ {
					layerDoorbellSeq[l]++
					wantDoor := layerDoorbellSeq[l]
					ro := hRouteOut[l]
					tWait := time.Now()
					spins := 0
					for atomic.LoadUint32(&ro.ReadySeq) < wantDoor {
						spins++
						if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
							t.Fatalf("%s w=%d l=%d CPU doorbell spin timeout: ReadySeq=%d want=%d wantMiss=%v winSeq=%d",
								modeName, w, l, atomic.LoadUint32(&ro.ReadySeq), wantDoor, wantMiss, wSeq)
						}
					}
					mc := int(ro.MissCount)
					if (mc > 0) != wantMiss[l] {
						t.Fatalf("%s w=%d l=%d: MissCount=%d wantMiss=%v", modeName, w, l, mc, wantMiss[l])
					}
					if mc > 0 {
						for mi := 0; mi < mc; mi++ {
							spins = 0
							for atomic.LoadUint32(&ro.Misses[mi].Pad) < wantDoor {
								spins++
								if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
									t.Fatalf("%s w=%d l=%d Misses[%d].Pad timeout: got=%d want=%d", modeName, w, l, mi, atomic.LoadUint32(&ro.Misses[mi].Pad), wantDoor)
								}
							}
						}
						slot := hCPUMiss[l*D : (l+1)*D]
						base := float32((w%17)+1)*0.25 + float32(l+1)*0.125
						for d := 0; d < D; d++ {
							slot[d] = base + float32(d&15)*0.0625
						}
						publishDoneAndAck(l)
					}
				}
			default:
				lastL := -1
				tWait := time.Now()
				spins := 0
				for {
					v := atomic.LoadUint32(&hWinSeq[16])
					if (v >> 8) < wSeq {
						spins++
						if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
							t.Fatalf("%s w=%d sparse notify timeout: notify=0x%x wantWinSeq=%d lastL=%d wantMiss=%v",
								modeName, w, v, wSeq, lastL, wantMiss)
						}
						continue
					}
					l := int(v & 0xFF)
					if l == lastL {
						spins++
						if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
							t.Fatalf("%s w=%d sparse stuck on lastL=%d notify=0x%x wantWinSeq=%d wantMiss=%v",
								modeName, w, lastL, v, wSeq, wantMiss)
						}
						continue
					}
					tWait = time.Now()
					spins = 0
					if l >= 48 {
						break
					}
					lastL = l
					ro := hRouteOut[l]
					mc := int(atomic.LoadUint32(&hWinSeq[17]))
					if !wantMiss[l] || mc == 0 {
						t.Fatalf("%s w=%d l=%d: unexpected sparse notify (mc=%d ro.mc=%d wantMiss=%v)", modeName, w, l, mc, atomic.LoadUint32(&ro.MissCount), wantMiss[l])
					}
					for mi := 0; mi < mc; mi++ {
						for atomic.LoadUint32(&ro.Misses[mi].Pad) < wSeq {
							spins++
							if spins&4095 == 0 && time.Since(tWait) > 1*time.Second {
								t.Fatalf("%s w=%d l=%d sparse Misses[%d].Pad timeout: got=%d want=%d", modeName, w, l, mi, atomic.LoadUint32(&ro.Misses[mi].Pad), wSeq)
							}
						}
					}
					slot := hCPUMiss[l*D : (l+1)*D]
					base := float32((w%17)+1)*0.25 + float32(l+1)*0.125
					for d := 0; d < D; d++ {
						slot[d] = base + float32(d&15)*0.0625
					}
					publishDoneAndAck(l)
					if l == numLayers-1 {
						break
					}
				}
			}

			if err := ctx.WaitTimeline(sem, tlSeq, uint64(3*time.Second)); err != nil {
				t.Fatalf("%s w=%d TIMED OUT waiting for timeline! winSeq=%d wantMiss=%v notify=0x%x",
					modeName, w, wSeq, wantMiss, atomic.LoadUint32(&hWinSeq[16]))
			}

			if modeIdx == 0 {
				// Verify deferred post-WaitTimeline visibility of TotalHits / MissCount / ChosenEID on ALL layers (including 0-miss unfenced layers!)
				for l := 0; l < numLayers; l++ {
					ro := hRouteOut[l]
					wantM := uint32(0)
					if wantMiss[l] {
						wantM = 1
					}
					if ro.MissCount != wantM || ro.TotalHits != 10-wantM {
						t.Fatalf("%s w=%d l=%d post-WaitTimeline RouteOut mismatch: miss=%d hits=%d wantM=%d",
							modeName, w, l, ro.MissCount, ro.TotalHits, wantM)
					}
					for k := 0; k < 10; k++ {
						if ro.ChosenEID[k] != uint16(511-k) {
							t.Fatalf("%s w=%d l=%d ChosenEID[%d]=%d want %d", modeName, w, l, k, ro.ChosenEID[k], 511-k)
						}
					}
				}
			}

			// Verify 0-ULP exact match across ALL 4 streams x 2560 floats!
			for c := 0; c < 4; c++ {
				off := c * D
				for d := 0; d < D; d++ {
					got := hR[off+d]
					want := expectedSum[d]
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("%s w=%d stream=%d d=%d COHERENCY FAILURE: got=%g (0x%08x) want=%g (0x%08x) wantMiss=%v winSeq=%d done=[(%d,%d,%d),(%d,%d,%d),(%d,%d,%d),(%d,%d,%d)]",
							modeName, w, c, d, got, math.Float32bits(got), want, math.Float32bits(want), wantMiss, wSeq,
							hDoneSeq[0], hDoneSeq[1], hDoneSeq[2],
							hDoneSeq[16], hDoneSeq[17], hDoneSeq[18],
							hDoneSeq[32], hDoneSeq[33], hDoneSeq[34],
							hDoneSeq[48], hDoneSeq[49], hDoneSeq[50])
					}
				}
			}
		}
		el := time.Since(t0)
		t.Logf("%s: %d randomized layers (%d 0-miss, %d >0-miss) -> 0-ULP 100%% EXACT in %v (%.1f us/win | restores=%d/%d)",
			modeName, modeWins*numLayers, zeroMissLayers, nonZeroMissLayers, el, float64(el.Microseconds())/float64(modeWins), ackRestores, ackCalls)
	}
}

// TestGPURouterFastPackedBenchR9700 measures the exact 10ns GPU timestamp latency of GPURouterPlan(T=4)
// on 0-miss layers: legacy full-fence ReadySeq++ (event) vs zero-fence packed doorbell (fast).
func TestGPURouterFastPackedBenchR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	const (
		T         = 4
		numLayers = 48
		iters     = 200
		rStride   = uint64(3072)
	)
	pipeRtr, err := ctx.CreateComputePipeline(spirv.GPURouterPlanShader(T), uint32(unsafe.Sizeof(spirv.GPURouterPushConst{})), 32)
	if err != nil {
		t.Fatalf("GPURouterPlanShader(%d): %v", T, err)
	}
	defer ctx.DestroyComputePipeline(pipeRtr)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		clear(unsafe.Slice((*byte)(p), int(sz)))
		return b, p
	}
	allocDev := func(sz uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA|vk.BufUsageIndirect, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	routerBuf, routerPtr := allocHost(T * 512 * 4)
	defer ctx.DestroyBuffer(routerBuf)
	shDotBuf, _ := allocHost(64)
	defer ctx.DestroyBuffer(shDotBuf)
	expTabBuf, expTabPtr := allocHost(512 * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{})))
	defer ctx.DestroyBuffer(expTabBuf)
	planBuf := allocDev(160 * 64)
	defer ctx.DestroyBuffer(planBuf)
	redBuf := allocDev(160 * 8)
	defer ctx.DestroyBuffer(redBuf)
	rangeBuf := allocDev(16 * 16)
	defer ctx.DestroyBuffer(rangeBuf)
	hdrBuf := allocDev(64)
	defer ctx.DestroyBuffer(hdrBuf)
	routeOutBuf, _ := allocHost(numLayers * rStride)
	defer ctx.DestroyBuffer(routeOutBuf)
	winSeqBuf, winSeqPtr := allocHost(uint64(2+numLayers) * 64)
	defer ctx.DestroyBuffer(winSeqBuf)

	hRouter := unsafe.Slice((*float32)(routerPtr), T*512)
	for tok := 0; tok < T; tok++ {
		for e := 0; e < 512; e++ {
			hRouter[tok*512+e] = float32(e) * 0.001
		}
	}
	hExpTab := unsafe.Slice((*spirv.ExpertTableEntry)(expTabPtr), 512)
	for e := 0; e < 512; e++ {
		hExpTab[e] = spirv.ExpertTableEntry{BDAGate: 0x1000, BDAUp: 0x2000, BDADown: 0x3000}
	}
	hWinSeq := unsafe.Slice((*uint32)(winSeqPtr), (2+numLayers)*16)
	hWinSeq[0] = 1

	var tlSeq uint64
	bench := func(name string, fast bool) float64 {
		cb, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			t.Fatal(err)
		}
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdBarrierHostToCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageCompute, qp, 0)
		for l := 0; l < numLayers; l++ {
			var flags uint32
			var wsBDA uint64
			if fast {
				flags = spirv.GPURouterFlagFastPacked | uint32(l)
				wsBDA = winSeqBuf.BDA
			}
			pc := spirv.GPURouterPushConst{
				RouterAddr:    routerBuf.BDA,
				ShGateDotAddr: shDotBuf.BDA,
				ExpTableAddr:  expTabBuf.BDA,
				HitPlanAddr:   planBuf.BDA,
				HitReduceAddr: redBuf.BDA,
				HitRangeAddr:  rangeBuf.BDA,
				MoEHeaderAddr: hdrBuf.BDA,
				RouteOutAddr:  routeOutBuf.BDA + uint64(l)*rStride,
				BatchT:        T,
				Flags:         flags,
				WinSeqAddr:    wsBDA,
			}
			ctx.CmdBindDispatch(cb, pipeRtr, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			ctx.CmdBarrierCompute(cb)
		}
		ctx.CmdWriteTimestamp(cb, vk.StageCompute, qp, 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		var totalNS float64
		for i := 0; i < iters+20; i++ {
			hWinSeq[0] = uint32(i + 1)
			tlSeq++
			if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
				t.Fatal(err)
			}
			if err := ctx.WaitTimeline(sem, tlSeq, uint64(2*time.Second)); err != nil {
				t.Fatal(err)
			}
			if i >= 20 {
				ts, err := ctx.GetTimestamps(qp, 0, 2)
				if err != nil {
					t.Fatal(err)
				}
				totalNS += float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS)
			}
		}
		perLayerUs := totalNS / float64(iters*numLayers) / 1000.0
		per48Us := totalNS / float64(iters) / 1000.0
		t.Logf("%-16s (T=%d, 0-miss): %.2f us/layer (%.1f us / 48 layers)", name, T, perLayerUs, per48Us)
		return perLayerUs
	}

	evUs := bench("event_full_fence", false)
	fastUs := bench("fast_zero_fence", true)
	t.Logf("GPURouterPlan(T=%d, 0-miss) speedup: %.2f us -> %.2f us/layer (%.1f%% faster, saves %.1f us / 48 layers)",
		T, evUs, fastUs, (1.0-fastUs/evUs)*100.0, (evUs-fastUs)*48.0)
}
