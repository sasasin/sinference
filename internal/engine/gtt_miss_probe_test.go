package engine

import (
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func TestProbeGTTMiss_LockScaling(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GTT lock scaling probe in -short")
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

	// Tiny kernel reading 1 uint32 from src and writing to dst (verifies GPU visibility of highest locked segment)
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0) // src
	a.SLoadB64(4, 0, 8) // dst
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))
	a.GlobalLoadB32Ex(1, 0, 2, 0, rdna4.THLoadNT, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.GlobalStoreB32Ex(0, 1, 4, 0, rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		t.Fatalf("finalize read kernel: %v", err)
	}
	kRead, err := ctx.LoadSpec(rdna4.KernelSpec{
		Name:        "probe_gtt_read_u32",
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   32,
		Code:        code,
	})
	if err != nil {
		t.Fatalf("LoadSpec: %v", err)
	}
	defer kRead.Destroy()

	dstBuf, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine: %v", err)
	}
	defer dstBuf.Free()
	ka, err := ctx.AllocKernarg(64)
	if err != nil {
		t.Fatalf("AllocKernarg: %v", err)
	}
	defer ka.Free()

	const maxSegs = 36
	segs := make([]*RAMSegment, 0, maxSegs)
	locked := make([]*hsa.Buffer, 0, maxSegs)
	defer func() {
		tU := time.Now()
		for i := len(locked) - 1; i >= 0; i-- {
			locked[i].Free()
		}
		if len(locked) > 0 {
			t.Logf("[Probe 2A Unlock] unlocked %d segs (%.1f GiB) in %v",
				len(locked), float64(len(locked))*0.5, time.Since(tU))
		}
		for i := len(segs) - 1; i >= 0; i-- {
			segs[i].Free()
		}
	}()

	checkpoints := map[int]bool{1: true, 4: true, 8: true, 16: true, 24: true, 32: true, 36: true}
	var totalLockMS float64
	for s := 1; s <= maxSegs; s++ {
		seg, err := AllocRAMSegment(4)
		if err != nil {
			t.Logf("[Probe 2A LockScaling] AllocRAMSegment stopped at seg %d (%.1f GiB): %v", s, float64(s)*0.5, err)
			break
		}
		segs = append(segs, seg)
		sentinel := 0xA5000000 | uint32(s)
		*(*uint32)(unsafe.Pointer(&seg.Mem[0])) = sentinel

		t0 := time.Now()
		lb, err := ctx.LockHostMemory(unsafe.Pointer(&seg.Mem[0]), uint64(len(seg.Mem)))
		dtMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Logf("[Probe 2A LockScaling] LockHostMemory FAILED at seg %d (%.1f GiB): %v (prior total=%.1f ms)",
				s, float64(s-1)*0.5, err, totalLockMS)
			break
		}
		totalLockMS += dtMS
		locked = append(locked, lb)

		if checkpoints[s] {
			dstBuf.U32Slice()[0] = 0
			ka.U64Slice()[0] = lb.Addr
			ka.U64Slice()[1] = dstBuf.Addr
			if _, err := q.DispatchAQLSync(kRead, hsa.D3(32, 1, 1), hsa.D3(uint32(32), uint32(1), uint32(1)), ka.Ptr, hsa.AQLDispatchOpts{Acq: hsa.FenceSystem, Rel: hsa.FenceSystem}); err != nil {
				t.Fatalf("GPU read sentinel seg %d: %v", s, err)
			}
			got := dstBuf.U32Slice()[0]
			if got != sentinel {
				t.Fatalf("GPU read sentinel mismatch at seg %d: got 0x%x want 0x%x", s, got, sentinel)
			}
			t.Logf("[Probe 2A LockScaling] seg=%2d (%.1f GiB) | last=%.2f ms | avg=%.2f ms/seg | total=%.1f ms | sentinel=OK",
				s, float64(s)*0.5, dtMS, totalLockMS/float64(s), totalLockMS)
		}
	}
}

func probeCosAndMaxDiff(ref, got []float32) (cosSim, maxDiff float64) {
	var dot, nr, ng float64
	for i := range ref {
		r := float64(ref[i])
		g := float64(got[i])
		dot += r * g
		nr += r * r
		ng += g * g
		if d := math.Abs(r - g); d > maxDiff {
			maxDiff = d
		}
	}
	if nr == 0 && ng == 0 {
		return 1.0, maxDiff
	}
	return dot / (math.Sqrt(nr) * math.Sqrt(ng)), maxDiff
}

func TestProbeGTTMiss_MoEComparison(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GTT MoE comparison probe in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		KeepVRAMMiB:     1536,
		MaxVRAMSegments: 0,
		CopyRAMExperts:  true,
		KVResidentCells: 16384,
		Adapt:           AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	ctx := eng.hsaCtx
	cfg := &eng.Cfg
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}

	// Pick one IQ2_S+IQ4_NL layer and one Q2_0 Down layer that have >= 8 TierRAM experts in ramSegs.
	type layerPick struct {
		label string
		layer int
		gType gguf.TensorType
		dType gguf.TensorType
		eids  []int
		locs  []ExpertLoc
	}
	findLayer := func(wantDown gguf.TensorType, label string) *layerPick {
		for l := 0; l < cfg.BlockCount; l++ {
			dt := eng.expertLocs[l*cfg.ExpertCount].DownType
			if dt != wantDown {
				continue
			}
			var eids []int
			var locs []ExpertLoc
			for e := 0; e < cfg.ExpertCount && len(eids) < 8; e++ {
				loc := eng.expertLocs[l*cfg.ExpertCount+e]
				if loc.Tier == TierRAM && loc.SegIdx >= 0 && loc.SegIdx < len(eng.ramSegs) && eng.ramSegs[loc.SegIdx].Mem != nil && loc.PtrGate != nil {
					eids = append(eids, e)
					locs = append(locs, loc)
				}
			}
			if len(eids) == 8 {
				return &layerPick{
					label: label,
					layer: l,
					gType: locs[0].GateType,
					dType: locs[0].DownType,
					eids:  eids,
					locs:  locs,
				}
			}
		}
		return nil
	}

	picks := []*layerPick{
		findLayer(gguf.TypeIQ4_NL, "IQ2_S+IQ4_NL"),
		findLayer(gguf.TypeQ2_0, "IQ2_S+Q2_0"),
	}

	// Lock only the unique RAMSegments touched by our selected experts.
	lockedSegs := make(map[int]*hsa.Buffer)
	defer func() {
		for _, lb := range lockedSegs {
			lb.Free()
		}
	}()
	for _, pk := range picks {
		if pk == nil {
			continue
		}
		for _, loc := range pk.locs {
			if _, ok := lockedSegs[loc.SegIdx]; ok {
				continue
			}
			seg := eng.ramSegs[loc.SegIdx]
			lb, err := ctx.LockHostMemory(unsafe.Pointer(&seg.Mem[0]), uint64(len(seg.Mem)))
			if err != nil {
				t.Fatalf("LockHostMemory seg %d: %v", loc.SegIdx, err)
			}
			lockedSegs[loc.SegIdx] = lb
		}
	}
	t.Logf("[Probe 2B] Locked %d RAM segments (%.1f GiB) for GTT MoE comparison", len(lockedSegs), float64(len(lockedSegs))*0.5)

	gttAddrOf := func(loc ExpertLoc, ptr unsafe.Pointer) uint64 {
		seg := eng.ramSegs[loc.SegIdx]
		base := uintptr(unsafe.Pointer(&seg.Mem[0]))
		off := uintptr(ptr) - base
		return lockedSegs[loc.SegIdx].Addr + uint64(off)
	}

	// Allocate staging VRAM buffer (enough for 8 experts x ~3 MiB), zero host buffer, and isolated output buffers.
	const maxMiss = 8
	stageVRAM, err := ctx.AllocVRAM(64 * 1024 * 1024)
	if err != nil {
		t.Fatalf("AllocVRAM stageVRAM: %v", err)
	}
	defer stageVRAM.Free()

	maxOutFloats := MaxBatchT * cfg.D
	zeroHost, err := ctx.AllocHostFine(uint64(maxOutFloats * 4))
	if err != nil {
		t.Fatalf("AllocHostFine zeroHost: %v", err)
	}
	defer zeroHost.Free()
	clear(zeroHost.F32Slice())

	outDev, err := ctx.AllocVRAM(uint64(maxOutFloats * 4))
	if err != nil {
		t.Fatalf("AllocVRAM outDev: %v", err)
	}
	defer outDev.Free()

	outHost, err := ctx.AllocHostFine(uint64(maxOutFloats * 4))
	if err != nil {
		t.Fatalf("AllocHostFine outHost: %v", err)
	}
	defer outHost.Free()

	xHost, err := ctx.AllocHostFine(uint64(MaxBatchT * cfg.D * 4))
	if err != nil {
		t.Fatalf("AllocHostFine xHost: %v", err)
	}
	defer xHost.Free()
	xF32 := xHost.F32Slice()
	for i := range xF32 {
		xF32[i] = float32((i%29)-14) * 0.02
	}
	// Copy deterministic X into eng.scX
	if err := ctx.SDMACopySync(eng.scX.Ptr, true, xHost.Ptr, false, uint64(MaxBatchT*cfg.D*4), ctx.DefaultSDMAEngine()); err != nil {
		t.Fatalf("SDMA X: %v", err)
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

	type caseCfg struct {
		T       int
		missCnt int
		shared  bool // if true: T=12, 4 unique experts each used by 3 tokens = 12 hits
	}
	cases := []caseCfg{
		{1, 1, false}, {1, 2, false}, {1, 4, false}, {1, 8, false},
		{4, 1, false}, {4, 2, false}, {4, 4, false}, {4, 8, false},
		{6, 1, false}, {6, 2, false}, {6, 4, false}, {6, 8, false},
		{12, 1, false}, {12, 2, false}, {12, 4, false}, {12, 8, false},
		{12, 4, true},
	}

	cpuOut := make([]float32, maxOutFloats)
	sdmaEng := ctx.DefaultSDMAEngine()

	for _, pk := range picks {
		if pk == nil {
			t.Logf("skipping missing layer pick")
			continue
		}
		gU1, gU2 := eng.lutForUniqGateUp(pk.gType)
		dL1, dL2 := eng.lutFor(pk.dType)
		t.Logf("=== Layer %d (%s: gate=%s down=%s, expertBytes~%.2f MiB) ===",
			pk.layer, pk.label, pk.gType, pk.dType,
			float64(pk.locs[0].GateSize+pk.locs[0].UpSize+pk.locs[0].DownSize)/(1024*1024))
		t.Logf("%-14s | %9s | %19s | %9s | %8s | %8s | %9s",
			"Case", "GTT(us)", "SDMA+VRAM(us)", "CPU(us)", "GTT/CPU", "SDMA/CPU", "cosSim")

		for _, cc := range cases {
			T := cc.T
			missCnt := cc.missCnt
			var cpuMisses []cpuexec.MissExpert
			var bdaG, bdaU, bdaD [maxMiss]uint64
			var stageOff [maxMiss][3]uint64
			var curOff uint64

			for i := range missCnt {
				loc := pk.locs[i]
				bdaG[i] = gttAddrOf(loc, loc.PtrGate)
				bdaU[i] = gttAddrOf(loc, loc.PtrUp)
				bdaD[i] = gttAddrOf(loc, loc.PtrDown)
				stageOff[i][0] = curOff
				curOff = (curOff + loc.GateSize + 255) &^ 255
				stageOff[i][1] = curOff
				curOff = (curOff + loc.UpSize + 255) &^ 255
				stageOff[i][2] = curOff
				curOff = (curOff + loc.DownSize + 255) &^ 255
			}

			// Helper to populate hit/uniq plans for either GTT BDAs or VRAM staging BDAs
			fillPlans := func(useVRAMStage bool) (numUniq uint32) {
				cpuMisses = cpuMisses[:0]
				getBDA := func(i int) (uint64, uint64, uint64) {
					if useVRAMStage {
						return stageVRAM.Addr + stageOff[i][0], stageVRAM.Addr + stageOff[i][1], stageVRAM.Addr + stageOff[i][2]
					}
					return bdaG[i], bdaU[i], bdaD[i]
				}
				if T == 1 {
					for i := range missCnt {
						g, u, d := getBDA(i)
						w := float32(0.10 + 0.01*float32(i))
						eng.hHitPlan[i] = isa.BatchHitPlanEntry{BDAGate: g, BDAUp: u, BDADown: d, Weight: w, TokenIdx: 0}
						cpuMisses = append(cpuMisses, cpuexec.MissExpert{
							GatePtr: pk.locs[i].PtrGate, UpPtr: pk.locs[i].PtrUp, DownPtr: pk.locs[i].PtrDown,
							GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: 0,
						})
					}
					eng.hHitRange[0] = isa.BatchTokenRange{StartHit: 0, EndHit: uint32(missCnt)}
					return uint32(missCnt)
				}
				var tokHits [MaxBatchT][]isa.HitReduceEntry
				slot := uint32(0)
				for i := range missCnt {
					g, u, d := getBDA(i)
					var ent isa.UniqueExpertPlanEntry
					ent.BDAGate, ent.BDAUp, ent.BDADown = g, u, d
					if cc.shared {
						ent.Count = 3
						for k := range 3 {
							tok := uint32((i*3 + k) % T)
							w := float32(0.10 + 0.01*float32(i+k))
							ent.TokIdx[k] = tok
							ent.HidSlot[k] = slot
							tokHits[tok] = append(tokHits[tok], isa.HitReduceEntry{HidSlot: slot, Weight: w})
							cpuMisses = append(cpuMisses, cpuexec.MissExpert{
								GatePtr: pk.locs[i].PtrGate, UpPtr: pk.locs[i].PtrUp, DownPtr: pk.locs[i].PtrDown,
								GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: tok,
							})
							slot++
						}
					} else {
						tok := uint32(i % T)
						w := float32(0.10 + 0.01*float32(i))
						ent.Count = 1
						ent.TokIdx[0] = tok
						ent.HidSlot[0] = slot
						tokHits[tok] = append(tokHits[tok], isa.HitReduceEntry{HidSlot: slot, Weight: w})
						cpuMisses = append(cpuMisses, cpuexec.MissExpert{
							GatePtr: pk.locs[i].PtrGate, UpPtr: pk.locs[i].PtrUp, DownPtr: pk.locs[i].PtrDown,
							GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: tok,
						})
						slot++
					}
					eng.hUniqPlan[i] = ent
				}
				rOff := uint32(0)
				for tok := range T {
					start := rOff
					for _, h := range tokHits[tok] {
						eng.hHitReduce[rOff] = h
						rOff++
					}
					eng.hHitRange[tok] = isa.BatchTokenRange{StartHit: start, EndHit: rOff}
				}
				return uint32(missCnt)
			}

			recordMoE := func(numUniq uint32) {
				rec.Reset()
				ctx.RecordWriteTimestamp(rec, tsPool, 0)
				rec.BarrierCompute(true)
				if T == 1 {
					pcGU := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scX.Addr, OutAddr: eng.scExpHid.Addr,
						LutAddr: gU1, Lut2Addr: gU2,
						TotalHits: numUniq, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
					}
					_ = ctx.RecordDispatch(rec, eng.batchGateUpPipes[pk.gType], unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), hsa.D3(uint32(cfg.ExpertFFNDim/4), numUniq, 1))
					ctx.RecordBarrierCompute(rec)
					pcDn := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpHid.Addr, OutAddr: outDev.Addr,
						LutAddr: dL1, Lut2Addr: dL2,
						TotalHits: 1, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
					}
					_ = ctx.RecordDispatch(rec, eng.batchDownPipes[pk.dType], unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/16), 1, 1))
				} else {
					pcGU := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scUniqPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scX.Addr, OutAddr: eng.scExpHid.Addr,
						LutAddr: gU1, Lut2Addr: gU2,
						TotalHits: numUniq, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
					}
					if pk.gType == gguf.TypeIQ2_S && cfg.ExpertFFNDim%16 == 0 && eng.pipeUniqGateUpIQ2S16R != nil {
						_ = ctx.RecordDispatch(rec, eng.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), hsa.D3(uint32(cfg.ExpertFFNDim/16), numUniq, 1))
					} else {
						_ = ctx.RecordDispatch(rec, eng.uniqGateUpPipes[pk.gType], unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), hsa.D3(uint32(cfg.ExpertFFNDim/4), numUniq, 1))
					}
					ctx.RecordBarrierCompute(rec)
					pcDn := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scUniqPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpHid.Addr, OutAddr: eng.scExpDownTmp.Addr,
						LutAddr: dL1, Lut2Addr: dL2,
						TotalHits: numUniq, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
					}
					switch {
					case pk.dType == gguf.TypeIQ4_NL && cfg.D%64 == 0 && eng.pipeUniqDownIQ4NL64R != nil:
						_ = ctx.RecordDispatch(rec, eng.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/64), numUniq, 1))

					case pk.dType == gguf.TypeQ2_0 && cfg.D%64 == 0 && eng.pipeUniqDownQ20_64R != nil:
						_ = ctx.RecordDispatch(rec, eng.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/64), numUniq, 1))

					default:
						_ = ctx.RecordDispatch(rec, eng.uniqDownPipes[pk.dType], unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/16), numUniq, 1))

					}
					ctx.RecordBarrierCompute(rec)
					pcRed := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitReduce.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpDownTmp.Addr, OutAddr: outDev.Addr,
						TotalHits: uint32(T), Rows: uint32(cfg.D),
					}
					_ = ctx.RecordDispatch(rec, eng.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(unsafe.Sizeof(pcRed)), hsa.D3(uint32(cfg.D/128), uint32(T), 1))
				}
				ctx.RecordWriteTimestamp(rec, tsPool, 1)
			}

			// (A) GPU GTT Direct Read
			nUniq := fillPlans(false)
			_ = ctx.SDMACopySync(outDev.Ptr, true, zeroHost.Ptr, false, uint64(T*cfg.D*4), sdmaEng)
			recordMoE(nUniq)
			_, err := rec.SubmitAndWait(q) // warmup
			if err != nil {
				t.Fatalf("GTT warmup T=%d miss=%d: %v", T, missCnt, err)
			}
			var gttBestUS = 1e9
			for range 5 {
				_ = ctx.SDMACopySync(outDev.Ptr, true, zeroHost.Ptr, false, uint64(T*cfg.D*4), sdmaEng)
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("GTT run T=%d miss=%d: %v", T, missCnt, err)
				}
				ts := tsPool.Read(0, 2)
				if us := hsa.PM4TicksToUS(ts[1] - ts[0]); us < gttBestUS {
					gttBestUS = us
				}
			}
			if err := ctx.SDMACopySync(outHost.Ptr, false, outDev.Ptr, true, uint64(T*cfg.D*4), sdmaEng); err != nil {
				t.Fatalf("SDMA readback: %v", err)
			}
			gttGot := append([]float32(nil), outHost.F32Slice()[:T*cfg.D]...)

			// (B) SDMA Staging -> VRAM MoE
			fillPlans(true)
			recordMoE(nUniq)
			var sdmaBestUS, vramBestUS = 1e9, 1e9
			for range 5 {
				_ = ctx.SDMACopySync(outDev.Ptr, true, zeroHost.Ptr, false, uint64(T*cfg.D*4), sdmaEng)
				tS := time.Now()
				for i := range missCnt {
					loc := pk.locs[i]
					_ = ctx.SDMACopySync(unsafe.Add(stageVRAM.Ptr, stageOff[i][0]), true, loc.PtrGate, false, loc.GateSize, sdmaEng)
					_ = ctx.SDMACopySync(unsafe.Add(stageVRAM.Ptr, stageOff[i][1]), true, loc.PtrUp, false, loc.UpSize, sdmaEng)
					_ = ctx.SDMACopySync(unsafe.Add(stageVRAM.Ptr, stageOff[i][2]), true, loc.PtrDown, false, loc.DownSize, sdmaEng)
				}
				sUS := float64(time.Since(tS).Microseconds())
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("VRAM run T=%d miss=%d: %v", T, missCnt, err)
				}
				ts := tsPool.Read(0, 2)
				vUS := hsa.PM4TicksToUS(ts[1] - ts[0])
				if sUS+vUS < sdmaBestUS+vramBestUS {
					sdmaBestUS = sUS
					vramBestUS = vUS
				}
			}

			// (C) CPU AVX2
			clear(cpuOut[:T*cfg.D])
			eng.cpuPool.RunExpertsBatch(cpuMisses, xF32[:T*cfg.D], cpuOut[:T*cfg.D], T, cfg.D, cfg.ExpertFFNDim) // warmup
			var cpuBestUS = 1e9
			for range 5 {
				clear(cpuOut[:T*cfg.D])
				tC := time.Now()
				eng.cpuPool.RunExpertsBatch(cpuMisses, xF32[:T*cfg.D], cpuOut[:T*cfg.D], T, cfg.D, cfg.ExpertFFNDim)
				if us := float64(time.Since(tC).Microseconds()); us < cpuBestUS {
					cpuBestUS = us
				}
			}

			cosSim, maxDiff := probeCosAndMaxDiff(cpuOut[:T*cfg.D], gttGot)
			var label string
			if T < 10 {
				label = "T=" + string(rune('0'+T))
			} else {
				label = "T=12"
			}
			label += " m=" + string(rune('0'+missCnt))
			if cc.shared {
				label += "x3"
			}
			t.Logf("%-14s | %9.1f | %7.1f+%5.1f=%6.1f | %9.1f | %7.2fx | %7.2fx | %.6f (%.2e)",
				label, gttBestUS, sdmaBestUS, vramBestUS, sdmaBestUS+vramBestUS, cpuBestUS,
				cpuBestUS/gttBestUS, cpuBestUS/(sdmaBestUS+vramBestUS), cosSim, maxDiff)
		}
	}
}

// TestProbeGTTMiss_AsyncDualSDMA measures GTT Direct Read vs Async Batched Dual-SDMA -> VRAM MoE
// (using 1 contiguous copy per aligned GTT-locked expert across SDMA engines 0x1 & 0x2, single wait)
// vs CPU AVX2 on real IQ2_S+IQ4_NL and IQ2_S+Q2_0 layers across T=1,2,4,6,8,12 and missCnt=1,2,4,8 + m=4x3.
func TestProbeGTTMiss_AsyncDualSDMA(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 async dual-SDMA MoE probe in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:      testShard1,
		Shard2Path:      testShard2,
		PLEPath:         testPLE,
		ProfilePath:     testProfile,
		ESPPath:         testESP,
		MTPPath:         testMTP,
		DraftVocabPath:  testDraftVocab,
		KeepVRAMMiB:     1536,
		MaxVRAMSegments: 0,
		CopyRAMExperts:  true,
		KVResidentCells: 16384,
		Adapt:           AdaptConfig{Enabled: false},
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()
	eng.WaitPhase2RAM()

	ctx := eng.hsaCtx
	cfg := &eng.Cfg
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	sdmaMask := ctx.Info.SDMAEngineMask
	eng0 := sdmaMask & -sdmaMask
	rem := sdmaMask &^ eng0
	eng1 := rem & -rem
	if eng0 == 0 {
		eng0 = 0x1
	}
	t.Logf("[AsyncDualSDMA] SDMAEngineMask=0x%x (eng0=0x%x eng1=0x%x)", sdmaMask, eng0, eng1)

	type layerPick struct {
		label string
		layer int
		gType gguf.TensorType
		dType gguf.TensorType
		eids  []int
		locs  []ExpertLoc
	}
	findIQ2SLayer := func(wantDown gguf.TensorType, label string) *layerPick {
		for l := 0; l < cfg.BlockCount; l++ {
			loc0 := eng.expertLocs[l*cfg.ExpertCount]
			if loc0.GateType != gguf.TypeIQ2_S || loc0.DownType != wantDown {
				continue
			}
			var eids []int
			var locs []ExpertLoc
			for e := 0; e < cfg.ExpertCount && len(eids) < 8; e++ {
				loc := eng.expertLocs[l*cfg.ExpertCount+e]
				if loc.Tier == TierRAM && loc.SegIdx >= 0 && loc.SegIdx < len(eng.ramSegs) && eng.ramSegs[loc.SegIdx].Mem != nil && loc.GTTBDAGate != 0 {
					eids = append(eids, e)
					locs = append(locs, loc)
				}
			}
			if len(eids) == 8 {
				return &layerPick{
					label: label,
					layer: l,
					gType: locs[0].GateType,
					dType: locs[0].DownType,
					eids:  eids,
					locs:  locs,
				}
			}
		}
		return nil
	}

	picks := []*layerPick{
		findIQ2SLayer(gguf.TypeIQ4_NL, "IQ2_S+IQ4_NL"),
		findIQ2SLayer(gguf.TypeQ2_0, "IQ2_S+Q2_0"),
	}

	const maxMiss = 8
	stageVRAM, err := ctx.AllocVRAM(64 * 1024 * 1024)
	if err != nil {
		t.Fatalf("AllocVRAM stageVRAM: %v", err)
	}
	defer stageVRAM.Free()

	zeroHost, err := ctx.AllocHostFine(uint64(MaxBatchT * cfg.D * 4))
	if err != nil {
		t.Fatalf("AllocHostFine zeroHost: %v", err)
	}
	defer zeroHost.Free()
	clear(zeroHost.F32Slice())

	outDev, err := ctx.AllocVRAM(uint64(MaxBatchT * cfg.D * 4))
	if err != nil {
		t.Fatalf("AllocVRAM outDev: %v", err)
	}
	defer outDev.Free()

	outHost, err := ctx.AllocHostFine(uint64(MaxBatchT * cfg.D * 4))
	if err != nil {
		t.Fatalf("AllocHostFine outHost: %v", err)
	}
	defer outHost.Free()

	xHost, err := ctx.AllocHostFine(uint64(MaxBatchT * cfg.D * 4))
	if err != nil {
		t.Fatalf("AllocHostFine xHost: %v", err)
	}
	defer xHost.Free()
	xF32 := xHost.F32Slice()
	for i := range xF32 {
		xF32[i] = float32(((i*17+3)%23)-11) * 0.05
	}
	if err := ctx.SDMACopySync(eng.scX.Ptr, true, xHost.Ptr, false, uint64(MaxBatchT*cfg.D*4), eng0); err != nil {
		t.Fatalf("upload x: %v", err)
	}

	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()

	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	sig0, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatalf("CreateSignal: %v", err)
	}
	defer sig0.Destroy()
	sig1, err := ctx.CreateSignal(0)
	if err != nil {
		t.Fatalf("CreateSignal: %v", err)
	}
	defer sig1.Destroy()

	type caseCfg struct {
		T       int
		missCnt int
		shared  bool
	}
	cases := []caseCfg{
		{1, 1, false}, {1, 2, false}, {1, 4, false},
		{2, 1, false}, {2, 2, false}, {2, 4, false},
		{4, 1, false}, {4, 2, false}, {4, 4, false}, {4, 8, false},
		{6, 1, false}, {6, 2, false}, {6, 4, false},
		{8, 1, false}, {8, 2, false}, {8, 4, false}, {8, 8, false},
		{12, 1, false}, {12, 2, false}, {12, 4, false}, {12, 8, false},
		{12, 4, true},
	}

	cpuOut := make([]float32, MaxBatchT*cfg.D)
	for _, pk := range picks {
		if pk == nil {
			t.Logf("skipping missing IQ2_S layer pick")
			continue
		}
		gU1, gU2 := eng.lutForUniqGateUp(pk.gType)
		dL1, dL2 := eng.lutFor(pk.dType)
		expBytes := pk.locs[0].GateSize + pk.locs[0].UpSize + pk.locs[0].DownSize
		t.Logf("=== Layer %d (%s: gate=%s down=%s, expertBytes~%.2f MiB) ===",
			pk.layer, pk.label, pk.gType, pk.dType, float64(expBytes)/(1024*1024))
		t.Logf("%-12s | %8s | %21s | %8s | %7s | %8s | %9s",
			"Case", "GTT(us)", "DualSDMA+VRAM(us)", "CPU(us)", "GTT/CPU", "SDMA/CPU", "GB/s(SDMA)")

		var stageOff [maxMiss][3]uint64
		var stageContig [maxMiss]bool
		var stageTotal [maxMiss]uint64
		var gttSrcPtr [maxMiss]unsafe.Pointer
		curOff := uint64(0)
		for i := range maxMiss {
			loc := pk.locs[i]
			aG := (loc.GateSize + 63) &^ 63
			aU := (loc.UpSize + 63) &^ 63
			aD := (loc.DownSize + 63) &^ 63
			stageOff[i] = [3]uint64{curOff, curOff + aG, curOff + aG + aU}
			seg := eng.ramSegs[loc.SegIdx]
			pG := seg.GTTPtrOf(loc.PtrGate)
			pU := seg.GTTPtrOf(loc.PtrUp)
			pD := seg.GTTPtrOf(loc.PtrDown)
			gttSrcPtr[i] = pG
			stageContig[i] = (uintptr(pU) == uintptr(pG)+uintptr(aG) && uintptr(pD) == uintptr(pG)+uintptr(aG+aU))
			stageTotal[i] = aG + aU + loc.DownSize
			curOff += aG + aU + aD
		}

		for _, cc := range cases {
			T := cc.T
			missCnt := cc.missCnt
			cpuMisses := make([]cpuexec.MissExpert, 0, missCnt*3)
			fillPlans := func(useStageVRAM bool) uint32 {
				cpuMisses = cpuMisses[:0]
				if T == 1 {
					for i := range missCnt {
						loc := pk.locs[i]
						var g, u, d uint64
						if useStageVRAM {
							g, u, d = stageVRAM.Addr+stageOff[i][0], stageVRAM.Addr+stageOff[i][1], stageVRAM.Addr+stageOff[i][2]
						} else {
							g, u, d = loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown
						}
						w := float32(0.10 + 0.01*float32(i))
						eng.hHitPlan[i] = isa.BatchHitPlanEntry{BDAGate: g, BDAUp: u, BDADown: d, Weight: w, TokenIdx: 0}
						cpuMisses = append(cpuMisses, cpuexec.MissExpert{
							GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
							GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: 0,
						})
					}
					eng.hHitRange[0] = isa.BatchTokenRange{StartHit: 0, EndHit: uint32(missCnt)}
					return uint32(missCnt)
				}
				var tokHits [MaxBatchT][]isa.HitReduceEntry
				slot := uint32(0)
				for i := range missCnt {
					loc := pk.locs[i]
					var ent isa.UniqueExpertPlanEntry
					if useStageVRAM {
						ent.BDAGate = stageVRAM.Addr + stageOff[i][0]
						ent.BDAUp = stageVRAM.Addr + stageOff[i][1]
						ent.BDADown = stageVRAM.Addr + stageOff[i][2]
					} else {
						ent.BDAGate = loc.GTTBDAGate
						ent.BDAUp = loc.GTTBDAUp
						ent.BDADown = loc.GTTBDADown
					}
					if cc.shared {
						ent.Count = 3
						for k := range 3 {
							tok := uint32((i*3 + k) % T)
							w := float32(0.08 + 0.01*float32(i*3+k))
							ent.TokIdx[k] = tok
							ent.HidSlot[k] = slot
							tokHits[tok] = append(tokHits[tok], isa.HitReduceEntry{HidSlot: slot, Weight: w})
							cpuMisses = append(cpuMisses, cpuexec.MissExpert{
								GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
								GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: tok,
							})
							slot++
						}
					} else {
						tok := uint32(i % T)
						w := float32(0.10 + 0.01*float32(i))
						ent.Count = 1
						ent.TokIdx[0] = tok
						ent.HidSlot[0] = slot
						tokHits[tok] = append(tokHits[tok], isa.HitReduceEntry{HidSlot: slot, Weight: w})
						cpuMisses = append(cpuMisses, cpuexec.MissExpert{
							GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
							GateType: pk.gType, DownType: pk.dType, Weight: w, TokenIdx: tok,
						})
						slot++
					}
					eng.hUniqPlan[i] = ent
				}
				rOff := uint32(0)
				for tok := range T {
					start := rOff
					for _, h := range tokHits[tok] {
						eng.hHitReduce[rOff] = h
						rOff++
					}
					eng.hHitRange[tok] = isa.BatchTokenRange{StartHit: start, EndHit: rOff}
				}
				return uint32(missCnt)
			}

			recordMoE := func(numUniq uint32) {
				rec.Reset()
				ctx.RecordWriteTimestamp(rec, tsPool, 0)
				rec.BarrierCompute(true)
				if T == 1 {
					pcGU := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scX.Addr, OutAddr: eng.scExpHid.Addr,
						LutAddr: gU1, Lut2Addr: gU2,
						TotalHits: numUniq, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
					}
					_ = ctx.RecordDispatch(rec, eng.batchGateUpPipes[pk.gType], unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), hsa.D3(uint32(cfg.ExpertFFNDim/4), numUniq, 1))
					ctx.RecordBarrierCompute(rec)
					pcDn := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpHid.Addr, OutAddr: outDev.Addr,
						LutAddr: dL1, Lut2Addr: dL2,
						TotalHits: 1, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
					}
					_ = ctx.RecordDispatch(rec, eng.batchDownPipes[pk.dType], unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/16), 1, 1))
				} else {
					pcGU := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scUniqPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scX.Addr, OutAddr: eng.scExpHid.Addr,
						LutAddr: gU1, Lut2Addr: gU2,
						TotalHits: numUniq, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
					}
					_ = ctx.RecordDispatch(rec, eng.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)), hsa.D3(uint32(cfg.ExpertFFNDim/16), numUniq, 1))
					ctx.RecordBarrierCompute(rec)
					pcDn := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scUniqPlan.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpHid.Addr, OutAddr: eng.scExpDownTmp.Addr,
						LutAddr: dL1, Lut2Addr: dL2,
						TotalHits: numUniq, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
					}
					switch {
					case pk.dType == gguf.TypeIQ4_NL && eng.pipeUniqDownIQ4NL64R != nil:
						_ = ctx.RecordDispatch(rec, eng.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/64), numUniq, 1))

					case pk.dType == gguf.TypeQ2_0 && eng.pipeUniqDownQ20_64R != nil:
						_ = ctx.RecordDispatch(rec, eng.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/64), numUniq, 1))

					default:
						_ = ctx.RecordDispatch(rec, eng.uniqDownPipes[pk.dType], unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)), hsa.D3(uint32(cfg.D/16), numUniq, 1))

					}
					ctx.RecordBarrierCompute(rec)
					pcRed := isa.BatchMultiExpertPushConst{
						PlanAddr: eng.scHitReduce.Addr, RangesAddr: eng.scHitRange.Addr,
						XAddr: eng.scExpDownTmp.Addr, OutAddr: outDev.Addr,
						TotalHits: uint32(T), Rows: uint32(cfg.D),
					}
					_ = ctx.RecordDispatch(rec, eng.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(unsafe.Sizeof(pcRed)), hsa.D3(uint32(cfg.D/128), uint32(T), 1))
				}
				ctx.RecordWriteTimestamp(rec, tsPool, 1)
			}

			// (A) GTT Direct Read
			nUniq := fillPlans(false)
			recordMoE(nUniq)
			_, _ = rec.SubmitAndWait(q) // warmup
			var gttBestUS = 1e9
			for range 5 {
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("GTT run: %v", err)
				}
				if us := hsa.PM4TicksToUS(tsPool.Read(0, 2)[1] - tsPool.Read(0, 2)[0]); us < gttBestUS {
					gttBestUS = us
				}
			}

			// (B) Async Dual-SDMA (1 contiguous op/expert, split 0x1/0x2, single wait) -> VRAM MoE
			fillPlans(true)
			recordMoE(nUniq)
			var sdmaBestUS, vramBestUS = 1e9, 1e9
			var totalBytes uint64
			for i := range missCnt {
				totalBytes += stageTotal[i]
			}
			for rep := range 6 {
				var ops0, ops1 int64
				for i := range missCnt {
					op := int64(3)
					if stageContig[i] {
						op = 1
					}
					if eng1 != 0 && (i&1) == 1 {
						ops1 += op
					} else {
						ops0 += op
					}
				}
				if ops0 > 0 {
					sig0.StoreRelease(ops0)
				}
				if ops1 > 0 {
					sig1.StoreRelease(ops1)
				}
				tS := time.Now()
				for i := range missCnt {
					em := eng0
					sg := sig0
					if eng1 != 0 && (i&1) == 1 {
						em = eng1
						sg = sig1
					}
					if stageContig[i] {
						if err := ctx.SDMACopyAsync(unsafe.Add(stageVRAM.Ptr, stageOff[i][0]), gttSrcPtr[i], stageTotal[i], hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: em, CompSig: sg}); err != nil {
							t.Fatalf("SDMACopyAsync contig: %v", err)
						}
					} else {
						loc := pk.locs[i]
						seg := eng.ramSegs[loc.SegIdx]
						_ = ctx.SDMACopyAsync(unsafe.Add(stageVRAM.Ptr, stageOff[i][0]), seg.GTTPtrOf(loc.PtrGate), loc.GateSize, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: em, CompSig: sg})
						_ = ctx.SDMACopyAsync(unsafe.Add(stageVRAM.Ptr, stageOff[i][1]), seg.GTTPtrOf(loc.PtrUp), loc.UpSize, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: em, CompSig: sg})
						_ = ctx.SDMACopyAsync(unsafe.Add(stageVRAM.Ptr, stageOff[i][2]), seg.GTTPtrOf(loc.PtrDown), loc.DownSize, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: em, CompSig: sg})
					}
				}
				if ops0 > 0 {
					_ = sig0.WaitZero(ctx.TimeoutTicks(5), true)
				}
				if ops1 > 0 {
					_ = sig1.WaitZero(ctx.TimeoutTicks(5), true)
				}
				sUS := float64(time.Since(tS).Microseconds())
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("VRAM run: %v", err)
				}
				vUS := hsa.PM4TicksToUS(tsPool.Read(0, 2)[1] - tsPool.Read(0, 2)[0])
				if rep > 0 && sUS+vUS < sdmaBestUS+vramBestUS {
					sdmaBestUS = sUS
					vramBestUS = vUS
				}
			}

			// (C) CPU AVX2
			clear(cpuOut[:T*cfg.D])
			eng.cpuPool.RunExpertsBatch(cpuMisses, xF32[:T*cfg.D], cpuOut[:T*cfg.D], T, cfg.D, cfg.ExpertFFNDim)
			var cpuBestUS = 1e9
			for range 5 {
				tC := time.Now()
				eng.cpuPool.RunExpertsBatch(cpuMisses, xF32[:T*cfg.D], cpuOut[:T*cfg.D], T, cfg.D, cfg.ExpertFFNDim)
				if us := float64(time.Since(tC).Microseconds()); us < cpuBestUS {
					cpuBestUS = us
				}
			}

			var label string
			if T < 10 {
				label = "T=" + string(rune('0'+T))
			} else {
				label = "T=12"
			}
			label += " m=" + string(rune('0'+missCnt))
			if cc.shared {
				label += "x3"
			}
			gbps := (float64(totalBytes) / 1e9) / (sdmaBestUS / 1e6)
			t.Logf("%-12s | %8.1f | %6.1f+%5.1f=%6.1f | %8.1f | %6.2fx | %7.2fx | %6.1f GB/s",
				label, gttBestUS, sdmaBestUS, vramBestUS, sdmaBestUS+vramBestUS, cpuBestUS,
				cpuBestUS/gttBestUS, cpuBestUS/(sdmaBestUS+vramBestUS), gbps)
		}
	}
}
