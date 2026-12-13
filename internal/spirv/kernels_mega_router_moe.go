package spirv

// ExpertTableEntry is a 32-byte GPU-readable table entry mirroring Engine.expertLocs[layer*512 + eid].
// BDAGate == 0 indicates an off-VRAM expert (CPU miss).
type ExpertTableEntry struct {
	BDAGate uint64
	BDAUp   uint64
	BDADown uint64
	Pad     uint64
}

// MegaMissEntry is a 16-byte GPU->CPU miss descriptor written into MegaRouteOut.Misses.
type MegaMissEntry struct {
	ExpertID uint32
	TokenIdx uint32
	Weight   float32
	Pad      uint32
}

// MegaRouteOut is the HOST_COHERENT SysRAM doorbell & routing summary written by GPURouterPlanShader
// so the CPU wakes up via atomic load on ReadySeq (~1 us) and executes AVX2 CPU misses 100% overlapped with GPU MoE!
// Sized for MaxBatchT = 16 (up to 160 chosen experts / misses).
type MegaRouteOut struct {
	ReadySeq  uint32             // atomically incremented by GPU AFTER MakeAvailable barrier
	MissCount uint32             // number of valid entries in Misses[0..MissCount-1]
	TotalHits uint32             // total VRAM hits across T tokens
	NumUnique uint32             // unique VRAM expert groups (for T >= 2)
	ChosenEID [160]uint16        // [T*10] chosen expert IDs packed 2/u32 (u32[4..83], fits in 1x256B channel for T<=6!)
	Misses    [160]MegaMissEntry // exact CPU misses for cpuPool.RunExpertsBatch (u32[84..723], 16B aligned)
}

// MegaMoEHeader is a 40-byte pure DEVICE_LOCAL header + VkDispatchIndirectCommand structs written by
// GPURouterPlanShader and consumed directly by vkCmdDispatchIndirect (ZERO wasted empty WGs!).
type MegaMoEHeader struct {
	TotalHits  uint32    // 0
	NumUnique  uint32    // 4
	BatchT     uint32    // 8
	MissCount  uint32    // 12
	IndirectGU [3]uint32 // 16: {guGX, numUniqOrHits, 1} for UniqGateUpV2 / BatchGateUpV2
	IndirectDn [3]uint32 // 28: {dnGX, numUniq, 1} for UniqDownV2
}

// GPURouterPushConst is the 96-byte push constant for GPURouterPlanShader.
type GPURouterPushConst struct {
	RouterAddr    uint64 // [T, 512] F32 router logits
	ShGateDotAddr uint64 // [T] F32 shared gate dot products
	ExpTableAddr  uint64 // [512] ExpertTableEntry for THIS layer (base + layer*512*32)
	HitPlanAddr   uint64 // T==1: BatchHitPlanEntry[10]; T>=2: UniqueExpertPlanEntry[T*10]
	HitReduceAddr uint64 // T>=2: HitReduceEntry[T*10]
	HitRangeAddr  uint64 // BatchTokenRange[T]
	MoEHeaderAddr uint64 // MegaMoEHeader (16 B in VRAM)
	RouteOutAddr  uint64 // MegaRouteOut in HOST_COHERENT SysRAM (doorbell!)
	BatchT        uint32 // 1..16
	Pad           uint32
	XAddr         uint64 // [T, 2560] F32 in VRAM (ROUTE_V4=2 miss-only host copy source)
	XHostAddr     uint64 // [T, 2560] F32 in HOST_COHERENT SysRAM (0 = skip copy)
	WinSeqAddr    uint64 // optional BDA to live uint32 window seq (if != 0, stores exact winSeq into ReadySeq!)
}

// GPURouterPlanShader runs on 1 workgroup (128 threads = 4 Wave32s):
//   - batchT == 1: single-token BatchHitPlanEntry path.
//   - batchT >= 2: fixed-T deduplicated UniqueExpertPlanEntry path.
//   - batchT == 0: dynamic-T (T = pc.BatchT in 2..16) deduplicated UniqueExpertPlanEntry path!
//
// Phase 12 Parallelization:
//  1. All 4 waves select top-10 descending + parallel 10-lane subgroup softmax across tokens t = subID, subID+4, ... < T.
//  2. All T*10 threads IN PARALLEL write ChosenEID and fetch ExpertTable[eid] BDAs (1 VRAM latency instead of 40-160 serial!).
//  3. Thread 0 runs 100% LDS-only deduplication & slot assignment (0 VRAM/PCIe reads).
//  4. All T*10 threads IN PARALLEL write HitPlan/UniqPlan, HitReduce, and RouteOut.Misses in coalesced bursts.
//  5. Thread 0 emits OpMemoryBarrier(ScopeDevice, Release|MakeAvailable) and atomically increments RouteOut.ReadySeq!
//
// Grid = (1, 1, 1), local_size_x = 128.
func GPURouterPlanShader(batchT int) []uint32 {
	isSingle := (batchT == 1)
	maxT := batchT
	localX := uint32(128)
	numWaves := uint32(4)
	if batchT <= 0 {
		maxT = 16
		localX = 256 // 8 Wave32s for dynamic T=5..16 -> 2x faster Step 1 & 1-pass Step 1.5/2.5!
		numWaves = 8
	} else if batchT == 5 {
		localX = 160 // 5 Wave32s for T=5 -> ALL 5 tokens run Step 1 Top-10 100% in parallel (no 2nd serial pass on Wave 0!)
		numWaves = 5
	} else if batchT == 6 {
		localX = 192 // 6 Wave32s for T=6 -> ALL 6 tokens run Step 1 Top-10 100% in parallel + 30 u16 pairs in Wave 0!
		numWaves = 6
	}
	maxSlots := uint32(maxT * 10)
	logWaves := uint32(maxT)
	if logWaves > numWaves {
		logWaves = numWaves
	}

	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 88}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)

	// LDS buffers (<= 28 KB even at maxT=16 with 8 waves!)
	smemLog, ptrSLog := kb.DeclareWorkgroupF32(logWaves * 512)
	smemTopID, ptrSTopID := kb.DeclareWorkgroupU32(maxSlots)
	smemTopVal, ptrSTopVal := kb.DeclareWorkgroupF32(maxSlots)
	smemTopWt, ptrSTopWt := kb.DeclareWorkgroupF32(maxSlots)
	smemTokIdx, ptrSTokIdx := kb.DeclareWorkgroupU32(maxSlots)
	smemIsHit, ptrSIsHit := kb.DeclareWorkgroupU32(maxSlots)
	smemHitIdx, ptrSHitIdx := kb.DeclareWorkgroupU32(maxSlots)
	smemBDAG, ptrSBDAG := kb.DeclareWorkgroupU64(maxSlots)
	smemBDAU, ptrSBDAU := kb.DeclareWorkgroupU64(maxSlots)
	smemBDAD, ptrSBDAD := kb.DeclareWorkgroupU64(maxSlots)
	smemShSc, ptrSShSc := kb.DeclareWorkgroupF32(uint32(maxT))
	smemHasMiss, ptrSHasMiss := kb.DeclareWorkgroupU32(uint32(maxT))
	smemNextSeq, ptrSNextSeq := kb.DeclareWorkgroupU32(1)

	var smemSlot, ptrSSlot uint32
	var smemUCnt, ptrSUCnt uint32
	var smemUniqIdx, ptrSUniqIdx uint32
	var smemSubIdx, ptrSSubIdx uint32
	if !isSingle {
		smemSlot, ptrSSlot = kb.DeclareWorkgroupU32(512)
		smemUCnt, ptrSUCnt = kb.DeclareWorkgroupU32(maxSlots)
		smemUniqIdx, ptrSUniqIdx = kb.DeclareWorkgroupU32(maxSlots)
		smemSubIdx, ptrSSubIdx = kb.DeclareWorkgroupU32(maxSlots)
	}

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	kb.BeginMain(localX)

	vTotHits := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vTotHits, StorageFunction)
	vNumUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNumUniq, StorageFunction)
	vMissCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vMissCnt, StorageFunction)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	shDotBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	expTabU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(2, kb.TU64))
	planAddr := kb.LoadPC(3, kb.TU64)
	planU64 := kb.U64ToBuf(kb.PtrBufU64, planAddr)
	planU32 := kb.U64ToBuf(kb.PtrBufU32, planAddr)
	planF32 := kb.U64ToBuf(kb.PtrBufF32, planAddr)
	redAddr := kb.LoadPC(4, kb.TU64)
	redU32 := kb.U64ToBuf(kb.PtrBufU32, redAddr)
	redF32 := kb.U64ToBuf(kb.PtrBufF32, redAddr)
	rangeAddr := kb.LoadPC(5, kb.TU64)
	rangeU32 := kb.U64ToBuf(kb.PtrBufU32, rangeAddr)
	rangeF32 := kb.U64ToBuf(kb.PtrBufF32, rangeAddr)
	hdrU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outU32 := kb.U64ToBuf(kb.PtrBufU32, outAddr)

	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c12 := kb.M.ConstantU32(kb.TU32, 12)
	cLocalX := kb.M.ConstantU32(kb.TU32, localX)
	cNumWaves := kb.M.ConstantU32(kb.TU32, numWaves)
	c84 := kb.M.ConstantU32(kb.TU32, 84) // MegaRouteOut.Misses starts at u32 index 4 + 80 = 84 (byte 336, 16B aligned!)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4e38)
	cNone := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cZero64 := kb.M.ConstantU64(kb.TU64, 0)
	cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)

	var dynT uint32
	if batchT > 0 {
		dynT = kb.M.ConstantU32(kb.TU32, uint32(batchT))
	} else {
		dynT = kb.LoadPC(8, kb.TU32)
	}
	totalSlots := kb.IMul(dynT, c10)

	// Initialize smemSlot[0..511] = 0xFFFFFFFF in parallel
	if !isSingle {
		kb.ForU32(lid, c512, cLocalX, func(i uint32) {
			kb.StoreSharedU32(smemSlot, ptrSSlot, i, cNone)
		})
	}

	// Step 1: Each wave (subID in 0..numWaves-1) processes tokens t = subID, subID+numWaves, ... < dynT
	// using its own 512-float LDS slice smemLog[subID*512 .. subID*512+511].
	waveLogOff := kb.IMul(subID, c512)
	routerV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	kb.ForU32(subID, dynT, cNumWaves, func(t uint32) {
		rOffV4 := kb.IMul(t, c128)
		kb.ForU32(lane, c128, kb.C32, func(iv4 uint32) {
			v4 := kb.LoadVec4F32(routerV4Buf, kb.IAdd(rOffV4, iv4))
			base := kb.IAdd(waveLogOff, kb.Shl(iv4, kb.C2))
			kb.StoreSharedF32(smemLog, ptrSLog, base, kb.Extract(kb.TF32, v4, 0))
			kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(base, kb.C1), kb.Extract(kb.TF32, v4, 1))
			kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(base, kb.C2), kb.Extract(kb.TF32, v4, 2))
			kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(base, kb.C3), kb.Extract(kb.TF32, v4, 3))
		})
		kb.SubgroupBarrier()

		tBase10 := kb.IMul(t, c10)
		// 10 iterations of exact argmax with deterministic lower-eid tie-breaking
		kb.ForU32DontUnroll(kb.C0, c10, kb.C1, func(k uint32) {
			bestV, bestID := kb.ForU32AccumPairF32U32(lane, c512, kb.C32, cNegInf, c512, func(i, accV, accID uint32) (uint32, uint32) {
				v := kb.LoadSharedF32(smemLog, ptrSLog, kb.IAdd(waveLogOff, i))
				better := kb.FGt(v, accV)
				return kb.Select(kb.TF32, better, v, accV), kb.Select(kb.TU32, better, i, accID)
			})
			maxV := kb.SubgroupFMax(bestV)
			candID := kb.Select(kb.TU32, kb.FEq(bestV, maxV), bestID, c512)
			winID := kb.SubgroupUMin(candID)
			kb.If(kb.IEq(lane, kb.C0), func() {
				outIdx := kb.IAdd(tBase10, k)
				kb.StoreSharedU32(smemTopID, ptrSTopID, outIdx, winID)
				kb.StoreSharedF32(smemTopVal, ptrSTopVal, outIdx, maxV)
				kb.StoreSharedU32(smemTokIdx, ptrSTokIdx, outIdx, t)
				kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(waveLogOff, winID), cNegInf)
			})
			kb.SubgroupBarrier()
		})

		// Parallel 10-lane Softmax over top-10 + SharedScale = sigmoid(scShGateDot[t])
		maxR := kb.LoadSharedF32(smemTopVal, ptrSTopVal, tBase10)
		inTop10 := kb.ULt(lane, c10)
		safeLane := kb.Select(kb.TU32, inTop10, lane, kb.C0)
		valK := kb.LoadSharedF32(smemTopVal, ptrSTopVal, kb.IAdd(tBase10, safeLane))
		evK := kb.Select(kb.TF32, inTop10, kb.Exp(kb.FSub(valK, maxR)), kb.CF0)
		sumExp := kb.SubgroupFAdd(evK)
		kb.If(inTop10, func() {
			kb.StoreSharedF32(smemTopWt, ptrSTopWt, kb.IAdd(tBase10, lane), kb.FDiv(evK, sumExp))
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemShSc, ptrSShSc, t, kb.Sigmoid(kb.LoadF32(shDotBuf, t)))
		})
	})

	kb.WorkgroupBarrier()

	kb.M.Op(OpStore, vTotHits, kb.C0)
	// Step 1.5: ALL T*10 threads IN PARALLEL look up ExpertTable[eid], while packed uint16 pairs write RouteOut.ChosenEID!
	// Write ChosenEID via returning atomic exchange accumulated into vTotHits (sunk before ringDoorbell) so RDNA4
	// MUST receive PCIe completion packets from the x86 memory controller before incrementing ReadySeq!
	cSemRelMake := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable)
	cSemAcqRel := kb.M.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemUniformMemory|MemSemMakeAvailable|MemSemMakeVisible)
	atomicPutWait := func(idx, val uint32) {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, p, outU32, kb.C0, idx)
		old := kb.M.NewID()
		kb.M.Op(OpAtomicExchange, kb.TU32, old, p, cScopeDev, cSemAcqRel, val)
		prev := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, prev, vTotHits)
		kb.M.Op(OpStore, vTotHits, kb.BitOr(prev, old))
	}
	numPairs := kb.Shr(totalSlots, kb.C1)
	kb.ForU32(lid, numPairs, cLocalX, func(pi uint32) {
		i0 := kb.Shl(pi, kb.C1)
		e0 := kb.LoadSharedU32(smemTopID, ptrSTopID, i0)
		e1 := kb.LoadSharedU32(smemTopID, ptrSTopID, kb.IAdd(i0, kb.C1))
		atomicPutWait(kb.IAdd(kb.C4, pi), kb.BitOr(e0, kb.Shl(e1, kb.C16)))
	})
	kb.ForU32(lid, totalSlots, cLocalX, func(i uint32) {
		eid := kb.LoadSharedU32(smemTopID, ptrSTopID, i)
		eBase := kb.Shl(eid, kb.C2)
		bdaG := kb.LoadU64MakeVis(expTabU64, eBase, cScopeDev)
		bdaU := kb.LoadU64MakeVis(expTabU64, kb.IAdd(eBase, kb.C1), cScopeDev)
		bdaD := kb.LoadU64MakeVis(expTabU64, kb.IAdd(eBase, kb.C2), cScopeDev)

		kb.StoreSharedU64(smemBDAG, ptrSBDAG, i, bdaG)
		kb.StoreSharedU64(smemBDAU, ptrSBDAU, i, bdaU)
		kb.StoreSharedU64(smemBDAD, ptrSBDAD, i, bdaD)
		isHit := kb.BinOp(OpINotEqual, kb.TBool, bdaG, cZero64)
		kb.StoreSharedU32(smemIsHit, ptrSIsHit, i, kb.Select(kb.TU32, isHit, kb.C1, kb.C0))
	})

	kb.WorkgroupBarrier()

	// Step 2: Thread 0 runs 100% LDS-only deduplication & slot assignment (ZERO VRAM/PCIe reads!).
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.M.Op(OpStore, vTotHits, kb.C0)
		kb.M.Op(OpStore, vNumUniq, kb.C0)
		kb.M.Op(OpStore, vMissCnt, kb.C0)

		kb.ForU32DontUnroll(kb.C0, dynT, kb.C1, func(t uint32) {
			startHit := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, startHit, vTotHits)
			startMiss := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, startMiss, vMissCnt)
			tBase10 := kb.IMul(t, c10)

			kb.ForU32DontUnroll(kb.C0, c10, kb.C1, func(k uint32) {
				idx10 := kb.IAdd(tBase10, k)
				isHit := kb.INe(kb.LoadSharedU32(smemIsHit, ptrSIsHit, idx10), kb.C0)
				kb.IfElse(isHit, func() {
					hit := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, hit, vTotHits)
					kb.StoreSharedU32(smemHitIdx, ptrSHitIdx, idx10, hit)
					kb.M.Op(OpStore, vTotHits, kb.IAdd(hit, kb.C1))

					if !isSingle {
						eid := kb.LoadSharedU32(smemTopID, ptrSTopID, idx10)
						curSlot := kb.LoadSharedU32(smemSlot, ptrSSlot, eid)
						kb.If(kb.INe(curSlot, cNone), func() {
							cnt := kb.LoadSharedU32(smemUCnt, ptrSUCnt, curSlot)
							kb.If(kb.UGe(cnt, kb.C4), func() {
								kb.StoreSharedU32(smemSlot, ptrSSlot, eid, cNone)
							})
						})
						curSlot2 := kb.LoadSharedU32(smemSlot, ptrSSlot, eid)
						kb.IfElse(kb.IEq(curSlot2, cNone), func() {
							u := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, u, vNumUniq)
							kb.M.Op(OpStore, vNumUniq, kb.IAdd(u, kb.C1))
							kb.StoreSharedU32(smemSlot, ptrSSlot, eid, u)
							kb.StoreSharedU32(smemUCnt, ptrSUCnt, u, kb.C1)
							kb.StoreSharedU32(smemUniqIdx, ptrSUniqIdx, idx10, u)
							kb.StoreSharedU32(smemSubIdx, ptrSSubIdx, idx10, kb.C0)
						}, func() {
							c := kb.LoadSharedU32(smemUCnt, ptrSUCnt, curSlot2)
							kb.StoreSharedU32(smemUCnt, ptrSUCnt, curSlot2, kb.IAdd(c, kb.C1))
							kb.StoreSharedU32(smemUniqIdx, ptrSUniqIdx, idx10, curSlot2)
							kb.StoreSharedU32(smemSubIdx, ptrSSubIdx, idx10, c)
						})
					}
				}, func() {
					m := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, m, vMissCnt)
					kb.StoreSharedU32(smemHitIdx, ptrSHitIdx, idx10, m)
					kb.M.Op(OpStore, vMissCnt, kb.IAdd(m, kb.C1))
				})
			})

			endHit := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, endHit, vTotHits)
			endMiss := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, endMiss, vMissCnt)
			kb.StoreSharedU32(smemHasMiss, ptrSHasMiss, t, kb.Select(kb.TU32, kb.UGt(endMiss, startMiss), kb.C1, kb.C0))
			sg := kb.LoadSharedF32(smemShSc, ptrSShSc, t)
			rg32 := kb.Shl(t, kb.C2)
			kb.StoreU32(rangeU32, rg32, startHit)
			kb.StoreU32(rangeU32, kb.IAdd(rg32, kb.C1), endHit)
			kb.StoreF32(rangeF32, kb.IAdd(rg32, kb.C2), sg)
			kb.StoreU32(rangeU32, kb.IAdd(rg32, kb.C3), kb.C0)
		})

		totHits := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, totHits, vTotHits)
		numUniq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, numUniq, vNumUniq)
		missCnt := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, missCnt, vMissCnt)

		kb.StoreU32(hdrU32, kb.C0, totHits)
		kb.StoreU32(hdrU32, kb.C1, numUniq)
		kb.StoreU32(hdrU32, kb.C2, dynT)
		kb.StoreU32(hdrU32, kb.C3, missCnt)

		// Write VkDispatchIndirectCommand structs directly into MegaMoEHeader[4..9] (ZERO empty WGs!)
		c160 := kb.M.ConstantU32(kb.TU32, 160)
		c9 := kb.M.ConstantU32(kb.TU32, 9)
		gyGU := numUniq
		if isSingle {
			gyGU = totHits
		}
		kb.StoreU32(hdrU32, kb.C4, c160)
		kb.StoreU32(hdrU32, kb.C5, gyGU)
		kb.StoreU32(hdrU32, kb.C6, kb.C1)
		kb.StoreU32(hdrU32, kb.C7, c160)
		kb.StoreU32(hdrU32, kb.C8, numUniq)
		kb.StoreU32(hdrU32, c9, kb.C1)

		atomicPutWait(kb.C1, missCnt)
		atomicPutWait(kb.C2, totHits)
		atomicPutWait(kb.C3, numUniq)
		// Compute nextSeq = ReadySeq + 1 so Step 2.5 stamps every MegaMissEntry.Pad with exact generation seq!
		pSeq0 := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pSeq0, outU32, kb.C0, kb.C0)
		curSeq := kb.M.NewID()
		kb.M.Op(OpAtomicOr, kb.TU32, curSeq, pSeq0, cScopeDev, cSemAcqRel, kb.C0)
		kb.StoreSharedU32(smemNextSeq, ptrSNextSeq, kb.C0, kb.IAdd(curSeq, kb.C1))
	})

	kb.WorkgroupBarrier()

	// Step 2.5: ALL T*10 threads IN PARALLEL scatter HitPlan/UniqPlan, HitReduce, and RouteOut.Misses!
	nextSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
	kb.ForU32(lid, totalSlots, cLocalX, func(i uint32) {
		isHit := kb.INe(kb.LoadSharedU32(smemIsHit, ptrSIsHit, i), kb.C0)
		wt := kb.LoadSharedF32(smemTopWt, ptrSTopWt, i)
		t := kb.LoadSharedU32(smemTokIdx, ptrSTokIdx, i)
		slot := kb.LoadSharedU32(smemHitIdx, ptrSHitIdx, i)

		kb.IfElse(isHit, func() {
			if isSingle {
				bdaG := kb.LoadSharedU64(smemBDAG, ptrSBDAG, i)
				bdaU := kb.LoadSharedU64(smemBDAU, ptrSBDAU, i)
				bdaD := kb.LoadSharedU64(smemBDAD, ptrSBDAD, i)
				p64 := kb.Shl(slot, kb.C2)
				p32 := kb.Shl(slot, kb.C3)
				kb.StoreU64(planU64, p64, bdaG)
				kb.StoreU64(planU64, kb.IAdd(p64, kb.C1), bdaU)
				kb.StoreU64(planU64, kb.IAdd(p64, kb.C2), bdaD)
				kb.StoreF32(planF32, kb.IAdd(p32, kb.C6), wt)
				kb.StoreU32(planU32, kb.IAdd(p32, kb.C7), t)
			} else {
				// HitReduceEntry[slot] = {HidSlot: slot, Weight: wt}
				r32 := kb.Shl(slot, kb.C1)
				kb.StoreU32(redU32, r32, slot)
				kb.StoreF32(redF32, kb.IAdd(r32, kb.C1), wt)

				u := kb.LoadSharedU32(smemUniqIdx, ptrSUniqIdx, i)
				c := kb.LoadSharedU32(smemSubIdx, ptrSSubIdx, i)
				u32 := kb.Shl(u, kb.C4)
				kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(kb.C8, c)), t)
				kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(c12, c)), slot)

				kb.If(kb.IEq(c, kb.C0), func() {
					bdaG := kb.LoadSharedU64(smemBDAG, ptrSBDAG, i)
					bdaU := kb.LoadSharedU64(smemBDAU, ptrSBDAU, i)
					bdaD := kb.LoadSharedU64(smemBDAD, ptrSBDAD, i)
					cnt := kb.LoadSharedU32(smemUCnt, ptrSUCnt, u)
					u64 := kb.Shl(u, kb.C3)
					kb.StoreU64(planU64, u64, bdaG)
					kb.StoreU64(planU64, kb.IAdd(u64, kb.C1), bdaU)
					kb.StoreU64(planU64, kb.IAdd(u64, kb.C2), bdaD)
					kb.StoreU32(planU32, kb.IAdd(u32, kb.C6), cnt)
					// Pad unused lanes [cnt..3] cleanly (disjoint from active lanes [1..cnt-1] -> zero data race!)
					kb.ForU32(cnt, kb.C4, kb.C1, func(j uint32) {
						kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(kb.C8, j)), t)
						kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(c12, j)), slot)
					})
				})
			}
		}, func() {
			eid := kb.LoadSharedU32(smemTopID, ptrSTopID, i)
			mBase := kb.IAdd(c84, kb.Shl(slot, kb.C2))
			// Non-posted returning atomic exchange on Misses fields -> RDNA4 waits for x86 PCIe completion
			// on every miss entry before WorkgroupBarrier -> ringDoorbell (0/5000 stale doorbell reads!).
			wtBits := kb.M.NewID()
			kb.M.Op(OpBitcast, kb.TU32, wtBits, wt)
			atomicPutWait(mBase, eid)
			atomicPutWait(kb.IAdd(mBase, kb.C1), t)
			atomicPutWait(kb.IAdd(mBase, kb.C2), wtBits)
			// Stamp Pad = nextSeq LAST so CPU can spin on atomic.LoadUint32(&ro.Misses[i].Pad) == wantSeq,
			// mathematically eliminating multi-slice GL2->PCIe reordering between ReadySeq (line 0) and Misses[i]!
			atomicPutWait(kb.IAdd(mBase, kb.C3), nextSeq)
		})
	})

	// Step 2.6 (ROUTE_V4=2, Spec §6.2 #4): Copy X[t] -> XHost[t] ONLY if both XAddr!=0 && XHostAddr!=0!
	// When XAddr==0 && XHostAddr!=0, Decode_HCUpMixHost already wrote XHost with StoreF32MakeAvail(ScopeDevice),
	// and Step 3 below still runs the all-wave non-posted PCIe fence atomics on XHostAddr before Doorbell!
	xAddr := kb.LoadPC(10, kb.TU64)
	xHostAddr := kb.LoadPC(11, kb.TU64)
	kb.If(kb.LogAnd(kb.INeU64(xAddr, cZero64), kb.INeU64(xHostAddr, cZero64)), func() {
		xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
		xhV4 := kb.U64ToBuf(kb.PtrBufVec4F32, xHostAddr)
		c640 := kb.M.ConstantU32(kb.TU32, 640) // D/4 = 2560/4
		kb.ForU32(kb.C0, dynT, kb.C1, func(t uint32) {
			kb.If(kb.INe(kb.LoadSharedU32(smemHasMiss, ptrSHasMiss, t), kb.C0), func() {
				rowBase := kb.IMul(t, c640)
				kb.ForU32(lid, c640, cLocalX, func(v uint32) {
					idx := kb.IAdd(rowBase, v)
					kb.StoreVec4F32MakeAvail(xhV4, idx, kb.LoadVec4F32(xV4, idx), cScopeDev)
				})
			})
		})
	})

	// Step 3: Non-posted PCIe fence + Doorbell (ReadySeq++).
	// All RouteOut writes (ChosenEID, header counts, Misses) already accumulated their returning PCIe atomic
	// completions into vTotHits; reduce vTotHits across all waves before ringDoorbell so the GPU hardware
	// strictly waits for every PCIe completion packet before incrementing ReadySeq!
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c10u := kb.M.ConstantU32(kb.TU32, 10)
	winSeqAddr := kb.LoadPC(12, kb.TU64)

	ringDoorbell := func() {
		missCnt := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, missCnt, vMissCnt)
		pSeq := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pSeq, outU32, kb.C0, kb.C0)
		kb.IfElse(kb.INeU64(winSeqAddr, cZero64), func() {
			wSeq := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, winSeqAddr), kb.C0)
			packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.BitAnd(missCnt, kb.M.ConstantU32(kb.TU32, 0xFF)))
			prev := kb.M.NewID()
			kb.M.Op(OpAtomicExchange, kb.TU32, prev, pSeq, cScopeDev, cSemAcqRel, packed)
		}, func() {
			dummy := kb.M.NewID()
			kb.M.Op(OpAtomicIAdd, kb.TU32, dummy, pSeq, cScopeDev, cSemAcqRel, kb.C1)
		})
	}

	missCntF := kb.LoadU32(hdrU32, kb.C3)
	hasMissF := kb.INe(missCntF, kb.C0)
	// Runtime-dynamic zero that Mesa NIR cannot fold into a plain global_load_b32 (which hits GL2 instead of
	// issuing a real non-posted PCIe global_atomic_or_b32 round-trip to drain posted SysRAM writes!).
	zeroDyn := kb.Select(kb.TU32, kb.UGt(missCntF, kb.M.ConstantU32(kb.TU32, 1000000)), kb.C1, kb.C0)
	fastNoMiss := kb.LogAnd(kb.IEq(missCntF, kb.C0), kb.ULt(numPairs, kb.M.ConstantU32(kb.TU32, 33)))
	kb.IfElse(fastNoMiss, func() {
		kb.If(kb.IEq(subID, kb.C0), func() {
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
			fVal := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, fVal, vTotHits)
			fSub := kb.SubgroupUMin(fVal)
			kb.SubgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(hdrU32, c10u, fSub)
				ringDoorbell()
			})
		})
	}, func() {
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
		kb.WorkgroupBarrier()

		// Also fence XHost EA channels when misses are present (XHost was written by Decode_HCUpMixHost).
		kb.If(kb.ULt(lane, kb.C4), func() {
			kb.If(kb.LogAnd(hasMissF, kb.INeU64(xHostAddr, cZero64)), func() {
				xhU32 := kb.U64ToBuf(kb.PtrBufU32, xHostAddr)
				chanIdx := kb.IAdd(kb.Shl(subID, kb.C2), lane)
				pXF := kb.M.NewID()
				kb.M.Op(OpAccessChain, kb.PtrU32, pXF, xhU32, kb.C0, kb.IMul(chanIdx, c64))
				xDummy := kb.M.NewID()
				kb.M.Op(OpAtomicOr, kb.TU32, xDummy, pXF, cScopeDev, cSemAcqRel, zeroDyn)
				prevF := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, prevF, vTotHits)
				kb.M.Op(OpStore, vTotHits, kb.BitOr(prevF, xDummy))
			})
		})
		fVal := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, fVal, vTotHits)
		fSub := kb.SubgroupUMin(fVal)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedU32(smemTopID, ptrSTopID, subID, fSub)
		})
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			agg := kb.LoadSharedU32(smemTopID, ptrSTopID, kb.C0)
			for w := uint32(1); w < numWaves; w++ {
				agg = kb.BitOr(agg, kb.LoadSharedU32(smemTopID, ptrSTopID, kb.M.ConstantU32(kb.TU32, w)))
			}
			kb.StoreU32(hdrU32, c10u, agg)
		})
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			ringDoorbell()
		})
	})

	return kb.EndMain()
}
