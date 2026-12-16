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

// MegaMoEHeader is a 64-byte pure DEVICE_LOCAL header + VkDispatchIndirectCommand structs written by
// GPURouterPlanShader and consumed directly by vkCmdDispatchIndirect (ZERO wasted empty WGs!).
type MegaMoEHeader struct {
	TotalHits    uint32    // 0
	NumUnique    uint32    // 4
	BatchT       uint32    // 8
	MissCount    uint32    // 12
	IndirectGU   [3]uint32 // 16: {guGX, numUniqOrHits, 1} for UniqGateUpV2 / BatchGateUpV2
	IndirectDn   [3]uint32 // 28: {dnGX, numUniq, 1} for UniqDownV2
	NextSeq      uint32    // 40: expected cpuDoneSeq value for WaitCPUMissShader
	FenceSink    uint32    // 44: PCIe fence reduction sink
	IndirectWait [3]uint32 // 48: {missCnt==0 ? 0 : 1, 1, 1} for conditional WaitCPUMissShader!
	Pad          uint32    // 60
}

const (
	GPURouterFlagLastLayer  uint32 = 0x100 // layer == BlockCount-1 (emit sparse DONE=48 when missCnt==0)
	GPURouterFlagSparse     uint32 = 0x200 // sparse notify: skip PCIe fences & doorbell on 0-miss layers, notify winSeqBuf[16] on miss/last
	GPURouterFlagIndirect   uint32 = 0x400 // indirect wait (Plan A): keep ReadySeq++ doorbell, write winSeq to hdr[10] for WaitCPUMiss
	GPURouterFlagFastPacked uint32 = 0x800 // fast packed doorbell: 0-miss skips ALL PCIe fences & pre-reads; single AtomicExchange((winSeq<<8)|missCnt)
)

// GPURouterPushConst is the 96-byte push constant for GPURouterPlanShader.
type GPURouterPushConst struct {
	RouterAddr    uint64 // [T, 512] F32 router logits
	ShGateDotAddr uint64 // [T] F32 shared gate dot products
	ExpTableAddr  uint64 // [512] ExpertTableEntry for THIS layer (base + layer*512*32)
	HitPlanAddr   uint64 // T==1: BatchHitPlanEntry[10]; T>=2: UniqueExpertPlanEntry[T*10]
	HitReduceAddr uint64 // T>=2: HitReduceEntry[T*10]
	HitRangeAddr  uint64 // BatchTokenRange[T]
	MoEHeaderAddr uint64 // MegaMoEHeader (64 B in VRAM)
	RouteOutAddr  uint64 // MegaRouteOut in HOST_COHERENT SysRAM (doorbell!)
	BatchT        uint32 // 1..16
	Flags         uint32 // 0=legacy ReadySeq++; bit9=sparse(bits0..7=layerIdx, bit8=isLast); bit10=indirect(Plan A)
	XAddr         uint64 // [T, 2560] F32 in VRAM (ROUTE_V4=2 miss-only host copy source)
	XHostAddr     uint64 // [T, 2560] F32 in HOST_COHERENT SysRAM (0 = skip copy)
	WinSeqAddr    uint64 // optional BDA to 128B HOST_CACHED winSeqBuf: u32[0]=winSeq, u32[16]=sparseNotify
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

	// LDS buffers (<= 4 KB for fixed T=1..6 via register-resident Step 1 + parallel Step 2!)
	fastFixedT := batchT >= 1 && batchT <= 6
	var smemLog, ptrSLog uint32
	if !fastFixedT {
		smemLog, ptrSLog = kb.DeclareWorkgroupF32(logWaves * 512)
	}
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
	var smemHitPref, ptrSHitPref uint32
	var smemMissPref, ptrSMissPref uint32
	var smemWaveTot, ptrSWaveTot uint32 // [0..1]=H, [2..3]=M, [4..5]=U
	if !isSingle {
		if !fastFixedT {
			smemSlot, ptrSSlot = kb.DeclareWorkgroupU32(512)
		} else {
			smemHitPref, ptrSHitPref = kb.DeclareWorkgroupU32(maxSlots + 1)
			smemMissPref, ptrSMissPref = kb.DeclareWorkgroupU32(maxSlots + 1)
			smemWaveTot, ptrSWaveTot = kb.DeclareWorkgroupU32(8)
		}
		smemUCnt, ptrSUCnt = kb.DeclareWorkgroupU32(maxSlots)
		smemUniqIdx, ptrSUniqIdx = kb.DeclareWorkgroupU32(maxSlots)
		smemSubIdx, ptrSSubIdx = kb.DeclareWorkgroupU32(maxSlots)
	}

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vTotHits := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vTotHits, StorageFunction)
	vNumUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNumUniq, StorageFunction)
	vMissCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vMissCnt, StorageFunction)
	var vLog [16]uint32
	if fastFixedT {
		for e := 0; e < 16; e++ {
			vLog[e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vLog[e], StorageFunction)
		}
	}
	var vLeader, vSub, vUCntLocal, vIsNew, vHEx, vMEx, vUEx, vMyHit, vMyMiss, vPrevCnt, vUCntTmp uint32
	if !isSingle && fastFixedT {
		vLeader = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vLeader, StorageFunction)
		vSub = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vSub, StorageFunction)
		vUCntLocal = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vUCntLocal, StorageFunction)
		vIsNew = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vIsNew, StorageFunction)
		vHEx = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vHEx, StorageFunction)
		vMEx = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vMEx, StorageFunction)
		vUEx = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vUEx, StorageFunction)
		vMyHit = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vMyHit, StorageFunction)
		vMyMiss = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vMyMiss, StorageFunction)
		vPrevCnt = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vPrevCnt, StorageFunction)
		vUCntTmp = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnU32, vUCntTmp, StorageFunction)
	}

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

	// Initialize smemSlot[0..511] = 0xFFFFFFFF in parallel (dynamic path only)
	if !isSingle && !fastFixedT {
		kb.ForU32(lid, c512, cLocalX, func(i uint32) {
			kb.StoreSharedU32(smemSlot, ptrSSlot, i, cNone)
		})
	}

	// Step 1: Top-10 selection + parallel 10-lane softmax per token.
	routerV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	if fastFixedT {
		// Register-resident Step 1 (ZERO smemLog LDS, ZERO SubgroupBarriers in 10-round loop -> ~1.2 us!)
		kb.If(kb.ULt(subID, dynT), func() {
			t := subID
			rOffV4 := kb.IMul(t, c128)
			var logIdx [16]uint32
			for g := uint32(0); g < 4; g++ {
				iv4 := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, g*32))
				v4 := kb.LoadVec4F32(routerV4Buf, kb.IAdd(rOffV4, iv4))
				baseIdx := kb.Shl(iv4, kb.C2)
				for c := uint32(0); c < 4; c++ {
					e := g*4 + c
					kb.M.Op(OpStore, vLog[e], kb.Extract(kb.TF32, v4, c))
					logIdx[e] = kb.IAdd(baseIdx, kb.M.ConstantU32(kb.TU32, c))
				}
			}

			tBase10 := kb.IMul(t, c10)
			kb.ForU32DontUnroll(kb.C0, c10, kb.C1, func(k uint32) {
				bestV := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, bestV, vLog[0])
				bestID := logIdx[0]
				for e := 1; e < 16; e++ {
					v := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, v, vLog[e])
					better := kb.FGt(v, bestV)
					bestV = kb.Select(kb.TF32, better, v, bestV)
					bestID = kb.Select(kb.TU32, better, logIdx[e], bestID)
				}
				maxV := kb.SubgroupFMax(bestV)
				candID := kb.Select(kb.TU32, kb.FEq(bestV, maxV), bestID, c512)
				winID := kb.SubgroupUMin(candID)
				kb.If(kb.IEq(lane, kb.C0), func() {
					outIdx := kb.IAdd(tBase10, k)
					kb.StoreSharedU32(smemTopID, ptrSTopID, outIdx, winID)
					kb.StoreSharedF32(smemTopVal, ptrSTopVal, outIdx, maxV)
					kb.StoreSharedU32(smemTokIdx, ptrSTokIdx, outIdx, t)
				})
				for e := 0; e < 16; e++ {
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, vLog[e])
					kb.M.Op(OpStore, vLog[e], kb.Select(kb.TF32, kb.IEq(logIdx[e], winID), cNegInf, cur))
				}
			})
			kb.SubgroupBarrier()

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
	} else {
		waveLogOff := kb.IMul(subID, c512)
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
	}

	kb.WorkgroupBarrier()

	kb.M.Op(OpStore, vTotHits, kb.C0)
	// Step 1.5: ALL T*10 threads IN PARALLEL look up ExpertTable[eid], while packed uint16 pairs write RouteOut.ChosenEID
	// via posted StoreU32MakeAvail (drained by 1 non-posted PCIe fence per 64B cache line in Step 3 -> eliminates 25+ colliding atomics!),
	// and lid==0 pre-reads ReadySeq in parallel with the 50 ExpTable VRAM loads (hides PCIe RTT completely!).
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
	pcFlags := kb.LoadPC(9, kb.TU32)
	winSeqAddr := kb.LoadPC(12, kb.TU64)
	cFlagSparse := kb.M.ConstantU32(kb.TU32, GPURouterFlagSparse)
	cFlagIndirect := kb.M.ConstantU32(kb.TU32, GPURouterFlagIndirect)
	cFlagFastPacked := kb.M.ConstantU32(kb.TU32, GPURouterFlagFastPacked)
	cFlagLast := kb.M.ConstantU32(kb.TU32, GPURouterFlagLastLayer)
	c0xFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	isSparse := kb.INe(kb.BitAnd(pcFlags, cFlagSparse), kb.C0)
	isIndirect := kb.INe(kb.BitAnd(pcFlags, cFlagIndirect), kb.C0)
	isFastPacked := kb.INe(kb.BitAnd(pcFlags, cFlagFastPacked), kb.C0)
	isLastLayer := kb.INe(kb.BitAnd(pcFlags, cFlagLast), kb.C0)
	layerTag := kb.BitAnd(pcFlags, c0xFF)
	useWinSeqDirect := kb.LogAnd(kb.LogOr(isSparse, isFastPacked), kb.INeU64(winSeqAddr, cZero64))

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.IfElse(useWinSeqDirect, func() {
			// FastPacked / Sparse mode: read live winSeq with Device-scope MakePointerVisible (0 PCIe atomics!).
			wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
			kb.StoreSharedU32(smemNextSeq, ptrSNextSeq, kb.C0, kb.LoadU32MakeVis(wsBuf, kb.C0, cScopeDev))
		}, func() {
			pSeq0 := kb.M.NewID()
			kb.M.Op(OpAccessChain, kb.PtrU32, pSeq0, outU32, kb.C0, kb.C0)
			curSeq := kb.M.NewID()
			kb.M.Op(OpAtomicOr, kb.TU32, curSeq, pSeq0, cScopeDev, cSemAcqRel, kb.C0)
			kb.StoreSharedU32(smemNextSeq, ptrSNextSeq, kb.C0, kb.IAdd(curSeq, kb.C1))
		})
	})
	kb.ForU32(lid, numPairs, cLocalX, func(pi uint32) {
		i0 := kb.Shl(pi, kb.C1)
		e0 := kb.LoadSharedU32(smemTopID, ptrSTopID, i0)
		e1 := kb.LoadSharedU32(smemTopID, ptrSTopID, kb.IAdd(i0, kb.C1))
		kb.StoreU32MakeAvail(outU32, kb.IAdd(kb.C4, pi), kb.BitOr(e0, kb.Shl(e1, kb.C16)), cScopeDev)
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

	// Step 2: Deduplication & slot assignment.
	if !isSingle && fastFixedT {
		// 100% Parallel 2-wave prefix-sum + dedup across all T*10 <= 60 slots (eliminates 50-iter serial Thread-0 loop -> ~0.6 us!)
		kb.M.Op(OpStore, vLeader, kb.C0)
		kb.M.Op(OpStore, vSub, kb.C0)
		kb.M.Op(OpStore, vUCntLocal, kb.C1)
		kb.M.Op(OpStore, vIsNew, kb.C0)
		kb.M.Op(OpStore, vMyHit, kb.C0)
		kb.M.Op(OpStore, vMyMiss, kb.C0)

		kb.If(kb.ULt(subID, kb.C2), func() {
			inSlots := kb.ULt(lid, totalSlots)
			safeI := kb.Select(kb.TU32, inSlots, lid, kb.C0)
			hFlag := kb.Select(kb.TU32, inSlots, kb.LoadSharedU32(smemIsHit, ptrSIsHit, safeI), kb.C0)
			mFlag := kb.Select(kb.TU32, inSlots, kb.ISub(kb.C1, hFlag), kb.C0)
			kb.M.Op(OpStore, vMyHit, hFlag)
			kb.M.Op(OpStore, vMyMiss, mFlag)

			hEx := kb.SubgroupExclusiveAddU32(hFlag)
			hTot := kb.SubgroupUAdd(hFlag)
			mEx := kb.SubgroupExclusiveAddU32(mFlag)
			mTot := kb.SubgroupUAdd(mFlag)
			kb.M.Op(OpStore, vHEx, hEx)
			kb.M.Op(OpStore, vMEx, mEx)

			// Parallel per-slot match scan over [0..lid-1] and [lid+1..totalSlots-1]
			isHitBool := kb.INe(hFlag, kb.C0)
			kb.If(isHitBool, func() {
				myEid := kb.LoadSharedU32(smemTopID, ptrSTopID, safeI)
				kb.M.Op(OpStore, vPrevCnt, kb.C0)
				kb.M.Op(OpStore, vLeader, safeI)

				kb.ForU32DontUnroll(kb.C0, safeI, kb.C1, func(j uint32) {
					jHit := kb.INe(kb.LoadSharedU32(smemIsHit, ptrSIsHit, j), kb.C0)
					jEq := kb.IEq(kb.LoadSharedU32(smemTopID, ptrSTopID, j), myEid)
					kb.If(kb.LogAnd(jHit, jEq), func() {
						pc := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, pc, vPrevCnt)
						kb.If(kb.IEq(kb.BitAnd(pc, kb.C3), kb.C0), func() {
							kb.M.Op(OpStore, vLeader, j)
						})
						kb.M.Op(OpStore, vPrevCnt, kb.IAdd(pc, kb.C1))
					})
				})

				pcF := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, pcF, vPrevCnt)
				mySub := kb.BitAnd(pcF, kb.C3)
				kb.M.Op(OpStore, vSub, mySub)
				kb.If(kb.IEq(mySub, kb.C0), func() {
					kb.M.Op(OpStore, vIsNew, kb.C1)
					kb.M.Op(OpStore, vUCntTmp, kb.C1)
					kb.ForU32DontUnroll(kb.IAdd(safeI, kb.C1), totalSlots, kb.C1, func(k uint32) {
						kHit := kb.INe(kb.LoadSharedU32(smemIsHit, ptrSIsHit, k), kb.C0)
						kEq := kb.IEq(kb.LoadSharedU32(smemTopID, ptrSTopID, k), myEid)
						curC := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, curC, vUCntTmp)
						inc := kb.LogAnd(kb.LogAnd(kHit, kEq), kb.ULt(curC, kb.C4))
						kb.M.Op(OpStore, vUCntTmp, kb.Select(kb.TU32, inc, kb.IAdd(curC, kb.C1), curC))
					})
					finC := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, finC, vUCntTmp)
					kb.M.Op(OpStore, vUCntLocal, finC)
				})
			})

			isNewU := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, isNewU, vIsNew)
			uEx := kb.SubgroupExclusiveAddU32(isNewU)
			uTot := kb.SubgroupUAdd(isNewU)
			kb.M.Op(OpStore, vUEx, uEx)

			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedU32(smemWaveTot, ptrSWaveTot, subID, hTot)
				kb.StoreSharedU32(smemWaveTot, ptrSWaveTot, kb.IAdd(kb.C2, subID), mTot)
				kb.StoreSharedU32(smemWaveTot, ptrSWaveTot, kb.IAdd(kb.C4, subID), uTot)
			})
		})
		kb.WorkgroupBarrier()

		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreSharedU32(smemHitPref, ptrSHitPref, kb.C0, kb.C0)
			kb.StoreSharedU32(smemMissPref, ptrSMissPref, kb.C0, kb.C0)
		})
		kb.If(kb.ULt(lid, totalSlots), func() {
			isW1 := kb.IEq(subID, kb.C1)
			hOff := kb.Select(kb.TU32, isW1, kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C0), kb.C0)
			mOff := kb.Select(kb.TU32, isW1, kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C2), kb.C0)
			uOff := kb.Select(kb.TU32, isW1, kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C4), kb.C0)
			hEx := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, hEx, vHEx)
			mEx := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, mEx, vMEx)
			uEx := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, uEx, vUEx)
			hFlag := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, hFlag, vMyHit)
			mFlag := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, mFlag, vMyMiss)
			isNewU := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, isNewU, vIsNew)

			myH := kb.IAdd(hOff, hEx)
			myM := kb.IAdd(mOff, mEx)
			myU := kb.IAdd(uOff, uEx)
			kb.StoreSharedU32(smemHitIdx, ptrSHitIdx, lid, kb.Select(kb.TU32, kb.INe(hFlag, kb.C0), myH, myM))
			kb.StoreSharedU32(smemHitPref, ptrSHitPref, kb.IAdd(lid, kb.C1), kb.IAdd(myH, hFlag))
			kb.StoreSharedU32(smemMissPref, ptrSMissPref, kb.IAdd(lid, kb.C1), kb.IAdd(myM, mFlag))
			kb.If(kb.INe(isNewU, kb.C0), func() {
				uc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, uc, vUCntLocal)
				kb.StoreSharedU32(smemUniqIdx, ptrSUniqIdx, lid, myU)
				kb.StoreSharedU32(smemUCnt, ptrSUCnt, myU, uc)
				kb.StoreSharedU32(smemSubIdx, ptrSSubIdx, lid, kb.C0)
			})
		})
		kb.WorkgroupBarrier()

		kb.If(kb.ULt(lid, totalSlots), func() {
			hFlag := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, hFlag, vMyHit)
			mySub := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, mySub, vSub)
			kb.If(kb.LogAnd(kb.INe(hFlag, kb.C0), kb.INe(mySub, kb.C0)), func() {
				lj := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, lj, vLeader)
				kb.StoreSharedU32(smemUniqIdx, ptrSUniqIdx, lid, kb.LoadSharedU32(smemUniqIdx, ptrSUniqIdx, lj))
				kb.StoreSharedU32(smemSubIdx, ptrSSubIdx, lid, mySub)
			})
		})
		kb.If(kb.ULt(lid, dynT), func() {
			t0 := kb.IMul(lid, c10)
			t1 := kb.IAdd(t0, c10)
			startHit := kb.LoadSharedU32(smemHitPref, ptrSHitPref, t0)
			endHit := kb.LoadSharedU32(smemHitPref, ptrSHitPref, t1)
			startMiss := kb.LoadSharedU32(smemMissPref, ptrSMissPref, t0)
			endMiss := kb.LoadSharedU32(smemMissPref, ptrSMissPref, t1)
			kb.StoreSharedU32(smemHasMiss, ptrSHasMiss, lid, kb.Select(kb.TU32, kb.UGt(endMiss, startMiss), kb.C1, kb.C0))
			sg := kb.LoadSharedF32(smemShSc, ptrSShSc, lid)
			rg32 := kb.Shl(lid, kb.C2)
			kb.StoreU32(rangeU32, rg32, startHit)
			kb.StoreU32(rangeU32, kb.IAdd(rg32, kb.C1), endHit)
			kb.StoreF32(rangeF32, kb.IAdd(rg32, kb.C2), sg)
			kb.StoreU32(rangeU32, kb.IAdd(rg32, kb.C3), kb.C0)
		})
		kb.If(kb.IEq(lid, kb.C0), func() {
			totHits := kb.IAdd(kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C0), kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C1))
			missCnt := kb.IAdd(kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C2), kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C3))
			numUniq := kb.IAdd(kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C4), kb.LoadSharedU32(smemWaveTot, ptrSWaveTot, kb.C5))
			kb.M.Op(OpStore, vTotHits, totHits)
			kb.M.Op(OpStore, vMissCnt, missCnt)
			kb.M.Op(OpStore, vNumUniq, numUniq)

			kb.StoreU32(hdrU32, kb.C0, totHits)
			kb.StoreU32(hdrU32, kb.C1, numUniq)
			kb.StoreU32(hdrU32, kb.C2, dynT)
			kb.StoreU32(hdrU32, kb.C3, missCnt)

			c160 := kb.M.ConstantU32(kb.TU32, 160)
			c9 := kb.M.ConstantU32(kb.TU32, 9)
			kb.StoreU32(hdrU32, kb.C4, c160)
			kb.StoreU32(hdrU32, kb.C5, numUniq)
			kb.StoreU32(hdrU32, kb.C6, kb.C1)
			kb.StoreU32(hdrU32, kb.C7, c160)
			kb.StoreU32(hdrU32, kb.C8, numUniq)
			kb.StoreU32(hdrU32, c9, kb.C1)

			kb.StoreU32MakeAvail(outU32, kb.C1, missCnt, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.C2, totHits, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.C3, numUniq, cScopeDev)
		})
	} else {
		// Step 2 (T==1 or dynamic T>6): Thread 0 runs LDS-only deduplication & slot assignment.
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

			kb.StoreU32MakeAvail(outU32, kb.C1, missCnt, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.C2, totHits, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.C3, numUniq, cScopeDev)
		})
	}

	kb.WorkgroupBarrier()

	// Step 2.5: ALL T*10 threads IN PARALLEL scatter HitPlan/UniqPlan, HitReduce, and RouteOut.Misses!
	// Also populate MegaMoEHeader.NextSeq (u32[10]) and IndirectWait (u32[12..14]) for conditional WaitCPUMissShader!
	nextSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
	kb.If(kb.IEq(lid, kb.C0), func() {
		missCntC := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, missCntC, vMissCnt)
		hdrSeq := nextSeq
		kb.If(kb.LogAnd(isIndirect, kb.INeU64(winSeqAddr, cZero64)), func() {
			wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
			kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 10), kb.LoadU32MakeVis(wsBuf, kb.C0, cScopeDev))
		})
		kb.If(kb.LogNot(kb.LogAnd(isIndirect, kb.INeU64(winSeqAddr, cZero64))), func() {
			kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 10), hdrSeq)
		})
		gxWait := kb.Select(kb.TU32, kb.IEq(missCntC, kb.C0), kb.C0, kb.C1)
		kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 12), gxWait)
		kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 13), kb.C1)
		kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 14), kb.C1)
	})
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
			// All 4 words of MegaMissEntry are 16B-aligned in a single 64B cache line:
			// posted StoreU32MakeAvail for words 0..2 + Device Release barrier + 1 returning atomic on Pad=nextSeq!
			wtBits := kb.M.NewID()
			kb.M.Op(OpBitcast, kb.TU32, wtBits, wt)
			kb.StoreU32MakeAvail(outU32, mBase, eid, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.IAdd(mBase, kb.C1), t, cScopeDev)
			kb.StoreU32MakeAvail(outU32, kb.IAdd(mBase, kb.C2), wtBits, cScopeDev)
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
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
	c11u := kb.M.ConstantU32(kb.TU32, 11) // Sink slot in 64B moeHdrBuf (u32[10] holds nextSeq for WaitCPUMiss!)

	ringDoorbell := func() {
		missCnt := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, missCnt, vMissCnt)
		kb.IfElse(kb.LogAnd(isSparse, kb.INeU64(winSeqAddr, cZero64)), func() {
			// Sparse notify: write missCnt to winSeqBuf[17] + (winSeq << 8) | layerIdx to winSeqBuf[16] (same 64B cache line!).
			wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
			wSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
			kb.StoreU32MakeAvail(wsBuf, kb.M.ConstantU32(kb.TU32, 17), missCnt, cScopeDev)
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
			pNotify := kb.M.NewID()
			kb.M.Op(OpAccessChain, kb.PtrU32, pNotify, wsBuf, kb.C0, kb.C16)
			packed := kb.BitOr(kb.Shl(wSeq, kb.C8), layerTag)
			prev := kb.M.NewID()
			kb.M.Op(OpAtomicExchange, kb.TU32, prev, pNotify, cScopeDev, cSemAcqRel, packed)
		}, func() {
			kb.IfElse(kb.LogAnd(isFastPacked, kb.INeU64(winSeqAddr, cZero64)), func() {
				wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
				wSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
				fastIdx := kb.Shl(kb.IAdd(layerTag, kb.C2), kb.C4)
				pFast := kb.M.NewID()
				kb.M.Op(OpAccessChain, kb.PtrU32, pFast, wsBuf, kb.C0, fastIdx)
				packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.BitAnd(missCnt, c0xFF))
				prev := kb.M.NewID()
				kb.M.Op(OpAtomicExchange, kb.TU32, prev, pFast, cScopeDev, cSemAcqRel, packed)
			}, func() {
				pSeq := kb.M.NewID()
				kb.M.Op(OpAccessChain, kb.PtrU32, pSeq, outU32, kb.C0, kb.C0)
				dummy := kb.M.NewID()
				kb.M.Op(OpAtomicIAdd, kb.TU32, dummy, pSeq, cScopeDev, cSemAcqRel, kb.C1)
			})
		})
	}

	missCntF := kb.LoadU32(hdrU32, kb.C3)
	hasMissF := kb.INe(missCntF, kb.C0)
	// Runtime-dynamic zero that Mesa NIR cannot fold into a plain global_load_b32 (which hits GL2 instead of
	// issuing a real non-posted PCIe global_atomic_or_b32 round-trip to drain posted SysRAM writes!).
	zeroDyn := kb.Select(kb.TU32, kb.UGt(missCntF, kb.M.ConstantU32(kb.TU32, 1000000)), kb.C1, kb.C0)
	// Fence every touched 64B cache line of RouteOut[1..4+numPairs-1] (at most 6 cache lines even at T=16, 2 at T=5!)
	fenceRouteOutLines := func() {
		endWords := kb.IAdd(kb.C4, numPairs)
		nLines := kb.Shr(kb.IAdd(endWords, kb.M.ConstantU32(kb.TU32, 15)), kb.C4)
		kb.If(kb.ULt(lid, nLines), func() {
			fIdx := kb.Select(kb.TU32, kb.IEq(lid, kb.C0), kb.C1, kb.Shl(lid, kb.C4))
			pRF := kb.M.NewID()
			kb.M.Op(OpAccessChain, kb.PtrU32, pRF, outU32, kb.C0, fIdx)
			rDummy := kb.M.NewID()
			kb.M.Op(OpAtomicOr, kb.TU32, rDummy, pRF, cScopeDev, cSemAcqRel, zeroDyn)
			prevR := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, prevR, vTotHits)
			kb.M.Op(OpStore, vTotHits, kb.BitOr(prevR, rDummy))
		})
	}
	sparseOrFastNoMiss := kb.LogAnd(useWinSeqDirect, kb.IEq(missCntF, kb.C0))
	kb.IfElse(sparseOrFastNoMiss, func() {
		// FastPacked 0-miss: ZERO PCIe fences on ChosenEID/header (deferred to WaitTimeline), ONE AtomicExchange((winSeq<<8)|0)!
		// Sparse 0-miss: ZERO PCIe fences & ZERO doorbell on l=1..46; single DONE (tag=48) notify on last layer!
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.IfElse(isFastPacked, func() {
				wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
				wSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
				fastIdx := kb.Shl(kb.IAdd(layerTag, kb.C2), kb.C4)
				pFast := kb.M.NewID()
				kb.M.Op(OpAccessChain, kb.PtrU32, pFast, wsBuf, kb.C0, fastIdx)
				prev := kb.M.NewID()
				kb.M.Op(OpAtomicExchange, kb.TU32, prev, pFast, cScopeDev, cSemAcqRel, kb.Shl(wSeq, kb.C8))
			}, func() {
				kb.If(isLastLayer, func() {
					kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
					wsBuf := kb.U64ToBuf(kb.PtrBufU32, winSeqAddr)
					wSeq := kb.LoadSharedU32(smemNextSeq, ptrSNextSeq, kb.C0)
					pNotify := kb.M.NewID()
					kb.M.Op(OpAccessChain, kb.PtrU32, pNotify, wsBuf, kb.C0, kb.C16)
					packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.M.ConstantU32(kb.TU32, 48))
					prev := kb.M.NewID()
					kb.M.Op(OpAtomicExchange, kb.TU32, prev, pNotify, cScopeDev, cSemAcqRel, packed)
				})
			})
		})
	}, func() {
		fastNoMiss := kb.LogAnd(kb.IEq(missCntF, kb.C0), kb.ULt(numPairs, kb.M.ConstantU32(kb.TU32, 33)))
		kb.IfElse(fastNoMiss, func() {
			kb.If(kb.IEq(subID, kb.C0), func() {
				kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
				fenceRouteOutLines()
				fVal := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, fVal, vTotHits)
				fSub := kb.SubgroupUAdd(fVal)
				kb.SubgroupBarrier()
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreU32(hdrU32, c11u, fSub)
					ringDoorbell()
				})
			})
		}, func() {
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
			kb.WorkgroupBarrier()
			fenceRouteOutLines()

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
			fSub := kb.SubgroupUAdd(fVal)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedU32(smemTopID, ptrSTopID, subID, fSub)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				agg := kb.LoadSharedU32(smemTopID, ptrSTopID, kb.C0)
				for w := uint32(1); w < numWaves; w++ {
					agg = kb.BitOr(agg, kb.LoadSharedU32(smemTopID, ptrSTopID, kb.M.ConstantU32(kb.TU32, w)))
				}
				kb.StoreU32(hdrU32, c11u, agg)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				ringDoorbell()
			})
		})
	})

	return kb.EndMain()
}

// WaitCPUMissPushConst is the 16-byte push constant for WaitCPUMissShader.
type WaitCPUMissPushConst struct {
	DoneSeqAddr uint64 // HOST_CACHED SysRAM per-layer cpuDoneSeq[layer] (64B-aligned slot)
	MoEHdrAddr  uint64 // DEVICE_LOCAL MegaMoEHeader (reads wantSeq = u32[10])
}

// WaitCPUMissShader is dispatched indirectly via MegaMoEHeader.IndirectWait ({0,1,1} on 0-miss, {1,1,1} on miss>0).
// When missCnt == 0, the hardware CP skips this dispatch completely (0 CPU sync!).
// When missCnt > 0, 1 thread polls DoneSeqAddr using a non-clobbering PCIe CAS(expected=wantSeq, desired=wantSeq)
// so RDNA4 issues a true non-posted global_atomic_cmpswap_b32 that bypasses GL2 and snoops CPU L3 in <1 us
// without ever risking an RMW lost-update against concurrent CPU atomic stores!
// Grid = Indirect({0|1, 1, 1}), local_size_x = 1.
func WaitCPUMissShader() []uint32 {
	const localX = 1
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64}, []uint32{0, 8}, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	kb.BeginMain(localX)

	doneU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	hdrU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))

	cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
	cSemAcqRel := kb.M.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemUniformMemory|MemSemMakeAvailable|MemSemMakeVisible)
	cSemAcqVis := kb.M.ConstantU32(kb.TU32, MemSemAcquire|MemSemUniformMemory|MemSemMakeVisible)
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	wantSeq := kb.LoadU32(hdrU32, c10)

	pDone := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, pDone, doneU32, kb.C0, kb.C0)

	lblHdr := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()
	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	seen := kb.M.NewID()
	kb.M.Op(OpAtomicCompareExchange, kb.TU32, seen, pDone, cScopeDev, cSemAcqRel, cSemAcqVis, wantSeq, wantSeq)
	stillWaiting := kb.ULt(seen, wantSeq)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
	kb.M.Op(OpBranchConditional, stillWaiting, lblCont, lblExit)
	kb.Label(lblCont)
	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblExit)
	kb.M.Op(OpMemoryBarrier, cScopeDev, cSemAcqVis)
	// Signal separate cache line doneU32[16] (offset +64B) via PCIe AtomicExchange so CPU knows WaitCPUMiss exited!
	pAck := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, pAck, doneU32, kb.C0, kb.C16)
	ackPrev := kb.M.NewID()
	kb.M.Op(OpAtomicExchange, kb.TU32, ackPrev, pAck, cScopeDev, cSemAcqRel, seen)
	// Anchor loop result to DEVICE_LOCAL hdrU32[15] (MegaMoEHeader.Pad) so NIR/ACO cannot DCE it!
	kb.StoreU32(hdrU32, kb.M.ConstantU32(kb.TU32, 15), kb.BitXor(seen, ackPrev))

	return kb.EndMain()
}
