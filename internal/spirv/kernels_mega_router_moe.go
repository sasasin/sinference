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
type MegaRouteOut struct {
	ReadySeq  uint32            // atomically incremented by GPU AFTER MakeAvailable barrier
	MissCount uint32            // number of valid entries in Misses[0..MissCount-1]
	TotalHits uint32            // total VRAM hits across T tokens
	NumUnique uint32            // unique VRAM expert groups (for T >= 2)
	ChosenEID [40]uint32        // [T*10] chosen expert IDs for AdaptiveCache.RecordAccess
	Misses    [40]MegaMissEntry // exact CPU misses for cpuPool.RunExpertsBatch
}

// MegaMoEHeader is a 16-byte pure DEVICE_LOCAL header written by GPURouterPlanShader and read by
// pre-recorded indirect MoE shaders (TotalHits == 0xFFFFFFFF sentinel).
type MegaMoEHeader struct {
	TotalHits uint32
	NumUnique uint32
	BatchT    uint32
	Pad       uint32
}

// GPURouterPushConst is the 72-byte push constant for GPURouterPlanShader.
type GPURouterPushConst struct {
	RouterAddr    uint64 // [T, 512] F32 router logits
	ShGateDotAddr uint64 // [T] F32 shared gate dot products
	ExpTableAddr  uint64 // [512] ExpertTableEntry for THIS layer (base + layer*512*32)
	HitPlanAddr   uint64 // T==1: BatchHitPlanEntry[10]; T>=2: UniqueExpertPlanEntry[40]
	HitReduceAddr uint64 // T>=2: HitReduceEntry[40]
	HitRangeAddr  uint64 // BatchTokenRange[T]
	MoEHeaderAddr uint64 // MegaMoEHeader (16 B in VRAM)
	RouteOutAddr  uint64 // MegaRouteOut in HOST_COHERENT SysRAM (doorbell!)
	BatchT        uint32 // 1..4
	Pad           uint32
}

// GPURouterPlanShader runs on 1 workgroup (128 threads = 4 Wave32s, 1 Wave32 per token t=0..batchT-1):
//  1. Exact 0-ULP bit-identical top-10 expert selection (tie-breaking lower eid) + softmax across 512 logits.
//  2. Looks up ExpertTable[eid] in VRAM, classifies VRAM hits vs CPU misses.
//  3. Writes HitPlan (T==1) or deduplicated UniqueExpertPlan+HitReduce (T>=2), HitRange, and MoEHeader in VRAM.
//  4. Writes ChosenEID, Misses, MissCount, TotalHits, NumUnique to HOST_COHERENT RouteOut, emits
//     OpMemoryBarrier(ScopeDevice, Release|MakeAvailable), and atomically increments RouteOut.ReadySeq!
// Grid = (1, 1, 1), local_size_x = 128.
func GPURouterPlanShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)

	// LDS: logits[batchT*512] + topID[batchT*10] + topWt[batchT*10] + shScale[batchT] + uniqSlot[512] + uniqCnt[40]
	smemLog, ptrSLog := kb.DeclareWorkgroupF32(uint32(batchT * 512))
	smemTopID, ptrSTopID := kb.DeclareWorkgroupU32(uint32(batchT * 10))
	smemTopVal, ptrSTopVal := kb.DeclareWorkgroupF32(uint32(batchT * 10))
	smemTopWt, ptrSTopWt := kb.DeclareWorkgroupF32(uint32(batchT * 10))
	smemShSc, ptrSShSc := kb.DeclareWorkgroupF32(uint32(batchT))
	smemSlot, ptrSSlot := kb.DeclareWorkgroupU32(512)
	smemUCnt, ptrSUCnt := kb.DeclareWorkgroupU32(40)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	kb.BeginMain(localX)

	// Local scalar counters for Thread 0 plan builder
	vTotHits := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vTotHits, StorageFunction)
	vNumUniq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNumUniq, StorageFunction)
	vMissCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vMissCnt, StorageFunction)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3 -> token index t!

	routerBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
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
	outF32 := kb.U64ToBuf(kb.PtrBufF32, outAddr)

	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4e38)
	cNone := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cBatchT := kb.M.ConstantU32(kb.TU32, uint32(batchT))

	// Initialize smemSlot[0..511] = 0xFFFFFFFF in parallel (4 stores per thread!)
	kb.ForU32(lid, c512, c128, func(i uint32) {
		kb.StoreSharedU32(smemSlot, ptrSSlot, i, cNone)
	})

	// Step 1: Wave subID (for subID < batchT) loads 512 logits into LDS & selects exact top-10 descending!
	kb.If(kb.ULt(subID, cBatchT), func() {
		tOff := kb.IMul(subID, c512)
		kb.ForU32(lane, c512, kb.C32, func(i uint32) {
			kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(tOff, i), kb.LoadF32(routerBuf, kb.IAdd(tOff, i)))
		})
		kb.SubgroupBarrier()

		// 10 iterations of exact argmax with deterministic lower-eid tie-breaking
		kb.ForU32(kb.C0, c10, kb.C1, func(k uint32) {
			bestV, bestID := kb.ForU32AccumPairF32U32(lane, c512, kb.C32, cNegInf, c512, func(i, accV, accID uint32) (uint32, uint32) {
				v := kb.LoadSharedF32(smemLog, ptrSLog, kb.IAdd(tOff, i))
				// Since i increases monotonically, strictly greater v wins (preserving lowest i on ties!)
				better := kb.FGt(v, accV)
				return kb.Select(kb.TF32, better, v, accV), kb.Select(kb.TU32, better, i, accID)
			})
			maxV := kb.SubgroupFMax(bestV)
			candID := kb.Select(kb.TU32, kb.FEq(bestV, maxV), bestID, c512)
			winID := kb.SubgroupUMin(candID)
			kb.If(kb.IEq(lane, kb.C0), func() {
				outIdx := kb.IAdd(kb.IMul(subID, c10), k)
				kb.StoreSharedU32(smemTopID, ptrSTopID, outIdx, winID)
				kb.StoreSharedF32(smemTopVal, ptrSTopVal, outIdx, maxV)
				kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(tOff, winID), cNegInf)
			})
			kb.SubgroupBarrier()
		})

		// Softmax over top-10 + SharedScale = sigmoid(scShGateDot[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			base := kb.IMul(subID, c10)
			maxR := kb.LoadSharedF32(smemTopVal, ptrSTopVal, base)
			sumExp := kb.ForU32Accum(kb.C0, c10, kb.C1, kb.CF0, func(k, acc uint32) uint32 {
				ev := kb.Exp(kb.FSub(kb.LoadSharedF32(smemTopVal, ptrSTopVal, kb.IAdd(base, k)), maxR))
				kb.StoreSharedF32(smemTopWt, ptrSTopWt, kb.IAdd(base, k), ev)
				return kb.FAdd(acc, ev)
			})
			kb.ForU32(kb.C0, c10, kb.C1, func(k uint32) {
				idx := kb.IAdd(base, k)
				kb.StoreSharedF32(smemTopWt, ptrSTopWt, idx, kb.FDiv(kb.LoadSharedF32(smemTopWt, ptrSTopWt, idx), sumExp))
			})
			kb.StoreSharedF32(smemShSc, ptrSShSc, subID, kb.Sigmoid(kb.LoadF32(shDotBuf, subID)))
		})
	})

	kb.WorkgroupBarrier()

	// Step 2: Thread 0 builds VRAM HitPlan/UniqPlan + HitReduce + HitRange + MoEHeader + HOST_COHERENT RouteOut & rings Doorbell!
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.M.Op(OpStore, vTotHits, kb.C0)
		kb.M.Op(OpStore, vNumUniq, kb.C0)
		kb.M.Op(OpStore, vMissCnt, kb.C0)
		cZero64 := kb.M.ConstantU64(kb.TU64, 0)
		c44 := kb.M.ConstantU32(kb.TU32, 44) // MegaRouteOut.Misses starts at u32 index 4 + 40 = 44

		kb.ForU32(kb.C0, cBatchT, kb.C1, func(t uint32) {
			startHit := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, startHit, vTotHits)
			tBase10 := kb.IMul(t, c10)

			kb.ForU32(kb.C0, c10, kb.C1, func(k uint32) {
				idx10 := kb.IAdd(tBase10, k)
				eid := kb.LoadSharedU32(smemTopID, ptrSTopID, idx10)
				wt := kb.LoadSharedF32(smemTopWt, ptrSTopWt, idx10)

				// Record chosen EID for AdaptiveCache.RecordAccess at RouteOut.ChosenEID[idx10] (u32 offset 4 + idx10)
				kb.StoreU32NP(outU32, kb.IAdd(kb.C4, idx10), eid)

				// Look up ExpertTable[eid] (4 x u64 per entry)
				eBase := kb.Shl(eid, kb.C2)
				bdaG := kb.LoadU64(expTabU64, eBase)
				bdaU := kb.LoadU64(expTabU64, kb.IAdd(eBase, kb.C1))
				bdaD := kb.LoadU64(expTabU64, kb.IAdd(eBase, kb.C2))

				isHit := kb.BinOp(OpINotEqual, kb.TBool, bdaG, cZero64)
				kb.IfElse(isHit, func() {
					hit := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, hit, vTotHits)
					if batchT == 1 {
						// Write BatchHitPlanEntry[hit] (32 B: u64[0..2]=G,U,D; f32[6]=wt; u32[7]=t)
						p64 := kb.Shl(hit, kb.C2)
						p32 := kb.Shl(hit, kb.C3)
						kb.StoreU64(planU64, p64, bdaG)
						kb.StoreU64(planU64, kb.IAdd(p64, kb.C1), bdaU)
						kb.StoreU64(planU64, kb.IAdd(p64, kb.C2), bdaD)
						kb.StoreF32(planF32, kb.IAdd(p32, kb.C6), wt)
						kb.StoreU32(planU32, kb.IAdd(p32, kb.C7), t)
					} else {
						// Deduplicate into UniqueExpertPlanEntry (64 B: 8 u64s / 16 u32s) + HitReduceEntry (8 B)
						curSlot := kb.LoadSharedU32(smemSlot, ptrSSlot, eid)
						needNew := kb.IEq(curSlot, cNone)
						kb.If(kb.INe(curSlot, cNone), func() {
							cnt := kb.LoadSharedU32(smemUCnt, ptrSUCnt, curSlot)
							kb.If(kb.UGe(cnt, kb.C4), func() {
								// Mark slot full so we open a new group
								kb.StoreSharedU32(smemSlot, ptrSSlot, eid, cNone)
							})
						})
						curSlot2 := kb.LoadSharedU32(smemSlot, ptrSSlot, eid)
						needNew = kb.IEq(curSlot2, cNone)
						kb.IfElse(needNew, func() {
							u := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, u, vNumUniq)
							kb.M.Op(OpStore, vNumUniq, kb.IAdd(u, kb.C1))
							kb.StoreSharedU32(smemSlot, ptrSSlot, eid, u)
							kb.StoreSharedU32(smemUCnt, ptrSUCnt, u, kb.C1)

							u64 := kb.Shl(u, kb.C3) // u * 8
							u32 := kb.Shl(u, kb.C4) // u * 16
							kb.StoreU64(planU64, u64, bdaG)
							kb.StoreU64(planU64, kb.IAdd(u64, kb.C1), bdaU)
							kb.StoreU64(planU64, kb.IAdd(u64, kb.C2), bdaD)
							kb.StoreU32(planU32, kb.IAdd(u32, kb.C6), kb.C1) // Count = 1
							// Fill all 4 lanes TokIdx[0..3] (u32[8..11]) & HidSlot[0..3] (u32[12..15]) cleanly
							for j := uint32(0); j < 4; j++ {
								kb.StoreU32(planU32, kb.IAdd(u32, kb.M.ConstantU32(kb.TU32, 8+j)), t)
								kb.StoreU32(planU32, kb.IAdd(u32, kb.M.ConstantU32(kb.TU32, 12+j)), hit)
							}
						}, func() {
							u := curSlot2
							c := kb.LoadSharedU32(smemUCnt, ptrSUCnt, u)
							kb.StoreSharedU32(smemUCnt, ptrSUCnt, u, kb.IAdd(c, kb.C1))
							u32 := kb.Shl(u, kb.C4)
							kb.StoreU32(planU32, kb.IAdd(u32, kb.C6), kb.IAdd(c, kb.C1))
							kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(kb.C8, c)), t)
							kb.StoreU32(planU32, kb.IAdd(u32, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12), c)), hit)
						})
						// HitReduceEntry[hit] = {HidSlot: hit, Weight: wt}
						r32 := kb.Shl(hit, kb.C1)
						kb.StoreU32(redU32, r32, hit)
						kb.StoreF32(redF32, kb.IAdd(r32, kb.C1), wt)
					}
					kb.M.Op(OpStore, vTotHits, kb.IAdd(hit, kb.C1))
				}, func() {
					// CPU Miss -> write MegaRouteOut.Misses[m] = {eid, t, wt, 0}
					m := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, m, vMissCnt)
					mBase := kb.IAdd(c44, kb.Shl(m, kb.C2))
					kb.StoreU32NP(outU32, mBase, eid)
					kb.StoreU32NP(outU32, kb.IAdd(mBase, kb.C1), t)
					kb.StoreF32NP(outF32, kb.IAdd(mBase, kb.C2), wt)
					kb.StoreU32NP(outU32, kb.IAdd(mBase, kb.C3), kb.C0)
					kb.M.Op(OpStore, vMissCnt, kb.IAdd(m, kb.C1))
				})
			})

			endHit := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, endHit, vTotHits)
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

		// Write VRAM MegaMoEHeader for indirect MoE shaders!
		kb.StoreU32(hdrU32, kb.C0, totHits)
		kb.StoreU32(hdrU32, kb.C1, numUniq)
		kb.StoreU32(hdrU32, kb.C2, cBatchT)

		// Write HOST_COHERENT RouteOut counts, flush to Device/Host visibility, and ring Doorbell!
		kb.StoreU32NP(outU32, kb.C1, missCnt)
		kb.StoreU32NP(outU32, kb.C2, totHits)
		kb.StoreU32NP(outU32, kb.C3, numUniq)

		cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
		cSemRelMake := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable)
		cSemAcqRel := kb.M.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemUniformMemory)
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)

		pSeq := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pSeq, outU32, kb.C0, kb.C0)
		dummy := kb.M.NewID()
		kb.M.Op(OpAtomicIAdd, kb.TU32, dummy, pSeq, cScopeDev, cSemAcqRel, kb.C1)
	})

	return kb.EndMain()
}
