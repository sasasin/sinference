package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// ExpertTableEntry is a 32-byte GPU-readable table entry mirroring Engine.expertLocs[layer*512 + eid].
// Bit 0 of BDAGate tags GTT-pinned TierRAM experts (all VRAM/GTT BDAs are >=64B aligned); BDAGate == 0 is CPU-only.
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

// MegaRouteOut is the HOST_COHERENT SysRAM doorbell & routing summary written by GPURouterPlanSpec.
type MegaRouteOut struct {
	ReadySeq  uint32
	MissCount uint32
	TotalHits uint32
	NumUnique uint32
	ChosenEID [160]uint16
	Misses    [160]MegaMissEntry
}

// MegaMoEHeader is an 80-byte pure DEVICE_LOCAL header + indirect dispatch commands written by GPURouterPlanSpec.
type MegaMoEHeader struct {
	TotalHits    uint32    // 0
	NumUnique    uint32    // 4
	BatchT       uint32    // 8
	MissCount    uint32    // 12
	IndirectGU   [3]uint32 // 16: {guGX=160, numUniqOrHits, 1}
	IndirectDn   [3]uint32 // 28: {dnGX=160, numUniq, 1}
	NextSeq      uint32    // 40: expected cpuDoneSeq value for WaitCPUMissSpec
	FenceSink    uint32    // 44: PCIe fence reduction sink
	IndirectWait [3]uint32 // 48: {missCnt==0 ? 0 : 1, 1, 1}
	Pad          uint32    // 60
	IndirectGU16 [3]uint32 // 64: {gu16GX=40, numUniq, 1} (for 16-row/WG UniqGateUpV2_IQ2_S_16R)
	Pad2         uint32    // 76
}

const (
	GPURouterFlagLastLayer  uint32 = 0x100
	GPURouterFlagSparse     uint32 = 0x200
	GPURouterFlagIndirect   uint32 = 0x400
	GPURouterFlagFastPacked uint32 = 0x800
	GPURouterMaxGTTShift    uint32 = 16 // bits [23:16] = max unique GTT experts promoted to GPU per layer
)

// GPURouterPushConst is the 96-byte kernarg block for GPURouterPlanSpec.
type GPURouterPushConst struct {
	RouterAddr    uint64 // off 0
	ShGateDotAddr uint64 // off 8
	ExpTableAddr  uint64 // off 16
	HitPlanAddr   uint64 // off 24
	HitReduceAddr uint64 // off 32
	HitRangeAddr  uint64 // off 40
	MoEHeaderAddr uint64 // off 48
	RouteOutAddr  uint64 // off 56
	BatchT        uint32 // off 64
	Flags         uint32 // off 68
	XAddr         uint64 // off 72
	XHostAddr     uint64 // off 80
	WinSeqAddr    uint64 // off 88
}

// GPURouterPlanSpec returns the hand-scheduled raw RDNA4 ISA kernel.
func GPURouterPlanSpec(batchT int) rdna4.KernelSpec {
	return BuildGPURouterPlanRawSpec(batchT)
}

// GPURouterPlanIRSpec selects Top-10 experts + softmax + deduplication + indirect dispatch headers + host doorbell.
// Grid = (1, 1, 1), localX = 128 (T=1..4), 160 (T=5), 192 (T=6), 256 (dynamic T=0).
func GPURouterPlanIRSpec(batchT int) rdna4.KernelSpec {
	isSingle := (batchT == 1)
	maxT := batchT
	localX := uint32(128)
	numWaves := uint32(4)
	if batchT <= 0 {
		maxT = 16
		localX = 256
		numWaves = 8
	} else if batchT == 5 {
		localX = 160
		numWaves = 5
	} else if batchT == 6 {
		localX = 192
		numWaves = 6
	} else if batchT == 7 {
		localX = 224
		numWaves = 7
	} else if batchT == 8 {
		localX = 256
		numWaves = 8
	}
	maxSlots := uint32(maxT * 10)
	logWaves := uint32(maxT)
	if logWaves > numWaves {
		logWaves = numWaves
	}

	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 88}
	kb := NewKB(fmt.Sprintf("GPURouterPlan_B%d", batchT), localX, pcTypes, pcOffs)

	// Use register-only Top-10 + parallel wave-prefix-sum dedup for ALL batchT (including dynamic T=0..16)!
	// For dynamic T=0 (localX=256 = 8 waves), Step 1 loops t = subID; t < dynT; t += 8 (<=2 iters, 0 smemLog spill!)
	// and Step 2 uses 5 parallel dedup waves (5*32 = 160 = maxSlots), eliminating the slow lid==0 serial loop!
	fastParallel := true
	_ = logWaves
	smemTopID := kb.DeclareSharedU32(maxSlots)
	smemTopVal := kb.DeclareSharedF32(maxSlots)
	smemTopWt := kb.DeclareSharedF32(maxSlots)
	smemTokIdx := kb.DeclareSharedU32(maxSlots)
	smemIsHit := kb.DeclareSharedU32(maxSlots)
	smemIsGTT := kb.DeclareSharedU32(maxSlots)
	smemAnyGTT := kb.DeclareSharedU32(1)
	smemHitIdx := kb.DeclareSharedU32(maxSlots)
	smemBDAG := kb.DeclareSharedU64(maxSlots)
	smemBDAU := kb.DeclareSharedU64(maxSlots)
	smemBDAD := kb.DeclareSharedU64(maxSlots)
	smemShSc := kb.DeclareSharedF32(uint32(maxT))
	smemHasMiss := kb.DeclareSharedU32(uint32(maxT))
	smemNextSeq := kb.DeclareSharedU32(1)

	var smemUCnt, smemUniqIdx, smemSubIdx ir.SharedArray
	var smemHitPref, smemMissPref, smemWaveTot ir.SharedArray
	if !isSingle {
		smemHitPref = kb.DeclareSharedU32(maxSlots + 1)
		smemMissPref = kb.DeclareSharedU32(maxSlots + 1)
		smemWaveTot = kb.DeclareSharedU32(24) // 3 arrays x 8 waves (hTot[0..7], mTot[8..15], uTot[16..23])
		smemUCnt = kb.DeclareSharedU32(maxSlots)
		smemUniqIdx = kb.DeclareSharedU32(maxSlots)
		smemSubIdx = kb.DeclareSharedU32(maxSlots)
	}

	vTotHits := kb.DeclareLocal(ir.TU32, kb.C0)
	vNumUniq := kb.DeclareLocal(ir.TU32, kb.C0)
	vMissCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vPromoted := kb.DeclareLocal(ir.TU32, kb.C0)
	vAlready := kb.DeclareLocal(ir.TU32, kb.C0)
	var vLog [16]ir.LocalVar
	if fastParallel {
		for e := 0; e < 16; e++ {
			vLog[e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	var vLeader, vSub, vUCntLocal, vIsNew, vHEx, vMEx, vUEx, vMyHit, vMyMiss, vPrevCnt, vUCntTmp ir.LocalVar
	if !isSingle && fastParallel {
		vLeader = kb.DeclareLocal(ir.TU32, kb.C0)
		vSub = kb.DeclareLocal(ir.TU32, kb.C0)
		vUCntLocal = kb.DeclareLocal(ir.TU32, kb.C1)
		vIsNew = kb.DeclareLocal(ir.TU32, kb.C0)
		vHEx = kb.DeclareLocal(ir.TU32, kb.C0)
		vMEx = kb.DeclareLocal(ir.TU32, kb.C0)
		vUEx = kb.DeclareLocal(ir.TU32, kb.C0)
		vMyHit = kb.DeclareLocal(ir.TU32, kb.C0)
		vMyMiss = kb.DeclareLocal(ir.TU32, kb.C0)
		vPrevCnt = kb.DeclareLocal(ir.TU32, kb.C0)
		vUCntTmp = kb.DeclareLocal(ir.TU32, kb.C1)
	}

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	routerAddr := kb.ArgU64(0)
	shDotAddr := kb.ArgU64(1)
	expTabAddr := kb.ArgU64(2)
	planAddr := kb.ArgU64(3)
	redAddr := kb.ArgU64(4)
	rangeAddr := kb.ArgU64(5)
	hdrAddr := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)

	c10 := kb.U32(10)
	c12 := kb.U32(12)
	cLocalX := kb.U32(localX)
	cNumWaves := kb.U32(numWaves)
	c84 := kb.U32(84)
	c128 := kb.U32(128)
	c512 := kb.U32(512)
	cNegInf := kb.F32(-3.4e38)
	cNone := kb.U32(0xFFFFFFFF)
	cZero64 := kb.U64(0)

	var dynT ir.Val
	if batchT > 0 {
		dynT = kb.U32(uint32(batchT))
	} else {
		dynT = kb.ArgU32(8)
	}
	totalSlots := kb.IMul(dynT, c10)
	_ = cNone

	// Step 1: Register-only Top-10 selection + parallel 10-lane softmax per token (0 smemLog LDS spill!).
	emitTop10Tok := func(t ir.Val) {
		rOffV4 := kb.IMul(t, c128)
		var logIdx [16]ir.Val
		for g := uint32(0); g < 4; g++ {
			iv4 := kb.IAdd(lane, kb.U32(g*32))
			v4 := kb.LoadVec4F32(routerAddr, kb.IAdd(rOffV4, iv4))
			baseIdx := kb.Shl(iv4, kb.C2)
			for c := uint32(0); c < 4; c++ {
				e := g*4 + c
				kb.StoreLocal(vLog[e], kb.Extract(v4, c))
				logIdx[e] = kb.IAdd(baseIdx, kb.U32(c))
			}
		}

		tBase10 := kb.IMul(t, c10)
		kb.ForU32(kb.C0, c10, kb.C1, func(k ir.Val) {
			bestV := kb.LoadLocal(vLog[0])
			bestID := logIdx[0]
			for e := 1; e < 16; e++ {
				v := kb.LoadLocal(vLog[e])
				better := kb.FGt(v, bestV)
				bestV = kb.Select(better, v, bestV)
				bestID = kb.Select(better, logIdx[e], bestID)
			}
			maxV := kb.SubgroupFMax(bestV)
			candID := kb.Select(kb.FEq(bestV, maxV), bestID, c512)
			winID := kb.SubgroupUMin(candID)
			kb.If(kb.IEq(lane, kb.C0), func() {
				outIdx := kb.IAdd(tBase10, k)
				kb.StoreShared(smemTopID, outIdx, winID)
				kb.StoreShared(smemTopVal, outIdx, maxV)
				kb.StoreShared(smemTokIdx, outIdx, t)
			})
			for e := 0; e < 16; e++ {
				cur := kb.LoadLocal(vLog[e])
				kb.StoreLocal(vLog[e], kb.Select(kb.IEq(logIdx[e], winID), cNegInf, cur))
			}
		})
		kb.SubgroupBarrier()

		maxR := kb.LoadShared(smemTopVal, tBase10)
		inTop10 := kb.ULt(lane, c10)
		safeLane := kb.Select(inTop10, lane, kb.C0)
		valK := kb.LoadShared(smemTopVal, kb.IAdd(tBase10, safeLane))
		evK := kb.Select(inTop10, kb.Exp(kb.FSub(valK, maxR)), kb.CF0)
		sumExp := kb.SubgroupFAdd(evK)
		kb.If(inTop10, func() {
			kb.StoreShared(smemTopWt, kb.IAdd(tBase10, lane), kb.FDiv(evK, sumExp))
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemShSc, t, kb.Sigmoid(kb.LoadF32(shDotAddr, t)))
		})
	}
	if batchT >= 1 && batchT <= 8 {
		kb.If(kb.ULt(subID, dynT), func() {
			emitTop10Tok(subID)
		})
	} else {
		kb.ForU32(subID, dynT, cNumWaves, func(t ir.Val) {
			emitTop10Tok(t)
		})
	}

	kb.WorkgroupBarrier()

	kb.StoreLocal(vTotHits, kb.C0)
	atomicPutWait := func(idx, val ir.Val) {
		old := kb.AtomicExchangeGlobalU32(outAddr, idx, val, ir.MemSystemScope)
		kb.StoreLocal(vTotHits, kb.BitOr(kb.LoadLocal(vTotHits), old))
	}

	numPairs := kb.Shr(totalSlots, kb.C1)
	pcFlags := kb.ArgU32(9)
	winSeqAddr := kb.ArgU64(12)
	cFlagSparse := kb.U32(GPURouterFlagSparse)
	cFlagIndirect := kb.U32(GPURouterFlagIndirect)
	cFlagFastPacked := kb.U32(GPURouterFlagFastPacked)
	cFlagLast := kb.U32(GPURouterFlagLastLayer)
	c0xFF := kb.U32(0xFF)
	isSparse := kb.INe(kb.BitAnd(pcFlags, cFlagSparse), kb.C0)
	isIndirect := kb.INe(kb.BitAnd(pcFlags, cFlagIndirect), kb.C0)
	isFastPacked := kb.INe(kb.BitAnd(pcFlags, cFlagFastPacked), kb.C0)
	isLastLayer := kb.INe(kb.BitAnd(pcFlags, cFlagLast), kb.C0)
	layerTag := kb.BitAnd(pcFlags, c0xFF)
	useWinSeqDirect := kb.LogAnd(kb.LogOr(isSparse, isFastPacked), kb.INeU64(winSeqAddr, cZero64))

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemAnyGTT, kb.C0, kb.C0)
		kb.IfElse(useWinSeqDirect, func() {
			kb.StoreShared(smemNextSeq, kb.C0, kb.LoadU32(winSeqAddr, kb.C0, ir.MemSystemScope))
		}, func() {
			curSeq := kb.AtomicOrGlobalU32(outAddr, kb.C0, kb.C0, ir.MemSystemScope)
			kb.StoreShared(smemNextSeq, kb.C0, kb.IAdd(curSeq, kb.C1))
		})
	})

	kb.ForU32(lid, numPairs, cLocalX, func(pi ir.Val) {
		i0 := kb.Shl(pi, kb.C1)
		e0 := kb.LoadShared(smemTopID, i0)
		e1 := kb.LoadShared(smemTopID, kb.IAdd(i0, kb.C1))
		kb.StoreU32(outAddr, kb.IAdd(kb.C4, pi), kb.BitOr(e0, kb.Shl(e1, kb.C16)), ir.MemSystemScope)
	})
	kb.ForU32(lid, totalSlots, cLocalX, func(i ir.Val) {
		eid := kb.LoadShared(smemTopID, i)
		eBase := kb.Shl(eid, kb.C2)
		bdaG := kb.LoadU64(expTabAddr, eBase, ir.MemSystemScope)
		bdaU := kb.LoadU64(expTabAddr, kb.IAdd(eBase, kb.C1), ir.MemSystemScope)
		bdaD := kb.LoadU64(expTabAddr, kb.IAdd(eBase, kb.C2), ir.MemSystemScope)

		cleanBDAG := kb.ShlU64(kb.ShrU64(bdaG, kb.U64(1)), kb.U64(1))
		nz := kb.INeU64(bdaG, cZero64)
		isGTT := kb.INeU64(bdaG, cleanBDAG)
		isVRAM := kb.LogAnd(nz, kb.IEqU64(bdaG, cleanBDAG))

		kb.StoreShared(smemBDAG, i, cleanBDAG)
		kb.StoreShared(smemBDAU, i, bdaU)
		kb.StoreShared(smemBDAD, i, bdaD)
		kb.StoreShared(smemIsHit, i, kb.Select(isVRAM, kb.C1, kb.C0))
		kb.StoreShared(smemIsGTT, i, kb.Select(isGTT, kb.C1, kb.C0))
		kb.If(isGTT, func() {
			kb.StoreShared(smemAnyGTT, kb.C0, kb.C1)
		})
	})

	kb.WorkgroupBarrier()

	// Step 1.5: Optional hybrid GTT-Direct promotion (up to maxGTT unique GTT experts per layer).
	// Multi-token hits on an already-promoted GTT expert reuse the same unique slot for free.
	// Skipped in zero iterations when no selected expert is GTT-resident (smemAnyGTT == 0).
	maxGTT := kb.BitAnd(kb.Shr(pcFlags, kb.U32(GPURouterMaxGTTShift)), c0xFF)
	kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.LogAnd(kb.UGt(maxGTT, kb.C0), kb.INe(kb.LoadShared(smemAnyGTT, kb.C0), kb.C0))), func() {
		kb.StoreLocal(vPromoted, kb.C0)
		kb.ForU32(kb.C0, totalSlots, kb.C1, func(k ir.Val) {
			kb.If(kb.INe(kb.LoadShared(smemIsGTT, k), kb.C0), func() {
				kEid := kb.LoadShared(smemTopID, k)
				kb.StoreLocal(vAlready, kb.C0)
				kb.ForU32(kb.C0, k, kb.C1, func(j ir.Val) {
					jProm := kb.LogAnd(kb.INe(kb.LoadShared(smemIsHit, j), kb.C0), kb.IEq(kb.LoadShared(smemTopID, j), kEid))
					kb.If(jProm, func() {
						kb.StoreLocal(vAlready, kb.C1)
					})
				})
				kb.IfElse(kb.INe(kb.LoadLocal(vAlready), kb.C0), func() {
					kb.StoreShared(smemIsHit, k, kb.C1)
				}, func() {
					p := kb.LoadLocal(vPromoted)
					kb.If(kb.ULt(p, maxGTT), func() {
						kb.StoreShared(smemIsHit, k, kb.C1)
						kb.StoreLocal(vPromoted, kb.IAdd(p, kb.C1))
					})
				})
			})
		})
	})

	kb.WorkgroupBarrier()

	// Step 2: Parallel multi-wave deduplication & slot assignment (for all !isSingle, including dynamic T=1..16!).
	if !isSingle {
		kb.StoreLocal(vLeader, kb.C0)
		kb.StoreLocal(vSub, kb.C0)
		kb.StoreLocal(vUCntLocal, kb.C1)
		kb.StoreLocal(vIsNew, kb.C0)
		kb.StoreLocal(vMyHit, kb.C0)
		kb.StoreLocal(vMyMiss, kb.C0)

		dedupWaves := (maxSlots + 31) / 32 // 2 for T<=6, 3 for T=7..8, 5 for dyn T=16!
		kb.If(kb.ULt(subID, kb.U32(dedupWaves)), func() {
			inSlots := kb.ULt(lid, totalSlots)
			safeI := kb.Select(inSlots, lid, kb.C0)
			hFlag := kb.Select(inSlots, kb.LoadShared(smemIsHit, safeI), kb.C0)
			mFlag := kb.Select(inSlots, kb.ISub(kb.C1, hFlag), kb.C0)
			kb.StoreLocal(vMyHit, hFlag)
			kb.StoreLocal(vMyMiss, mFlag)

			hEx := kb.SubgroupExclusiveAddU32(hFlag)
			hTot := kb.SubgroupUAdd(hFlag)
			mEx := kb.SubgroupExclusiveAddU32(mFlag)
			mTot := kb.SubgroupUAdd(mFlag)
			kb.StoreLocal(vHEx, hEx)
			kb.StoreLocal(vMEx, mEx)

			kb.If(kb.INe(hFlag, kb.C0), func() {
				myEid := kb.LoadShared(smemTopID, safeI)
				kb.StoreLocal(vPrevCnt, kb.C0)
				kb.StoreLocal(vLeader, safeI)

				kb.ForU32(kb.C0, safeI, kb.C1, func(j ir.Val) {
					jHit := kb.INe(kb.LoadShared(smemIsHit, j), kb.C0)
					jEq := kb.IEq(kb.LoadShared(smemTopID, j), myEid)
					kb.If(kb.LogAnd(jHit, jEq), func() {
						pc := kb.LoadLocal(vPrevCnt)
						kb.If(kb.IEq(kb.BitAnd(pc, kb.C3), kb.C0), func() {
							kb.StoreLocal(vLeader, j)
						})
						kb.StoreLocal(vPrevCnt, kb.IAdd(pc, kb.C1))
					})
				})

				mySub := kb.BitAnd(kb.LoadLocal(vPrevCnt), kb.C3)
				kb.StoreLocal(vSub, mySub)
				kb.If(kb.IEq(mySub, kb.C0), func() {
					kb.StoreLocal(vIsNew, kb.C1)
					kb.StoreLocal(vUCntTmp, kb.C1)
					kb.ForU32(kb.IAdd(safeI, kb.C1), totalSlots, kb.C1, func(k ir.Val) {
						kHit := kb.INe(kb.LoadShared(smemIsHit, k), kb.C0)
						kEq := kb.IEq(kb.LoadShared(smemTopID, k), myEid)
						curC := kb.LoadLocal(vUCntTmp)
						inc := kb.LogAnd(kb.LogAnd(kHit, kEq), kb.ULt(curC, kb.C4))
						kb.StoreLocal(vUCntTmp, kb.Select(inc, kb.IAdd(curC, kb.C1), curC))
					})
					kb.StoreLocal(vUCntLocal, kb.LoadLocal(vUCntTmp))
				})
			})

			isNewU := kb.LoadLocal(vIsNew)
			uEx := kb.SubgroupExclusiveAddU32(isNewU)
			uTot := kb.SubgroupUAdd(isNewU)
			kb.StoreLocal(vUEx, uEx)

			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemWaveTot, subID, hTot)
				kb.StoreShared(smemWaveTot, kb.IAdd(kb.C8, subID), mTot)
				kb.StoreShared(smemWaveTot, kb.IAdd(kb.U32(16), subID), uTot)
			})
		})
		kb.WorkgroupBarrier()

		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreShared(smemHitPref, kb.C0, kb.C0)
			kb.StoreShared(smemMissPref, kb.C0, kb.C0)
		})
		kb.If(kb.ULt(lid, totalSlots), func() {
			hOff := kb.C0
			mOff := kb.C0
			uOff := kb.C0
			for w := uint32(0); w < dedupWaves-1; w++ {
				gtW := kb.UGt(subID, kb.U32(w))
				hOff = kb.Select(gtW, kb.IAdd(hOff, kb.LoadShared(smemWaveTot, kb.U32(w))), hOff)
				mOff = kb.Select(gtW, kb.IAdd(mOff, kb.LoadShared(smemWaveTot, kb.U32(8+w))), mOff)
				uOff = kb.Select(gtW, kb.IAdd(uOff, kb.LoadShared(smemWaveTot, kb.U32(16+w))), uOff)
			}
			hFlag := kb.LoadLocal(vMyHit)
			mFlag := kb.LoadLocal(vMyMiss)

			myH := kb.IAdd(hOff, kb.LoadLocal(vHEx))
			myM := kb.IAdd(mOff, kb.LoadLocal(vMEx))
			myU := kb.IAdd(uOff, kb.LoadLocal(vUEx))
			kb.StoreShared(smemHitIdx, lid, kb.Select(kb.INe(hFlag, kb.C0), myH, myM))
			kb.StoreShared(smemHitPref, kb.IAdd(lid, kb.C1), kb.IAdd(myH, hFlag))
			kb.StoreShared(smemMissPref, kb.IAdd(lid, kb.C1), kb.IAdd(myM, mFlag))
			kb.If(kb.INe(kb.LoadLocal(vIsNew), kb.C0), func() {
				kb.StoreShared(smemUniqIdx, lid, myU)
				kb.StoreShared(smemUCnt, myU, kb.LoadLocal(vUCntLocal))
				kb.StoreShared(smemSubIdx, lid, kb.C0)
			})
		})
		kb.WorkgroupBarrier()

		kb.If(kb.ULt(lid, totalSlots), func() {
			hFlag := kb.LoadLocal(vMyHit)
			mySub := kb.LoadLocal(vSub)
			kb.If(kb.LogAnd(kb.INe(hFlag, kb.C0), kb.INe(mySub, kb.C0)), func() {
				lj := kb.LoadLocal(vLeader)
				kb.StoreShared(smemUniqIdx, lid, kb.LoadShared(smemUniqIdx, lj))
				kb.StoreShared(smemSubIdx, lid, mySub)
			})
		})
		kb.If(kb.ULt(lid, dynT), func() {
			t0 := kb.IMul(lid, c10)
			t1 := kb.IAdd(t0, c10)
			startHit := kb.LoadShared(smemHitPref, t0)
			endHit := kb.LoadShared(smemHitPref, t1)
			startMiss := kb.LoadShared(smemMissPref, t0)
			endMiss := kb.LoadShared(smemMissPref, t1)
			kb.StoreShared(smemHasMiss, lid, kb.Select(kb.UGt(endMiss, startMiss), kb.C1, kb.C0))
			sg := kb.LoadShared(smemShSc, lid)
			rg32 := kb.Shl(lid, kb.C2)
			kb.StoreU32(rangeAddr, rg32, startHit)
			kb.StoreU32(rangeAddr, kb.IAdd(rg32, kb.C1), endHit)
			kb.StoreF32(rangeAddr, kb.IAdd(rg32, kb.C2), sg)
			kb.StoreU32(rangeAddr, kb.IAdd(rg32, kb.C3), kb.C0)
		})
		kb.If(kb.IEq(lid, kb.C0), func() {
			totHits := kb.LoadShared(smemWaveTot, kb.C0)
			missCnt := kb.LoadShared(smemWaveTot, kb.C8)
			numUniq := kb.LoadShared(smemWaveTot, kb.U32(16))
			for w := uint32(1); w < dedupWaves; w++ {
				totHits = kb.IAdd(totHits, kb.LoadShared(smemWaveTot, kb.U32(w)))
				missCnt = kb.IAdd(missCnt, kb.LoadShared(smemWaveTot, kb.U32(8+w)))
				numUniq = kb.IAdd(numUniq, kb.LoadShared(smemWaveTot, kb.U32(16+w)))
			}
			kb.StoreLocal(vTotHits, totHits)
			kb.StoreLocal(vMissCnt, missCnt)
			kb.StoreLocal(vNumUniq, numUniq)

			kb.StoreU32(hdrAddr, kb.C0, totHits)
			kb.StoreU32(hdrAddr, kb.C1, numUniq)
			kb.StoreU32(hdrAddr, kb.C2, dynT)
			kb.StoreU32(hdrAddr, kb.C3, missCnt, ir.MemSystemScope)

			c160 := kb.U32(160)
			c40 := kb.U32(40)
			c9 := kb.U32(9)
			kb.StoreU32(hdrAddr, kb.C4, c160)
			kb.StoreU32(hdrAddr, kb.C5, numUniq)
			kb.StoreU32(hdrAddr, kb.C6, kb.C1)
			kb.StoreU32(hdrAddr, kb.C7, c160)
			kb.StoreU32(hdrAddr, kb.C8, numUniq)
			kb.StoreU32(hdrAddr, c9, kb.C1)
			kb.StoreU32(hdrAddr, kb.C16, c40)
			kb.StoreU32(hdrAddr, kb.U32(17), numUniq)
			kb.StoreU32(hdrAddr, kb.U32(18), kb.C1)

			kb.StoreU32(outAddr, kb.C1, missCnt, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.C2, totHits, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.C3, numUniq, ir.MemSystemScope)
		})
	} else {
		// isSingle (batchT == 1): 10 slots only -> fast lid==0 loop
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreLocal(vTotHits, kb.C0)
			kb.StoreLocal(vNumUniq, kb.C0)
			kb.StoreLocal(vMissCnt, kb.C0)

			kb.ForU32(kb.C0, c10, kb.C1, func(k ir.Val) {
				isHit := kb.INe(kb.LoadShared(smemIsHit, k), kb.C0)
				kb.IfElse(isHit, func() {
					hit := kb.LoadLocal(vTotHits)
					kb.StoreShared(smemHitIdx, k, hit)
					kb.StoreLocal(vTotHits, kb.IAdd(hit, kb.C1))
				}, func() {
					m := kb.LoadLocal(vMissCnt)
					kb.StoreShared(smemHitIdx, k, m)
					kb.StoreLocal(vMissCnt, kb.IAdd(m, kb.C1))
				})
			})

			totHits := kb.LoadLocal(vTotHits)
			missCnt := kb.LoadLocal(vMissCnt)
			kb.StoreShared(smemHasMiss, kb.C0, kb.Select(kb.UGt(missCnt, kb.C0), kb.C1, kb.C0))
			sg := kb.LoadShared(smemShSc, kb.C0)
			kb.StoreU32(rangeAddr, kb.C0, kb.C0)
			kb.StoreU32(rangeAddr, kb.C1, totHits)
			kb.StoreF32(rangeAddr, kb.C2, sg)
			kb.StoreU32(rangeAddr, kb.C3, kb.C0)

			kb.StoreU32(hdrAddr, kb.C0, totHits)
			kb.StoreU32(hdrAddr, kb.C1, kb.C0)
			kb.StoreU32(hdrAddr, kb.C2, dynT)
			kb.StoreU32(hdrAddr, kb.C3, missCnt, ir.MemSystemScope)

			c160 := kb.U32(160)
			c9 := kb.U32(9)
			kb.StoreU32(hdrAddr, kb.C4, c160)
			kb.StoreU32(hdrAddr, kb.C5, totHits)
			kb.StoreU32(hdrAddr, kb.C6, kb.C1)
			kb.StoreU32(hdrAddr, kb.C7, c160)
			kb.StoreU32(hdrAddr, kb.C8, kb.C0)
			kb.StoreU32(hdrAddr, c9, kb.C1)

			kb.StoreU32(outAddr, kb.C1, missCnt, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.C2, totHits, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.C3, kb.C0, ir.MemSystemScope)
		})
	}

	kb.WorkgroupBarrier()

	// Step 2.5: Scatter HitPlan/UniqPlan, HitReduce, RouteOut.Misses, and IndirectWait header.
	nextSeq := kb.LoadShared(smemNextSeq, kb.C0)
	kb.If(kb.IEq(lid, kb.C0), func() {
		missCntC := kb.LoadLocal(vMissCnt)
		kb.IfElse(kb.LogAnd(isIndirect, kb.INeU64(winSeqAddr, cZero64)), func() {
			kb.StoreU32(hdrAddr, kb.U32(10), kb.LoadU32(winSeqAddr, kb.C0, ir.MemSystemScope))
		}, func() {
			kb.StoreU32(hdrAddr, kb.U32(10), nextSeq)
		})
		gxWait := kb.Select(kb.IEq(missCntC, kb.C0), kb.C0, kb.C1)
		kb.StoreU32(hdrAddr, kb.U32(12), gxWait)
		kb.StoreU32(hdrAddr, kb.U32(13), kb.C1)
		kb.StoreU32(hdrAddr, kb.U32(14), kb.C1)
	})

	kb.ForU32(lid, totalSlots, cLocalX, func(i ir.Val) {
		isHit := kb.INe(kb.LoadShared(smemIsHit, i), kb.C0)
		wt := kb.LoadShared(smemTopWt, i)
		t := kb.LoadShared(smemTokIdx, i)
		slot := kb.LoadShared(smemHitIdx, i)

		kb.IfElse(isHit, func() {
			if isSingle {
				bdaG := kb.LoadShared(smemBDAG, i)
				bdaU := kb.LoadShared(smemBDAU, i)
				bdaD := kb.LoadShared(smemBDAD, i)
				p64 := kb.Shl(slot, kb.C2)
				p32 := kb.Shl(slot, kb.C3)
				kb.StoreU64(planAddr, p64, bdaG)
				kb.StoreU64(planAddr, kb.IAdd(p64, kb.C1), bdaU)
				kb.StoreU64(planAddr, kb.IAdd(p64, kb.C2), bdaD)
				kb.StoreF32(planAddr, kb.IAdd(p32, kb.C6), wt)
				kb.StoreU32(planAddr, kb.IAdd(p32, kb.C7), t)
			} else {
				r32 := kb.Shl(slot, kb.C1)
				kb.StoreU32(redAddr, r32, slot)
				kb.StoreF32(redAddr, kb.IAdd(r32, kb.C1), wt)

				u := kb.LoadShared(smemUniqIdx, i)
				c := kb.LoadShared(smemSubIdx, i)
				u32 := kb.Shl(u, kb.C4)
				kb.StoreU32(planAddr, kb.IAdd(u32, kb.IAdd(kb.C8, c)), t)
				kb.StoreU32(planAddr, kb.IAdd(u32, kb.IAdd(c12, c)), slot)

				kb.If(kb.IEq(c, kb.C0), func() {
					bdaG := kb.LoadShared(smemBDAG, i)
					bdaU := kb.LoadShared(smemBDAU, i)
					bdaD := kb.LoadShared(smemBDAD, i)
					cnt := kb.LoadShared(smemUCnt, u)
					u64 := kb.Shl(u, kb.C3)
					kb.StoreU64(planAddr, u64, bdaG)
					kb.StoreU64(planAddr, kb.IAdd(u64, kb.C1), bdaU)
					kb.StoreU64(planAddr, kb.IAdd(u64, kb.C2), bdaD)
					kb.StoreU32(planAddr, kb.IAdd(u32, kb.C6), cnt)
					kb.ForU32(cnt, kb.C4, kb.C1, func(j ir.Val) {
						kb.StoreU32(planAddr, kb.IAdd(u32, kb.IAdd(kb.C8, j)), t)
						kb.StoreU32(planAddr, kb.IAdd(u32, kb.IAdd(c12, j)), slot)
					})
				})
			}
		}, func() {
			eid := kb.LoadShared(smemTopID, i)
			mBase := kb.IAdd(c84, kb.Shl(slot, kb.C2))
			kb.StoreU32(outAddr, mBase, eid, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.IAdd(mBase, kb.C1), t, ir.MemSystemScope)
			kb.StoreU32(outAddr, kb.IAdd(mBase, kb.C2), kb.F32ToU32Bits(wt), ir.MemSystemScope)
			kb.MemoryBarrier()
			atomicPutWait(kb.IAdd(mBase, kb.C3), nextSeq)
		})
	})

	// Step 2.6: Copy X[t] -> XHost[t] if both XAddr!=0 && XHostAddr!=0 and token has misses.
	xAddr := kb.ArgU64(10)
	xHostAddr := kb.ArgU64(11)
	kb.If(kb.LogAnd(kb.INeU64(xAddr, cZero64), kb.INeU64(xHostAddr, cZero64)), func() {
		c640 := kb.U32(640)
		kb.ForU32(kb.C0, dynT, kb.C1, func(t ir.Val) {
			kb.If(kb.INe(kb.LoadShared(smemHasMiss, t), kb.C0), func() {
				rowBase := kb.IMul(t, c640)
				kb.ForU32(lid, c640, cLocalX, func(v ir.Val) {
					idx := kb.IAdd(rowBase, v)
					kb.StoreVec4F32(xHostAddr, idx, kb.LoadVec4F32(xAddr, idx), ir.MemSystemScope)
				})
			})
		})
	})

	// Step 3: Non-posted PCIe fence + Doorbell (ReadySeq++ / Sparse / FastPacked).
	c64 := kb.U32(64)
	c11u := kb.U32(11)

	ringDoorbell := func() {
		missCnt := kb.LoadLocal(vMissCnt)
		kb.IfElse(kb.LogAnd(isSparse, kb.INeU64(winSeqAddr, cZero64)), func() {
			wSeq := kb.LoadShared(smemNextSeq, kb.C0)
			kb.StoreU32(winSeqAddr, kb.U32(17), missCnt, ir.MemSystemScope)
			kb.MemoryBarrier()
			packed := kb.BitOr(kb.Shl(wSeq, kb.C8), layerTag)
			_ = kb.AtomicExchangeGlobalU32(winSeqAddr, kb.C16, packed, ir.MemSystemScope)
		}, func() {
			kb.IfElse(kb.LogAnd(isFastPacked, kb.INeU64(winSeqAddr, cZero64)), func() {
				wSeq := kb.LoadShared(smemNextSeq, kb.C0)
				fastIdx := kb.Shl(kb.IAdd(layerTag, kb.C2), kb.C4)
				packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.BitAnd(missCnt, c0xFF))
				_ = kb.AtomicExchangeGlobalU32(winSeqAddr, fastIdx, packed, ir.MemSystemScope)
			}, func() {
				_ = kb.AtomicAddGlobalU32(outAddr, kb.C0, kb.C1, ir.MemSystemScope)
			})
		})
	}

	missCntF := kb.LoadU32(hdrAddr, kb.C3, ir.MemDeviceScope)
	hasMissF := kb.INe(missCntF, kb.C0)
	zeroDyn := kb.Select(kb.UGt(missCntF, kb.U32(1000000)), kb.C1, kb.C0)

	fenceRouteOutLines := func() {
		endWords := kb.IAdd(kb.C4, numPairs)
		nLines := kb.Shr(kb.IAdd(endWords, kb.U32(15)), kb.C4)
		kb.If(kb.ULt(lid, nLines), func() {
			fIdx := kb.Select(kb.IEq(lid, kb.C0), kb.C1, kb.Shl(lid, kb.C4))
			rDummy := kb.AtomicOrGlobalU32(outAddr, fIdx, zeroDyn, ir.MemSystemScope)
			kb.StoreLocal(vTotHits, kb.BitOr(kb.LoadLocal(vTotHits), rDummy))
		})
	}

	sparseOrFastNoMiss := kb.LogAnd(useWinSeqDirect, kb.IEq(missCntF, kb.C0))
	kb.IfElse(sparseOrFastNoMiss, func() {
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.IfElse(isFastPacked, func() {
				wSeq := kb.LoadShared(smemNextSeq, kb.C0)
				fastIdx := kb.Shl(kb.IAdd(layerTag, kb.C2), kb.C4)
				_ = kb.AtomicExchangeGlobalU32(winSeqAddr, fastIdx, kb.Shl(wSeq, kb.C8), ir.MemSystemScope)
			}, func() {
				kb.If(isLastLayer, func() {
					kb.MemoryBarrier()
					wSeq := kb.LoadShared(smemNextSeq, kb.C0)
					packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.U32(48))
					_ = kb.AtomicExchangeGlobalU32(winSeqAddr, kb.C16, packed, ir.MemSystemScope)
				})
			})
		})
	}, func() {
		fastNoMiss := kb.LogAnd(kb.IEq(missCntF, kb.C0), kb.ULt(numPairs, kb.U32(33)))
		kb.IfElse(fastNoMiss, func() {
			kb.If(kb.IEq(subID, kb.C0), func() {
				kb.MemoryBarrier()
				fenceRouteOutLines()
				fSub := kb.SubgroupUAdd(kb.LoadLocal(vTotHits))
				kb.SubgroupBarrier()
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreU32(hdrAddr, c11u, fSub)
					ringDoorbell()
				})
			})
		}, func() {
			kb.MemoryBarrier()
			kb.WorkgroupBarrier()
			fenceRouteOutLines()

			kb.If(kb.ULt(lane, kb.C4), func() {
				kb.If(kb.LogAnd(hasMissF, kb.INeU64(xHostAddr, cZero64)), func() {
					chanIdx := kb.IAdd(kb.Shl(subID, kb.C2), lane)
					xDummy := kb.AtomicOrGlobalU32(xHostAddr, kb.IMul(chanIdx, c64), zeroDyn, ir.MemSystemScope)
					kb.StoreLocal(vTotHits, kb.BitOr(kb.LoadLocal(vTotHits), xDummy))
				})
			})
			fSub := kb.SubgroupUAdd(kb.LoadLocal(vTotHits))
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemTopID, subID, fSub)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				agg := kb.LoadShared(smemTopID, kb.C0)
				for w := uint32(1); w < numWaves; w++ {
					agg = kb.BitOr(agg, kb.LoadShared(smemTopID, kb.U32(w)))
				}
				kb.StoreU32(hdrAddr, c11u, agg)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				ringDoorbell()
			})
		})
	})

	return kb.Build()
}

// WaitCPUMissPushConst is the 16-byte kernarg block for WaitCPUMissSpec.
type WaitCPUMissPushConst struct {
	DoneSeqAddr uint64 // HOST_CACHED SysRAM per-layer cpuDoneSeq[layer] (64B-aligned slot)
	MoEHdrAddr  uint64 // DEVICE_LOCAL MegaMoEHeader (reads wantSeq = u32[10])
}

// WaitCPUMissSpec polls DoneSeqAddr via non-clobbering PCIe CAS(expected=wantSeq, desired=wantSeq) until seen >= wantSeq,
// with s_sleep(4) backoff and a finite iteration cap as a safety valve against infinite GPU spins,
// then acknowledges exit on doneU32[16] (+64B) via AtomicExchange.
// Grid = Indirect({0|1, 1, 1}), localX = 1.
func WaitCPUMissSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.SLoadB64(2, 0, 0)         // s[2:3] = DoneSeqAddr
	a.SLoadB64(4, 0, 8)         // s[4:5] = MoEHdrAddr
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0)) // v0 = byte offset 0
	a.GlobalLoadB32Ex(1, 0, 4, 40, rdna4.THDefault, rdna4.ScopeDEV) // v1 = wantSeq (hdr[10])
	a.SWaitLoadCnt(0)
	a.VMovB32(2, rdna4.VReg(1)) // v[2:3] = {wantSeq, wantSeq} for non-clobbering CAS
	a.VMovB32(3, rdna4.VReg(1))
	a.SMovB32Lit(6, 0x01000000) // iteration cap (~16.7M polls with s_sleep 4)
	a.Label("poll")
	a.GlobalAtomicCmpSwapB32(4, 0, 2, 2, 0, true, rdna4.ScopeSYS) // v4 = seen
	a.SWaitLoadCnt(0)
	a.VCmpLtU32(rdna4.VReg(4), 1) // vcc_lo = (seen < wantSeq)
	a.SCBranchVccZ("done")
	a.SSubCoU32(6, 6, rdna4.SImm(1))
	a.SCmpEqU32(6, rdna4.SImm(0))
	a.SCBranchSCC1("done")
	a.SSleep(4)
	a.SBranch("poll")
	a.Label("done")
	a.SWaitLoadCnt(0)
	a.SWaitStoreCnt(0)
	a.GlobalAtomicSwapB32(5, 0, 4, 2, 64, true, rdna4.ScopeSYS) // v5 = ackPrev (doneU32[16])
	a.SWaitLoadCnt(0)
	a.VXorB32(5, rdna4.VReg(4), 5) // v5 = seen ^ ackPrev
	a.GlobalStoreB32(0, 5, 4, 60)  // hdr[15] = seen ^ ackPrev
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic("WaitCPUMissSpec: " + err.Error())
	}
	return rdna4.KernelSpec{
		Name:        "WaitCPUMiss",
		VGPRCount:   8,
		SGPRCount:   16,
		KernargSize: 16,
		MaxWGSize:   1,
		Code:        code,
		KernargFields: []rdna4.KernargField{
			{Offset: 0, Size: 8, Kind: 1},
			{Offset: 8, Size: 8, Kind: 1},
		},
	}
}

// =========================================================================
// Resident Megakernel Global Barrier & MegaQSAHCSpec
// =========================================================================

// MegaLayerPushConst is the 24-byte kernarg block for Resident Megakernel dispatches.
type MegaLayerPushConst struct {
	DescAddr uint64 // off 0
	BarAddr  uint64 // off 8
	NumWGs   uint32 // off 16
	Flags    uint32 // off 20
}

// Bit flags in MegaGDNDesc.LayerFlags / MegaQSAHCDesc.LayerFlags / MegaLayerPushConst.Flags.
const (
	MegaFlagHasPrev    uint32 = 1 << 0
	MegaFlagCopyR      uint32 = 1 << 1
	MegaFlagCommitMode uint32 = 1 << 2
	MegaFlagAddCPUMiss uint32 = 1 << 3
	MegaFlagWriteHostX uint32 = 1 << 4
	MegaFlagWithInj    uint32 = 1 << 5
)

// MegaGDNDesc is the 368-byte (46 x u64) GPU-resident descriptor for GDN layers.
type MegaGDNDesc struct {
	RAddr            uint64
	RHostAddr        uint64
	XNAddr           uint64
	LoAddr           uint64
	XAddr            uint64
	XHostAddr        uint64
	PrevOutAddr      uint64
	PrevInjAddr      uint64
	CPUMissAddr      uint64
	QKVInAddr        uint64
	QKVOutAddr       uint64
	ZAddr            uint64
	AlphaAddr        uint64
	BetaAddr         uint64
	GDNOutAddr       uint64
	RouterAddr       uint64
	ShGateDotAddr    uint64
	ShHidAddr        uint64
	ESPFlagAddr      uint64
	HCAttnNorm       uint64
	HCAttnDown       uint64
	HCAttnUp         uint64
	HCAttnInj        uint64
	AttnQKV          uint64
	AttnGate         uint64
	SSMAlpha         uint64
	SSMBeta          uint64
	SSMConv1D        uint64
	SSMDtBias        uint64
	SSMA             uint64
	SSMNorm          uint64
	SSMOut           uint64
	GDNHistAddr      uint64
	GDNStateAddr     uint64
	GDNWorkStateAddr uint64
	GDNLogAddr       uint64
	HCFFNNorm        uint64
	HCFFNDown        uint64
	HCFFNUp          uint64
	HCFFNInj         uint64
	FFNGateInp       uint64
	FFNGateInpShexp  uint64
	FFNGateShexp     uint64
	FFNUpShexp       uint64
	ESPDirAddr       uint64
	ESPScaleBits     uint32
	LayerFlags       uint32
}

// MegaQSAHCDesc is the 176-byte (22 x u64) descriptor for MegaQSAHCSpec.
type MegaQSAHCDesc struct {
	RAddr           uint64
	XNAddr          uint64
	LoAddr          uint64
	XAddr           uint64
	XHostAddr       uint64
	PrevOutAddr     uint64
	PrevInjAddr     uint64
	CPUMissAddr     uint64
	ESPFlagAddr     uint64
	ESPDirAddr      uint64
	HCNorm          uint64
	HCDown          uint64
	HCUp            uint64
	HCInj           uint64
	RouterAddr      uint64
	ShGateDotAddr   uint64
	ShHidAddr       uint64
	FFNGateInp      uint64
	FFNGateInpShexp uint64
	FFNGateShexp    uint64
	FFNUpShexp      uint64
	ESPScaleBits    uint32
	LayerFlags      uint32
}

// GlobalBarrierState manages a lock-free sense-reversing device-wide barrier across NumWGs resident workgroups.
// barBuf[0]: arrival counter; barBuf[1]: monotonically increasing generation counter.
type GlobalBarrierState struct {
	KB        *KB
	BarAddr   ir.Val
	NumWGs    ir.Val
	LIdx      ir.Val
	GenShared ir.SharedArray
}

func DeclareGlobalBarrier(kb *KB) *GlobalBarrierState {
	return &GlobalBarrierState{
		KB:        kb,
		GenShared: kb.DeclareSharedU32(1),
	}
}

func (g *GlobalBarrierState) Init(barAddr, numWGs, lIdx ir.Val) {
	kb := g.KB
	g.BarAddr = barAddr
	g.NumWGs = numWGs
	g.LIdx = lIdx
	kb.If(kb.IEq(lIdx, kb.C0), func() {
		initGen := kb.LoadU32(barAddr, kb.C1, ir.MemDeviceScope)
		kb.StoreShared(g.GenShared, kb.C0, initGen)
	})
	kb.WorkgroupBarrier()
}

func (g *GlobalBarrierState) Sync() {
	kb := g.KB
	kb.MemoryBarrier()
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(g.LIdx, kb.C0), func() {
		curGen := kb.LoadShared(g.GenShared, kb.C0)
		nextGen := kb.IAdd(curGen, kb.C1)
		kb.StoreShared(g.GenShared, kb.C0, nextGen)

		old := kb.AtomicAddGlobalU32(g.BarAddr, kb.C0, kb.C1, ir.MemDeviceScope)
		lastIdx := kb.ISub(g.NumWGs, kb.C1)

		kb.IfElse(kb.IEq(old, lastIdx), func() {
			_ = kb.AtomicExchangeGlobalU32(g.BarAddr, kb.C0, kb.C0, ir.MemDeviceScope)
			_ = kb.AtomicExchangeGlobalU32(g.BarAddr, kb.C1, nextGen, ir.MemDeviceScope)
		}, func() {
			kb.While(func() ir.Val {
				seen := kb.LoadU32(g.BarAddr, kb.C1, ir.MemDeviceScope)
				return kb.INe(seen, nextGen)
			}, func() {
				kb.ForU32(kb.C0, kb.C16, kb.C1, func(_ ir.Val) {})
			})
		})
	})

	kb.WorkgroupBarrier()
	kb.MemoryBarrier()
}

func emitMegaHCWriteNorm(kb *KB, rAddr, xnAddr, nwAddr, prevOutAddr, prevInjAddr, espDirAddr, espFlagAddr, espScale, hasPrev ir.Val, batchT int, wg, lid, subID, lane ir.Val, smemF32 ir.SharedArray) {
	cStreams := kb.U32(uint32(4 * batchT))
	kb.If(kb.ULt(wg, cStreams), func() {
		tok := kb.Shr(wg, kb.C2)
		c := kb.BitAnd(wg, kb.C3)

		cD := kb.U32(2560)
		c128 := kb.U32(128)
		cHCD := kb.U32(10240)
		cf2 := kb.F32(2.0)
		cfD := kb.F32(2560.0)
		cfEps := kb.F32(1e-6)

		nwOff := kb.IMul(c, cD)
		tokROff := kb.IAdd(kb.IMul(tok, cHCD), nwOff)
		tokPOff := kb.IMul(tok, cD)
		tokInjIdx := kb.IAdd(kb.Shl(tok, kb.C2), c)

		wgSum := func(val ir.Val) ir.Val {
			s := kb.SubgroupFAdd(val)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemF32, subID, s) })
			kb.WorkgroupBarrier()
			tot := kb.FAdd(
				kb.FAdd(kb.LoadShared(smemF32, kb.C0), kb.LoadShared(smemF32, kb.C1)),
				kb.FAdd(kb.LoadShared(smemF32, kb.C2), kb.LoadShared(smemF32, kb.C3)),
			)
			kb.WorkgroupBarrier()
			return tot
		}

		kb.If(kb.INe(hasPrev, kb.C0), func() {
			inj := kb.LoadF32(prevInjAddr, tokInjIdx, ir.MemDeviceScope)
			sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
			kb.ForU32(lid, cD, c128, func(d ir.Val) {
				idx := kb.IAdd(tokROff, d)
				rv := kb.LoadF32(rAddr, idx, ir.MemDeviceScope)
				pv := kb.LoadF32(prevOutAddr, kb.IAdd(tokPOff, d), ir.MemDeviceScope)
				kb.StoreF32(rAddr, idx, kb.FMA(pv, sc, rv), ir.MemDeviceScope)
			})
		})

		kb.If(kb.INe(kb.F32ToU32Bits(espScale), kb.C0), func() {
			espFlag := kb.LoadU32(espFlagAddr, kb.C0)
			kb.If(kb.INe(espFlag, kb.C0), func() {
				partDot := kb.ForU32Accum(lid, cD, c128, kb.CF0, func(d, acc ir.Val) ir.Val {
					return kb.FMA(kb.LoadF32(rAddr, kb.IAdd(tokROff, d), ir.MemDeviceScope), kb.LoadF32(espDirAddr, d), acc)
				})
				dot := wgSum(partDot)
				coeff := kb.Select(kb.IEq(espFlag, kb.C2), kb.FSub(kb.CF0, espScale), kb.FMul(espScale, dot))
				kb.ForU32(lid, cD, c128, func(d ir.Val) {
					idx := kb.IAdd(tokROff, d)
					rv := kb.LoadF32(rAddr, idx, ir.MemDeviceScope)
					vv := kb.LoadF32(espDirAddr, d)
					kb.StoreF32(rAddr, idx, kb.FSub(rv, kb.FMul(coeff, vv)), ir.MemDeviceScope)
				})
			})
		})

		partSq := kb.ForU32Accum(lid, cD, c128, kb.CF0, func(d, acc ir.Val) ir.Val {
			rv := kb.LoadF32(rAddr, kb.IAdd(tokROff, d), ir.MemDeviceScope)
			return kb.FMA(rv, rv, acc)
		})
		sumSq := wgSum(partSq)
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cfD), cfEps)))
		kb.ForU32(lid, cD, c128, func(d ir.Val) {
			idx := kb.IAdd(tokROff, d)
			rv := kb.LoadF32(rAddr, idx, ir.MemDeviceScope)
			wv := kb.LoadF32(nwAddr, kb.IAdd(nwOff, d))
			kb.StoreF32(xnAddr, idx, kb.FMul(kb.FMul(rv, wv), rs), ir.MemDeviceScope)
		})
	})
}

func emitMegaQ8SmallRows(kb *KB, wAddr, xAddr, yAddr ir.Val, rows, cols uint32, batchT int, wg, lid, subID, lane ir.Val, smemF32 ir.SharedArray, postSiLUDiv4 bool) {
	rowsPerWG := 2
	if batchT >= 2 && rows%4 == 0 {
		rowsPerWG = 4
	}
	activeWGs := rows / uint32(rowsPerWG)
	cActiveWGs := kb.U32(activeWGs)
	c24 := kb.U32(24)
	nb := kb.U32(cols / 32)
	colsV4 := kb.U32(cols / 4)
	rowBytes := kb.U64(uint64(cols/32) * 34)
	scaleBytes := kb.U64(uint64(cols/32) * 2)

	bStart := kb.Shr(lid, kb.C3)
	wInBlk := kb.BitAnd(lid, kb.C7)

	kb.If(kb.ULt(wg, cActiveWGs), func() {
		scBases := make([]ir.Val, rowsPerWG)
		qsBases := make([]ir.Val, rowsPerWG)
		rowIDs := make([]ir.Val, rowsPerWG)
		for r := 0; r < rowsPerWG; r++ {
			row := wg
			if r > 0 {
				row = kb.IAdd(wg, kb.U32(uint32(r)*activeWGs))
			}
			rowIDs[r] = row
			rb := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scBases[r] = rb
			qsBases[r] = kb.IAddU64(rb, scaleBytes)
		}

		initAccs := make([]ir.Val, rowsPerWG*batchT)
		for i := range initAccs {
			initAccs[i] = kb.CF0
		}
		partials := kb.ForU32AccumN(bStart, nb, kb.C16, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			x0 := make([]ir.Val, batchT)
			x1 := make([]ir.Val, batchT)
			x2 := make([]ir.Val, batchT)
			x3 := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx, ir.MemDeviceScope)
				x0[t], x1[t], x2[t], x3[t] = kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
			}

			out := make([]ir.Val, rowsPerWG*batchT)
			for r := 0; r < rowsPerWG; r++ {
				d := kb.UnpackFP16Low(kb.LoadU16(scBases[r], b))
				qWord := kb.LoadU32(qsBases[r], idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))
				for t := 0; t < batchT; t++ {
					bs := kb.FMul(q0, x0[t])
					bs = kb.FMA(q1, x1[t], bs)
					bs = kb.FMA(q2, x2[t], bs)
					bs = kb.FMA(q3, x3[t], bs)
					out[r*batchT+t] = kb.FMA(d, bs, accs[r*batchT+t])
				}
			}
			return out
		})

		for r := 0; r < rowsPerWG; r++ {
			for t := 0; t < batchT; t++ {
				subS := kb.SubgroupFAdd(partials[r*batchT+t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemF32, kb.IAdd(kb.U32(uint32(t*4)), subID), subS)
				})
			}
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				for t := 0; t < batchT; t++ {
					base := uint32(t * 4)
					tot := kb.FAdd(
						kb.FAdd(kb.LoadShared(smemF32, kb.U32(base)), kb.LoadShared(smemF32, kb.U32(base+1))),
						kb.FAdd(kb.LoadShared(smemF32, kb.U32(base+2)), kb.LoadShared(smemF32, kb.U32(base+3))),
					)
					if postSiLUDiv4 {
						tot = kb.SiLU(kb.FMul(tot, kb.CFQuarter))
					}
					yIdx := rowIDs[r]
					if t > 0 {
						yIdx = kb.IAdd(yIdx, kb.U32(uint32(t)*rows))
					}
					kb.StoreF32(yAddr, yIdx, tot, ir.MemDeviceScope)
				}
			})
			kb.WorkgroupBarrier()
		}
	})
}

func emitMegaBF16MatVec(kb *KB, wAddr, xAddr, yAddr ir.Val, rows, cols uint32, batchT int, wg, wgStart, wgCount, lid, subID, lane ir.Val, smemF32 ir.SharedArray) {
	cRows := kb.U32(rows)
	colsV4 := kb.U32(cols / 4)
	rowBytes := kb.U64(uint64(cols) * 2)
	c128 := kb.U32(128)

	relWG := kb.ISub(wg, wgStart)
	kb.If(kb.LogAnd(kb.UGe(wg, wgStart), kb.ULt(relWG, wgCount)), func() {
		kb.ForU32(relWG, cRows, wgCount, func(row ir.Val) {
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			initAccs := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				initAccs[t] = kb.CF0
			}
			partials := kb.ForU32AccumN(lid, colsV4, c128, initAccs, func(v4Idx ir.Val, accs []ir.Val) []ir.Val {
				wIdx := kb.Shl(v4Idx, kb.C1)
				w01 := kb.LoadU32(rowBase, wIdx)
				w23 := kb.LoadU32(rowBase, kb.IAdd(wIdx, kb.C1))
				f0 := kb.UnpackBF16Low(w01)
				f1 := kb.UnpackBF16High(w01)
				f2 := kb.UnpackBF16Low(w23)
				f3 := kb.UnpackBF16High(w23)
				out := make([]ir.Val, batchT)
				for t := 0; t < batchT; t++ {
					xIdx := v4Idx
					if t > 0 {
						xIdx = kb.IAdd(v4Idx, kb.IMul(kb.U32(uint32(t)), colsV4))
					}
					xv := kb.LoadVec4F32(xAddr, xIdx, ir.MemDeviceScope)
					a := kb.FMA(f0, kb.Extract(xv, 0), accs[t])
					a = kb.FMA(f1, kb.Extract(xv, 1), a)
					a = kb.FMA(f2, kb.Extract(xv, 2), a)
					out[t] = kb.FMA(f3, kb.Extract(xv, 3), a)
				}
				return out
			})
			for t := 0; t < batchT; t++ {
				subS := kb.SubgroupFAdd(partials[t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemF32, kb.IAdd(kb.U32(uint32(t*4)), subID), subS)
				})
			}
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				for t := 0; t < batchT; t++ {
					base := uint32(t * 4)
					tot := kb.FAdd(
						kb.FAdd(kb.LoadShared(smemF32, kb.U32(base)), kb.LoadShared(smemF32, kb.U32(base+1))),
						kb.FAdd(kb.LoadShared(smemF32, kb.U32(base+2)), kb.LoadShared(smemF32, kb.U32(base+3))),
					)
					yIdx := row
					if t > 0 {
						yIdx = kb.IAdd(row, kb.U32(uint32(t)*rows))
					}
					kb.StoreF32(yAddr, yIdx, tot, ir.MemDeviceScope)
				}
			})
			kb.WorkgroupBarrier()
		})
	})
}

func emitMegaHCUpMixLDS(kb *KB, wUpAddr, loAddr, xnAddr, xAddr, xHostAddr ir.Val, writeHostX bool, batchT int, wg, numWGs, lid, subID, lane ir.Val, smemV4 ir.SharedArray, vMix []ir.LocalVar) {
	const D = 2560
	const K = 320
	cD := kb.U32(D)
	c24 := kb.U32(24)
	c128 := kb.U32(128)
	nb := kb.U32(K / 32)
	colsV4 := kb.U32(K / 4)
	totalLoV4 := kb.U32(uint32(batchT * (K / 4)))
	rowBytes := kb.U64(uint64(K/32) * 34)
	scaleBytes := kb.U64(uint64(K/32) * 2)

	kb.ForU32(lid, totalLoV4, c128, func(i ir.Val) {
		kb.StoreShared(smemV4, i, kb.LoadVec4F32(loAddr, i, ir.MemDeviceScope))
	})
	kb.WorkgroupBarrier()

	bLane := kb.Shr(lane, kb.C3)
	wInBlk := kb.BitAnd(lane, kb.C7)
	startD := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	kb.ForU32(startD, cD, stride, func(d ir.Val) {
		for t := 0; t < batchT; t++ {
			kb.StoreLocal(vMix[t], kb.CF0)
		}
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(c ir.Val) {
			row := kb.IAdd(kb.IMul(c, cD), d)
			rb := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			qsB := kb.IAddU64(rb, scaleBytes)

			initAccs := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				initAccs[t] = kb.CF0
			}
			partials := kb.ForU32AccumN(bLane, nb, kb.C4, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
				sc := kb.UnpackFP16Low(kb.LoadU16(rb, b))
				idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
				qWord := kb.LoadU32(qsB, idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))
				out := make([]ir.Val, batchT)
				for t := 0; t < batchT; t++ {
					xIdx := idx
					if t > 0 {
						xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), colsV4))
					}
					xv := kb.LoadShared(smemV4, xIdx)
					bs := kb.FMul(q0, kb.Extract(xv, 0))
					bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
					bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
					bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
					out[t] = kb.FMA(sc, bs, accs[t])
				}
				return out
			})
			for t := 0; t < batchT; t++ {
				upVal := kb.SubgroupFAdd(partials[t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					xnIdx := kb.IAdd(kb.U32(uint32(t)*10240), row)
					xnVal := kb.LoadF32(xnAddr, xnIdx, ir.MemDeviceScope)
					kb.StoreLocal(vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), kb.LoadLocal(vMix[t])))
				})
			}
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				xIdx := d
				if t > 0 {
					xIdx = kb.IAdd(d, kb.U32(uint32(t)*D))
				}
				res := kb.FMul(kb.LoadLocal(vMix[t]), kb.CFQuarter)
				kb.StoreF32(xAddr, xIdx, res, ir.MemDeviceScope)
				if writeHostX {
					kb.StoreF32(xHostAddr, xIdx, res, ir.MemSystemScope)
				}
			}
		})
	})
}

func emitMegaRouterAndSharedTiled(kb *KB, xAddr, wRouterAddr, routerOutAddr, wShDotAddr, shDotOutAddr, wShGateAddr, wShUpAddr, shHidOutAddr ir.Val, batchT int, wg, lid, subID, lane ir.Val, smemV4 ir.SharedArray, vShAcc []ir.LocalVar) {
	const D = 2560
	c10 := kb.U32(10)
	c24 := kb.U32(24)
	c63 := kb.U32(63)
	c128 := kb.U32(128)
	c192 := kb.U32(192)
	colsV4 := kb.U32(D / 4)
	tileV4Total := kb.U32(uint32(batchT * 64))
	rowBytesF32 := kb.U64(uint64(D) * 4)
	rowBytesQ8 := kb.U64(uint64(D/32) * 34)
	scaleBytesQ8 := kb.U64(uint64(D/32) * 2)

	loadTileX := func(tileBaseV4 ir.Val) {
		kb.ForU32(lid, tileV4Total, c128, func(idx ir.Val) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreShared(smemV4, idx, kb.LoadVec4F32(xAddr, gIdx, ir.MemDeviceScope))
		})
		kb.WorkgroupBarrier()
	}

	kb.IfElse(kb.ULt(wg, c128), func() {
		row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
		wRow := kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), rowBytesF32))
		isShWave := kb.IEq(row, kb.C0)

		for t := 0; t < batchT; t++ {
			kb.StoreLocal(vShAcc[t], kb.CF0)
		}
		initAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(kb.C0, c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
			tileBaseV4 := kb.Shl(tile, kb.C6)
			loadTileX(tileBaseV4)

			curAccs := make([]ir.Val, batchT)
			copy(curAccs, accs)
			for half := uint32(0); half < 2; half++ {
				locV4 := lane
				if half == 1 {
					locV4 = kb.IAdd(lane, kb.C32)
				}
				wv := kb.LoadVec4F32(wRow, kb.IAdd(tileBaseV4, locV4))
				f0, f1, f2, f3 := kb.Extract(wv, 0), kb.Extract(wv, 1), kb.Extract(wv, 2), kb.Extract(wv, 3)

				for t := 0; t < batchT; t++ {
					sIdx := locV4
					if t > 0 {
						sIdx = kb.IAdd(locV4, kb.U32(uint32(t*64)))
					}
					xv := kb.LoadShared(smemV4, sIdx)
					a := kb.FMA(f0, kb.Extract(xv, 0), curAccs[t])
					a = kb.FMA(f1, kb.Extract(xv, 1), a)
					a = kb.FMA(f2, kb.Extract(xv, 2), a)
					curAccs[t] = kb.FMA(f3, kb.Extract(xv, 3), a)
				}
				kb.If(isShWave, func() {
					wsh := kb.LoadVec4F32(wShDotAddr, kb.IAdd(tileBaseV4, locV4))
					s0, s1, s2, s3 := kb.Extract(wsh, 0), kb.Extract(wsh, 1), kb.Extract(wsh, 2), kb.Extract(wsh, 3)
					for t := 0; t < batchT; t++ {
						sIdx := locV4
						if t > 0 {
							sIdx = kb.IAdd(locV4, kb.U32(uint32(t*64)))
						}
						xv := kb.LoadShared(smemV4, sIdx)
						a := kb.FMA(s0, kb.Extract(xv, 0), kb.LoadLocal(vShAcc[t]))
						a = kb.FMA(s1, kb.Extract(xv, 1), a)
						a = kb.FMA(s2, kb.Extract(xv, 2), a)
						kb.StoreLocal(vShAcc[t], kb.FMA(s3, kb.Extract(xv, 3), a))
					}
				})
			}
			kb.WorkgroupBarrier()
			return curAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.U32(uint32(t)*512))
				}
				kb.StoreF32(routerOutAddr, yIdx, sum)
			})
		}
		kb.If(isShWave, func() {
			for t := 0; t < batchT; t++ {
				sum := kb.SubgroupFAdd(kb.LoadLocal(vShAcc[t]))
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(shDotOutAddr, kb.U32(uint32(t)), sum)
				})
			}
		})
	}, func() {
		kb.If(kb.ULt(wg, c192), func() {
			relWG := kb.ISub(wg, c128)
			wgRowBase := kb.IMul(relWG, c10)
			r0 := kb.IAdd(wgRowBase, subID)
			r1 := kb.IAdd(r0, kb.C4)
			r2 := kb.IAdd(r0, kb.C8)
			hasR2 := kb.ULt(subID, kb.C2)

			makeQ8Pair := func(row ir.Val) (ir.Val, ir.Val, ir.Val, ir.Val) {
				rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
				gB := kb.IAddU64(wShGateAddr, rOff)
				uB := kb.IAddU64(wShUpAddr, rOff)
				return gB, kb.IAddU64(gB, scaleBytesQ8), uB, kb.IAddU64(uB, scaleBytesQ8)
			}
			gSc0, gQs0, uSc0, uQs0 := makeQ8Pair(r0)
			gSc1, gQs1, uSc1, uQs1 := makeQ8Pair(r1)
			safeR2 := kb.Select(hasR2, r2, r0)
			gSc2, gQs2, uSc2, uQs2 := makeQ8Pair(safeR2)

			bLane := kb.Shr(lane, kb.C3)
			wInBlk := kb.BitAnd(lane, kb.C7)

			for i := 0; i < 2*batchT; i++ {
				kb.StoreLocal(vShAcc[i], kb.CF0)
			}
			initAccs := make([]ir.Val, 4*batchT)
			for i := range initAccs {
				initAccs[i] = kb.CF0
			}
			partials := kb.ForU32AccumN(kb.C0, c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
				tileBaseV4 := kb.Shl(tile, kb.C6)
				tileBaseB := kb.Shl(tile, kb.C3)
				loadTileX(tileBaseV4)

				cur := make([]ir.Val, 4*batchT)
				copy(cur, accs)

				for bStep := uint32(0); bStep < 2; bStep++ {
					locB := bLane
					if bStep == 1 {
						locB = kb.IAdd(bLane, kb.C4)
					}
					b := kb.IAdd(tileBaseB, locB)
					locIdx := kb.IAdd(kb.Shl(locB, kb.C3), wInBlk)
					gIdx := kb.IAdd(tileBaseV4, locIdx)

					x0 := make([]ir.Val, batchT)
					x1 := make([]ir.Val, batchT)
					x2 := make([]ir.Val, batchT)
					x3 := make([]ir.Val, batchT)
					for t := 0; t < batchT; t++ {
						sIdx := locIdx
						if t > 0 {
							sIdx = kb.IAdd(locIdx, kb.U32(uint32(t*64)))
						}
						xv := kb.LoadShared(smemV4, sIdx)
						x0[t], x1[t], x2[t], x3[t] = kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
					}

					stepRow := func(gSc, gQs, uSc, uQs ir.Val, gIn, uIn []ir.Val) ([]ir.Val, []ir.Val) {
						dg := kb.UnpackFP16Low(kb.LoadU16(gSc, b))
						du := kb.UnpackFP16Low(kb.LoadU16(uSc, b))
						gw := kb.LoadU32(gQs, gIdx)
						uw := kb.LoadU32(uQs, gIdx)
						gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
						gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
						gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
						gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, c24, kb.C8))
						uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
						uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
						uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
						uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, c24, kb.C8))

						gOut := make([]ir.Val, batchT)
						uOut := make([]ir.Val, batchT)
						for t := 0; t < batchT; t++ {
							gs := kb.FMul(gq0, x0[t])
							gs = kb.FMA(gq1, x1[t], gs)
							gs = kb.FMA(gq2, x2[t], gs)
							gs = kb.FMA(gq3, x3[t], gs)
							gOut[t] = kb.FMA(dg, gs, gIn[t])

							us := kb.FMul(uq0, x0[t])
							us = kb.FMA(uq1, x1[t], us)
							us = kb.FMA(uq2, x2[t], us)
							us = kb.FMA(uq3, x3[t], us)
							uOut[t] = kb.FMA(du, us, uIn[t])
						}
						return gOut, uOut
					}

					g0, u0 := stepRow(gSc0, gQs0, uSc0, uQs0, cur[0:batchT], cur[batchT:2*batchT])
					copy(cur[0:batchT], g0)
					copy(cur[batchT:2*batchT], u0)

					g1, u1 := stepRow(gSc1, gQs1, uSc1, uQs1, cur[2*batchT:3*batchT], cur[3*batchT:4*batchT])
					copy(cur[2*batchT:3*batchT], g1)
					copy(cur[3*batchT:4*batchT], u1)

					kb.If(hasR2, func() {
						gIn2 := make([]ir.Val, batchT)
						uIn2 := make([]ir.Val, batchT)
						for t := 0; t < batchT; t++ {
							gIn2[t] = kb.LoadLocal(vShAcc[t])
							uIn2[t] = kb.LoadLocal(vShAcc[batchT+t])
						}
						g2, u2 := stepRow(gSc2, gQs2, uSc2, uQs2, gIn2, uIn2)
						for t := 0; t < batchT; t++ {
							kb.StoreLocal(vShAcc[t], g2[t])
							kb.StoreLocal(vShAcc[batchT+t], u2[t])
						}
					})
				}
				kb.WorkgroupBarrier()
				return cur
			})

			emitWriteRow := func(row ir.Val, gParts, uParts []ir.Val) {
				for t := 0; t < batchT; t++ {
					gSum := kb.SubgroupFAdd(gParts[t])
					uSum := kb.SubgroupFAdd(uParts[t])
					kb.If(kb.IEq(lane, kb.C0), func() {
						yIdx := row
						if t > 0 {
							yIdx = kb.IAdd(row, kb.U32(uint32(t)*640))
						}
						kb.StoreF32(shHidOutAddr, yIdx, kb.FMul(kb.SiLU(gSum), uSum), ir.MemDeviceScope)
					})
				}
			}
			emitWriteRow(r0, partials[0:batchT], partials[batchT:2*batchT])
			emitWriteRow(r1, partials[2*batchT:3*batchT], partials[3*batchT:4*batchT])
			kb.If(hasR2, func() {
				g2 := make([]ir.Val, batchT)
				u2 := make([]ir.Val, batchT)
				for t := 0; t < batchT; t++ {
					g2[t] = kb.LoadLocal(vShAcc[t])
					u2[t] = kb.LoadLocal(vShAcc[batchT+t])
				}
				emitWriteRow(r2, g2, u2)
			})
		})
	})
}

// MegaQSAHCSpec fuses HC_attn Read (or HC_FFN + Router + SharedGate+Up+SwiGLU) for QSA layers & output_hc
// into ONE resident dispatch. Grid = (NumWGs, 1, 1), localX = 128.
func MegaQSAHCSpec(batchT int, withRouterShared bool) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	suffix := "HC"
	if withRouterShared {
		suffix = "FFNPrep"
	}
	kb := NewKB(fmt.Sprintf("MegaQSA_%s_B%d", suffix, batchT), localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 20})

	gbar := DeclareGlobalBarrier(kb)
	smemRed := kb.DeclareSharedF32(16)
	smemV4 := kb.DeclareSharedVec4F32(uint32(batchT * 80))

	vMix := make([]ir.LocalVar, batchT)
	for t := 0; t < batchT; t++ {
		vMix[t] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	var vShAcc []ir.LocalVar
	if withRouterShared {
		vShAcc = make([]ir.LocalVar, 2*batchT)
		for i := range vShAcc {
			vShAcc[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	descAddr := kb.ArgU64(0)
	barAddr := kb.ArgU64(1)
	numWGs := kb.ArgU32(2)
	extraFlags := kb.ArgU32(3)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	gbar.Init(barAddr, numWGs, lid)

	ldU64 := func(idx uint32) ir.Val { return kb.LoadU64(descAddr, kb.U32(idx)) }
	flags := kb.BitOr(kb.LoadU32(descAddr, kb.U32(43)), extraFlags)
	hasFlag := func(mask uint32) ir.Val {
		return kb.INe(kb.BitAnd(flags, kb.U32(mask)), kb.C0)
	}

	cTotalR := kb.U32(uint32(batchT * 10240))
	cTotalD := kb.U32(uint32(batchT * 2560))
	gThr := kb.IAdd(kb.Shl(wg, kb.C7), lid)
	gStride := kb.Shl(numWGs, kb.C7)

	if !withRouterShared {
		kb.If(hasFlag(MegaFlagCopyR), func() {
			src := ldU64(4)
			dst := ldU64(0)
			kb.ForU32(gThr, cTotalR, gStride, func(i ir.Val) {
				kb.StoreF32(dst, i, kb.LoadF32(src, i), ir.MemDeviceScope)
			})
			gbar.Sync()
		})

		kb.If(hasFlag(MegaFlagAddCPUMiss), func() {
			missAddr := ldU64(7)
			prevAddr := ldU64(5)
			kb.ForU32(gThr, cTotalD, gStride, func(i ir.Val) {
				kb.StoreF32(prevAddr, i, kb.FAdd(kb.LoadF32(prevAddr, i, ir.MemDeviceScope), kb.LoadF32(missAddr, i, ir.MemSystemScope)), ir.MemDeviceScope)
			})
			gbar.Sync()
		})
	}

	espScale := kb.U32BitsToF32(kb.LoadU32(descAddr, kb.U32(42)))
	emitMegaHCWriteNorm(kb, ldU64(0), ldU64(1), ldU64(10), ldU64(5), ldU64(6), ldU64(9), ldU64(8), espScale, kb.BitAnd(flags, kb.C1), batchT, wg, lid, subID, lane, smemRed)
	gbar.Sync()

	downWGs := kb.U32(160)
	if batchT >= 2 {
		downWGs = kb.U32(80)
	}
	emitMegaQ8SmallRows(kb, ldU64(11), ldU64(1), ldU64(2), 320, 10240, batchT, wg, lid, subID, lane, smemRed, true)
	kb.If(hasFlag(MegaFlagWithInj), func() {
		emitMegaBF16MatVec(kb, ldU64(13), ldU64(1), ldU64(6), 4, 10240, batchT, wg, downWGs, kb.C4, lid, subID, lane, smemRed)
	})
	gbar.Sync()

	emitMegaHCUpMixLDS(kb, ldU64(12), ldU64(2), ldU64(1), ldU64(3), ldU64(4), withRouterShared, batchT, wg, numWGs, lid, subID, lane, smemV4, vMix)
	if withRouterShared {
		gbar.Sync()
		emitMegaRouterAndSharedTiled(kb, ldU64(3), ldU64(17), ldU64(14), ldU64(18), ldU64(15), ldU64(19), ldU64(20), ldU64(16), batchT, wg, lid, subID, lane, smemV4, vShAcc)
		kb.MemoryBarrier()
	}

	return kb.Build()
}
