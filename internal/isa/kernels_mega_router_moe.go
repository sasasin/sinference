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

type gpuRouterPlanIRBuilder struct {
	kb       *KB
	batchT   int
	isSingle bool
	maxT     int
	localX   uint32
	numWaves uint32
	maxSlots uint32

	smemTopID    ir.SharedArray
	smemTopVal   ir.SharedArray
	smemTopWt    ir.SharedArray
	smemTokIdx   ir.SharedArray
	smemIsHit    ir.SharedArray
	smemIsGTT    ir.SharedArray
	smemAnyGTT   ir.SharedArray
	smemHitIdx   ir.SharedArray
	smemBDAG     ir.SharedArray
	smemBDAU     ir.SharedArray
	smemBDAD     ir.SharedArray
	smemShSc     ir.SharedArray
	smemHasMiss  ir.SharedArray
	smemNextSeq  ir.SharedArray
	smemHitPref  ir.SharedArray
	smemMissPref ir.SharedArray
	smemWaveTot  ir.SharedArray
	smemUCnt     ir.SharedArray
	smemUniqIdx  ir.SharedArray
	smemSubIdx   ir.SharedArray

	vTotHits   ir.LocalVar
	vNumUniq   ir.LocalVar
	vMissCnt   ir.LocalVar
	vPromoted  ir.LocalVar
	vAlready   ir.LocalVar
	vLog       [16]ir.LocalVar
	vLeader    ir.LocalVar
	vSub       ir.LocalVar
	vUCntLocal ir.LocalVar
	vIsNew     ir.LocalVar
	vHEx       ir.LocalVar
	vMEx       ir.LocalVar
	vUEx       ir.LocalVar
	vMyHit     ir.LocalVar
	vMyMiss    ir.LocalVar
	vPrevCnt   ir.LocalVar
	vUCntTmp   ir.LocalVar

	lid, lane, subID ir.Val

	routerAddr, shDotAddr, expTabAddr, planAddr ir.Val
	redAddr, rangeAddr, hdrAddr, outAddr        ir.Val
	c10, c12, cLocalX, cNumWaves                ir.Val
	c84, c128, c512, cNegInf, cZero64           ir.Val
	dynT, totalSlots, numPairs                  ir.Val
	pcFlags, winSeqAddr                         ir.Val
	isSparse, isIndirect, isFastPacked          ir.Val
	isLastLayer, layerTag, useWinSeqDirect      ir.Val
	c0xFF                                       ir.Val
}

func (b *gpuRouterPlanIRBuilder) init(batchT int) {
	isSingle := (batchT == 1)
	maxT := batchT
	localX := uint32(128)
	numWaves := uint32(4)
	switch {
	case batchT <= 0:
		maxT = 16
		localX = 256
		numWaves = 8
	case batchT == 5:
		localX = 160
		numWaves = 5
	case batchT == 6:
		localX = 192
		numWaves = 6
	case batchT == 7:
		localX = 224
		numWaves = 7
	case batchT == 8:
		localX = 256
		numWaves = 8
	}
	maxSlots := uint32(maxT * 10)
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 88}
	kb := NewKB(fmt.Sprintf("GPURouterPlan_B%d", batchT), localX, pcTypes, pcOffs)

	b.kb = kb
	b.batchT = batchT
	b.isSingle = isSingle
	b.maxT = maxT
	b.localX = localX
	b.numWaves = numWaves
	b.maxSlots = maxSlots

	b.smemTopID = kb.DeclareSharedU32(maxSlots)
	b.smemTopVal = kb.DeclareSharedF32(maxSlots)
	b.smemTopWt = kb.DeclareSharedF32(maxSlots)
	b.smemTokIdx = kb.DeclareSharedU32(maxSlots)
	b.smemIsHit = kb.DeclareSharedU32(maxSlots)
	b.smemIsGTT = kb.DeclareSharedU32(maxSlots)
	b.smemAnyGTT = kb.DeclareSharedU32(1)
	b.smemHitIdx = kb.DeclareSharedU32(maxSlots)
	b.smemBDAG = kb.DeclareSharedU64(maxSlots)
	b.smemBDAU = kb.DeclareSharedU64(maxSlots)
	b.smemBDAD = kb.DeclareSharedU64(maxSlots)
	b.smemShSc = kb.DeclareSharedF32(uint32(maxT))
	b.smemHasMiss = kb.DeclareSharedU32(uint32(maxT))
	b.smemNextSeq = kb.DeclareSharedU32(1)
	if !isSingle {
		b.smemHitPref = kb.DeclareSharedU32(maxSlots + 1)
		b.smemMissPref = kb.DeclareSharedU32(maxSlots + 1)
		b.smemWaveTot = kb.DeclareSharedU32(24)
		b.smemUCnt = kb.DeclareSharedU32(maxSlots)
		b.smemUniqIdx = kb.DeclareSharedU32(maxSlots)
		b.smemSubIdx = kb.DeclareSharedU32(maxSlots)
	}

	b.vTotHits = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vNumUniq = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vMissCnt = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vPromoted = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vAlready = kb.DeclareLocal(ir.TU32, kb.C0)
	for e := range 16 {
		b.vLog[e] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	if !isSingle {
		b.vLeader = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vSub = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vUCntLocal = kb.DeclareLocal(ir.TU32, kb.C1)
		b.vIsNew = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vHEx = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vMEx = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vUEx = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vMyHit = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vMyMiss = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vPrevCnt = kb.DeclareLocal(ir.TU32, kb.C0)
		b.vUCntTmp = kb.DeclareLocal(ir.TU32, kb.C1)
	}

	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)

	b.routerAddr = kb.ArgU64(0)
	b.shDotAddr = kb.ArgU64(1)
	b.expTabAddr = kb.ArgU64(2)
	b.planAddr = kb.ArgU64(3)
	b.redAddr = kb.ArgU64(4)
	b.rangeAddr = kb.ArgU64(5)
	b.hdrAddr = kb.ArgU64(6)
	b.outAddr = kb.ArgU64(7)

	b.c10 = kb.U32(10)
	b.c12 = kb.U32(12)
	b.cLocalX = kb.U32(localX)
	b.cNumWaves = kb.U32(numWaves)
	b.c84 = kb.U32(84)
	b.c128 = kb.U32(128)
	b.c512 = kb.U32(512)
	b.cNegInf = kb.F32(-3.4e38)
	_ = kb.U32(0xFFFFFFFF)
	b.cZero64 = kb.U64(0)

	if batchT > 0 {
		b.dynT = kb.U32(uint32(batchT))
	} else {
		b.dynT = kb.ArgU32(8)
	}
	b.totalSlots = kb.IMul(b.dynT, b.c10)
}

func (b *gpuRouterPlanIRBuilder) emitTop10Tok(t ir.Val) {
	kb := b.kb
	rOffV4 := kb.IMul(t, b.c128)
	var logIdx [16]ir.Val
	for g := range uint32(4) {
		iv4 := kb.IAdd(b.lane, kb.U32(g*32))
		v4 := kb.LoadVec4F32(b.routerAddr, kb.IAdd(rOffV4, iv4))
		baseIdx := kb.Shl(iv4, kb.C2)
		for c := range uint32(4) {
			e := g*4 + c
			kb.StoreLocal(b.vLog[e], kb.Extract(v4, c))
			logIdx[e] = kb.IAdd(baseIdx, kb.U32(c))
		}
	}

	tBase10 := kb.IMul(t, b.c10)
	kb.ForU32(kb.C0, b.c10, kb.C1, func(k ir.Val) {
		bestV := kb.LoadLocal(b.vLog[0])
		bestID := logIdx[0]
		for e := 1; e < 16; e++ {
			v := kb.LoadLocal(b.vLog[e])
			better := kb.FGt(v, bestV)
			bestV = kb.Select(better, v, bestV)
			bestID = kb.Select(better, logIdx[e], bestID)
		}
		maxV := kb.SubgroupFMax(bestV)
		candID := kb.Select(kb.FEq(bestV, maxV), bestID, b.c512)
		winID := kb.SubgroupUMin(candID)
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			outIdx := kb.IAdd(tBase10, k)
			kb.StoreShared(b.smemTopID, outIdx, winID)
			kb.StoreShared(b.smemTopVal, outIdx, maxV)
			kb.StoreShared(b.smemTokIdx, outIdx, t)
		})
		for e := range 16 {
			cur := kb.LoadLocal(b.vLog[e])
			kb.StoreLocal(b.vLog[e], kb.Select(kb.IEq(logIdx[e], winID), b.cNegInf, cur))
		}
	})
	kb.SubgroupBarrier()

	maxR := kb.LoadShared(b.smemTopVal, tBase10)
	inTop10 := kb.ULt(b.lane, b.c10)
	safeLane := kb.Select(inTop10, b.lane, kb.C0)
	valK := kb.LoadShared(b.smemTopVal, kb.IAdd(tBase10, safeLane))
	evK := kb.Select(inTop10, kb.Exp(kb.FSub(valK, maxR)), kb.CF0)
	sumExp := kb.SubgroupFAdd(evK)
	kb.If(inTop10, func() {
		kb.StoreShared(b.smemTopWt, kb.IAdd(tBase10, b.lane), kb.FDiv(evK, sumExp))
	})
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreShared(b.smemShSc, t, kb.Sigmoid(kb.LoadF32(b.shDotAddr, t)))
	})
}

func (b *gpuRouterPlanIRBuilder) emitStep1AndLookup() {
	kb := b.kb
	if b.batchT >= 1 && b.batchT <= 8 {
		kb.If(kb.ULt(b.subID, b.dynT), func() {
			b.emitTop10Tok(b.subID)
		})
	} else {
		kb.ForU32(b.subID, b.dynT, b.cNumWaves, func(t ir.Val) {
			b.emitTop10Tok(t)
		})
	}
	kb.WorkgroupBarrier()
	kb.StoreLocal(b.vTotHits, kb.C0)

	b.numPairs = kb.Shr(b.totalSlots, kb.C1)
	b.pcFlags = kb.ArgU32(9)
	b.winSeqAddr = kb.ArgU64(12)
	cFlagSparse := kb.U32(GPURouterFlagSparse)
	cFlagIndirect := kb.U32(GPURouterFlagIndirect)
	cFlagFastPacked := kb.U32(GPURouterFlagFastPacked)
	cFlagLast := kb.U32(GPURouterFlagLastLayer)
	b.c0xFF = kb.U32(0xFF)
	b.isSparse = kb.INe(kb.BitAnd(b.pcFlags, cFlagSparse), kb.C0)
	b.isIndirect = kb.INe(kb.BitAnd(b.pcFlags, cFlagIndirect), kb.C0)
	b.isFastPacked = kb.INe(kb.BitAnd(b.pcFlags, cFlagFastPacked), kb.C0)
	b.isLastLayer = kb.INe(kb.BitAnd(b.pcFlags, cFlagLast), kb.C0)
	b.layerTag = kb.BitAnd(b.pcFlags, b.c0xFF)
	b.useWinSeqDirect = kb.LogAnd(kb.LogOr(b.isSparse, b.isFastPacked), kb.INeU64(b.winSeqAddr, b.cZero64))

	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreShared(b.smemAnyGTT, kb.C0, kb.C0)
		kb.IfElse(b.useWinSeqDirect, func() {
			kb.StoreShared(b.smemNextSeq, kb.C0, kb.LoadU32(b.winSeqAddr, kb.C0, ir.MemSystemScope))
		}, func() {
			curSeq := kb.AtomicOrGlobalU32(b.outAddr, kb.C0, kb.C0, ir.MemSystemScope)
			kb.StoreShared(b.smemNextSeq, kb.C0, kb.IAdd(curSeq, kb.C1))
		})
	})

	kb.ForU32(b.lid, b.numPairs, b.cLocalX, func(pi ir.Val) {
		i0 := kb.Shl(pi, kb.C1)
		e0 := kb.LoadShared(b.smemTopID, i0)
		e1 := kb.LoadShared(b.smemTopID, kb.IAdd(i0, kb.C1))
		kb.StoreU32(b.outAddr, kb.IAdd(kb.C4, pi), kb.BitOr(e0, kb.Shl(e1, kb.C16)), ir.MemSystemScope)
	})
	kb.ForU32(b.lid, b.totalSlots, b.cLocalX, func(i ir.Val) {
		eid := kb.LoadShared(b.smemTopID, i)
		eBase := kb.Shl(eid, kb.C2)
		bdaG := kb.LoadU64(b.expTabAddr, eBase, ir.MemSystemScope)
		bdaU := kb.LoadU64(b.expTabAddr, kb.IAdd(eBase, kb.C1), ir.MemSystemScope)
		bdaD := kb.LoadU64(b.expTabAddr, kb.IAdd(eBase, kb.C2), ir.MemSystemScope)

		cleanBDAG := kb.ShlU64(kb.ShrU64(bdaG, kb.U64(1)), kb.U64(1))
		nz := kb.INeU64(bdaG, b.cZero64)
		isGTT := kb.INeU64(bdaG, cleanBDAG)
		isVRAM := kb.LogAnd(nz, kb.IEqU64(bdaG, cleanBDAG))

		kb.StoreShared(b.smemBDAG, i, cleanBDAG)
		kb.StoreShared(b.smemBDAU, i, bdaU)
		kb.StoreShared(b.smemBDAD, i, bdaD)
		kb.StoreShared(b.smemIsHit, i, kb.Select(isVRAM, kb.C1, kb.C0))
		kb.StoreShared(b.smemIsGTT, i, kb.Select(isGTT, kb.C1, kb.C0))
		kb.If(isGTT, func() {
			kb.StoreShared(b.smemAnyGTT, kb.C0, kb.C1)
		})
	})
	kb.WorkgroupBarrier()
}

func (b *gpuRouterPlanIRBuilder) emitGTTPromotion() {
	kb := b.kb
	maxGTT := kb.BitAnd(kb.Shr(b.pcFlags, kb.U32(GPURouterMaxGTTShift)), b.c0xFF)
	kb.If(kb.LogAnd(kb.IEq(b.lid, kb.C0), kb.LogAnd(kb.UGt(maxGTT, kb.C0), kb.INe(kb.LoadShared(b.smemAnyGTT, kb.C0), kb.C0))), func() {
		kb.StoreLocal(b.vPromoted, kb.C0)
		kb.ForU32(kb.C0, b.totalSlots, kb.C1, func(k ir.Val) {
			b.emitGTTPromoSlot(k, maxGTT)
		})
	})
	kb.WorkgroupBarrier()
}

func (b *gpuRouterPlanIRBuilder) emitGTTPromoSlot(k, maxGTT ir.Val) {
	kb := b.kb
	kb.If(kb.INe(kb.LoadShared(b.smemIsGTT, k), kb.C0), func() {
		kEid := kb.LoadShared(b.smemTopID, k)
		kb.StoreLocal(b.vAlready, kb.C0)
		kb.ForU32(kb.C0, k, kb.C1, func(j ir.Val) {
			jProm := kb.LogAnd(kb.INe(kb.LoadShared(b.smemIsHit, j), kb.C0), kb.IEq(kb.LoadShared(b.smemTopID, j), kEid))
			kb.If(jProm, func() {
				kb.StoreLocal(b.vAlready, kb.C1)
			})
		})
		kb.IfElse(kb.INe(kb.LoadLocal(b.vAlready), kb.C0), func() {
			kb.StoreShared(b.smemIsHit, k, kb.C1)
		}, func() {
			p := kb.LoadLocal(b.vPromoted)
			kb.If(kb.ULt(p, maxGTT), func() {
				kb.StoreShared(b.smemIsHit, k, kb.C1)
				kb.StoreLocal(b.vPromoted, kb.IAdd(p, kb.C1))
			})
		})
	})
}

func (b *gpuRouterPlanIRBuilder) emitDedupHitSlot(safeI ir.Val) {
	kb := b.kb
	myEid := kb.LoadShared(b.smemTopID, safeI)
	kb.StoreLocal(b.vPrevCnt, kb.C0)
	kb.StoreLocal(b.vLeader, safeI)
	kb.ForU32(kb.C0, safeI, kb.C1, func(j ir.Val) {
		jHit := kb.INe(kb.LoadShared(b.smemIsHit, j), kb.C0)
		jEq := kb.IEq(kb.LoadShared(b.smemTopID, j), myEid)
		kb.If(kb.LogAnd(jHit, jEq), func() {
			pc := kb.LoadLocal(b.vPrevCnt)
			kb.If(kb.IEq(kb.BitAnd(pc, kb.C3), kb.C0), func() {
				kb.StoreLocal(b.vLeader, j)
			})
			kb.StoreLocal(b.vPrevCnt, kb.IAdd(pc, kb.C1))
		})
	})
	mySub := kb.BitAnd(kb.LoadLocal(b.vPrevCnt), kb.C3)
	kb.StoreLocal(b.vSub, mySub)
	kb.If(kb.IEq(mySub, kb.C0), func() {
		kb.StoreLocal(b.vIsNew, kb.C1)
		kb.StoreLocal(b.vUCntTmp, kb.C1)
		kb.ForU32(kb.IAdd(safeI, kb.C1), b.totalSlots, kb.C1, func(k ir.Val) {
			kHit := kb.INe(kb.LoadShared(b.smemIsHit, k), kb.C0)
			kEq := kb.IEq(kb.LoadShared(b.smemTopID, k), myEid)
			curC := kb.LoadLocal(b.vUCntTmp)
			inc := kb.LogAnd(kb.LogAnd(kHit, kEq), kb.ULt(curC, kb.C4))
			kb.StoreLocal(b.vUCntTmp, kb.Select(inc, kb.IAdd(curC, kb.C1), curC))
		})
		kb.StoreLocal(b.vUCntLocal, kb.LoadLocal(b.vUCntTmp))
	})
}

func (b *gpuRouterPlanIRBuilder) emitDedupMulti() {
	kb := b.kb
	kb.StoreLocal(b.vLeader, kb.C0)
	kb.StoreLocal(b.vSub, kb.C0)
	kb.StoreLocal(b.vUCntLocal, kb.C1)
	kb.StoreLocal(b.vIsNew, kb.C0)
	kb.StoreLocal(b.vMyHit, kb.C0)
	kb.StoreLocal(b.vMyMiss, kb.C0)

	dedupWaves := (b.maxSlots + 31) / 32
	kb.If(kb.ULt(b.subID, kb.U32(dedupWaves)), func() {
		inSlots := kb.ULt(b.lid, b.totalSlots)
		safeI := kb.Select(inSlots, b.lid, kb.C0)
		hFlag := kb.Select(inSlots, kb.LoadShared(b.smemIsHit, safeI), kb.C0)
		mFlag := kb.Select(inSlots, kb.ISub(kb.C1, hFlag), kb.C0)
		kb.StoreLocal(b.vMyHit, hFlag)
		kb.StoreLocal(b.vMyMiss, mFlag)

		hEx := kb.SubgroupExclusiveAddU32(hFlag)
		hTot := kb.SubgroupUAdd(hFlag)
		mEx := kb.SubgroupExclusiveAddU32(mFlag)
		mTot := kb.SubgroupUAdd(mFlag)
		kb.StoreLocal(b.vHEx, hEx)
		kb.StoreLocal(b.vMEx, mEx)

		kb.If(kb.INe(hFlag, kb.C0), func() {
			b.emitDedupHitSlot(safeI)
		})

		isNewU := kb.LoadLocal(b.vIsNew)
		uEx := kb.SubgroupExclusiveAddU32(isNewU)
		uTot := kb.SubgroupUAdd(isNewU)
		kb.StoreLocal(b.vUEx, uEx)

		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreShared(b.smemWaveTot, b.subID, hTot)
			kb.StoreShared(b.smemWaveTot, kb.IAdd(kb.C8, b.subID), mTot)
			kb.StoreShared(b.smemWaveTot, kb.IAdd(kb.U32(16), b.subID), uTot)
		})
	})
	kb.WorkgroupBarrier()
	b.emitDedupPrefixAndHeader(dedupWaves)
}

func (b *gpuRouterPlanIRBuilder) emitDedupPrefixAndHeader(dedupWaves uint32) {
	kb := b.kb
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreShared(b.smemHitPref, kb.C0, kb.C0)
		kb.StoreShared(b.smemMissPref, kb.C0, kb.C0)
	})
	kb.If(kb.ULt(b.lid, b.totalSlots), func() {
		hOff := kb.C0
		mOff := kb.C0
		uOff := kb.C0
		for w := uint32(0); w < dedupWaves-1; w++ {
			gtW := kb.UGt(b.subID, kb.U32(w))
			hOff = kb.Select(gtW, kb.IAdd(hOff, kb.LoadShared(b.smemWaveTot, kb.U32(w))), hOff)
			mOff = kb.Select(gtW, kb.IAdd(mOff, kb.LoadShared(b.smemWaveTot, kb.U32(8+w))), mOff)
			uOff = kb.Select(gtW, kb.IAdd(uOff, kb.LoadShared(b.smemWaveTot, kb.U32(16+w))), uOff)
		}
		hFlag := kb.LoadLocal(b.vMyHit)
		mFlag := kb.LoadLocal(b.vMyMiss)
		myH := kb.IAdd(hOff, kb.LoadLocal(b.vHEx))
		myM := kb.IAdd(mOff, kb.LoadLocal(b.vMEx))
		myU := kb.IAdd(uOff, kb.LoadLocal(b.vUEx))
		kb.StoreShared(b.smemHitIdx, b.lid, kb.Select(kb.INe(hFlag, kb.C0), myH, myM))
		kb.StoreShared(b.smemHitPref, kb.IAdd(b.lid, kb.C1), kb.IAdd(myH, hFlag))
		kb.StoreShared(b.smemMissPref, kb.IAdd(b.lid, kb.C1), kb.IAdd(myM, mFlag))
		kb.If(kb.INe(kb.LoadLocal(b.vIsNew), kb.C0), func() {
			kb.StoreShared(b.smemUniqIdx, b.lid, myU)
			kb.StoreShared(b.smemUCnt, myU, kb.LoadLocal(b.vUCntLocal))
			kb.StoreShared(b.smemSubIdx, b.lid, kb.C0)
		})
	})
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(b.lid, b.totalSlots), func() {
		hFlag := kb.LoadLocal(b.vMyHit)
		mySub := kb.LoadLocal(b.vSub)
		kb.If(kb.LogAnd(kb.INe(hFlag, kb.C0), kb.INe(mySub, kb.C0)), func() {
			lj := kb.LoadLocal(b.vLeader)
			kb.StoreShared(b.smemUniqIdx, b.lid, kb.LoadShared(b.smemUniqIdx, lj))
			kb.StoreShared(b.smemSubIdx, b.lid, mySub)
		})
	})
	kb.If(kb.ULt(b.lid, b.dynT), func() {
		t0 := kb.IMul(b.lid, b.c10)
		t1 := kb.IAdd(t0, b.c10)
		startHit := kb.LoadShared(b.smemHitPref, t0)
		endHit := kb.LoadShared(b.smemHitPref, t1)
		startMiss := kb.LoadShared(b.smemMissPref, t0)
		endMiss := kb.LoadShared(b.smemMissPref, t1)
		kb.StoreShared(b.smemHasMiss, b.lid, kb.Select(kb.UGt(endMiss, startMiss), kb.C1, kb.C0))
		sg := kb.LoadShared(b.smemShSc, b.lid)
		rg32 := kb.Shl(b.lid, kb.C2)
		kb.StoreU32(b.rangeAddr, rg32, startHit)
		kb.StoreU32(b.rangeAddr, kb.IAdd(rg32, kb.C1), endHit)
		kb.StoreF32(b.rangeAddr, kb.IAdd(rg32, kb.C2), sg)
		kb.StoreU32(b.rangeAddr, kb.IAdd(rg32, kb.C3), kb.C0)
	})
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		totHits := kb.LoadShared(b.smemWaveTot, kb.C0)
		missCnt := kb.LoadShared(b.smemWaveTot, kb.C8)
		numUniq := kb.LoadShared(b.smemWaveTot, kb.U32(16))
		for w := uint32(1); w < dedupWaves; w++ {
			totHits = kb.IAdd(totHits, kb.LoadShared(b.smemWaveTot, kb.U32(w)))
			missCnt = kb.IAdd(missCnt, kb.LoadShared(b.smemWaveTot, kb.U32(8+w)))
			numUniq = kb.IAdd(numUniq, kb.LoadShared(b.smemWaveTot, kb.U32(16+w)))
		}
		kb.StoreLocal(b.vTotHits, totHits)
		kb.StoreLocal(b.vMissCnt, missCnt)
		kb.StoreLocal(b.vNumUniq, numUniq)

		kb.StoreU32(b.hdrAddr, kb.C0, totHits)
		kb.StoreU32(b.hdrAddr, kb.C1, numUniq)
		kb.StoreU32(b.hdrAddr, kb.C2, b.dynT)
		kb.StoreU32(b.hdrAddr, kb.C3, missCnt, ir.MemSystemScope)

		c160 := kb.U32(160)
		c40 := kb.U32(40)
		c9 := kb.U32(9)
		kb.StoreU32(b.hdrAddr, kb.C4, c160)
		kb.StoreU32(b.hdrAddr, kb.C5, numUniq)
		kb.StoreU32(b.hdrAddr, kb.C6, kb.C1)
		kb.StoreU32(b.hdrAddr, kb.C7, c160)
		kb.StoreU32(b.hdrAddr, kb.C8, numUniq)
		kb.StoreU32(b.hdrAddr, c9, kb.C1)
		kb.StoreU32(b.hdrAddr, kb.C16, c40)
		kb.StoreU32(b.hdrAddr, kb.U32(17), numUniq)
		kb.StoreU32(b.hdrAddr, kb.U32(18), kb.C1)

		kb.StoreU32(b.outAddr, kb.C1, missCnt, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C2, totHits, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C3, numUniq, ir.MemSystemScope)
	})
}

func (b *gpuRouterPlanIRBuilder) emitDedupSingle() {
	kb := b.kb
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreLocal(b.vTotHits, kb.C0)
		kb.StoreLocal(b.vNumUniq, kb.C0)
		kb.StoreLocal(b.vMissCnt, kb.C0)

		kb.ForU32(kb.C0, b.c10, kb.C1, func(k ir.Val) {
			isHit := kb.INe(kb.LoadShared(b.smemIsHit, k), kb.C0)
			kb.IfElse(isHit, func() {
				hit := kb.LoadLocal(b.vTotHits)
				kb.StoreShared(b.smemHitIdx, k, hit)
				kb.StoreLocal(b.vTotHits, kb.IAdd(hit, kb.C1))
			}, func() {
				m := kb.LoadLocal(b.vMissCnt)
				kb.StoreShared(b.smemHitIdx, k, m)
				kb.StoreLocal(b.vMissCnt, kb.IAdd(m, kb.C1))
			})
		})

		totHits := kb.LoadLocal(b.vTotHits)
		missCnt := kb.LoadLocal(b.vMissCnt)
		kb.StoreShared(b.smemHasMiss, kb.C0, kb.Select(kb.UGt(missCnt, kb.C0), kb.C1, kb.C0))
		sg := kb.LoadShared(b.smemShSc, kb.C0)
		kb.StoreU32(b.rangeAddr, kb.C0, kb.C0)
		kb.StoreU32(b.rangeAddr, kb.C1, totHits)
		kb.StoreF32(b.rangeAddr, kb.C2, sg)
		kb.StoreU32(b.rangeAddr, kb.C3, kb.C0)

		kb.StoreU32(b.hdrAddr, kb.C0, totHits)
		kb.StoreU32(b.hdrAddr, kb.C1, kb.C0)
		kb.StoreU32(b.hdrAddr, kb.C2, b.dynT)
		kb.StoreU32(b.hdrAddr, kb.C3, missCnt, ir.MemSystemScope)

		c160 := kb.U32(160)
		c9 := kb.U32(9)
		kb.StoreU32(b.hdrAddr, kb.C4, c160)
		kb.StoreU32(b.hdrAddr, kb.C5, totHits)
		kb.StoreU32(b.hdrAddr, kb.C6, kb.C1)
		kb.StoreU32(b.hdrAddr, kb.C7, c160)
		kb.StoreU32(b.hdrAddr, kb.C8, kb.C0)
		kb.StoreU32(b.hdrAddr, c9, kb.C1)

		kb.StoreU32(b.outAddr, kb.C1, missCnt, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C2, totHits, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.C3, kb.C0, ir.MemSystemScope)
	})
}

func (b *gpuRouterPlanIRBuilder) emitScatterAndCopyX() {
	kb := b.kb
	nextSeq := kb.LoadShared(b.smemNextSeq, kb.C0)
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		missCntC := kb.LoadLocal(b.vMissCnt)
		kb.IfElse(kb.LogAnd(b.isIndirect, kb.INeU64(b.winSeqAddr, b.cZero64)), func() {
			kb.StoreU32(b.hdrAddr, kb.U32(10), kb.LoadU32(b.winSeqAddr, kb.C0, ir.MemSystemScope))
		}, func() {
			kb.StoreU32(b.hdrAddr, kb.U32(10), nextSeq)
		})
		gxWait := kb.Select(kb.IEq(missCntC, kb.C0), kb.C0, kb.C1)
		kb.StoreU32(b.hdrAddr, kb.U32(12), gxWait)
		kb.StoreU32(b.hdrAddr, kb.U32(13), kb.C1)
		kb.StoreU32(b.hdrAddr, kb.U32(14), kb.C1)
	})

	kb.ForU32(b.lid, b.totalSlots, b.cLocalX, func(i ir.Val) {
		b.emitScatterSlot(i, nextSeq)
	})

	xAddr := kb.ArgU64(10)
	xHostAddr := kb.ArgU64(11)
	kb.If(kb.LogAnd(kb.INeU64(xAddr, b.cZero64), kb.INeU64(xHostAddr, b.cZero64)), func() {
		c640 := kb.U32(640)
		kb.ForU32(kb.C0, b.dynT, kb.C1, func(t ir.Val) {
			kb.If(kb.INe(kb.LoadShared(b.smemHasMiss, t), kb.C0), func() {
				rowBase := kb.IMul(t, c640)
				kb.ForU32(b.lid, c640, b.cLocalX, func(v ir.Val) {
					idx := kb.IAdd(rowBase, v)
					kb.StoreVec4F32(xHostAddr, idx, kb.LoadVec4F32(xAddr, idx), ir.MemSystemScope)
				})
			})
		})
	})
	b.emitFenceAndDoorbell(xHostAddr)
}

func (b *gpuRouterPlanIRBuilder) emitScatterSlot(i, nextSeq ir.Val) {
	kb := b.kb
	isHit := kb.INe(kb.LoadShared(b.smemIsHit, i), kb.C0)
	wt := kb.LoadShared(b.smemTopWt, i)
	t := kb.LoadShared(b.smemTokIdx, i)
	slot := kb.LoadShared(b.smemHitIdx, i)
	kb.IfElse(isHit, func() {
		if b.isSingle {
			bdaG := kb.LoadShared(b.smemBDAG, i)
			bdaU := kb.LoadShared(b.smemBDAU, i)
			bdaD := kb.LoadShared(b.smemBDAD, i)
			p64 := kb.Shl(slot, kb.C2)
			p32 := kb.Shl(slot, kb.C3)
			kb.StoreU64(b.planAddr, p64, bdaG)
			kb.StoreU64(b.planAddr, kb.IAdd(p64, kb.C1), bdaU)
			kb.StoreU64(b.planAddr, kb.IAdd(p64, kb.C2), bdaD)
			kb.StoreF32(b.planAddr, kb.IAdd(p32, kb.C6), wt)
			kb.StoreU32(b.planAddr, kb.IAdd(p32, kb.C7), t)
			return
		}
		r32 := kb.Shl(slot, kb.C1)
		kb.StoreU32(b.redAddr, r32, slot)
		kb.StoreF32(b.redAddr, kb.IAdd(r32, kb.C1), wt)
		u := kb.LoadShared(b.smemUniqIdx, i)
		c := kb.LoadShared(b.smemSubIdx, i)
		u32 := kb.Shl(u, kb.C4)
		kb.StoreU32(b.planAddr, kb.IAdd(u32, kb.IAdd(kb.C8, c)), t)
		kb.StoreU32(b.planAddr, kb.IAdd(u32, kb.IAdd(b.c12, c)), slot)
		kb.If(kb.IEq(c, kb.C0), func() {
			bdaG := kb.LoadShared(b.smemBDAG, i)
			bdaU := kb.LoadShared(b.smemBDAU, i)
			bdaD := kb.LoadShared(b.smemBDAD, i)
			cnt := kb.LoadShared(b.smemUCnt, u)
			u64 := kb.Shl(u, kb.C3)
			kb.StoreU64(b.planAddr, u64, bdaG)
			kb.StoreU64(b.planAddr, kb.IAdd(u64, kb.C1), bdaU)
			kb.StoreU64(b.planAddr, kb.IAdd(u64, kb.C2), bdaD)
			kb.StoreU32(b.planAddr, kb.IAdd(u32, kb.C6), cnt)
			kb.ForU32(cnt, kb.C4, kb.C1, func(j ir.Val) {
				kb.StoreU32(b.planAddr, kb.IAdd(u32, kb.IAdd(kb.C8, j)), t)
				kb.StoreU32(b.planAddr, kb.IAdd(u32, kb.IAdd(b.c12, j)), slot)
			})
		})
	}, func() {
		eid := kb.LoadShared(b.smemTopID, i)
		mBase := kb.IAdd(b.c84, kb.Shl(slot, kb.C2))
		kb.StoreU32(b.outAddr, mBase, eid, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.IAdd(mBase, kb.C1), t, ir.MemSystemScope)
		kb.StoreU32(b.outAddr, kb.IAdd(mBase, kb.C2), kb.F32ToU32Bits(wt), ir.MemSystemScope)
		kb.MemoryBarrier()
		old := kb.AtomicExchangeGlobalU32(b.outAddr, kb.IAdd(mBase, kb.C3), nextSeq, ir.MemSystemScope)
		kb.StoreLocal(b.vTotHits, kb.BitOr(kb.LoadLocal(b.vTotHits), old))
	})
}

func (b *gpuRouterPlanIRBuilder) ringDoorbell() {
	kb := b.kb
	missCnt := kb.LoadLocal(b.vMissCnt)
	kb.IfElse(kb.LogAnd(b.isSparse, kb.INeU64(b.winSeqAddr, b.cZero64)), func() {
		wSeq := kb.LoadShared(b.smemNextSeq, kb.C0)
		kb.StoreU32(b.winSeqAddr, kb.U32(17), missCnt, ir.MemSystemScope)
		kb.MemoryBarrier()
		packed := kb.BitOr(kb.Shl(wSeq, kb.C8), b.layerTag)
		_ = kb.AtomicExchangeGlobalU32(b.winSeqAddr, kb.C16, packed, ir.MemSystemScope)
	}, func() {
		kb.IfElse(kb.LogAnd(b.isFastPacked, kb.INeU64(b.winSeqAddr, b.cZero64)), func() {
			wSeq := kb.LoadShared(b.smemNextSeq, kb.C0)
			fastIdx := kb.Shl(kb.IAdd(b.layerTag, kb.C2), kb.C4)
			packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.BitAnd(missCnt, b.c0xFF))
			_ = kb.AtomicExchangeGlobalU32(b.winSeqAddr, fastIdx, packed, ir.MemSystemScope)
		}, func() {
			_ = kb.AtomicAddGlobalU32(b.outAddr, kb.C0, kb.C1, ir.MemSystemScope)
		})
	})
}

func (b *gpuRouterPlanIRBuilder) emitFenceAndDoorbell(xHostAddr ir.Val) {
	kb := b.kb
	c64 := kb.U32(64)
	c11u := kb.U32(11)
	missCntF := kb.LoadU32(b.hdrAddr, kb.C3, ir.MemDeviceScope)
	hasMissF := kb.INe(missCntF, kb.C0)
	zeroDyn := kb.Select(kb.UGt(missCntF, kb.U32(1000000)), kb.C1, kb.C0)

	fenceRouteOutLines := func() {
		endWords := kb.IAdd(kb.C4, b.numPairs)
		nLines := kb.Shr(kb.IAdd(endWords, kb.U32(15)), kb.C4)
		kb.If(kb.ULt(b.lid, nLines), func() {
			fIdx := kb.Select(kb.IEq(b.lid, kb.C0), kb.C1, kb.Shl(b.lid, kb.C4))
			rDummy := kb.AtomicOrGlobalU32(b.outAddr, fIdx, zeroDyn, ir.MemSystemScope)
			kb.StoreLocal(b.vTotHits, kb.BitOr(kb.LoadLocal(b.vTotHits), rDummy))
		})
	}

	sparseOrFastNoMiss := kb.LogAnd(b.useWinSeqDirect, kb.IEq(missCntF, kb.C0))
	kb.IfElse(sparseOrFastNoMiss, func() {
		kb.If(kb.IEq(b.lid, kb.C0), func() {
			kb.IfElse(b.isFastPacked, func() {
				wSeq := kb.LoadShared(b.smemNextSeq, kb.C0)
				fastIdx := kb.Shl(kb.IAdd(b.layerTag, kb.C2), kb.C4)
				_ = kb.AtomicExchangeGlobalU32(b.winSeqAddr, fastIdx, kb.Shl(wSeq, kb.C8), ir.MemSystemScope)
			}, func() {
				kb.If(b.isLastLayer, func() {
					kb.MemoryBarrier()
					wSeq := kb.LoadShared(b.smemNextSeq, kb.C0)
					packed := kb.BitOr(kb.Shl(wSeq, kb.C8), kb.U32(48))
					_ = kb.AtomicExchangeGlobalU32(b.winSeqAddr, kb.C16, packed, ir.MemSystemScope)
				})
			})
		})
	}, func() {
		fastNoMiss := kb.LogAnd(kb.IEq(missCntF, kb.C0), kb.ULt(b.numPairs, kb.U32(33)))
		kb.IfElse(fastNoMiss, func() {
			kb.If(kb.IEq(b.subID, kb.C0), func() {
				kb.MemoryBarrier()
				fenceRouteOutLines()
				fSub := kb.SubgroupUAdd(kb.LoadLocal(b.vTotHits))
				kb.SubgroupBarrier()
				kb.If(kb.IEq(b.lid, kb.C0), func() {
					kb.StoreU32(b.hdrAddr, c11u, fSub)
					b.ringDoorbell()
				})
			})
		}, func() {
			kb.MemoryBarrier()
			kb.WorkgroupBarrier()
			fenceRouteOutLines()
			kb.If(kb.ULt(b.lane, kb.C4), func() {
				kb.If(kb.LogAnd(hasMissF, kb.INeU64(xHostAddr, b.cZero64)), func() {
					chanIdx := kb.IAdd(kb.Shl(b.subID, kb.C2), b.lane)
					xDummy := kb.AtomicOrGlobalU32(xHostAddr, kb.IMul(chanIdx, c64), zeroDyn, ir.MemSystemScope)
					kb.StoreLocal(b.vTotHits, kb.BitOr(kb.LoadLocal(b.vTotHits), xDummy))
				})
			})
			fSub := kb.SubgroupUAdd(kb.LoadLocal(b.vTotHits))
			kb.If(kb.IEq(b.lane, kb.C0), func() {
				kb.StoreShared(b.smemTopID, b.subID, fSub)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				agg := kb.LoadShared(b.smemTopID, kb.C0)
				for w := uint32(1); w < b.numWaves; w++ {
					agg = kb.BitOr(agg, kb.LoadShared(b.smemTopID, kb.U32(w)))
				}
				kb.StoreU32(b.hdrAddr, c11u, agg)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				b.ringDoorbell()
			})
		})
	})
}

// GPURouterPlanIRSpec selects Top-10 experts + softmax + deduplication + indirect dispatch headers + host doorbell.
// Grid = (1, 1, 1), localX = 128 (T=1..4), 160 (T=5), 192 (T=6), 256 (dynamic T=0).
func GPURouterPlanIRSpec(batchT int) rdna4.KernelSpec {
	var b gpuRouterPlanIRBuilder
	b.init(batchT)
	b.emitStep1AndLookup()
	b.emitGTTPromotion()
	if !b.isSingle {
		b.emitDedupMulti()
	} else {
		b.emitDedupSingle()
	}
	b.kb.WorkgroupBarrier()
	b.emitScatterAndCopyX()
	return b.kb.Build()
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
	a.SLoadB64(2, 0, 0) // s[2:3] = DoneSeqAddr
	a.SLoadB64(4, 0, 8) // s[4:5] = MoEHdrAddr
	a.SWaitKMCnt(0)
	a.VMovB32(0, rdna4.SImm(0))                                     // v0 = byte offset 0
	a.GlobalLoadB32Ex(1, 0, 4, 40, rdna4.THDefault, rdna4.ScopeDEV) // v1 = wantSeq (hdr[10])
	a.SWaitLoadCnt(0)
	a.VMovB32(2, rdna4.VReg(1)) // v[2:3] = {wantSeq, wantSeq} for non-clobbering CAS
	a.VMovB32(3, rdna4.VReg(1))
	a.SMovB32Lit(6, 0x01000000) // iteration cap (~16.7M polls with s_sleep 4)
	a.Label("poll")
	a.GlobalAtomicCmpSwapB32(4, 0, 2, 2, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeSYS}) // v4 = seen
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
	a.GlobalAtomicSwapB32(5, 0, 4, 2, rdna4.AtomicOpts{Off: 64, Ret: true, Scope: rdna4.ScopeSYS}) // v5 = ackPrev (doneU32[16])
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
