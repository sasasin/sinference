package engine

import (
	"sort"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (ac *AdaptiveCache) directH2DSourceValid(e *Engine, hot *ExpertLoc, it pendingSwapItem) bool {
	if !it.directH2D {
		return true
	}
	if hot.Tier != it.srcTier || hot.SegIdx != it.srcSeg || hot.Offset != it.srcOff {
		return false
	}
	return it.srcSeg >= 0 && it.srcSeg < len(e.ramSegs) &&
		e.ramSegs[it.srcSeg] != nil && e.ramSegs[it.srcSeg].GTTBuf != nil && it.gttHotPtr != nil
}

func (ac *AdaptiveCache) demoteColdForH2DLocked(e *Engine, sl int, items []pendingSwapItem) []pendingSwapItem {
	h2dItems := make([]pendingSwapItem, 0, len(items))
	e.locMu.Lock()
	defer e.locMu.Unlock()
	for _, it := range items {
		if it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}
		hot := &e.expertLocs[it.hotFlat]
		cold := &e.expertLocs[it.coldFlat]
		if hot.Tier == TierVRAM || cold.Tier != TierVRAM || cold.SegIdx != it.vramSeg || cold.Offset != it.vramOff {
			continue
		}
		if !ac.directH2DSourceValid(e, hot, it) {
			continue
		}
		if it.hasRAMSlot && len(ac.d2hMem[sl]) >= int(it.stageOff+it.blobSz) {
			d2hSlice := ac.d2hMem[sl][it.stageOff : it.stageOff+it.blobSz]
			cold.Tier = TierRAM
			cold.SegIdx = -1
			cold.Offset = 0
			cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
			cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
			cold.PtrGate = unsafe.Pointer(&d2hSlice[0])
			cold.PtrUp = unsafe.Pointer(&d2hSlice[it.cAG])
			cold.PtrDown = unsafe.Pointer(&d2hSlice[it.cAG+it.cAU])
		} else {
			cLayer := it.coldFlat / e.Cfg.ExpertCount
			cExp := uint64(it.coldFlat % e.Cfg.ExpertCount)
			cPtrG, cPtrU, cPtrD := e.shard2ExpertPtrs(cLayer, cExp)
			if cPtrG == nil {
				continue
			}
			cold.Tier = TierSSD
			if it.srcTier == TierRAM && it.srcSeg < 0 {
				cold.Tier = TierRAM
			}
			cold.SegIdx = -1
			cold.Offset = 0
			cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
			cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
			cold.PtrGate, cold.PtrUp, cold.PtrDown = cPtrG, cPtrU, cPtrD
		}
		e.syncExpertTableEntry(it.coldFlat)
		h2dItems = append(h2dItems, it)
	}
	return h2dItems
}

func (ac *AdaptiveCache) submitAdaptH2DSDMA(slot int, batchItems []pendingSwapItem) {
	sdmaSig := ac.h2dSig[slot]
	sdmaSig.StoreRelease(int64(len(batchItems)))
	for i, it := range batchItems {
		srcPtr := unsafe.Add(ac.stageBuf[slot].Ptr, it.stageOff)
		if it.directH2D && it.gttHotPtr != nil {
			srcPtr = it.gttHotPtr
		}
		eng := ac.sdmaEng0
		if ac.sdmaEng1 != 0 && (i&1) == 1 {
			eng = ac.sdmaEng1
		}
		if err := ac.hsaCtx.SDMACopyAsync(it.vramPtr, srcPtr, it.blobSz, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: eng, CompSig: sdmaSig}); err != nil {
			sdmaSig.StoreRelease(0)
			ac.pending[slot].subErr = true
			return
		}
	}
	ac.pending[slot].sdmaSig = sdmaSig
}

func (ac *AdaptiveCache) submitAdaptH2DCompute(slot int, batchItems []pendingSwapItem, sigVal uint64) {
	cb := ac.cbs[slot]
	ac.hsaCtx.BeginCmd(cb)
	for _, it := range batchItems {
		pc := isa.CopyVec4PushConst{
			SrcAddr: ac.stageBuf[slot].Addr + it.stageOff,
			DstAddr: it.bdaGate,
			Count:   uint32(it.blobSz / 16),
			Stride:  128 * 256,
		}
		_ = ac.hsaCtx.RecordDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(128, 1, 1))
	}
	if err := ac.hsaCtx.EndCmd(cb); err != nil {
		ac.pending[slot].subErr = true
		return
	}
	if err := ac.hsaCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, ac.sem, sigVal); err != nil {
		ac.pending[slot].subErr = true
	}
}

// advanceD2HToH2DLocked transitions a completed Phase-1 D2H batch into Phase-2 H2D.
func (ac *AdaptiveCache) advanceD2HToH2DLocked(e *Engine, sl int, b *pendingAdaptBatch, lagH2D int) {
	if len(b.items) == 0 {
		ac.clearBatchLocked(b)
		return
	}
	h2dItems := ac.demoteColdForH2DLocked(e, sl, b.items)
	if len(h2dItems) == 0 {
		ac.clearBatchLocked(b)
		return
	}
	sig := ac.semSeq.Add(1)
	doneCh := make(chan struct{})
	b.stage = adaptStageH2D
	b.sigVal = sig
	b.sdmaSig = nil
	b.items = h2dItems
	b.waitWin = ac.windows + lagH2D
	b.doneCh = doneCh
	b.subErr = false

	go func(slot int, batchItems []pendingSwapItem, sigVal uint64, done chan struct{}) {
		defer close(done)
		if len(e.auxCPUs) > 0 {
			restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
			defer restore()
		}
		ac.q3Mu.Lock()
		defer ac.q3Mu.Unlock()
		if ac.useSDMA {
			ac.submitAdaptH2DSDMA(slot, batchItems)
			return
		}
		ac.submitAdaptH2DCompute(slot, batchItems, sigVal)
	}(sl, h2dItems, sig, doneCh)
}

func (ac *AdaptiveCache) rollbackLocked(e *Engine, b *pendingAdaptBatch) {
	if len(b.items) == 0 {
		return
	}
	e.locMu.Lock()
	defer e.locMu.Unlock()
	for _, it := range b.items {
		if it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}
		cold := &e.expertLocs[it.coldFlat]
		if cold.Tier == TierVRAM {
			continue
		}
		cold.Tier = TierVRAM
		cold.SegIdx = it.vramSeg
		cold.Offset = it.vramOff
		cold.BDAGate = it.cBDAG
		cold.BDAUp = it.cBDAU
		cold.BDADown = it.cBDAD
		cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
		cold.PtrGate, cold.PtrUp, cold.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(it.coldFlat)
	}
}

func resolveColdRAMDstLocked(e *Engine, hot *ExpertLoc, it pendingSwapItem, d2hLen int) ([]byte, bool) {
	if !it.hasRAMSlot || hot.Tier != it.srcTier || hot.SegIdx != it.srcSeg || hot.Offset != it.srcOff || d2hLen < int(it.stageOff+it.blobSz) {
		return nil, false
	}
	switch it.srcTier {
	case TierRAM:
		if it.srcSeg >= 0 && it.srcSeg < len(e.ramSegs) && e.ramSegs[it.srcSeg] != nil && e.ramSegs[it.srcSeg].Mem != nil && it.srcOff+it.blobSz <= uint64(len(e.ramSegs[it.srcSeg].Mem)) {
			return e.ramSegs[it.srcSeg].Mem[it.srcOff : it.srcOff+it.blobSz], true
		}
	case TierSpill:
		if sp, ok := e.spillSegs[it.srcSeg]; ok && sp != nil && sp.Mem != nil && it.srcOff+it.blobSz <= uint64(len(sp.Mem)) {
			return sp.Mem[it.srcOff : it.srcOff+it.blobSz], true
		}
	}
	return nil, false
}

func (ac *AdaptiveCache) demoteColdFallbackLocked(e *Engine, it pendingSwapItem) {
	cold := &e.expertLocs[it.coldFlat]
	if cold.Tier == TierVRAM {
		return
	}
	cLayer := it.coldFlat / e.Cfg.ExpertCount
	cExp := uint64(it.coldFlat % e.Cfg.ExpertCount)
	cPtrG, cPtrU, cPtrD := e.shard2ExpertPtrs(cLayer, cExp)
	cold.Tier = TierSSD
	cold.SegIdx = -1
	cold.Offset = 0
	cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
	cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
	cold.PtrGate, cold.PtrUp, cold.PtrDown = cPtrG, cPtrU, cPtrD
	e.syncExpertTableEntry(it.coldFlat)
}

func updateRAMSegPlanLocked(e *Engine, j *bgRAMCopyItem) {
	if j.srcTier != TierRAM || j.srcSeg < 0 || j.srcSeg >= len(e.ramSegs) || j.coldFlat >= len(e.expertMeta) {
		return
	}
	seg := e.ramSegs[j.srcSeg]
	if seg == nil {
		return
	}
	cm := &e.expertMeta[j.coldFlat]
	for pi := range seg.Plan {
		if seg.Plan[pi].segOff == j.srcOff {
			seg.Plan[pi] = expertPlanEntry{
				flat: j.coldFlat, layer: cm.layer, expert: cm.expert,
				segIdx: j.srcSeg, segOff: j.srcOff, fileOrder: cm.fileOrder,
				gFileOff: cm.gFileOff, uFileOff: cm.uFileOff, dFileOff: cm.dFileOff,
				gSz: cm.gSz, uSz: cm.uSz, dSz: cm.dSz, aG: cm.aG, aU: cm.aU, blobSz: cm.blobSz,
			}
			break
		}
	}
}

func (ac *AdaptiveCache) runAdaptBGRAMCopy(e *Engine, slot int, jobs []bgRAMCopyItem, ch chan struct{}) {
	defer close(ch)
	if len(e.auxCPUs) > 0 {
		restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
		defer restore()
	}
	for i := range jobs {
		j := &jobs[i]
		copy(j.ramDst, ac.d2hMem[slot][j.stageOff:j.stageOff+j.blobSz])
	}
	e.locMu.Lock()
	for i := range jobs {
		j := &jobs[i]
		cold := &e.expertLocs[j.coldFlat]
		if cold.Tier != TierVRAM {
			cold.Tier = j.srcTier
			cold.SegIdx = j.srcSeg
			cold.Offset = j.srcOff
			cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
			cold.PtrGate = unsafe.Pointer(&j.ramDst[0])
			cold.PtrUp = unsafe.Pointer(&j.ramDst[j.cAG])
			cold.PtrDown = unsafe.Pointer(&j.ramDst[j.cAG+j.cAU])
			cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
			if j.srcTier == TierRAM && j.srcSeg >= 0 && j.srcSeg < len(e.ramSegs) && e.ramSegs[j.srcSeg] != nil {
				seg := e.ramSegs[j.srcSeg]
				cold.GTTBDAGate = seg.GTTAddrOf(cold.PtrGate)
				cold.GTTBDAUp = seg.GTTAddrOf(cold.PtrUp)
				cold.GTTBDADown = seg.GTTAddrOf(cold.PtrDown)
				if cold.GTTBDAGate != 0 {
					e.pendingExpSync = append(e.pendingExpSync, j.coldFlat)
					e.hasPendingExpSync.Store(true)
				}
			}
		}
		updateRAMSegPlanLocked(e, j)
	}
	e.locMu.Unlock()
}

func (ac *AdaptiveCache) commitLocked(e *Engine, sl int, b *pendingAdaptBatch) {
	if len(b.items) == 0 {
		return
	}
	var bgCopies []bgRAMCopyItem
	d2hLen := len(ac.d2hMem[sl])
	e.locMu.Lock()
	for _, it := range b.items {
		hot := &e.expertLocs[it.hotFlat]
		if hot.Tier == TierVRAM || it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}
		ramDst, canWriteColdToRAM := resolveColdRAMDstLocked(e, hot, it, d2hLen)
		if hot.Tier == TierSpill {
			if sp, ok := e.spillSegs[hot.SegIdx]; ok && sp != nil {
				sp.Contiguous = false
				sp.Items = nil
				if !canWriteColdToRAM && sp.LiveCount > 0 {
					sp.LiveCount--
				}
			}
		}
		hot.Tier = TierVRAM
		hot.SegIdx = it.vramSeg
		hot.Offset = it.vramOff
		hot.BDAGate = it.bdaGate
		hot.BDAUp = it.bdaUp
		hot.BDADown = it.bdaDown
		hot.GTTBDAGate, hot.GTTBDAUp, hot.GTTBDADown = 0, 0, 0
		hot.PtrGate, hot.PtrUp, hot.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(it.hotFlat)
		if canWriteColdToRAM {
			bgCopies = append(bgCopies, bgRAMCopyItem{
				coldFlat: it.coldFlat, srcTier: it.srcTier, srcSeg: it.srcSeg, srcOff: it.srcOff,
				cAG: it.cAG, cAU: it.cAU, stageOff: it.stageOff, blobSz: it.blobSz, ramDst: ramDst,
			})
		} else if it.hasRAMSlot {
			ac.demoteColdFallbackLocked(e, it)
		}
		ac.swaps++
	}
	e.locMu.Unlock()
	if len(bgCopies) > 0 {
		ac.waitD2HCopyLocked(sl)
		done := make(chan struct{})
		ac.d2hCopyDone[sl] = done
		go ac.runAdaptBGRAMCopy(e, sl, bgCopies, done)
	}
}

func (ac *AdaptiveCache) advanceMaturedBatchesLocked(e *Engine) {
	for i := range 2 {
		if ac.windows < ac.pending[i].waitWin {
			continue
		}
		switch ac.pending[i].stage {
		case adaptStageH2D:
			if !ac.batchReadyLocked(&ac.pending[i]) {
				continue
			}
			if !ac.pending[i].subErr {
				ac.commitLocked(e, i, &ac.pending[i])
			} else {
				ac.rollbackLocked(e, &ac.pending[i])
			}
			ac.clearBatchLocked(&ac.pending[i])
		case adaptStageD2H:
			if !ac.batchReadyLocked(&ac.pending[i]) {
				continue
			}
			if !ac.pending[i].subErr {
				ac.advanceD2HToH2DLocked(e, i, &ac.pending[i], max(ac.cfg.LagWindows-1, 1))
			} else {
				ac.clearBatchLocked(&ac.pending[i])
			}
		}
	}
}

func (ac *AdaptiveCache) effectiveAdaptRates() (effEvery, effMaxSwaps int) {
	effEvery = ac.cfg.Every
	effMaxSwaps = ac.cfg.MaxSwaps
	hr := ac.lastHitRate
	if hr <= 0 {
		return effEvery, effMaxSwaps
	}
	switch {
	case hr < 0.975:
		if ac.useSDMA {
			return 1, max(effMaxSwaps, 48)
		}
		return min(effEvery, 2), max(effMaxSwaps, 24)
	case hr < 0.992:
		if ac.useSDMA {
			return 1, max(effMaxSwaps, 32)
		}
		return min(effEvery, 4), max(effMaxSwaps, 16)
	case hr < 0.996:
		if ac.useSDMA {
			effEvery = min(effEvery, 2)
		} else {
			effEvery = min(effEvery, 4)
		}
		return effEvery, max(effMaxSwaps, 16)
	}
	return effEvery, effMaxSwaps
}

// StepWindow advances matured pending batches, decays scores, and schedules a non-blocking async swap.
func (ac *AdaptiveCache) StepWindow(e *Engine) {
	if ac == nil || !ac.cfg.Enabled || len(e.vramSegs) == 0 {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	e.flushExpTableDirty()
	ac.windows++
	ac.advanceMaturedBatchesLocked(e)

	dec := ac.cfg.Decay
	for i := range ac.scores {
		if ac.scores[i] > 0 {
			ac.scores[i] *= dec
		}
	}
	curHits := e.Metrics.ExpertVRAMHits.Load()
	curMiss := e.Metrics.ExpertRAMMisses.Load()
	dH := curHits - ac.winHits
	dM := curMiss - ac.winMisses
	ac.winHits, ac.winMisses = curHits, curMiss
	if dH+dM > 0 {
		ac.lastHitRate = float64(dH) / float64(dH+dM)
	}
	effEvery, effMaxSwaps := ac.effectiveAdaptRates()
	if ac.windows%effEvery != 0 || (dM == 0 && ac.lastHitRate >= 0.995) {
		return
	}
	ac.scheduleSwapsLocked(e, effMaxSwaps, ac.cfg.LagWindows, 0.5)
	if ac.cfg.ProfileSavePath != "" && ac.cfg.SaveEveryWindows > 0 && ac.windows%ac.cfg.SaveEveryWindows == 0 {
		numLayers, numExperts, path := e.Cfg.BlockCount, e.Cfg.ExpertCount, ac.cfg.ProfileSavePath
		go func() { _ = ac.SaveProfile(path, numLayers, numExperts) }()
	}
}

// WarmFromPrefill asynchronously promotes up to 48 prompt-domain hot-RAM experts on Queue 3 (0-CU SDMA).
func (ac *AdaptiveCache) WarmFromPrefill(e *Engine) {
	if ac == nil || !ac.cfg.Enabled || len(e.vramSegs) == 0 {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	nWarm := 24
	if ac.useSDMA {
		nWarm = 48
	}
	ac.scheduleSwapsLocked(e, nWarm, 1, 0.5)
}

func adaptCandColder(a, b adaptCand) bool {
	if a.score != b.score {
		return a.score < b.score
	}
	return a.rank > b.rank
}

func (ac *AdaptiveCache) findOrAddBlobKey(numBlobs *int, blob uint64) int {
	for bi := 0; bi < *numBlobs; bi++ {
		if ac.blobKeys[bi] == blob {
			return bi
		}
	}
	if *numBlobs >= len(ac.blobKeys) {
		return -1
	}
	bi := *numBlobs
	*numBlobs++
	ac.blobKeys[bi] = blob
	ac.coldBuckets[bi] = ac.coldBuckets[bi][:0]
	ac.coldHotIdx[bi] = 0
	ac.coldCursor[bi] = 0
	return bi
}

func (ac *AdaptiveCache) insertColdCand(bi int, c adaptCand, maxSwaps int) {
	bucket := ac.coldBuckets[bi]
	if len(bucket) < maxSwaps {
		bucket = append(bucket, c)
		ac.coldBuckets[bi] = bucket
		if len(bucket) == 1 || adaptCandColder(ac.coldHotCand[bi], c) {
			ac.coldHotIdx[bi] = len(bucket) - 1
			ac.coldHotCand[bi] = c
		}
		return
	}
	if !adaptCandColder(c, ac.coldHotCand[bi]) {
		return
	}
	bucket[ac.coldHotIdx[bi]] = c
	hotIdx := 0
	for j := 1; j < len(bucket); j++ {
		if adaptCandColder(bucket[hotIdx], bucket[j]) {
			hotIdx = j
		}
	}
	ac.coldHotIdx[bi] = hotIdx
	ac.coldHotCand[bi] = bucket[hotIdx]
}

func (ac *AdaptiveCache) scanAdaptCandidates(e *Engine, maxSwaps int, minHot float32, phase2Ready bool) int {
	ac.hotBuf = ac.hotBuf[:0]
	numBlobs := 0
	e.locMu.RLock()
	locs := e.expertLocs
	meta := e.expertMeta
	for flat, sc := range ac.scoresSnap {
		loc := &locs[flat]
		blob := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize)
		if loc.Tier != TierVRAM {
			if (loc.Tier != TierSSD || phase2Ready) && sc > minHot && loc.PtrGate != nil {
				ac.hotBuf = append(ac.hotBuf, adaptCand{flat: flat, score: sc, blob: blob})
			}
			continue
		}
		bi := ac.findOrAddBlobKey(&numBlobs, blob)
		if bi < 0 {
			continue
		}
		rk := flat
		if flat < len(meta) {
			rk = meta[flat].rank
		}
		ac.insertColdCand(bi, adaptCand{flat: flat, score: sc, rank: rk, blob: blob}, maxSwaps)
	}
	e.locMu.RUnlock()
	if len(ac.hotBuf) == 0 || numBlobs == 0 {
		return 0
	}
	sort.Slice(ac.hotBuf, func(i, j int) bool { return ac.hotBuf[i].score > ac.hotBuf[j].score })
	for bi := range numBlobs {
		bucket := ac.coldBuckets[bi]
		sort.Slice(bucket, func(i, j int) bool { return adaptCandColder(bucket[i], bucket[j]) })
	}
	return numBlobs
}

func hasWritableRAMSlot(e *Engine, hLoc *ExpertLoc, blobSz uint64) bool {
	switch hLoc.Tier {
	case TierRAM:
		return hLoc.SegIdx >= 0 && hLoc.SegIdx < len(e.ramSegs) && e.ramSegs[hLoc.SegIdx] != nil &&
			e.ramSegs[hLoc.SegIdx].Mem != nil && hLoc.Offset+blobSz <= uint64(len(e.ramSegs[hLoc.SegIdx].Mem))
	case TierSpill:
		sp, ok := e.spillSegs[hLoc.SegIdx]
		return ok && sp != nil && sp.Mem != nil && hLoc.Offset+blobSz <= uint64(len(sp.Mem))
	default:
		return false
	}
}

func (ac *AdaptiveCache) tryDirectGTTPtr(e *Engine, hLoc *ExpertLoc, aG, aU uint64) (unsafe.Pointer, bool) {
	if !ac.useSDMA || hLoc.Tier != TierRAM || hLoc.GTTBDAGate == 0 || hLoc.SegIdx < 0 || hLoc.SegIdx >= len(e.ramSegs) {
		return nil, false
	}
	seg := e.ramSegs[hLoc.SegIdx]
	if seg == nil || seg.GTTBuf == nil {
		return nil, false
	}
	pG := seg.GTTPtrOf(hLoc.PtrGate)
	pU := seg.GTTPtrOf(hLoc.PtrUp)
	pD := seg.GTTPtrOf(hLoc.PtrDown)
	if pG != nil && uintptr(pU) == uintptr(pG)+uintptr(aG) && uintptr(pD) == uintptr(pG)+uintptr(aG+aU) {
		return pG, true
	}
	return nil, false
}

func flatInFlight(flat, nIF int, ifArr *[256]int) bool {
	for i := range nIF {
		if ifArr[i] == flat {
			return true
		}
	}
	return false
}

func (ac *AdaptiveCache) findColdBucket(numBlobs int, blobSz uint64) int {
	for k := range numBlobs {
		if ac.blobKeys[k] == blobSz {
			return k
		}
	}
	return -1
}

type adaptPairCtx struct {
	numBlobs    int
	nIF         int
	ifArr       *[256]int
	phase2Ready bool
}

func (ac *AdaptiveCache) tryPairSwapItem(e *Engine, hr adaptCand, ctx adaptPairCtx, stageOff uint64) (pendingSwapItem, bool, bool) {
	if flatInFlight(hr.flat, ctx.nIF, ctx.ifArr) {
		return pendingSwapItem{}, false, false
	}
	hLoc := &e.expertLocs[hr.flat]
	if hLoc.Tier == TierVRAM || hLoc.PtrGate == nil || (hLoc.Tier == TierSSD && !ctx.phase2Ready) {
		return pendingSwapItem{}, false, false
	}
	aG, aU, aD := align64(hLoc.GateSize), align64(hLoc.UpSize), align64(hLoc.DownSize)
	blobSz := aG + aU + aD
	if stageOff+blobSz > adaptStageBytes {
		return pendingSwapItem{}, false, true
	}
	bi := ac.findColdBucket(ctx.numBlobs, blobSz)
	if bi < 0 || ac.coldCursor[bi] >= len(ac.coldBuckets[bi]) {
		return pendingSwapItem{}, false, false
	}
	cv := ac.coldBuckets[bi][ac.coldCursor[bi]]
	if hr.score <= cv.score*1.5+0.25 {
		return pendingSwapItem{}, false, false
	}
	ac.coldCursor[bi]++
	if flatInFlight(cv.flat, ctx.nIF, ctx.ifArr) {
		return pendingSwapItem{}, false, false
	}
	cLoc := &e.expertLocs[cv.flat]
	if cLoc.Tier != TierVRAM {
		return pendingSwapItem{}, false, false
	}
	gttHotPtr, directH2D := ac.tryDirectGTTPtr(e, hLoc, aG, aU)
	vSeg, vOff := cLoc.SegIdx, cLoc.Offset
	return pendingSwapItem{
		hotFlat: hr.flat, coldFlat: cv.flat, vramSeg: vSeg, vramOff: vOff,
		vramPtr: unsafe.Add(e.vramSegs[vSeg].Buf.Ptr, vOff),
		bdaGate: cLoc.BDAGate, bdaUp: cLoc.BDAGate + aG, bdaDown: cLoc.BDAGate + aG + aU,
		hasRAMSlot: hasWritableRAMSlot(e, hLoc, blobSz),
		srcTier:    hLoc.Tier, srcSeg: hLoc.SegIdx, srcOff: hLoc.Offset,
		cAG: align64(cLoc.GateSize), cAU: align64(cLoc.UpSize),
		cBDAG: cLoc.BDAGate, cBDAU: cLoc.BDAUp, cBDAD: cLoc.BDADown,
		stageOff: stageOff, hPtrG: hLoc.PtrGate, hPtrU: hLoc.PtrUp, hPtrD: hLoc.PtrDown,
		gttHotPtr: gttHotPtr, directH2D: directH2D,
		gSz: hLoc.GateSize, uSz: hLoc.UpSize, dSz: hLoc.DownSize,
		aG: aG, aU: aU, blobSz: blobSz,
	}, true, false
}

func (ac *AdaptiveCache) buildAdaptSwapItems(e *Engine, maxSwaps int, ctx adaptPairCtx) ([]pendingSwapItem, bool) {
	items := make([]pendingSwapItem, 0, maxSwaps)
	var stageOff uint64
	anyD2H := false
	e.locMu.RLock()
	defer e.locMu.RUnlock()
	for _, hr := range ac.hotBuf {
		if len(items) >= maxSwaps {
			break
		}
		it, ok, stop := ac.tryPairSwapItem(e, hr, ctx, stageOff)
		if stop {
			break
		}
		if !ok {
			continue
		}
		if it.hasRAMSlot {
			anyD2H = true
		}
		items = append(items, it)
		stageOff += it.blobSz
	}
	return items, anyD2H
}

func (ac *AdaptiveCache) submitAdaptD2HSDMA(sl int, items []pendingSwapItem) {
	var d2hOps int64
	for _, it := range items {
		if it.hasRAMSlot {
			d2hOps++
		}
	}
	if d2hOps == 0 {
		return
	}
	sdmaSig := ac.d2hSig[sl]
	sdmaSig.StoreRelease(d2hOps)
	idx := 0
	for _, it := range items {
		if !it.hasRAMSlot {
			continue
		}
		eng := ac.sdmaEng0
		if ac.sdmaEng1 != 0 && (idx&1) == 1 {
			eng = ac.sdmaEng1
		}
		idx++
		if err := ac.hsaCtx.SDMACopyAsync(unsafe.Add(ac.d2hBuf[sl].Ptr, it.stageOff), it.vramPtr, it.blobSz, hsa.SDMACopyOpts{SrcIsGPU: true, EngineMask: eng, CompSig: sdmaSig}); err != nil {
			sdmaSig.StoreRelease(0)
			ac.pending[sl].subErr = true
			return
		}
	}
	ac.pending[sl].sdmaSig = sdmaSig
}

func (ac *AdaptiveCache) submitAdaptD2HCompute(sl int, items []pendingSwapItem) {
	sigVal := ac.semSeq.Add(1)
	ac.pending[sl].sigVal = sigVal
	cb := ac.cbs[sl]
	ac.hsaCtx.BeginCmd(cb)
	for _, it := range items {
		if !it.hasRAMSlot {
			continue
		}
		pc := isa.CopyVec4PushConst{
			SrcAddr: it.bdaGate,
			DstAddr: ac.d2hBuf[sl].Addr + it.stageOff,
			Count:   uint32(it.blobSz / 16),
			Stride:  128 * 256,
		}
		_ = ac.hsaCtx.RecordDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(128, 1, 1))
	}
	if err := ac.hsaCtx.EndCmd(cb); err != nil {
		ac.pending[sl].subErr = true
		return
	}
	if err := ac.hsaCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, ac.sem, sigVal); err != nil {
		ac.pending[sl].subErr = true
	}
}

type adaptScheduleJob struct {
	sl       int
	maxSwaps int
	minHot   float32
	nIF      int
	ifArr    [256]int
	done     chan struct{}
}

func (ac *AdaptiveCache) runAdaptScheduleWorker(e *Engine, job adaptScheduleJob) {
	defer close(job.done)
	if len(e.auxCPUs) > 0 {
		restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
		defer restore()
	}
	phase2Ready := e.Metrics.Phase2RAMReady.Load()
	numBlobs := ac.scanAdaptCandidates(e, job.maxSwaps, job.minHot, phase2Ready)
	if numBlobs == 0 {
		return
	}
	items, anyD2H := ac.buildAdaptSwapItems(e, job.maxSwaps, adaptPairCtx{numBlobs: numBlobs, nIF: job.nIF, ifArr: &job.ifArr, phase2Ready: phase2Ready})
	if len(items) == 0 {
		return
	}
	for i := range items {
		it := &items[i]
		if it.directH2D {
			continue
		}
		copy(ac.stageMem[job.sl][it.stageOff:it.stageOff+it.gSz], unsafe.Slice((*byte)(it.hPtrG), it.gSz))
		copy(ac.stageMem[job.sl][it.stageOff+it.aG:it.stageOff+it.aG+it.uSz], unsafe.Slice((*byte)(it.hPtrU), it.uSz))
		copy(ac.stageMem[job.sl][it.stageOff+it.aG+it.aU:it.stageOff+it.aG+it.aU+it.dSz], unsafe.Slice((*byte)(it.hPtrD), it.dSz))
	}
	ac.pending[job.sl].items = items
	if !anyD2H {
		return
	}
	ac.q3Mu.Lock()
	defer ac.q3Mu.Unlock()
	if ac.useSDMA {
		ac.submitAdaptD2HSDMA(job.sl, items)
		return
	}
	ac.submitAdaptD2HCompute(job.sl, items)
}

func (ac *AdaptiveCache) collectInFlightExperts(other int) ([256]int, int) {
	var inFlight [256]int
	nInFlight := 0
	if ac.pending[other].stage == adaptStageIdle {
		return inFlight, 0
	}
	for _, pi := range ac.pending[other].items {
		if nInFlight < len(inFlight) {
			inFlight[nInFlight] = pi.hotFlat
			nInFlight++
		}
		if nInFlight < len(inFlight) {
			inFlight[nInFlight] = pi.coldFlat
			nInFlight++
		}
	}
	return inFlight, nInFlight
}

func (ac *AdaptiveCache) scheduleSwapsLocked(e *Engine, effMaxSwaps int, _ int, minHotScore float32) {
	slot := ac.slotCur
	if ac.pending[slot].stage != adaptStageIdle {
		return
	}
	if ac.schedDone != nil {
		select {
		case <-ac.schedDone:
			ac.schedDone = nil
		default:
			return
		}
	}
	if ac.d2hCopyDone[slot] != nil {
		select {
		case <-ac.d2hCopyDone[slot]:
			ac.d2hCopyDone[slot] = nil
		default:
			return
		}
	}
	copy(ac.scoresSnap, ac.scores)
	other := 1 - slot
	inFlight, nInFlight := ac.collectInFlightExperts(other)
	doneCh := make(chan struct{})
	ac.pending[slot] = pendingAdaptBatch{
		stage:   adaptStageD2H,
		waitWin: ac.windows + 1,
		doneCh:  doneCh,
	}
	ac.schedDone = doneCh
	ac.slotCur = other
	go ac.runAdaptScheduleWorker(e, adaptScheduleJob{sl: slot, maxSwaps: effMaxSwaps, minHot: minHotScore, nIF: nInFlight, ifArr: inFlight, done: doneCh})
}
