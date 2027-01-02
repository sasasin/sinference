package engine

import (
	"fmt"
	"math"
	"os"
	"sort"
	"sync"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference-core/iouring"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// ShrinkVRAMSegments frees up to count tail 512 MiB VRAM segments down to floor_seg_bytes.
func (e *Engine) ShrinkVRAMSegments(count int, sysRAMKeepMiB uint64) (shrunkSegs, spilledExperts, ssdDropped int, err error) {
	if count <= 0 {
		return 0, 0, 0, nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	e.prepareElasticOpLocked()

	floorSegs := int(ceilSegmentBytes(e.vramFloorBytes) / SegmentBytes)
	for shrunkSegs < count && len(e.vramSegs) > floorSegs {
		sp, sd, errOne := e.shrinkTailVRAMSegmentLocked(sysRAMKeepMiB)
		if errOne != nil {
			return shrunkSegs, spilledExperts, ssdDropped, errOne
		}
		shrunkSegs++
		spilledExperts += sp
		ssdDropped += sd
	}
	e.refreshTierMetricsLocked()
	e.syncAllExpertTable()
	return shrunkSegs, spilledExperts, ssdDropped, nil
}

type tailVRAMItem struct {
	flat   int
	vOff   uint64
	aG, aU uint64
	gSz    uint64
	uSz    uint64
	dSz    uint64
	blobSz uint64
}

func (e *Engine) collectTailVRAMItems(tailIdx int) ([]tailVRAMItem, uint64) {
	var items []tailVRAMItem
	var liveBytes uint64
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM && loc.SegIdx == tailIdx {
			aG, aU, aD := align64(loc.GateSize), align64(loc.UpSize), align64(loc.DownSize)
			blob := aG + aU + aD
			items = append(items, tailVRAMItem{
				flat: flat, vOff: loc.Offset, aG: aG, aU: aU,
				gSz: loc.GateSize, uSz: loc.UpSize, dSz: loc.DownSize, blobSz: blob,
			})
			liveBytes += blob
		}
	}
	e.locMu.RUnlock()
	sort.Slice(items, func(i, j int) bool { return items[i].vOff < items[j].vOff })
	return items, liveBytes
}

func (e *Engine) ensureSpillHeadroomLocked(needBytes, sysRAMKeepMiB uint64) bool {
	if needBytes == 0 {
		return false
	}
	sysKeepBytes := sysRAMKeepMiB * (1 << 20)
	if sysKeepBytes == 0 {
		return ReadMemAvailableBytes() >= needBytes+(1<<30)
	}
	for ReadMemAvailableBytes() < sysKeepBytes+needBytes {
		if shrunk, _ := e.shrinkPLESlabsDirect(1); shrunk == 0 {
			break
		}
	}
	for ReadMemAvailableBytes() < sysKeepBytes+needBytes {
		if e.dropOldestCheckpoint(e.activeSession) == 0 {
			break
		}
	}
	for ReadMemAvailableBytes() < sysKeepBytes+needBytes {
		if freed, _ := e.shrinkColdestRegularRAMLocked(); freed == 0 {
			break
		}
	}
	return ReadMemAvailableBytes() >= sysKeepBytes+needBytes
}

func (e *Engine) copyTailToSpillSegment(tailSeg *VRAMSegment, spSeg *SpillSegment, items []tailVRAMItem, contiguous bool) error {
	if contiguous {
		return e.copyVRAMToHostLocked(tailSeg.Buf, 0, spSeg.Mem[:tailSeg.Used])
	}
	cur := uint64(0)
	for _, it := range items {
		if err := e.copyVRAMToHostLocked(tailSeg.Buf, it.vOff, spSeg.Mem[cur:cur+it.blobSz]); err != nil {
			return err
		}
		cur += it.blobSz
	}
	return nil
}

func (e *Engine) publishSpilledItemsLocked(spID int, spSeg *SpillSegment, items []tailVRAMItem, liveBytes uint64, contiguous bool) int {
	e.locMu.Lock()
	cur := uint64(0)
	for _, it := range items {
		off := cur
		if contiguous {
			off = it.vOff
		}
		loc := &e.expertLocs[it.flat]
		loc.Tier = TierSpill
		loc.SegIdx = spID
		loc.Offset = off
		loc.BDAGate, loc.BDAUp, loc.BDADown = 0, 0, 0
		loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
		loc.PtrGate = unsafe.Pointer(&spSeg.Mem[off])
		loc.PtrUp = unsafe.Pointer(&spSeg.Mem[off+it.aG])
		loc.PtrDown = unsafe.Pointer(&spSeg.Mem[off+it.aG+it.aU])
		cur += it.blobSz
	}
	e.locMu.Unlock()
	spSeg.Used = liveBytes
	spSeg.LiveCount = len(items)
	spSeg.TotalCount = len(items)
	if contiguous {
		spSeg.Contiguous = true
		spItems := make([]spillExpertItem, len(items))
		for i, it := range items {
			spItems[i] = spillExpertItem{flat: it.flat, off: it.vOff, aG: it.aG, aU: it.aU}
		}
		spSeg.Items = spItems
	}
	if e.spillSegs == nil {
		e.spillSegs = make(map[int]*SpillSegment)
	}
	e.spillSegs[spID] = spSeg
	return len(items)
}

func (e *Engine) dropTailItemsToSSDLocked(items []tailVRAMItem) int {
	e.locMu.Lock()
	for _, it := range items {
		l := it.flat / e.Cfg.ExpertCount
		eid := uint64(it.flat % e.Cfg.ExpertCount)
		pG, pU, pD := e.shard2ExpertPtrs(l, eid)
		loc := &e.expertLocs[it.flat]
		loc.Tier = TierSSD
		loc.SegIdx = -1
		loc.Offset = 0
		loc.BDAGate, loc.BDAUp, loc.BDADown = 0, 0, 0
		loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
		loc.PtrGate, loc.PtrUp, loc.PtrDown = pG, pU, pD
	}
	e.locMu.Unlock()
	return len(items)
}

func (e *Engine) shrinkTailVRAMSegmentLocked(sysRAMKeepMiB uint64) (spilled, ssdDropped int, err error) {
	tailIdx := len(e.vramSegs) - 1
	if tailIdx < 0 {
		return 0, 0, nil
	}
	tailSeg := e.vramSegs[tailIdx]
	items, liveBytes := e.collectTailVRAMItems(tailIdx)
	needBytes := (liveBytes + 4095) &^ 4095
	canSpill := len(items) > 0 && e.ensureSpillHeadroomLocked(needBytes, sysRAMKeepMiB)
	if canSpill {
		e.nextSpillID++
		spID := e.nextSpillID
		e.elasticMu.Unlock()
		spSeg, errAlloc := AllocUnpinnedSpillSegment(spID, needBytes)
		var d2hErr error
		contiguous := false
		if errAlloc == nil {
			contiguous = liveBytes == tailSeg.Used && tailSeg.Used <= spSeg.Cap
			d2hErr = e.copyTailToSpillSegment(tailSeg, spSeg, items, contiguous)
		}
		e.elasticMu.Lock()
		switch {
		case errAlloc != nil:
			canSpill = false
		case d2hErr != nil:
			spSeg.Free()
			canSpill = false
		default:
			spilled = e.publishSpilledItemsLocked(spID, spSeg, items, liveBytes, contiguous)
		}
	}
	if !canSpill && len(items) > 0 {
		ssdDropped = e.dropTailItemsToSSDLocked(items)
	}
	tailSeg.Buf.Free()
	e.vramSegs = e.vramSegs[:tailIdx]
	return spilled, ssdDropped, nil
}

// GrowVRAMOneSegment allocates 1 discrete 512 MiB VRAM segment and restores hottest off-VRAM experts.
func (e *Engine) GrowVRAMOneSegment() (restored int, compactedSegs int, reclaimedBytes uint64, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	return e.growVRAMOneSegmentLocked()
}

func (e *Engine) reclaimAutoSpilledPrefillVRAM(stPos int) {
	e.reclaimAutoSpilledPrefillVRAMForSession(e.activeSession, stPos)
}

func (e *Engine) releaseLargePrefillOwnLocked() (freed uint64, didPrep bool) {
	ownBytes := e.ownRegionBytesLocked()
	isLargeOwn := e.pf != nil && ((e.pf.ws != nil && e.pf.ws.MaxTokens() > 2048) || (e.pf.ring != nil && e.pf.ring.NumSlots() > 128))
	if ownBytes == 0 || (!isLargeOwn && e.pfAutoSpilledSegs < 4) {
		return 0, false
	}
	e.prepareElasticOpLocked()
	if e.pf != nil {
		if e.pf.ws != nil {
			freed += e.pf.ws.TotalVRAMBytes
			e.pf.ws.Close()
			e.pf.ws = nil
		}
		if e.pf.ring != nil {
			freed += uint64(e.pf.ring.NumSlots()) * e.pf.ring.SlotBytes()
			e.pf.ring.Close()
			e.pf.ring = nil
		}
		e.pf.wsCapped = false
		e.pf.ringAutoUpgraded = false
	}
	return freed, true
}

func (e *Engine) restoreSpilledSegmentsLoopLocked(availEst *uint64, keepReserve uint64, freedBytes uint64, didPrep *bool) int {
	grewSegs := 0
	for e.pfAutoSpilledSegs > 0 && len(e.spillSegs) > 0 && len(e.vramSegs) < e.vramMaxSegs {
		if *availEst < keepReserve+SegmentBytes {
			break
		}
		if !*didPrep {
			e.prepareElasticOpLocked()
			*didPrep = true
		}
		_, okFast, err := e.restoreOneContiguousSpillLocked()
		if err != nil {
			break
		}
		if !okFast {
			restored, _, _, err := e.growVRAMOneSegmentCoreLocked(false, false, false)
			if err != nil || restored == 0 {
				break
			}
		}
		grewSegs++
		if *availEst >= SegmentBytes {
			*availEst -= SegmentBytes
		} else {
			*availEst = 0
		}
		if freedBytes == 0 {
			if _, liveFree := e.QueryVRAMFreeBytes(); liveFree < *availEst {
				*availEst = liveFree
			}
		}
	}
	return grewSegs
}

func (e *Engine) reclaimAutoSpilledPrefillVRAMForSession(st *SessionState, _ int) {
	if e.ownRegionShed {
		return
	}
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	if st == nil {
		st = e.activeSession
	}
	hasKVStage := e.kvPfStageK != nil
	hasAutoSpill := e.pfAutoSpilledSegs > 0 && len(e.spillSegs) > 0 && len(e.vramSegs) < e.vramMaxSegs
	hasGTTIdx := e.hasGTTIdxPoolS8(st)
	if !hasKVStage && !hasAutoSpill && !hasGTTIdx {
		if len(e.spillSegs) == 0 {
			e.pfAutoSpilledSegs = 0
		}
		return
	}
	_, freeBefore := e.QueryVRAMFreeBytes()
	var freedBytes uint64
	if hasKVStage {
		_ = e.waitKVPrefetch()
		freedBytes += e.freeKVPrefillStage()
	}
	if !hasAutoSpill && !hasGTTIdx {
		if len(e.spillSegs) == 0 {
			e.pfAutoSpilledSegs = 0
		}
		return
	}
	freedOwn, didPrep := e.releaseLargePrefillOwnLocked()
	freedBytes += freedOwn
	keepReserve := max(e.keepVRAMMiB<<20, uint64(384<<20))
	_, freeAfter := e.QueryVRAMFreeBytes()
	availEst := freeAfter
	if freedBytes > 0 && freeBefore+freedBytes > availEst {
		availEst = freeBefore + freedBytes
	}
	if st != nil {
		st.idxPoolPromoteTriedGen = 0
	}
	_, shrunkForIdx, _ := e.promoteSessionIdxPoolS8ToVRAMLocked(st, &availEst, keepReserve, &didPrep)
	grewSegs := e.restoreSpilledSegmentsLoopLocked(&availEst, keepReserve, freedBytes, &didPrep)
	if grewSegs > 0 || shrunkForIdx > 0 {
		if grewSegs > 0 {
			_, _, _ = e.compactSpillLocked()
		}
		vramCnt, _, _, _, _ := e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
		if len(e.vramSegs) >= e.vramMaxSegs || vramCnt >= e.Cfg.BlockCount*e.Cfg.ExpertCount {
			e.ownRegionShed = false
		}
	}
	if len(e.spillSegs) == 0 {
		e.pfAutoSpilledSegs = 0
	}
}

func (e *Engine) restoreOneContiguousSpillLocked() (restored int, ok bool, err error) {
	var bestID int
	var bestSp *SpillSegment
	for id, sp := range e.spillSegs {
		if sp == nil || !sp.Contiguous || sp.Mem == nil || sp.LiveCount != sp.TotalCount || sp.TotalCount == 0 || sp.Used == 0 || sp.Used > SegmentBytes || len(sp.Items) != sp.TotalCount {
			continue
		}
		if bestSp == nil || id > bestID {
			bestID, bestSp = id, sp
		}
	}
	if bestSp == nil {
		return 0, false, nil
	}
	e.locMu.RLock()
	intact := true
	for _, it := range bestSp.Items {
		loc := &e.expertLocs[it.flat]
		if loc.Tier != TierSpill || loc.SegIdx != bestID || loc.Offset != it.off {
			intact = false
			break
		}
	}
	e.locMu.RUnlock()
	if !intact {
		bestSp.Contiguous, bestSp.Items = false, nil
		return 0, false, nil
	}
	b, err := e.hsaCtx.AllocVRAM(SegmentBytes)
	if err != nil {
		if b, err = e.hsaCtx.AllocVRAM(SegmentBytes); err != nil {
			return 0, true, fmt.Errorf("alloc VRAM fast-restore segment: %w", err)
		}
	}
	if err := e.copyHostToVRAMLocked(b, 0, bestSp.Mem[:bestSp.Used]); err != nil {
		b.Free()
		return 0, true, err
	}
	newSegIdx := len(e.vramSegs)
	e.vramSegs = append(e.vramSegs, &VRAMSegment{Buf: b, Used: bestSp.Used})
	e.locMu.Lock()
	for _, it := range bestSp.Items {
		loc := &e.expertLocs[it.flat]
		loc.Tier, loc.SegIdx, loc.Offset = TierVRAM, newSegIdx, it.off
		loc.BDAGate, loc.BDAUp, loc.BDADown = b.Addr+it.off, b.Addr+it.off+it.aG, b.Addr+it.off+it.aG+it.aU
		loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
		loc.PtrGate, loc.PtrUp, loc.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(it.flat)
	}
	e.locMu.Unlock()
	if e.pfAutoSpilledSegs > 0 {
		e.pfAutoSpilledSegs--
	}
	bestSp.LiveCount = 0
	bestSp.Free()
	delete(e.spillSegs, bestID)
	return len(bestSp.Items), true, nil
}

type growCand struct {
	flat    int
	tier    ExpertTier
	spillID int
	rank    int
	adaptSc float32
	blobSz  uint64
	aG, aU  uint64
	gSz     uint64
	uSz     uint64
	dSz     uint64
	ptrG    unsafe.Pointer
	ptrU    unsafe.Pointer
	ptrD    unsafe.Pointer
}

type growPlacedItem struct {
	cand       growCand
	off        uint64
	inBatchOff uint64
}

type growH2DBatch struct {
	startIdx int
	endIdx   int
	segStart uint64
	byteLen  uint64
	hasSSD   bool
}

func (e *Engine) collectGrowCandidates() []growCand {
	cands := make([]growCand, 0, 1024)
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM {
			continue
		}
		aG, aU, aD := align64(loc.GateSize), align64(loc.UpSize), align64(loc.DownSize)
		var sc float32
		if e.adapt != nil && flat < len(e.adapt.scores) {
			sc = e.adapt.scores[flat]
		}
		rk := flat
		if flat < len(e.expertMeta) {
			rk = e.expertMeta[flat].rank
		}
		cands = append(cands, growCand{
			flat: flat, tier: loc.Tier, spillID: loc.SegIdx, rank: rk, adaptSc: sc,
			blobSz: aG + aU + aD, aG: aG, aU: aU,
			gSz: loc.GateSize, uSz: loc.UpSize, dSz: loc.DownSize,
			ptrG: loc.PtrGate, ptrU: loc.PtrUp, ptrD: loc.PtrDown,
		})
	}
	e.locMu.RUnlock()
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].tier != cands[j].tier {
			return cands[i].tier > cands[j].tier
		}
		if cands[i].adaptSc != cands[j].adaptSc {
			return cands[i].adaptSc > cands[j].adaptSc
		}
		return cands[i].rank < cands[j].rank
	})
	return cands
}

func chooseGrowCandidates(cands []growCand) ([]growPlacedItem, []growH2DBatch, uint64, bool) {
	var chosen []growCand
	var used uint64
	needSSD := false
	for _, c := range cands {
		if used+c.blobSz > SegmentBytes {
			continue
		}
		chosen = append(chosen, c)
		used += c.blobSz
		if c.tier == TierSSD {
			needSSD = true
		}
		if SegmentBytes-used < (512 << 10) {
			break
		}
	}
	placed := make([]growPlacedItem, 0, len(chosen))
	var batches []growH2DBatch
	var segOff, curSegStart, curLen uint64
	curStartIdx := 0
	curHasSSD := false
	for _, c := range chosen {
		if curLen > 0 && curLen+c.blobSz > elasticBounceBytes {
			batches = append(batches, growH2DBatch{startIdx: curStartIdx, endIdx: len(placed), segStart: curSegStart, byteLen: curLen, hasSSD: curHasSSD})
			curStartIdx, curSegStart, curLen, curHasSSD = len(placed), segOff, 0, false
		}
		placed = append(placed, growPlacedItem{cand: c, off: segOff, inBatchOff: curLen})
		if c.tier == TierSSD {
			curHasSSD = true
		}
		segOff += c.blobSz
		curLen += c.blobSz
	}
	if curLen > 0 {
		batches = append(batches, growH2DBatch{startIdx: curStartIdx, endIdx: len(placed), segStart: curSegStart, byteLen: curLen, hasSSD: curHasSSD})
	}
	return placed, batches, segOff, needSSD
}

func (e *Engine) openGrowDirectSSD(needSSD bool) (*os.File, []byte) {
	if !needSSD || e.shard2Path == "" {
		return nil, nil
	}
	f, _, errOpen := iouring.OpenDirect(e.shard2Path)
	if errOpen != nil {
		return nil, nil
	}
	mb, errM := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if errM != nil {
		_ = f.Close()
		return nil, nil
	}
	return f, mb
}

func copyGrowItem(mem []byte, it growPlacedItem) {
	c := it.cand
	dst := mem[it.inBatchOff : it.inBatchOff+c.blobSz]
	copy(dst[0:c.gSz], unsafe.Slice((*byte)(c.ptrG), c.gSz))
	copy(dst[c.aG:c.aG+c.uSz], unsafe.Slice((*byte)(c.ptrU), c.uSz))
	copy(dst[c.aG+c.aU:c.aG+c.aU+c.dSz], unsafe.Slice((*byte)(c.ptrD), c.dSz))
}

func (e *Engine) fillGrowBounceSSD(mem []byte, items []growPlacedItem, directFD int, directBounce []byte) error {
	for _, it := range items {
		c := it.cand
		if c.tier != TierSSD || c.flat >= len(e.expertMeta) {
			copyGrowItem(mem, it)
			continue
		}
		dst := mem[it.inBatchOff : it.inBatchOff+c.blobSz]
		meta := &e.expertMeta[c.flat]
		if err := directReadInto(directFD, meta.gFileOff, dst[0:c.gSz], directBounce); err != nil {
			return err
		}
		if err := directReadInto(directFD, meta.uFileOff, dst[c.aG:c.aG+c.uSz], directBounce); err != nil {
			return err
		}
		if err := directReadInto(directFD, meta.dFileOff, dst[c.aG+c.aU:c.aG+c.aU+c.dSz], directBounce); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) fillGrowBounceBatch(mem []byte, items []growPlacedItem, hasSSD bool, directFD int, directBounce []byte) error {
	if hasSSD && directBounce != nil {
		return e.fillGrowBounceSSD(mem, items, directFD, directBounce)
	}
	nW := min(len(items), 8)
	if nW <= 1 {
		for _, it := range items {
			copyGrowItem(mem, it)
		}
		return nil
	}
	var wg sync.WaitGroup
	perW := (len(items) + nW - 1) / nW
	for w := range nW {
		s := w * perW
		if s >= len(items) {
			break
		}
		sub := items[s:min(s+perW, len(items))]
		wg.Go(func() {
			for _, it := range sub {
				copyGrowItem(mem, it)
			}
		})
	}
	wg.Wait()
	return nil
}

func (e *Engine) uploadGrowBatchesLocked(b *hsa.Buffer, placed []growPlacedItem, batches []growH2DBatch, directFD int, directBounce []byte) error {
	qIdx := e.elasticQueueIdx()
	var slotSem [2]uint64
	for bi, bat := range batches {
		slot := bi & 1
		if slotSem[slot] > 0 {
			if err := e.hsaCtx.WaitTimeline(e.elasticSem, slotSem[slot], math.MaxUint64); err != nil {
				return err
			}
		}
		mem := e.elasticBounceMem[slot]
		if err := e.fillGrowBounceBatch(mem, placed[bat.startIdx:bat.endIdx], bat.hasSSD, directFD, directBounce); err != nil {
			_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
			return err
		}
		aligned := (bat.byteLen + 15) &^ 15
		clear(mem[bat.byteLen:aligned])
		pc := isa.CopyVec4PushConst{
			SrcAddr: e.elasticBounceBuf[slot].Addr, DstAddr: b.Addr + bat.segStart,
			Count: uint32(aligned / 16), Stride: 512 * 256,
		}
		cb := e.elasticCB[slot]
		e.hsaCtx.BeginCmd(cb)
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(512, 1, 1))
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
			return err
		}
		e.elasticSemSeq++
		sig := e.elasticSemSeq
		if err := e.hsaCtx.SubmitTimeline(qIdx, cb, nil, 0, e.elasticSem, sig); err != nil {
			_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
			return err
		}
		slotSem[slot] = sig
	}
	if e.elasticSemSeq > 0 {
		return e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
	}
	return nil
}

func (e *Engine) publishGrownExpertsLocked(b *hsa.Buffer, placed []growPlacedItem, segOff uint64) {
	newSegIdx := len(e.vramSegs)
	e.vramSegs = append(e.vramSegs, &VRAMSegment{Buf: b, Used: segOff})
	e.locMu.Lock()
	for _, p := range placed {
		loc := &e.expertLocs[p.cand.flat]
		if loc.Tier == TierSpill {
			if sp, ok := e.spillSegs[loc.SegIdx]; ok && sp != nil {
				sp.Contiguous, sp.Items = false, nil
				if sp.LiveCount > 0 {
					sp.LiveCount--
				}
			}
		}
		loc.Tier, loc.SegIdx, loc.Offset = TierVRAM, newSegIdx, p.off
		loc.BDAGate, loc.BDAUp, loc.BDADown = b.Addr+p.off, b.Addr+p.off+p.cand.aG, b.Addr+p.off+p.cand.aG+p.cand.aU
		loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
		loc.PtrGate, loc.PtrUp, loc.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(p.cand.flat)
	}
	e.locMu.Unlock()
}

func (e *Engine) growVRAMOneSegmentLocked() (restored int, compactedSegs int, reclaimedBytes uint64, err error) {
	return e.growVRAMOneSegmentCoreLocked(true, true, true)
}

func (e *Engine) growVRAMOneSegmentCoreLocked(runPrep, runCompact, runSync bool) (restored int, compactedSegs int, reclaimedBytes uint64, err error) {
	if runPrep {
		e.prepareElasticOpLocked()
	}
	if len(e.vramSegs) >= e.vramMaxSegs {
		e.ownRegionShed = false
		return 0, 0, 0, nil
	}
	cands := e.collectGrowCandidates()
	if len(cands) == 0 {
		e.ownRegionShed = false
		return 0, 0, 0, nil
	}
	placed, batches, segOff, needSSD := chooseGrowCandidates(cands)
	if len(placed) == 0 {
		return 0, 0, 0, nil
	}
	b, err := e.hsaCtx.AllocVRAM(SegmentBytes)
	if err != nil {
		if b, err = e.hsaCtx.AllocVRAM(SegmentBytes); err != nil {
			return 0, 0, 0, fmt.Errorf("alloc VRAM grow segment: %w", err)
		}
	}
	if err := e.ensureElasticBounce(); err != nil {
		b.Free()
		return 0, 0, 0, err
	}
	directFile, directBounce := e.openGrowDirectSSD(needSSD)
	var directFD int
	if directFile != nil {
		directFD = int(directFile.Fd())
		defer func() { _ = directFile.Close() }()
	}
	if directBounce != nil {
		defer func() { _ = syscall.Munmap(directBounce) }()
	}
	if err := e.uploadGrowBatchesLocked(b, placed, batches, directFD, directBounce); err != nil {
		b.Free()
		return 0, 0, 0, err
	}
	e.publishGrownExpertsLocked(b, placed, segOff)
	if e.pfAutoSpilledSegs > 0 {
		e.pfAutoSpilledSegs--
	}
	reclaimedEmpty := e.freeEmptySpillLocked()
	var compSegs int
	var reclaimedComp uint64
	if runCompact {
		compSegs, reclaimedComp, _ = e.compactSpillLocked()
	}
	if len(e.spillSegs) == 0 {
		e.pfAutoSpilledSegs = 0
	}
	if runSync {
		vramCnt, _, _, _, _ := e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
		if len(e.vramSegs) >= e.vramMaxSegs || vramCnt >= e.Cfg.BlockCount*e.Cfg.ExpertCount {
			e.ownRegionShed = false
		}
	}
	return len(placed), compSegs, reclaimedEmpty + reclaimedComp, nil
}

func (e *Engine) freeEmptySpillLocked() uint64 {
	var freed uint64
	for id, sp := range e.spillSegs {
		if sp == nil {
			delete(e.spillSegs, id)
			continue
		}
		if sp.LiveCount <= 0 {
			freed += sp.Cap
			sp.Free()
			delete(e.spillSegs, id)
		}
	}
	return freed
}

// CompactSpillSegments compacts fragmented unpinned spill segments whose live survival rate is < 50%.
func (e *Engine) CompactSpillSegments() (compactedSegs int, reclaimedBytes uint64, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	e.prepareElasticOpLocked()
	freedEmpty := e.freeEmptySpillLocked()
	c, rec, err := e.compactSpillLocked()
	e.refreshTierMetricsLocked()
	return c, freedEmpty + rec, err
}

type spillSurvItem struct {
	flat   int
	aG, aU uint64
	gSz    uint64
	uSz    uint64
	dSz    uint64
	blobSz uint64
	ptrG   unsafe.Pointer
	ptrU   unsafe.Pointer
	ptrD   unsafe.Pointer
}

func (e *Engine) findFragmentedSpillSegs() (map[int]bool, uint64, int) {
	livePerSeg := make(map[int]int, len(e.spillSegs))
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierSpill {
			livePerSeg[loc.SegIdx]++
		}
	}
	e.locMu.RUnlock()
	fragIDs := make(map[int]bool)
	var oldCap uint64
	compacted := 0
	for id, sp := range e.spillSegs {
		if sp == nil {
			continue
		}
		sp.LiveCount = livePerSeg[id]
		if sp.LiveCount == 0 {
			oldCap += sp.Cap
			sp.Free()
			delete(e.spillSegs, id)
			compacted++
		} else if sp.TotalCount > 0 && sp.LiveCount*2 < sp.TotalCount {
			fragIDs[id] = true
			oldCap += sp.Cap
		}
	}
	return fragIDs, oldCap, compacted
}

func (e *Engine) collectSpillSurvivors(fragIDs map[int]bool) ([]spillSurvItem, uint64) {
	var survivors []spillSurvItem
	var compactBytes uint64
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierSpill && fragIDs[loc.SegIdx] {
			aG, aU, aD := align64(loc.GateSize), align64(loc.UpSize), align64(loc.DownSize)
			blob := aG + aU + aD
			survivors = append(survivors, spillSurvItem{
				flat: flat, aG: aG, aU: aU, gSz: loc.GateSize, uSz: loc.UpSize, dSz: loc.DownSize,
				blobSz: blob, ptrG: loc.PtrGate, ptrU: loc.PtrUp, ptrD: loc.PtrDown,
			})
			compactBytes += blob
		}
	}
	e.locMu.RUnlock()
	return survivors, compactBytes
}

func copySpillSurvivorsParallel(newMem []byte, survivors []spillSurvItem) ([]uint64, uint64) {
	var cur uint64
	offs := make([]uint64, len(survivors))
	for i, s := range survivors {
		offs[i] = cur
		cur += s.blobSz
	}
	copyOne := func(i int) {
		s, off := survivors[i], offs[i]
		copy(newMem[off:off+s.gSz], unsafe.Slice((*byte)(s.ptrG), s.gSz))
		copy(newMem[off+s.aG:off+s.aG+s.uSz], unsafe.Slice((*byte)(s.ptrU), s.uSz))
		copy(newMem[off+s.aG+s.aU:off+s.aG+s.aU+s.dSz], unsafe.Slice((*byte)(s.ptrD), s.dSz))
	}
	nW := min(len(survivors), 8)
	if nW <= 1 {
		for i := range survivors {
			copyOne(i)
		}
		return offs, cur
	}
	var wg sync.WaitGroup
	perW := (len(survivors) + nW - 1) / nW
	for w := range nW {
		st := w * perW
		if st >= len(survivors) {
			break
		}
		en := min(st+perW, len(survivors))
		wg.Go(func() {
			for i := st; i < en; i++ {
				copyOne(i)
			}
		})
	}
	wg.Wait()
	return offs, cur
}

func (e *Engine) compactSpillLocked() (compactedSegs int, reclaimedBytes uint64, err error) {
	if len(e.spillSegs) == 0 {
		return 0, 0, nil
	}
	fragIDs, oldCap, compactedSegs := e.findFragmentedSpillSegs()
	if len(fragIDs) == 0 {
		e.spillReclaimedBytes += int64(oldCap)
		return compactedSegs, oldCap, nil
	}
	survivors, compactBytes := e.collectSpillSurvivors(fragIDs)
	if len(survivors) == 0 {
		for id := range fragIDs {
			if sp := e.spillSegs[id]; sp != nil {
				sp.Free()
				delete(e.spillSegs, id)
				compactedSegs++
			}
		}
		e.spillCompactions++
		e.spillReclaimedBytes += int64(oldCap)
		return compactedSegs, oldCap, nil
	}
	e.nextSpillID++
	newID := e.nextSpillID
	newSeg, err := AllocUnpinnedSpillSegment(newID, compactBytes)
	if err != nil {
		return compactedSegs, 0, err
	}
	offs, used := copySpillSurvivorsParallel(newSeg.Mem, survivors)
	newSeg.Used, newSeg.LiveCount, newSeg.TotalCount = used, len(survivors), len(survivors)
	e.locMu.Lock()
	for i, s := range survivors {
		off := offs[i]
		loc := &e.expertLocs[s.flat]
		loc.Tier, loc.SegIdx, loc.Offset = TierSpill, newID, off
		loc.PtrGate = unsafe.Pointer(&newSeg.Mem[off])
		loc.PtrUp = unsafe.Pointer(&newSeg.Mem[off+s.aG])
		loc.PtrDown = unsafe.Pointer(&newSeg.Mem[off+s.aG+s.aU])
	}
	e.locMu.Unlock()
	e.spillSegs[newID] = newSeg
	for id := range fragIDs {
		if sp := e.spillSegs[id]; sp != nil {
			sp.Free()
			delete(e.spillSegs, id)
			compactedSegs++
		}
	}
	var reclaimed uint64
	if oldCap > newSeg.Cap {
		reclaimed = oldCap - newSeg.Cap
	}
	e.spillCompactions++
	e.spillReclaimedBytes += int64(reclaimed)
	return compactedSegs, reclaimed, nil
}
