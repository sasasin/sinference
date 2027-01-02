package engine

import (
	"fmt"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference-core/diag"
	"github.com/sasasin/sinference-core/iouring"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
)

// ShrinkRAMSegments demotes up to count coldest SysRAM segments to Tier 3 SSD via munmap.
func (e *Engine) ShrinkRAMSegments(count int) (shrunk int, freedBytes uint64) {
	if count <= 0 {
		return 0, 0
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	e.prepareElasticOpLocked()
	e.stopPhase2RAMLocked()

	for shrunk < count {
		if fb, ok := e.shrinkColdestRegularRAMLocked(); ok {
			shrunk++
			freedBytes += fb
			continue
		}
		if fbSpill, okSpill := e.shrinkColdestSpillLocked(); okSpill {
			shrunk++
			freedBytes += fbSpill
			continue
		}
		break
	}
	e.refreshTierMetricsLocked()
	return shrunk, freedBytes
}

func (e *Engine) shrinkPLESlabsDirect(count int) (int, uint64) {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil || count <= 0 {
		return 0, 0
	}
	return e.pleReader.SlabCache().ShrinkSlabs(count)
}

// ShrinkPLESlabs releases 128 MiB PLE hot cache slabs (3-gram first) to recover deficitMiB of SysRAM.
func (e *Engine) ShrinkPLESlabs(deficitMiB uint64) (shrunkSlabs int, freedBytes uint64) {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return 0, 0
	}
	if deficitMiB == 0 {
		return e.pleReader.SlabCache().ShrinkSlabs(1)
	}
	return e.pleReader.SlabCache().ShrinkTargetBytes(deficitMiB << 20)
}

// GrowPLEOneSlab raises the PLE hot cache slab limit by 1 (128 MiB) when eviction pressure exists.
func (e *Engine) GrowPLEOneSlab() (grown int, poolKind string) {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil || !e.Metrics.Phase2RAMReady.Load() {
		return 0, ""
	}
	return e.pleReader.SlabCache().GrowOneSlab()
}

// maybeGrowPLECacheOnDemand expands PLE hot cache slab limits at large Prefill chunk boundaries.
func (e *Engine) maybeGrowPLECacheOnDemand() (grown2g, grown3g int) {
	if e == nil || e.pleReader == nil {
		return 0, 0
	}
	sc := e.pleReader.SlabCache()
	if sc == nil || !e.Metrics.Phase2RAMReady.Load() || !sc.CanGrow() {
		return 0, 0
	}
	e.locMu.RLock()
	hasUnloadedRAM := false
	for _, s := range e.ramSegs {
		if s != nil && s.Mem == nil && len(s.Plan) > 0 {
			hasUnloadedRAM = true
			break
		}
	}
	e.locMu.RUnlock()
	if hasUnloadedRAM {
		return 0, 0
	}
	keepMiB := e.elasticSysRAMKeepMiB
	if keepMiB == 0 {
		keepMiB = 4096
	}
	pleHighBytes := (keepMiB + 2048) << 20
	availBytes := ReadMemAvailableBytes()
	if availBytes < pleHighBytes+plecache.PLESlabBytes {
		return 0, 0
	}
	availSlabs := int((availBytes - pleHighBytes) / plecache.PLESlabBytes)
	g2, g3 := sc.GrowDemandSlabs(min(availSlabs, 2))
	if (g2 > 0 || g3 > 0) && diag.Enabled(diag.Elastic) {
		st := sc.Stats()
		diag.Printf(diag.Elastic, "[elastic] event=move dir=storage->sysram action=grow_ple trigger=prefill_demand grown_2g=%d grown_3g=%d ram_avail_mib=%d keep_mib=%d ple_limit=%d/%d hit_rate=%.2f%%",
			g2, g3, availBytes>>20, keepMiB, st.LimitSlabs, st.MaxSlabs, st.HitRate*100)
	}
	return g2, g3
}

// PLECacheStats returns live 128 MiB slab PLE hot cache telemetry.
func (e *Engine) PLECacheStats() plecache.PLECacheStats {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return plecache.PLECacheStats{}
	}
	return e.pleReader.SlabCache().Stats()
}

// startPLECachePreload streams the opt-in persistent PLE cache file in the background after Phase 2.
func (e *Engine) startPLECachePreload() {
	if e == nil || e.pleCacheFile == "" || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return
	}
	e.plePreloadOnce.Do(func() {
		e.plePreloadWG.Go(func() {
			if e.plePreloadCancel.Load() {
				return
			}
			sc := e.pleReader.SlabCache()
			if sc == nil {
				return
			}
			keepBytes := (e.elasticSysRAMKeepMiB + 2048) << 20
			if e.elasticSysRAMKeepMiB == 0 {
				keepBytes = 4096 << 20
			}
			avail := ReadMemAvailableBytes()
			if avail <= keepBytes {
				diag.Printf(diag.Elastic, "[elastic] event=ple_preload status=skipped reason=low_sysram ram_avail_mib=%d keep_mib=%d",
					avail>>20, keepBytes>>20)
				return
			}
			loaded, reason, err := sc.LoadFile(e.pleCacheFile, int64(avail-keepBytes), e.pleCacheMeta, &e.plePreloadCancel)
			if err != nil {
				diag.Printf(diag.Elastic, "[elastic] event=ple_preload status=error file=%q err=%v", e.pleCacheFile, err)
				return
			}
			if reason != "" {
				diag.Printf(diag.Elastic, "[elastic] event=ple_preload status=ignored file=%q reason=%s", e.pleCacheFile, reason)
				return
			}
			if loaded > 0 {
				diag.Printf(diag.Elastic, "[elastic] event=ple_preload status=done file=%q sets=%d ram_avail_mib=%d->%d",
					e.pleCacheFile, loaded, avail>>20, ReadMemAvailableBytes()>>20)
			}
		})
	})
}

// SavePLECacheIfDirty atomically persists hot PLE n-gram sets to Options.PLECacheFile when enabled.
func (e *Engine) SavePLECacheIfDirty(periodic bool) (savedSets int, err error) {
	if e == nil || e.pleCacheFile == "" || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return 0, nil
	}
	sc := e.pleReader.SlabCache()
	minDelta := int64(1)
	if periodic {
		minDelta = 50_000
	}
	if sc.InsertsSinceLastSave() < minDelta {
		return 0, nil
	}
	saved, written, err := sc.SaveFile(e.pleCacheFile, 0, e.pleCacheMeta)
	if err != nil {
		diag.Printf(diag.Elastic, "[elastic] event=ple_persist status=error periodic=%v file=%q err=%v", periodic, e.pleCacheFile, err)
		return 0, err
	}
	if saved > 0 {
		diag.Printf(diag.Elastic, "[elastic] event=ple_persist status=saved periodic=%v file=%q sets=%d mib=%d",
			periodic, e.pleCacheFile, saved, written>>20)
	}
	return saved, nil
}

func (e *Engine) shrinkColdestRegularRAMLocked() (uint64, bool) {
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	e.stopPhase2RAMLocked()
	if e.hsaCtx != nil {
		_ = e.hsaCtx.WaitIdle()
	}
	for i := len(e.ramSegs) - 1; i >= 0; i-- {
		seg := e.ramSegs[i]
		if seg == nil || seg.Mem == nil {
			continue
		}
		e.locMu.Lock()
		for flat := range e.expertLocs {
			loc := &e.expertLocs[flat]
			if loc.Tier == TierRAM && loc.SegIdx == i {
				l := flat / e.Cfg.ExpertCount
				eid := uint64(flat % e.Cfg.ExpertCount)
				pG, pU, pD := e.shard2ExpertPtrs(l, eid)
				loc.Tier, loc.SegIdx, loc.Offset = TierSSD, -1, 0
				loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
				loc.PtrGate, loc.PtrUp, loc.PtrDown = pG, pU, pD
				e.syncExpertTableEntry(flat)
			}
		}
		seg.Free()
		e.locMu.Unlock()
		return SegmentBytes, true
	}
	return 0, false
}

func (e *Engine) shrinkColdestSpillLocked() (uint64, bool) {
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	if len(e.spillSegs) == 0 {
		return 0, false
	}
	coldID := -1
	for id := range e.spillSegs {
		if coldID < 0 || id < coldID {
			coldID = id
		}
	}
	sp := e.spillSegs[coldID]
	if sp == nil {
		delete(e.spillSegs, coldID)
		return 0, false
	}
	e.locMu.Lock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierSpill && loc.SegIdx == coldID {
			l := flat / e.Cfg.ExpertCount
			eid := uint64(flat % e.Cfg.ExpertCount)
			pG, pU, pD := e.shard2ExpertPtrs(l, eid)
			loc.Tier, loc.SegIdx, loc.Offset = TierSSD, -1, 0
			loc.PtrGate, loc.PtrUp, loc.PtrDown = pG, pU, pD
		}
	}
	e.locMu.Unlock()
	capBytes := sp.Cap
	sp.Free()
	delete(e.spillSegs, coldID)
	return capBytes, true
}

func readRAMSegmentWorker(directFD int, mem []byte, plan []expertPlanEntry, nextIdx *atomic.Int64, readErr *atomic.Value) {
	bounce, errM := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if errM != nil {
		readErr.Store(errM)
		return
	}
	defer func() { _ = syscall.Munmap(bounce) }()
	for {
		idx := int(nextIdx.Add(1) - 1)
		if idx >= len(plan) {
			return
		}
		ent := plan[idx]
		dst := mem[ent.segOff : ent.segOff+ent.blobSz]
		if errR := directReadInto(directFD, ent.gFileOff, dst[0:ent.gSz], bounce); errR != nil {
			readErr.Store(errR)
			return
		}
		if errR := directReadInto(directFD, ent.uFileOff, dst[ent.aG:ent.aG+ent.uSz], bounce); errR != nil {
			readErr.Store(errR)
			return
		}
		if errR := directReadInto(directFD, ent.dFileOff, dst[ent.aG+ent.aU:ent.aG+ent.aU+ent.dSz], bounce); errR != nil {
			readErr.Store(errR)
			return
		}
	}
}

func (e *Engine) publishLoadedRAMSegmentLocked(targetIdx int, segMeta, newSeg *RAMSegment) int {
	e.locMu.Lock()
	defer e.locMu.Unlock()
	segMeta.Mem = newSeg.Mem
	segMeta.GTTBuf = newSeg.GTTBuf
	loaded := 0
	for _, ent := range segMeta.Plan {
		loc := &e.expertLocs[ent.flat]
		if loc.Tier != TierSSD {
			continue
		}
		dst := segMeta.Mem[ent.segOff : ent.segOff+ent.blobSz]
		loc.Tier, loc.SegIdx, loc.Offset = TierRAM, targetIdx, ent.segOff
		loc.PtrGate = unsafe.Pointer(&dst[0])
		loc.PtrUp = unsafe.Pointer(&dst[ent.aG])
		loc.PtrDown = unsafe.Pointer(&dst[ent.aG+ent.aU])
		loc.GTTBDAGate = segMeta.GTTAddrOf(loc.PtrGate)
		loc.GTTBDAUp = segMeta.GTTAddrOf(loc.PtrUp)
		loc.GTTBDADown = segMeta.GTTAddrOf(loc.PtrDown)
		e.syncExpertTableEntry(ent.flat)
		loaded++
	}
	return loaded
}

// GrowRAMOneSegment reloads the hottest unloaded Tier 2 SysRAM segment via 4-thread parallel O_DIRECT.
func (e *Engine) GrowRAMOneSegment() (loadedExperts int, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	if !e.Metrics.Phase2RAMReady.Load() {
		return 0, nil
	}
	e.prepareElasticOpLocked()
	targetIdx := -1
	for i, seg := range e.ramSegs {
		if seg != nil && seg.Mem == nil && len(seg.Plan) > 0 {
			targetIdx = i
			break
		}
	}
	if targetIdx < 0 {
		return 0, nil
	}
	if e.shard2Path == "" {
		return 0, fmt.Errorf("grow_ram: shard2Path unavailable")
	}
	segMeta := e.ramSegs[targetIdx]
	newSeg, err := AllocRAMSegment(0)
	if err != nil {
		return 0, err
	}
	directFile, _, err := iouring.OpenDirect(e.shard2Path)
	if err != nil {
		newSeg.Free()
		return 0, err
	}
	defer func() { _ = directFile.Close() }()
	directFD := int(directFile.Fd())
	var nextIdx atomic.Int64
	var readErr atomic.Value
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() { readRAMSegmentWorker(directFD, newSeg.Mem, segMeta.Plan, &nextIdx, &readErr) })
	}
	wg.Wait()
	if v := readErr.Load(); v != nil {
		newSeg.Free()
		return 0, v.(error)
	}
	if e.canLockRAMSegmentGTT() {
		_ = newSeg.LockGTT(e.hsaCtx)
	}
	loadedExperts = e.publishLoadedRAMSegmentLocked(targetIdx, segMeta, newSeg)
	e.refreshTierMetricsLocked()
	return loadedExperts, nil
}
