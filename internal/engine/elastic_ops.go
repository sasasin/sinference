package engine

import (
	"bufio"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unsafe"

	"github.com/sasasin/sinference-core/diag"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

const elasticBounceBytes = 32 * 1024 * 1024 // Double-buffered 2x32 MiB pinned host bounce buffers for overlapped H2D/D2H

type expertFileMeta struct {
	layer, expert int
	flat          int
	rank          int
	fileOrder     uint64
	gFileOff      uint64
	uFileOff      uint64
	dFileOff      uint64
	gSz, uSz, dSz uint64
	aG, aU, aD    uint64
	blobSz        uint64
	homeRAMSeg    int
	homeRAMOff    uint64
}

// ElasticStats reports live Tier 1/2/3 & own_region telemetry for GET /v1/elastic and the hysteresis controller.
type ElasticStats struct {
	VRAMTotalBytes      uint64  `json:"vram_total_bytes"`
	VRAMFreeBytes       uint64  `json:"vram_free_bytes"`
	VRAMMappedBytes     uint64  `json:"vram_mapped_bytes"`
	VRAMFloorSegBytes   uint64  `json:"vram_floor_seg_bytes"`
	VRAMMaxSegBytes     uint64  `json:"vram_max_seg_bytes"`
	VRAMSegs            int     `json:"vram_segs"`
	VRAMMaxSegs         int     `json:"vram_max_segs"`
	OwnRegionBytes      uint64  `json:"own_region_bytes"`
	OwnRegionShed       bool    `json:"own_region_shed"`
	AtVRAMFloor         bool    `json:"at_vram_floor"`
	RAMAvailBytes       uint64  `json:"ram_avail_bytes"`
	RAMMappedBytes      uint64  `json:"ram_mapped_bytes"`
	RAMMaxSegBytes      uint64  `json:"ram_max_seg_bytes"`
	RAMLoadedSegs       int     `json:"ram_loaded_segs"`
	RAMTotalSegs        int     `json:"ram_total_segs"`
	SpillBytes          uint64  `json:"spill_bytes"`
	SpillSegs           int     `json:"spill_segs"`
	SpillExperts        int     `json:"spill_experts"`
	AtRAMFloor          bool    `json:"at_ram_floor"`
	VRAMExperts         int     `json:"vram_experts"`
	RAMExperts          int     `json:"ram_experts"`
	SSDExperts          int     `json:"ssd_experts"`
	CanGrowVRAM         bool    `json:"can_grow_vram"`
	CanGrowRAM          bool    `json:"can_grow_ram"`
	Phase2RAMReady      bool    `json:"phase2_ram_ready"`
	SpillCompactions    int64   `json:"spill_compactions"`
	SpillReclaimedBytes int64   `json:"spill_reclaimed_bytes"`
	PLECacheEnabled     bool    `json:"ple_cache_enabled"`
	PLEMappedBytes      uint64  `json:"ple_mapped_bytes"`
	PLESlabs            int     `json:"ple_slabs"`
	PLEMaxSlabs         int     `json:"ple_max_slabs"`
	PLE2gSlabs          int     `json:"ple_2g_slabs"`
	PLE3gSlabs          int     `json:"ple_3g_slabs"`
	CanGrowPLE          bool    `json:"can_grow_ple"`
	PLESaturated        bool    `json:"ple_saturated"`
	PLEHitRate          float64 `json:"ple_hit_rate"`
	PLELookups          int64   `json:"ple_lookups"`
	PLEHits             int64   `json:"ple_hits"`
	PLEEvictions        int64   `json:"ple_evictions"`
}

// ReadMemAvailableBytes reads Linux /proc/meminfo MemAvailable in bytes.
func ReadMemAvailableBytes() uint64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer func() { _ = f.Close() }()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "MemAvailable:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 {
			if kb, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				return kb * 1024
			}
		}
	}
	return 0
}

// ReadSysfsVRAM queries Linux AMDGPU sysfs mem_info_vram_{total,used} across DRM cards.
func ReadSysfsVRAM() (totalBytes, usedBytes, freeBytes uint64, ok bool) {
	matches, err := filepath.Glob("/sys/class/drm/card*/device/mem_info_vram_total")
	if err != nil || len(matches) == 0 {
		return 0, 0, 0, false
	}
	for _, totPath := range matches {
		bTot, err := os.ReadFile(totPath)
		if err != nil {
			continue
		}
		tot, err := strconv.ParseUint(strings.TrimSpace(string(bTot)), 10, 64)
		if err != nil || tot == 0 {
			continue
		}
		usedPath := strings.TrimSuffix(totPath, "total") + "used"
		bUsed, err := os.ReadFile(usedPath)
		if err != nil {
			continue
		}
		used, err := strconv.ParseUint(strings.TrimSpace(string(bUsed)), 10, 64)
		if err != nil {
			continue
		}
		if tot > totalBytes {
			totalBytes = tot
			usedBytes = used
			freeBytes = 0
			if tot > used {
				freeBytes = tot - used
			}
			ok = true
		}
	}
	return totalBytes, usedBytes, freeBytes, ok
}

// ReadSysfsGTT queries Linux AMDGPU sysfs mem_info_gtt_{total,used} for the largest discrete GPU.
func ReadSysfsGTT() (totalBytes, usedBytes, freeBytes uint64, ok bool) {
	matches, err := filepath.Glob("/sys/class/drm/card*/device/mem_info_gtt_total")
	if err != nil || len(matches) == 0 {
		return 0, 0, 0, false
	}
	var bestVRAM uint64
	for _, totPath := range matches {
		bTot, err := os.ReadFile(totPath)
		if err != nil {
			continue
		}
		tot, err := strconv.ParseUint(strings.TrimSpace(string(bTot)), 10, 64)
		if err != nil || tot == 0 {
			continue
		}
		usedPath := strings.TrimSuffix(totPath, "total") + "used"
		bUsed, err := os.ReadFile(usedPath)
		if err != nil {
			continue
		}
		used, err := strconv.ParseUint(strings.TrimSpace(string(bUsed)), 10, 64)
		if err != nil {
			continue
		}
		var vram uint64
		vramPath := strings.TrimSuffix(totPath, "gtt_total") + "vram_total"
		if bV, errV := os.ReadFile(vramPath); errV == nil {
			vram, _ = strconv.ParseUint(strings.TrimSpace(string(bV)), 10, 64)
		}
		if !ok || vram > bestVRAM || (vram == bestVRAM && tot > totalBytes) {
			bestVRAM = vram
			totalBytes = tot
			usedBytes = used
			freeBytes = 0
			if tot > used {
				freeBytes = tot - used
			}
			ok = true
		}
	}
	return totalBytes, usedBytes, freeBytes, ok
}

const (
	gttLockHeadroomBytes    uint64 = 4 << 30
	gttRuntimeHeadroomBytes uint64 = 2 << 30
)

func (e *Engine) canLockRAMSegmentGTT() bool {
	if _, _, gttFree, ok := ReadSysfsGTT(); ok && gttFree < SegmentBytes+gttLockHeadroomBytes {
		return false
	}
	return true
}

func (e *Engine) unlockColdestRAMGTTLocked() (uint64, bool) {
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	e.stopPhase2RAMLocked()
	if e.hsaCtx != nil {
		_ = e.hsaCtx.WaitIdle()
	}
	for i := len(e.ramSegs) - 1; i >= 0; i-- {
		seg := e.ramSegs[i]
		if seg == nil || seg.GTTBuf == nil {
			continue
		}
		e.locMu.Lock()
		for flat := range e.expertLocs {
			loc := &e.expertLocs[flat]
			if loc.Tier == TierRAM && loc.SegIdx == i {
				loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
				e.syncExpertTableEntry(flat)
			}
		}
		seg.UnlockGTT()
		e.locMu.Unlock()
		return SegmentBytes, true
	}
	return 0, false
}

// ensureGTTBudget unpins the coldest Tier-2 RAMSegment GTT mappings when TTM GTT headroom is tight.
func (e *Engine) ensureGTTBudget(needBytes uint64) {
	if e == nil {
		return
	}
	_, _, gttFree, ok := ReadSysfsGTT()
	if !ok || gttFree >= needBytes+gttRuntimeHeadroomBytes {
		return
	}
	e.elasticMu.Lock()
	unpinned := 0
	for {
		_, _, freeNow, okNow := ReadSysfsGTT()
		if !okNow || freeNow >= needBytes+gttRuntimeHeadroomBytes {
			break
		}
		freed, okUn := e.unlockColdestRAMGTTLocked()
		if !okUn || freed == 0 {
			break
		}
		unpinned++
	}
	e.elasticMu.Unlock()
	if unpinned > 0 && diag.Enabled(diag.Elastic) {
		_, _, freeAfter, _ := ReadSysfsGTT()
		diag.Printf(diag.Elastic, "[elastic] event=unlock_gtt trigger=gtt_budget segs=%d gtt_free_mib=%d->%d need_mib=%d",
			unpinned, gttFree>>20, freeAfter>>20, needBytes>>20)
	}
}

func ceilSegmentBytes(bytes uint64) uint64 {
	if bytes == 0 {
		return 0
	}
	return ((bytes + SegmentBytes - 1) / SegmentBytes) * SegmentBytes
}

// QueryVRAMFreeBytes returns live total & free VRAM bytes using both HSA budget and sysfs.
func (e *Engine) QueryVRAMFreeBytes() (totalBytes, freeBytes uint64) {
	sysTot, _, sysFree, hasSys := ReadSysfsVRAM()
	var vkTot, vkFree uint64
	var hasVK bool
	if e != nil && e.hsaCtx != nil {
		if b, err := e.hsaCtx.QueryVRAMBudget(); err == nil {
			vkTot = b.TotalBytes
			vkFree = b.FreeBytes
			hasVK = true
		}
	}
	if hasSys && hasVK {
		return max(vkTot, sysTot), min(vkFree, sysFree)
	}
	if hasVK {
		return vkTot, vkFree
	}
	if hasSys {
		return sysTot, sysFree
	}
	return 0, 0
}

func (e *Engine) ensureElasticBounce() error {
	if e.elasticBounceBuf[0] != nil && e.elasticBounceBuf[1] != nil && e.elasticSem != nil {
		return nil
	}
	pool := e.hsaCtx.NewCmdPool()
	var cbs [2]*hsa.PM4Recorder
	for i := range 2 {
		var err error
		if cbs[i], err = pool.Alloc(); err != nil {
			pool.Destroy()
			return err
		}
	}
	sem := e.hsaCtx.NewTimeline()
	var bufs [2]*hsa.Buffer
	var mems [2][]byte
	for i := range 2 {
		buf, err := e.hsaCtx.AllocHostFine(elasticBounceBytes)
		if err != nil {
			for j := range i {
				bufs[j].Free()
			}
			sem.Destroy()
			pool.Destroy()
			return err
		}
		bufs[i] = buf
		mems[i] = unsafe.Slice((*byte)(buf.Ptr), elasticBounceBytes)
	}
	e.elasticPool = pool
	e.elasticCB = cbs
	e.elasticSem = sem
	e.elasticSemSeq = 0
	e.elasticBounceBuf = bufs
	e.elasticBounceMem = mems
	return nil
}

func (e *Engine) closeElasticBounce() {
	if e == nil || e.hsaCtx == nil {
		return
	}
	for i := range 2 {
		if e.elasticBounceBuf[i] != nil {
			e.elasticBounceBuf[i].Free()
			e.elasticBounceBuf[i] = nil
			e.elasticBounceMem[i] = nil
		}
		e.elasticCB[i] = nil
	}
	if e.elasticSem != nil {
		e.elasticSem.Destroy()
		e.elasticSem = nil
		e.elasticSemSeq = 0
	}
	if e.elasticPool != nil {
		e.elasticPool.Destroy()
		e.elasticPool = nil
	}
}

func (e *Engine) elasticQueueIdx() uint32 {
	if e.hsaCtx.Info.MaxQueues > 3 {
		return 3
	}
	return 0
}

// trySDMAHostVRAMLocked transfers page-aligned host slice <-> DEVICE_LOCAL VRAM using LockHostMemory + SDMA.
func (e *Engine) trySDMAHostVRAMLocked(vramPtr unsafe.Pointer, host []byte, d2h bool) bool {
	if e.hsaCtx == nil || len(host) < 4096 {
		return false
	}
	basePtr := uintptr(unsafe.Pointer(&host[0]))
	if basePtr&4095 != 0 || len(host)&4095 != 0 {
		return false
	}
	engMask := e.hsaCtx.DefaultSDMAEngine()
	const maxChunk = 512 << 20
	for off := 0; off < len(host); off += maxChunk {
		n := min(len(host)-off, maxChunk)
		lb, err := e.hsaCtx.LockHostMemory(unsafe.Pointer(&host[off]), uint64(n))
		if err != nil {
			return false
		}
		vPtr := unsafe.Add(vramPtr, off)
		if d2h {
			err = e.hsaCtx.SDMACopySync(lb.Ptr, true, vPtr, true, uint64(n), engMask)
		} else {
			err = e.hsaCtx.SDMACopySync(vPtr, true, lb.Ptr, true, uint64(n), engMask)
		}
		lb.Free()
		if err != nil {
			return false
		}
	}
	return true
}

// copyVRAMToHostLocked copies len(dst) bytes from VRAM srcBuf+srcOff into unpinned host slice dst.
func (e *Engine) copyVRAMToHostLocked(srcBuf *hsa.Buffer, srcOff uint64, dst []byte) error {
	if len(dst) == 0 {
		return nil
	}
	if err := e.ensureElasticBounce(); err != nil {
		return err
	}
	nChunks := (len(dst) + elasticBounceBytes - 1) / elasticBounceBytes
	engMask := e.hsaCtx.DefaultSDMAEngine()
	var slotSig [2]*hsa.Signal
	defer func() {
		for i := range 2 {
			if slotSig[i] != nil {
				_ = slotSig[i].WaitZero(e.hsaCtx.TimeoutTicks(hsa.DefaultTimeoutSeconds), true)
				slotSig[i].Destroy()
				slotSig[i] = nil
			}
		}
	}()

	submitChunk := func(ci int) error {
		slot := ci & 1
		off := ci * elasticBounceBytes
		end := min(off+elasticBounceBytes, len(dst))
		sig, err := e.hsaCtx.CreateSignal(1)
		if err != nil {
			return err
		}
		if err := e.hsaCtx.SDMACopyAsync(e.elasticBounceBuf[slot].Ptr, unsafe.Add(srcBuf.Ptr, int(srcOff)+off), uint64(end-off), hsa.SDMACopyOpts{SrcIsGPU: true, EngineMask: engMask, CompSig: sig}); err != nil {
			sig.Destroy()
			return err
		}
		slotSig[slot] = sig
		return nil
	}

	if err := submitChunk(0); err != nil {
		return err
	}
	for ci := range nChunks {
		slot := ci & 1
		if ci+1 < nChunks {
			if err := submitChunk(ci + 1); err != nil {
				return err
			}
		}
		if err := slotSig[slot].WaitZero(e.hsaCtx.TimeoutTicks(hsa.DefaultTimeoutSeconds), true); err != nil {
			return err
		}
		slotSig[slot].Destroy()
		slotSig[slot] = nil
		off := ci * elasticBounceBytes
		end := min(off+elasticBounceBytes, len(dst))
		parallelCopyBytes(dst[off:end], e.elasticBounceMem[slot][:end-off])
	}
	return nil
}

// copyHostToVRAMLocked copies len(src) bytes from host slice src to VRAM dstBuf+dstOff.
func (e *Engine) copyHostToVRAMLocked(dstBuf *hsa.Buffer, dstOff uint64, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	if e.trySDMAHostVRAMLocked(unsafe.Add(dstBuf.Ptr, int(dstOff)), src, false) {
		return nil
	}
	dstBDA := dstBuf.Addr + dstOff
	if err := e.ensureElasticBounce(); err != nil {
		return err
	}
	qIdx := e.elasticQueueIdx()
	nChunks := (len(src) + elasticBounceBytes - 1) / elasticBounceBytes
	var slotSem [2]uint64

	for ci := range nChunks {
		slot := ci & 1
		if slotSem[slot] > 0 {
			if err := e.hsaCtx.WaitTimeline(e.elasticSem, slotSem[slot], math.MaxUint64); err != nil {
				return err
			}
		}
		off := ci * elasticBounceBytes
		end := min(off+elasticBounceBytes, len(src))
		n := end - off
		mem := e.elasticBounceMem[slot]
		parallelCopyBytes(mem[:n], src[off:end])
		aligned := (n + 15) &^ 15
		clear(mem[n:aligned])
		pc := isa.CopyVec4PushConst{
			SrcAddr: e.elasticBounceBuf[slot].Addr,
			DstAddr: dstBDA + uint64(off),
			Count:   uint32(aligned / 16),
			Stride:  512 * 256,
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

func (e *Engine) prepareElasticOpLocked() {
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	if e.hsaCtx != nil {
		_ = e.hsaCtx.WaitIdle()
	}
}

func (e *Engine) stopPhase2RAMLocked() {
	if !e.Metrics.Phase2RAMReady.Load() {
		e.phase2Cancel.Store(true)
		e.phase2WG.Wait()
		e.Metrics.Phase2RAMReady.Store(true)
	}
}

func (e *Engine) ownRegionBytesLocked() uint64 {
	if e.pf == nil {
		return 0
	}
	var sum uint64
	if e.pf.ws != nil {
		sum += e.pf.ws.TotalVRAMBytes
	}
	if e.pf.ring != nil {
		sum += uint64(e.pf.ring.NumSlots()) * e.pf.ring.SlotBytes()
	}
	return sum
}

func (e *Engine) countTierMetricsLocked() (vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs int) {
	e.locMu.RLock()
	for i := range e.expertLocs {
		switch e.expertLocs[i].Tier {
		case TierVRAM:
			vramCnt++
		case TierRAM:
			ramCnt++
		case TierSpill:
			spillCnt++
		default:
			ssdCnt++
		}
	}
	for _, s := range e.ramSegs {
		if s != nil && s.Mem != nil {
			ramLoadedSegs++
		}
	}
	e.locMu.RUnlock()
	return vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs
}

func (e *Engine) refreshTierMetricsLocked() (vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs int) {
	vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs = e.countTierMetricsLocked()
	e.Metrics.setTierCounts(vramCnt, ramCnt+spillCnt, len(e.vramSegs), ramLoadedSegs)
	return vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs
}

// ElasticSnapshot captures live VRAM/SysRAM/Spill/own_region telemetry safely without blocking active Generate calls.
func (e *Engine) ElasticSnapshot() ElasticStats {
	e.elasticMu.RLock()
	defer e.elasticMu.RUnlock()
	return e.elasticSnapshotLocked()
}

func (e *Engine) elasticSnapshotLocked() ElasticStats {
	vTot, vFree := e.QueryVRAMFreeBytes()
	ramAvail := ReadMemAvailableBytes()
	vramCnt, ramCnt, spillCnt, ssdCnt, ramLoadedSegs := e.countTierMetricsLocked()
	vramMapped := uint64(len(e.vramSegs)) * SegmentBytes
	vramFloorSeg := ceilSegmentBytes(e.vramFloorBytes)
	vramMaxSeg := uint64(e.vramMaxSegs) * SegmentBytes
	ownBytes := e.ownRegionBytesLocked()
	var spillBytes uint64
	for _, sp := range e.spillSegs {
		if sp != nil && sp.Mem != nil {
			spillBytes += sp.Cap
		}
	}
	var pleSt plecache.PLECacheStats
	if e.pleReader != nil && e.pleReader.SlabCache() != nil {
		pleSt = e.pleReader.SlabCache().Stats()
	}
	ramMapped := uint64(ramLoadedSegs) * SegmentBytes
	return ElasticStats{
		VRAMTotalBytes: vTot, VRAMFreeBytes: vFree, VRAMMappedBytes: vramMapped,
		VRAMFloorSegBytes: vramFloorSeg, VRAMMaxSegBytes: vramMaxSeg,
		VRAMSegs: len(e.vramSegs), VRAMMaxSegs: e.vramMaxSegs,
		OwnRegionBytes: ownBytes, OwnRegionShed: e.ownRegionShed,
		AtVRAMFloor:   vramMapped <= vramFloorSeg && ownBytes == 0,
		RAMAvailBytes: ramAvail, RAMMappedBytes: ramMapped,
		RAMMaxSegBytes: uint64(len(e.ramSegs)) * SegmentBytes,
		RAMLoadedSegs:  ramLoadedSegs, RAMTotalSegs: len(e.ramSegs),
		SpillBytes: spillBytes, SpillSegs: len(e.spillSegs), SpillExperts: spillCnt,
		AtRAMFloor:  ramMapped == 0 && spillBytes == 0 && pleSt.MappedBytes == 0,
		VRAMExperts: vramCnt, RAMExperts: ramCnt, SSDExperts: ssdCnt,
		CanGrowVRAM:      len(e.vramSegs) < e.vramMaxSegs && (spillCnt+ramCnt+ssdCnt) > 0,
		CanGrowRAM:       e.Metrics.Phase2RAMReady.Load() && ramLoadedSegs < len(e.ramSegs) && ssdCnt > 0,
		Phase2RAMReady:   e.Metrics.Phase2RAMReady.Load(),
		SpillCompactions: e.spillCompactions, SpillReclaimedBytes: e.spillReclaimedBytes,
		PLECacheEnabled: pleSt.Enabled, PLEMappedBytes: pleSt.MappedBytes,
		PLESlabs: pleSt.Slabs, PLEMaxSlabs: pleSt.MaxSlabs,
		PLE2gSlabs: pleSt.Slabs2g, PLE3gSlabs: pleSt.Slabs3g,
		CanGrowPLE: pleSt.CanGrow && e.Metrics.Phase2RAMReady.Load(), PLESaturated: pleSt.Saturated,
		PLEHitRate: pleSt.HitRate, PLELookups: pleSt.Lookups, PLEHits: pleSt.Hits, PLEEvictions: pleSt.Evictions,
	}
}

// SetVRAMFloorMiB adjusts the minimum VRAM expert cache floor.
func (e *Engine) SetVRAMFloorMiB(floorMiB uint64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	fb := floorMiB * (1 << 20)
	if maxB := uint64(e.vramMaxSegs) * SegmentBytes; fb > maxB {
		fb = maxB
	}
	e.vramFloorBytes = fb
}

// ShedPrefillWorkspace releases Prefill own_region Workspace + ReBAR ring while keeping compiled pipelines intact.
func (e *Engine) ShedPrefillWorkspace() uint64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	return e.shedPrefillWorkspaceLocked()
}

func (e *Engine) shedPrefillWorkspaceLocked() uint64 {
	e.prepareElasticOpLocked()
	freed := e.ownRegionBytesLocked()
	if e.pf != nil {
		if e.pf.ws != nil {
			e.pf.ws.Close()
			e.pf.ws = nil
		}
		if e.pf.ring != nil {
			e.pf.ring.Close()
			e.pf.ring = nil
		}
		e.pf.wsCapped = false
		e.pf.ringAutoUpgraded = false
	}
	if e.pleReader != nil {
		e.pleReader.ReleaseCompactStages()
	}
	e.ownRegionShed = true
	return freed
}

// dropOldestCheckpoint evicts one lowest-priority Prefix Checkpoint from st and returns reclaimed bytes.
func (e *Engine) dropOldestCheckpoint(st *SessionState) uint64 {
	if st == nil || len(st.checkpoints) == 0 {
		return 0
	}
	evictIdx := 0
	for i, c := range st.checkpoints {
		if c.Pos%DefaultCheckpointInterval != 0 {
			evictIdx = i
			break
		}
	}
	cp := st.checkpoints[evictIdx]
	freed := uint64(len(cp.gpuSlab))
	cp.Close()
	st.checkpoints = append(st.checkpoints[:evictIdx], st.checkpoints[evictIdx+1:]...)
	return freed
}

// ensureSysRAMBudget enforces elasticSysRAMKeepMiB BEFORE runtime dynamic SysRAM allocations.
func (e *Engine) ensureSysRAMBudget(st *SessionState, needBytes uint64, allowRAMShrink bool) bool {
	if e.elasticSysRAMKeepMiB == 0 {
		return true
	}
	wantAvail := (e.elasticSysRAMKeepMiB << 20) + needBytes
	if ReadMemAvailableBytes() >= wantAvail {
		return true
	}
	ramAvailBefore := ReadMemAvailableBytes()
	pleShrunk := 0
	var pleFreedBytes uint64
	for {
		effAvail := max(ReadMemAvailableBytes(), ramAvailBefore+pleFreedBytes)
		if effAvail >= wantAvail {
			break
		}
		shrunk, fb := e.shrinkPLESlabsDirect(1)
		if shrunk == 0 {
			break
		}
		pleShrunk += shrunk
		pleFreedBytes += fb
	}
	if pleShrunk > 0 && diag.Enabled(diag.Elastic) {
		diag.Printf(diag.Elastic, "[elastic] event=move dir=sysram->storage action=shrink_ple trigger=runtime_budget slabs=%d freed_mib=%d ram_avail_mib=%d->%d sysram_keep_mib=%d",
			pleShrunk, pleFreedBytes>>20, ramAvailBefore>>20, ReadMemAvailableBytes()>>20, e.elasticSysRAMKeepMiB)
	}
	effAvailNow := func() uint64 { return max(ReadMemAvailableBytes(), ramAvailBefore+pleFreedBytes) }
	for effAvailNow() < wantAvail {
		if e.dropOldestCheckpoint(st) == 0 {
			break
		}
	}
	if effAvailNow() >= wantAvail || !allowRAMShrink {
		return effAvailNow() >= wantAvail
	}
	if diag.Enabled(diag.Elastic) {
		ramAvailBefore = ReadMemAvailableBytes()
	}
	e.elasticMu.Lock()
	shrunk := 0
	for ReadMemAvailableBytes() < wantAvail {
		freed, _ := e.shrinkColdestRegularRAMLocked()
		if freed == 0 {
			break
		}
		shrunk++
	}
	if shrunk > 0 {
		e.refreshTierMetricsLocked()
	}
	e.elasticMu.Unlock()
	ramAvailAfter := ReadMemAvailableBytes()
	if shrunk > 0 && diag.Enabled(diag.Elastic) {
		diag.Printf(diag.Elastic, "[elastic] event=move dir=sysram->storage action=shrink_ram trigger=runtime_budget segs=%d ram_avail_mib=%d->%d sysram_keep_mib=%d",
			shrunk, ramAvailBefore>>20, ramAvailAfter>>20, e.elasticSysRAMKeepMiB)
	}
	return ramAvailAfter >= wantAvail
}

func (e *Engine) spillVRAMForQSABudget(deltaVRAM uint64) {
	if e.keepVRAMMiB == 0 || e.ownRegionShed || deltaVRAM == 0 {
		return
	}
	keepReserve := min(e.keepVRAMMiB<<20, uint64(256<<20))
	var availVRAM uint64
	if b, err := e.hsaCtx.QueryVRAMBudget(); err == nil {
		availVRAM = b.FreeBytes
	}
	if _, _, sysFree, hasSys := ReadSysfsVRAM(); hasSys && sysFree > availVRAM {
		availVRAM = sysFree
	}
	if availVRAM >= keepReserve+deltaVRAM {
		return
	}
	wantSegs := min(int((keepReserve+deltaVRAM-availVRAM+SegmentBytes-1)/SegmentBytes), 2)
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	minKeepSegs := max(int(ceilSegmentBytes(e.vramFloorBytes)/SegmentBytes), 8)
	wantSegs = min(wantSegs, len(e.vramSegs)-minKeepSegs)
	ramAvail := ReadMemAvailableBytes()
	ramSafety := (e.elasticSysRAMKeepMiB << 20) + (1 << 30)
	if ramAvail <= ramSafety {
		return
	}
	wantSegs = min(wantSegs, int((ramAvail-ramSafety)/SegmentBytes))
	if wantSegs <= 0 {
		return
	}
	e.prepareElasticOpLocked()
	spilled := 0
	for range wantSegs {
		_, sd, errSp := e.shrinkTailVRAMSegmentLocked(e.elasticSysRAMKeepMiB)
		if errSp != nil {
			break
		}
		spilled++
		if sd > 0 {
			break
		}
	}
	if spilled > 0 {
		e.pfAutoSpilledSegs += spilled
		e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
	}
}

// ensureQSAScoreBuffersWithBudget ensures long-context QSA Block Indexer buffers fit inside elastic budgets.
func (e *Engine) ensureQSAScoreBuffersWithBudget(st *SessionState, ws *prefill.Workspace, needBlocks int) error {
	if needBlocks <= ws.QSACapBlocks() && ws.QSAPooledK != nil {
		return nil
	}
	qsaVRAM, qsaSys := prefill.EstimateQSAScoreBytes(needBlocks)
	e.ensureSysRAMBudget(st, qsaSys, true)
	oldVRAM := ws.QSAVRAMBytes()
	var deltaVRAM uint64
	if qsaVRAM > oldVRAM {
		deltaVRAM = qsaVRAM - oldVRAM
	}
	e.spillVRAMForQSABudget(deltaVRAM)
	e.elasticMu.Lock()
	err := ws.EnsureQSAScoreBuffers(needBlocks)
	e.elasticMu.Unlock()
	return err
}
