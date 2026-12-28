package engine

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/prefill"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/hsa"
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
	VRAMTotalBytes      uint64 `json:"vram_total_bytes"`
	VRAMFreeBytes       uint64 `json:"vram_free_bytes"`
	VRAMMappedBytes     uint64 `json:"vram_mapped_bytes"`
	VRAMFloorSegBytes   uint64 `json:"vram_floor_seg_bytes"`
	VRAMMaxSegBytes     uint64 `json:"vram_max_seg_bytes"`
	VRAMSegs            int    `json:"vram_segs"`
	VRAMMaxSegs         int    `json:"vram_max_segs"`
	OwnRegionBytes      uint64 `json:"own_region_bytes"`
	OwnRegionShed       bool   `json:"own_region_shed"`
	AtVRAMFloor         bool   `json:"at_vram_floor"`
	RAMAvailBytes       uint64 `json:"ram_avail_bytes"`
	RAMMappedBytes      uint64 `json:"ram_mapped_bytes"`
	RAMMaxSegBytes      uint64 `json:"ram_max_seg_bytes"`
	RAMLoadedSegs       int    `json:"ram_loaded_segs"`
	RAMTotalSegs        int    `json:"ram_total_segs"`
	SpillBytes          uint64 `json:"spill_bytes"`
	SpillSegs           int    `json:"spill_segs"`
	SpillExperts        int    `json:"spill_experts"`
	AtRAMFloor          bool   `json:"at_ram_floor"`
	VRAMExperts         int    `json:"vram_experts"`
	RAMExperts          int    `json:"ram_experts"`
	SSDExperts          int    `json:"ssd_experts"`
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
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "MemAvailable:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
					return kb * 1024
				}
			}
		}
	}
	return 0
}

// ReadSysfsVRAM queries Linux AMDGPU sysfs mem_info_vram_{total,used} across DRM cards,
// selecting the discrete GPU with the largest VRAM capacity. Safe even when Vulkan is unloaded.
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
			if tot > used {
				freeBytes = tot - used
			} else {
				freeBytes = 0
			}
			ok = true
		}
	}
	return totalBytes, usedBytes, freeBytes, ok
}

// ReadSysfsGTT queries Linux AMDGPU sysfs mem_info_gtt_{total,used} for the discrete GPU
// with the largest VRAM capacity (falling back to largest GTT total if VRAM sysfs is absent).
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
			if tot > used {
				freeBytes = tot - used
			} else {
				freeBytes = 0
			}
			ok = true
		}
	}
	return totalBytes, usedBytes, freeBytes, ok
}

const (
	gttLockHeadroomBytes    uint64 = 4 << 30 // 4 GiB free GTT headroom before pinning another 512 MiB RAMSegment
	gttRuntimeHeadroomBytes uint64 = 2 << 30 // 2 GiB free GTT headroom enforced before KV GTT growth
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

// ensureGTTBudget unpins the coldest Tier-2 RAMSegment GTT mappings (keeping Mem warm for CPU AVX2)
// when TTM GTT headroom would drop below gttRuntimeHeadroomBytes during KV GTT expansion.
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

// QueryVRAMFreeBytes returns live total & free VRAM bytes using both VK_EXT_memory_budget and sysfs,
// taking the conservative minimum of free VRAM when both are available.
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
		totalBytes = sysTot
		if vkTot > totalBytes {
			totalBytes = vkTot
		}
		freeBytes = sysFree
		if vkFree < freeBytes {
			freeBytes = vkFree
		}
		return totalBytes, freeBytes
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
	for i := 0; i < 2; i++ {
		var err error
		if cbs[i], err = pool.Alloc(); err != nil {
			pool.Destroy()
			return err
		}
	}
	sem := e.hsaCtx.NewTimeline()
	var bufs [2]*hsa.Buffer
	var mems [2][]byte
	for i := 0; i < 2; i++ {
		buf, err := e.hsaCtx.AllocHostFine(elasticBounceBytes)
		if err != nil {
			for j := 0; j < i; j++ {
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
	for i := 0; i < 2; i++ {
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
		return 3 // Q3: Adaptive Swap / D2H spill queue
	}
	return 0
}

// trySDMAHostVRAMLocked transfers page-aligned host slice <-> DEVICE_LOCAL VRAM using LockHostMemory + hardware SDMA.
// Returns true if the entire transfer completed via SDMA; false falls back to the bounce-buffer path.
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
		n := len(host) - off
		if n > maxChunk {
			n = maxChunk
		}
		hPtr := unsafe.Pointer(&host[off])
		lb, err := e.hsaCtx.LockHostMemory(hPtr, uint64(n))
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

// copyVRAMToHostLocked copies len(dst) bytes from pure DEVICE_LOCAL VRAM srcBuf+srcOff into unpinned host slice dst
// via double-buffered 2x32 MiB pre-pinned bounce buffers + hardware SDMACopyAsync overlapped with 8-worker parallel CPU copy.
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
		for i := 0; i < 2; i++ {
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
		end := off + elasticBounceBytes
		if end > len(dst) {
			end = len(dst)
		}
		n := end - off
		sig, err := e.hsaCtx.CreateSignal(1)
		if err != nil {
			return err
		}
		if err := e.hsaCtx.SDMACopyAsync(
			e.elasticBounceBuf[slot].Ptr, false,
			unsafe.Add(srcBuf.Ptr, int(srcOff)+off), true,
			uint64(n), engMask, nil, sig,
		); err != nil {
			sig.Destroy()
			return err
		}
		slotSig[slot] = sig
		return nil
	}

	if err := submitChunk(0); err != nil {
		return err
	}
	for ci := 0; ci < nChunks; ci++ {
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
		end := off + elasticBounceBytes
		if end > len(dst) {
			end = len(dst)
		}
		parallelCopyBytes(dst[off:end], e.elasticBounceMem[slot][:end-off])
	}
	return nil
}

// copyHostToVRAMLocked copies len(src) bytes from host slice src to DEVICE_LOCAL VRAM dstBuf+dstOff
// via direct LockHostMemory + hardware SDMA when page-aligned, falling back to double-buffered bounce buffers.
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

	for ci := 0; ci < nChunks; ci++ {
		slot := ci & 1
		if slotSem[slot] > 0 {
			if err := e.hsaCtx.WaitTimeline(e.elasticSem, slotSem[slot], math.MaxUint64); err != nil {
				return err
			}
		}
		off := ci * elasticBounceBytes
		end := off + elasticBounceBytes
		if end > len(src) {
			end = len(src)
		}
		n := end - off
		mem := e.elasticBounceMem[slot]
		parallelCopyBytes(mem[:n], src[off:end])
		aligned := (n + 15) &^ 15
		for i := n; i < aligned; i++ {
			mem[i] = 0
		}
		pc := isa.CopyVec4PushConst{
			SrcAddr: e.elasticBounceBuf[slot].Addr,
			DstAddr: dstBDA + uint64(off),
			Count:   uint32(aligned / 16),
			Stride:  512 * 256,
		}
		cb := e.elasticCB[slot]
		e.hsaCtx.BeginCmd(cb)
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), 512, 1, 1)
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
	// Spec 7.4 invariant: at_vram_floor MUST compare mapped_bytes <= floor_seg_bytes (segment-rounded!) && own_region_bytes == 0.
	atVRAMFloor := vramMapped <= vramFloorSeg && ownBytes == 0

	var spillBytes uint64
	for _, sp := range e.spillSegs {
		if sp != nil && sp.Mem != nil {
			spillBytes += sp.Cap
		}
	}
	var pleSt iouring.PLECacheStats
	if e.pleReader != nil && e.pleReader.SlabCache() != nil {
		pleSt = e.pleReader.SlabCache().Stats()
	}
	ramMapped := uint64(ramLoadedSegs) * SegmentBytes
	atRAMFloor := ramMapped == 0 && spillBytes == 0 && pleSt.MappedBytes == 0

	canGrowVRAM := len(e.vramSegs) < e.vramMaxSegs && (spillCnt+ramCnt+ssdCnt) > 0
	canGrowRAM := e.Metrics.Phase2RAMReady.Load() && ramLoadedSegs < len(e.ramSegs) && ssdCnt > 0
	canGrowPLE := e.Metrics.Phase2RAMReady.Load() && pleSt.CanGrow

	return ElasticStats{
		VRAMTotalBytes:      vTot,
		VRAMFreeBytes:       vFree,
		VRAMMappedBytes:     vramMapped,
		VRAMFloorSegBytes:   vramFloorSeg,
		VRAMMaxSegBytes:     vramMaxSeg,
		VRAMSegs:            len(e.vramSegs),
		VRAMMaxSegs:         e.vramMaxSegs,
		OwnRegionBytes:      ownBytes,
		OwnRegionShed:       e.ownRegionShed,
		AtVRAMFloor:         atVRAMFloor,
		RAMAvailBytes:       ramAvail,
		RAMMappedBytes:      ramMapped,
		RAMMaxSegBytes:      uint64(len(e.ramSegs)) * SegmentBytes,
		RAMLoadedSegs:       ramLoadedSegs,
		RAMTotalSegs:        len(e.ramSegs),
		SpillBytes:          spillBytes,
		SpillSegs:           len(e.spillSegs),
		SpillExperts:        spillCnt,
		AtRAMFloor:          atRAMFloor,
		VRAMExperts:         vramCnt,
		RAMExperts:          ramCnt,
		SSDExperts:          ssdCnt,
		CanGrowVRAM:         canGrowVRAM,
		CanGrowRAM:          canGrowRAM,
		Phase2RAMReady:      e.Metrics.Phase2RAMReady.Load(),
		SpillCompactions:    e.spillCompactions,
		SpillReclaimedBytes: e.spillReclaimedBytes,
		PLECacheEnabled:     pleSt.Enabled,
		PLEMappedBytes:      pleSt.MappedBytes,
		PLESlabs:            pleSt.Slabs,
		PLEMaxSlabs:         pleSt.MaxSlabs,
		PLE2gSlabs:          pleSt.Slabs2g,
		PLE3gSlabs:          pleSt.Slabs3g,
		CanGrowPLE:          canGrowPLE,
		PLESaturated:        pleSt.Saturated,
		PLEHitRate:          pleSt.HitRate,
		PLELookups:          pleSt.Lookups,
		PLEHits:             pleSt.Hits,
		PLEEvictions:        pleSt.Evictions,
	}
}

// SetVRAMFloorMiB adjusts the minimum VRAM expert cache floor (useful for testing/configuration).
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

// ShedPrefillWorkspace performs Stage-2 VRAM liberation (Spec 7.2): releases Prefill own_region Workspace + ReBAR ring
// while keeping compiled SPIR-V pipelines intact, and caps Prefill own_region until Tier 1 VRAM Expert Cache fully recovers.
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

// ShrinkVRAMSegments frees up to count tail 512 MiB VRAM segments down to floor_seg_bytes (Spec 7.2 & 7.3).
// Live experts in each evicted VRAM segment are D2H-spilled via the reusable 16 MiB bounce buffer into an unpinned
// 4 KiB anon mmap SpillSegment (demoting coldest regular RAM segments to SSD first if SysRAM is tight).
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

// dropOldestCheckpoint evicts one lowest-priority Prefix Checkpoint from st (oldest non-16K-aligned first,
// else oldest) and returns the off-heap mmap bytes reclaimed (0 if none exist).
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

// ensureSysRAMBudget enforces elasticSysRAMKeepMiB BEFORE runtime dynamic SysRAM allocations
// (KV GTT 2x doubling, QSA score host staging, Prefix Checkpoint creation).
// Priority reclamation order (preserving OS/other apps outside keep):
//  1. Evict oldest Prefix Checkpoints (lowest priority)
//  2. If allowRAMShrink is true (for essential KV/work buffers), evict coldest Tier-2 Regular RAM segments
//
// Returns true if MemAvailable meets elasticSysRAMKeepMiB + needBytes (or if elasticSysRAMKeepMiB == 0).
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
		effAvail := ReadMemAvailableBytes()
		if est := ramAvailBefore + pleFreedBytes; est > effAvail {
			effAvail = est
		}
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
	// Account for Linux /proc/meminfo per-CPU vmstat refresh lag immediately after munmap so we do not
	// over-shrink Checkpoints or MoE RAM segments when PLE release already satisfied wantAvail.
	effAvailNow := func() uint64 {
		cur := ReadMemAvailableBytes()
		if est := ramAvailBefore + pleFreedBytes; est > cur {
			return est
		}
		return cur
	}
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

// ensureQSAScoreBuffersWithBudget ensures long-context QSA Block Indexer GPU/host buffers fit cleanly
// inside elastic VRAM & SysRAM budgets (zero off-book allocations in own_region!).
func (e *Engine) ensureQSAScoreBuffersWithBudget(st *SessionState, ws *prefill.Workspace, needBlocks int) error {
	if needBlocks <= ws.QSACapBlocks() && ws.QSAPooledK != nil {
		return nil
	}
	qsaVRAM, qsaSys := prefill.EstimateQSAScoreBytes(needBlocks)
	e.ensureSysRAMBudget(st, qsaSys, true)

	// EnsureQSAScoreBuffers frees old qsaVRAMBytes before reallocating, so only the net delta consumes new VRAM.
	// Cap the spill-trigger reserve at 1024 MiB so large Load-time KeepVRAMMiB (e.g. 5120 MiB intentionally reserved
	// for Prefill own_region!) never panic-spills hot VRAM experts while > 1 GiB of free VRAM remains!
	oldVRAM := ws.QSAVRAMBytes()
	deltaVRAM := uint64(0)
	if qsaVRAM > oldVRAM {
		deltaVRAM = qsaVRAM - oldVRAM
	}
	if e.keepVRAMMiB > 0 && !e.ownRegionShed && deltaVRAM > 0 {
		keepReserve := e.keepVRAMMiB << 20
		if keepReserve > (256 << 20) {
			keepReserve = 256 << 20
		}
		availVRAM := uint64(0)
		if b, err := e.hsaCtx.QueryVRAMBudget(); err == nil {
			availVRAM = b.FreeBytes
		}
		if _, _, sysFree, hasSys := ReadSysfsVRAM(); hasSys && sysFree > availVRAM {
			availVRAM = sysFree
		}
		needAvail := keepReserve + deltaVRAM
		if availVRAM < needAvail {
			wantSegs := int((needAvail - availVRAM + SegmentBytes - 1) / SegmentBytes)
			if wantSegs > 2 {
				wantSegs = 2
			}
			e.elasticMu.Lock()
			minKeepSegs := int(ceilSegmentBytes(e.vramFloorBytes) / SegmentBytes)
			if minKeepSegs < 8 {
				minKeepSegs = 8
			}
			if canSpill := len(e.vramSegs) - minKeepSegs; wantSegs > canSpill {
				wantSegs = canSpill
			}
			sysKeepBytes := e.elasticSysRAMKeepMiB << 20
			ramAvail := ReadMemAvailableBytes()
			ramSafety := sysKeepBytes + (1 << 30)
			if ramAvail <= ramSafety {
				wantSegs = 0
			} else if maxByRAM := int((ramAvail - ramSafety) / SegmentBytes); wantSegs > maxByRAM {
				wantSegs = maxByRAM
			}
			spilled := 0
			if wantSegs > 0 {
				e.prepareElasticOpLocked()
				for i := 0; i < wantSegs; i++ {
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
			e.elasticMu.Unlock()
		}
	}

	e.elasticMu.Lock()
	err := ws.EnsureQSAScoreBuffers(needBlocks)
	e.elasticMu.Unlock()
	return err
}

func (e *Engine) shrinkTailVRAMSegmentLocked(sysRAMKeepMiB uint64) (spilled, ssdDropped int, err error) {
	tailIdx := len(e.vramSegs) - 1
	if tailIdx < 0 {
		return 0, 0, nil
	}
	tailSeg := e.vramSegs[tailIdx]

	// Single source of truth: scan expertLocs for all live experts currently residing in tailIdx (~0.08 ms).
	type tailItem struct {
		flat   int
		vOff   uint64
		aG, aU uint64
		gSz    uint64
		uSz    uint64
		dSz    uint64
		blobSz uint64
	}
	var items []tailItem
	var liveBytes uint64
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM && loc.SegIdx == tailIdx {
			aG := align64(loc.GateSize)
			aU := align64(loc.UpSize)
			aD := align64(loc.DownSize)
			blob := aG + aU + aD
			items = append(items, tailItem{
				flat: flat, vOff: loc.Offset,
				aG: aG, aU: aU,
				gSz: loc.GateSize, uSz: loc.UpSize, dSz: loc.DownSize,
				blobSz: blob,
			})
			liveBytes += blob
		}
	}
	e.locMu.RUnlock()

	sort.Slice(items, func(i, j int) bool { return items[i].vOff < items[j].vOff })

	// Decide whether we can D2H spill into an unpinned 4 KiB RAM segment while honoring sysRAMKeepMiB.
	// Temperature hierarchy (Spec 7.3): VRAM > Spill RAM > Regular RAM > Checkpoints > SSD.
	canSpill := false
	needBytes := (liveBytes + 4095) &^ 4095
	if len(items) > 0 && needBytes > 0 {
		sysKeepBytes := sysRAMKeepMiB * (1 << 20)
		// If SysRAM would drop below keep, evict PLE hot cache slabs first, then oldest Prefix Checkpoints, then coldest regular RAM segments!
		if sysKeepBytes > 0 {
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
			if ReadMemAvailableBytes() >= sysKeepBytes+needBytes {
				canSpill = true
			}
		} else {
			// No explicit sysram keep: allow spill as long as at least 1 GiB safety headroom remains.
			if ReadMemAvailableBytes() >= needBytes+(1<<30) {
				canSpill = true
			}
		}
	}

	if canSpill {
		e.nextSpillID++
		spID := e.nextSpillID
		// Release elasticMu while allocating unpinned SysRAM + running the ~40-250 ms D2H copy
		// so concurrent ElasticSnapshot() (/metrics, /v1/elastic) never blocks!
		// Caller holds e.mu.Lock() and already ran prepareElasticOpLocked(), so tailSeg/items cannot mutate.
		e.elasticMu.Unlock()
		spSeg, errAlloc := AllocUnpinnedSpillSegment(spID, needBytes)
		var d2hErr error
		contiguous := false
		if errAlloc == nil {
			// Check if tail segment is tightly packed (fast contiguous 16 MiB D2H burst -> ~43 ms/seg!)
			contiguous = liveBytes == tailSeg.Used && tailSeg.Used <= spSeg.Cap
			if contiguous {
				d2hErr = e.copyVRAMToHostLocked(tailSeg.Buf, 0, spSeg.Mem[:tailSeg.Used])
			} else {
				cur := uint64(0)
				for _, it := range items {
					if d2hErr = e.copyVRAMToHostLocked(tailSeg.Buf, it.vOff, spSeg.Mem[cur:cur+it.blobSz]); d2hErr != nil {
						break
					}
					cur += it.blobSz
				}
			}
		}
		e.elasticMu.Lock()
		if errAlloc != nil {
			canSpill = false
		} else if d2hErr != nil {
			spSeg.Free()
			canSpill = false
		} else {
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
			spilled = len(items)
		}
	}

	if !canSpill && len(items) > 0 {
		// SysRAM truly cannot hold the spill: drop cleanly to Tier 3 SSD (Shard 2 mmap fallback)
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
		ssdDropped = len(items)
	}

	// Phase 0 Lock #2: destroy discrete 512 MiB BDA VkBuffer immediately (~0.10 ms, 0 MiB leak!)
	tailSeg.Buf.Free()
	e.vramSegs = e.vramSegs[:tailIdx]
	return spilled, ssdDropped, nil
}

// GrowVRAMOneSegment allocates 1 discrete 512 MiB VRAM segment (0.09 ms), restores hottest off-VRAM experts
// (priority: TierSpill -> TierRAM -> TierSSD), frees emptied spill segments, runs <50% survival auto-compaction,
// and re-arms own_region capacity once Tier 1 VRAM Expert Cache has fully recovered (Spec 7.2 & 7.3).
func (e *Engine) GrowVRAMOneSegment() (restored int, compactedSegs int, reclaimedBytes uint64, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	return e.growVRAMOneSegmentLocked()
}

// reclaimAutoSpilledPrefillVRAM releases transient long-context Prefill buffers (kvPfStage, and large
// bulk-prefill ws >2K / ring >128 or heavy >=4-segment auto-spills) and restores auto-spilled hot experts
// back into Tier-1 VRAM before Decode, while keeping lightweight resident <=2K ws + <=128 ring warm on
// multi-turn incremental prefills (eliminating per-turn Vulkan buffer destroy/reallocate thrash!).
func (e *Engine) reclaimAutoSpilledPrefillVRAM(stPos int) {
	e.reclaimAutoSpilledPrefillVRAMForSession(e.activeSession, stPos)
}

func (e *Engine) reclaimAutoSpilledPrefillVRAMForSession(st *SessionState, stPos int) {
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

	// Release transient >32K Prefill KV staging immediately (0 ms, never used by Decode, frees 1-2 GiB VRAM!)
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

	// Only tear down Prefill ws/ring when bulk Prefill allocated a large workspace (>2K tokens) or large
	// ring (>128 slots), or auto-spilled >= 4 segments; keep lightweight resident <=2K ws + <=128 ring warm!
	ownBytes := e.ownRegionBytesLocked()
	isLargeOwn := e.pf != nil && ((e.pf.ws != nil && e.pf.ws.MaxTokens() > 2048) || (e.pf.ring != nil && e.pf.ring.NumSlots() > 128))
	didPrep := false
	if ownBytes > 0 && (isLargeOwn || e.pfAutoSpilledSegs >= 4) {
		e.prepareElasticOpLocked()
		didPrep = true
		if e.pf != nil {
			if e.pf.ws != nil {
				freedBytes += e.pf.ws.TotalVRAMBytes
				e.pf.ws.Close()
				e.pf.ws = nil
			}
			if e.pf.ring != nil {
				freedBytes += uint64(e.pf.ring.NumSlots()) * e.pf.ring.SlotBytes()
				e.pf.ring.Close()
				e.pf.ring = nil
			}
			e.pf.wsCapped = false
			e.pf.ringAutoUpgraded = false
		}
	}

	keepReserve := uint64(384 << 20)
	if e.keepVRAMMiB > 384 {
		keepReserve = e.keepVRAMMiB << 20
	}
	// Account for delayed AMDGPU sysfs / TTM BO reclamation right after freeing large prefill buffers so
	// spilled hot experts and GTT-fallback QSA indexer pools are restored immediately before Decode!
	_, freeAfter := e.QueryVRAMFreeBytes()
	availEst := freeAfter
	if freedBytes > 0 && freeBefore+freedBytes > availEst {
		availEst = freeBefore + freedBytes
	}

	// Priority: promote any GTT-fallback QSA S8 indexer pools to GDDR6 VRAM before restoring cold expert
	// segments (~450 MiB total saves ~5-8 ms/step on 960K Decode vs <0.2 ms/step for 1 tail expert segment).
	if st != nil {
		st.idxPoolPromoteTriedGen = 0
	}
	_, shrunkForIdx, _ := e.promoteSessionIdxPoolS8ToVRAMLocked(st, &availEst, keepReserve, &didPrep)

	grewSegs := 0
	for e.pfAutoSpilledSegs > 0 && len(e.spillSegs) > 0 && len(e.vramSegs) < e.vramMaxSegs {
		if availEst < keepReserve+SegmentBytes {
			break
		}
		if !didPrep {
			e.prepareElasticOpLocked()
			didPrep = true
		}
		restored, okFast, err := e.restoreOneContiguousSpillLocked()
		if err != nil {
			break
		}
		if !okFast {
			restored, _, _, err = e.growVRAMOneSegmentCoreLocked(false, false, false)
			if err != nil || restored == 0 {
				break
			}
		}
		grewSegs++
		if availEst >= SegmentBytes {
			availEst -= SegmentBytes
		} else {
			availEst = 0
		}
		if freedBytes == 0 {
			if _, liveFree := e.QueryVRAMFreeBytes(); liveFree < availEst {
				availEst = liveFree
			}
		}
	}
	if grewSegs > 0 || shrunkForIdx > 0 {
		// Run auto-compaction and GPU expert BDA table sync ONCE after the whole batch instead of per segment!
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

// restoreOneContiguousSpillLocked fast-restores one intact contiguous prefill auto-spill segment
// (highest ID = LIFO, matching tail-shrink order) directly via sequential copyHostToVRAMLocked,
// avoiding the 24K-expert scan/sort and ~900 per-expert scatter copies of growVRAMOneSegmentCoreLocked.
func (e *Engine) restoreOneContiguousSpillLocked() (restored int, ok bool, err error) {
	var bestID int
	var bestSp *SpillSegment
	for id, sp := range e.spillSegs {
		if sp == nil || !sp.Contiguous || sp.Mem == nil || sp.LiveCount != sp.TotalCount || sp.TotalCount == 0 || sp.Used == 0 || sp.Used > SegmentBytes || len(sp.Items) != sp.TotalCount {
			continue
		}
		if bestSp == nil || id > bestID {
			bestID = id
			bestSp = sp
		}
	}
	if bestSp == nil {
		return 0, false, nil
	}
	// Defense-in-depth: verify every recorded expert still resides verbatim in bestSp before
	// streaming the segment back to VRAM and freeing bestSp.Mem.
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
		bestSp.Contiguous = false
		bestSp.Items = nil
		return 0, false, nil
	}
	b, err := e.hsaCtx.AllocVRAM(SegmentBytes)
	if err != nil {
		b, err = e.hsaCtx.AllocVRAM(SegmentBytes)
		if err != nil {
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
		loc.Tier = TierVRAM
		loc.SegIdx = newSegIdx
		loc.Offset = it.off
		loc.BDAGate = b.Addr + it.off
		loc.BDAUp = b.Addr + it.off + it.aG
		loc.BDADown = b.Addr + it.off + it.aG + it.aU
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

	// Gather candidates in strict temperature priority: TierSpill > TierRAM > TierSSD, then hotness rank.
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
	cands := make([]growCand, 0, 1024)
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM {
			continue
		}
		aG := align64(loc.GateSize)
		aU := align64(loc.UpSize)
		aD := align64(loc.DownSize)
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

	if len(cands) == 0 {
		e.ownRegionShed = false
		return 0, 0, 0, nil
	}

	sort.Slice(cands, func(i, j int) bool {
		// Higher tier first: TierSpill(2) > TierRAM(1) > TierSSD(0)
		if cands[i].tier != cands[j].tier {
			return cands[i].tier > cands[j].tier
		}
		if cands[i].adaptSc != cands[j].adaptSc {
			return cands[i].adaptSc > cands[j].adaptSc
		}
		return cands[i].rank < cands[j].rank
	})

	// Select prefix that fits in one 512 MiB VRAM segment
	var chosen []growCand
	var used uint64
	for _, c := range cands {
		if used+c.blobSz > SegmentBytes {
			continue
		}
		chosen = append(chosen, c)
		used += c.blobSz
		if SegmentBytes-used < (512 << 10) { // < 512 KiB left: segment is full
			break
		}
	}
	if len(chosen) == 0 {
		return 0, 0, 0, nil
	}

	// Allocate 1 discrete 512 MiB BDA VkBuffer (0.09 ms per Phase 0 Lock #2)
	b, err := e.hsaCtx.AllocVRAM(SegmentBytes)
	if err != nil {
		b, err = e.hsaCtx.AllocVRAM(SegmentBytes)
		if err != nil {
			return 0, 0, 0, fmt.Errorf("alloc VRAM grow segment: %w", err)
		}
	}
	if err := e.ensureElasticBounce(); err != nil {
		b.Free()
		return 0, 0, 0, err
	}

	// Pack & H2D upload in <=16 MiB batches using the single reusable bounce buffer (zero 512 MiB host alloc!)
	needDirectSSD := false
	for _, c := range chosen {
		if c.tier == TierSSD {
			needDirectSSD = true
			break
		}
	}
	var directFile *os.File
	var directFD int
	var directBounce []byte
	if needDirectSSD && e.shard2Path != "" {
		if f, _, errOpen := iouring.OpenDirect(e.shard2Path); errOpen == nil {
			directFile = f
			directFD = int(f.Fd())
			if mb, errM := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS); errM == nil {
				directBounce = mb
			}
		}
	}
	if directFile != nil {
		defer directFile.Close()
	}
	if directBounce != nil {
		defer syscall.Munmap(directBounce)
	}

	type placedItem struct {
		cand       growCand
		off        uint64
		inBatchOff uint64
	}
	type h2dBatch struct {
		startIdx int
		endIdx   int
		segStart uint64
		byteLen  uint64
		hasSSD   bool
	}
	placed := make([]placedItem, 0, len(chosen))
	var batches []h2dBatch
	segOff := uint64(0)
	curStartIdx := 0
	curSegStart := uint64(0)
	curLen := uint64(0)
	curHasSSD := false
	for _, c := range chosen {
		if curLen > 0 && curLen+c.blobSz > elasticBounceBytes {
			batches = append(batches, h2dBatch{
				startIdx: curStartIdx, endIdx: len(placed),
				segStart: curSegStart, byteLen: curLen, hasSSD: curHasSSD,
			})
			curStartIdx = len(placed)
			curSegStart = segOff
			curLen = 0
			curHasSSD = false
		}
		placed = append(placed, placedItem{cand: c, off: segOff, inBatchOff: curLen})
		if c.tier == TierSSD {
			curHasSSD = true
		}
		segOff += c.blobSz
		curLen += c.blobSz
	}
	if curLen > 0 {
		batches = append(batches, h2dBatch{
			startIdx: curStartIdx, endIdx: len(placed),
			segStart: curSegStart, byteLen: curLen, hasSSD: curHasSSD,
		})
	}

	qIdx := e.elasticQueueIdx()
	var slotSem [2]uint64
	for bi, bat := range batches {
		slot := bi & 1
		if slotSem[slot] > 0 {
			if err := e.hsaCtx.WaitTimeline(e.elasticSem, slotSem[slot], math.MaxUint64); err != nil {
				b.Free()
				return 0, 0, 0, err
			}
		}
		mem := e.elasticBounceMem[slot]
		items := placed[bat.startIdx:bat.endIdx]
		if bat.hasSSD && directBounce != nil {
			for _, it := range items {
				c := it.cand
				dst := mem[it.inBatchOff : it.inBatchOff+c.blobSz]
				if c.tier == TierSSD && c.flat < len(e.expertMeta) {
					meta := &e.expertMeta[c.flat]
					if err := directReadInto(directFD, meta.gFileOff, dst[0:c.gSz], directBounce); err != nil {
						_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
						b.Free()
						return 0, 0, 0, err
					}
					if err := directReadInto(directFD, meta.uFileOff, dst[c.aG:c.aG+c.uSz], directBounce); err != nil {
						_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
						b.Free()
						return 0, 0, 0, err
					}
					if err := directReadInto(directFD, meta.dFileOff, dst[c.aG+c.aU:c.aG+c.aU+c.dSz], directBounce); err != nil {
						_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
						b.Free()
						return 0, 0, 0, err
					}
				} else {
					copy(dst[0:c.gSz], unsafe.Slice((*byte)(c.ptrG), c.gSz))
					copy(dst[c.aG:c.aG+c.uSz], unsafe.Slice((*byte)(c.ptrU), c.uSz))
					copy(dst[c.aG+c.aU:c.aG+c.aU+c.dSz], unsafe.Slice((*byte)(c.ptrD), c.dSz))
				}
			}
		} else {
			nW := 8
			if len(items) < nW {
				nW = len(items)
			}
			if nW <= 1 {
				for _, it := range items {
					c := it.cand
					dst := mem[it.inBatchOff : it.inBatchOff+c.blobSz]
					copy(dst[0:c.gSz], unsafe.Slice((*byte)(c.ptrG), c.gSz))
					copy(dst[c.aG:c.aG+c.uSz], unsafe.Slice((*byte)(c.ptrU), c.uSz))
					copy(dst[c.aG+c.aU:c.aG+c.aU+c.dSz], unsafe.Slice((*byte)(c.ptrD), c.dSz))
				}
			} else {
				var wg sync.WaitGroup
				perW := (len(items) + nW - 1) / nW
				for w := 0; w < nW; w++ {
					s := w * perW
					if s >= len(items) {
						break
					}
					en := s + perW
					if en > len(items) {
						en = len(items)
					}
					wg.Add(1)
					go func(sub []placedItem) {
						defer wg.Done()
						for _, it := range sub {
							c := it.cand
							dst := mem[it.inBatchOff : it.inBatchOff+c.blobSz]
							copy(dst[0:c.gSz], unsafe.Slice((*byte)(c.ptrG), c.gSz))
							copy(dst[c.aG:c.aG+c.uSz], unsafe.Slice((*byte)(c.ptrU), c.uSz))
							copy(dst[c.aG+c.aU:c.aG+c.aU+c.dSz], unsafe.Slice((*byte)(c.ptrD), c.dSz))
						}
					}(items[s:en])
				}
				wg.Wait()
			}
		}
		aligned := (bat.byteLen + 15) &^ 15
		for i := bat.byteLen; i < aligned; i++ {
			mem[i] = 0
		}
		pc := isa.CopyVec4PushConst{
			SrcAddr: e.elasticBounceBuf[slot].Addr,
			DstAddr: b.Addr + bat.segStart,
			Count:   uint32(aligned / 16),
			Stride:  512 * 256,
		}
		cb := e.elasticCB[slot]
		e.hsaCtx.BeginCmd(cb)
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), 512, 1, 1)
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
			b.Free()
			return 0, 0, 0, err
		}
		e.elasticSemSeq++
		sig := e.elasticSemSeq
		if err := e.hsaCtx.SubmitTimeline(qIdx, cb, nil, 0, e.elasticSem, sig); err != nil {
			_ = e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64)
			b.Free()
			return 0, 0, 0, err
		}
		slotSem[slot] = sig
	}
	if e.elasticSemSeq > 0 {
		if err := e.hsaCtx.WaitTimeline(e.elasticSem, e.elasticSemSeq, math.MaxUint64); err != nil {
			b.Free()
			return 0, 0, 0, err
		}
	}

	newSegIdx := len(e.vramSegs)
	e.vramSegs = append(e.vramSegs, &VRAMSegment{Buf: b, Used: segOff})

	// Publish promoted experts atomically and decrement spill segment live counts
	e.locMu.Lock()
	for _, p := range placed {
		loc := &e.expertLocs[p.cand.flat]
		if loc.Tier == TierSpill {
			if sp, ok := e.spillSegs[loc.SegIdx]; ok && sp != nil {
				sp.Contiguous = false
				sp.Items = nil
				if sp.LiveCount > 0 {
					sp.LiveCount--
				}
			}
		}
		loc.Tier = TierVRAM
		loc.SegIdx = newSegIdx
		loc.Offset = p.off
		loc.BDAGate = b.Addr + p.off
		loc.BDAUp = b.Addr + p.off + p.cand.aG
		loc.BDADown = b.Addr + p.off + p.cand.aG + p.cand.aU
		loc.GTTBDAGate, loc.GTTBDAUp, loc.GTTBDADown = 0, 0, 0
		loc.PtrGate, loc.PtrUp, loc.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(p.cand.flat)
	}
	e.locMu.Unlock()

	if e.pfAutoSpilledSegs > 0 {
		e.pfAutoSpilledSegs--
	}

	// Free emptied spill segments immediately; optionally run <50% survival auto-compaction & table sync
	reclaimedEmpty := e.freeEmptySpillLocked()
	var compSegs int
	var reclaimedComp uint64
	if runCompact {
		compSegs, reclaimedComp, _ = e.compactSpillLocked()
	}
	reclaimedBytes = reclaimedEmpty + reclaimedComp
	if len(e.spillSegs) == 0 {
		e.pfAutoSpilledSegs = 0
	}

	if runSync {
		vramCnt, _, _, _, _ := e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
		// Re-arm Prefill own_region capacity ONLY after Tier 1 VRAM Expert Cache has fully recovered (Spec 7.2)
		if len(e.vramSegs) >= e.vramMaxSegs || vramCnt >= e.Cfg.BlockCount*e.Cfg.ExpertCount {
			e.ownRegionShed = false
		}
	}
	return len(placed), compSegs, reclaimedBytes, nil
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

// CompactSpillSegments compacts fragmented unpinned spill segments whose live survival rate is < 50%
// into one minimal unpinned 4 KiB anon mmap segment and munmaps the fragmented segments (Spec 7.3).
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

func (e *Engine) compactSpillLocked() (compactedSegs int, reclaimedBytes uint64, err error) {
	if len(e.spillSegs) == 0 {
		return 0, 0, nil
	}
	// Recompute exact live count per spill segment from expertLocs (100% immune to any AdaptiveCache drift)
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
	for id, sp := range e.spillSegs {
		if sp == nil {
			continue
		}
		sp.LiveCount = livePerSeg[id]
		if sp.LiveCount == 0 {
			oldCap += sp.Cap
			sp.Free()
			delete(e.spillSegs, id)
			compactedSegs++
			continue
		}
		// Trigger auto-compaction when survival rate < 50% (Spec 7.3)
		if sp.TotalCount > 0 && sp.LiveCount*2 < sp.TotalCount {
			fragIDs[id] = true
			oldCap += sp.Cap
		}
	}
	if len(fragIDs) == 0 {
		if oldCap > 0 {
			e.spillReclaimedBytes += int64(oldCap)
		}
		return compactedSegs, oldCap, nil
	}

	type survItem struct {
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
	var survivors []survItem
	var compactBytes uint64
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierSpill && fragIDs[loc.SegIdx] {
			aG := align64(loc.GateSize)
			aU := align64(loc.UpSize)
			aD := align64(loc.DownSize)
			blob := aG + aU + aD
			survivors = append(survivors, survItem{
				flat: flat, aG: aG, aU: aU,
				gSz: loc.GateSize, uSz: loc.UpSize, dSz: loc.DownSize,
				blobSz: blob,
				ptrG:   loc.PtrGate, ptrU: loc.PtrUp, ptrD: loc.PtrDown,
			})
			compactBytes += blob
		}
	}
	e.locMu.RUnlock()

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

	// Copy survivors into minimal compact unpinned 4 KiB segment in parallel (8x faster 4 KiB page faulting!)
	cur := uint64(0)
	offs := make([]uint64, len(survivors))
	for i, s := range survivors {
		offs[i] = cur
		cur += s.blobSz
	}
	nW := 8
	if len(survivors) < nW {
		nW = len(survivors)
	}
	if nW <= 1 {
		for i, s := range survivors {
			off := offs[i]
			copy(newSeg.Mem[off:off+s.gSz], unsafe.Slice((*byte)(s.ptrG), s.gSz))
			copy(newSeg.Mem[off+s.aG:off+s.aG+s.uSz], unsafe.Slice((*byte)(s.ptrU), s.uSz))
			copy(newSeg.Mem[off+s.aG+s.aU:off+s.aG+s.aU+s.dSz], unsafe.Slice((*byte)(s.ptrD), s.dSz))
		}
	} else {
		var wg sync.WaitGroup
		perW := (len(survivors) + nW - 1) / nW
		for w := 0; w < nW; w++ {
			st := w * perW
			if st >= len(survivors) {
				break
			}
			en := st + perW
			if en > len(survivors) {
				en = len(survivors)
			}
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				for i := start; i < end; i++ {
					s := survivors[i]
					off := offs[i]
					copy(newSeg.Mem[off:off+s.gSz], unsafe.Slice((*byte)(s.ptrG), s.gSz))
					copy(newSeg.Mem[off+s.aG:off+s.aG+s.uSz], unsafe.Slice((*byte)(s.ptrU), s.uSz))
					copy(newSeg.Mem[off+s.aG+s.aU:off+s.aG+s.aU+s.dSz], unsafe.Slice((*byte)(s.ptrD), s.dSz))
				}
			}(st, en)
		}
		wg.Wait()
	}
	newSeg.Used = cur
	newSeg.LiveCount = len(survivors)
	newSeg.TotalCount = len(survivors)

	// Atomically repoint surviving experts before munmapping fragmented segments!
	e.locMu.Lock()
	for i, s := range survivors {
		off := offs[i]
		loc := &e.expertLocs[s.flat]
		loc.Tier = TierSpill
		loc.SegIdx = newID
		loc.Offset = off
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

// ShrinkRAMSegments demotes up to count coldest SysRAM segments to Tier 3 SSD via munmap (instant RSS release).
// Demotes coldest regular Tier 2 RAM segments first; only demotes SpillSegments if regular RAM is already empty.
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
		fb, ok := e.shrinkColdestRegularRAMLocked()
		if ok {
			shrunk++
			freedBytes += fb
			continue
		}
		// Regular RAM exhausted: demote coldest spill segment so SysRAM can reach at_ram_floor under extreme pressure
		fbSpill, okSpill := e.shrinkColdestSpillLocked()
		if okSpill {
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

// ShrinkPLESlabs releases 128 MiB PLE hot cache slabs (3-gram first) to recover at least deficitMiB of resident SysRAM.
func (e *Engine) ShrinkPLESlabs(deficitMiB uint64) (shrunkSlabs int, freedBytes uint64) {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return 0, 0
	}
	if deficitMiB == 0 {
		return e.pleReader.SlabCache().ShrinkSlabs(1)
	}
	return e.pleReader.SlabCache().ShrinkTargetBytes(deficitMiB << 20)
}

// GrowPLEOneSlab raises the PLE hot cache slab limit by 1 (128 MiB) when demand-driven eviction pressure exists.
func (e *Engine) GrowPLEOneSlab() (grown int, poolKind string) {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return 0, ""
	}
	if !e.Metrics.Phase2RAMReady.Load() {
		return 0, ""
	}
	return e.pleReader.SlabCache().GrowOneSlab()
}

// maybeGrowPLECacheOnDemand proactively expands PLE hot cache slab limits at large Prefill chunk boundaries
// (without waiting for idle ticks and regardless of PLE quant type IQ4_NL/Q8_0/BF16 or -ple-cache-file)
// ONLY when:
//   - Phase 2 SysRAM MoE loading has completed and no MoE RAM segments are waiting to reload (Tier priority: VRAM > MoE RAM > PLE),
//   - At least one PLE pool currently has demand-driven eviction pressure (not saturated), AND
//   - OS MemAvailable strictly exceeds keep + 2048 MiB (same anti-flapping margin as elastic.Controller).
// Completely independent of kv-quant and max-ctx.
func (e *Engine) maybeGrowPLECacheOnDemand() (grown2g, grown3g int) {
	if e == nil || e.pleReader == nil {
		return 0, 0
	}
	sc := e.pleReader.SlabCache()
	if sc == nil || !e.Metrics.Phase2RAMReady.Load() || !sc.CanGrow() {
		return 0, 0
	}
	// Preserve Tier priority: never expand PLE slabs while unloaded MoE RAM segments exist.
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
	if availBytes < pleHighBytes+iouring.PLESlabBytes {
		return 0, 0
	}
	availSlabs := int((availBytes - pleHighBytes) / iouring.PLESlabBytes)
	maxStep := 2
	if availSlabs < maxStep {
		maxStep = availSlabs
	}
	g2, g3 := sc.GrowDemandSlabs(maxStep)
	if (g2 > 0 || g3 > 0) && diag.Enabled(diag.Elastic) {
		st := sc.Stats()
		diag.Printf(diag.Elastic, "[elastic] event=move dir=storage->sysram action=grow_ple trigger=prefill_demand grown_2g=%d grown_3g=%d ram_avail_mib=%d keep_mib=%d ple_limit=%d/%d hit_rate=%.2f%%",
			g2, g3, availBytes>>20, keepMiB, st.LimitSlabs, st.MaxSlabs, st.HitRate*100)
	}
	return g2, g3
}

// PLECacheStats returns live 128 MiB slab PLE hot cache telemetry.
func (e *Engine) PLECacheStats() iouring.PLECacheStats {
	if e == nil || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return iouring.PLECacheStats{}
	}
	return e.pleReader.SlabCache().Stats()
}

// startPLECachePreload streams the opt-in persistent PLE cache file sequentially in the background
// strictly AFTER Phase 2 SysRAM MoE loading completes (zero impact on Phase 1 READY latency).
func (e *Engine) startPLECachePreload() {
	if e == nil || e.pleCacheFile == "" || e.pleReader == nil || e.pleReader.SlabCache() == nil {
		return
	}
	e.plePreloadOnce.Do(func() {
		e.plePreloadWG.Add(1)
		go func() {
			defer e.plePreloadWG.Done()
			if e.plePreloadCancel.Load() {
				return
			}
			sc := e.pleReader.SlabCache()
			if sc == nil {
				return
			}
			// Respect SysRAMKeepMiB + 2048 MiB safety buffer (or 4096 MiB when elastic keep is disabled).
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
			budget := int64(avail - keepBytes)
			loaded, reason, err := sc.LoadFile(e.pleCacheFile, budget, e.pleCacheMeta, &e.plePreloadCancel)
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
		}()
	})
}

// SavePLECacheIfDirty atomically persists hot PLE n-gram sets to Options.PLECacheFile when enabled.
// When periodic is true (idle watchdog), requires >= 50,000 new inserts since the last save to avoid SSD wear.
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
				loc.Tier = TierSSD
				loc.SegIdx = -1
				loc.Offset = 0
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
	// Pick lowest-ID (oldest / coldest tail) spill segment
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
			loc.Tier = TierSSD
			loc.SegIdx = -1
			loc.Offset = 0
			loc.PtrGate, loc.PtrUp, loc.PtrDown = pG, pU, pD
		}
	}
	e.locMu.Unlock()
	capBytes := sp.Cap
	sp.Free()
	delete(e.spillSegs, coldID)
	return capBytes, true
}

// GrowRAMOneSegment reloads the hottest unloaded Tier 2 SysRAM segment via 4-thread parallel O_DIRECT FASTLOAD
// (zero OS page cache pollution, ~370-390 ms/seg per Spec 7.3).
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
	newSeg, err := AllocRAMSegment(0) // lazy fault behind O_DIRECT writes
	if err != nil {
		return 0, err
	}
	directFile, _, err := iouring.OpenDirect(e.shard2Path)
	if err != nil {
		newSeg.Free()
		return 0, err
	}
	defer directFile.Close()
	directFD := int(directFile.Fd())

	plan := segMeta.Plan
	const numReaders = 4
	var nextIdx atomic.Int64
	var readErr atomic.Value
	var wg sync.WaitGroup
	for w := 0; w < numReaders; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			bounce, errM := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
			if errM != nil {
				readErr.Store(errM)
				return
			}
			defer syscall.Munmap(bounce)
			for {
				idx := int(nextIdx.Add(1) - 1)
				if idx >= len(plan) {
					return
				}
				ent := plan[idx]
				dst := newSeg.Mem[ent.segOff : ent.segOff+ent.blobSz]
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
		}()
	}
	wg.Wait()
	if v := readErr.Load(); v != nil {
		newSeg.Free()
		return 0, v.(error)
	}

	if e.canLockRAMSegmentGTT() {
		_ = newSeg.LockGTT(e.hsaCtx)
	}
	e.locMu.Lock()
	segMeta.Mem = newSeg.Mem
	segMeta.GTTBuf = newSeg.GTTBuf
	for _, ent := range plan {
		loc := &e.expertLocs[ent.flat]
		if loc.Tier == TierSSD {
			dst := segMeta.Mem[ent.segOff : ent.segOff+ent.blobSz]
			loc.Tier = TierRAM
			loc.SegIdx = targetIdx
			loc.Offset = ent.segOff
			loc.PtrGate = unsafe.Pointer(&dst[0])
			loc.PtrUp = unsafe.Pointer(&dst[ent.aG])
			loc.PtrDown = unsafe.Pointer(&dst[ent.aG+ent.aU])
			loc.GTTBDAGate = segMeta.GTTAddrOf(loc.PtrGate)
			loc.GTTBDAUp = segMeta.GTTAddrOf(loc.PtrUp)
			loc.GTTBDADown = segMeta.GTTAddrOf(loc.PtrDown)
			e.syncExpertTableEntry(ent.flat)
			loadedExperts++
		}
	}
	e.locMu.Unlock()

	e.refreshTierMetricsLocked()
	return loadedExperts, nil
}
