package engine

import (
	"math"
	"sort"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// AdaptConfig configures the dynamic VRAM expert cache with ADAPT_LAG=2 async swap pipelining (Section 3.2).
type AdaptConfig struct {
	Enabled    bool
	Decay      float32 // exponential decay per window (default 0.99)
	Every      int     // evaluate swap candidates every N decode windows (default 16)
	MaxSwaps   int     // max hot-RAM <-> cold-VRAM swaps per window (default 4)
	LagWindows int     // pipeline lag before waiting for swap completion (locked at 2 per Section 3.2)
}

func DefaultAdaptConfig() AdaptConfig {
	return AdaptConfig{
		Enabled:    true,
		Decay:      0.99,
		Every:      16,
		MaxSwaps:   4,
		LagWindows: 2,
	}
}

type pendingSwapItem struct {
	hotFlat  int
	coldFlat int
	vramSeg  int
	vramOff  uint64
	bdaGate  uint64
	bdaUp    uint64
	bdaDown  uint64
	ramSeg   int
	ramOff   uint64
	ptrGate  unsafe.Pointer
	ptrUp    unsafe.Pointer
	ptrDown  unsafe.Pointer
}

type pendingAdaptBatch struct {
	active  bool
	sigVal  uint64
	items   []pendingSwapItem
	waitWin int // window index at which we commit (submitWin + LagWindows)
}

// AdaptiveCache tracks per-expert exponential-decay frequency and pipelines hot-RAM -> VRAM swaps with ADAPT_LAG=2.
type AdaptiveCache struct {
	mu      sync.Mutex
	cfg     AdaptConfig
	scores  []float32 // [48 * 512]
	windows int
	swaps   int64

	// Dedicated async copy resources on Queue 3 (Adaptive Swap queue per Section 8.3)
	vkCtx    *vk.Context
	pool     *vk.CommandPool
	cbs      [2]*vk.CommandBuffer
	stageBuf [2]*vk.Buffer
	stageMem [2][]byte
	copyPipe *vk.ComputePipeline
	sem      *vk.TimelineSemaphore
	semSeq   uint64
	queueIdx uint32

	pending [2]pendingAdaptBatch
	slotCur int
}

const adaptStageBytes = 16 * 1024 * 1024 // 16 MiB staging per lag slot (holds up to 8 experts)

func NewAdaptiveCache(vkCtx *vk.Context, totalExperts int, cfg AdaptConfig) (*AdaptiveCache, error) {
	if cfg.Decay <= 0 || cfg.Decay >= 1 {
		cfg.Decay = 0.99
	}
	if cfg.Every <= 0 {
		cfg.Every = 16
	}
	if cfg.MaxSwaps <= 0 {
		cfg.MaxSwaps = 4
	}
	if cfg.LagWindows <= 0 {
		cfg.LagWindows = 2
	}
	ac := &AdaptiveCache{
		cfg:      cfg,
		scores:   make([]float32, totalExperts),
		vkCtx:    vkCtx,
		queueIdx: 0,
	}
	if vkCtx.Info.QueueCount > 3 {
		ac.queueIdx = 3 // Q3 = Adaptive Swap / D2H spill
	} else if vkCtx.Info.QueueCount > 1 {
		ac.queueIdx = 1
	}
	if !cfg.Enabled {
		return ac, nil
	}
	var err error
	if ac.pool, err = vkCtx.CreateCommandPool(); err != nil {
		return nil, err
	}
	if ac.copyPipe, err = vkCtx.CreateComputePipeline(spirv.CopyVec4Shader(256), uint32(unsafe.Sizeof(spirv.CopyVec4PushConst{})), 32); err != nil {
		ac.Close()
		return nil, err
	}
	if ac.sem, err = vkCtx.CreateTimelineSemaphore(0); err != nil {
		ac.Close()
		return nil, err
	}
	for i := 0; i < 2; i++ {
		if ac.cbs[i], err = vkCtx.AllocCommandBuffer(ac.pool); err != nil {
			ac.Close()
			return nil, err
		}
		b, err := vkCtx.CreateBuffer(adaptStageBytes, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			ac.Close()
			return nil, err
		}
		p, err := vkCtx.MapBuffer(b)
		if err != nil {
			vkCtx.DestroyBuffer(b)
			ac.Close()
			return nil, err
		}
		ac.stageBuf[i] = b
		ac.stageMem[i] = unsafe.Slice((*byte)(p), adaptStageBytes)
	}
	return ac, nil
}

func (ac *AdaptiveCache) Close() {
	if ac == nil || ac.vkCtx == nil {
		return
	}
	ac.FlushPending(nil)
	for i := 0; i < 2; i++ {
		if ac.stageBuf[i] != nil {
			ac.vkCtx.DestroyBuffer(ac.stageBuf[i])
			ac.stageBuf[i] = nil
		}
	}
	if ac.sem != nil {
		ac.vkCtx.DestroySemaphore(ac.sem)
		ac.sem = nil
	}
	if ac.copyPipe != nil {
		ac.vkCtx.DestroyComputePipeline(ac.copyPipe)
		ac.copyPipe = nil
	}
	if ac.pool != nil {
		ac.vkCtx.DestroyCommandPool(ac.pool)
		ac.pool = nil
	}
}

// RecordAccess increments frequency for a chosen routed expert (flat = layer*512 + expert).
func (ac *AdaptiveCache) RecordAccess(flat int) {
	if ac == nil || !ac.cfg.Enabled || flat < 0 || flat >= len(ac.scores) {
		return
	}
	ac.scores[flat] += 1.0
}

// TotalSwaps returns the cumulative number of hot-RAM -> VRAM swaps committed.
func (ac *AdaptiveCache) TotalSwaps() int64 {
	if ac == nil {
		return 0
	}
	return ac.swaps
}

// FlushPending waits for any in-flight ADAPT_LAG=2 uploads and commits them if e != nil.
func (ac *AdaptiveCache) FlushPending(e *Engine) {
	if ac == nil || !ac.cfg.Enabled {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	for i := 0; i < 2; i++ {
		if ac.pending[i].active {
			_ = ac.vkCtx.WaitTimeline(ac.sem, ac.pending[i].sigVal, math.MaxUint64)
			if e != nil {
				ac.commitLocked(e, &ac.pending[i])
			}
			ac.pending[i].active = false
			ac.pending[i].items = nil
		}
	}
}

func (ac *AdaptiveCache) commitLocked(e *Engine, b *pendingAdaptBatch) {
	if len(b.items) == 0 {
		return
	}
	e.locMu.Lock()
	defer e.locMu.Unlock()
	for _, it := range b.items {
		hot := &e.expertLocs[it.hotFlat]
		cold := &e.expertLocs[it.coldFlat]
		// Only commit if tiers haven't changed externally (e.g. Elastic shrink)
		if hot.Tier == TierVRAM || cold.Tier != TierVRAM {
			continue
		}
		// If hot came from an unpinned D2H SpillSegment, decrement that spill segment's live count!
		if hot.Tier == TierSpill {
			if sp, ok := e.spillSegs[hot.SegIdx]; ok && sp.LiveCount > 0 {
				sp.LiveCount--
			}
		}
		// Demote cold VRAM expert back to Shard 2 mmap fallback (TierSSD)
		cold.Tier = TierSSD
		cold.SegIdx = -1
		cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
		cold.PtrGate = it.ptrGate
		cold.PtrUp = it.ptrUp
		cold.PtrDown = it.ptrDown

		// Promote hot expert to the newly uploaded VRAM slot!
		hot.Tier = TierVRAM
		hot.SegIdx = it.vramSeg
		hot.Offset = it.vramOff
		hot.BDAGate = it.bdaGate
		hot.BDAUp = it.bdaUp
		hot.BDADown = it.bdaDown
		e.syncExpertTableEntry(it.coldFlat)
		e.syncExpertTableEntry(it.hotFlat)
		ac.swaps++
	}
}

// StepWindow is called after each decode window: commits any batch whose ADAPT_LAG=2 elapsed,
// decays scores, and schedules a new non-blocking async upload every cfg.Every windows.
func (ac *AdaptiveCache) StepWindow(e *Engine) {
	if ac == nil || !ac.cfg.Enabled || len(e.vramSegs) == 0 {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()

	ac.windows++

	// 1. Commit any pending batch that has matured (ADAPT_LAG=2 windows ago!)
	for i := 0; i < 2; i++ {
		if ac.pending[i].active && ac.windows >= ac.pending[i].waitWin {
			_ = ac.vkCtx.WaitTimeline(ac.sem, ac.pending[i].sigVal, math.MaxUint64)
			ac.commitLocked(e, &ac.pending[i])
			ac.pending[i].active = false
			ac.pending[i].items = nil
		}
	}

	// 2. Exponential decay every window
	dec := ac.cfg.Decay
	for i := range ac.scores {
		if ac.scores[i] > 0 {
			ac.scores[i] *= dec
		}
	}

	if ac.windows%ac.cfg.Every != 0 {
		return
	}

	// Pick free lag slot
	slot := ac.slotCur
	if ac.pending[slot].active {
		return // still in flight
	}

	// Find top hot RAM experts and coldest VRAM experts with matching blob size (same layer or same quant pair!)
	type cand struct {
		flat  int
		score float32
		blob  uint64
	}
	var hotRAM []cand
	var coldVRAM []cand

	e.locMu.RLock()
	for flat, sc := range ac.scores {
		loc := &e.expertLocs[flat]
		blob := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize)
		if loc.Tier != TierVRAM && sc > 0.5 && loc.PtrGate != nil {
			hotRAM = append(hotRAM, cand{flat: flat, score: sc, blob: blob})
		} else if loc.Tier == TierVRAM {
			coldVRAM = append(coldVRAM, cand{flat: flat, score: sc, blob: blob})
		}
	}
	e.locMu.RUnlock()

	if len(hotRAM) == 0 || len(coldVRAM) == 0 {
		return
	}
	sort.Slice(hotRAM, func(i, j int) bool { return hotRAM[i].score > hotRAM[j].score })
	sort.Slice(coldVRAM, func(i, j int) bool { return coldVRAM[i].score < coldVRAM[j].score })

	var items []pendingSwapItem
	usedCold := make(map[int]bool)
	stageOff := uint64(0)

	e.locMu.RLock()
	for _, hr := range hotRAM {
		if len(items) >= ac.cfg.MaxSwaps {
			break
		}
		hLoc := &e.expertLocs[hr.flat]
		aG := align64(hLoc.GateSize)
		aU := align64(hLoc.UpSize)
		aD := align64(hLoc.DownSize)
		blobSz := aG + aU + aD
		if stageOff+blobSz > adaptStageBytes {
			break
		}
		// Match coldest VRAM slot with >= blobSz (exact match preferred!)
		bestColdIdx := -1
		for ci, cv := range coldVRAM {
			if usedCold[cv.flat] {
				continue
			}
			if cv.blob == blobSz && hr.score > cv.score*1.5+0.25 {
				bestColdIdx = ci
				break
			}
		}
		if bestColdIdx < 0 {
			continue
		}
		cv := coldVRAM[bestColdIdx]
		usedCold[cv.flat] = true
		cLoc := &e.expertLocs[cv.flat]

		// Resolve cold expert's Shard 2 mmap pointers so demoting it never loses its weights!
		cLayer := cv.flat / e.Cfg.ExpertCount
		cExp := uint64(cv.flat % e.Cfg.ExpertCount)
		cPtrG, cPtrU, cPtrD := e.shard2ExpertPtrs(cLayer, cExp)
		if cPtrG == nil {
			continue
		}

		// Pack hot RAM expert into staging buffer
		copy(ac.stageMem[slot][stageOff:stageOff+hLoc.GateSize], unsafe.Slice((*byte)(hLoc.PtrGate), hLoc.GateSize))
		copy(ac.stageMem[slot][stageOff+aG:stageOff+aG+hLoc.UpSize], unsafe.Slice((*byte)(hLoc.PtrUp), hLoc.UpSize))
		copy(ac.stageMem[slot][stageOff+aG+aU:stageOff+aG+aU+hLoc.DownSize], unsafe.Slice((*byte)(hLoc.PtrDown), hLoc.DownSize))

		items = append(items, pendingSwapItem{
			hotFlat:  hr.flat,
			coldFlat: cv.flat,
			vramSeg:  cLoc.SegIdx,
			vramOff:  cLoc.Offset,
			bdaGate:  cLoc.BDAGate,
			bdaUp:    cLoc.BDAGate + aG,
			bdaDown:  cLoc.BDAGate + aG + aU,
			ptrGate:  cPtrG,
			ptrUp:    cPtrU,
			ptrDown:  cPtrD,
		})
		stageOff += blobSz
	}
	e.locMu.RUnlock()

	if len(items) == 0 {
		return
	}

	// Record non-blocking async BDA CopyVec4 upload on Queue 3!
	cb := ac.cbs[slot]
	if err := ac.vkCtx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return
	}
	curOff := uint64(0)
	for _, it := range items {
		e.locMu.RLock()
		hLoc := &e.expertLocs[it.hotFlat]
		blobSz := align64(hLoc.GateSize) + align64(hLoc.UpSize) + align64(hLoc.DownSize)
		e.locMu.RUnlock()
		pc := spirv.CopyVec4PushConst{
			SrcAddr: ac.stageBuf[slot].BDA + curOff,
			DstAddr: it.bdaGate,
			Count:   uint32(blobSz / 16),
			Stride:  128 * 256,
		}
		ac.vkCtx.CmdBindDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 128, 1, 1)
		curOff += blobSz
	}
	if err := ac.vkCtx.EndCmd(cb); err != nil {
		return
	}

	ac.semSeq++
	sig := ac.semSeq
	if err := ac.vkCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, 0, ac.sem, sig, vk.StageAllCommands); err != nil {
		return
	}
	ac.pending[slot] = pendingAdaptBatch{
		active:  true,
		sigVal:  sig,
		items:   items,
		waitWin: ac.windows + ac.cfg.LagWindows,
	}
	ac.slotCur = 1 - slot
}
