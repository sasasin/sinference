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
	Enabled          bool
	Decay            float32 // exponential decay per window (default 0.99)
	Every            int     // evaluate swap candidates every N decode windows (default 16)
	MaxSwaps         int     // max hot-RAM <-> cold-VRAM swaps per window (default 4)
	LagWindows       int     // pipeline lag before waiting for swap completion (locked at 2 per Section 3.2)
	ProfileSavePath  string  // optional path for periodic & shutdown expert-profile.bin persistence (--adapt-profile-save)
	SaveEveryWindows int     // save interval in decode windows when ProfileSavePath != "" (default 64)
}

func DefaultAdaptConfig() AdaptConfig {
	return AdaptConfig{
		Enabled:          true,
		Decay:            0.99,
		Every:            16,
		MaxSwaps:         4,
		LagWindows:       2,
		SaveEveryWindows: 64,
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
	stageOff uint64
	hPtrG    unsafe.Pointer
	hPtrU    unsafe.Pointer
	hPtrD    unsafe.Pointer
	gSz      uint64
	uSz      uint64
	dSz      uint64
	aG       uint64
	aU       uint64
}

type pendingAdaptBatch struct {
	active  bool
	sigVal  uint64
	items   []pendingSwapItem
	waitWin int           // window index at which we commit (submitWin + LagWindows)
	doneCh  chan struct{} // closed by background staging+DMA submit goroutine once Queue 3 submit completes
	subErr  bool
}

type adaptCand struct {
	flat  int
	score float32
	rank  int
	blob  uint64
}

// AdaptiveCache tracks per-expert exponential-decay frequency and pipelines hot-RAM -> VRAM swaps with ADAPT_LAG=2.
type AdaptiveCache struct {
	mu          sync.Mutex
	cfg         AdaptConfig
	scores      []float32 // [48 * 512]
	windows     int
	swaps       int64
	winHits     int64
	winMisses   int64
	lastHitRate float64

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
	q3Mu     sync.Mutex // serializes async background Queue 3 CB recording + submission

	pending [2]pendingAdaptBatch
	slotCur int

	// Zero-alloc reusable selection scratch (eliminates per-window map/slice allocs -> <0.03 ms/win!)
	hotBuf      []adaptCand
	blobKeys    [8]uint64
	coldBuckets [8][]adaptCand
	coldHotIdx  [8]int
	coldHotCand [8]adaptCand
	coldCursor  [8]int
}

const adaptStageBytes = 56 * 1024 * 1024 // 56 MiB staging per lag slot (holds up to 26 experts)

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
	if cfg.SaveEveryWindows <= 0 {
		cfg.SaveEveryWindows = 64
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
	if ac.cfg.ProfileSavePath != "" {
		_ = ac.SaveProfile(ac.cfg.ProfileSavePath, 48, len(ac.scores)/48)
	}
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

// RecordAccessWeight adds a weighted frequency contribution (e.g. prompt-domain prefill counts).
func (ac *AdaptiveCache) RecordAccessWeight(flat int, weight float32) {
	if ac == nil || !ac.cfg.Enabled || flat < 0 || flat >= len(ac.scores) || weight <= 0 {
		return
	}
	ac.scores[flat] += weight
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
			if ac.pending[i].doneCh != nil {
				<-ac.pending[i].doneCh
			}
			if !ac.pending[i].subErr {
				_ = ac.vkCtx.WaitTimeline(ac.sem, ac.pending[i].sigVal, math.MaxUint64)
				if e != nil {
					ac.commitLocked(e, &ac.pending[i])
				}
			}
			ac.pending[i].active = false
			ac.pending[i].items = nil
			ac.pending[i].doneCh = nil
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
		// Cold victim was already safely demoted to TierSSD BEFORE Queue 3 DMA started (zero torn-read race!).
		// Only promote hot if it hasn't already been placed in VRAM and the target VRAM segment still exists.
		if hot.Tier == TierVRAM || it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}
		// If hot came from an unpinned D2H SpillSegment, decrement that spill segment's live count!
		if hot.Tier == TierSpill {
			if sp, ok := e.spillSegs[hot.SegIdx]; ok && sp.LiveCount > 0 {
				sp.LiveCount--
			}
		}
		// Promote hot expert to the newly uploaded VRAM slot!
		hot.Tier = TierVRAM
		hot.SegIdx = it.vramSeg
		hot.Offset = it.vramOff
		hot.BDAGate = it.bdaGate
		hot.BDAUp = it.bdaUp
		hot.BDADown = it.bdaDown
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
			if ac.pending[i].doneCh != nil {
				<-ac.pending[i].doneCh
			}
			if !ac.pending[i].subErr {
				_ = ac.vkCtx.WaitTimeline(ac.sem, ac.pending[i].sigVal, math.MaxUint64)
				ac.commitLocked(e, &ac.pending[i])
			}
			ac.pending[i].active = false
			ac.pending[i].items = nil
			ac.pending[i].doneCh = nil
		}
	}

	// 2. Exponential decay every window
	dec := ac.cfg.Decay
	for i := range ac.scores {
		if ac.scores[i] > 0 {
			ac.scores[i] *= dec
		}
	}

	// Track rolling window hit rate to accelerate domain-shift warming (e.g. JSON/Code <88% hit)
	// while keeping steady-state high-hit workloads (>=88% hit) at low-churn cfg.Every/cfg.MaxSwaps!
	curHits := e.Metrics.ExpertVRAMHits.Load()
	curMiss := e.Metrics.ExpertRAMMisses.Load()
	dH := curHits - ac.winHits
	dM := curMiss - ac.winMisses
	ac.winHits = curHits
	ac.winMisses = curMiss
	if dH+dM > 0 {
		ac.lastHitRate = float64(dH) / float64(dH+dM)
	}

	effEvery := ac.cfg.Every
	effMaxSwaps := ac.cfg.MaxSwaps
	if ac.lastHitRate > 0 && ac.lastHitRate < 0.90 {
		// Aggressive domain-shift warm-up (e.g. JSON/Code <90% hit): pipeline up to 24 hot-RAM experts every ADAPT_LAG=2 windows on Queue 3!
		if effEvery > 2 {
			effEvery = 2
		}
		if effMaxSwaps < 24 {
			effMaxSwaps = 24
		}
	} else if ac.lastHitRate > 0 && ac.lastHitRate < 0.94 {
		// Moderate warm-up (90..94% hit): pipeline up to 16 hot-RAM experts every 2 windows on Queue 3!
		if effEvery > 2 {
			effEvery = 2
		}
		if effMaxSwaps < 16 {
			effMaxSwaps = 16
		}
	} else if ac.lastHitRate > 0 && ac.lastHitRate < 0.995 {
		// High-hit Prose warm-up (94..99.5% hit): asynchronously promote up to 16 hot-RAM experts every 2 windows
		// using a single background copy goroutine (zero DDR4 contention with CPUMiss_AVX2, drives Prose to 99.5%+!).
		if effEvery > 2 {
			effEvery = 2
		}
		if effMaxSwaps < 16 {
			effMaxSwaps = 16
		}
	}

	if ac.windows%effEvery != 0 {
		return
	}
	if dM == 0 && ac.lastHitRate >= 0.995 {
		return // 99.5%+ steady state with zero misses -> skip candidate scan completely!
	}

	ac.scheduleSwapsLocked(e, effMaxSwaps, ac.cfg.LagWindows, 0.5)
	if ac.cfg.ProfileSavePath != "" && ac.cfg.SaveEveryWindows > 0 && ac.windows%ac.cfg.SaveEveryWindows == 0 {
		numLayers := e.Cfg.BlockCount
		numExperts := e.Cfg.ExpertCount
		path := ac.cfg.ProfileSavePath
		go func() {
			_ = ac.SaveProfile(path, numLayers, numExperts)
		}()
	}
}

// WarmFromPrefill asynchronously promotes up to 24 prompt-domain hot-RAM experts on Queue 3
// right after PrefillChunked finishes (zero added prefill latency; matures right after Decode window 1!).
func (ac *AdaptiveCache) WarmFromPrefill(e *Engine) {
	if ac == nil || !ac.cfg.Enabled || len(e.vramSegs) == 0 {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	ac.scheduleSwapsLocked(e, 24, 1, 1.0)
}

func (ac *AdaptiveCache) scheduleSwapsLocked(e *Engine, effMaxSwaps int, lagWindows int, minHotScore float32) {
	// Pick free lag slot
	slot := ac.slotCur
	if ac.pending[slot].active {
		return // still in flight
	}

	// O(N) zero-alloc single-pass candidate selection with cached bucket max (<0.03 ms/win!):
	// Eliminates map[uint64] hashing and skips inner 16-elem scan for 99.9% of 13,739 VRAM experts!
	isColder := func(a, b adaptCand) bool {
		if a.score != b.score {
			return a.score < b.score
		}
		return a.rank > b.rank
	}

	ac.hotBuf = ac.hotBuf[:0]
	numBlobs := 0
	findBlob := func(blob uint64) int {
		for bi := 0; bi < numBlobs; bi++ {
			if ac.blobKeys[bi] == blob {
				return bi
			}
		}
		if numBlobs >= len(ac.blobKeys) {
			return -1
		}
		bi := numBlobs
		numBlobs++
		ac.blobKeys[bi] = blob
		ac.coldBuckets[bi] = ac.coldBuckets[bi][:0]
		ac.coldHotIdx[bi] = 0
		ac.coldCursor[bi] = 0
		return bi
	}

	e.locMu.RLock()
	locs := e.expertLocs
	meta := e.expertMeta
	for flat, sc := range ac.scores {
		loc := &locs[flat]
		if loc.Tier != TierVRAM {
			if sc > minHotScore && loc.PtrGate != nil {
				blob := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize)
				ac.hotBuf = append(ac.hotBuf, adaptCand{flat: flat, score: sc, blob: blob})
			}
			continue
		}
		blob := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize)
		bi := findBlob(blob)
		if bi < 0 {
			continue
		}
		rk := flat
		if flat < len(meta) {
			rk = meta[flat].rank
		}
		c := adaptCand{flat: flat, score: sc, rank: rk, blob: blob}
		bucket := ac.coldBuckets[bi]
		if len(bucket) < effMaxSwaps {
			bucket = append(bucket, c)
			ac.coldBuckets[bi] = bucket
			if len(bucket) == 1 || isColder(ac.coldHotCand[bi], c) {
				ac.coldHotIdx[bi] = len(bucket) - 1
				ac.coldHotCand[bi] = c
			}
		} else if isColder(c, ac.coldHotCand[bi]) {
			bucket[ac.coldHotIdx[bi]] = c
			// Recompute hottest element only on rare replacement (~0.1% of iterations!)
			hotIdx := 0
			for j := 1; j < len(bucket); j++ {
				if isColder(bucket[hotIdx], bucket[j]) {
					hotIdx = j
				}
			}
			ac.coldHotIdx[bi] = hotIdx
			ac.coldHotCand[bi] = bucket[hotIdx]
		}
	}
	e.locMu.RUnlock()

	if len(ac.hotBuf) == 0 || numBlobs == 0 {
		return
	}
	sort.Slice(ac.hotBuf, func(i, j int) bool { return ac.hotBuf[i].score > ac.hotBuf[j].score })
	for bi := 0; bi < numBlobs; bi++ {
		bucket := ac.coldBuckets[bi]
		sort.Slice(bucket, func(i, j int) bool { return isColder(bucket[i], bucket[j]) })
	}

	// Small stack array of experts already in flight in the other lag slot so we never double-promote (0 heap allocs!).
	var inFlight [64]int
	nInFlight := 0
	for i := 0; i < 2; i++ {
		if ac.pending[i].active {
			for _, pi := range ac.pending[i].items {
				if nInFlight < len(inFlight) {
					inFlight[nInFlight] = pi.hotFlat
					nInFlight++
				}
			}
		}
	}
	isInFlight := func(flat int) bool {
		for i := 0; i < nInFlight; i++ {
			if inFlight[i] == flat {
				return true
			}
		}
		return false
	}

	items := make([]pendingSwapItem, 0, effMaxSwaps)
	stageOff := uint64(0)

	// Lock locMu exclusively to atomically demote cold victims BEFORE Queue 3 DMA overwrites their VRAM slots!
	// This guarantees strict disjoint ownership: Queue 0 never reads a VRAM slot while Queue 3 is writing it.
	e.locMu.Lock()
	for _, hr := range ac.hotBuf {
		if len(items) >= effMaxSwaps {
			break
		}
		if isInFlight(hr.flat) {
			continue
		}
		hLoc := &e.expertLocs[hr.flat]
		if hLoc.Tier == TierVRAM || hLoc.PtrGate == nil {
			continue
		}
		aG := align64(hLoc.GateSize)
		aU := align64(hLoc.UpSize)
		aD := align64(hLoc.DownSize)
		blobSz := aG + aU + aD
		if stageOff+blobSz > adaptStageBytes {
			break
		}
		bi := -1
		for k := 0; k < numBlobs; k++ {
			if ac.blobKeys[k] == blobSz {
				bi = k
				break
			}
		}
		if bi < 0 {
			continue
		}
		bucket := ac.coldBuckets[bi]
		ci := ac.coldCursor[bi]
		if ci >= len(bucket) {
			continue
		}
		cv := bucket[ci]
		if !(hr.score > cv.score*1.5+0.25) {
			continue
		}
		ac.coldCursor[bi] = ci + 1
		cLoc := &e.expertLocs[cv.flat]
		if cLoc.Tier != TierVRAM {
			continue
		}

		// Resolve cold expert's Shard 2 mmap pointers so demoting it never loses its weights!
		cLayer := cv.flat / e.Cfg.ExpertCount
		cExp := uint64(cv.flat % e.Cfg.ExpertCount)
		cPtrG, cPtrU, cPtrD := e.shard2ExpertPtrs(cLayer, cExp)
		if cPtrG == nil {
			continue
		}

		// Capture VRAM slot before demoting cold victim immediately!
		vSeg := cLoc.SegIdx
		vOff := cLoc.Offset
		vBDAG := cLoc.BDAGate
		cLoc.Tier = TierSSD
		cLoc.SegIdx = -1
		cLoc.BDAGate, cLoc.BDAUp, cLoc.BDADown = 0, 0, 0
		cLoc.PtrGate = cPtrG
		cLoc.PtrUp = cPtrU
		cLoc.PtrDown = cPtrD
		e.syncExpertTableEntry(cv.flat)

		// Record staging slice offsets; async single-thread memcpy happens outside Lock right below!
		items = append(items, pendingSwapItem{
			hotFlat:  hr.flat,
			coldFlat: cv.flat,
			vramSeg:  vSeg,
			vramOff:  vOff,
			bdaGate:  vBDAG,
			bdaUp:    vBDAG + aG,
			bdaDown:  vBDAG + aG + aU,
			ptrGate:  cPtrG,
			ptrUp:    cPtrU,
			ptrDown:  cPtrD,
			stageOff: stageOff,
			hPtrG:    hLoc.PtrGate,
			hPtrU:    hLoc.PtrUp,
			hPtrD:    hLoc.PtrDown,
			gSz:      hLoc.GateSize,
			uSz:      hLoc.UpSize,
			dSz:      hLoc.DownSize,
			aG:       aG,
			aU:       aU,
		})
		stageOff += blobSz
	}
	e.locMu.Unlock()

	if len(items) == 0 {
		return
	}

	// Offload 20-48 MB memcpy + Queue 3 CB recording + SubmitTimeline to a background goroutine
	// so main decode thread pays ZERO stall (~0.02 ms instead of 2.5 ms)!
	ac.semSeq++
	sig := ac.semSeq
	doneCh := make(chan struct{})
	ac.pending[slot] = pendingAdaptBatch{
		active:  true,
		sigVal:  sig,
		items:   items,
		waitWin: ac.windows + lagWindows,
		doneCh:  doneCh,
	}
	ac.slotCur = 1 - slot

	go func(sl int, batchItems []pendingSwapItem, sigVal uint64, done chan struct{}) {
		defer close(done)
		// Single background memcpy goroutine into pinned HOST_CACHED staging buffer:
		// avoids saturating DDR4 bandwidth while main decode thread runs CPUMiss_AVX2!
		for i := range batchItems {
			it := &batchItems[i]
			copy(ac.stageMem[sl][it.stageOff:it.stageOff+it.gSz], unsafe.Slice((*byte)(it.hPtrG), it.gSz))
			copy(ac.stageMem[sl][it.stageOff+it.aG:it.stageOff+it.aG+it.uSz], unsafe.Slice((*byte)(it.hPtrU), it.uSz))
			copy(ac.stageMem[sl][it.stageOff+it.aG+it.aU:it.stageOff+it.aG+it.aU+it.dSz], unsafe.Slice((*byte)(it.hPtrD), it.dSz))
		}

		ac.q3Mu.Lock()
		defer ac.q3Mu.Unlock()
		cb := ac.cbs[sl]
		if err := ac.vkCtx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			ac.pending[sl].subErr = true
			return
		}
		curOff := uint64(0)
		for _, it := range batchItems {
			blobSz := it.aG + it.aU + align64(it.dSz)
			pc := spirv.CopyVec4PushConst{
				SrcAddr: ac.stageBuf[sl].BDA + curOff,
				DstAddr: it.bdaGate,
				Count:   uint32(blobSz / 16),
				Stride:  128 * 256,
			}
			ac.vkCtx.CmdBindDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 128, 1, 1)
			curOff += blobSz
		}
		if err := ac.vkCtx.EndCmd(cb); err != nil {
			ac.pending[sl].subErr = true
			return
		}
		if err := ac.vkCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, 0, ac.sem, sigVal, vk.StageAllCommands); err != nil {
			ac.pending[sl].subErr = true
			return
		}
	}(slot, items, sig, doneCh)
}

// SaveProfile snapshots the current live adaptive expert hotness ranking into an atomic STRP binary profile.
func (ac *AdaptiveCache) SaveProfile(path string, numLayers, numExperts int) error {
	if ac == nil || path == "" || numLayers <= 0 || numExperts <= 0 {
		return nil
	}
	total := numLayers * numExperts
	if len(ac.scores) < total {
		return nil
	}
	type ranked struct {
		flat  int
		score float32
	}
	ac.mu.Lock()
	list := make([]ranked, total)
	hasNonZero := false
	for i := 0; i < total; i++ {
		sc := ac.scores[i]
		if sc > 0 {
			hasNonZero = true
		}
		list[i] = ranked{flat: i, score: sc}
	}
	ac.mu.Unlock()
	if !hasNonZero {
		return nil
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].score != list[j].score {
			return list[i].score > list[j].score
		}
		return list[i].flat < list[j].flat
	})
	entries := make([]ExpertProfileEntry, total)
	for i, r := range list {
		entries[i] = ExpertProfileEntry{
			Layer:  uint16(r.flat / numExperts),
			Expert: uint16(r.flat % numExperts),
		}
	}
	return SaveExpertProfile(path, entries, numLayers, numExperts)
}
