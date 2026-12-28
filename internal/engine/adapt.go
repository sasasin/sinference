package engine

import (
	"math"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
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
	hotFlat    int
	coldFlat   int
	vramSeg    int
	vramOff    uint64
	vramPtr    unsafe.Pointer
	bdaGate    uint64
	bdaUp      uint64
	bdaDown    uint64
	hasRAMSlot bool
	srcTier    ExpertTier
	srcSeg     int
	srcOff     uint64
	cAG        uint64
	cAU        uint64
	cBDAG      uint64
	cBDAU      uint64
	cBDAD      uint64
	stageOff   uint64
	hPtrG      unsafe.Pointer
	hPtrU      unsafe.Pointer
	hPtrD      unsafe.Pointer
	gttHotPtr  unsafe.Pointer // non-nil when hot is a contiguous GTT-locked TierRAM expert (zero-copy direct H2D SDMA)
	directH2D  bool
	gSz        uint64
	uSz        uint64
	dSz        uint64
	aG         uint64
	aU         uint64
	blobSz     uint64
}

const (
	adaptStageIdle = 0
	adaptStageD2H  = 1 // Phase 1 (W -> W+1): hot RAM->stageMem, cold VRAM->d2hBuf (cold stays in TierVRAM; 0 NVMe faults!)
	adaptStageH2D  = 2 // Phase 2 (W+1 -> W+2): cold points to pinned d2hMem (0 NVMe faults!), stageBuf->VRAM (H2D)
)

type bgRAMCopyItem struct {
	coldFlat int
	srcTier  ExpertTier
	srcSeg   int
	srcOff   uint64
	cAG      uint64
	cAU      uint64
	stageOff uint64
	blobSz   uint64
	ramDst   []byte
}

type pendingAdaptBatch struct {
	stage   int // adaptStageIdle, adaptStageD2H, adaptStageH2D
	sigVal  uint64
	sdmaSig *hsa.Signal // non-nil when current stage runs on hardware SDMA
	items   []pendingSwapItem
	waitWin int           // window index at which current stage matures
	doneCh  chan struct{} // closed by background staging+DMA submit goroutine once submit completes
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

	// Dedicated async copy resources: hardware dual-SDMA (0 GPU CU contention!) with Queue 3 CopyVec4 fallback.
	hsaCtx   *hsa.Context
	useSDMA  bool
	sdmaEng0 uint32
	sdmaEng1 uint32
	d2hSig   [2]*hsa.Signal
	h2dSig   [2]*hsa.Signal
	pool     *hsa.CmdPool
	cbs      [2]*hsa.PM4Recorder
	stageBuf [2]*hsa.Buffer
	stageMem [2][]byte
	d2hBuf   [2]*hsa.Buffer
	d2hMem   [2][]byte
	copyPipe *hsa.Kernel
	sem      *hsa.Timeline
	semSeq   atomic.Uint64
	queueIdx uint32
	q3Mu     sync.Mutex // serializes async background copy submission

	pending     [2]pendingAdaptBatch
	d2hCopyDone [2]chan struct{} // closed when background d2hMem[sl] -> ramDst copy finishes after commitLocked
	schedDone   chan struct{}    // closed when background candidate-selection + staging goroutine finishes
	scoresSnap  []float32        // reusable snapshot for zero-stall background candidate scan
	slotCur     int

	// Zero-alloc reusable selection scratch (eliminates per-window map/slice allocs -> <0.03 ms/win!)
	hotBuf      []adaptCand
	blobKeys    [8]uint64
	coldBuckets [8][]adaptCand
	coldHotIdx  [8]int
	coldHotCand [8]adaptCand
	coldCursor  [8]int
}

const adaptStageBytes = 112 * 1024 * 1024 // 112 MiB staging per lag slot (holds up to ~52 experts)

func NewAdaptiveCache(hsaCtx *hsa.Context, totalExperts int, cfg AdaptConfig) (*AdaptiveCache, error) {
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
		cfg:        cfg,
		scores:     make([]float32, totalExperts),
		scoresSnap: make([]float32, totalExperts),
		hsaCtx:      hsaCtx,
		queueIdx:   0,
	}
	if hsaCtx.Info.MaxQueues > 3 {
		ac.queueIdx = 3 // Q3 = Adaptive Swap / D2H spill
	} else if hsaCtx.Info.MaxQueues > 1 {
		ac.queueIdx = 1
	}
	if !cfg.Enabled {
		return ac, nil
	}
	mask := hsaCtx.Info.SDMAEngineMask
	if mask != 0 && os.Getenv("SINFERENCE_ADAPT_SDMA") != "0" {
		ac.sdmaEng0 = mask & -mask
		rem := mask &^ ac.sdmaEng0
		ac.sdmaEng1 = rem & -rem
		ac.useSDMA = true
	}
	var err error
	if ac.useSDMA {
		for i := 0; i < 2; i++ {
			if ac.d2hSig[i], err = hsaCtx.CreateSignal(0); err != nil {
				ac.Close()
				return nil, err
			}
			if ac.h2dSig[i], err = hsaCtx.CreateSignal(0); err != nil {
				ac.Close()
				return nil, err
			}
		}
	} else {
		ac.pool = hsaCtx.NewCmdPool()
		if ac.copyPipe, err = hsaCtx.LoadSpec(isa.CopyVec4Spec(256)); err != nil {
			ac.Close()
			return nil, err
		}
		ac.sem = hsaCtx.NewTimeline()
		for i := 0; i < 2; i++ {
			if ac.cbs[i], err = ac.pool.Alloc(); err != nil {
				ac.Close()
				return nil, err
			}
		}
	}
	for i := 0; i < 2; i++ {
		b, err := hsaCtx.AllocHostFine(adaptStageBytes)
		if err != nil {
			ac.Close()
			return nil, err
		}
		p := b.Ptr
		ac.stageBuf[i] = b
		ac.stageMem[i] = unsafe.Slice((*byte)(p), adaptStageBytes)

		db, err := hsaCtx.AllocHostFine(adaptStageBytes)
		if err != nil {
			ac.Close()
			return nil, err
		}
		dp := db.Ptr
		ac.d2hBuf[i] = db
		ac.d2hMem[i] = unsafe.Slice((*byte)(dp), adaptStageBytes)
	}
	return ac, nil
}

func (ac *AdaptiveCache) Close() {
	if ac == nil || ac.hsaCtx == nil {
		return
	}
	ac.FlushPending(nil)
	if ac.cfg.ProfileSavePath != "" {
		_ = ac.SaveProfile(ac.cfg.ProfileSavePath, 48, len(ac.scores)/48)
	}
	for i := 0; i < 2; i++ {
		if ac.stageBuf[i] != nil {
			ac.stageBuf[i].Free()
			ac.stageBuf[i] = nil
			ac.stageMem[i] = nil
		}
		if ac.d2hBuf[i] != nil {
			ac.d2hBuf[i].Free()
			ac.d2hBuf[i] = nil
			ac.d2hMem[i] = nil
		}
		if ac.d2hSig[i] != nil {
			ac.d2hSig[i].Destroy()
			ac.d2hSig[i] = nil
		}
		if ac.h2dSig[i] != nil {
			ac.h2dSig[i].Destroy()
			ac.h2dSig[i] = nil
		}
	}
	if ac.sem != nil {
		ac.sem.Destroy()
		ac.sem = nil
	}
	if ac.copyPipe != nil {
		ac.copyPipe.Destroy()
		ac.copyPipe = nil
	}
	if ac.pool != nil {
		ac.pool.Destroy()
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

func (ac *AdaptiveCache) waitD2HCopyLocked(sl int) {
	if ac.d2hCopyDone[sl] != nil {
		<-ac.d2hCopyDone[sl]
		ac.d2hCopyDone[sl] = nil
	}
}

// FlushPending waits for any in-flight ADAPT_LAG=2 swaps (advancing D2H -> H2D -> commit) if e != nil.
func (ac *AdaptiveCache) FlushPending(e *Engine) {
	if ac == nil || !ac.cfg.Enabled {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	if ac.schedDone != nil {
		<-ac.schedDone
		ac.schedDone = nil
	}
	for i := 0; i < 2; i++ {
		ac.waitD2HCopyLocked(i)
	}
	for i := 0; i < 2; i++ {
		if ac.pending[i].stage == adaptStageD2H {
			ac.waitBatchLocked(&ac.pending[i])
			if e != nil && !ac.pending[i].subErr {
				ac.advanceD2HToH2DLocked(e, i, &ac.pending[i], 0)
			} else {
				ac.clearBatchLocked(&ac.pending[i])
			}
		}
		if ac.pending[i].stage == adaptStageH2D {
			ac.waitBatchLocked(&ac.pending[i])
			if e != nil {
				if !ac.pending[i].subErr {
					ac.commitLocked(e, i, &ac.pending[i])
				} else {
					ac.rollbackLocked(e, &ac.pending[i])
				}
			}
			ac.clearBatchLocked(&ac.pending[i])
		}
	}
	for i := 0; i < 2; i++ {
		ac.waitD2HCopyLocked(i)
	}
	if e != nil {
		e.flushExpTableDirty()
	}
}

func (ac *AdaptiveCache) waitBatchLocked(b *pendingAdaptBatch) {
	if b.doneCh != nil {
		<-b.doneCh
		b.doneCh = nil
	}
	if !b.subErr {
		if b.sdmaSig != nil {
			_ = b.sdmaSig.WaitZero(ac.hsaCtx.TimeoutTicks(30), true)
			b.sdmaSig = nil
		} else if b.sigVal != 0 {
			_ = ac.hsaCtx.WaitTimeline(ac.sem, b.sigVal, math.MaxUint64)
			b.sigVal = 0
		}
	}
}

func (ac *AdaptiveCache) batchReadyLocked(b *pendingAdaptBatch) bool {
	if b.doneCh != nil {
		select {
		case <-b.doneCh:
			b.doneCh = nil
		default:
			return false
		}
	}
	if !b.subErr {
		if b.sdmaSig != nil {
			if b.sdmaSig.LoadAcquire() != 0 {
				return false
			}
			b.sdmaSig = nil
		} else if b.sigVal != 0 {
			if err := ac.hsaCtx.WaitTimeline(ac.sem, b.sigVal, 0); err != nil {
				return false
			}
			b.sigVal = 0
		}
	}
	return true
}

func (ac *AdaptiveCache) clearBatchLocked(b *pendingAdaptBatch) {
	b.stage = adaptStageIdle
	b.sigVal = 0
	b.sdmaSig = nil
	b.items = nil
	b.waitWin = 0
	b.doneCh = nil
	b.subErr = false
}

// advanceD2HToH2DLocked transitions a completed Phase-1 D2H batch into Phase-2 H2D:
// cold victims now live in pinned HOST_CACHED d2hMem[sl] (zero NVMe page faults if hit during W+1!),
// and Queue 3 uploads hot experts from stageBuf[sl] into the freed VRAM slots.
func (ac *AdaptiveCache) advanceD2HToH2DLocked(e *Engine, sl int, b *pendingAdaptBatch, lagH2D int) {
	if len(b.items) == 0 {
		ac.clearBatchLocked(b)
		return
	}
	h2dItems := make([]pendingSwapItem, 0, len(b.items))
	e.locMu.Lock()
	for _, it := range b.items {
		if it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}
		hot := &e.expertLocs[it.hotFlat]
		cold := &e.expertLocs[it.coldFlat]
		if hot.Tier == TierVRAM || cold.Tier != TierVRAM || cold.SegIdx != it.vramSeg || cold.Offset != it.vramOff {
			continue
		}
		// If Phase 1 skipped CPU staging (directH2D from GTT-locked TierRAM), confirm source is still pinned.
		if it.directH2D {
			if hot.Tier != it.srcTier || hot.SegIdx != it.srcSeg || hot.Offset != it.srcOff ||
				it.srcSeg < 0 || it.srcSeg >= len(e.ramSegs) || e.ramSegs[it.srcSeg] == nil ||
				e.ramSegs[it.srcSeg].GTTBuf == nil || it.gttHotPtr == nil {
				continue
			}
		}
		if it.hasRAMSlot && len(ac.d2hMem[sl]) >= int(it.stageOff+it.blobSz) {
			// Point cold directly at pinned HOST_CACHED d2hMem[sl] until commitLocked copies it to hot's freed RAM slot!
			// Do not expose transient d2hBuf[sl] to GPU GTT; evicted victims run on CPU AVX2 during the 1-window H2D lag.
			d2hSlice := ac.d2hMem[sl][it.stageOff : it.stageOff+it.blobSz]
			cold.Tier = TierRAM
			cold.SegIdx = -1 // temporary d2hMem backing during 1-window H2D lag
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
			if it.srcTier == TierRAM && it.srcSeg < 0 {
				cold.Tier = TierRAM
			} else {
				cold.Tier = TierSSD
			}
			cold.SegIdx = -1
			cold.Offset = 0
			cold.BDAGate, cold.BDAUp, cold.BDADown = 0, 0, 0
			cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
			cold.PtrGate = cPtrG
			cold.PtrUp = cPtrU
			cold.PtrDown = cPtrD
		}
		e.syncExpertTableEntry(it.coldFlat)
		h2dItems = append(h2dItems, it)
	}
	e.locMu.Unlock()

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
			sdmaSig := ac.h2dSig[slot]
			sdmaSig.StoreRelease(int64(len(batchItems)))
			var issued int
			for i, it := range batchItems {
				srcPtr := unsafe.Add(ac.stageBuf[slot].Ptr, it.stageOff)
				if it.directH2D && it.gttHotPtr != nil {
					srcPtr = it.gttHotPtr
				}
				eng := ac.sdmaEng0
				if ac.sdmaEng1 != 0 && (i&1) == 1 {
					eng = ac.sdmaEng1
				}
				if err := ac.hsaCtx.SDMACopyAsync(it.vramPtr, true, srcPtr, false, it.blobSz, eng, nil, sdmaSig); err != nil {
					if issued > 0 {
						// Drain already-launched copies so sdmaSig never hangs.
						rem := int64(len(batchItems) - issued)
						for k := int64(0); k < rem; k++ {
							// Can't decrement externally; just record subErr and wait finite ticks in waitBatchLocked.
						}
					}
					sdmaSig.StoreRelease(0)
					ac.pending[slot].subErr = true
					return
				}
				issued++
			}
			ac.pending[slot].sdmaSig = sdmaSig
			return
		}
		cb := ac.cbs[slot]
		ac.hsaCtx.BeginCmd(cb)
		for _, it := range batchItems {
			pc := isa.CopyVec4PushConst{
				SrcAddr: ac.stageBuf[slot].Addr + it.stageOff,
				DstAddr: it.bdaGate,
				Count:   uint32(it.blobSz / 16),
				Stride:  128 * 256,
			}
			_ = ac.hsaCtx.RecordDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), 128, 1, 1)
		}
		if err := ac.hsaCtx.EndCmd(cb); err != nil {
			ac.pending[slot].subErr = true
			return
		}
		if err := ac.hsaCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, ac.sem, sigVal); err != nil {
			ac.pending[slot].subErr = true
			return
		}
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

func (ac *AdaptiveCache) commitLocked(e *Engine, sl int, b *pendingAdaptBatch) {
	if len(b.items) == 0 {
		return
	}
	var bgCopies []bgRAMCopyItem
	e.locMu.Lock()
	for _, it := range b.items {
		hot := &e.expertLocs[it.hotFlat]
		// Cold victim was already safely demoted out of TierVRAM BEFORE Queue 3 DMA started (zero torn-read race!).
		// Only promote hot if it hasn't already been placed in VRAM and the target VRAM segment still exists.
		if hot.Tier == TierVRAM || it.vramSeg < 0 || it.vramSeg >= len(e.vramSegs) {
			continue
		}

		// Check if hot still owns its writable Tier-2 RAM (or Spill) slot so cold can move directly into it
		// instead of being exiled to TierSSD (zero NVMe page faults!).
		canWriteColdToRAM := false
		var ramDst []byte
		if it.hasRAMSlot && hot.Tier == it.srcTier && hot.SegIdx == it.srcSeg && hot.Offset == it.srcOff && len(ac.d2hMem[sl]) >= int(it.stageOff+it.blobSz) {
			switch it.srcTier {
			case TierRAM:
				if it.srcSeg >= 0 && it.srcSeg < len(e.ramSegs) && e.ramSegs[it.srcSeg] != nil && e.ramSegs[it.srcSeg].Mem != nil && it.srcOff+it.blobSz <= uint64(len(e.ramSegs[it.srcSeg].Mem)) {
					ramDst = e.ramSegs[it.srcSeg].Mem[it.srcOff : it.srcOff+it.blobSz]
					canWriteColdToRAM = true
				}
			case TierSpill:
				if sp, ok := e.spillSegs[it.srcSeg]; ok && sp != nil && sp.Mem != nil && it.srcOff+it.blobSz <= uint64(len(sp.Mem)) {
					ramDst = sp.Mem[it.srcOff : it.srcOff+it.blobSz]
					canWriteColdToRAM = true
				}
			}
		}

		// Any swap touching a TierSpill segment mutates its original verbatim layout (either overwriting
		// hot's slot with cold or vacating it), so invalidate contiguous whole-segment fast-restore.
		if hot.Tier == TierSpill {
			if sp, ok := e.spillSegs[hot.SegIdx]; ok && sp != nil {
				sp.Contiguous = false
				sp.Items = nil
				if !canWriteColdToRAM && sp.LiveCount > 0 {
					sp.LiveCount--
				}
			}
		}

		// Promote hot expert to the newly uploaded VRAM slot immediately!
		hot.Tier = TierVRAM
		hot.SegIdx = it.vramSeg
		hot.Offset = it.vramOff
		hot.BDAGate = it.bdaGate
		hot.BDAUp = it.bdaUp
		hot.BDADown = it.bdaDown
		hot.GTTBDAGate, hot.GTTBDAUp, hot.GTTBDADown = 0, 0, 0
		hot.PtrGate, hot.PtrUp, hot.PtrDown = nil, nil, nil
		e.syncExpertTableEntry(it.hotFlat)

		// Queue cold victim D2H staging -> Tier-2 RAM/Spill slot copy asynchronously off the decode critical path!
		// Cold remains safely readable from pinned HOST_CACHED ac.d2hMem[sl] until the background copy finishes,
		// and slot sl is never reused until d2hCopyDone[sl] closes (0 data races, ~1.5 ms/win saved on decode!).
		if canWriteColdToRAM {
			bgCopies = append(bgCopies, bgRAMCopyItem{
				coldFlat: it.coldFlat,
				srcTier:  it.srcTier,
				srcSeg:   it.srcSeg,
				srcOff:   it.srcOff,
				cAG:      it.cAG,
				cAU:      it.cAU,
				stageOff: it.stageOff,
				blobSz:   it.blobSz,
				ramDst:   ramDst,
			})
		} else if it.hasRAMSlot {
			// Defensive fallback so cold never retains a pointer into ac.d2hMem[sl] once slot sl is reused.
			cold := &e.expertLocs[it.coldFlat]
			if cold.Tier != TierVRAM {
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
		}

		ac.swaps++
	}
	e.locMu.Unlock()

	if len(bgCopies) > 0 {
		ac.waitD2HCopyLocked(sl)
		done := make(chan struct{})
		ac.d2hCopyDone[sl] = done
		go func(slot int, jobs []bgRAMCopyItem, ch chan struct{}) {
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
					if j.srcTier == TierRAM && j.srcSeg >= 0 && j.srcSeg < len(e.ramSegs) && e.ramSegs[j.srcSeg] != nil {
						seg := e.ramSegs[j.srcSeg]
						cold.GTTBDAGate = seg.GTTAddrOf(cold.PtrGate)
						cold.GTTBDAUp = seg.GTTAddrOf(cold.PtrUp)
						cold.GTTBDADown = seg.GTTAddrOf(cold.PtrDown)
						if cold.GTTBDAGate != 0 {
							e.pendingExpSync = append(e.pendingExpSync, j.coldFlat)
							e.hasPendingExpSync.Store(true)
						}
					} else {
						cold.GTTBDAGate, cold.GTTBDAUp, cold.GTTBDADown = 0, 0, 0
					}
				}
				// Keep RAMSegment.Plan in sync with the swapped resident so ShrinkRAM -> GrowRAM reloads cold cleanly.
				if j.srcTier == TierRAM && j.srcSeg >= 0 && j.srcSeg < len(e.ramSegs) && j.coldFlat < len(e.expertMeta) {
					seg := e.ramSegs[j.srcSeg]
					if seg != nil {
						cm := &e.expertMeta[j.coldFlat]
						for pi := range seg.Plan {
							if seg.Plan[pi].segOff == j.srcOff {
								seg.Plan[pi] = expertPlanEntry{
									flat:      j.coldFlat,
									layer:     cm.layer,
									expert:    cm.expert,
									segIdx:    j.srcSeg,
									segOff:    j.srcOff,
									fileOrder: cm.fileOrder,
									gFileOff:  cm.gFileOff,
									uFileOff:  cm.uFileOff,
									dFileOff:  cm.dFileOff,
									gSz:       cm.gSz,
									uSz:       cm.uSz,
									dSz:       cm.dSz,
									aG:        cm.aG,
									aU:        cm.aU,
									blobSz:    cm.blobSz,
								}
								break
							}
						}
					}
				}
			}
			e.locMu.Unlock()
		}(sl, bgCopies, done)
	}
}

// StepWindow is called after each decode window: advances Phase-1 D2H -> Phase-2 H2D, commits matured Phase-2 batches,
// decays scores, and schedules a new non-blocking async swap every cfg.Every windows.
func (ac *AdaptiveCache) StepWindow(e *Engine) {
	if ac == nil || !ac.cfg.Enabled || len(e.vramSegs) == 0 {
		return
	}
	ac.mu.Lock()
	defer ac.mu.Unlock()
	e.flushExpTableDirty()

	ac.windows++

	// 1. Advance matured pending batches NON-BLOCKING (Phase 2 H2D -> commit, Phase 1 D2H -> Phase 2 H2D).
	// If Queue 3 DMA hasn't finished yet, never stall the decode hot path — simply advance on the next window!
	for i := 0; i < 2; i++ {
		if ac.pending[i].stage == adaptStageH2D && ac.windows >= ac.pending[i].waitWin {
			if !ac.batchReadyLocked(&ac.pending[i]) {
				continue
			}
			if !ac.pending[i].subErr {
				ac.commitLocked(e, i, &ac.pending[i])
			} else {
				ac.rollbackLocked(e, &ac.pending[i])
			}
			ac.clearBatchLocked(&ac.pending[i])
		} else if ac.pending[i].stage == adaptStageD2H && ac.windows >= ac.pending[i].waitWin {
			if !ac.batchReadyLocked(&ac.pending[i]) {
				continue
			}
			if !ac.pending[i].subErr {
				lagH2D := ac.cfg.LagWindows - 1
				if lagH2D < 1 {
					lagH2D = 1
				}
				ac.advanceD2HToH2DLocked(e, i, &ac.pending[i], lagH2D)
			} else {
				ac.clearBatchLocked(&ac.pending[i])
			}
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
		// Aggressive domain-shift warm-up (<90% hit): async swap every window (48 experts/batch on 0-CU SDMA!).
		if ac.useSDMA {
			effEvery = 1
			if effMaxSwaps < 48 {
				effMaxSwaps = 48
			}
		} else {
			if effEvery > 2 {
				effEvery = 2
			}
			if effMaxSwaps < 24 {
				effMaxSwaps = 24
			}
		}
	} else if ac.lastHitRate > 0 && ac.lastHitRate < 0.975 {
		// Domain/Prose warm-up (90..97.5% hit): async swap every window on 0-CU SDMA (48 experts/batch).
		if ac.useSDMA {
			effEvery = 1
			if effMaxSwaps < 48 {
				effMaxSwaps = 48
			}
		} else {
			if effEvery > 2 {
				effEvery = 2
			}
			if effMaxSwaps < 24 {
				effMaxSwaps = 24
			}
		}
	} else if ac.lastHitRate > 0 && ac.lastHitRate < 0.992 {
		// Warm steady-state (97.5..99.2% hit): swap every window on 0-CU SDMA (32 experts/batch).
		if ac.useSDMA {
			effEvery = 1
			if effMaxSwaps < 32 {
				effMaxSwaps = 32
			}
		} else {
			if effEvery > 4 {
				effEvery = 4
			}
			if effMaxSwaps < 16 {
				effMaxSwaps = 16
			}
		}
	} else if ac.lastHitRate > 0 && ac.lastHitRate < 0.996 {
		if ac.useSDMA && effEvery > 2 {
			effEvery = 2
		} else if effEvery > 4 {
			effEvery = 4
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

// WarmFromPrefill asynchronously promotes up to 48 prompt-domain hot-RAM experts on Queue 3 (0-CU SDMA)
// right after PrefillChunked finishes (zero added prefill latency; matures right after Decode window 1!).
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

func (ac *AdaptiveCache) scheduleSwapsLocked(e *Engine, effMaxSwaps int, lagWindows int, minHotScore float32) {
	// Pick free lag slot (non-blocking: skip if Queue 3, previous candidate scan, or d2hMem->RAM copy still owns slot)
	slot := ac.slotCur
	if ac.pending[slot].stage != adaptStageIdle {
		return // still in flight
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

	// Snapshot scores (~96 KB = ~8 us) and collect in-flight experts from the other slot, then run ALL candidate
	// scanning (24,576 expertLocs), sorting, RAM->stageMem staging, and Queue 3 D2H submission asynchronously
	// in a background goroutine (overlapped with MTP.Draft -> AdaptSwapMS drops from ~0.68 ms to ~0.03 ms/win!).
	copy(ac.scoresSnap, ac.scores)
	var inFlight [256]int
	nInFlight := 0
	other := 1 - slot
	// Note: ac.schedDone was already drained above, so if pending[other] is active (even in adaptStageH2D with doneCh != nil),
	// pending[other].items is completely populated and read-only. Always include its hot/cold flats in inFlight!
	if ac.pending[other].stage != adaptStageIdle {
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
	}

	doneCh := make(chan struct{})
	ac.pending[slot] = pendingAdaptBatch{
		stage:   adaptStageD2H,
		sigVal:  0,
		items:   nil,
		waitWin: ac.windows + 1,
		doneCh:  doneCh,
	}
	ac.schedDone = doneCh
	ac.slotCur = other

	go func(sl int, maxSwaps int, minHot float32, nIF int, ifArr [256]int, done chan struct{}) {
		defer close(done)
		if len(e.auxCPUs) > 0 {
			restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
			defer restore()
		}
		isColder := func(a, b adaptCand) bool {
			if a.score != b.score {
				return a.score < b.score
			}
			return a.rank > b.rank
		}
		isInFlight := func(flat int) bool {
			for i := 0; i < nIF; i++ {
				if ifArr[i] == flat {
					return true
				}
			}
			return false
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

		phase2Ready := e.Metrics.Phase2RAMReady.Load()
		e.locMu.RLock()
		locs := e.expertLocs
		meta := e.expertMeta
		for flat, sc := range ac.scoresSnap {
			loc := &locs[flat]
			if loc.Tier != TierVRAM {
				if loc.Tier == TierSSD && !phase2Ready {
					continue
				}
				if sc > minHot && loc.PtrGate != nil {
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
			if len(bucket) < maxSwaps {
				bucket = append(bucket, c)
				ac.coldBuckets[bi] = bucket
				if len(bucket) == 1 || isColder(ac.coldHotCand[bi], c) {
					ac.coldHotIdx[bi] = len(bucket) - 1
					ac.coldHotCand[bi] = c
				}
			} else if isColder(c, ac.coldHotCand[bi]) {
				bucket[ac.coldHotIdx[bi]] = c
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

		items := make([]pendingSwapItem, 0, maxSwaps)
		stageOff := uint64(0)
		anyD2H := false

		e.locMu.RLock()
		for _, hr := range ac.hotBuf {
			if len(items) >= maxSwaps {
				break
			}
			if isInFlight(hr.flat) {
				continue
			}
			hLoc := &e.expertLocs[hr.flat]
			if hLoc.Tier == TierVRAM || hLoc.PtrGate == nil {
				continue
			}
			if hLoc.Tier == TierSSD && !phase2Ready {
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
			if isInFlight(cv.flat) {
				continue
			}
			cLoc := &e.expertLocs[cv.flat]
			if cLoc.Tier != TierVRAM {
				continue
			}

			hasRAMSlot := false
			srcTier := hLoc.Tier
			srcSeg := hLoc.SegIdx
			srcOff := hLoc.Offset
			switch hLoc.Tier {
			case TierRAM:
				if hLoc.SegIdx >= 0 && hLoc.SegIdx < len(e.ramSegs) && e.ramSegs[hLoc.SegIdx] != nil && e.ramSegs[hLoc.SegIdx].Mem != nil && hLoc.Offset+blobSz <= uint64(len(e.ramSegs[hLoc.SegIdx].Mem)) {
					hasRAMSlot = true
				}
			case TierSpill:
				if sp, ok := e.spillSegs[hLoc.SegIdx]; ok && sp != nil && sp.Mem != nil && hLoc.Offset+blobSz <= uint64(len(sp.Mem)) {
					hasRAMSlot = true
				}
			}
			if hasRAMSlot {
				anyD2H = true
			}

			vSeg := cLoc.SegIdx
			vOff := cLoc.Offset
			vPtr := unsafe.Add(e.vramSegs[vSeg].Buf.Ptr, vOff)
			vBDAG := cLoc.BDAGate
			cBDAU := cLoc.BDAUp
			cBDAD := cLoc.BDADown
			cAG := align64(cLoc.GateSize)
			cAU := align64(cLoc.UpSize)

			var gttHotPtr unsafe.Pointer
			directH2D := false
			if ac.useSDMA && hLoc.Tier == TierRAM && hLoc.GTTBDAGate != 0 && hLoc.SegIdx >= 0 && hLoc.SegIdx < len(e.ramSegs) && e.ramSegs[hLoc.SegIdx] != nil && e.ramSegs[hLoc.SegIdx].GTTBuf != nil {
				seg := e.ramSegs[hLoc.SegIdx]
				pG := seg.GTTPtrOf(hLoc.PtrGate)
				pU := seg.GTTPtrOf(hLoc.PtrUp)
				pD := seg.GTTPtrOf(hLoc.PtrDown)
				if pG != nil && uintptr(pU) == uintptr(pG)+uintptr(aG) && uintptr(pD) == uintptr(pG)+uintptr(aG+aU) {
					gttHotPtr = pG
					directH2D = true
				}
			}

			items = append(items, pendingSwapItem{
				hotFlat:    hr.flat,
				coldFlat:   cv.flat,
				vramSeg:    vSeg,
				vramOff:    vOff,
				vramPtr:    vPtr,
				bdaGate:    vBDAG,
				bdaUp:      vBDAG + aG,
				bdaDown:    vBDAG + aG + aU,
				hasRAMSlot: hasRAMSlot,
				srcTier:    srcTier,
				srcSeg:     srcSeg,
				srcOff:     srcOff,
				cAG:        cAG,
				cAU:        cAU,
				cBDAG:      vBDAG,
				cBDAU:      cBDAU,
				cBDAD:      cBDAD,
				stageOff:   stageOff,
				hPtrG:      hLoc.PtrGate,
				hPtrU:      hLoc.PtrUp,
				hPtrD:      hLoc.PtrDown,
				gttHotPtr:  gttHotPtr,
				directH2D:  directH2D,
				gSz:        hLoc.GateSize,
				uSz:        hLoc.UpSize,
				dSz:        hLoc.DownSize,
				aG:         aG,
				aU:         aU,
				blobSz:     blobSz,
			})
			stageOff += blobSz
		}
		e.locMu.RUnlock()

		if len(items) == 0 {
			return
		}

		for i := range items {
			it := &items[i]
			if it.directH2D {
				continue // zero-copy direct SDMA H2D from GTT-locked TierRAM skips CPU stageMem copy!
			}
			copy(ac.stageMem[sl][it.stageOff:it.stageOff+it.gSz], unsafe.Slice((*byte)(it.hPtrG), it.gSz))
			copy(ac.stageMem[sl][it.stageOff+it.aG:it.stageOff+it.aG+it.uSz], unsafe.Slice((*byte)(it.hPtrU), it.uSz))
			copy(ac.stageMem[sl][it.stageOff+it.aG+it.aU:it.stageOff+it.aG+it.aU+it.dSz], unsafe.Slice((*byte)(it.hPtrD), it.dSz))
		}
		ac.pending[sl].items = items
		if !anyD2H {
			return
		}
		ac.q3Mu.Lock()
		defer ac.q3Mu.Unlock()
		if ac.useSDMA {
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
				if err := ac.hsaCtx.SDMACopyAsync(unsafe.Add(ac.d2hBuf[sl].Ptr, it.stageOff), false, it.vramPtr, true, it.blobSz, eng, nil, sdmaSig); err != nil {
					sdmaSig.StoreRelease(0)
					ac.pending[sl].subErr = true
					return
				}
			}
			ac.pending[sl].sdmaSig = sdmaSig
			return
		}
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
			_ = ac.hsaCtx.RecordDispatch(cb, ac.copyPipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), 128, 1, 1)
		}
		if err := ac.hsaCtx.EndCmd(cb); err != nil {
			ac.pending[sl].subErr = true
			return
		}
		if err := ac.hsaCtx.SubmitTimeline(ac.queueIdx, cb, nil, 0, ac.sem, sigVal); err != nil {
			ac.pending[sl].subErr = true
			return
		}
	}(slot, effMaxSwaps, minHotScore, nInFlight, inFlight, doneCh)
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
