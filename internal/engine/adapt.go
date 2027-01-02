package engine

import (
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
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
	gttHotPtr  unsafe.Pointer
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
	adaptStageD2H  = 1
	adaptStageH2D  = 2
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
	stage   int
	sigVal  uint64
	sdmaSig *hsa.Signal
	items   []pendingSwapItem
	waitWin int
	doneCh  chan struct{}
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
	scores      []float32
	windows     int
	swaps       int64
	winHits     int64
	winMisses   int64
	lastHitRate float64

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
	q3Mu     sync.Mutex

	pending     [2]pendingAdaptBatch
	d2hCopyDone [2]chan struct{}
	schedDone   chan struct{}
	scoresSnap  []float32
	slotCur     int

	hotBuf      []adaptCand
	blobKeys    [8]uint64
	coldBuckets [8][]adaptCand
	coldHotIdx  [8]int
	coldHotCand [8]adaptCand
	coldCursor  [8]int
}

const adaptStageBytes = 112 * 1024 * 1024

func normalizeAdaptConfig(cfg AdaptConfig) AdaptConfig {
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
	return cfg
}

func (ac *AdaptiveCache) initTransferResources(hsaCtx *hsa.Context) error {
	var err error
	if ac.useSDMA {
		for i := range 2 {
			if ac.d2hSig[i], err = hsaCtx.CreateSignal(0); err != nil {
				return err
			}
			if ac.h2dSig[i], err = hsaCtx.CreateSignal(0); err != nil {
				return err
			}
		}
		return nil
	}
	ac.pool = hsaCtx.NewCmdPool()
	if ac.copyPipe, err = hsaCtx.LoadSpec(isa.CopyVec4Spec(256)); err != nil {
		return err
	}
	ac.sem = hsaCtx.NewTimeline()
	for i := range 2 {
		if ac.cbs[i], err = ac.pool.Alloc(); err != nil {
			return err
		}
	}
	return nil
}

func (ac *AdaptiveCache) initStageBuffers(hsaCtx *hsa.Context) error {
	for i := range 2 {
		b, err := hsaCtx.AllocHostFine(adaptStageBytes)
		if err != nil {
			return err
		}
		ac.stageBuf[i] = b
		ac.stageMem[i] = unsafe.Slice((*byte)(b.Ptr), adaptStageBytes)

		db, err := hsaCtx.AllocHostFine(adaptStageBytes)
		if err != nil {
			return err
		}
		ac.d2hBuf[i] = db
		ac.d2hMem[i] = unsafe.Slice((*byte)(db.Ptr), adaptStageBytes)
	}
	return nil
}

func NewAdaptiveCache(hsaCtx *hsa.Context, totalExperts int, cfg AdaptConfig) (*AdaptiveCache, error) {
	cfg = normalizeAdaptConfig(cfg)
	ac := &AdaptiveCache{
		cfg:        cfg,
		scores:     make([]float32, totalExperts),
		scoresSnap: make([]float32, totalExperts),
		hsaCtx:     hsaCtx,
	}
	if hsaCtx.Info.MaxQueues > 3 {
		ac.queueIdx = 3
	} else if hsaCtx.Info.MaxQueues > 1 {
		ac.queueIdx = 1
	}
	if !cfg.Enabled {
		return ac, nil
	}
	if mask := hsaCtx.Info.SDMAEngineMask; mask != 0 {
		ac.sdmaEng0 = mask & -mask
		rem := mask &^ ac.sdmaEng0
		ac.sdmaEng1 = rem & -rem
		ac.useSDMA = true
	}
	if err := ac.initTransferResources(hsaCtx); err != nil {
		ac.Close()
		return nil, err
	}
	if err := ac.initStageBuffers(hsaCtx); err != nil {
		ac.Close()
		return nil, err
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
	for i := range 2 {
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
	for i := range 2 {
		ac.waitD2HCopyLocked(i)
	}
	for i := range 2 {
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
	for i := range 2 {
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
	if b.subErr {
		return true
	}
	if b.sdmaSig != nil {
		if b.sdmaSig.LoadAcquire() != 0 {
			return false
		}
		b.sdmaSig = nil
		return true
	}
	if b.sigVal != 0 {
		if err := ac.hsaCtx.WaitTimeline(ac.sem, b.sigVal, 0); err != nil {
			return false
		}
		b.sigVal = 0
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
	for i := range total {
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
