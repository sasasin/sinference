package iouring

import (
	"fmt"
	"hash/fnv"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"
)

const (
	// PLESlabBytes is the independent off-heap anonymous mmap slab granularity (128 MiB = 64 x 2 MiB).
	// Intentionally allocated WITHOUT MADV_HUGEPAGE to avoid Linux THP compaction stalls on desktop systems.
	PLESlabBytes = 128 << 20

	// pleMaxPoolSlabs caps slabs per pool (64 slabs = 8 GiB per pool, 16 GiB combined) so loc uint32 fits cleanly:
	//   bits  0..17 (18b): slotIdx (max 262,143 > 186,413 slots/slab for IQ4_NL)
	//   bits 18..24 ( 7b): slabID  (0..63)
	//   bits 25..31 ( 7b): gen     (1..127; 0 = empty/invalid)
	pleMaxPoolSlabs = 64

	madvDontNeed = 4

	// 2 MiB pointer-free Bloom filter Doorkeeper for 3-gram scan resistance (16,777,216 bits).
	// Prevents one-off 3-grams from evicting hot entries or triggering 64 MiB compaction storms once full.
	pleDK3Bits           = 1 << 24
	pleDK3Mask           = pleDK3Bits - 1
	pleDK3ResetThreshold = 3_000_000

	// Yield write lock every 256 sets during async Prefill cache fill so next-chunk RLock / Decode never stalls.
	pleAsyncInsertChunk = 256
)

// pleBucket4 is an exact 64-byte (1 CPU cache line) 4-way set-associative index bucket stored in off-heap mmap.
// On cache miss, a single 64-byte cache line probe confirms the miss without touching any 128 MiB data slab.
type pleBucket4 struct {
	keys [4]uint64     // 32 B: full 64-bit n-gram mixed key (mixed2 or mixed3)
	locs [4]uint32     // 16 B: packed (gen<<25) | (slabID<<18) | slotIdx; 0 = empty
	meta atomic.Uint32 //  4 B: 4 x 8-bit saturating ref counters (0..3), updated atomically under RLock
	_    [12]byte      // 12 B: pad to exact 64 B
}

func init() {
	if unsafe.Sizeof(pleBucket4{}) != 64 {
		panic(fmt.Sprintf("pleBucket4 size=%d, want 64", unsafe.Sizeof(pleBucket4{})))
	}
}

func packPLELoc(gen, slabID uint8, slotIdx uint32) uint32 {
	return (uint32(gen) << 25) | (uint32(slabID) << 18) | (slotIdx & 0x3FFFF)
}

func unpackPLELoc(loc uint32) (gen, slabID uint8, slotIdx uint32) {
	return uint8(loc >> 25), uint8((loc >> 18) & 0x7F), loc & 0x3FFFF
}

func pleBucketHash(key uint64, mask uint64) uint64 {
	h := (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9
	return (h ^ (h >> 27)) & mask
}

type pleSlab struct {
	id          uint8
	gen         uint8
	data        []byte   // 128 MiB off-heap anonymous mmap
	slotKeysRaw []byte   // off-heap anonymous mmap backing slotKeys
	slotKeys    []uint64 // [slotsPerSlab] keys stored in this slab (for O(1)-alloc compaction & persistence)
	used        int
}

func allocPLESlab(id, gen uint8, slotsPerSlab int) (*pleSlab, error) {
	data, err := syscall.Mmap(-1, 0, PLESlabBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, fmt.Errorf("mmap PLE slab (%d MiB): %w", PLESlabBytes>>20, err)
	}
	keyBytes := ((slotsPerSlab * 8) + 4095) &^ 4095
	kRaw, err := syscall.Mmap(-1, 0, keyBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		_ = syscall.Munmap(data)
		return nil, fmt.Errorf("mmap PLE slab keys: %w", err)
	}
	return &pleSlab{
		id:          id,
		gen:         gen,
		data:        data,
		slotKeysRaw: kRaw,
		slotKeys:    unsafe.Slice((*uint64)(unsafe.Pointer(&kRaw[0])), slotsPerSlab),
	}, nil
}

func (s *pleSlab) free() {
	if s == nil {
		return
	}
	if s.data != nil {
		_ = syscall.Munmap(s.data)
		s.data = nil
	}
	if s.slotKeysRaw != nil {
		_ = syscall.Munmap(s.slotKeysRaw)
		s.slotKeysRaw = nil
		s.slotKeys = nil
	}
	s.used = 0
}

type pleSlabPool struct {
	setBytes     int
	slotsPerSlab int
	maxSlabs     int
	limitSlabs   int // current dynamic slab cap (0..maxSlabs)

	// Compact off-heap 4-way index
	idxRaw  []byte
	buckets []pleBucket4
	idxMask uint64

	// Independent 128 MiB off-heap data slabs
	slabs    [pleMaxPoolSlabs]*pleSlab
	gens     [pleMaxPoolSlabs]uint8 // monotonically incremented 1..127 on each slab allocation/reset
	order    []uint8                // allocated slab IDs from oldest (order[0]) to active write tail (order[len-1])
	idxCold  bool                   // true when idxRaw has been MADV_DONTNEED'd while 0 slabs allocated
	everFull bool                   // true once the pool has filled its initial slab (activates 3-gram Doorkeeper)

	// Live telemetry & demand-driven / self-saturation tracking (guarded by parent cache mu or atomic)
	lookups           atomic.Int64
	hits              atomic.Int64
	inserts           int64
	evictions         int64
	evictionsAtGrow   int64
	lookupsAtGrow     int64
	hitsAtGrow        int64
	prevWindowHitRate float64
	hasPrevWindow     bool
	flatGrowStreak    int
	saturated         bool
	saturatedHitRate  float64
}

func newPLESlabPool(setBytes, maxSlabs, initLimitSlabs int) (*pleSlabPool, error) {
	if maxSlabs > pleMaxPoolSlabs {
		maxSlabs = pleMaxPoolSlabs
	}
	if maxSlabs <= 0 || setBytes <= 0 {
		return &pleSlabPool{setBytes: setBytes}, nil
	}
	if initLimitSlabs > maxSlabs {
		initLimitSlabs = maxSlabs
	}
	if initLimitSlabs < 0 {
		initLimitSlabs = 0
	}
	slotsPerSlab := PLESlabBytes / setBytes
	if slotsPerSlab > 0x3FFFF {
		slotsPerSlab = 0x3FFFF
	}

	// Size 4-way index to cover maxSlabs * slotsPerSlab entries cleanly without resizing/rehashing.
	targetEntries := maxSlabs * slotsPerSlab
	nBuckets := 1024
	for nBuckets*4 < targetEntries {
		nBuckets <<= 1
	}
	// Cap bucket overhead if slightly overshooting power-of-2? Keeping >= targetEntries guarantees <0.1% conflict loss.
	idxBytes := ((nBuckets * 64) + 4095) &^ 4095
	raw, err := syscall.Mmap(-1, 0, idxBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, fmt.Errorf("mmap PLE 4-way index (%d MiB): %w", idxBytes>>20, err)
	}
	p := &pleSlabPool{
		setBytes:     setBytes,
		slotsPerSlab: slotsPerSlab,
		maxSlabs:     maxSlabs,
		limitSlabs:   initLimitSlabs,
		idxRaw:       raw,
		buckets:      unsafe.Slice((*pleBucket4)(unsafe.Pointer(&raw[0])), nBuckets),
		idxMask:      uint64(nBuckets - 1),
		order:        make([]uint8, 0, maxSlabs),
	}
	return p, nil
}

func (p *pleSlabPool) close() {
	if p == nil {
		return
	}
	for i := range p.slabs {
		if p.slabs[i] != nil {
			p.slabs[i].free()
			p.slabs[i] = nil
		}
	}
	p.order = nil
	if p.idxRaw != nil {
		_ = syscall.Munmap(p.idxRaw)
		p.idxRaw = nil
		p.buckets = nil
	}
}

func (p *pleSlabPool) nextGenLocked(slabID uint8) uint8 {
	g := p.gens[slabID] + 1
	if g == 0 || g > 127 {
		// Wrap-around (extremely rare: after 127 full recycles of the same slabID):
		// scrub stale references to this slabID across buckets to guarantee zero false positives.
		for bi := range p.buckets {
			b := &p.buckets[bi]
			for i := 0; i < 4; i++ {
				if loc := b.locs[i]; loc != 0 {
					_, sid, _ := unpackPLELoc(loc)
					if sid == slabID {
						b.locs[i] = 0
					}
				}
			}
		}
		g = 1
	}
	p.gens[slabID] = g
	return g
}

func (p *pleSlabPool) isLocValidLocked(loc uint32) (*pleSlab, uint32, bool) {
	if loc == 0 {
		return nil, 0, false
	}
	gen, sid, slot := unpackPLELoc(loc)
	if int(sid) >= pleMaxPoolSlabs {
		return nil, 0, false
	}
	s := p.slabs[sid]
	if s == nil || s.gen != gen || int(slot) >= s.used {
		return nil, 0, false
	}
	return s, slot, true
}

// lookupSliceRLocked probes the 4-way cache line under parent RLock and returns a zero-copy slice into the
// backing slab (valid only while parent RLock is held!). Already-hot entries perform ZERO writes (MESI Shared).
func (p *pleSlabPool) lookupSliceRLocked(key uint64) ([]byte, bool) {
	if len(p.buckets) == 0 || len(p.order) == 0 {
		p.lookups.Add(1)
		return nil, false
	}
	p.lookups.Add(1)
	b := &p.buckets[pleBucketHash(key, p.idxMask)]
	for i := 0; i < 4; i++ {
		loc := b.locs[i]
		if loc == 0 || b.keys[i] != key {
			continue
		}
		gen, sid, slot := unpackPLELoc(loc)
		if int(sid) >= pleMaxPoolSlabs {
			continue
		}
		s := p.slabs[sid]
		if s == nil || s.gen != gen || int(slot) >= s.used {
			continue
		}
		off := int(slot) * p.setBytes
		// Saturating 2-bit ref count (0..3) updated atomically; already-hot keys (>=3) perform ZERO writes (MESI Shared).
		shift := uint32(i * 8)
		old := b.meta.Load()
		if ref := (old >> shift) & 0xFF; ref < 3 {
			b.meta.CompareAndSwap(old, old+(1<<shift))
		}
		p.hits.Add(1)
		return s.data[off : off+p.setBytes], true
	}
	return nil, false
}

// lookupRLocked probes the 4-way cache line under parent RLock (safe for concurrent readers & -race clean).
func (p *pleSlabPool) lookupRLocked(key uint64, dst []byte) bool {
	src, ok := p.lookupSliceRLocked(key)
	if !ok {
		return false
	}
	copy(dst[:p.setBytes], src)
	return true
}

// probeOnlyRLocked checks whether key is resident without copying data or touching counters (used for adaptive checks).
func (p *pleSlabPool) probeOnlyRLocked(key uint64) bool {
	if len(p.buckets) == 0 || len(p.order) == 0 {
		return false
	}
	b := &p.buckets[pleBucketHash(key, p.idxMask)]
	for i := 0; i < 4; i++ {
		loc := b.locs[i]
		if loc == 0 || b.keys[i] != key {
			continue
		}
		gen, sid, slot := unpackPLELoc(loc)
		if int(sid) >= pleMaxPoolSlabs {
			continue
		}
		s := p.slabs[sid]
		if s != nil && s.gen == gen && int(slot) < s.used {
			return true
		}
	}
	return false
}

func (p *pleSlabPool) ensureActiveSlabLocked() (*pleSlab, error) {
	if p.limitSlabs <= 0 || len(p.buckets) == 0 {
		return nil, nil
	}
	if p.idxCold {
		p.idxCold = false
	}
	if len(p.order) > 0 {
		cur := p.slabs[p.order[len(p.order)-1]]
		if cur != nil && cur.used < p.slotsPerSlab {
			return cur, nil
		}
	}
	// Allocate a new 128 MiB slab if below current dynamic limitSlabs.
	if len(p.order) < p.limitSlabs {
		for id := uint8(0); id < pleMaxPoolSlabs; id++ {
			if p.slabs[id] == nil {
				gen := p.nextGenLocked(id)
				s, err := allocPLESlab(id, gen, p.slotsPerSlab)
				if err != nil {
					return nil, err
				}
				p.slabs[id] = s
				p.order = append(p.order, id)
				return s, nil
			}
		}
	}
	// All limitSlabs are full: recycle oldest slab in-place with Second-Chance compaction (zero extra alloc!).
	p.everFull = true
	oldID := p.order[0]
	old := p.slabs[oldID]
	oldGen := old.gen
	newGen := p.nextGenLocked(oldID)
	if len(p.order) > 1 {
		copy(p.order, p.order[1:])
		p.order[len(p.order)-1] = oldID
	}

	maxKeep := p.slotsPerSlab / 2
	keep := 0
	sb := p.setBytes
	for i := 0; i < old.used; i++ {
		k := old.slotKeys[i]
		b := &p.buckets[pleBucketHash(k, p.idxMask)]
		foundIdx := -1
		for j := 0; j < 4; j++ {
			if b.locs[j] == packPLELoc(oldGen, oldID, uint32(i)) && b.keys[j] == k {
				foundIdx = j
				break
			}
		}
		if foundIdx < 0 {
			continue
		}
		shift := uint32(foundIdx * 8)
		m := b.meta.Load()
		ref := (m >> shift) & 0xFF
		if ref > 0 && keep < maxKeep {
			// Second-Chance: compact surviving hot entry to front of the same slab and advance its generation.
			if keep != i {
				copy(old.data[keep*sb:(keep+1)*sb], old.data[i*sb:(i+1)*sb])
				old.slotKeys[keep] = k
			}
			b.locs[foundIdx] = packPLELoc(newGen, oldID, uint32(keep))
			// Reset ref counter to 0 so it must be hit again in the next cycle to survive again.
			b.meta.Store(m &^ (0xFF << shift))
			keep++
		} else {
			// Cold entry dropped (invalidated automatically when old.gen becomes newGen; also clear slot eagerly).
			b.locs[foundIdx] = 0
			b.meta.Store(m &^ (0xFF << shift))
			p.evictions++
		}
	}
	old.gen = newGen
	old.used = keep
	return old, nil
}

func (p *pleSlabPool) insertLocked(key uint64, raw []byte, initRef uint8) {
	if p.limitSlabs <= 0 || len(p.buckets) == 0 || len(raw) < p.setBytes {
		return
	}
	b := &p.buckets[pleBucketHash(key, p.idxMask)]
	// Check if already validly present.
	victim := -1
	minRef := uint32(255)
	m := b.meta.Load()
	for i := 0; i < 4; i++ {
		loc := b.locs[i]
		if _, _, ok := p.isLocValidLocked(loc); !ok {
			if victim < 0 {
				victim = i
				minRef = 0
			}
			continue
		}
		if b.keys[i] == key {
			return // already resident
		}
		if victim < 0 || minRef > 0 {
			ref := (m >> uint32(i*8)) & 0xFF
			if victim < 0 || ref < minRef {
				minRef = ref
				victim = i
			}
		}
	}

	s, err := p.ensureActiveSlabLocked()
	if err != nil || s == nil {
		return
	}
	slot := uint32(s.used)
	off := int(slot) * p.setBytes
	copy(s.data[off:off+p.setBytes], raw[:p.setBytes])
	s.slotKeys[slot] = key
	s.used++

	// Re-resolve bucket victim in case ensureActiveSlabLocked rotated a slab that cleared a slot in this bucket.
	m = b.meta.Load()
	victim = -1
	minRef = 255
	for i := 0; i < 4; i++ {
		if _, _, ok := p.isLocValidLocked(b.locs[i]); !ok {
			victim = i
			break
		}
		ref := (m >> uint32(i*8)) & 0xFF
		if victim < 0 || ref < minRef {
			minRef = ref
			victim = i
		}
	}
	if victim < 0 {
		victim = 0
	}
	// If evicting a live bucket entry, age the remaining entries in the bucket.
	if _, _, live := p.isLocValidLocked(b.locs[victim]); live {
		p.evictions++
		for i := 0; i < 4; i++ {
			if i == victim {
				continue
			}
			sh := uint32(i * 8)
			if r := (m >> sh) & 0xFF; r > 0 {
				m -= 1 << sh
			}
		}
	}
	sh := uint32(victim * 8)
	m = (m &^ (0xFF << sh)) | (uint32(initRef) << sh)
	b.keys[victim] = key
	b.locs[victim] = packPLELoc(s.gen, s.id, slot)
	b.meta.Store(m)
	p.inserts++
}

// shrinkOneLocked unmaps the oldest 128 MiB slab in this pool in O(1) without copying or rehashing,
// returning (true, estimatedResidentBytesFreed).
func (p *pleSlabPool) shrinkOneLocked() (bool, uint64) {
	if len(p.order) == 0 {
		if p.limitSlabs > 0 {
			p.limitSlabs--
		}
		return false, 0
	}
	oldID := p.order[0]
	copy(p.order, p.order[1:])
	p.order = p.order[:len(p.order)-1]
	var estFreed uint64
	if s := p.slabs[oldID]; s != nil {
		// Anonymous mmap only faults pages up to s.used; report actual resident bytes released.
		estFreed = uint64(s.used) * uint64(p.setBytes+8)
		if estFreed > PLESlabBytes {
			estFreed = PLESlabBytes
		}
		s.free()
		p.slabs[oldID] = nil
	}
	_ = p.nextGenLocked(oldID)
	if p.limitSlabs > len(p.order) {
		p.limitSlabs = len(p.order)
	}
	// When 0 slabs remain, release index physical RSS back to OS via MADV_DONTNEED (zero-copy re-fault on future grow).
	if len(p.order) == 0 && len(p.idxRaw) > 0 {
		_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&p.idxRaw[0])), uintptr(len(p.idxRaw)), uintptr(madvDontNeed))
		p.idxCold = true
		p.everFull = false
	}
	// Allow future re-growth once pressure subsides.
	p.saturated = false
	p.flatGrowStreak = 0
	return true, estFreed
}

func (p *pleSlabPool) growOneLocked() bool {
	if p.limitSlabs >= p.maxSlabs || len(p.buckets) == 0 {
		return false
	}
	// Record window baseline for self-saturation (diminishing returns) detection.
	curLookups := p.lookups.Load()
	curHits := p.hits.Load()
	dL := curLookups - p.lookupsAtGrow
	if dL >= 32768 {
		winRate := float64(curHits-p.hitsAtGrow) / float64(dL)
		if p.hasPrevWindow {
			if winRate-p.prevWindowHitRate < 0.005 {
				p.flatGrowStreak++
			} else {
				p.flatGrowStreak = 0
			}
		}
		p.prevWindowHitRate = winRate
		p.hasPrevWindow = true
		if p.flatGrowStreak >= 2 {
			p.saturated = true
			p.saturatedHitRate = winRate
			return false
		}
	}
	p.limitSlabs++
	p.evictionsAtGrow = p.evictions
	p.lookupsAtGrow = curLookups
	p.hitsAtGrow = curHits
	return true
}

func (p *pleSlabPool) canGrowLocked() (bool, int64) {
	if p.limitSlabs >= p.maxSlabs || len(p.buckets) == 0 {
		return false, 0
	}
	curLookups := p.lookups.Load()
	curHits := p.hits.Load()
	if p.saturated {
		// Auto-unlock saturation if workload shifted and recent hit rate dropped >= 5pt.
		if dL := curLookups - p.lookupsAtGrow; dL >= 32768 {
			curRate := float64(curHits-p.hitsAtGrow) / float64(dL)
			if p.saturatedHitRate-curRate >= 0.05 {
				p.saturated = false
				p.flatGrowStreak = 0
			}
		}
		if p.saturated {
			return false, 0
		}
	}
	// If shrunk all the way to 0 slabs under earlier pressure, allow recovery to 1 slab once traffic arrives.
	if p.limitSlabs == 0 {
		if curLookups > p.lookupsAtGrow {
			return true, curLookups - p.lookupsAtGrow
		}
		return false, 0
	}
	// Demand-driven: require allocated slabs to reach limitSlabs AND meaningful eviction pressure since last grow!
	if len(p.order) < p.limitSlabs {
		return false, 0
	}
	evDelta := p.evictions - p.evictionsAtGrow
	minEv := int64(p.slotsPerSlab / 10)
	if minEv < 4096 {
		minEv = 4096
	}
	if evDelta >= minEv {
		return true, evDelta
	}
	return false, 0
}

func (p *pleSlabPool) mappedBytesLocked() uint64 {
	b := uint64(len(p.order)) * PLESlabBytes
	if len(p.order) > 0 && !p.idxCold {
		b += uint64(len(p.idxRaw))
	}
	return b
}

// PLECacheStats reports live PLE hot cache telemetry for GET /v1/elastic and diagnostics.
type PLECacheStats struct {
	Enabled         bool    `json:"enabled"`
	MappedBytes     uint64  `json:"mapped_bytes"`
	DataBytes       uint64  `json:"data_bytes"`
	IndexBytes      uint64  `json:"index_bytes"`
	Slabs           int     `json:"slabs"`
	LimitSlabs      int     `json:"limit_slabs"`
	MaxSlabs        int     `json:"max_slabs"`
	Slabs2g         int     `json:"slabs_2g"`
	Slabs3g         int     `json:"slabs_3g"`
	CanGrow         bool    `json:"can_grow"`
	Saturated       bool    `json:"saturated"`
	Lookups         int64   `json:"lookups"`
	Hits            int64   `json:"hits"`
	HitRate         float64 `json:"hit_rate"`
	HitRate2g       float64 `json:"hit_rate_2g"`
	HitRate3g       float64 `json:"hit_rate_3g"`
	Inserts            int64   `json:"inserts"`
	Evictions          int64   `json:"evictions"`
	DoorkeeperFiltered int64   `json:"doorkeeper_filtered"`
	PreloadDone        bool    `json:"preload_done"`
	PreloadedSets      int64   `json:"preloaded_sets"`
}

// PLECacheConfig configures the 128 MiB slab PLE hot cache.
type PLECacheConfig struct {
	RowBytes uint64 // 90 (IQ4_NL), 170 (Q8_0), 320 (BF16)
	// MaxMiB controls the total data slab ceiling:
	//   < 0: automatic sweet-spot default (4096 MiB for IQ4_NL/Q8_0, 6144 MiB for BF16)
	//   == 0: disabled
	//   > 0: explicit upper cap in MiB (rounded to 128 MiB slabs)
	MaxMiB int
}

// DefaultPLECacheMaxMiB returns the empirically validated sweet-spot auto cap for a PLE row stride.
// Completely independent of kv-quant and max-ctx.
func DefaultPLECacheMaxMiB(rowBytes uint64) int {
	if rowBytes >= 300 {
		// BF16 (320 B/row, 2560 B/set): sweet spot at 4-6 GiB
		return 6144
	}
	// IQ4_NL (90 B/row, 720 B/set) and Q8_0 (170 B/row, 1360 B/set): saturates cleanly by 4 GiB
	return 4096
}

// PLESlabCache manages separate 2-gram (head 0..7) and 3-gram (head 8..15) 8-row-set caches backed by
// independent 128 MiB off-heap anonymous mmap slabs and 64-byte 4-way set-associative off-heap indexes.
type PLESlabCache struct {
	mu       sync.RWMutex
	rowBytes int
	setBytes int
	pool2    *pleSlabPool
	pool3    *pleSlabPool

	// 2 MiB pointer-free Bloom Doorkeeper for 3-gram scan resistance (guarded by mu).
	dk3         []uint64
	dk3Seen     uint64
	dk3Filtered int64

	preloadDone   atomic.Bool
	preloadedSets atomic.Int64
	lastSaveIns   atomic.Int64
	insSem        chan struct{} // bounds in-flight async Prefill insert goroutines to 1
	insWG         sync.WaitGroup
}

func NewPLESlabCache(cfg PLECacheConfig) (*PLESlabCache, error) {
	if cfg.RowBytes == 0 || cfg.RowBytes > 512 {
		return nil, nil
	}
	maxMiB := cfg.MaxMiB
	if maxMiB < 0 {
		maxMiB = DefaultPLECacheMaxMiB(cfg.RowBytes)
	}
	if maxMiB == 0 {
		return nil, nil
	}
	totalMaxSlabs := maxMiB / (PLESlabBytes >> 20)
	if totalMaxSlabs < 1 {
		totalMaxSlabs = 1
	}
	if totalMaxSlabs > pleMaxPoolSlabs*2 {
		totalMaxSlabs = pleMaxPoolSlabs * 2
	}

	// Empirically optimal 50:50 split (with 2-gram taking odd slab when totalMaxSlabs is odd).
	max2 := (totalMaxSlabs + 1) / 2
	if max2 > pleMaxPoolSlabs {
		max2 = pleMaxPoolSlabs
	}
	max3 := totalMaxSlabs - max2
	if max3 > pleMaxPoolSlabs {
		max3 = pleMaxPoolSlabs
	}

	// Start quietly with 1 slab per active pool (128 MiB each -> 256 MiB total, allocated lazily on first writes).
	init2 := 1
	if max2 == 0 {
		init2 = 0
	}
	init3 := 1
	if max3 == 0 {
		init3 = 0
	}

	setBytes := int(cfg.RowBytes) * 8
	p2, err := newPLESlabPool(setBytes, max2, init2)
	if err != nil {
		return nil, err
	}
	p3, err := newPLESlabPool(setBytes, max3, init3)
	if err != nil {
		p2.close()
		return nil, err
	}
	return &PLESlabCache{
		rowBytes: int(cfg.RowBytes),
		setBytes: setBytes,
		pool2:    p2,
		pool3:    p3,
		dk3:      make([]uint64, pleDK3Bits/64),
		insSem:   make(chan struct{}, 1),
	}, nil
}

// admit3gLocked enforces scan-resistant 3-gram admission via the 2 MiB Bloom Doorkeeper.
// While the initial 3-gram slab still has free capacity (not yet full), entries are admitted directly
// so cold-to-warm 2-pass workloads achieve immediate 2nd-pass hits. Once pool3 reaches full capacity,
// only 3-grams seen >= 2 times (either repeated within the current batch or previously recorded in dk3)
// are admitted, preventing one-off long-context 3-grams from causing cache pollution & compaction storms.
func (c *PLESlabCache) admit3gLocked(key uint64, batchFreq uint32) bool {
	p3 := c.pool3
	if p3 == nil || p3.limitSlabs <= 0 || len(p3.buckets) == 0 {
		return false
	}
	// Mark whether pool3 has filled its active slab at least once.
	if !p3.everFull && len(p3.order) >= p3.limitSlabs && len(p3.order) > 0 {
		if cur := p3.slabs[p3.order[len(p3.order)-1]]; cur != nil && cur.used >= p3.slotsPerSlab {
			p3.everFull = true
		}
	}
	seenBefore := false
	if len(c.dk3) > 0 {
		h1 := (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9
		h1 ^= h1 >> 27
		h2 := (key ^ (key >> 27)) * 0x94d049bb133111eb
		h2 ^= h2 >> 31
		b1 := h1 & pleDK3Mask
		b2 := h2 & pleDK3Mask
		w1, m1 := b1>>6, uint64(1)<<(b1&63)
		w2, m2 := b2>>6, uint64(1)<<(b2&63)
		seenBefore = (c.dk3[w1]&m1) != 0 && (c.dk3[w2]&m2) != 0
		if !seenBefore {
			c.dk3[w1] |= m1
			c.dk3[w2] |= m2
			c.dk3Seen++
			if c.dk3Seen >= pleDK3ResetThreshold {
				clear(c.dk3)
				c.dk3Seen = 0
			}
		}
	}
	if !p3.everFull {
		return true
	}
	if batchFreq >= 2 || seenBefore {
		return true
	}
	c.dk3Filtered++
	return false
}

// EstimateHitRate samples up to 512 positions across (keys2, keys3) using zero-copy, zero-write
// probeOnlyRLocked checks (~0.02 ms) and returns the combined 2-gram + 3-gram hit ratio in [0.0, 1.0].
func (c *PLESlabCache) EstimateHitRate(keys2, keys3 []uint64) float64 {
	if c == nil || len(keys2) == 0 || len(keys3) != len(keys2) {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	has2 := c.pool2 != nil && len(c.pool2.order) > 0
	has3 := c.pool3 != nil && len(c.pool3.order) > 0
	if !has2 && !has3 {
		return 0
	}
	n := len(keys2)
	step := n / 512
	if step < 1 {
		step = 1
	}
	probes := 0
	hits := 0
	for i := 0; i < n; i += step {
		probes += 2
		if has2 && c.pool2.probeOnlyRLocked(keys2[i]) {
			hits++
		}
		if has3 && c.pool3.probeOnlyRLocked(keys3[i]) {
			hits++
		}
	}
	if probes == 0 {
		return 0
	}
	return float64(hits) / float64(probes)
}

// CanGrow reports whether either pool currently has demand-driven eviction pressure and headroom below maxSlabs.
func (c *PLESlabCache) CanGrow() bool {
	if c == nil {
		return false
	}
	c.mu.RLock()
	can2, _ := c.pool2.canGrowLocked()
	can3, _ := c.pool3.canGrowLocked()
	c.mu.RUnlock()
	return can2 || can3
}

// GrowDemandSlabs raises slab limits by up to maxSlabs total (at most 1 per pool per call) for pools
// currently experiencing demand-driven eviction pressure, returning (grown2g, grown3g).
func (c *PLESlabCache) GrowDemandSlabs(maxSlabs int) (grown2g, grown3g int) {
	if c == nil || maxSlabs <= 0 {
		return 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	can2, d2 := c.pool2.canGrowLocked()
	can3, d3 := c.pool3.canGrowLocked()
	if !can2 && !can3 {
		return 0, 0
	}
	try2 := func() {
		if can2 && grown2g+grown3g < maxSlabs && c.pool2.growOneLocked() {
			grown2g++
		}
	}
	try3 := func() {
		if can3 && grown2g+grown3g < maxSlabs && c.pool3.growOneLocked() {
			grown3g++
		}
	}
	if d2 >= d3 {
		try2()
		try3()
	} else {
		try3()
		try2()
	}
	return grown2g, grown3g
}

// WaitPendingInserts waits for any asynchronous Prefill cache-fill goroutines to complete.
func (c *PLESlabCache) WaitPendingInserts() {
	if c == nil {
		return
	}
	c.insWG.Wait()
}

func (c *PLESlabCache) enqueueAsyncInsert(uniq2, uniq3 []uint64, freq3 []uint32, miss2List, miss3List []int, uniqRaw []byte, nU2, sb int, onDone func()) {
	if c == nil || (len(miss2List) == 0 && len(miss3List) == 0) {
		if onDone != nil {
			onDone()
		}
		return
	}
	// Strictly cap in-flight async Prefill inserts to 1 so memory & lock contention stay bounded.
	select {
	case c.insSem <- struct{}{}:
	default:
		if onDone != nil {
			onDone()
		}
		return
	}
	c.insWG.Add(1)
	go func() {
		defer func() {
			<-c.insSem
			if onDone != nil {
				onDone()
			}
			c.insWG.Done()
		}()
		// Release exclusive lock every pleAsyncInsertChunk (256) sets so concurrent next-chunk RLock
		// or Decode lookups never wait behind a monolithic 30,000-set fill / compaction!
		if c.pool2 != nil {
			for base := 0; base < len(miss2List); base += pleAsyncInsertChunk {
				end := base + pleAsyncInsertChunk
				if end > len(miss2List) {
					end = len(miss2List)
				}
				c.mu.Lock()
				if c.pool2 != nil {
					for _, u := range miss2List[base:end] {
						c.pool2.insertLocked(uniq2[u], uniqRaw[u*sb:(u+1)*sb], 0)
					}
				}
				c.mu.Unlock()
				if end < len(miss2List) {
					runtime.Gosched()
				}
			}
		}
		if c.pool3 != nil {
			for base := 0; base < len(miss3List); base += pleAsyncInsertChunk {
				end := base + pleAsyncInsertChunk
				if end > len(miss3List) {
					end = len(miss3List)
				}
				c.mu.Lock()
				if c.pool3 != nil {
					for _, u := range miss3List[base:end] {
						var f uint32 = 1
						if u < len(freq3) {
							f = freq3[u]
						}
						if !c.admit3gLocked(uniq3[u], f) {
							continue
						}
						si := nU2 + u
						c.pool3.insertLocked(uniq3[u], uniqRaw[si*sb:(si+1)*sb], 0)
					}
				}
				c.mu.Unlock()
				if end < len(miss3List) {
					runtime.Gosched()
				}
			}
		}
	}()
}

func (c *PLESlabCache) Close() {
	if c == nil {
		return
	}
	c.WaitPendingInserts()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pool2 != nil {
		c.pool2.close()
		c.pool2 = nil
	}
	if c.pool3 != nil {
		c.pool3.close()
		c.pool3 = nil
	}
	c.dk3 = nil
}

func (c *PLESlabCache) Stats() PLECacheStats {
	if c == nil {
		return PLECacheStats{}
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.pool2 == nil && c.pool3 == nil {
		return PLECacheStats{}
	}
	var st PLECacheStats
	st.Enabled = true
	var l2, h2, l3, h3 int64
	if c.pool2 != nil {
		st.Slabs2g = len(c.pool2.order)
		st.LimitSlabs += c.pool2.limitSlabs
		st.MaxSlabs += c.pool2.maxSlabs
		st.DataBytes += uint64(len(c.pool2.order)) * PLESlabBytes
		if len(c.pool2.order) > 0 && !c.pool2.idxCold {
			st.IndexBytes += uint64(len(c.pool2.idxRaw))
		}
		l2 = c.pool2.lookups.Load()
		h2 = c.pool2.hits.Load()
		st.Inserts += c.pool2.inserts
		st.Evictions += c.pool2.evictions
	}
	if c.pool3 != nil {
		st.Slabs3g = len(c.pool3.order)
		st.LimitSlabs += c.pool3.limitSlabs
		st.MaxSlabs += c.pool3.maxSlabs
		st.DataBytes += uint64(len(c.pool3.order)) * PLESlabBytes
		if len(c.pool3.order) > 0 && !c.pool3.idxCold {
			st.IndexBytes += uint64(len(c.pool3.idxRaw))
		}
		l3 = c.pool3.lookups.Load()
		h3 = c.pool3.hits.Load()
		st.Inserts += c.pool3.inserts
		st.Evictions += c.pool3.evictions
	}
	st.Slabs = st.Slabs2g + st.Slabs3g
	st.MappedBytes = st.DataBytes + st.IndexBytes
	st.Lookups = l2 + l3
	st.Hits = h2 + h3
	if st.Lookups > 0 {
		st.HitRate = float64(st.Hits) / float64(st.Lookups)
	}
	if l2 > 0 {
		st.HitRate2g = float64(h2) / float64(l2)
	}
	if l3 > 0 {
		st.HitRate3g = float64(h3) / float64(l3)
	}
	can2, _ := c.pool2.canGrowLocked()
	can3, _ := c.pool3.canGrowLocked()
	st.CanGrow = can2 || can3
	st.Saturated = (c.pool2 == nil || c.pool2.saturated || c.pool2.limitSlabs >= c.pool2.maxSlabs) &&
		(c.pool3 == nil || c.pool3.saturated || c.pool3.limitSlabs >= c.pool3.maxSlabs)
	st.DoorkeeperFiltered = c.dk3Filtered
	st.PreloadDone = c.preloadDone.Load()
	st.PreloadedSets = c.preloadedSets.Load()
	return st
}

// ShrinkSlabs releases up to count 128 MiB slabs via instant munmap (3-gram slabs first, preserving 2-gram),
// returning (slabsShrunk, estimatedResidentBytesFreed).
func (c *PLESlabCache) ShrinkSlabs(count int) (shrunk int, freedBytes uint64) {
	if c == nil || count <= 0 {
		return 0, 0
	}
	c.WaitPendingInserts()
	c.mu.Lock()
	defer c.mu.Unlock()
	for shrunk < count {
		if c.pool3 != nil && len(c.pool3.order) > 0 {
			if ok, fb := c.pool3.shrinkOneLocked(); ok {
				shrunk++
				freedBytes += fb
				continue
			}
		}
		if c.pool2 != nil && len(c.pool2.order) > 0 {
			if ok, fb := c.pool2.shrinkOneLocked(); ok {
				shrunk++
				freedBytes += fb
				continue
			}
		}
		break
	}
	return shrunk, freedBytes
}

// ShrinkTargetBytes releases 128 MiB slabs (3-gram first) until at least targetBytes of estimated resident RSS
// have been reclaimed or no slabs remain.
func (c *PLESlabCache) ShrinkTargetBytes(targetBytes uint64) (shrunk int, freedBytes uint64) {
	if c == nil || targetBytes == 0 {
		return 0, 0
	}
	c.WaitPendingInserts()
	c.mu.Lock()
	defer c.mu.Unlock()
	for freedBytes < targetBytes {
		if c.pool3 != nil && len(c.pool3.order) > 0 {
			if ok, fb := c.pool3.shrinkOneLocked(); ok {
				shrunk++
				freedBytes += fb
				continue
			}
		}
		if c.pool2 != nil && len(c.pool2.order) > 0 {
			if ok, fb := c.pool2.shrinkOneLocked(); ok {
				shrunk++
				freedBytes += fb
				continue
			}
		}
		break
	}
	return shrunk, freedBytes
}

// GrowOneSlab raises the slab limit by 1 (128 MiB) for whichever pool currently has stronger eviction demand
// (2-gram preferred on tie). Returns (1, true) if grown.
func (c *PLESlabCache) GrowOneSlab() (grown int, poolKind string) {
	if c == nil {
		return 0, ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	can2, d2 := c.pool2.canGrowLocked()
	can3, d3 := c.pool3.canGrowLocked()
	if !can2 && !can3 {
		return 0, ""
	}
	if can2 && (!can3 || d2 >= d3) {
		if c.pool2.growOneLocked() {
			return 1, "2g"
		}
	}
	if can3 {
		if c.pool3.growOneLocked() {
			return 1, "3g"
		}
	}
	return 0, ""
}

// ComputePLEConfigHash computes a stable 64-bit FNV-1a fingerprint of PLE hash parameters for persistent cache safety.
func ComputePLEConfigHash(eos int32, mults, headSizes, headOffsets []uint64) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	put := func(v uint64) {
		buf[0] = byte(v)
		buf[1] = byte(v >> 8)
		buf[2] = byte(v >> 16)
		buf[3] = byte(v >> 24)
		buf[4] = byte(v >> 32)
		buf[5] = byte(v >> 40)
		buf[6] = byte(v >> 48)
		buf[7] = byte(v >> 56)
		_, _ = h.Write(buf[:])
	}
	put(uint64(int64(eos)))
	put(uint64(len(mults)))
	for _, v := range mults {
		put(v)
	}
	put(uint64(len(headSizes)))
	for _, v := range headSizes {
		put(v)
	}
	put(uint64(len(headOffsets)))
	for _, v := range headOffsets {
		put(v)
	}
	return h.Sum64()
}

// --- Integrated PLEReader 8-row set read paths (Decode TryReadSetsDirect / ReadSets & Prefill ReadSetsCompactStaged) ---

const pleDirectMaxBatch = 16

// PLESetMisses holds deduplicated stack-resident descriptors for Decode batch PLE lookups (T <= 16).
// Value-type struct with zero heap allocations on 100% cache hit!
type PLESetMisses struct {
	Uniq2  [pleDirectMaxBatch]uint64
	Uniq3  [pleDirectMaxBatch]uint64
	Freq3  [pleDirectMaxBatch]uint32
	Map2   [pleDirectMaxBatch]int
	Map3   [pleDirectMaxBatch]int
	Miss2  [pleDirectMaxBatch]int
	Miss3  [pleDirectMaxBatch]int
	NU2    int
	NU3    int
	NMiss2 int
	NMiss3 int
	T      int
}

// TryReadSetsDirect probes the 128 MiB slab cache synchronously under RLock for a small Decode batch
// (1 <= T <= 16) with ZERO goroutines, ZERO channels, ZERO heap allocations, and ZERO intermediate copies!
// For every cached unique 2-gram / 3-gram 8-row set, onHit is invoked directly with the backing slab slice
// (valid for the duration of onHit) plus the deduplicated token->uniq mapping slice so the caller can
// dequantize once and fan out to duplicate tokens directly into GPU-visible memory.
// Returns (misses, true, nil) on 100% hit; otherwise misses contains only the uncached unique sets to be
// fetched asynchronously via ReadMissedSets.
func (p *PLEReader) TryReadSetsDirect(
	keys2, keys3 []uint64,
	onHit func(is3g bool, uniqIdx int, rawSet []byte, tokMap []int) error,
) (m PLESetMisses, allHit bool, err error) {
	T := len(keys2)
	if T == 0 {
		return m, true, nil
	}
	if T > pleDirectMaxBatch {
		return m, false, fmt.Errorf("TryReadSetsDirect: T=%d exceeds max %d", T, pleDirectMaxBatch)
	}
	m.T = T

	// Stack-resident deduplication (0 heap allocs).
	for t := 0; t < T; t++ {
		k := keys2[t]
		found := -1
		for i := 0; i < m.NU2; i++ {
			if m.Uniq2[i] == k {
				found = i
				break
			}
		}
		if found >= 0 {
			m.Map2[t] = found
		} else {
			u := m.NU2
			m.Uniq2[u] = k
			m.Map2[t] = u
			m.NU2++
		}
	}
	for t := 0; t < T; t++ {
		k := keys3[t]
		found := -1
		for i := 0; i < m.NU3; i++ {
			if m.Uniq3[i] == k {
				found = i
				break
			}
		}
		if found >= 0 {
			m.Map3[t] = found
			m.Freq3[found]++
		} else {
			u := m.NU3
			m.Uniq3[u] = k
			m.Freq3[u] = 1
			m.Map3[t] = u
			m.NU3++
		}
	}

	if p.slabCache == nil {
		for i := 0; i < m.NU2; i++ {
			m.Miss2[m.NMiss2] = i
			m.NMiss2++
		}
		for i := 0; i < m.NU3; i++ {
			m.Miss3[m.NMiss3] = i
			m.NMiss3++
		}
		return m, false, nil
	}

	map2Slice := m.Map2[:T]
	map3Slice := m.Map3[:T]

	p.slabCache.mu.RLock()
	for i := 0; i < m.NU2; i++ {
		if raw, ok := p.slabCache.pool2.lookupSliceRLocked(m.Uniq2[i]); ok {
			if err = onHit(false, i, raw, map2Slice); err != nil {
				p.slabCache.mu.RUnlock()
				return m, false, err
			}
		} else {
			m.Miss2[m.NMiss2] = i
			m.NMiss2++
		}
	}
	for i := 0; i < m.NU3; i++ {
		if raw, ok := p.slabCache.pool3.lookupSliceRLocked(m.Uniq3[i]); ok {
			if err = onHit(true, i, raw, map3Slice); err != nil {
				p.slabCache.mu.RUnlock()
				return m, false, err
			}
		} else {
			m.Miss3[m.NMiss3] = i
			m.NMiss3++
		}
	}
	p.slabCache.mu.RUnlock()

	return m, m.NMiss2 == 0 && m.NMiss3 == 0, nil
}

// ReadMissedSets fetches ONLY the cache-missed unique 8-row sets recorded in m via O_DIRECT io_uring
// into dst (layout: [m.NMiss2 x setBytes] followed by [m.NMiss3 x setBytes]) and populates the slab cache.
func (p *PLEReader) ReadMissedSets(m *PLESetMisses, headSizes, headOffsets []uint64, dst []byte) error {
	totalMissSets := m.NMiss2 + m.NMiss3
	if totalMissSets == 0 {
		return nil
	}
	rb := int(p.rowBytes)
	sb := rb * 8
	totalMissRows := totalMissSets * 8
	if len(dst) < totalMissSets*sb {
		return fmt.Errorf("ReadMissedSets: dst len=%d < need %d", len(dst), totalMissSets*sb)
	}

	var missRowsBuf [pleDirectMaxBatch * 16]uint64
	missRows := missRowsBuf[:totalMissRows]
	pos := 0
	for i := 0; i < m.NMiss2; i++ {
		k := m.Uniq2[m.Miss2[i]]
		for h := 0; h < 8; h++ {
			missRows[pos] = headOffsets[h] + (k % headSizes[h])
			pos++
		}
	}
	for i := 0; i < m.NMiss3; i++ {
		k := m.Uniq3[m.Miss3[i]]
		for h := 8; h < 16; h++ {
			missRows[pos] = headOffsets[h] + (k % headSizes[h])
			pos++
		}
	}

	if err := p.ReadRows(missRows, dst[:totalMissSets*sb]); err != nil {
		return err
	}
	if p.slabCache != nil {
		p.slabCache.mu.Lock()
		off := 0
		for i := 0; i < m.NMiss2; i++ {
			u := m.Miss2[i]
			p.slabCache.pool2.insertLocked(m.Uniq2[u], dst[off:off+sb], 0)
			off += sb
		}
		for i := 0; i < m.NMiss3; i++ {
			u := m.Miss3[i]
			if p.slabCache.admit3gLocked(m.Uniq3[u], m.Freq3[u]) {
				p.slabCache.pool3.insertLocked(m.Uniq3[u], dst[off:off+sb], 0)
			}
			off += sb
		}
		p.slabCache.mu.Unlock()
	}
	return nil
}

// ReadSets reads T tokens x 16 PLE rows into dst (len >= T*16*rowBytes), consulting the 8-row set slab cache
// for both 2-gram (head 0..7) and 3-gram (head 8..15) sets and issuing O_DIRECT io_uring reads only on misses.
func (p *PLEReader) ReadSets(keys2, keys3 []uint64, headSizes, headOffsets []uint64, dst []byte) error {
	T := len(keys2)
	if T == 0 {
		return nil
	}
	rb := int(p.rowBytes)
	sb := rb * 8

	// Fast batch deduplication for 2-gram and 3-gram sets (T is small: 1..16 in Decode).
	uniq2Keys := make([]uint64, 0, T)
	map2 := make([]int, T)
	for t, k := range keys2 {
		found := -1
		for i, uk := range uniq2Keys {
			if uk == k {
				found = i
				break
			}
		}
		if found >= 0 {
			map2[t] = found
		} else {
			map2[t] = len(uniq2Keys)
			uniq2Keys = append(uniq2Keys, k)
		}
	}
	uniq3Keys := make([]uint64, 0, T)
	freq3 := make([]uint32, 0, T)
	map3 := make([]int, T)
	for t, k := range keys3 {
		found := -1
		for i, uk := range uniq3Keys {
			if uk == k {
				found = i
				break
			}
		}
		if found >= 0 {
			map3[t] = found
			freq3[found]++
		} else {
			map3[t] = len(uniq3Keys)
			uniq3Keys = append(uniq3Keys, k)
			freq3 = append(freq3, 1)
		}
	}

	raw2 := make([]byte, len(uniq2Keys)*sb)
	raw3 := make([]byte, len(uniq3Keys)*sb)
	miss2 := make([]int, 0, len(uniq2Keys))
	miss3 := make([]int, 0, len(uniq3Keys))

	if p.slabCache != nil {
		p.slabCache.mu.RLock()
		for i, k := range uniq2Keys {
			if !p.slabCache.pool2.lookupRLocked(k, raw2[i*sb:(i+1)*sb]) {
				miss2 = append(miss2, i)
			}
		}
		for i, k := range uniq3Keys {
			if !p.slabCache.pool3.lookupRLocked(k, raw3[i*sb:(i+1)*sb]) {
				miss3 = append(miss3, i)
			}
		}
		p.slabCache.mu.RUnlock()
	} else {
		for i := range uniq2Keys {
			miss2 = append(miss2, i)
		}
		for i := range uniq3Keys {
			miss3 = append(miss3, i)
		}
	}

	// Read only missed 8-row sets via O_DIRECT io_uring (ZERO syscalls on 100% cache hit!).
	totalMissRows := (len(miss2) + len(miss3)) * 8
	if totalMissRows > 0 {
		missRows := make([]uint64, totalMissRows)
		pos := 0
		for _, u := range miss2 {
			k := uniq2Keys[u]
			for h := 0; h < 8; h++ {
				missRows[pos] = headOffsets[h] + (k % headSizes[h])
				pos++
			}
		}
		for _, u := range miss3 {
			k := uniq3Keys[u]
			for h := 8; h < 16; h++ {
				missRows[pos] = headOffsets[h] + (k % headSizes[h])
				pos++
			}
		}
		missBuf := make([]byte, totalMissRows*rb)
		if err := p.ReadRows(missRows, missBuf); err != nil {
			return err
		}
		off := 0
		for _, u := range miss2 {
			copy(raw2[u*sb:(u+1)*sb], missBuf[off:off+sb])
			off += sb
		}
		for _, u := range miss3 {
			copy(raw3[u*sb:(u+1)*sb], missBuf[off:off+sb])
			off += sb
		}
		if p.slabCache != nil {
			p.slabCache.mu.Lock()
			for _, u := range miss2 {
				p.slabCache.pool2.insertLocked(uniq2Keys[u], raw2[u*sb:(u+1)*sb], 0)
			}
			for _, u := range miss3 {
				if p.slabCache.admit3gLocked(uniq3Keys[u], freq3[u]) {
					p.slabCache.pool3.insertLocked(uniq3Keys[u], raw3[u*sb:(u+1)*sb], 0)
				}
			}
			p.slabCache.mu.Unlock()
		}
	}

	// Scatter 2-gram (head 0..7) and 3-gram (head 8..15) sets into token-major dst [T, 16, rowBytes].
	for t := 0; t < T; t++ {
		u2 := map2[t]
		u3 := map3[t]
		base := t * 2 * sb
		copy(dst[base:base+sb], raw2[u2*sb:(u2+1)*sb])
		copy(dst[base+sb:base+2*sb], raw3[u3*sb:(u3+1)*sb])
	}
	return nil
}

// pleCompactStage is one slot of the 2-slot reusable off-heap mmap staging pool for Prefill PLE reads.
// Reference-counted so the caller (Layer 1 ReBAR copy) and at most 1 background async insert goroutine
// can share the same zero-GC off-heap buffer safely without blocking chunk i+1's prefetch.
type pleCompactStage struct {
	mu      sync.Mutex
	cond    *sync.Cond
	refs    int32
	rawMmap []byte
	mapMmap []byte
	mapU32  []uint32
}

func (st *pleCompactStage) acquire(needRawBytes, needMapU32 int) error {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cond == nil {
		st.cond = sync.NewCond(&st.mu)
	}
	for st.refs > 0 {
		st.cond.Wait()
	}
	if len(st.rawMmap) < needRawBytes {
		if st.rawMmap != nil {
			_ = syscall.Munmap(st.rawMmap)
			st.rawMmap = nil
		}
		// Round up to 4 MiB granularity to avoid repeated mmap churn across chunks.
		allocBytes := ((needRawBytes + (4 << 20) - 1) / (4 << 20)) * (4 << 20)
		if allocBytes < 4096 {
			allocBytes = 4096
		}
		raw, err := syscall.Mmap(-1, 0, allocBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if err != nil {
			return fmt.Errorf("mmap PLE compact stage raw (%d MiB): %w", allocBytes>>20, err)
		}
		st.rawMmap = raw
	}
	if len(st.mapU32) < needMapU32 {
		if st.mapMmap != nil {
			_ = syscall.Munmap(st.mapMmap)
			st.mapMmap = nil
			st.mapU32 = nil
		}
		needMapBytes := needMapU32 * 4
		allocMapBytes := ((needMapBytes + 65535) / 65536) * 65536
		if allocMapBytes < 4096 {
			allocMapBytes = 4096
		}
		mb, err := syscall.Mmap(-1, 0, allocMapBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if err != nil {
			return fmt.Errorf("mmap PLE compact stage map (%d KiB): %w", allocMapBytes>>10, err)
		}
		st.mapMmap = mb
		st.mapU32 = unsafe.Slice((*uint32)(unsafe.Pointer(&mb[0])), allocMapBytes/4)
	}
	st.refs = 1
	return nil
}

func (st *pleCompactStage) addRef() {
	st.mu.Lock()
	st.refs++
	st.mu.Unlock()
}

func (st *pleCompactStage) release() {
	st.mu.Lock()
	st.refs--
	if st.refs <= 0 {
		st.refs = 0
		if st.cond != nil {
			st.cond.Broadcast()
		}
	}
	st.mu.Unlock()
}

func (st *pleCompactStage) free() {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cond != nil {
		for st.refs > 0 {
			st.cond.Wait()
		}
	}
	if st.rawMmap != nil {
		_ = syscall.Munmap(st.rawMmap)
		st.rawMmap = nil
	}
	if st.mapMmap != nil {
		_ = syscall.Munmap(st.mapMmap)
		st.mapMmap = nil
		st.mapU32 = nil
	}
}

// ReleaseCompactStages unmaps the reusable off-heap Prefill PLE staging buffers once idle
// (e.g. when shedding Prefill workspace under memory pressure).
func (p *PLEReader) ReleaseCompactStages() {
	if p == nil {
		return
	}
	if p.slabCache != nil {
		p.slabCache.WaitPendingInserts()
	}
	for i := range p.compactStages {
		p.compactStages[i].free()
	}
}

// CompactPLESetResult holds off-heap staged raw 8-row PLE sets and compact [T*2] set indices
// ([t*2+0]=2g set index, [t*2+1]=3g set index) for GPU PLEDecode with Flags=1.
// Caller MUST invoke Release() once UniqRaw/SetMap have been copied to GPU staging.
type CompactPLESetResult struct {
	UniqRaw  []byte
	SetMap   []uint32 // [T*2] uint32: 8x smaller than legacy [T*16] row map!
	UniqSets int
	stage    *pleCompactStage
	released atomic.Bool
}

// Release returns the off-heap staging slot back to PLEReader (idempotent).
func (r *CompactPLESetResult) Release() {
	if r == nil || r.stage == nil {
		return
	}
	if r.released.CompareAndSwap(false, true) {
		r.stage.release()
	}
}

// ReadSetsCompactStaged executes the zero-heap-alloc Prefill PLE read path:
//  1. 8-row-set deduplication with per-set frequency tracking (feeds the 3-gram Doorkeeper).
//  2. Reusable 2-slot off-heap anonymous mmap staging (eliminates 50-94 MiB/chunk Go heap allocs).
//  3. Compact [T*2] set-level mapIdx (8x smaller than [T*16], matches GPU PLEDecode Flags=1).
//  4. Parallel RLock slab cache probe + 8-worker coalesced O_DIRECT io_uring on misses + chunked async fill.
func (p *PLEReader) ReadSetsCompactStaged(keys2, keys3 []uint64, headSizes, headOffsets []uint64) (*CompactPLESetResult, error) {
	uRaw, mIdx, _, st, err := p.readSetsCompactCore(keys2, keys3, headSizes, headOffsets, true)
	if err != nil {
		return nil, err
	}
	sb := int(p.rowBytes) * 8
	nSets := 0
	if sb > 0 {
		nSets = len(uRaw) / sb
	}
	return &CompactPLESetResult{
		UniqRaw:  uRaw,
		SetMap:   mIdx,
		UniqSets: nSets,
		stage:    st,
	}, nil
}

// ReadSetsCompact deduplicates 2-gram and 3-gram 8-row sets across a Prefill chunk (8x fewer HT lookups
// than row-level deduplication), probes the 128 MiB slab cache in parallel under RLock, reads missed rows
// via coalesced 8-worker O_DIRECT io_uring, and returns the legacy (uniqRaw, mapIdx[T*16], uniqCount) layout
// expected by row-level GPU PLEDecode (Flags=0) and unit tests.
func (p *PLEReader) ReadSetsCompact(keys2, keys3 []uint64, headSizes, headOffsets []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	uRaw, mIdx, uCnt, _, err := p.readSetsCompactCore(keys2, keys3, headSizes, headOffsets, false)
	return uRaw, mIdx, uCnt, err
}

func (p *PLEReader) readSetsCompactCore(
	keys2, keys3 []uint64,
	headSizes, headOffsets []uint64,
	stagedCompactMap bool,
) (uniqRaw []byte, mapIdx []uint32, uniqCount int, stage *pleCompactStage, err error) {
	T := len(keys2)
	if T == 0 {
		return nil, nil, 0, nil, nil
	}
	rb := int(p.rowBytes)
	sb := rb * 8

	// 1. Fast open-addressing deduplication at 8-row set granularity (2*T lookups instead of 16*T!),
	//    also counting per-set batch frequency so repeated 3-grams within a chunk bypass Doorkeeper immediately.
	dedup := func(keys []uint64, wantFreq bool) (uniq []uint64, idx []uint32, freq []uint32) {
		capHT := 64
		for capHT < len(keys)*2 {
			capHT <<= 1
		}
		mask := uint64(capHT - 1)
		htK := make([]uint64, capHT)
		htV := make([]uint32, capHT)
		uniq = make([]uint64, 0, len(keys)/2+16)
		if wantFreq {
			freq = make([]uint32, 0, len(keys)/2+16)
		}
		idx = make([]uint32, len(keys))
		for i, k := range keys {
			h := (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9
			slot := (h ^ (h >> 27)) & mask
			for {
				v := htV[slot]
				if v == 0 {
					u := uint32(len(uniq))
					htK[slot] = k
					htV[slot] = u + 1
					uniq = append(uniq, k)
					if wantFreq {
						freq = append(freq, 1)
					}
					idx[i] = u
					break
				}
				if htK[slot] == k {
					u := v - 1
					idx[i] = u
					if wantFreq {
						freq[u]++
					}
					break
				}
				slot = (slot + 1) & mask
			}
		}
		return uniq, idx, freq
	}

	uniq2, idx2, _ := dedup(keys2, false)
	uniq3, idx3, freq3 := dedup(keys3, true)
	nU2 := len(uniq2)
	nU3 := len(uniq3)
	totalSets := nU2 + nU3
	uniqCount = totalSets * 8
	needRawBytes := totalSets * sb

	if stagedCompactMap {
		p.compactMu.Lock()
		slot := p.nextStage
		p.nextStage ^= 1
		p.compactMu.Unlock()
		stage = &p.compactStages[slot]
		if err = stage.acquire(needRawBytes, T*2); err != nil {
			return nil, nil, 0, nil, err
		}
		uniqRaw = stage.rawMmap[:needRawBytes]
		mapIdx = stage.mapU32[:T*2]
		// Compact 8-row set index [T*2]: GPU PLEDecode(Flags=1) derives uIdx = (setIdx<<3) | (head&7)!
		u2Base := uint32(nU2)
		for t := 0; t < T; t++ {
			off := t * 2
			mapIdx[off+0] = idx2[t]
			mapIdx[off+1] = u2Base + idx3[t]
		}
	} else {
		uniqRaw = make([]byte, needRawBytes)
		// Legacy row-level mapIdx[T*16]: set u occupies contiguous rows [u*8 .. u*8+7].
		mapIdx = make([]uint32, T*16)
		for t := 0; t < T; t++ {
			b2 := idx2[t] * 8
			b3 := uint32(nU2+int(idx3[t])) * 8
			off := t * 16
			mapIdx[off+0] = b2 + 0
			mapIdx[off+1] = b2 + 1
			mapIdx[off+2] = b2 + 2
			mapIdx[off+3] = b2 + 3
			mapIdx[off+4] = b2 + 4
			mapIdx[off+5] = b2 + 5
			mapIdx[off+6] = b2 + 6
			mapIdx[off+7] = b2 + 7
			mapIdx[off+8] = b3 + 0
			mapIdx[off+9] = b3 + 1
			mapIdx[off+10] = b3 + 2
			mapIdx[off+11] = b3 + 3
			mapIdx[off+12] = b3 + 4
			mapIdx[off+13] = b3 + 5
			mapIdx[off+14] = b3 + 6
			mapIdx[off+15] = b3 + 7
		}
	}

	releaseOnErr := func() {
		if stage != nil {
			stage.release()
		}
	}

	// 2. Parallel RLock cache lookup across 2-gram and 3-gram sets!
	missMask := make([]uint8, totalSets) // 1 = missed
	var miss2List, miss3List []int

	if p.slabCache != nil {
		p.slabCache.mu.RLock()
		nW := runtime.GOMAXPROCS(0)
		if nW > 8 {
			nW = 8
		}
		if totalSets < 1024 || nW <= 1 {
			for i, k := range uniq2 {
				if !p.slabCache.pool2.lookupRLocked(k, uniqRaw[i*sb:(i+1)*sb]) {
					missMask[i] = 1
				}
			}
			for i, k := range uniq3 {
				si := nU2 + i
				if !p.slabCache.pool3.lookupRLocked(k, uniqRaw[si*sb:(si+1)*sb]) {
					missMask[si] = 1
				}
			}
		} else {
			var wg sync.WaitGroup
			chunk := (totalSets + nW - 1) / nW
			for w := 0; w < nW; w++ {
				s := w * chunk
				if s >= totalSets {
					break
				}
				e := s + chunk
				if e > totalSets {
					e = totalSets
				}
				wg.Add(1)
				go func(start, end int) {
					defer wg.Done()
					for si := start; si < end; si++ {
						if si < nU2 {
							if !p.slabCache.pool2.lookupRLocked(uniq2[si], uniqRaw[si*sb:(si+1)*sb]) {
								missMask[si] = 1
							}
						} else {
							i3 := si - nU2
							if !p.slabCache.pool3.lookupRLocked(uniq3[i3], uniqRaw[si*sb:(si+1)*sb]) {
								missMask[si] = 1
							}
						}
					}
				}(s, e)
			}
			wg.Wait()
		}
		p.slabCache.mu.RUnlock()

		miss2List = make([]int, 0, nU2/4+16)
		for i := 0; i < nU2; i++ {
			if missMask[i] != 0 {
				miss2List = append(miss2List, i)
			}
		}
		miss3List = make([]int, 0, nU3/2+16)
		for i := 0; i < nU3; i++ {
			if missMask[nU2+i] != 0 {
				miss3List = append(miss3List, i)
			}
		}
	} else {
		miss2List = make([]int, nU2)
		for i := range miss2List {
			miss2List[i] = i
		}
		miss3List = make([]int, nU3)
		for i := range miss3List {
			miss3List[i] = i
		}
	}

	missSets := len(miss2List) + len(miss3List)
	if missSets == 0 {
		return uniqRaw, mapIdx, uniqCount, stage, nil
	}

	// 3. Expand missed sets into file-offset sorted row jobs and read via O_DIRECT io_uring WITHOUT holding slabCache lock!
	type setRowJob struct {
		fileOff uint64
		dstOff  uint32 // byte offset directly into uniqRaw!
	}
	jobs := make([]setRowJob, 0, missSets*8)
	for _, u := range miss2List {
		k := uniq2[u]
		setOff := uint32(u * sb)
		for h := 0; h < 8; h++ {
			row := headOffsets[h] + (k % headSizes[h])
			jobs = append(jobs, setRowJob{
				fileOff: p.baseOffset + row*p.rowBytes,
				dstOff:  setOff + uint32(h*rb),
			})
		}
	}
	for _, u := range miss3List {
		k := uniq3[u]
		setOff := uint32((nU2 + u) * sb)
		for h := 8; h < 16; h++ {
			row := headOffsets[h] + (k % headSizes[h])
			jobs = append(jobs, setRowJob{
				fileOff: p.baseOffset + row*p.rowBytes,
				dstOff:  setOff + uint32((h-8)*rb),
			})
		}
	}

	missCount := len(jobs)
	p.compactMu.Lock()
	if missCount <= 512 {
		fd := int(p.file.Fd())
		for base := 0; base < missCount; base += p.maxBatch {
			end := base + p.maxBatch
			if end > missCount {
				end = missCount
			}
			cnt := end - base
			reqs := make([]ReadReq, cnt)
			subOffs := make([]int, cnt)
			for i := 0; i < cnt; i++ {
				fileOff := jobs[base+i].fileOff
				alignedOff := fileOff &^ 4095
				subOff := int(fileOff - alignedOff)
				readLen := 4096
				if subOff+rb > 4096 {
					readLen = 8192
				}
				slot := p.bounce[i*8192 : i*8192+readLen]
				reqs[i] = ReadReq{FD: fd, Offset: alignedOff, Buf: slot}
				subOffs[i] = subOff
			}
			if bErr := p.ring.ReadBatch(reqs); bErr != nil {
				p.compactMu.Unlock()
				releaseOnErr()
				return nil, nil, 0, nil, bErr
			}
			for i := 0; i < cnt; i++ {
				jb := jobs[base+i]
				src := p.bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
				copy(uniqRaw[jb.dstOff:int(jb.dstOff)+rb], src)
			}
		}
	} else {
		slices.SortFunc(jobs, func(a, b setRowJob) int {
			if a.fileOff < b.fileOff {
				return -1
			}
			if a.fileOff > b.fileOff {
				return 1
			}
			return 0
		})
		type pageRead struct {
			alignedOff uint64
			readLen    uint32
			jobStart   uint32
			jobEnd     uint32
		}
		reads := make([]pageRead, 0, missCount)
		for i := 0; i < missCount; {
			off := jobs[i].fileOff
			aligned := off &^ 4095
			endByte := off + p.rowBytes
			readLen := uint64(4096)
			if endByte > aligned+4096 {
				readLen = 8192
			}
			j := i + 1
			for j < missCount {
				nextOff := jobs[j].fileOff
				if nextOff+p.rowBytes <= aligned+readLen {
					j++
					continue
				}
				if readLen == 4096 && nextOff < aligned+4096 && nextOff+p.rowBytes <= aligned+8192 {
					readLen = 8192
					j++
					continue
				}
				break
			}
			reads = append(reads, pageRead{
				alignedOff: aligned,
				readLen:    uint32(readLen),
				jobStart:   uint32(i),
				jobEnd:     uint32(j),
			})
			i = j
		}
		if pErr := p.ensureCompactPool(); pErr != nil {
			p.compactMu.Unlock()
			releaseOnErr()
			return nil, nil, 0, nil, pErr
		}
		nReads := len(reads)
		nWorkers := pleCompactWorkers
		if nReads < nWorkers {
			nWorkers = nReads
		}
		fd := int(p.file.Fd())
		var wg sync.WaitGroup
		errs := make([]error, nWorkers)
		chunkPerWorker := (nReads + nWorkers - 1) / nWorkers
		for w := 0; w < nWorkers; w++ {
			start := w * chunkPerWorker
			if start >= nReads {
				continue
			}
			endAll := start + chunkPerWorker
			if endAll > nReads {
				endAll = nReads
			}
			wg.Add(1)
			go func(wid, s, e int) {
				defer wg.Done()
				cw := &p.compactWorkers[wid]
				reqs := make([]ReadReq, pleCompactBatchSz)
				for base := s; base < e; base += pleCompactBatchSz {
					end := base + pleCompactBatchSz
					if end > e {
						end = e
					}
					cnt := end - base
					for i := 0; i < cnt; i++ {
						pr := reads[base+i]
						slot := cw.bounce[i*8192 : i*8192+int(pr.readLen)]
						reqs[i] = ReadReq{FD: fd, Offset: pr.alignedOff, Buf: slot}
					}
					if bErr := cw.ring.ReadBatch(reqs[:cnt]); bErr != nil {
						errs[wid] = bErr
						return
					}
					for i := 0; i < cnt; i++ {
						pr := reads[base+i]
						slotBase := i * 8192
						for ji := pr.jobStart; ji < pr.jobEnd; ji++ {
							jb := jobs[ji]
							subOff := int(jb.fileOff - pr.alignedOff)
							copy(uniqRaw[jb.dstOff:int(jb.dstOff)+rb], cw.bounce[slotBase+subOff:slotBase+subOff+rb])
						}
					}
				}
			}(w, start, endAll)
		}
		wg.Wait()
		for _, e := range errs {
			if e != nil {
				p.compactMu.Unlock()
				releaseOnErr()
				return nil, nil, 0, nil, e
			}
		}
	}
	p.compactMu.Unlock()

	// 4. Insert newly fetched sets into the 128 MiB slab cache.
	// For large cold miss batches (>256 sets), run insertion asynchronously in 256-set lock chunks
	// while GPU executes Layer 1..47 so first-touch page faults and index updates add ZERO latency
	// to Prefill Chunk 0 TTFT and never stall chunk i+1's RLock!
	if p.slabCache != nil {
		if missSets > 256 {
			var onDone func()
			if stage != nil {
				stage.addRef()
				stRef := stage
				onDone = func() { stRef.release() }
			}
			p.slabCache.enqueueAsyncInsert(uniq2, uniq3, freq3, miss2List, miss3List, uniqRaw, nU2, sb, onDone)
		} else {
			p.slabCache.mu.Lock()
			for _, u := range miss2List {
				p.slabCache.pool2.insertLocked(uniq2[u], uniqRaw[u*sb:(u+1)*sb], 0)
			}
			for _, u := range miss3List {
				if p.slabCache.admit3gLocked(uniq3[u], freq3[u]) {
					si := nU2 + u
					p.slabCache.pool3.insertLocked(uniq3[u], uniqRaw[si*sb:(si+1)*sb], 0)
				}
			}
			p.slabCache.mu.Unlock()
		}
	}

	return uniqRaw, mapIdx, uniqCount, stage, nil
}
