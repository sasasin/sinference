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
	slabs   [pleMaxPoolSlabs]*pleSlab
	gens    [pleMaxPoolSlabs]uint8 // monotonically incremented 1..127 on each slab allocation/reset
	order   []uint8                // allocated slab IDs from oldest (order[0]) to active write tail (order[len-1])
	idxCold bool                   // true when idxRaw has been MADV_DONTNEED'd while 0 slabs allocated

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

// lookupRLocked probes the 4-way cache line under parent RLock (safe for concurrent readers & -race clean).
func (p *pleSlabPool) lookupRLocked(key uint64, dst []byte) bool {
	if len(p.buckets) == 0 || len(p.order) == 0 {
		p.lookups.Add(1)
		return false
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
		copy(dst[:p.setBytes], s.data[off:off+p.setBytes])
		// Saturating 2-bit ref count (0..3) updated atomically; already-hot keys (>=3) perform ZERO writes (MESI Shared).
		shift := uint32(i * 8)
		old := b.meta.Load()
		if ref := (old >> shift) & 0xFF; ref < 3 {
			b.meta.CompareAndSwap(old, old+(1<<shift))
		}
		p.hits.Add(1)
		return true
	}
	return false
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
	Inserts         int64   `json:"inserts"`
	Evictions       int64   `json:"evictions"`
	PreloadDone     bool    `json:"preload_done"`
	PreloadedSets   int64   `json:"preloaded_sets"`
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

	preloadDone   atomic.Bool
	preloadedSets atomic.Int64
	lastSaveIns   atomic.Int64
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
	}, nil
}

// WaitPendingInserts waits for any asynchronous Prefill cache-fill goroutines to complete.
func (c *PLESlabCache) WaitPendingInserts() {
	if c == nil {
		return
	}
	c.insWG.Wait()
}

func (c *PLESlabCache) enqueueAsyncInsert(uniq2, uniq3 []uint64, miss2List, miss3List []int, uniqRaw []byte, nU2, sb int) {
	if c == nil || (len(miss2List) == 0 && len(miss3List) == 0) {
		return
	}
	c.insWG.Add(1)
	go func() {
		defer c.insWG.Done()
		c.mu.Lock()
		if c.pool2 != nil {
			for _, u := range miss2List {
				c.pool2.insertLocked(uniq2[u], uniqRaw[u*sb:(u+1)*sb], 0)
			}
		}
		if c.pool3 != nil {
			for _, u := range miss3List {
				si := nU2 + u
				c.pool3.insertLocked(uniq3[u], uniqRaw[si*sb:(si+1)*sb], 0)
			}
		}
		c.mu.Unlock()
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

// --- Integrated PLEReader 8-row set read paths (Decode ReadSets & Prefill ReadSetsCompact) ---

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
		} else {
			map3[t] = len(uniq3Keys)
			uniq3Keys = append(uniq3Keys, k)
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
				p.slabCache.pool3.insertLocked(uniq3Keys[u], raw3[u*sb:(u+1)*sb], 0)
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

// ReadSetsCompact deduplicates 2-gram and 3-gram 8-row sets across a Prefill chunk (8x fewer HT lookups
// than row-level deduplication), probes the 128 MiB slab cache in parallel under RLock, reads missed rows
// via coalesced 8-worker O_DIRECT io_uring, and returns the exact (uniqRaw, mapIdx, uniqCount) layout
// expected by the zero-CPU-dequant GPU PLEDecode shader.
func (p *PLEReader) ReadSetsCompact(keys2, keys3 []uint64, headSizes, headOffsets []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	T := len(keys2)
	if T == 0 {
		return nil, nil, 0, nil
	}
	rb := int(p.rowBytes)
	sb := rb * 8

	// 1. Fast open-addressing deduplication at 8-row set granularity (2*T lookups instead of 16*T!).
	dedup := func(keys []uint64) (uniq []uint64, idx []uint32) {
		capHT := 64
		for capHT < len(keys)*2 {
			capHT <<= 1
		}
		mask := uint64(capHT - 1)
		htK := make([]uint64, capHT)
		htV := make([]uint32, capHT)
		uniq = make([]uint64, 0, len(keys)/2+16)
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
					idx[i] = u
					break
				}
				if htK[slot] == k {
					idx[i] = v - 1
					break
				}
				slot = (slot + 1) & mask
			}
		}
		return uniq, idx
	}

	uniq2, idx2 := dedup(keys2)
	uniq3, idx3 := dedup(keys3)
	nU2 := len(uniq2)
	nU3 := len(uniq3)
	totalSets := nU2 + nU3
	uniqCount = totalSets * 8
	uniqRaw = make([]byte, totalSets*sb)

	// Build GPU PLEDecode mapIdx[T*16]: set u occupies contiguous rows [u*8 .. u*8+7].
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
		return uniqRaw, mapIdx, uniqCount, nil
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
				return nil, nil, 0, bErr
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
			return nil, nil, 0, pErr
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
				return nil, nil, 0, e
			}
		}
	}
	p.compactMu.Unlock()

	// 4. Insert newly fetched sets into the 128 MiB slab cache.
	// For large cold miss batches (>256 sets), run insertion asynchronously while GPU executes Layer 1..47
	// so first-touch 4 KiB page faults and index updates add ZERO latency to Prefill Chunk 0 TTFT!
	if p.slabCache != nil {
		if missSets > 256 {
			p.slabCache.enqueueAsyncInsert(uniq2, uniq3, miss2List, miss3List, uniqRaw, nU2, sb)
		} else {
			p.slabCache.mu.Lock()
			for _, u := range miss2List {
				p.slabCache.pool2.insertLocked(uniq2[u], uniqRaw[u*sb:(u+1)*sb], 0)
			}
			for _, u := range miss3List {
				si := nU2 + u
				p.slabCache.pool3.insertLocked(uniq3[u], uniqRaw[si*sb:(si+1)*sb], 0)
			}
			p.slabCache.mu.Unlock()
		}
	}

	return uniqRaw, mapIdx, uniqCount, nil
}
