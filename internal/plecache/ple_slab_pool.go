package plecache

import (
	"fmt"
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
	initLimitSlabs = min(max(initLimitSlabs, 0), maxSlabs)
	slotsPerSlab := min(PLESlabBytes/setBytes, 0x3FFFF)

	// Size 4-way index to cover maxSlabs * slotsPerSlab entries cleanly without resizing/rehashing.
	targetEntries := maxSlabs * slotsPerSlab
	nBuckets := 1024
	for nBuckets*4 < targetEntries {
		nBuckets <<= 1
	}
	idxBytes := ((nBuckets * 64) + 4095) &^ 4095
	raw, err := syscall.Mmap(-1, 0, idxBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, fmt.Errorf("mmap PLE 4-way index (%d MiB): %w", idxBytes>>20, err)
	}
	return &pleSlabPool{
		setBytes:     setBytes,
		slotsPerSlab: slotsPerSlab,
		maxSlabs:     maxSlabs,
		limitSlabs:   initLimitSlabs,
		idxRaw:       raw,
		buckets:      unsafe.Slice((*pleBucket4)(unsafe.Pointer(&raw[0])), nBuckets),
		idxMask:      uint64(nBuckets - 1),
		order:        make([]uint8, 0, maxSlabs),
	}, nil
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

func (p *pleSlabPool) scrubSlabFromBucketsLocked(slabID uint8) {
	for bi := range p.buckets {
		b := &p.buckets[bi]
		for i := range 4 {
			if loc := b.locs[i]; loc != 0 {
				if _, sid, _ := unpackPLELoc(loc); sid == slabID {
					b.locs[i] = 0
				}
			}
		}
	}
}

func (p *pleSlabPool) nextGenLocked(slabID uint8) uint8 {
	g := p.gens[slabID] + 1
	if g == 0 || g > 127 {
		// Wrap-around (extremely rare: after 127 full recycles of the same slabID):
		// scrub stale references to this slabID across buckets to guarantee zero false positives.
		p.scrubSlabFromBucketsLocked(slabID)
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
	p.lookups.Add(1)
	if len(p.buckets) == 0 || len(p.order) == 0 {
		return nil, false
	}
	b := &p.buckets[pleBucketHash(key, p.idxMask)]
	for i := range 4 {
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
	for i := range 4 {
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

func (p *pleSlabPool) allocNewSlabLocked() (*pleSlab, error) {
	for id := range uint8(pleMaxPoolSlabs) {
		if p.slabs[id] != nil {
			continue
		}
		gen := p.nextGenLocked(id)
		s, err := allocPLESlab(id, gen, p.slotsPerSlab)
		if err != nil {
			return nil, err
		}
		p.slabs[id] = s
		p.order = append(p.order, id)
		return s, nil
	}
	return nil, nil
}

func (p *pleSlabPool) findBucketEntryLocked(b *pleBucket4, wantLoc uint32, key uint64) int {
	for j := range 4 {
		if b.locs[j] == wantLoc && b.keys[j] == key {
			return j
		}
	}
	return -1
}

func (p *pleSlabPool) recycleOldestSlabLocked() *pleSlab {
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
		foundIdx := p.findBucketEntryLocked(b, packPLELoc(oldGen, oldID, uint32(i)), k)
		if foundIdx < 0 {
			continue
		}
		shift := uint32(foundIdx * 8)
		m := b.meta.Load()
		if ref := (m >> shift) & 0xFF; ref > 0 && keep < maxKeep {
			// Second-Chance: compact surviving hot entry to front of the same slab and advance its generation.
			if keep != i {
				copy(old.data[keep*sb:(keep+1)*sb], old.data[i*sb:(i+1)*sb])
				old.slotKeys[keep] = k
			}
			b.locs[foundIdx] = packPLELoc(newGen, oldID, uint32(keep))
			b.meta.Store(m &^ (0xFF << shift))
			keep++
			continue
		}
		b.locs[foundIdx] = 0
		b.meta.Store(m &^ (0xFF << shift))
		p.evictions++
	}
	old.gen = newGen
	old.used = keep
	return old
}

func (p *pleSlabPool) ensureActiveSlabLocked() (*pleSlab, error) {
	if p.limitSlabs <= 0 || len(p.buckets) == 0 {
		return nil, nil
	}
	p.idxCold = false
	if len(p.order) > 0 {
		cur := p.slabs[p.order[len(p.order)-1]]
		if cur != nil && cur.used < p.slotsPerSlab {
			return cur, nil
		}
	}
	if len(p.order) < p.limitSlabs {
		return p.allocNewSlabLocked()
	}
	// All limitSlabs are full: recycle oldest slab in-place with Second-Chance compaction (zero extra alloc!).
	return p.recycleOldestSlabLocked(), nil
}

func (p *pleSlabPool) keyExistsLocked(b *pleBucket4, key uint64) bool {
	for i := range 4 {
		if _, _, ok := p.isLocValidLocked(b.locs[i]); ok && b.keys[i] == key {
			return true
		}
	}
	return false
}

func (p *pleSlabPool) pickVictimSlotLocked(b *pleBucket4) (int, uint32) {
	m := b.meta.Load()
	victim := 0
	minRef := uint32(255)
	for i := range 4 {
		if _, _, ok := p.isLocValidLocked(b.locs[i]); !ok {
			return i, m
		}
		if ref := (m >> uint32(i*8)) & 0xFF; ref < minRef {
			minRef = ref
			victim = i
		}
	}
	return victim, m
}

func (p *pleSlabPool) ageOtherSlotsLocked(b *pleBucket4, victim int, m uint32) uint32 {
	if _, _, live := p.isLocValidLocked(b.locs[victim]); !live {
		return m
	}
	p.evictions++
	for i := range 4 {
		if i == victim {
			continue
		}
		sh := uint32(i * 8)
		if r := (m >> sh) & 0xFF; r > 0 {
			m -= 1 << sh
		}
	}
	return m
}

func (p *pleSlabPool) insertLocked(key uint64, raw []byte, initRef uint8) {
	if p.limitSlabs <= 0 || len(p.buckets) == 0 || len(raw) < p.setBytes {
		return
	}
	b := &p.buckets[pleBucketHash(key, p.idxMask)]
	if p.keyExistsLocked(b, key) {
		return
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
	victim, m := p.pickVictimSlotLocked(b)
	m = p.ageOtherSlotsLocked(b, victim, m)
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
		estFreed = min(uint64(s.used)*uint64(p.setBytes+8), PLESlabBytes)
		s.free()
		p.slabs[oldID] = nil
	}
	_ = p.nextGenLocked(oldID)
	p.limitSlabs = min(p.limitSlabs, len(p.order))
	if len(p.order) == 0 && len(p.idxRaw) > 0 {
		_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&p.idxRaw[0])), uintptr(len(p.idxRaw)), uintptr(madvDontNeed))
		p.idxCold = true
		p.everFull = false
	}
	p.saturated = false
	p.flatGrowStreak = 0
	return true, estFreed
}

func (p *pleSlabPool) growOneLocked() bool {
	if p.limitSlabs >= p.maxSlabs || len(p.buckets) == 0 {
		return false
	}
	curLookups := p.lookups.Load()
	curHits := p.hits.Load()
	if !p.checkGrowSaturationLocked(curLookups, curHits) {
		return false
	}
	p.limitSlabs++
	p.evictionsAtGrow = p.evictions
	p.lookupsAtGrow = curLookups
	p.hitsAtGrow = curHits
	return true
}

func (p *pleSlabPool) checkGrowSaturationLocked(curLookups, curHits int64) bool {
	dL := curLookups - p.lookupsAtGrow
	if dL < 32768 {
		return true
	}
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
	return true
}

func (p *pleSlabPool) canGrowLocked() (bool, int64) {
	if p.limitSlabs >= p.maxSlabs || len(p.buckets) == 0 {
		return false, 0
	}
	curLookups := p.lookups.Load()
	curHits := p.hits.Load()
	if p.saturated {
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
	if p.limitSlabs == 0 {
		if curLookups > p.lookupsAtGrow {
			return true, curLookups - p.lookupsAtGrow
		}
		return false, 0
	}
	if len(p.order) < p.limitSlabs {
		return false, 0
	}
	evDelta := p.evictions - p.evictionsAtGrow
	minEv := max(int64(p.slotsPerSlab/10), 4096)
	if evDelta >= minEv {
		return true, evDelta
	}
	return false, 0
}

// PLECacheStats reports live PLE hot cache telemetry for GET /v1/elastic and diagnostics.
