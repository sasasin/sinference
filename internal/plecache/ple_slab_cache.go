package plecache

import (
	"hash/fnv"
	"runtime"
	"sync"
	"sync/atomic"
)

type PLECacheStats struct {
	Enabled            bool    `json:"enabled"`
	MappedBytes        uint64  `json:"mapped_bytes"`
	DataBytes          uint64  `json:"data_bytes"`
	IndexBytes         uint64  `json:"index_bytes"`
	Slabs              int     `json:"slabs"`
	LimitSlabs         int     `json:"limit_slabs"`
	MaxSlabs           int     `json:"max_slabs"`
	Slabs2g            int     `json:"slabs_2g"`
	Slabs3g            int     `json:"slabs_3g"`
	CanGrow            bool    `json:"can_grow"`
	Saturated          bool    `json:"saturated"`
	Lookups            int64   `json:"lookups"`
	Hits               int64   `json:"hits"`
	HitRate            float64 `json:"hit_rate"`
	HitRate2g          float64 `json:"hit_rate_2g"`
	HitRate3g          float64 `json:"hit_rate_3g"`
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
		return 6144
	}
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
	totalMaxSlabs := min(max(maxMiB/(PLESlabBytes>>20), 1), pleMaxPoolSlabs*2)
	max2 := min((totalMaxSlabs+1)/2, pleMaxPoolSlabs)
	max3 := min(totalMaxSlabs-max2, pleMaxPoolSlabs)
	init2, init3 := 1, 1
	if max2 == 0 {
		init2 = 0
	}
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
func (c *PLESlabCache) admit3gLocked(key uint64, batchFreq uint32) bool {
	p3 := c.pool3
	if p3 == nil || p3.limitSlabs <= 0 || len(p3.buckets) == 0 {
		return false
	}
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
		b1, b2 := h1&pleDK3Mask, h2&pleDK3Mask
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
	if !p3.everFull || batchFreq >= 2 || seenBefore {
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
	step := max(n/512, 1)
	probes, hits := 0, 0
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

type asyncPLEInsertArgs struct {
	uniq2, uniq3 []uint64
	freq3        []uint32
	miss2List    []int
	miss3List    []int
	uniqRaw      []byte
	nU2          int
	sb           int
	onDone       func()
}

func (c *PLESlabCache) insertAsync2gChunks(a asyncPLEInsertArgs) {
	if c.pool2 == nil {
		return
	}
	for base := 0; base < len(a.miss2List); base += pleAsyncInsertChunk {
		end := min(base+pleAsyncInsertChunk, len(a.miss2List))
		c.mu.Lock()
		if c.pool2 != nil {
			for _, u := range a.miss2List[base:end] {
				c.pool2.insertLocked(a.uniq2[u], a.uniqRaw[u*a.sb:(u+1)*a.sb], 0)
			}
		}
		c.mu.Unlock()
		if end < len(a.miss2List) {
			runtime.Gosched()
		}
	}
}

func (c *PLESlabCache) insertAsync3gChunks(a asyncPLEInsertArgs) {
	if c.pool3 == nil {
		return
	}
	for base := 0; base < len(a.miss3List); base += pleAsyncInsertChunk {
		end := min(base+pleAsyncInsertChunk, len(a.miss3List))
		c.mu.Lock()
		if c.pool3 != nil {
			c.insert3gBatchLocked(a.uniq3, a.freq3, a.miss3List[base:end], a.uniqRaw, a.nU2, a.sb)
		}
		c.mu.Unlock()
		if end < len(a.miss3List) {
			runtime.Gosched()
		}
	}
}

func (c *PLESlabCache) insert3gBatchLocked(uniq3 []uint64, freq3 []uint32, idxs []int, uniqRaw []byte, nU2, sb int) {
	for _, u := range idxs {
		f := uint32(1)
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

func (c *PLESlabCache) enqueueAsyncInsert(a asyncPLEInsertArgs) {
	if c == nil || (len(a.miss2List) == 0 && len(a.miss3List) == 0) {
		if a.onDone != nil {
			a.onDone()
		}
		return
	}
	select {
	case c.insSem <- struct{}{}:
	default:
		if a.onDone != nil {
			a.onDone()
		}
		return
	}
	c.insWG.Add(1)
	go func() {
		defer func() {
			<-c.insSem
			if a.onDone != nil {
				a.onDone()
			}
			c.insWG.Done()
		}()
		c.insertAsync2gChunks(a)
		c.insertAsync3gChunks(a)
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
		l2, h2 = c.pool2.lookups.Load(), c.pool2.hits.Load()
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
		l3, h3 = c.pool3.lookups.Load(), c.pool3.hits.Load()
		st.Inserts += c.pool3.inserts
		st.Evictions += c.pool3.evictions
	}
	st.Slabs = st.Slabs2g + st.Slabs3g
	st.MappedBytes = st.DataBytes + st.IndexBytes
	st.Lookups, st.Hits = l2+l3, h2+h3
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
		if ok, fb := c.shrinkOnePreferredLocked(); ok {
			shrunk++
			freedBytes += fb
			continue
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
		if ok, fb := c.shrinkOnePreferredLocked(); ok {
			shrunk++
			freedBytes += fb
			continue
		}
		break
	}
	return shrunk, freedBytes
}

func (c *PLESlabCache) shrinkOnePreferredLocked() (bool, uint64) {
	if c.pool3 != nil && len(c.pool3.order) > 0 {
		if ok, fb := c.pool3.shrinkOneLocked(); ok {
			return true, fb
		}
	}
	if c.pool2 != nil && len(c.pool2.order) > 0 {
		return c.pool2.shrinkOneLocked()
	}
	return false, 0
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
	if can2 && (!can3 || d2 >= d3) && c.pool2.growOneLocked() {
		return 1, "2g"
	}
	if can3 && c.pool3.growOneLocked() {
		return 1, "3g"
	}
	return 0, ""
}

// ComputePLEConfigHash computes a stable 64-bit FNV-1a fingerprint of PLE hash parameters for persistent cache safety.
func ComputePLEConfigHash(eos int32, mults, headSizes, headOffsets []uint64) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	put := func(v uint64) {
		for i := range 8 {
			buf[i] = byte(v >> (i * 8))
		}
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
