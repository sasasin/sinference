package plecache

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"
)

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

func dedupDirectSetBatch(keys2, keys3 []uint64) PLESetMisses {
	var m PLESetMisses
	m.T = len(keys2)
	for t, k := range keys2 {
		found := -1
		for i := range m.NU2 {
			if m.Uniq2[i] == k {
				found = i
				break
			}
		}
		if found >= 0 {
			m.Map2[t] = found
		} else {
			m.Uniq2[m.NU2] = k
			m.Map2[t] = m.NU2
			m.NU2++
		}
	}
	for t, k := range keys3 {
		found := -1
		for i := range m.NU3 {
			if m.Uniq3[i] == k {
				found = i
				break
			}
		}
		if found >= 0 {
			m.Map3[t] = found
			m.Freq3[found]++
		} else {
			m.Uniq3[m.NU3] = k
			m.Freq3[m.NU3] = 1
			m.Map3[t] = m.NU3
			m.NU3++
		}
	}
	return m
}

func (p *PLEReader) probeDirectSetPool(m *PLESetMisses, is3g bool, onHit func(bool, int, []byte, []int) error) error {
	pool := p.slabCache.pool2
	n := m.NU2
	uniq := m.Uniq2[:]
	tokMap := m.Map2[:m.T]
	if is3g {
		pool = p.slabCache.pool3
		n = m.NU3
		uniq = m.Uniq3[:]
		tokMap = m.Map3[:m.T]
	}
	for i := range n {
		raw, ok := pool.lookupSliceRLocked(uniq[i])
		if !ok {
			if is3g {
				m.Miss3[m.NMiss3] = i
				m.NMiss3++
			} else {
				m.Miss2[m.NMiss2] = i
				m.NMiss2++
			}
			continue
		}
		if err := onHit(is3g, i, raw, tokMap); err != nil {
			return err
		}
	}
	return nil
}

// TryReadSetsDirect probes the 128 MiB slab cache synchronously under RLock for a small Decode batch
// (1 <= T <= 16) with ZERO goroutines, ZERO channels, ZERO heap allocations, and ZERO intermediate copies!
func (p *PLEReader) TryReadSetsDirect(
	keys2, keys3 []uint64,
	onHit func(is3g bool, uniqIdx int, rawSet []byte, tokMap []int) error,
) (m PLESetMisses, allHit bool, err error) {
	if len(keys2) == 0 {
		return m, true, nil
	}
	if len(keys2) > pleDirectMaxBatch {
		return m, false, fmt.Errorf("TryReadSetsDirect: T=%d exceeds max %d", len(keys2), pleDirectMaxBatch)
	}
	m = dedupDirectSetBatch(keys2, keys3)
	if p.slabCache == nil {
		for i := range m.NU2 {
			m.Miss2[m.NMiss2] = i
			m.NMiss2++
		}
		for i := range m.NU3 {
			m.Miss3[m.NMiss3] = i
			m.NMiss3++
		}
		return m, false, nil
	}
	p.slabCache.mu.RLock()
	err = p.probeDirectSetPool(&m, false, onHit)
	if err == nil {
		err = p.probeDirectSetPool(&m, true, onHit)
	}
	p.slabCache.mu.RUnlock()
	if err != nil {
		return m, false, err
	}
	return m, m.NMiss2 == 0 && m.NMiss3 == 0, nil
}

// ReadMissedSets fetches ONLY the cache-missed unique 8-row sets recorded in m via O_DIRECT io_uring
// into dst (layout: [m.NMiss2 x setBytes] followed by [m.NMiss3 x setBytes]) and populates the slab cache.
func (p *PLEReader) ReadMissedSets(m *PLESetMisses, headSizes, headOffsets []uint64, dst []byte) error {
	totalMissSets := m.NMiss2 + m.NMiss3
	if totalMissSets == 0 {
		return nil
	}
	sb := int(p.rowBytes) * 8
	if len(dst) < totalMissSets*sb {
		return fmt.Errorf("ReadMissedSets: dst len=%d < need %d", len(dst), totalMissSets*sb)
	}
	var missRowsBuf [pleDirectMaxBatch * 16]uint64
	missRows := missRowsBuf[:totalMissSets*8]
	pos := 0
	for i := range m.NMiss2 {
		k := m.Uniq2[m.Miss2[i]]
		for h := range 8 {
			missRows[pos] = headOffsets[h] + (k % headSizes[h])
			pos++
		}
	}
	for i := range m.NMiss3 {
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
		for i := range m.NMiss2 {
			u := m.Miss2[i]
			p.slabCache.pool2.insertLocked(m.Uniq2[u], dst[off:off+sb], 0)
			off += sb
		}
		for i := range m.NMiss3 {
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

func dedupSmallSetKeys(keys []uint64, wantFreq bool) (uniq []uint64, idx []int, freq []uint32) {
	uniq = make([]uint64, 0, len(keys))
	idx = make([]int, len(keys))
	if wantFreq {
		freq = make([]uint32, 0, len(keys))
	}
	for t, k := range keys {
		found := -1
		for i, uk := range uniq {
			if uk == k {
				found = i
				break
			}
		}
		if found >= 0 {
			idx[t] = found
			if wantFreq {
				freq[found]++
			}
			continue
		}
		idx[t] = len(uniq)
		uniq = append(uniq, k)
		if wantFreq {
			freq = append(freq, 1)
		}
	}
	return uniq, idx, freq
}

func (p *PLEReader) lookupSmallSetCache(uniq2, uniq3 []uint64, raw2, raw3 []byte) (miss2, miss3 []int) {
	sb := int(p.rowBytes) * 8
	miss2 = make([]int, 0, len(uniq2))
	miss3 = make([]int, 0, len(uniq3))
	if p.slabCache == nil {
		for i := range uniq2 {
			miss2 = append(miss2, i)
		}
		for i := range uniq3 {
			miss3 = append(miss3, i)
		}
		return miss2, miss3
	}
	p.slabCache.mu.RLock()
	for i, k := range uniq2 {
		if !p.slabCache.pool2.lookupRLocked(k, raw2[i*sb:(i+1)*sb]) {
			miss2 = append(miss2, i)
		}
	}
	for i, k := range uniq3 {
		if !p.slabCache.pool3.lookupRLocked(k, raw3[i*sb:(i+1)*sb]) {
			miss3 = append(miss3, i)
		}
	}
	p.slabCache.mu.RUnlock()
	return miss2, miss3
}

type smallSetFetchArgs struct {
	uniq2, uniq3 []uint64
	freq3        []uint32
	miss2, miss3 []int
	raw2, raw3   []byte
	headSizes    []uint64
	headOffsets  []uint64
}

func (p *PLEReader) fetchAndCacheMissedSets(a smallSetFetchArgs) error {
	totalMissRows := (len(a.miss2) + len(a.miss3)) * 8
	if totalMissRows == 0 {
		return nil
	}
	rb := int(p.rowBytes)
	sb := rb * 8
	missRows := make([]uint64, totalMissRows)
	pos := 0
	for _, u := range a.miss2 {
		k := a.uniq2[u]
		for h := range 8 {
			missRows[pos] = a.headOffsets[h] + (k % a.headSizes[h])
			pos++
		}
	}
	for _, u := range a.miss3 {
		k := a.uniq3[u]
		for h := 8; h < 16; h++ {
			missRows[pos] = a.headOffsets[h] + (k % a.headSizes[h])
			pos++
		}
	}
	missBuf := make([]byte, totalMissRows*rb)
	if err := p.ReadRows(missRows, missBuf); err != nil {
		return err
	}
	off := 0
	for _, u := range a.miss2 {
		copy(a.raw2[u*sb:(u+1)*sb], missBuf[off:off+sb])
		off += sb
	}
	for _, u := range a.miss3 {
		copy(a.raw3[u*sb:(u+1)*sb], missBuf[off:off+sb])
		off += sb
	}
	if p.slabCache != nil {
		p.slabCache.mu.Lock()
		for _, u := range a.miss2 {
			p.slabCache.pool2.insertLocked(a.uniq2[u], a.raw2[u*sb:(u+1)*sb], 0)
		}
		for _, u := range a.miss3 {
			if p.slabCache.admit3gLocked(a.uniq3[u], a.freq3[u]) {
				p.slabCache.pool3.insertLocked(a.uniq3[u], a.raw3[u*sb:(u+1)*sb], 0)
			}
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
	sb := int(p.rowBytes) * 8
	uniq2, map2, _ := dedupSmallSetKeys(keys2, false)
	uniq3, map3, freq3 := dedupSmallSetKeys(keys3, true)
	raw2 := make([]byte, len(uniq2)*sb)
	raw3 := make([]byte, len(uniq3)*sb)
	miss2, miss3 := p.lookupSmallSetCache(uniq2, uniq3, raw2, raw3)
	if err := p.fetchAndCacheMissedSets(smallSetFetchArgs{
		uniq2: uniq2, uniq3: uniq3, freq3: freq3,
		miss2: miss2, miss3: miss3, raw2: raw2, raw3: raw3,
		headSizes: headSizes, headOffsets: headOffsets,
	}); err != nil {
		return err
	}
	for t := range T {
		u2, u3 := map2[t], map3[t]
		base := t * 2 * sb
		copy(dst[base:base+sb], raw2[u2*sb:(u2+1)*sb])
		copy(dst[base+sb:base+2*sb], raw3[u3*sb:(u3+1)*sb])
	}
	return nil
}

// pleCompactStage is one slot of the 2-slot reusable off-heap mmap staging pool for Prefill PLE reads.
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
		allocBytes := max(((needRawBytes+(4<<20)-1)/(4<<20))*(4<<20), 4096)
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
		allocMapBytes := max(((needMapU32*4+65535)/65536)*65536, 4096)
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

// ReleaseCompactStages unmaps the reusable off-heap Prefill PLE staging buffers once idle.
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

// CompactPLESetResult holds off-heap staged raw 8-row PLE sets and compact [T*2] set indices.
type CompactPLESetResult struct {
	UniqRaw  []byte
	SetMap   []uint32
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

// ReadSetsCompactStaged executes the zero-heap-alloc Prefill PLE read path.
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
	return &CompactPLESetResult{UniqRaw: uRaw, SetMap: mIdx, UniqSets: nSets, stage: st}, nil
}

// ReadSetsCompact deduplicates 2-gram and 3-gram 8-row sets across a Prefill chunk.
func (p *PLEReader) ReadSetsCompact(keys2, keys3 []uint64, headSizes, headOffsets []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	uRaw, mIdx, uCnt, _, err := p.readSetsCompactCore(keys2, keys3, headSizes, headOffsets, false)
	return uRaw, mIdx, uCnt, err
}

func dedupSetKeysU32(keys []uint64, wantFreq bool) (uniq []uint64, idx []uint32, freq []uint32) {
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

func (p *PLEReader) allocCompactSetBuffers(needRawBytes, nTokens, nU2 int, idx2, idx3 []uint32, stagedCompactMap bool) ([]byte, []uint32, *pleCompactStage, error) {
	if stagedCompactMap {
		p.compactMu.Lock()
		slot := p.nextStage
		p.nextStage ^= 1
		p.compactMu.Unlock()
		stage := &p.compactStages[slot]
		if err := stage.acquire(needRawBytes, nTokens*2); err != nil {
			return nil, nil, nil, err
		}
		mapIdx := stage.mapU32[:nTokens*2]
		u2Base := uint32(nU2)
		for t := range nTokens {
			mapIdx[t*2] = idx2[t]
			mapIdx[t*2+1] = u2Base + idx3[t]
		}
		return stage.rawMmap[:needRawBytes], mapIdx, stage, nil
	}
	uniqRaw := make([]byte, needRawBytes)
	mapIdx := make([]uint32, nTokens*16)
	for t := range nTokens {
		b2 := idx2[t] * 8
		b3 := uint32(nU2+int(idx3[t])) * 8
		off := t * 16
		for h := range 8 {
			mapIdx[off+h] = b2 + uint32(h)
			mapIdx[off+8+h] = b3 + uint32(h)
		}
	}
	return uniqRaw, mapIdx, nil, nil
}

func iotaIndices(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

func collectMissIndices(missMask []uint8, nU2, nU3 int) (miss2List, miss3List []int) {
	miss2List = make([]int, 0, nU2/4+16)
	for i := range nU2 {
		if missMask[i] != 0 {
			miss2List = append(miss2List, i)
		}
	}
	miss3List = make([]int, 0, nU3/2+16)
	for i := range nU3 {
		if missMask[nU2+i] != 0 {
			miss3List = append(miss3List, i)
		}
	}
	return miss2List, miss3List
}

func (p *PLEReader) lookupCompactSetBatch(uniq2, uniq3 []uint64, uniqRaw []byte) (miss2List, miss3List []int) {
	nU2, nU3 := len(uniq2), len(uniq3)
	if p.slabCache == nil {
		return iotaIndices(nU2), iotaIndices(nU3)
	}
	totalSets := nU2 + nU3
	sb := int(p.rowBytes) * 8
	missMask := make([]uint8, totalSets)
	probeRange := func(start, end int) {
		for si := start; si < end; si++ {
			if si < nU2 {
				if !p.slabCache.pool2.lookupRLocked(uniq2[si], uniqRaw[si*sb:(si+1)*sb]) {
					missMask[si] = 1
				}
			} else if !p.slabCache.pool3.lookupRLocked(uniq3[si-nU2], uniqRaw[si*sb:(si+1)*sb]) {
				missMask[si] = 1
			}
		}
	}
	p.slabCache.mu.RLock()
	nW := min(runtime.GOMAXPROCS(0), 8)
	if totalSets < 1024 || nW <= 1 {
		probeRange(0, totalSets)
	} else {
		var wg sync.WaitGroup
		chunk := (totalSets + nW - 1) / nW
		for w := range nW {
			s := w * chunk
			if s >= totalSets {
				break
			}
			e := min(s+chunk, totalSets)
			wg.Go(func() { probeRange(s, e) })
		}
		wg.Wait()
	}
	p.slabCache.mu.RUnlock()
	return collectMissIndices(missMask, nU2, nU3)
}

type compactMissJobArgs struct {
	uniq2, uniq3 []uint64
	miss2, miss3 []int
	headSizes    []uint64
	headOffsets  []uint64
}

func (p *PLEReader) buildMissedSetJobs(a compactMissJobArgs) []pleRowReadJob {
	rb := int(p.rowBytes)
	sb := rb * 8
	nU2 := len(a.uniq2)
	jobs := make([]pleRowReadJob, 0, (len(a.miss2)+len(a.miss3))*8)
	for _, u := range a.miss2 {
		k := a.uniq2[u]
		setOff := uint32(u * sb)
		for h := range 8 {
			row := a.headOffsets[h] + (k % a.headSizes[h])
			jobs = append(jobs, pleRowReadJob{fileOff: p.baseOffset + row*p.rowBytes, dstOff: setOff + uint32(h*rb)})
		}
	}
	for _, u := range a.miss3 {
		k := a.uniq3[u]
		setOff := uint32((nU2 + u) * sb)
		for h := 8; h < 16; h++ {
			row := a.headOffsets[h] + (k % a.headSizes[h])
			jobs = append(jobs, pleRowReadJob{fileOff: p.baseOffset + row*p.rowBytes, dstOff: setOff + uint32((h-8)*rb)})
		}
	}
	return jobs
}

func (p *PLEReader) commitCompactMisses(a asyncPLEInsertArgs, stage *pleCompactStage) {
	if p.slabCache == nil {
		return
	}
	if len(a.miss2List)+len(a.miss3List) > 256 {
		if stage != nil {
			stage.addRef()
			a.onDone = func() { stage.release() }
		}
		p.slabCache.enqueueAsyncInsert(a)
		return
	}
	p.slabCache.mu.Lock()
	for _, u := range a.miss2List {
		p.slabCache.pool2.insertLocked(a.uniq2[u], a.uniqRaw[u*a.sb:(u+1)*a.sb], 0)
	}
	p.slabCache.insert3gBatchLocked(a.uniq3, a.freq3, a.miss3List, a.uniqRaw, a.nU2, a.sb)
	p.slabCache.mu.Unlock()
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
	sb := int(p.rowBytes) * 8
	uniq2, idx2, _ := dedupSetKeysU32(keys2, false)
	uniq3, idx3, freq3 := dedupSetKeysU32(keys3, true)
	nU2 := len(uniq2)
	uniqCount = (nU2 + len(uniq3)) * 8
	uniqRaw, mapIdx, stage, err = p.allocCompactSetBuffers((nU2+len(uniq3))*sb, T, nU2, idx2, idx3, stagedCompactMap)
	if err != nil {
		return nil, nil, 0, nil, err
	}
	miss2List, miss3List := p.lookupCompactSetBatch(uniq2, uniq3, uniqRaw)
	if len(miss2List)+len(miss3List) == 0 {
		return uniqRaw, mapIdx, uniqCount, stage, nil
	}
	jobs := p.buildMissedSetJobs(compactMissJobArgs{
		uniq2: uniq2, uniq3: uniq3, miss2: miss2List, miss3: miss3List,
		headSizes: headSizes, headOffsets: headOffsets,
	})
	p.compactMu.Lock()
	err = p.readRowJobsLocked(jobs, uniqRaw)
	p.compactMu.Unlock()
	if err != nil {
		if stage != nil {
			stage.release()
		}
		return nil, nil, 0, nil, err
	}
	p.commitCompactMisses(asyncPLEInsertArgs{
		uniq2: uniq2, uniq3: uniq3, freq3: freq3,
		miss2List: miss2List, miss3List: miss3List,
		uniqRaw: uniqRaw, nU2: nU2, sb: sb,
	}, stage)
	return uniqRaw, mapIdx, uniqCount, stage, nil
}
