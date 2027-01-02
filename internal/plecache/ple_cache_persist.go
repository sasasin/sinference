package plecache

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync/atomic"
	"syscall"

	"github.com/sasasin/sinference-core/iouring"
)

const (
	plePersistMagic      = "PLEC"
	plePersistVersion    = uint32(1)
	plePersistHeaderSize = 4096 // 4 KiB aligned for O_DIRECT sequential streaming
)

// PLECacheMeta identifies the exact source PLE table so stale/mismatched persistent files are safely ignored.
type PLECacheMeta struct {
	PLEType     uint32
	RowBytes    uint64
	PLEFileSize uint64
	ConfigHash  uint64
}

// DefaultPLEPersistMaxMiB returns the empirically validated persistent cache file size ceiling:
// IQ4_NL 1 GiB (~87% cold-restart Ch0 8K hit rate, ~0.45s load), Q8_0 / BF16 2 GiB (~0.8s load).
func DefaultPLEPersistMaxMiB(rowBytes uint64) int {
	if rowBytes <= 100 {
		return 1024
	}
	return 2048
}

type persistEntry struct {
	key    uint64
	slabID uint8
	slot   uint32
	score  uint32 // higher = hotter (refCount in high bits, slab recency in low bits)
}

func plePersistRecordBytes(setBytes int) int {
	// key (8) + kind (1: 0=2g, 1=3g) + pad (7) + raw (setBytes), rounded up to 8-byte alignment
	return (16 + setBytes + 7) &^ 7
}

func (p *pleSlabPool) collectHotEntriesLocked() []persistEntry {
	if p == nil || len(p.order) == 0 {
		return nil
	}
	// Map slabID -> recency rank (0 = oldest, len-1 = newest)
	var rank [pleMaxPoolSlabs]uint32
	for idx, sid := range p.order {
		rank[sid] = uint32(idx + 1)
	}
	out := make([]persistEntry, 0, len(p.order)*p.slotsPerSlab/2)
	for _, sid := range p.order {
		s := p.slabs[sid]
		if s == nil {
			continue
		}
		r := rank[sid]
		for i := 0; i < s.used; i++ {
			k := s.slotKeys[i]
			b := &p.buckets[pleBucketHash(k, p.idxMask)]
			wantLoc := packPLELoc(s.gen, sid, uint32(i))
			for j := range 4 {
				if b.locs[j] == wantLoc && b.keys[j] == k {
					ref := (b.meta.Load() >> uint32(j*8)) & 0xFF
					out = append(out, persistEntry{
						key:    k,
						slabID: sid,
						slot:   uint32(i),
						score:  (ref << 16) | r,
					})
					break
				}
			}
		}
	}
	slices.SortFunc(out, func(a, b persistEntry) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		return 0
	})
	return out
}

type plePersistPlanItem struct {
	kind uint8 // 0 = 2g, 1 = 3g
	ent  persistEntry
}

// buildPLEPersistPlan interleaves 9 x 2-gram and 11 x 3-gram entries (~45:55 ratio, empirically optimal for Ch0 hits).
func buildPLEPersistPlan(e2, e3 []persistEntry, maxRecs int) (plan []plePersistPlanItem, cnt2, cnt3 uint64) {
	plan = make([]plePersistPlanItem, 0, min(maxRecs, len(e2)+len(e3)))
	i2, i3 := 0, 0
	for len(plan) < maxRecs && (i2 < len(e2) || i3 < len(e3)) {
		for step := 0; step < 9 && len(plan) < maxRecs && i2 < len(e2); step++ {
			plan = append(plan, plePersistPlanItem{kind: 0, ent: e2[i2]})
			i2++
			cnt2++
		}
		for step := 0; step < 11 && len(plan) < maxRecs && i3 < len(e3); step++ {
			plan = append(plan, plePersistPlanItem{kind: 1, ent: e3[i3]})
			i3++
			cnt3++
		}
	}
	return plan, cnt2, cnt3
}

func buildPLEPersistHeader(meta PLECacheMeta, setBytes, recBytes int, cnt2, cnt3 uint64) [plePersistHeaderSize]byte {
	var hdr [plePersistHeaderSize]byte
	copy(hdr[0:4], plePersistMagic)
	binary.LittleEndian.PutUint32(hdr[4:8], plePersistVersion)
	binary.LittleEndian.PutUint32(hdr[8:12], meta.PLEType)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(meta.RowBytes))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(setBytes))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(recBytes))
	binary.LittleEndian.PutUint64(hdr[24:32], meta.PLEFileSize)
	binary.LittleEndian.PutUint64(hdr[32:40], meta.ConfigHash)
	binary.LittleEndian.PutUint64(hdr[40:48], cnt2)
	binary.LittleEndian.PutUint64(hdr[48:56], cnt3)
	return hdr
}

func (c *PLESlabCache) writePLEPersistRecordsLocked(bw *bufio.Writer, plan []plePersistPlanItem, recBytes int) (int, error) {
	recBuf := make([]byte, recBytes)
	sb := c.setBytes
	saved := 0
	for _, it := range plan {
		s := c.pool2.slabs[it.ent.slabID]
		if it.kind != 0 {
			s = c.pool3.slabs[it.ent.slabID]
		}
		if s == nil || int(it.ent.slot) >= s.used {
			continue
		}
		clear(recBuf[:16])
		binary.LittleEndian.PutUint64(recBuf[0:8], it.ent.key)
		recBuf[8] = it.kind
		off := int(it.ent.slot) * sb
		copy(recBuf[16:16+sb], s.data[off:off+sb])
		if _, err := bw.Write(recBuf); err != nil {
			return saved, err
		}
		saved++
	}
	return saved, nil
}

func finalizePLEPersistFile(bw *bufio.Writer, f *os.File, tmpPath, path string) error {
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}

// SaveFile atomically persists hot 2-gram and 3-gram raw sets in an interleaved prefix-truncatable hotness order
// (45% 2-gram : 55% 3-gram) so future startups can load any prefix matching available SysRAM in <1s sequentially.
func (c *PLESlabCache) SaveFile(path string, maxMiB int, meta PLECacheMeta) (savedSets int, bytesWritten int64, err error) {
	if c == nil || path == "" {
		return 0, 0, nil
	}
	if maxMiB <= 0 {
		maxMiB = DefaultPLEPersistMaxMiB(meta.RowBytes)
	}
	recBytes := plePersistRecordBytes(c.setBytes)
	maxBytes := int64(maxMiB) << 20
	if maxBytes <= plePersistHeaderSize {
		return 0, 0, nil
	}
	maxRecs := int((maxBytes - plePersistHeaderSize) / int64(recBytes))
	if maxRecs <= 0 {
		return 0, 0, nil
	}

	c.WaitPendingInserts()
	c.mu.RLock()
	e2 := c.pool2.collectHotEntriesLocked()
	e3 := c.pool3.collectHotEntriesLocked()
	if len(e2) == 0 && len(e3) == 0 {
		c.mu.RUnlock()
		return 0, 0, nil
	}
	plan, cnt2, cnt3 := buildPLEPersistPlan(e2, e3, maxRecs)
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if mkErr := os.MkdirAll(dir, 0o755); mkErr != nil {
			c.mu.RUnlock()
			return 0, 0, mkErr
		}
	}
	tmpPath := path + ".tmp"
	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		c.mu.RUnlock()
		return 0, 0, err
	}
	bw := bufio.NewWriterSize(f, 4<<20)
	hdr := buildPLEPersistHeader(meta, c.setBytes, recBytes, cnt2, cnt3)
	if _, err = bw.Write(hdr[:]); err != nil {
		c.mu.RUnlock()
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	savedSets, err = c.writePLEPersistRecordsLocked(bw, plan, recBytes)
	insNow := c.pool2.inserts + c.pool3.inserts
	c.mu.RUnlock()
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	if err := finalizePLEPersistFile(bw, f, tmpPath, path); err != nil {
		return 0, 0, err
	}
	c.lastSaveIns.Store(insNow)
	return savedSets, plePersistHeaderSize + int64(savedSets)*int64(recBytes), nil
}

// InsertsSinceLastSave returns how many new sets were inserted into the cache since the last SaveFile.
func (c *PLESlabCache) InsertsSinceLastSave() int64 {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	ins := int64(0)
	if c.pool2 != nil {
		ins += c.pool2.inserts
	}
	if c.pool3 != nil {
		ins += c.pool3.inserts
	}
	c.mu.RUnlock()
	d := ins - c.lastSaveIns.Load()
	if d < 0 {
		return 0
	}
	return d
}

func validatePLEPersistHeader(buf []byte, setBytes int, meta PLECacheMeta) (recBytes int, cnt2, cnt3 uint64, skipReason string) {
	if len(buf) < plePersistHeaderSize {
		return 0, 0, 0, "truncated_header"
	}
	if string(buf[0:4]) != plePersistMagic {
		return 0, 0, 0, "invalid_magic"
	}
	if v := binary.LittleEndian.Uint32(buf[4:8]); v != plePersistVersion {
		return 0, 0, 0, fmt.Sprintf("version_mismatch(%d!=%d)", v, plePersistVersion)
	}
	if pt := binary.LittleEndian.Uint32(buf[8:12]); pt != meta.PLEType {
		return 0, 0, 0, fmt.Sprintf("ple_type_mismatch(%d!=%d)", pt, meta.PLEType)
	}
	if rb := uint64(binary.LittleEndian.Uint32(buf[12:16])); rb != meta.RowBytes {
		return 0, 0, 0, fmt.Sprintf("row_bytes_mismatch(%d!=%d)", rb, meta.RowBytes)
	}
	if sb := int(binary.LittleEndian.Uint32(buf[16:20])); sb != setBytes {
		return 0, 0, 0, fmt.Sprintf("set_bytes_mismatch(%d!=%d)", sb, setBytes)
	}
	recBytes = int(binary.LittleEndian.Uint32(buf[20:24]))
	if recBytes != plePersistRecordBytes(setBytes) {
		return 0, 0, 0, fmt.Sprintf("record_bytes_mismatch(%d)", recBytes)
	}
	if fsz := binary.LittleEndian.Uint64(buf[24:32]); fsz != meta.PLEFileSize {
		return 0, 0, 0, fmt.Sprintf("ple_file_size_mismatch(%d!=%d)", fsz, meta.PLEFileSize)
	}
	if ch := binary.LittleEndian.Uint64(buf[32:40]); ch != meta.ConfigHash {
		return 0, 0, 0, "ple_config_hash_mismatch"
	}
	cnt2 = binary.LittleEndian.Uint64(buf[40:48])
	cnt3 = binary.LittleEndian.Uint64(buf[48:56])
	if cnt2+cnt3 == 0 {
		return 0, 0, 0, "empty"
	}
	return recBytes, cnt2, cnt3, ""
}

func clampPoolLoadSlabs(want int, cnt uint64, slotsPerSlab, maxSlabs int) int {
	if cnt == 0 {
		return 0
	}
	fileSlabs := int((cnt + uint64(slotsPerSlab) - 1) / uint64(slotsPerSlab))
	return min(max(want, 1), fileSlabs, maxSlabs)
}

func (c *PLESlabCache) sizePoolsForLoad(budgetBytes int64, cnt2, cnt3 uint64) (cap2, cap3, maxLoadSets int, skipReason string) {
	maxBudgetSlabs := int(budgetBytes / PLESlabBytes)
	if maxBudgetSlabs < 1 {
		return 0, 0, 0, "insufficient_budget"
	}
	c.mu.Lock()
	maxBudgetSlabs = min(maxBudgetSlabs, c.pool2.maxSlabs+c.pool3.maxSlabs)
	want2 := clampPoolLoadSlabs((maxBudgetSlabs*45+99)/100, cnt2, c.pool2.slotsPerSlab, c.pool2.maxSlabs)
	want3 := min(maxBudgetSlabs-want2, c.pool3.maxSlabs)
	if cnt3 == 0 {
		want3 = 0
	} else {
		fileSlabs3 := int((cnt3 + uint64(c.pool3.slotsPerSlab) - 1) / uint64(c.pool3.slotsPerSlab))
		want3 = min(want3, fileSlabs3)
	}
	c.pool2.limitSlabs = max(c.pool2.limitSlabs, want2)
	c.pool3.limitSlabs = max(c.pool3.limitSlabs, want3)
	cap2 = c.pool2.limitSlabs * c.pool2.slotsPerSlab
	cap3 = c.pool3.limitSlabs * c.pool3.slotsPerSlab
	c.mu.Unlock()
	maxLoadSets = min(cap2+cap3, int(cnt2+cnt3))
	return cap2, cap3, maxLoadSets, ""
}

type pleStagedRec struct {
	key  uint64
	kind uint8
	raw  []byte
}

type pleLoadStager struct {
	c           *PLESlabCache
	sb          int
	recBytes    int
	cap2        int
	cap3        int
	maxLoadSets int
	loaded2     int
	loaded3     int
	loadedSets  int
	staged      []pleStagedRec
	rawPool     []byte
	carry       []byte
}

const plePersistCommitChunk = 4096

func (st *pleLoadStager) flush() {
	if len(st.staged) == 0 {
		return
	}
	st.c.mu.Lock()
	for _, r := range st.staged {
		if r.kind == 0 {
			if st.c.pool2.limitSlabs > 0 {
				st.c.pool2.insertLocked(r.key, r.raw, 1) // mark preloaded hot entry with ref=1
			}
		} else if st.c.pool3.limitSlabs > 0 {
			st.c.pool3.insertLocked(r.key, r.raw, 1)
		}
	}
	st.c.mu.Unlock()
	st.c.preloadedSets.Add(int64(len(st.staged)))
	st.staged = st.staged[:0]
}

func (st *pleLoadStager) consumeRecord(rec []byte) {
	key := binary.LittleEndian.Uint64(rec[0:8])
	kind := rec[8]
	ok2 := kind == 0 && st.loaded2 < st.cap2
	ok3 := kind == 1 && st.loaded3 < st.cap3
	if !ok2 && !ok3 {
		return
	}
	dst := st.rawPool[len(st.staged)*st.sb : (len(st.staged)+1)*st.sb]
	copy(dst, rec[16:16+st.sb])
	st.staged = append(st.staged, pleStagedRec{key: key, kind: kind, raw: dst})
	if ok2 {
		st.loaded2++
	} else {
		st.loaded3++
	}
	st.loadedSets++
	if len(st.staged) >= plePersistCommitChunk {
		st.flush()
	}
}

func (st *pleLoadStager) consumeChunk(data []byte) {
	pos := 0
	if len(st.carry) > 0 {
		need := st.recBytes - len(st.carry)
		if len(data) < need {
			st.carry = append(st.carry, data...)
			return
		}
		st.carry = append(st.carry, data[:need]...)
		pos = need
		st.consumeRecord(st.carry)
		st.carry = st.carry[:0]
	}
	for pos+st.recBytes <= len(data) && st.loadedSets < st.maxLoadSets {
		st.consumeRecord(data[pos : pos+st.recBytes])
		pos += st.recBytes
	}
	if pos < len(data) && st.loadedSets < st.maxLoadSets {
		st.carry = append(st.carry[:0], data[pos:]...)
	}
}

// LoadFile sequentially streams up to budgetBytes of a persistent PLEC file (using O_DIRECT when supported
// to avoid polluting the OS page cache) and populates pool2/pool3 in chunks without blocking inference.
// If the header does not match meta, returns (0, reason, nil) so startup safely falls back to an empty cache.
func (c *PLESlabCache) LoadFile(path string, budgetBytes int64, meta PLECacheMeta, cancel *atomic.Bool) (loadedSets int, skipReason string, err error) {
	if c == nil || path == "" || budgetBytes <= 0 {
		if c != nil {
			c.preloadDone.Store(true)
		}
		return 0, "", nil
	}
	defer c.preloadDone.Store(true)

	f, _, err := iouring.OpenDirect(path)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, "not_found", nil
		}
		return 0, "", err
	}
	defer func() { _ = f.Close() }()

	// Allocate 4 MiB page-aligned off-heap read buffer for O_DIRECT sequential streaming.
	const bufBytes = 4 << 20
	buf, err := syscall.Mmap(-1, 0, bufBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return 0, "", err
	}
	defer func() { _ = syscall.Munmap(buf) }()

	nHdr, err := f.Read(buf[:plePersistHeaderSize])
	if err != nil && !errors.Is(err, io.EOF) {
		return 0, "", err
	}
	recBytes, cnt2, cnt3, skipReason := validatePLEPersistHeader(buf[:nHdr], c.setBytes, meta)
	if skipReason != "" {
		return 0, skipReason, nil
	}
	cap2, cap3, maxLoadSets, skipReason := c.sizePoolsForLoad(budgetBytes, cnt2, cnt3)
	if skipReason != "" {
		return 0, skipReason, nil
	}

	st := pleLoadStager{
		c: c, sb: c.setBytes, recBytes: recBytes,
		cap2: cap2, cap3: cap3, maxLoadSets: maxLoadSets,
		staged:  make([]pleStagedRec, 0, plePersistCommitChunk),
		rawPool: make([]byte, plePersistCommitChunk*c.setBytes),
		carry:   make([]byte, 0, recBytes),
	}
	for st.loadedSets < maxLoadSets {
		if cancel != nil && cancel.Load() {
			break
		}
		n, rErr := f.Read(buf)
		if n > 0 {
			st.consumeChunk(buf[:n])
		}
		if rErr == io.EOF {
			break
		}
		if rErr != nil {
			st.flush()
			return st.loadedSets, "", rErr
		}
	}
	st.flush()
	c.mu.RLock()
	insNow := c.pool2.inserts + c.pool3.inserts
	c.mu.RUnlock()
	c.lastSaveIns.Store(insNow)
	return st.loadedSets, "", nil
}
