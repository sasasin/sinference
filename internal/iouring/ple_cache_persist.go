package iouring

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

	// Build interleaved write plan: 9 x 2-gram, 11 x 3-gram (~45:55 ratio, empirically optimal for Ch0 hits!).
	type planItem struct {
		kind uint8 // 0 = 2g, 1 = 3g
		ent  persistEntry
	}
	plan := make([]planItem, 0, min(maxRecs, len(e2)+len(e3)))
	i2, i3 := 0, 0
	var cnt2, cnt3 uint64
	for len(plan) < maxRecs && (i2 < len(e2) || i3 < len(e3)) {
		for step := 0; step < 9 && len(plan) < maxRecs && i2 < len(e2); step++ {
			plan = append(plan, planItem{kind: 0, ent: e2[i2]})
			i2++
			cnt2++
		}
		for step := 0; step < 11 && len(plan) < maxRecs && i3 < len(e3); step++ {
			plan = append(plan, planItem{kind: 1, ent: e3[i3]})
			i3++
			cnt3++
		}
	}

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

	var hdr [plePersistHeaderSize]byte
	copy(hdr[0:4], plePersistMagic)
	binary.LittleEndian.PutUint32(hdr[4:8], plePersistVersion)
	binary.LittleEndian.PutUint32(hdr[8:12], meta.PLEType)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(meta.RowBytes))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(c.setBytes))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(recBytes))
	binary.LittleEndian.PutUint64(hdr[24:32], meta.PLEFileSize)
	binary.LittleEndian.PutUint64(hdr[32:40], meta.ConfigHash)
	binary.LittleEndian.PutUint64(hdr[40:48], cnt2)
	binary.LittleEndian.PutUint64(hdr[48:56], cnt3)

	if _, err = bw.Write(hdr[:]); err != nil {
		c.mu.RUnlock()
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}

	recBuf := make([]byte, recBytes)
	sb := c.setBytes
	for _, it := range plan {
		var s *pleSlab
		if it.kind == 0 {
			s = c.pool2.slabs[it.ent.slabID]
		} else {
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
		if _, err = bw.Write(recBuf); err != nil {
			c.mu.RUnlock()
			_ = f.Close()
			_ = os.Remove(tmpPath)
			return 0, 0, err
		}
		savedSets++
	}
	insNow := c.pool2.inserts + c.pool3.inserts
	c.mu.RUnlock()

	if err = bw.Flush(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	if err = f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	if err = f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	if err = os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return 0, 0, err
	}
	c.lastSaveIns.Store(insNow)
	bytesWritten = plePersistHeaderSize + int64(savedSets)*int64(recBytes)
	return savedSets, bytesWritten, nil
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

	f, direct, err := OpenDirect(path)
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

	// Read 4 KiB header
	nHdr, err := f.Read(buf[:plePersistHeaderSize])
	if err != nil && !errors.Is(err, io.EOF) {
		return 0, "", err
	}
	if nHdr < plePersistHeaderSize {
		return 0, "truncated_header", nil
	}
	if string(buf[0:4]) != plePersistMagic {
		return 0, "invalid_magic", nil
	}
	if v := binary.LittleEndian.Uint32(buf[4:8]); v != plePersistVersion {
		return 0, fmt.Sprintf("version_mismatch(%d!=%d)", v, plePersistVersion), nil
	}
	if pt := binary.LittleEndian.Uint32(buf[8:12]); pt != meta.PLEType {
		return 0, fmt.Sprintf("ple_type_mismatch(%d!=%d)", pt, meta.PLEType), nil
	}
	if rb := uint64(binary.LittleEndian.Uint32(buf[12:16])); rb != meta.RowBytes {
		return 0, fmt.Sprintf("row_bytes_mismatch(%d!=%d)", rb, meta.RowBytes), nil
	}
	if sb := int(binary.LittleEndian.Uint32(buf[16:20])); sb != c.setBytes {
		return 0, fmt.Sprintf("set_bytes_mismatch(%d!=%d)", sb, c.setBytes), nil
	}
	recBytes := int(binary.LittleEndian.Uint32(buf[20:24]))
	if recBytes != plePersistRecordBytes(c.setBytes) {
		return 0, fmt.Sprintf("record_bytes_mismatch(%d)", recBytes), nil
	}
	if fsz := binary.LittleEndian.Uint64(buf[24:32]); fsz != meta.PLEFileSize {
		return 0, fmt.Sprintf("ple_file_size_mismatch(%d!=%d)", fsz, meta.PLEFileSize), nil
	}
	if ch := binary.LittleEndian.Uint64(buf[32:40]); ch != meta.ConfigHash {
		return 0, "ple_config_hash_mismatch", nil
	}
	cnt2 := binary.LittleEndian.Uint64(buf[40:48])
	cnt3 := binary.LittleEndian.Uint64(buf[48:56])
	totalFileRecs := cnt2 + cnt3
	if totalFileRecs == 0 {
		return 0, "empty", nil
	}

	// Size pool slab limits within budgetBytes (and within pool maxSlabs) before streaming.
	maxBudgetSlabs := int(budgetBytes / PLESlabBytes)
	if maxBudgetSlabs < 1 {
		return 0, "insufficient_budget", nil
	}
	c.mu.Lock()
	maxTotalCap := c.pool2.maxSlabs + c.pool3.maxSlabs
	if maxBudgetSlabs > maxTotalCap {
		maxBudgetSlabs = maxTotalCap
	}
	// Raise limitSlabs to accommodate ONLY the actual records present in the file (capped by budgetBytes & maxSlabs),
	// preserving demand-driven growth so small persistent files never pre-unlock all slabs on large-RAM machines!
	fileSlabs2 := int((cnt2 + uint64(c.pool2.slotsPerSlab) - 1) / uint64(c.pool2.slotsPerSlab))
	fileSlabs3 := int((cnt3 + uint64(c.pool3.slotsPerSlab) - 1) / uint64(c.pool3.slotsPerSlab))
	want2 := (maxBudgetSlabs*45 + 99) / 100
	if cnt2 == 0 {
		want2 = 0
	} else if want2 < 1 {
		want2 = 1
	}
	if want2 > fileSlabs2 {
		want2 = fileSlabs2
	}
	if want2 > c.pool2.maxSlabs {
		want2 = c.pool2.maxSlabs
	}
	want3 := maxBudgetSlabs - want2
	if cnt3 == 0 {
		want3 = 0
	}
	if want3 > fileSlabs3 {
		want3 = fileSlabs3
	}
	if want3 > c.pool3.maxSlabs {
		want3 = c.pool3.maxSlabs
	}
	if want2 > c.pool2.limitSlabs {
		c.pool2.limitSlabs = want2
	}
	if want3 > c.pool3.limitSlabs {
		c.pool3.limitSlabs = want3
	}
	cap2Sets := c.pool2.limitSlabs * c.pool2.slotsPerSlab
	cap3Sets := c.pool3.limitSlabs * c.pool3.slotsPerSlab
	c.mu.Unlock()

	maxLoadSets := cap2Sets + cap3Sets
	if uint64(maxLoadSets) > totalFileRecs {
		maxLoadSets = int(totalFileRecs)
	}

	// Sequential O_DIRECT streaming loop with brief per-chunk write locks (zero inference stall!).
	_ = direct
	var carry []byte
	carry = make([]byte, 0, recBytes)
	loaded2, loaded3 := 0, 0
	sb := c.setBytes

	type stagedRec struct {
		key  uint64
		kind uint8
		raw  []byte
	}
	const commitChunk = 4096
	staged := make([]stagedRec, 0, commitChunk)
	rawPool := make([]byte, commitChunk*sb)

	flushStaged := func() {
		if len(staged) == 0 {
			return
		}
		c.mu.Lock()
		for _, r := range staged {
			if r.kind == 0 {
				if c.pool2.limitSlabs > 0 {
					c.pool2.insertLocked(r.key, r.raw, 1) // mark preloaded hot entry with ref=1
				}
			} else {
				if c.pool3.limitSlabs > 0 {
					c.pool3.insertLocked(r.key, r.raw, 1)
				}
			}
		}
		c.mu.Unlock()
		c.preloadedSets.Add(int64(len(staged)))
		staged = staged[:0]
	}

	for loadedSets < maxLoadSets {
		if cancel != nil && cancel.Load() {
			break
		}
		n, rErr := f.Read(buf)
		if n > 0 {
			data := buf[:n]
			pos := 0
			if len(carry) > 0 {
				need := recBytes - len(carry)
				if len(data) < need {
					carry = append(carry, data...)
					if rErr == io.EOF {
						break
					}
					continue
				}
				carry = append(carry, data[:need]...)
				pos = need
				key := binary.LittleEndian.Uint64(carry[0:8])
				kind := carry[8]
				if (kind == 0 && loaded2 < cap2Sets) || (kind == 1 && loaded3 < cap3Sets) {
					dst := rawPool[len(staged)*sb : (len(staged)+1)*sb]
					copy(dst, carry[16:16+sb])
					staged = append(staged, stagedRec{key: key, kind: kind, raw: dst})
					if kind == 0 {
						loaded2++
					} else {
						loaded3++
					}
					loadedSets++
					if len(staged) >= commitChunk {
						flushStaged()
					}
				}
				carry = carry[:0]
			}
			for pos+recBytes <= len(data) && loadedSets < maxLoadSets {
				rec := data[pos : pos+recBytes]
				pos += recBytes
				key := binary.LittleEndian.Uint64(rec[0:8])
				kind := rec[8]
				if (kind == 0 && loaded2 < cap2Sets) || (kind == 1 && loaded3 < cap3Sets) {
					dst := rawPool[len(staged)*sb : (len(staged)+1)*sb]
					copy(dst, rec[16:16+sb])
					staged = append(staged, stagedRec{key: key, kind: kind, raw: dst})
					if kind == 0 {
						loaded2++
					} else {
						loaded3++
					}
					loadedSets++
					if len(staged) >= commitChunk {
						flushStaged()
					}
				}
			}
			if pos < len(data) && loadedSets < maxLoadSets {
				carry = append(carry[:0], data[pos:]...)
			}
		}
		if rErr == io.EOF {
			break
		}
		if rErr != nil {
			flushStaged()
			return loadedSets, "", rErr
		}
	}
	flushStaged()
	c.mu.RLock()
	insNow := c.pool2.inserts + c.pool3.inserts
	c.mu.RUnlock()
	c.lastSaveIns.Store(insNow)
	return loadedSets, "", nil
}
