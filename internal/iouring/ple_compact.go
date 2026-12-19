package iouring

import (
	"fmt"
	"slices"
	"sync"
	"syscall"
)

const (
	pleCompactWorkers = 8
	pleCompactBatchSz = 256
	pleCacheEntries   = 1 << 18 // 262,144 hot PLE rows (~80 MiB off-heap for BF16 320B rows, ~22.5 MiB for IQ4_NL)
	pleCacheMask      = pleCacheEntries - 1
)

func (p *PLEReader) ensureHotCache() {
	if p.cacheKeys != nil || p.rowBytes == 0 || p.rowBytes > 512 {
		return
	}
	dataBytes := int(pleCacheEntries * p.rowBytes)
	aligned := (dataBytes + 4095) &^ 4095
	raw, err := syscall.Mmap(-1, 0, aligned, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return
	}
	p.cacheRaw = raw
	p.cacheData = raw[:dataBytes]
	p.cacheKeys = make([]uint64, pleCacheEntries)
}

func pleCacheSlot(row uint64) uint64 {
	h := (row ^ (row >> 30)) * 0xbf58476d1ce4e5b9
	return (h ^ (h >> 27)) & pleCacheMask
}

func (p *PLEReader) ensureCompactPool() error {
	if len(p.compactWorkers) == pleCompactWorkers {
		return nil
	}
	workers := make([]compactWorker, 0, pleCompactWorkers)
	for i := 0; i < pleCompactWorkers; i++ {
		ring, err := NewRing(pleCompactBatchSz)
		if err != nil {
			for j := range workers {
				_ = syscall.Munmap(workers[j].bounce)
				workers[j].ring.Close()
			}
			return err
		}
		bounce, err := syscall.Mmap(-1, 0, pleCompactBatchSz*8192, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if err != nil {
			ring.Close()
			for j := range workers {
				_ = syscall.Munmap(workers[j].bounce)
				workers[j].ring.Close()
			}
			return fmt.Errorf("mmap bounce: %w", err)
		}
		workers = append(workers, compactWorker{ring: ring, bounce: bounce})
	}
	p.compactWorkers = workers
	return nil
}

// ReadRowsCompact deduplicates identical row IDs across a large Prefill chunk (e.g. 16K x 16 = 262,144 rows),
// coalesces rows sharing the same 4 KiB NVMe page, reads unique pages in parallel across persistent O_DIRECT
// io_uring rings, and returns the compact raw byte buffer (rowBytes/unique row: 90 B IQ4_NL, 170 B Q8_0, or
// 320 B BF16) + uint32 lookup table mapIdx[len(rows)] for zero-CPU-dequant GPU PLEDecode.
func (p *PLEReader) ReadRowsCompact(rows []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	if len(rows) == 0 {
		return nil, nil, 0, nil
	}

	// Open-addressing hash table for fast zero-pointer-GC row deduplication.
	capHT := 64
	for capHT < len(rows)*2 {
		capHT <<= 1
	}
	mask := uint64(capHT - 1)
	htKeys := make([]uint64, capHT)
	htVals := make([]uint32, capHT) // 0 = empty, else uniqIdx+1
	uniqRows := make([]uint64, 0, len(rows)/2+16)
	mapIdx = make([]uint32, len(rows))

	for i, r := range rows {
		// SplitMix64-style finalizer for uniform distribution across sequential/hashed row IDs.
		h := (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9
		slot := (h ^ (h >> 27)) & mask
		for {
			v := htVals[slot]
			if v == 0 {
				uidx := uint32(len(uniqRows))
				htKeys[slot] = r
				htVals[slot] = uidx + 1
				uniqRows = append(uniqRows, r)
				mapIdx[i] = uidx
				break
			}
			if htKeys[slot] == r {
				mapIdx[i] = v - 1
				break
			}
			slot = (slot + 1) & mask
		}
	}

	uniqCount = len(uniqRows)
	rb := int(p.rowBytes)
	uniqRaw = make([]byte, uniqCount*rb)

	p.compactMu.Lock()
	defer p.compactMu.Unlock()
	p.ensureHotCache()

	type rowJob struct {
		fileOff uint64
		rowID   uint64
		uniqIdx uint32
	}
	var jobs []rowJob
	if p.cacheKeys != nil {
		jobs = make([]rowJob, 0, uniqCount)
		for i, r := range uniqRows {
			slot := pleCacheSlot(r)
			if p.cacheKeys[slot] == r+1 {
				cOff := int(slot) * rb
				copy(uniqRaw[i*rb:(i+1)*rb], p.cacheData[cOff:cOff+rb])
			} else {
				jobs = append(jobs, rowJob{
					fileOff: p.baseOffset + r*p.rowBytes,
					rowID:   r,
					uniqIdx: uint32(i),
				})
			}
		}
		if len(jobs) == 0 {
			return uniqRaw, mapIdx, uniqCount, nil
		}
	} else {
		jobs = make([]rowJob, uniqCount)
		for i, r := range uniqRows {
			jobs[i] = rowJob{
				fileOff: p.baseOffset + r*p.rowBytes,
				rowID:   r,
				uniqIdx: uint32(i),
			}
		}
	}

	missCount := len(jobs)
	// For small miss batches (<= 512 unique missed rows), use the existing ring directly with zero pool overhead.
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
			if err := p.ring.ReadBatch(reqs); err != nil {
				return nil, nil, 0, err
			}
			for i := 0; i < cnt; i++ {
				jb := jobs[base+i]
				u := int(jb.uniqIdx)
				src := p.bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
				copy(uniqRaw[u*rb:(u+1)*rb], src)
				if p.cacheKeys != nil {
					cSlot := pleCacheSlot(jb.rowID)
					cOff := int(cSlot) * rb
					copy(p.cacheData[cOff:cOff+rb], src)
					p.cacheKeys[cSlot] = jb.rowID + 1
				}
			}
		}
		return uniqRaw, mapIdx, uniqCount, nil
	}

	// Sort missed unique rows by file offset so multiple rows falling into the same 4 KiB page share ONE O_DIRECT I/O
	// and NVMe receives ascending LBA order per worker.
	slices.SortFunc(jobs, func(a, b rowJob) int {
		if a.fileOff < b.fileOff {
			return -1
		}
		if a.fileOff > b.fileOff {
			return 1
		}
		return 0
	})

	// Coalesce sorted jobs into minimal 4 KiB / 8 KiB O_DIRECT page reads.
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
			// Extend 4 KiB -> 8 KiB if next row starts inside this 4 KiB page and fits within 8 KiB.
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

	if err := p.ensureCompactPool(); err != nil {
		return nil, nil, 0, err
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
						u := int(jb.uniqIdx)
						copy(uniqRaw[u*rb:(u+1)*rb], cw.bounce[slotBase+subOff:slotBase+subOff+rb])
					}
				}
			}
		}(w, start, endAll)
	}
	wg.Wait()
	for _, e := range errs {
		if e != nil {
			return nil, nil, 0, e
		}
	}
	if p.cacheKeys != nil {
		for _, jb := range jobs {
			u := int(jb.uniqIdx)
			cSlot := pleCacheSlot(jb.rowID)
			cOff := int(cSlot) * rb
			copy(p.cacheData[cOff:cOff+rb], uniqRaw[u*rb:(u+1)*rb])
			p.cacheKeys[cSlot] = jb.rowID + 1
		}
	}
	return uniqRaw, mapIdx, uniqCount, nil
}
