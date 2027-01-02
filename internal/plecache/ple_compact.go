package plecache

import (
	"fmt"
	"slices"
	"sync"
	"syscall"

	"github.com/sasasin/sinference-core/iouring"
)

const (
	pleCompactWorkers = 8
	pleCompactBatchSz = 256
	pleCacheEntries   = 1 << 18 // 262,144 hot PLE rows (~80 MiB off-heap for BF16 320B rows, ~22.5 MiB for IQ4_NL)
	pleCacheMask      = pleCacheEntries - 1
)

type pleRowReadJob struct {
	fileOff uint64
	dstOff  uint32
	rowID   uint64
}

type plePageRead struct {
	alignedOff uint64
	readLen    uint32
	jobStart   uint32
	jobEnd     uint32
}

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
	for range pleCompactWorkers {
		ring, err := iouring.NewRing(pleCompactBatchSz)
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

func dedupRowIDs(rows []uint64) (uniqRows []uint64, mapIdx []uint32) {
	capHT := 64
	for capHT < len(rows)*2 {
		capHT <<= 1
	}
	mask := uint64(capHT - 1)
	htKeys := make([]uint64, capHT)
	htVals := make([]uint32, capHT) // 0 = empty, else uniqIdx+1
	uniqRows = make([]uint64, 0, len(rows)/2+16)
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
	return uniqRows, mapIdx
}

func (p *PLEReader) collectHotCacheMissJobs(uniqRows []uint64, uniqRaw []byte) []pleRowReadJob {
	rb := int(p.rowBytes)
	if p.cacheKeys == nil {
		jobs := make([]pleRowReadJob, len(uniqRows))
		for i, r := range uniqRows {
			jobs[i] = pleRowReadJob{fileOff: p.baseOffset + r*p.rowBytes, dstOff: uint32(i * rb), rowID: r}
		}
		return jobs
	}
	jobs := make([]pleRowReadJob, 0, len(uniqRows))
	for i, r := range uniqRows {
		slot := pleCacheSlot(r)
		if p.cacheKeys[slot] == r+1 {
			cOff := int(slot) * rb
			copy(uniqRaw[i*rb:(i+1)*rb], p.cacheData[cOff:cOff+rb])
			continue
		}
		jobs = append(jobs, pleRowReadJob{fileOff: p.baseOffset + r*p.rowBytes, dstOff: uint32(i * rb), rowID: r})
	}
	return jobs
}

func (p *PLEReader) fillHotCacheFromJobs(jobs []pleRowReadJob, uniqRaw []byte) {
	if p.cacheKeys == nil {
		return
	}
	rb := int(p.rowBytes)
	for _, jb := range jobs {
		cSlot := pleCacheSlot(jb.rowID)
		cOff := int(cSlot) * rb
		copy(p.cacheData[cOff:cOff+rb], uniqRaw[jb.dstOff:int(jb.dstOff)+rb])
		p.cacheKeys[cSlot] = jb.rowID + 1
	}
}

func coalescePLEReads(jobs []pleRowReadJob, rowBytes uint64) []plePageRead {
	slices.SortFunc(jobs, func(a, b pleRowReadJob) int {
		if a.fileOff < b.fileOff {
			return -1
		}
		if a.fileOff > b.fileOff {
			return 1
		}
		return 0
	})
	reads := make([]plePageRead, 0, len(jobs))
	for i := 0; i < len(jobs); {
		off := jobs[i].fileOff
		aligned := off &^ 4095
		readLen := uint64(4096)
		if off+rowBytes > aligned+4096 {
			readLen = 8192
		}
		j := i + 1
		for j < len(jobs) {
			nextOff := jobs[j].fileOff
			if nextOff+rowBytes <= aligned+readLen {
				j++
				continue
			}
			// Extend 4 KiB -> 8 KiB if next row starts inside this 4 KiB page and fits within 8 KiB.
			if readLen == 4096 && nextOff < aligned+4096 && nextOff+rowBytes <= aligned+8192 {
				readLen = 8192
				j++
				continue
			}
			break
		}
		reads = append(reads, plePageRead{alignedOff: aligned, readLen: uint32(readLen), jobStart: uint32(i), jobEnd: uint32(j)})
		i = j
	}
	return reads
}

// readRowJobsSmallLocked reads <= 512 jobs using the reader's primary io_uring ring. Caller holds p.compactMu.
func (p *PLEReader) readRowJobsSmallLocked(jobs []pleRowReadJob, dst []byte) error {
	rb := int(p.rowBytes)
	fd := int(p.file.Fd())
	for base := 0; base < len(jobs); base += p.maxBatch {
		end := min(base+p.maxBatch, len(jobs))
		cnt := end - base
		reqs := make([]iouring.ReadReq, cnt)
		subOffs := make([]int, cnt)
		for i := range cnt {
			fileOff := jobs[base+i].fileOff
			alignedOff := fileOff &^ 4095
			subOff := int(fileOff - alignedOff)
			readLen := 4096
			if subOff+rb > 4096 {
				readLen = 8192
			}
			reqs[i] = iouring.ReadReq{FD: fd, Offset: alignedOff, Buf: p.bounce[i*8192 : i*8192+readLen]}
			subOffs[i] = subOff
		}
		if err := p.ring.ReadBatch(reqs); err != nil {
			return err
		}
		for i := range cnt {
			jb := jobs[base+i]
			src := p.bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
			copy(dst[jb.dstOff:int(jb.dstOff)+rb], src)
		}
	}
	return nil
}

// readRowJobsParallelLocked coalesces jobs by 4 KiB/8 KiB page and reads in parallel via compactWorkers. Caller holds p.compactMu.
func (p *PLEReader) readRowJobsParallelLocked(jobs []pleRowReadJob, dst []byte) error {
	reads := coalescePLEReads(jobs, p.rowBytes)
	if err := p.ensureCompactPool(); err != nil {
		return err
	}
	nReads := len(reads)
	nWorkers := min(nReads, pleCompactWorkers)
	fd := int(p.file.Fd())
	rb := int(p.rowBytes)
	errs := make([]error, nWorkers)
	chunkPerWorker := (nReads + nWorkers - 1) / nWorkers
	var wg sync.WaitGroup
	for w := range nWorkers {
		start := w * chunkPerWorker
		if start >= nReads {
			continue
		}
		endAll := min(start+chunkPerWorker, nReads)
		wg.Add(1)
		go func(wid, s, e int) {
			defer wg.Done()
			errs[wid] = p.runCompactWorkerRange(&p.compactWorkers[wid], fd, rb, jobs, reads[s:e], dst)
		}(w, start, endAll)
	}
	wg.Wait()
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

func (p *PLEReader) runCompactWorkerRange(cw *compactWorker, fd, rb int, jobs []pleRowReadJob, reads []plePageRead, dst []byte) error {
	reqs := make([]iouring.ReadReq, pleCompactBatchSz)
	for base := 0; base < len(reads); base += pleCompactBatchSz {
		end := min(base+pleCompactBatchSz, len(reads))
		cnt := end - base
		for i := range cnt {
			pr := reads[base+i]
			reqs[i] = iouring.ReadReq{FD: fd, Offset: pr.alignedOff, Buf: cw.bounce[i*8192 : i*8192+int(pr.readLen)]}
		}
		if err := cw.ring.ReadBatch(reqs[:cnt]); err != nil {
			return err
		}
		for i := range cnt {
			pr := reads[base+i]
			slotBase := i * 8192
			for ji := pr.jobStart; ji < pr.jobEnd; ji++ {
				jb := jobs[ji]
				subOff := int(jb.fileOff - pr.alignedOff)
				copy(dst[jb.dstOff:int(jb.dstOff)+rb], cw.bounce[slotBase+subOff:slotBase+subOff+rb])
			}
		}
	}
	return nil
}

func (p *PLEReader) readRowJobsLocked(jobs []pleRowReadJob, dst []byte) error {
	if len(jobs) <= 512 {
		return p.readRowJobsSmallLocked(jobs, dst)
	}
	return p.readRowJobsParallelLocked(jobs, dst)
}

// ReadRowsCompact deduplicates identical row IDs across a large Prefill chunk (e.g. 16K x 16 = 262,144 rows),
// coalesces rows sharing the same 4 KiB NVMe page, reads unique pages in parallel across persistent O_DIRECT
// io_uring rings, and returns the compact raw byte buffer (rowBytes/unique row: 90 B IQ4_NL, 170 B Q8_0, or
// 320 B BF16) + uint32 lookup table mapIdx[len(rows)] for zero-CPU-dequant GPU PLEDecode.
func (p *PLEReader) ReadRowsCompact(rows []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	if len(rows) == 0 {
		return nil, nil, 0, nil
	}
	uniqRows, mapIdx := dedupRowIDs(rows)
	uniqCount = len(uniqRows)
	uniqRaw = make([]byte, uniqCount*int(p.rowBytes))

	p.compactMu.Lock()
	defer p.compactMu.Unlock()
	p.ensureHotCache()

	jobs := p.collectHotCacheMissJobs(uniqRows, uniqRaw)
	if len(jobs) == 0 {
		return uniqRaw, mapIdx, uniqCount, nil
	}
	if err := p.readRowJobsLocked(jobs, uniqRaw); err != nil {
		return nil, nil, 0, err
	}
	p.fillHotCacheFromJobs(jobs, uniqRaw)
	return uniqRaw, mapIdx, uniqCount, nil
}
