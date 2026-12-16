package iouring

import (
	"fmt"
	"sync"
	"syscall"
)

// ReadRowsCompact deduplicates identical row IDs across a large Prefill chunk (e.g. 18K x 16 = 294,912 rows),
// reads only the unique rows in parallel across 4 independent O_DIRECT io_uring rings (up to 1,024 in-flight I/Os),
// and returns the compact raw byte buffer (rowBytes/unique row: 90 B IQ4_NL, 170 B Q8_0, or 320 B BF16) + uint32 lookup table mapIdx[len(rows)]
// for zero-CPU-dequant compact PCIe transfer -> GPU PLEDecode{IQ4NL,Q8_0,BF16}Shader (Section 5.3 #4)!
func (p *PLEReader) ReadRowsCompact(rows []uint64) (uniqRaw []byte, mapIdx []uint32, uniqCount int, err error) {
	if len(rows) == 0 {
		return nil, nil, 0, nil
	}
	uniqMap := make(map[uint64]uint32, len(rows)/2+16)
	uniqRows := make([]uint64, 0, len(rows)/2+16)
	mapIdx = make([]uint32, len(rows))
	for i, r := range rows {
		if idx, ok := uniqMap[r]; ok {
			mapIdx[i] = idx
		} else {
			idx = uint32(len(uniqRows))
			uniqMap[r] = idx
			uniqRows = append(uniqRows, r)
			mapIdx[i] = idx
		}
	}

	uniqCount = len(uniqRows)
	rb := int(p.rowBytes)
	uniqRaw = make([]byte, uniqCount*rb)

	// For small batches (<= 512 unique rows), use the existing ring directly with zero setup overhead.
	if uniqCount <= 512 {
		fd := int(p.file.Fd())
		for base := 0; base < uniqCount; base += p.maxBatch {
			end := base + p.maxBatch
			if end > uniqCount {
				end = uniqCount
			}
			cnt := end - base
			reqs := make([]ReadReq, cnt)
			subOffs := make([]int, cnt)
			for i := 0; i < cnt; i++ {
				fileOff := p.baseOffset + uniqRows[base+i]*p.rowBytes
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
				src := p.bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
				copy(uniqRaw[(base+i)*rb:(base+i+1)*rb], src)
			}
		}
		return uniqRaw, mapIdx, uniqCount, nil
	}

	// Parallel 4-worker io_uring O_DIRECT (256-deep each -> 1,024 in-flight NVMe queue depth!)
	const nWorkers = 4
	const batchSz = 256
	fd := int(p.file.Fd())

	var wg sync.WaitGroup
	errs := make([]error, nWorkers)
	chunkPerWorker := (uniqCount + nWorkers - 1) / nWorkers

	for w := 0; w < nWorkers; w++ {
		start := w * chunkPerWorker
		if start >= uniqCount {
			continue
		}
		endAll := start + chunkPerWorker
		if endAll > uniqCount {
			endAll = uniqCount
		}
		wg.Add(1)
		go func(wid, s, e int) {
			defer wg.Done()
			ring, rErr := NewRing(batchSz)
			if rErr != nil {
				errs[wid] = rErr
				return
			}
			defer ring.Close()
			bounce, mErr := syscall.Mmap(-1, 0, batchSz*8192, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
			if mErr != nil {
				errs[wid] = fmt.Errorf("mmap bounce: %w", mErr)
				return
			}
			defer syscall.Munmap(bounce)

			reqs := make([]ReadReq, batchSz)
			subOffs := make([]int, batchSz)
			for base := s; base < e; base += batchSz {
				end := base + batchSz
				if end > e {
					end = e
				}
				cnt := end - base
				for i := 0; i < cnt; i++ {
					fileOff := p.baseOffset + uniqRows[base+i]*p.rowBytes
					alignedOff := fileOff &^ 4095
					subOff := int(fileOff - alignedOff)
					readLen := 4096
					if subOff+rb > 4096 {
						readLen = 8192
					}
					slot := bounce[i*8192 : i*8192+readLen]
					reqs[i] = ReadReq{FD: fd, Offset: alignedOff, Buf: slot}
					subOffs[i] = subOff
				}
				if bErr := ring.ReadBatch(reqs[:cnt]); bErr != nil {
					errs[wid] = bErr
					return
				}
				for i := 0; i < cnt; i++ {
					src := bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
					copy(uniqRaw[(base+i)*rb:(base+i+1)*rb], src)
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
	return uniqRaw, mapIdx, uniqCount, nil
}
