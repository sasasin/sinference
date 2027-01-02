package plecache

import (
	"os"
	"sync"
	"syscall"

	"github.com/sasasin/sinference-core/iouring"
)

type compactWorker struct {
	ring   *iouring.Ring
	bounce []byte
}

// PLEReader performs batched, deduplicated O_DIRECT io_uring reads from a PLE GGUF (per_layer_token_embd.weight).
type PLEReader struct {
	file       *os.File
	direct     bool
	baseOffset uint64
	rowBytes   uint64
	ring       *iouring.Ring
	bounce     []byte // off-heap 4 KiB-aligned bounce buffer (maxBatch * 8192 B to cover row crossing 4K boundary)
	maxBatch   int

	compactMu      sync.Mutex
	compactWorkers []compactWorker

	// Lightweight off-heap direct-mapped hot PLE row cache (legacy ReadRowsCompact path; freed on Close).
	cacheKeys []uint64 // [pleCacheEntries] stores rowID+1 (0 = empty)
	cacheData []byte   // off-heap anonymous mmap [pleCacheEntries * rowBytes]
	cacheRaw  []byte   // backing mmap slice for Munmap on Close

	// 128 MiB independent slab + 64-byte 4-way set-associative PLE hot cache (ReadSets / ReadSetsCompact).
	slabCache *PLESlabCache

	// 2-slot reusable off-heap anonymous mmap staging buffers for Prefill ReadSetsCompactStaged
	// (eliminates 50-94 MiB/chunk Go heap allocations & bounds async insert memory).
	compactStages [2]pleCompactStage
	nextStage     int
}

// SetSlabCache attaches (or detaches) a dynamic 128 MiB slab PLE hot cache.
func (p *PLEReader) SetSlabCache(sc *PLESlabCache) {
	if p == nil {
		return
	}
	p.compactMu.Lock()
	if p.slabCache != nil && p.slabCache != sc {
		p.slabCache.Close()
	}
	p.slabCache = sc
	p.compactMu.Unlock()
}

// SlabCache returns the attached PLESlabCache (nil if disabled).
func (p *PLEReader) SlabCache() *PLESlabCache {
	if p == nil {
		return nil
	}
	return p.slabCache
}

func NewPLEReader(plePath string, baseOffset uint64, rowBytes uint64, maxBatch int) (*PLEReader, error) {
	if maxBatch < 32 {
		maxBatch = 32
	}
	f, direct, err := iouring.OpenDirect(plePath)
	if err != nil {
		return nil, err
	}
	ring, err := iouring.NewRing(256)
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	// Each row (90 B IQ4_NL / 170 B Q8_0 / 320 B BF16) can span at most 2 x 4KiB pages -> 8 KiB per slot
	bounce, err := syscall.Mmap(-1, 0, maxBatch*8192, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		ring.Close()
		_ = f.Close()
		return nil, err
	}
	return &PLEReader{
		file:       f,
		direct:     direct,
		baseOffset: baseOffset,
		rowBytes:   rowBytes,
		ring:       ring,
		bounce:     bounce,
		maxBatch:   maxBatch,
	}, nil
}

func (p *PLEReader) Close() {
	if p == nil {
		return
	}
	p.compactMu.Lock()
	for i := range p.compactWorkers {
		if p.compactWorkers[i].bounce != nil {
			_ = syscall.Munmap(p.compactWorkers[i].bounce)
			p.compactWorkers[i].bounce = nil
		}
		if p.compactWorkers[i].ring != nil {
			p.compactWorkers[i].ring.Close()
			p.compactWorkers[i].ring = nil
		}
	}
	p.compactWorkers = nil
	if p.cacheRaw != nil {
		_ = syscall.Munmap(p.cacheRaw)
		p.cacheRaw = nil
		p.cacheData = nil
		p.cacheKeys = nil
	}
	if p.slabCache != nil {
		p.slabCache.Close()
		p.slabCache = nil
	}
	for i := range p.compactStages {
		p.compactStages[i].free()
	}
	p.compactMu.Unlock()
	if p.bounce != nil {
		_ = syscall.Munmap(p.bounce)
		p.bounce = nil
	}
	if p.ring != nil {
		p.ring.Close()
		p.ring = nil
	}
	if p.file != nil {
		_ = p.file.Close()
		p.file = nil
	}
}

func (p *PLEReader) IsDirect() bool {
	return p.direct
}

// ReadRows reads len(rows) raw rows (each rowBytes bytes) into dst (len >= len(rows)*rowBytes),
// deduplicating identical row IDs within the batch!
func (p *PLEReader) ReadRows(rows []uint64, dst []byte) error {
	if len(rows) == 0 {
		return nil
	}
	// Deduplicate unique rows within the batch
	uniqMap := make(map[uint64]int, len(rows))
	uniqRows := make([]uint64, 0, len(rows))
	mapIdx := make([]int, len(rows))
	for i, r := range rows {
		if idx, ok := uniqMap[r]; ok {
			mapIdx[i] = idx
		} else {
			idx = len(uniqRows)
			uniqMap[r] = idx
			uniqRows = append(uniqRows, r)
			mapIdx[i] = idx
		}
	}

	fd := int(p.file.Fd())
	rb := int(p.rowBytes)
	uniqData := make([]byte, len(uniqRows)*rb)

	for base := 0; base < len(uniqRows); base += p.maxBatch {
		end := min(base+p.maxBatch, len(uniqRows))
		cnt := end - base
		reqs := make([]iouring.ReadReq, cnt)
		subOffs := make([]int, cnt)
		for i := range cnt {
			fileOff := p.baseOffset + uniqRows[base+i]*p.rowBytes
			alignedOff := fileOff &^ 4095
			subOff := int(fileOff - alignedOff)
			readLen := 4096
			if subOff+rb > 4096 {
				readLen = 8192
			}
			slot := p.bounce[i*8192 : i*8192+readLen]
			reqs[i] = iouring.ReadReq{FD: fd, Offset: alignedOff, Buf: slot}
			subOffs[i] = subOff
		}
		if err := p.ring.ReadBatch(reqs); err != nil {
			return err
		}
		for i := range cnt {
			src := p.bounce[i*8192+subOffs[i] : i*8192+subOffs[i]+rb]
			copy(uniqData[(base+i)*rb:(base+i+1)*rb], src)
		}
	}

	for i, uidx := range mapIdx {
		copy(dst[i*rb:(i+1)*rb], uniqData[uidx*rb:(uidx+1)*rb])
	}
	return nil
}
