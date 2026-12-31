package iouring

import (
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"
)

// Linux x86_64 io_uring syscall numbers and ABI constants.
const (
	sysIOUringSetup = 425
	sysIOUringEnter = 426

	ioringOffSQRing uint64 = 0
	ioringOffCQRing uint64 = 0x8000000
	ioringOffSQEs   uint64 = 0x10000000

	ioringEnterGetEvents uint32 = 1 << 0
	ioringOpRead         uint8  = 22
)

type sqRingOffsets struct {
	head        uint32
	tail        uint32
	ringMask    uint32
	ringEntries uint32
	flags       uint32
	dropped     uint32
	array       uint32
	resv1       uint32
	userAddr    uint64
}

type cqRingOffsets struct {
	head        uint32
	tail        uint32
	ringMask    uint32
	ringEntries uint32
	overflow    uint32
	cqes        uint32
	flags       uint32
	resv1       uint32
	userAddr    uint64
}

type ioUringParams struct {
	sqEntries    uint32
	cqEntries    uint32
	flags        uint32
	sqThreadCPU  uint32
	sqThreadIdle uint32
	features     uint32
	wqFD         uint32
	resv         [3]uint32
	sqOff        sqRingOffsets
	cqOff        cqRingOffsets
}

type ioUringSQE struct {
	opcode      uint8
	flags       uint8
	ioprio      uint16
	fd          int32
	off         uint64
	addr        uint64
	len         uint32
	rwFlags     uint32
	userData    uint64
	bufIndex    uint16
	personality uint16
	spliceFDIn  int32
	pad2        [2]uint64
}

type ioUringCQE struct {
	userData uint64
	res      int32
	flags    uint32
}

// Ring is a zero-dependency pure-Go Linux io_uring instance for batched Direct I/O reads.
type Ring struct {
	mu      sync.Mutex
	fd      int
	entries uint32

	sqRing []byte
	cqRing []byte
	sqes   []byte

	sqHead  *uint32
	sqTail  *uint32
	sqMask  uint32
	sqArray []uint32

	cqHead *uint32
	cqTail *uint32
	cqMask uint32
	cqes   []ioUringCQE
}

// NewRing creates a new Linux io_uring queue with the given depth (power of 2, e.g. 256).
func NewRing(entries uint32) (*Ring, error) {
	var params ioUringParams
	fd, _, errno := syscall.Syscall(sysIOUringSetup, uintptr(entries), uintptr(unsafe.Pointer(&params)), 0)
	if errno != 0 {
		return nil, fmt.Errorf("io_uring_setup(%d) failed: %w", entries, errno)
	}
	r := &Ring{fd: int(fd), entries: params.sqEntries}

	sqSz := int(params.sqOff.array + params.sqEntries*4)
	cqSz := int(params.cqOff.cqes + params.cqEntries*uint32(unsafe.Sizeof(ioUringCQE{})))
	if sqSz < cqSz {
		sqSz = cqSz
	}

	sqRing, err := syscall.Mmap(r.fd, int64(ioringOffSQRing), sqSz, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED|syscall.MAP_POPULATE)
	if err != nil {
		_ = syscall.Close(r.fd)
		return nil, fmt.Errorf("mmap sqRing: %w", err)
	}
	cqRing, err := syscall.Mmap(r.fd, int64(ioringOffCQRing), cqSz, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED|syscall.MAP_POPULATE)
	if err != nil {
		_ = syscall.Munmap(sqRing)
		_ = syscall.Close(r.fd)
		return nil, fmt.Errorf("mmap cqRing: %w", err)
	}
	sqesSz := int(params.sqEntries) * int(unsafe.Sizeof(ioUringSQE{}))
	sqes, err := syscall.Mmap(r.fd, int64(ioringOffSQEs), sqesSz, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED|syscall.MAP_POPULATE)
	if err != nil {
		_ = syscall.Munmap(cqRing)
		_ = syscall.Munmap(sqRing)
		_ = syscall.Close(r.fd)
		return nil, fmt.Errorf("mmap sqes: %w", err)
	}

	r.sqRing = sqRing
	r.cqRing = cqRing
	r.sqes = sqes

	r.sqHead = (*uint32)(unsafe.Pointer(&sqRing[params.sqOff.head]))
	r.sqTail = (*uint32)(unsafe.Pointer(&sqRing[params.sqOff.tail]))
	r.sqMask = *(*uint32)(unsafe.Pointer(&sqRing[params.sqOff.ringMask]))
	r.sqArray = unsafe.Slice((*uint32)(unsafe.Pointer(&sqRing[params.sqOff.array])), params.sqEntries)

	r.cqHead = (*uint32)(unsafe.Pointer(&cqRing[params.cqOff.head]))
	r.cqTail = (*uint32)(unsafe.Pointer(&cqRing[params.cqOff.tail]))
	r.cqMask = *(*uint32)(unsafe.Pointer(&cqRing[params.cqOff.ringMask]))
	r.cqes = unsafe.Slice((*ioUringCQE)(unsafe.Pointer(&cqRing[params.cqOff.cqes])), params.cqEntries)

	return r, nil
}

func (r *Ring) Close() {
	if r == nil || r.fd < 0 {
		return
	}
	if r.sqes != nil {
		_ = syscall.Munmap(r.sqes)
		r.sqes = nil
	}
	if r.cqRing != nil {
		_ = syscall.Munmap(r.cqRing)
		r.cqRing = nil
	}
	if r.sqRing != nil {
		_ = syscall.Munmap(r.sqRing)
		r.sqRing = nil
	}
	_ = syscall.Close(r.fd)
	r.fd = -1
}

// ReadReq describes a single asynchronous read operation.
// When using an O_DIRECT fd, Offset, len(Buf), and &Buf[0] must be 4 KiB aligned.
type ReadReq struct {
	FD     int
	Offset uint64
	Buf    []byte
}

// ReadBatch submits all requests via io_uring (chunking by ring depth) and waits for completion.
func (r *Ring) ReadBatch(reqs []ReadReq) error {
	if len(reqs) == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	maxBatch := int(r.entries)
	for base := 0; base < len(reqs); base += maxBatch {
		end := min(base+maxBatch, len(reqs))
		r.enqueueSQEs(reqs[base:end])
		if err := r.submitAndDrainCQEs(end - base); err != nil {
			return err
		}
	}
	return nil
}

func (r *Ring) enqueueSQEs(batch []ReadReq) {
	sqeSlice := unsafe.Slice((*ioUringSQE)(unsafe.Pointer(&r.sqes[0])), r.entries)
	tail := atomic.LoadUint32(r.sqTail)
	for i, req := range batch {
		idx := (tail + uint32(i)) & r.sqMask
		sqeSlice[idx] = ioUringSQE{
			opcode:   ioringOpRead,
			fd:       int32(req.FD),
			off:      req.Offset,
			addr:     uint64(uintptr(unsafe.Pointer(&req.Buf[0]))),
			len:      uint32(len(req.Buf)),
			userData: uint64(i),
		}
		r.sqArray[idx] = idx
	}
	atomic.StoreUint32(r.sqTail, tail+uint32(len(batch)))
}

func (r *Ring) submitAndDrainCQEs(n int) error {
	submitted := uint32(0)
	done := 0
	for done < n {
		toSubmit := uint32(n) - submitted
		minComplete := uint32(n - done)
		ret, _, errno := syscall.Syscall6(
			sysIOUringEnter,
			uintptr(r.fd),
			uintptr(toSubmit),
			uintptr(minComplete),
			uintptr(ioringEnterGetEvents),
			0, 0,
		)
		if errno != 0 {
			if errno == syscall.EINTR {
				continue
			}
			return fmt.Errorf("io_uring_enter failed: %w", errno)
		}
		if toSubmit > 0 && ret > 0 {
			submitted = min(submitted+uint32(ret), uint32(n))
		}
		drained, err := r.drainCQEs()
		done += drained
		if err != nil {
			return err
		}
	}
	return nil
}

func (r *Ring) drainCQEs() (int, error) {
	head := atomic.LoadUint32(r.cqHead)
	cTail := atomic.LoadUint32(r.cqTail)
	drained := 0
	for head != cTail {
		cqe := r.cqes[head&r.cqMask]
		head++
		drained++
		if cqe.res < 0 {
			atomic.StoreUint32(r.cqHead, head)
			return drained, fmt.Errorf("io_uring read req[%d] failed: errno=%d", cqe.userData, -cqe.res)
		}
	}
	atomic.StoreUint32(r.cqHead, head)
	return drained, nil
}

// OpenDirect opens a file read-only with O_DIRECT (falling back to regular open if filesystem rejects O_DIRECT).
func OpenDirect(path string) (*os.File, bool, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_DIRECT, 0)
	if err == nil {
		return os.NewFile(uintptr(fd), path), true, nil
	}
	f, err2 := os.Open(path)
	if err2 != nil {
		return nil, false, err2
	}
	return f, false, nil
}

type compactWorker struct {
	ring   *Ring
	bounce []byte
}

// PLEReader performs batched, deduplicated O_DIRECT io_uring reads from a PLE GGUF (per_layer_token_embd.weight).
type PLEReader struct {
	file       *os.File
	direct     bool
	baseOffset uint64
	rowBytes   uint64
	ring       *Ring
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
	f, direct, err := OpenDirect(plePath)
	if err != nil {
		return nil, err
	}
	ring, err := NewRing(256)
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
		reqs := make([]ReadReq, cnt)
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
			reqs[i] = ReadReq{FD: fd, Offset: alignedOff, Buf: slot}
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
