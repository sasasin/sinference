package engine

import (
	"bufio"
	"fmt"
	"log"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/iouring"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
)

const (
	sysFadvise64      = 221 // Linux x86_64 fadvise64
	posixFadvDontNeed = 4
)

func readMemAvailableGiB() float64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 64.0
	}
	defer func() { _ = f.Close() }()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "MemAvailable:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
					return kb / (1024.0 * 1024.0)
				}
			}
		}
	}
	return 64.0
}

func fadviseDontNeedFile(p string) {
	if p == "" {
		return
	}
	f, err := os.Open(p)
	if err != nil {
		return
	}
	_, _, _ = syscall.Syscall6(sysFadvise64, f.Fd(), 0, 0, posixFadvDontNeed, 0, 0)
	_ = f.Close()
}

// ConditionalFadviseDontNeed drops OS page cache for path ONLY when MemAvailable < 10 GiB (Section 4.2 #4),
// preventing THP compact_stall under memory pressure without slowing down high-headroom runs.
func ConditionalFadviseDontNeed(paths ...string) {
	if readMemAvailableGiB() >= 10.0 {
		return
	}
	go func() {
		for _, p := range paths {
			fadviseDontNeedFile(p)
		}
	}()
}

// directChunkRead reads exact bytes [fileOff, fileOff+length) from an O_DIRECT fd using a caller-owned 4 KiB-aligned bounce buffer.
func directReadInto(fd int, fileOff uint64, dst []byte, bounce []byte) error {
	alignedOff := fileOff &^ 4095
	subOff := int(fileOff - alignedOff)
	need := subOff + len(dst)
	alignedLen := (need + 4095) &^ 4095
	if alignedLen > len(bounce) {
		// Fallback to chunked direct reads
		rem := len(dst)
		curFile := fileOff
		curDst := 0
		maxStep := len(bounce) - 4096
		for rem > 0 {
			step := min(rem, maxStep)
			if err := directReadInto(fd, curFile, dst[curDst:curDst+step], bounce); err != nil {
				return err
			}
			curFile += uint64(step)
			curDst += step
			rem -= step
		}
		return nil
	}
	n, err := syscall.Pread(fd, bounce[:alignedLen], int64(alignedOff))
	if err != nil {
		return fmt.Errorf("pread(fd=%d off=%d alignedOff=%d dstLen=%d alignedLen=%d bouncePtr=%p bounceLen=%d): %w",
			fd, fileOff, alignedOff, len(dst), alignedLen, &bounce[0], len(bounce), err)
	}
	if n < need {
		copy(dst, bounce[subOff:n])
		return nil
	}
	copy(dst, bounce[subOff:subOff+len(dst)])
	return nil
}

// ioUringDirectBatchReader submits up to 64 aligned O_DIRECT read blobs per io_uring_enter syscall (Spec §4.2 #1),
// using a single caller-owned 4 KiB-aligned off-heap bounce arena (zero Go GC heap pressure).
type ioUringBlobJob struct {
	fileOff uint64
	dst     []byte
}

type ioUringBlobBatch struct {
	ring      *iouring.Ring
	fd        int
	arena     []byte
	reqs      []iouring.ReadReq
	inflights []ioUringInflight
	arUsed    int
}

type ioUringInflight struct {
	dst    []byte
	subOff int
	arOff  int
}

func (b *ioUringBlobBatch) flush() error {
	if len(b.reqs) == 0 {
		return nil
	}
	if err := b.ring.ReadBatch(b.reqs); err != nil {
		return err
	}
	for _, inf := range b.inflights {
		copy(inf.dst, b.arena[inf.arOff+inf.subOff:inf.arOff+inf.subOff+len(inf.dst)])
	}
	b.reqs = b.reqs[:0]
	b.inflights = b.inflights[:0]
	b.arUsed = 0
	return nil
}

func readBlobsDirectIOUring(ring *iouring.Ring, fd int, jobs []ioUringBlobJob, arena []byte) error {
	if len(jobs) == 0 {
		return nil
	}
	if ring == nil {
		for _, j := range jobs {
			if err := directReadInto(fd, j.fileOff, j.dst, arena); err != nil {
				return err
			}
		}
		return nil
	}
	const maxBlobsPerBatch = 64
	b := ioUringBlobBatch{
		ring: ring, fd: fd, arena: arena,
		reqs:      make([]iouring.ReadReq, 0, maxBlobsPerBatch),
		inflights: make([]ioUringInflight, 0, maxBlobsPerBatch),
	}
	for _, j := range jobs {
		alignedOff := j.fileOff &^ 4095
		subOff := int(j.fileOff - alignedOff)
		alignedLen := (subOff + len(j.dst) + 4095) &^ 4095
		if alignedLen > len(arena) {
			if err := b.flush(); err != nil {
				return err
			}
			if err := directReadInto(fd, j.fileOff, j.dst, arena); err != nil {
				return err
			}
			continue
		}
		if len(b.reqs) >= maxBlobsPerBatch || b.arUsed+alignedLen > len(arena) {
			if err := b.flush(); err != nil {
				return err
			}
		}
		b.reqs = append(b.reqs, iouring.ReadReq{FD: fd, Offset: alignedOff, Buf: arena[b.arUsed : b.arUsed+alignedLen]})
		b.inflights = append(b.inflights, ioUringInflight{dst: j.dst, subOff: subOff, arOff: b.arUsed})
		b.arUsed += alignedLen
	}
	return b.flush()
}

// expertPlanEntry represents one expert's file offsets and assigned destination (Tier 1 VRAM or Tier 2 RAM).
type expertPlanEntry struct {
	layer, expert int
	flat          int
	rank          int
	fileOrder     uint64 // Shard 2 file offset of gate tensor for sequential NVMe read sorting
	gFileOff      uint64
	uFileOff      uint64
	dFileOff      uint64
	gSz, uSz, dSz uint64
	aG, aU, aD    uint64
	blobSz        uint64
	segIdx        int
	segOff        uint64
	toVRAM        bool
}

var ioUringFallbackWarnOnce sync.Once

func warnIOUringFallback(stage string, err error) {
	if err == nil {
		return
	}
	ioUringFallbackWarnOnce.Do(func() {
		log.Printf("[fastload] DEGRADED: io_uring unavailable in %s (%v); falling back to syscall.Pread", stage, err)
	})
}

type fastloadLayerMeta struct {
	gBaseOff, uBaseOff, dBaseOff uint64
	gRaw, uRaw, dRaw             []byte
	gSz, uSz, dSz                uint64
}

func (e *Engine) buildFastloadLayerMeta() ([]fastloadLayerMeta, uint64) {
	lm := make([]fastloadLayerMeta, e.Cfg.BlockCount)
	var totalExpertBytes uint64
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := "blk." + strconv.Itoa(l) + "."
		gTi := e.shard2.TensorMap[p+"ffn_gate_exps.weight"]
		uTi := e.shard2.TensorMap[p+"ffn_up_exps.weight"]
		dTi := e.shard2.TensorMap[p+"ffn_down_exps.weight"]
		gRaw, _ := e.shard2.RawBytes(gTi)
		uRaw, _ := e.shard2.RawBytes(uTi)
		dRaw, _ := e.shard2.RawBytes(dTi)
		gSz := gTi.SizeBytes / uint64(e.Cfg.ExpertCount)
		uSz := uTi.SizeBytes / uint64(e.Cfg.ExpertCount)
		dSz := dTi.SizeBytes / uint64(e.Cfg.ExpertCount)
		lm[l] = fastloadLayerMeta{
			gBaseOff: gTi.FileOffset, uBaseOff: uTi.FileOffset, dBaseOff: dTi.FileOffset,
			gRaw: gRaw, uRaw: uRaw, dRaw: dRaw, gSz: gSz, uSz: uSz, dSz: dSz,
		}
		totalExpertBytes += uint64(e.Cfg.ExpertCount) * (align64(gSz) + align64(uSz) + align64(dSz))
	}
	return lm, totalExpertBytes
}

func (e *Engine) configureVRAMBudget(opts Options, totalVRAM, keepBytes, totalExpertBytes uint64, maxSegs int) {
	fullModelSegs := int((totalExpertBytes + SegmentBytes - 1) / SegmentBytes)
	if opts.MaxVRAMSegments > 0 {
		e.vramMaxSegs = opts.MaxVRAMSegments
	} else {
		physCap := fullModelSegs
		if totalVRAM > (4<<30)+keepBytes {
			physCap = min(physCap, int((totalVRAM-(4<<30)-keepBytes)/SegmentBytes))
		}
		e.vramMaxSegs = max(physCap, maxSegs)
	}
	floorBytes := opts.ElasticVRAMFloorMiB * (1 << 20)
	if floorBytes == 0 {
		floorBytes = 1024 << 20
	}
	e.vramFloorBytes = min(floorBytes, uint64(e.vramMaxSegs)*SegmentBytes)
}

func (e *Engine) buildFastloadPlans(profile []ExpertProfileEntry, lm []fastloadLayerMeta, maxSegs int) (vramPlan, ramPlan []expertPlanEntry, numRAMSegs int) {
	e.expertMeta = make([]expertFileMeta, e.Cfg.BlockCount*e.Cfg.ExpertCount)
	curVRAMSeg, curVRAMUsed := -1, uint64(SegmentBytes)
	curRAMSeg, curRAMUsed := -1, uint64(SegmentBytes)
	for rank, pe := range profile {
		l, eid := int(pe.Layer), int(pe.Expert)
		flat := l*e.Cfg.ExpertCount + eid
		m := &lm[l]
		aG, aU, aD := align64(m.gSz), align64(m.uSz), align64(m.dSz)
		blobSz := aG + aU + aD
		ent := expertPlanEntry{
			layer: l, expert: eid, flat: flat, rank: rank,
			fileOrder: m.gBaseOff + uint64(eid)*m.gSz,
			gFileOff:  m.gBaseOff + uint64(eid)*m.gSz, uFileOff: m.uBaseOff + uint64(eid)*m.uSz, dFileOff: m.dBaseOff + uint64(eid)*m.dSz,
			gSz: m.gSz, uSz: m.uSz, dSz: m.dSz, aG: aG, aU: aU, aD: aD, blobSz: blobSz,
		}
		e.expertMeta[flat] = expertFileMeta{
			layer: l, expert: eid, flat: flat, rank: rank, fileOrder: ent.fileOrder,
			gFileOff: ent.gFileOff, uFileOff: ent.uFileOff, dFileOff: ent.dFileOff,
			gSz: ent.gSz, uSz: ent.uSz, dSz: ent.dSz, aG: aG, aU: aU, aD: aD, blobSz: blobSz, homeRAMSeg: -1,
		}
		gOff, uOff, dOff := uint64(eid)*m.gSz, uint64(eid)*m.uSz, uint64(eid)*m.dSz
		e.expertLocs[flat] = ExpertLoc{
			Tier: TierSSD, SegIdx: -1,
			GateType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_gate_exps.weight"].Type,
			DownType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_down_exps.weight"].Type,
			GateSize: m.gSz, UpSize: m.uSz, DownSize: m.dSz,
			PtrGate: unsafe.Pointer(&m.gRaw[gOff]), PtrUp: unsafe.Pointer(&m.uRaw[uOff]), PtrDown: unsafe.Pointer(&m.dRaw[dOff]),
		}
		if curVRAMUsed+blobSz > SegmentBytes && len(e.vramSegs) < maxSegs {
			b, err := e.hsaCtx.AllocVRAM(SegmentBytes)
			if err != nil {
				b, err = e.hsaCtx.AllocVRAM(SegmentBytes)
			}
			if err == nil {
				e.vramSegs = append(e.vramSegs, &VRAMSegment{Buf: b})
				curVRAMSeg = len(e.vramSegs) - 1
				curVRAMUsed = 0
			}
		}
		if curVRAMSeg >= 0 && curVRAMUsed+blobSz <= SegmentBytes {
			ent.toVRAM, ent.segIdx, ent.segOff = true, curVRAMSeg, curVRAMUsed
			curVRAMUsed += blobSz
			e.vramSegs[curVRAMSeg].Used = curVRAMUsed
			vramPlan = append(vramPlan, ent)
		} else {
			if curRAMUsed+blobSz > SegmentBytes {
				curRAMSeg++
				curRAMUsed = 0
			}
			ent.segIdx, ent.segOff = curRAMSeg, curRAMUsed
			curRAMUsed += blobSz
			e.expertMeta[flat].homeRAMSeg = curRAMSeg
			e.expertMeta[flat].homeRAMOff = ent.segOff
			ramPlan = append(ramPlan, ent)
		}
	}
	return vramPlan, ramPlan, curRAMSeg + 1
}

func allocFastloadBounceArena() ([]byte, error) {
	arena, err := syscall.Mmap(-1, 0, 32<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	for off := 0; off < len(arena); off += 4096 {
		arena[off] = 0
	}
	return arena, nil
}

func appendExpertBlobJobs(jobs []ioUringBlobJob, ent expertPlanEntry, dst []byte) []ioUringBlobJob {
	return append(jobs,
		ioUringBlobJob{fileOff: ent.gFileOff, dst: dst[0:ent.gSz]},
		ioUringBlobJob{fileOff: ent.uFileOff, dst: dst[ent.aG : ent.aG+ent.uSz]},
		ioUringBlobJob{fileOff: ent.dFileOff, dst: dst[ent.aG+ent.aU : ent.aG+ent.aU+ent.dSz]},
	)
}

func (e *Engine) loadStage1VRAMSegments(uploader *StagingUploader, directFD int, vramPlan []expertPlanEntry) error {
	if len(vramPlan) == 0 {
		return nil
	}
	segHost, err := AllocRAMSegment(12)
	if err != nil {
		return err
	}
	defer segHost.Free()
	bySeg := make([][]expertPlanEntry, len(e.vramSegs))
	for _, ent := range vramPlan {
		bySeg[ent.segIdx] = append(bySeg[ent.segIdx], ent)
	}
	for segIdx, entries := range bySeg {
		if len(entries) == 0 {
			continue
		}
		sort.Slice(entries, func(i, j int) bool { return entries[i].fileOrder < entries[j].fileOrder })
		if err := readStage1SegmentParallel(directFD, segHost.Mem, entries); err != nil {
			return err
		}
		used := e.vramSegs[segIdx].Used
		if err := uploader.Upload(e.vramSegs[segIdx].Buf, 0, segHost.Mem[:used]); err != nil {
			return err
		}
		e.publishVRAMSegmentExperts(segIdx, entries)
	}
	return nil
}

func runStage1ReaderWorker(directFD int, segMem []byte, entries []expertPlanEntry, nextIdx *atomic.Int64, readErr *atomic.Value) {
	const expertsPerBatch = 20
	ring, errRing := iouring.NewRing(128)
	if errRing != nil {
		warnIOUringFallback("stage1", errRing)
	}
	if ring != nil {
		defer ring.Close()
	}
	arena, err := allocFastloadBounceArena()
	if err != nil {
		readErr.Store(err)
		return
	}
	defer func() { _ = syscall.Munmap(arena) }()
	jobs := make([]ioUringBlobJob, 0, expertsPerBatch*3)
	for {
		start := int(nextIdx.Add(expertsPerBatch) - expertsPerBatch)
		if start >= len(entries) {
			return
		}
		end := min(start+expertsPerBatch, len(entries))
		jobs = jobs[:0]
		for idx := start; idx < end; idx++ {
			ent := entries[idx]
			jobs = appendExpertBlobJobs(jobs, ent, segMem[ent.segOff:ent.segOff+ent.blobSz])
		}
		if err := readBlobsDirectIOUring(ring, directFD, jobs, arena); err != nil {
			readErr.Store(err)
			return
		}
	}
}

func readStage1SegmentParallel(directFD int, segMem []byte, entries []expertPlanEntry) error {
	const numReaders = 4
	var nextIdx atomic.Int64
	var readErr atomic.Value
	var wg sync.WaitGroup
	for range numReaders {
		wg.Go(func() { runStage1ReaderWorker(directFD, segMem, entries, &nextIdx, &readErr) })
	}
	wg.Wait()
	if v := readErr.Load(); v != nil {
		return v.(error)
	}
	return nil
}

func (e *Engine) publishVRAMSegmentExperts(segIdx int, entries []expertPlanEntry) {
	baseBDA := e.vramSegs[segIdx].Buf.Addr
	for _, ent := range entries {
		loc := &e.expertLocs[ent.flat]
		loc.Tier = TierVRAM
		loc.SegIdx = segIdx
		loc.Offset = ent.segOff
		loc.BDAGate = baseBDA + ent.segOff
		loc.BDAUp = baseBDA + ent.segOff + ent.aG
		loc.BDADown = baseBDA + ent.segOff + ent.aG + ent.aU
	}
}

func (e *Engine) runPhase2RAMWorker(directFD int, initPlan []expertPlanEntry, nextIdx *atomic.Int64) {
	if len(e.auxCPUs) > 0 {
		restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
		defer restore()
	}
	ring, errRing := iouring.NewRing(128)
	if errRing != nil {
		warnIOUringFallback("phase2", errRing)
	}
	if ring != nil {
		defer ring.Close()
	}
	arena, err := allocFastloadBounceArena()
	if err != nil {
		return
	}
	defer func() { _ = syscall.Munmap(arena) }()
	const expertsPerBatch = 20
	jobs := make([]ioUringBlobJob, 0, expertsPerBatch*3)
	batchEnts := make([]expertPlanEntry, 0, expertsPerBatch)
	for !e.phase2Cancel.Load() {
		start := int(nextIdx.Add(expertsPerBatch) - expertsPerBatch)
		if start >= len(initPlan) {
			return
		}
		end := min(start+expertsPerBatch, len(initPlan))
		jobs, batchEnts = jobs[:0], batchEnts[:0]
		for idx := start; idx < end; idx++ {
			ent := initPlan[idx]
			seg := e.ramSegs[ent.segIdx]
			if seg == nil || seg.Mem == nil {
				return
			}
			jobs = appendExpertBlobJobs(jobs, ent, seg.Mem[ent.segOff:ent.segOff+ent.blobSz])
			batchEnts = append(batchEnts, ent)
		}
		if err := readBlobsDirectIOUring(ring, directFD, jobs, arena); err != nil {
			log.Printf("[fastload] warning: io_uring Phase 2 batch [%d:%d] failed (%v); falling back to Pread", start, end, err)
			if errFb := readBlobsDirectIOUring(nil, directFD, jobs, arena); errFb != nil {
				log.Printf("[fastload] error: Phase 2 Pread fallback [%d:%d] failed: %v", start, end, errFb)
				return
			}
		}
		e.publishRAMBatchExperts(batchEnts)
	}
}

func (e *Engine) publishRAMBatchExperts(batchEnts []expertPlanEntry) {
	e.locMu.Lock()
	defer e.locMu.Unlock()
	for _, ent := range batchEnts {
		seg := e.ramSegs[ent.segIdx]
		if seg == nil || seg.Mem == nil {
			continue
		}
		dst := seg.Mem[ent.segOff : ent.segOff+ent.blobSz]
		loc := &e.expertLocs[ent.flat]
		if loc.Tier == TierSSD {
			loc.Tier = TierRAM
			loc.SegIdx = ent.segIdx
			loc.Offset = ent.segOff
			loc.PtrGate = unsafe.Pointer(&dst[0])
			loc.PtrUp = unsafe.Pointer(&dst[ent.aG])
			loc.PtrDown = unsafe.Pointer(&dst[ent.aG+ent.aU])
		}
	}
}

func (e *Engine) lockPhase2RAMSegmentsGTT(initLoadRAMSegs int) {
	for i := range initLoadRAMSegs {
		if e.phase2Cancel.Load() || !e.canLockRAMSegmentGTT() {
			return
		}
		seg := e.ramSegs[i]
		if seg == nil || seg.Mem == nil {
			continue
		}
		if errLock := seg.LockGTT(e.hsaCtx); errLock != nil {
			log.Printf("[gtt] warning: LockGTT RAM seg %d failed (CPU-only fallback): %v", i, errLock)
			continue
		}
		lockedAny := false
		e.locMu.Lock()
		for _, ent := range seg.Plan {
			loc := &e.expertLocs[ent.flat]
			if loc.Tier == TierRAM && loc.SegIdx == i && loc.PtrGate != nil {
				loc.GTTBDAGate = seg.GTTAddrOf(loc.PtrGate)
				loc.GTTBDAUp = seg.GTTAddrOf(loc.PtrUp)
				loc.GTTBDADown = seg.GTTAddrOf(loc.PtrDown)
				lockedAny = true
			}
		}
		e.locMu.Unlock()
		if lockedAny {
			e.expTableDirty.Store(true)
		}
	}
}

func (e *Engine) prepareRAMSegmentPlan(opts Options, ramPlan []expertPlanEntry, numRAMSegs int) (initPlan []expertPlanEntry, initLoadRAMSegs int) {
	e.ramSegs = make([]*RAMSegment, numRAMSegs)
	for i := range numRAMSegs {
		e.ramSegs[i] = &RAMSegment{}
	}
	for _, ent := range ramPlan {
		s := e.ramSegs[ent.segIdx]
		s.Plan = append(s.Plan, ent)
		s.Used = max(s.Used, ent.segOff+ent.blobSz)
	}
	for i := range numRAMSegs {
		plan := e.ramSegs[i].Plan
		sort.Slice(plan, func(a, b int) bool { return plan[a].fileOrder < plan[b].fileOrder })
	}
	initLoadRAMSegs = numRAMSegs
	if opts.ElasticSysRAMKeepMiB > 0 {
		availBytes := ReadMemAvailableBytes()
		keepSys := opts.ElasticSysRAMKeepMiB * (1 << 20)
		if availBytes <= keepSys {
			initLoadRAMSegs = 0
		} else {
			initLoadRAMSegs = min(initLoadRAMSegs, int((availBytes-keepSys)/SegmentBytes))
		}
	}
	initPlan = make([]expertPlanEntry, 0, len(ramPlan))
	for _, ent := range ramPlan {
		if ent.segIdx < initLoadRAMSegs {
			initPlan = append(initPlan, ent)
		}
	}
	sort.Slice(initPlan, func(i, j int) bool { return initPlan[i].fileOrder < initPlan[j].fileOrder })
	return initPlan, initLoadRAMSegs
}

func (e *Engine) runPhase2RAMLoad(directFD int, shard2Path string, initPlan []expertPlanEntry, initLoadRAMSegs int) {
	if len(e.auxCPUs) > 0 {
		restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
		defer restore()
	}
	fadviseDontNeedFile(shard2Path)
	for i := range initLoadRAMSegs {
		if e.phase2Cancel.Load() {
			return
		}
		seg, err := AllocRAMSegment(0)
		if err != nil {
			return
		}
		e.locMu.Lock()
		e.ramSegs[i].Mem = seg.Mem
		e.locMu.Unlock()
	}
	var nextIdx atomic.Int64
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() { e.runPhase2RAMWorker(directFD, initPlan, &nextIdx) })
	}
	wg.Wait()
	if e.phase2Cancel.Load() {
		return
	}
	e.lockPhase2RAMSegmentsGTT(initLoadRAMSegs)
	e.Metrics.Phase2RAMReady.Store(true)
	e.startPLECachePreload()
}

// loadExpertsFast2Stage implements Section 4.2's 2-Stage One-Pass Parallel O_DIRECT FASTLOAD.
func (e *Engine) loadExpertsFast2Stage(uploader *StagingUploader, opts Options) (startPhase2 func(), cleanupPhase2 func(), err error) {
	tGate := time.Now()
	if opts.VisionGate != nil {
		<-opts.VisionGate
	}
	e.Metrics.VisionGateWaitSec = time.Since(tGate).Seconds()
	e.shard2Path = opts.Shard2Path
	e.keepVRAMMiB = opts.KeepVRAMMiB
	e.elasticSysRAMKeepMiB = opts.ElasticSysRAMKeepMiB
	e.spillSegs = make(map[int]*SpillSegment)

	profile, err := LoadExpertProfile(opts.ProfilePath, e.Cfg.BlockCount, e.Cfg.ExpertCount)
	if err != nil {
		return nil, nil, err
	}
	budget, err := e.hsaCtx.QueryVRAMBudget()
	if err != nil {
		return nil, nil, err
	}
	keepBytes := opts.KeepVRAMMiB * (1 << 20)
	maxSegs := 0
	if budget.FreeBytes > keepBytes {
		maxSegs = int((budget.FreeBytes - keepBytes) / SegmentBytes)
	}
	if opts.MaxVRAMSegments > 0 && maxSegs > opts.MaxVRAMSegments {
		maxSegs = opts.MaxVRAMSegments
	}
	lm, totalExpertBytes := e.buildFastloadLayerMeta()
	e.configureVRAMBudget(opts, budget.TotalBytes, keepBytes, totalExpertBytes, maxSegs)
	vramPlan, ramPlan, numRAMSegs := e.buildFastloadPlans(profile, lm, maxSegs)

	directFile, _, err := iouring.OpenDirect(opts.Shard2Path)
	if err != nil {
		return nil, nil, err
	}
	directFD := int(directFile.Fd())
	if err := e.loadStage1VRAMSegments(uploader, directFD, vramPlan); err != nil {
		_ = directFile.Close()
		return nil, nil, err
	}
	e.Metrics.setTierCounts(len(vramPlan), len(ramPlan), len(e.vramSegs), 0)
	ConditionalFadviseDontNeed(opts.Shard2Path, opts.MTPPath)

	if !opts.CopyRAMExperts || len(ramPlan) == 0 {
		_ = directFile.Close()
		e.Metrics.Phase2RAMReady.Store(true)
		e.startPLECachePreload()
		return nil, nil, nil
	}
	initPlan, initLoadRAMSegs := e.prepareRAMSegmentPlan(opts, ramPlan, numRAMSegs)
	e.Metrics.setTierCounts(len(vramPlan), len(ramPlan), len(e.vramSegs), initLoadRAMSegs)

	var started atomic.Bool
	startPhase2 = func() {
		if !started.CompareAndSwap(false, true) {
			return
		}
		e.phase2WG.Go(func() {
			defer func() { _ = directFile.Close() }()
			e.runPhase2RAMLoad(directFD, opts.Shard2Path, initPlan, initLoadRAMSegs)
		})
	}
	cleanupPhase2 = func() {
		if !started.Load() {
			_ = directFile.Close()
		}
	}
	return startPhase2, cleanupPhase2, nil
}

// WaitPhase2RAM blocks until the Stage-2 background Tier-2 HugePage RAM expansion completes.
func (e *Engine) WaitPhase2RAM() {
	if e != nil {
		e.phase2WG.Wait()
		e.flushExpTableDirty()
	}
}
