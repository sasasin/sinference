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

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/iouring"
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
	defer f.Close()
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
			step := rem
			if step > maxStep {
				step = maxStep
			}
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
	type inflight struct {
		dst    []byte
		subOff int
		arOff  int
	}
	reqs := make([]iouring.ReadReq, 0, maxBlobsPerBatch)
	inflights := make([]inflight, 0, maxBlobsPerBatch)

	flush := func() error {
		if len(reqs) == 0 {
			return nil
		}
		if err := ring.ReadBatch(reqs); err != nil {
			return err
		}
		for _, inf := range inflights {
			copy(inf.dst, arena[inf.arOff+inf.subOff:inf.arOff+inf.subOff+len(inf.dst)])
		}
		reqs = reqs[:0]
		inflights = inflights[:0]
		return nil
	}

	arUsed := 0
	for _, j := range jobs {
		alignedOff := j.fileOff &^ 4095
		subOff := int(j.fileOff - alignedOff)
		need := subOff + len(j.dst)
		alignedLen := (need + 4095) &^ 4095
		if alignedLen > len(arena) {
			if err := flush(); err != nil {
				return err
			}
			arUsed = 0
			if err := directReadInto(fd, j.fileOff, j.dst, arena); err != nil {
				return err
			}
			continue
		}
		if len(reqs) >= maxBlobsPerBatch || arUsed+alignedLen > len(arena) {
			if err := flush(); err != nil {
				return err
			}
			arUsed = 0
		}
		reqs = append(reqs, iouring.ReadReq{
			FD:     fd,
			Offset: alignedOff,
			Buf:    arena[arUsed : arUsed+alignedLen],
		})
		inflights = append(inflights, inflight{
			dst:    j.dst,
			subOff: subOff,
			arOff:  arUsed,
		})
		arUsed += alignedLen
	}
	return flush()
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

// loadExpertsFast2Stage implements Section 4.2's 2-Stage One-Pass Parallel O_DIRECT FASTLOAD:
//   - Waits on opts.VisionGate (if provided) right before sizing Tier 1 VRAM segments.
//   - Stage 1 (Blocking -> READY): 4-thread parallel O_DIRECT read of VRAM-hot experts in file-offset order
//     + 28.3 GB/s GPU CopyVec4 upload into discrete 512 MiB BDA VRAM segments.
//   - Stage 2 (Background goroutine, cleanly cancellable): allocates Tier 2 512 MiB HugePage mmap segments
//     and fills all remaining complement experts via 4-thread parallel O_DIRECT, atomically promoting
//     each expert from Shard 2 fallback to off-heap HugePage RAM.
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
	availVRAM := budget.FreeBytes
	totalVRAM := budget.TotalBytes
	keepBytes := opts.KeepVRAMMiB * (1 << 20)
	maxSegs := 0
	if availVRAM > keepBytes {
		maxSegs = int((availVRAM - keepBytes) / SegmentBytes)
	}
	if opts.MaxVRAMSegments > 0 && maxSegs > opts.MaxVRAMSegments {
		maxSegs = opts.MaxVRAMSegments
	}

	// Precompute file offsets & fallback Shard 2 mmap pointers for all 48 layers
	type layerMeta struct {
		gType, dType                 uint32
		gBaseOff, uBaseOff, dBaseOff uint64
		gRaw, uRaw, dRaw             []byte
		gSz, uSz, dSz                uint64
	}
	lm := make([]layerMeta, e.Cfg.BlockCount)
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
		lm[l] = layerMeta{
			gType: uint32(gTi.Type), dType: uint32(dTi.Type),
			gBaseOff: gTi.FileOffset, uBaseOff: uTi.FileOffset, dBaseOff: dTi.FileOffset,
			gRaw: gRaw, uRaw: uRaw, dRaw: dRaw,
			gSz: gSz, uSz: uSz, dSz: dSz,
		}
		totalExpertBytes += uint64(e.Cfg.ExpertCount) * (align64(gSz) + align64(uSz) + align64(dSz))
	}

	// Compute full-capacity VRAM segment ceiling so elastic grow can expand even if started while another app held VRAM (Spec 7.2).
	fullModelSegs := int((totalExpertBytes + SegmentBytes - 1) / SegmentBytes)
	if opts.MaxVRAMSegments > 0 {
		e.vramMaxSegs = opts.MaxVRAMSegments
	} else {
		// Upper bound by physical GPU VRAM (minus ~4 GiB fixed dense/KV/desktop minimum) and total model size.
		physCap := fullModelSegs
		if totalVRAM > (4<<30)+keepBytes {
			byGPU := int((totalVRAM - (4 << 30) - keepBytes) / SegmentBytes)
			if byGPU < physCap {
				physCap = byGPU
			}
		}
		if physCap < maxSegs {
			physCap = maxSegs
		}
		e.vramMaxSegs = physCap
	}
	floorBytes := opts.ElasticVRAMFloorMiB * (1 << 20)
	if floorBytes == 0 {
		floorBytes = 1024 << 20 // default safe floor: 2 x 512 MiB segments (1024 MiB)
	}
	if maxCapBytes := uint64(e.vramMaxSegs) * SegmentBytes; floorBytes > maxCapBytes {
		floorBytes = maxCapBytes
	}
	e.vramFloorBytes = floorBytes

	e.expertMeta = make([]expertFileMeta, e.Cfg.BlockCount*e.Cfg.ExpertCount)

	// Assign Tier 1 VRAM slots and Tier 2 RAM slots in profile hotness order
	var vramPlan []expertPlanEntry
	var ramPlan []expertPlanEntry

	curVRAMSeg := -1
	curVRAMUsed := uint64(SegmentBytes)
	curRAMSeg := -1
	curRAMUsed := uint64(SegmentBytes)

	for rank, pe := range profile {
		l := int(pe.Layer)
		eid := int(pe.Expert)
		flat := l*e.Cfg.ExpertCount + eid
		m := &lm[l]
		aG := align64(m.gSz)
		aU := align64(m.uSz)
		aD := align64(m.dSz)
		blobSz := aG + aU + aD

		ent := expertPlanEntry{
			layer: l, expert: eid, flat: flat, rank: rank,
			fileOrder: m.gBaseOff + uint64(eid)*m.gSz,
			gFileOff:  m.gBaseOff + uint64(eid)*m.gSz,
			uFileOff:  m.uBaseOff + uint64(eid)*m.uSz,
			dFileOff:  m.dBaseOff + uint64(eid)*m.dSz,
			gSz: m.gSz, uSz: m.uSz, dSz: m.dSz,
			aG: aG, aU: aU, aD: aD, blobSz: blobSz,
		}
		e.expertMeta[flat] = expertFileMeta{
			layer: l, expert: eid, flat: flat, rank: rank,
			fileOrder: ent.fileOrder,
			gFileOff:  ent.gFileOff, uFileOff: ent.uFileOff, dFileOff: ent.dFileOff,
			gSz: ent.gSz, uSz: ent.uSz, dSz: ent.dSz,
			aG: aG, aU: aU, aD: aD, blobSz: blobSz,
			homeRAMSeg: -1,
		}

		// Set safe immediate Shard 2 mmap fallback pointers for every expert first (TierSSD until promoted!)
		gOff := uint64(eid) * m.gSz
		uOff := uint64(eid) * m.uSz
		dOff := uint64(eid) * m.dSz
		e.expertLocs[flat] = ExpertLoc{
			Tier:     TierSSD,
			SegIdx:   -1,
			GateType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_gate_exps.weight"].Type,
			DownType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_down_exps.weight"].Type,
			GateSize: m.gSz, UpSize: m.uSz, DownSize: m.dSz,
			PtrGate: unsafe.Pointer(&m.gRaw[gOff]),
			PtrUp:   unsafe.Pointer(&m.uRaw[uOff]),
			PtrDown: unsafe.Pointer(&m.dRaw[dOff]),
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
			ent.toVRAM = true
			ent.segIdx = curVRAMSeg
			ent.segOff = curVRAMUsed
			curVRAMUsed += blobSz
			e.vramSegs[curVRAMSeg].Used = curVRAMUsed
			vramPlan = append(vramPlan, ent)
		} else {
			if curRAMUsed+blobSz > SegmentBytes {
				curRAMSeg++
				curRAMUsed = 0
			}
			ent.toVRAM = false
			ent.segIdx = curRAMSeg
			ent.segOff = curRAMUsed
			curRAMUsed += blobSz
			e.expertMeta[flat].homeRAMSeg = curRAMSeg
			e.expertMeta[flat].homeRAMOff = ent.segOff
			ramPlan = append(ramPlan, ent)
		}
	}

	// Open Shard 2 with O_DIRECT for NVMe bypass (zero OS page cache pollution)
	directFile, _, err := iouring.OpenDirect(opts.Shard2Path)
	if err != nil {
		return nil, nil, err
	}
	directFD := int(directFile.Fd())

	// --- Stage 1: Parallel O_DIRECT load of Tier 1 VRAM segments (grouped by segment, file-offset sorted!) ---
	if len(vramPlan) > 0 {
		// Allocate one reusable 512 MiB off-heap host staging buffer for segment assembly (zero Go GC heap!)
		segHost, err := AllocRAMSegment(12)
		if err != nil {
			directFile.Close()
			return nil, nil, err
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
			// Sort by file offset for sequential NVMe read throughput!
			sort.Slice(entries, func(i, j int) bool {
				return entries[i].fileOrder < entries[j].fileOrder
			})

			// 4 parallel io_uring 64-blob async O_DIRECT reader workers filling segHost.Mem (Spec §4.2 #1)
			const numReaders = 4
			const expertsPerBatch = 20 // 20 experts x 3 tensors = 60 O_DIRECT SQEs/batch (<= 64)
			var nextIdx atomic.Int64
			var readErr atomic.Value
			var wg sync.WaitGroup
			for w := 0; w < numReaders; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					ring, errRing := iouring.NewRing(128) // nil -> graceful fallback to syscall.Pread
					if errRing != nil {
						warnIOUringFallback("stage1", errRing)
					}
					if ring != nil {
						defer ring.Close()
					}
					// 4 KiB-aligned off-heap bounce arena (32 MiB holds ~20 experts x 3 tensors in one io_uring_enter!)
					arena, err := syscall.Mmap(-1, 0, 32<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
					if err != nil {
						readErr.Store(err)
						return
					}
					defer syscall.Munmap(arena)
					for off := 0; off < len(arena); off += 4096 {
						arena[off] = 0
					}
					jobs := make([]ioUringBlobJob, 0, expertsPerBatch*3)
					for {
						start := int(nextIdx.Add(expertsPerBatch) - expertsPerBatch)
						if start >= len(entries) {
							return
						}
						end := start + expertsPerBatch
						if end > len(entries) {
							end = len(entries)
						}
						jobs = jobs[:0]
						for idx := start; idx < end; idx++ {
							ent := entries[idx]
							dst := segHost.Mem[ent.segOff : ent.segOff+ent.blobSz]
							jobs = append(jobs,
								ioUringBlobJob{fileOff: ent.gFileOff, dst: dst[0:ent.gSz]},
								ioUringBlobJob{fileOff: ent.uFileOff, dst: dst[ent.aG : ent.aG+ent.uSz]},
								ioUringBlobJob{fileOff: ent.dFileOff, dst: dst[ent.aG+ent.aU : ent.aG+ent.aU+ent.dSz]},
							)
						}
						if err := readBlobsDirectIOUring(ring, directFD, jobs, arena); err != nil {
							readErr.Store(err)
							return
						}
					}
				}()
			}
			wg.Wait()
			if v := readErr.Load(); v != nil {
				directFile.Close()
				return nil, nil, v.(error)
			}

			// Upload assembled 512 MiB segment to VRAM at 28.3 GB/s via CopyVec4Shader
			used := e.vramSegs[segIdx].Used
			if err := uploader.Upload(e.vramSegs[segIdx].Buf, 0, segHost.Mem[:used]); err != nil {
				directFile.Close()
				return nil, nil, err
			}

			// Mark all experts in this segment live in Tier 1 VRAM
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
	}

	e.Metrics.setTierCounts(len(vramPlan), len(ramPlan), len(e.vramSegs), 0)

	// Conditional DONTNEED (including MTP GGUF!) if MemAvailable < 10 GiB (Section 4.2 #4)
	ConditionalFadviseDontNeed(opts.Shard2Path, opts.MTPPath)

	// --- Stage 2: Background Tier 2 Complement RAM Expansion (Non-Blocking after READY!) ---
	if !opts.CopyRAMExperts || len(ramPlan) == 0 {
		directFile.Close()
		e.Metrics.Phase2RAMReady.Store(true)
		e.startPLECachePreload()
		return nil, nil, nil
	}

	numRAMSegs := curRAMSeg + 1
	e.ramSegs = make([]*RAMSegment, numRAMSegs)
	for i := 0; i < numRAMSegs; i++ {
		e.ramSegs[i] = &RAMSegment{}
	}
	for _, ent := range ramPlan {
		s := e.ramSegs[ent.segIdx]
		s.Plan = append(s.Plan, ent)
		if end := ent.segOff + ent.blobSz; end > s.Used {
			s.Used = end
		}
	}
	for i := 0; i < numRAMSegs; i++ {
		plan := e.ramSegs[i].Plan
		sort.Slice(plan, func(a, b int) bool { return plan[a].fileOrder < plan[b].fileOrder })
	}

	// Under Elastic SysRAM headroom, initially load only the hottest RAM segments fitting within MemAvailable - keep (Spec 7.3).
	initLoadRAMSegs := numRAMSegs
	if opts.ElasticSysRAMKeepMiB > 0 {
		availBytes := ReadMemAvailableBytes()
		keepSys := opts.ElasticSysRAMKeepMiB * (1 << 20)
		if availBytes <= keepSys {
			initLoadRAMSegs = 0
		} else {
			fit := int((availBytes - keepSys) / SegmentBytes)
			if fit < initLoadRAMSegs {
				initLoadRAMSegs = fit
			}
		}
	}
	e.Metrics.setTierCounts(len(vramPlan), len(ramPlan), len(e.vramSegs), initLoadRAMSegs)

	// Build initial load list (only segments [0 .. initLoadRAMSegs-1]), sorted by file offset for sequential NVMe O_DIRECT speed.
	initPlan := make([]expertPlanEntry, 0, len(ramPlan))
	for _, ent := range ramPlan {
		if ent.segIdx < initLoadRAMSegs {
			initPlan = append(initPlan, ent)
		}
	}
	sort.Slice(initPlan, func(i, j int) bool {
		return initPlan[i].fileOrder < initPlan[j].fileOrder
	})

	var started atomic.Bool
	startPhase2 = func() {
		if !started.CompareAndSwap(false, true) {
			return
		}
		e.phase2WG.Add(1)
		go func() {
			defer e.phase2WG.Done()
			defer directFile.Close()
		if len(e.auxCPUs) > 0 {
			restore := cpuexec.PinCurrentThreadToCPUs(e.auxCPUs)
			defer restore()
		}
		// Drop Shard 2 OS page cache BEFORE allocating 18+ GiB anonymous ramSegs so Linux swappiness=60
		// never swaps out our Tier-2 HugePage experts to disk/swap!
		fadviseDontNeedFile(opts.Shard2Path)

		// Allocate only the initially-loaded Tier 2 512 MiB MADV_HUGEPAGE off-heap mmap segments (lazy fault behind O_DIRECT!).
		for i := 0; i < initLoadRAMSegs; i++ {
			if e.phase2Cancel.Load() {
				return
			}
			seg, err := AllocRAMSegment(0) // 0 pre-touch: fault hidden behind O_DIRECT writes!
			if err != nil {
				return
			}
			e.locMu.Lock()
			e.ramSegs[i].Mem = seg.Mem
			e.locMu.Unlock()
		}

		// 4 parallel io_uring 64-blob async O_DIRECT workers reading cold complement experts into Tier 2 HugePage segments
		const numReaders = 4
		const expertsPerBatch = 20
		var nextIdx atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < numReaders; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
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
				arena, err := syscall.Mmap(-1, 0, 32<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
				if err != nil {
					return
				}
				defer syscall.Munmap(arena)
				for off := 0; off < len(arena); off += 4096 {
					arena[off] = 0
				}
				jobs := make([]ioUringBlobJob, 0, expertsPerBatch*3)
				batchEnts := make([]expertPlanEntry, 0, expertsPerBatch)
				for {
					if e.phase2Cancel.Load() {
						return
					}
					start := int(nextIdx.Add(expertsPerBatch) - expertsPerBatch)
					if start >= len(initPlan) {
						return
					}
					end := start + expertsPerBatch
					if end > len(initPlan) {
						end = len(initPlan)
					}
					jobs = jobs[:0]
					batchEnts = batchEnts[:0]
					for idx := start; idx < end; idx++ {
						ent := initPlan[idx]
						seg := e.ramSegs[ent.segIdx]
						if seg == nil || seg.Mem == nil {
							return
						}
						dst := seg.Mem[ent.segOff : ent.segOff+ent.blobSz]
						jobs = append(jobs,
							ioUringBlobJob{fileOff: ent.gFileOff, dst: dst[0:ent.gSz]},
							ioUringBlobJob{fileOff: ent.uFileOff, dst: dst[ent.aG : ent.aG+ent.uSz]},
							ioUringBlobJob{fileOff: ent.dFileOff, dst: dst[ent.aG+ent.aU : ent.aG+ent.aU+ent.dSz]},
						)
						batchEnts = append(batchEnts, ent)
					}
					if err := readBlobsDirectIOUring(ring, directFD, jobs, arena); err != nil {
						log.Printf("[fastload] warning: io_uring Phase 2 batch [%d:%d] failed (%v); falling back to Pread", start, end, err)
						if errFb := readBlobsDirectIOUring(nil, directFD, jobs, arena); errFb != nil {
							log.Printf("[fastload] error: Phase 2 Pread fallback [%d:%d] failed: %v", start, end, errFb)
							return
						}
					}
					// Atomically publish Tier 2 HugePage pointers under expertLocMu
					e.locMu.Lock()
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
					e.locMu.Unlock()
				}
			}()
		}
		wg.Wait()
		if !e.phase2Cancel.Load() {
			// Pin loaded Tier-2 RAMSegments into GTT for hybrid zero-copy GPU MoE execution (~5 ms/seg).
			// Defer hExpTable publication via expTableDirty to a GPU-idle window boundary (never write hExpTable while GPU reads it).
			for i := 0; i < initLoadRAMSegs; i++ {
				if e.phase2Cancel.Load() {
					return
				}
				if !e.canLockRAMSegmentGTT() {
					break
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
			e.Metrics.Phase2RAMReady.Store(true)
			e.startPLECachePreload()
		}
		}()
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
