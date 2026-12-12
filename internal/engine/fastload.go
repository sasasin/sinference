package engine

import (
	"bufio"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/vk"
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

// ConditionalFadviseDontNeed drops OS page cache for path ONLY when MemAvailable < 10 GiB (Section 4.2 #4),
// preventing THP compact_stall under memory pressure without slowing down high-headroom runs.
func ConditionalFadviseDontNeed(paths ...string) {
	if readMemAvailableGiB() >= 10.0 {
		return
	}
	go func() {
		for _, p := range paths {
			if p == "" {
				continue
			}
			f, err := os.Open(p)
			if err != nil {
				continue
			}
			_, _, _ = syscall.Syscall6(sysFadvise64, f.Fd(), 0, 0, posixFadvDontNeed, 0, 0)
			_ = f.Close()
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
		return err
	}
	if n < need {
		copy(dst, bounce[subOff:n])
		return nil
	}
	copy(dst, bounce[subOff:subOff+len(dst)])
	return nil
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

// loadExpertsFast2Stage implements Section 4.2's 2-Stage One-Pass Parallel O_DIRECT FASTLOAD:
//   - Waits on opts.VisionGate (if provided) right before sizing Tier 1 VRAM segments.
//   - Stage 1 (Blocking -> READY): 4-thread parallel O_DIRECT read of VRAM-hot experts in file-offset order
//     + 28.3 GB/s GPU CopyVec4 upload into discrete 512 MiB BDA VRAM segments.
//   - Stage 2 (Background goroutine, cleanly cancellable): allocates Tier 2 512 MiB HugePage mmap segments
//     and fills all remaining complement experts via 4-thread parallel O_DIRECT, atomically promoting
//     each expert from Shard 2 fallback to off-heap HugePage RAM.
func (e *Engine) loadExpertsFast2Stage(uploader *StagingUploader, opts Options) error {
	tGate := time.Now()
	if opts.VisionGate != nil {
		<-opts.VisionGate
	}
	e.Metrics.VisionGateWaitSec = time.Since(tGate).Seconds()

	profile, err := LoadExpertProfile(opts.ProfilePath, e.Cfg.BlockCount, e.Cfg.ExpertCount)
	if err != nil {
		return err
	}

	budgets, err := e.vkCtx.QueryMemoryBudget()
	if err != nil {
		return err
	}
	availVRAM := uint64(0)
	if len(budgets) > 1 && budgets[1].Budget > budgets[1].Usage {
		availVRAM = budgets[1].Budget - budgets[1].Usage
	}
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
		gType, dType          uint32
		gBaseOff, uBaseOff, dBaseOff uint64
		gRaw, uRaw, dRaw      []byte
		gSz, uSz, dSz         uint64
	}
	lm := make([]layerMeta, e.Cfg.BlockCount)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := "blk." + strconv.Itoa(l) + "."
		gTi := e.shard2.TensorMap[p+"ffn_gate_exps.weight"]
		uTi := e.shard2.TensorMap[p+"ffn_up_exps.weight"]
		dTi := e.shard2.TensorMap[p+"ffn_down_exps.weight"]
		gRaw, _ := e.shard2.RawBytes(gTi)
		uRaw, _ := e.shard2.RawBytes(uTi)
		dRaw, _ := e.shard2.RawBytes(dTi)
		lm[l] = layerMeta{
			gType: uint32(gTi.Type), dType: uint32(dTi.Type),
			gBaseOff: gTi.FileOffset, uBaseOff: uTi.FileOffset, dBaseOff: dTi.FileOffset,
			gRaw: gRaw, uRaw: uRaw, dRaw: dRaw,
			gSz: gTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			uSz: uTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			dSz: dTi.SizeBytes / uint64(e.Cfg.ExpertCount),
		}
	}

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

		// Set safe immediate Shard 2 mmap fallback pointers for every expert first
		gOff := uint64(eid) * m.gSz
		uOff := uint64(eid) * m.uSz
		dOff := uint64(eid) * m.dSz
		e.expertLocs[flat] = ExpertLoc{
			Tier:     TierRAM,
			SegIdx:   -1,
			GateType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_gate_exps.weight"].Type,
			DownType: e.shard2.TensorMap["blk."+strconv.Itoa(l)+".ffn_down_exps.weight"].Type,
			GateSize: m.gSz, UpSize: m.uSz, DownSize: m.dSz,
			PtrGate: unsafe.Pointer(&m.gRaw[gOff]),
			PtrUp:   unsafe.Pointer(&m.uRaw[uOff]),
			PtrDown: unsafe.Pointer(&m.dRaw[dOff]),
		}

		if curVRAMUsed+blobSz > SegmentBytes && len(e.vramSegs) < maxSegs {
			b, err := e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
			if err != nil {
				b, err = e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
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
			ramPlan = append(ramPlan, ent)
		}
	}

	// Open Shard 2 with O_DIRECT for NVMe bypass (zero OS page cache pollution)
	directFile, _, err := iouring.OpenDirect(opts.Shard2Path)
	if err != nil {
		return err
	}
	directFD := int(directFile.Fd())

	// --- Stage 1: Parallel O_DIRECT load of Tier 1 VRAM segments (grouped by segment, file-offset sorted!) ---
	if len(vramPlan) > 0 {
		// Allocate one reusable 512 MiB off-heap host staging buffer for segment assembly (zero Go GC heap!)
		segHost, err := AllocRAMSegment(12)
		if err != nil {
			directFile.Close()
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
			// Sort by file offset for sequential NVMe read throughput!
			sort.Slice(entries, func(i, j int) bool {
				return entries[i].fileOrder < entries[j].fileOrder
			})

			// 4 parallel O_DIRECT reader workers filling segHost.Mem
			const numReaders = 4
			var nextIdx atomic.Int64
			var readErr atomic.Value
			var wg sync.WaitGroup
			for w := 0; w < numReaders; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					// 4 KiB-aligned off-heap bounce buffer (2 MiB covers max tensor slice)
					bounce, err := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
					if err != nil {
						readErr.Store(err)
						return
					}
					defer syscall.Munmap(bounce)
					for {
						idx := int(nextIdx.Add(1) - 1)
						if idx >= len(entries) {
							return
						}
						ent := entries[idx]
						dst := segHost.Mem[ent.segOff : ent.segOff+ent.blobSz]
						if err := directReadInto(directFD, ent.gFileOff, dst[0:ent.gSz], bounce); err != nil {
							readErr.Store(err)
							return
						}
						if err := directReadInto(directFD, ent.uFileOff, dst[ent.aG:ent.aG+ent.uSz], bounce); err != nil {
							readErr.Store(err)
							return
						}
						if err := directReadInto(directFD, ent.dFileOff, dst[ent.aG+ent.aU:ent.aG+ent.aU+ent.dSz], bounce); err != nil {
							readErr.Store(err)
							return
						}
					}
				}()
			}
			wg.Wait()
			if v := readErr.Load(); v != nil {
				directFile.Close()
				return v.(error)
			}

			// Upload assembled 512 MiB segment to VRAM at 28.3 GB/s via CopyVec4Shader
			used := e.vramSegs[segIdx].Used
			if err := uploader.Upload(e.vramSegs[segIdx].Buf, 0, segHost.Mem[:used]); err != nil {
				directFile.Close()
				return err
			}

			// Mark all experts in this segment live in Tier 1 VRAM
			baseBDA := e.vramSegs[segIdx].Buf.BDA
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

	e.Metrics.VRAMExpertCount = len(vramPlan)
	e.Metrics.RAMExpertCount = len(ramPlan)
	e.Metrics.VRAMExpertSegs = len(e.vramSegs)

	// Conditional DONTNEED if MemAvailable < 10 GiB (Section 4.2 #4)
	ConditionalFadviseDontNeed(opts.Shard2Path)

	// --- Stage 2: Background Tier 2 Complement RAM Expansion (Non-Blocking after READY!) ---
	if !opts.CopyRAMExperts || len(ramPlan) == 0 {
		directFile.Close()
		e.Metrics.Phase2RAMReady.Store(true)
		return nil
	}

	numRAMSegs := curRAMSeg + 1
	e.ramSegs = make([]*RAMSegment, numRAMSegs)
	e.Metrics.RAMExpertSegs = numRAMSegs

	// Sort ramPlan by file offset for maximum NVMe sequential O_DIRECT speed
	sort.Slice(ramPlan, func(i, j int) bool {
		return ramPlan[i].fileOrder < ramPlan[j].fileOrder
	})

	e.phase2WG.Add(1)
	go func() {
		defer e.phase2WG.Done()
		defer directFile.Close()

		// Allocate all Tier 2 512 MiB MADV_HUGEPAGE off-heap mmap segments (lazy fault on O_DIRECT write per Section 4.2 #3!)
		for i := 0; i < numRAMSegs; i++ {
			if e.phase2Cancel.Load() {
				return
			}
			seg, err := AllocRAMSegment(0) // 0 pre-touch: fault hidden behind O_DIRECT writes!
			if err != nil {
				return
			}
			e.ramSegs[i] = seg
		}

		// 4 parallel O_DIRECT workers reading cold complement experts into Tier 2 HugePage segments
		const numReaders = 4
		var nextIdx atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < numReaders; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				bounce, err := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
				if err != nil {
					return
				}
				defer syscall.Munmap(bounce)
				for {
					if e.phase2Cancel.Load() {
						return
					}
					idx := int(nextIdx.Add(1) - 1)
					if idx >= len(ramPlan) {
						return
					}
					ent := ramPlan[idx]
					seg := e.ramSegs[ent.segIdx]
					if seg == nil {
						return
					}
					dst := seg.Mem[ent.segOff : ent.segOff+ent.blobSz]
					if err := directReadInto(directFD, ent.gFileOff, dst[0:ent.gSz], bounce); err != nil {
						return
					}
					if err := directReadInto(directFD, ent.uFileOff, dst[ent.aG:ent.aG+ent.uSz], bounce); err != nil {
						return
					}
					if err := directReadInto(directFD, ent.dFileOff, dst[ent.aG+ent.aU:ent.aG+ent.aU+ent.dSz], bounce); err != nil {
						return
					}
					// Atomically publish Tier 2 HugePage pointers under expertLocMu
					e.locMu.Lock()
					loc := &e.expertLocs[ent.flat]
					if loc.Tier != TierVRAM {
						loc.SegIdx = ent.segIdx
						loc.Offset = ent.segOff
						loc.PtrGate = unsafe.Pointer(&dst[0])
						loc.PtrUp = unsafe.Pointer(&dst[ent.aG])
						loc.PtrDown = unsafe.Pointer(&dst[ent.aG+ent.aU])
					}
					e.locMu.Unlock()
				}
			}()
		}
		wg.Wait()
		if !e.phase2Cancel.Load() {
			e.Metrics.Phase2RAMReady.Store(true)
		}
	}()

	return nil
}

// WaitPhase2RAM blocks until the Stage-2 background Tier-2 HugePage RAM expansion completes.
func (e *Engine) WaitPhase2RAM() {
	if e != nil {
		e.phase2WG.Wait()
	}
}
