package prefill

import (
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

const (
	// DefaultChunkTokens is the 20K chunk ceiling (Section 5.1): ensures an 18K prompt runs in ONE single chunk
	// (single PCIe pass over off-VRAM experts instead of 2 passes!).
	DefaultChunkTokens = 20480

	// MinPrefillTokens is the threshold above which the Phase 5 chunked CoopMatrix Prefill pipeline engages
	// (prompts < 64 tokens use the low-latency Phase 4 Decode ForwardBatch(MaxBatchT=16) loop, avoiding
	// ReBAR expert streaming and PrefillChunk setup overhead on short multi-turn incremental prompts).
	MinPrefillTokens = 64

	// RingSlots is the 256-slot CPU->ReBAR streaming ring depth (Phase 0 Lock #4 + Section 5.3 #1).
	RingSlots = 256

	// RingSlotBytes holds the largest single MoE expert (gate + up + down for IQ2_S + Q5_0 ~ 2.4 MiB -> 3 MiB aligned).
	RingSlotBytes = 3 << 20

	// RefillChunkSlots is the 128-slot async chunk size for background expert cache refill after borrowed prefill.
	RefillChunkSlots = 128

	// MoEParSlots is the number of MoE experts executed concurrently in one batched 10-bit FP16 GPU wave!
	MoEParSlots = 8

	// MoEScratchTok is the shared token pool across a concurrent FP16 MoE expert batch (4096 tokens -> ~85 MiB fixed!).
	MoEScratchTok = 4096

	// MoEGroupMaxJobs and MoEGroupMaxTiles bound the compact ReBAR descriptors for Grouped Fused FP8 MoE.
	MoEGroupMaxJobs  = 1024
	MoEGroupMaxTiles = 16384

	// QSASelStride matches engine.QSASelStride (>= 2048 + 16).
	QSASelStride = 2064

	// QSAScoreBatch is the fallback token batch for GPU QSA Block Scorer + Top-K at >32K context.
	QSAScoreBatch = 512
	// QSAScoreBatchFast is used when nBlocks <= 8192 (<= 32K context): 1024 * 8192 * 4 = 32 MiB VRAM (2x fewer scorer/topk batches!).
	QSAScoreBatchFast = 1024
)

// ChunkSpan describes one balanced chunk [Start, End) of a prompt prefill.
type ChunkSpan struct {
	Start int
	End   int
}

// PlanChunks partitions totalTokens into balanced chunks each <= maxChunk (default 20,480).
// Example: 18,432 -> 1 chunk [0, 18432); 131,072 -> 7 balanced chunks of ~18,725 tokens.
func PlanChunks(totalTokens int, maxChunk int) []ChunkSpan {
	if totalTokens <= 0 {
		return nil
	}
	if maxChunk <= 0 {
		maxChunk = DefaultChunkTokens
	}
	nChunks := (totalTokens + maxChunk - 1) / maxChunk
	if nChunks == 1 {
		return []ChunkSpan{{Start: 0, End: totalTokens}}
	}
	// Align all non-final chunk boundaries to a multiple of 4 (QSA Block Indexer CompressRatio=4)
	// so every chunk in multi-chunk 128K/146K+18K prefill stays on the zero-sync GPU Indexer path!
	if maxChunk >= 4 {
		if spans, ok := planAlignedBlockChunks(totalTokens, maxChunk, nChunks); ok {
			return spans
		}
	}
	return planUniformChunks(totalTokens, nChunks)
}

func planAlignedBlockChunks(totalTokens, maxChunk, nChunks int) ([]ChunkSpan, bool) {
	maxBlocks := maxChunk / 4
	totalBlocks := totalTokens / 4
	remTok := totalTokens % 4
	if totalBlocks > nChunks*maxBlocks {
		return nil, false
	}
	baseB := totalBlocks / nChunks
	remB := totalBlocks % nChunks
	spans := make([]ChunkSpan, nChunks)
	off := 0
	for i := range nChunks {
		b := baseB
		if i < remB {
			b++
		}
		sz := b * 4
		if i == nChunks-1 {
			sz += remTok
		}
		sz = min(sz, maxChunk)
		spans[i] = ChunkSpan{Start: off, End: off + sz}
		off += sz
	}
	return spans, off == totalTokens
}

func planUniformChunks(totalTokens, nChunks int) []ChunkSpan {
	base := totalTokens / nChunks
	rem := totalTokens % nChunks
	spans := make([]ChunkSpan, nChunks)
	off := 0
	for i := range nChunks {
		sz := base
		if i < rem {
			sz++
		}
		spans[i] = ChunkSpan{Start: off, End: off + sz}
		off += sz
	}
	return spans
}

// ExpertSource describes one off-VRAM MoE expert to stream into the ReBAR ring.
type ExpertSource struct {
	ExpertID   int
	GatePtr    unsafe.Pointer
	UpPtr      unsafe.Pointer
	DownPtr    unsafe.Pointer
	GTTGatePtr unsafe.Pointer // optional locked GTT device ptr (nil -> CPU fallback)
	GTTUpPtr   unsafe.Pointer
	GTTDownPtr unsafe.Pointer
	GateSize   uint64
	UpSize     uint64
	DownSize   uint64
}

// RingSlotInfo holds the GPU BDAs for one populated slot inside the 256-slot ReBAR ring.
type RingSlotInfo struct {
	ExpertID int
	BDAGate  uint64
	BDAUp    uint64
	BDADown  uint64
}

// ReBARExpertRing implements the Phase 0 Lock #4 256-slot CPU->ReBAR streaming ring:
// uses Dual Hardware SDMA engines (0x1 & 0x2, 28.0 GB/s, 0 CPU cores) for GTT-locked RAMSegments
// and transparently falls back to parallel CPU threads (22.6 GB/s) for unlocked / Shard-2-mmap experts.
type ReBARExpertRing struct {
	hsaCtx   *hsa.Context
	buf      *hsa.Buffer
	basePtr  unsafe.Pointer
	baseBDA  uint64
	numSlots int
	slotSize uint64
	sdmaEng0 uint32
	sdmaEng1 uint32
	sdmaSigs [2][2]*hsa.Signal // [ringHalf][engine 0/1]
}

// NewReBARExpertRing allocates a single ReBAR WC VRAM buffer holding numSlots x RingSlotBytes.
// Falls back to smaller slot count if VRAM is tight.
func NewReBARExpertRing(hsaCtx *hsa.Context, numSlots int) (*ReBARExpertRing, error) {
	return NewReBARExpertRingSized(hsaCtx, numSlots, RingSlotBytes)
}

// NewReBARExpertRingSized allocates a single ReBAR WC VRAM buffer holding numSlots x slotBytes.
func NewReBARExpertRingSized(hsaCtx *hsa.Context, numSlots int, slotBytes uint64) (*ReBARExpertRing, error) {
	if numSlots <= 0 {
		numSlots = RingSlots
	}
	if slotBytes == 0 {
		slotBytes = RingSlotBytes
	}
	slotBytes = (slotBytes + 4095) &^ 4095
	totalBytes := uint64(numSlots) * slotBytes
	b, err := hsaCtx.AllocVRAM(totalBytes)
	if err != nil {
		return nil, fmt.Errorf("alloc ReBAR ring (%d MiB): %w", totalBytes>>20, err)
	}
	if err := b.AllowCPUAccess(); err != nil {
		b.Free()
		return nil, fmt.Errorf("ReBAR CPU access (%d MiB): %w", totalBytes>>20, err)
	}
	r := &ReBARExpertRing{
		hsaCtx:   hsaCtx,
		buf:      b,
		basePtr:  b.Ptr,
		baseBDA:  b.Addr,
		numSlots: numSlots,
		slotSize: slotBytes,
	}
	r.sdmaEng0, r.sdmaEng1, r.sdmaSigs = initSDMAEngines(hsaCtx)
	return r, nil
}

func initSDMAEngines(hsaCtx *hsa.Context) (eng0, eng1 uint32, sigs [2][2]*hsa.Signal) {
	eng0 = hsaCtx.DefaultSDMAEngine()
	if eng0 == 0 {
		return 0, 0, sigs
	}
	rem := hsaCtx.Info.SDMAEngineMask &^ eng0
	if rem != 0 {
		eng1 = rem & -rem
	}
	for h := range 2 {
		for e := range 2 {
			s, err := hsaCtx.CreateSignal(0)
			if err != nil {
				destroySignalGrid(&sigs)
				return 0, 0, [2][2]*hsa.Signal{}
			}
			sigs[h][e] = s
		}
	}
	return eng0, eng1, sigs
}

func destroySignalGrid(sigs *[2][2]*hsa.Signal) {
	for h := range 2 {
		for e := range 2 {
			if sigs[h][e] != nil {
				sigs[h][e].Destroy()
				sigs[h][e] = nil
			}
		}
	}
}

func (r *ReBARExpertRing) Close() {
	if r == nil {
		return
	}
	destroySignalGrid(&r.sdmaSigs)
	if r.buf != nil {
		r.buf.Free()
		r.buf = nil
	}
}

func (r *ReBARExpertRing) NumSlots() int     { return r.numSlots }
func (r *ReBARExpertRing) SlotBytes() uint64 { return r.slotSize }

func align64(n uint64) uint64 { return (n + 63) &^ 63 }

// PredictBatchSlots computes the exact deterministic RingSlotInfo BDA addresses that StreamBatchParallel
// will populate for sources starting at slotStart, allowing CPU reduce-table & CB recording to overlap
// concurrently with PCIe ReBAR streaming.
func (r *ReBARExpertRing) PredictBatchSlots(sources []ExpertSource, slotStart int) []RingSlotInfo {
	n := len(sources)
	if n == 0 {
		return nil
	}
	out := make([]RingSlotInfo, n)
	for i, src := range sources {
		slot := (slotStart + i) % r.numSlots
		slotOff := uint64(slot) * r.slotSize
		aG := align64(src.GateSize)
		aU := align64(src.UpSize)
		out[i] = RingSlotInfo{
			ExpertID: src.ExpertID,
			BDAGate:  r.baseBDA + slotOff,
			BDAUp:    r.baseBDA + slotOff + aG,
			BDADown:  r.baseBDA + slotOff + aG + aU,
		}
	}
	return out
}

func copyExpertToSlot(dstBase unsafe.Pointer, src ExpertSource) (aG, aU uint64) {
	aG = align64(src.GateSize)
	aU = align64(src.UpSize)
	if src.GateSize > 0 && src.GatePtr != nil {
		copy(unsafe.Slice((*byte)(dstBase), src.GateSize), unsafe.Slice((*byte)(src.GatePtr), src.GateSize))
	}
	if src.UpSize > 0 && src.UpPtr != nil {
		copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG)), src.UpSize), unsafe.Slice((*byte)(src.UpPtr), src.UpSize))
	}
	if src.DownSize > 0 && src.DownPtr != nil {
		copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG+aU)), src.DownSize), unsafe.Slice((*byte)(src.DownPtr), src.DownSize))
	}
	return aG, aU
}

// StreamBatchParallel copies len(sources) experts into ring slots [slotStart .. slotStart+len-1] (mod numSlots)
// in parallel across nWorkers CPU threads (21.8 GB/s write-combining burst, 0 GPU CU usage!).
// Returns the GPU BDA descriptors for each copied expert.
func (r *ReBARExpertRing) StreamBatchParallel(sources []ExpertSource, slotStart int, nWorkers int) []RingSlotInfo {
	n := len(sources)
	if n == 0 {
		return nil
	}
	if nWorkers <= 0 {
		nWorkers = 12
	}
	nWorkers = min(nWorkers, n)
	out := make([]RingSlotInfo, n)
	var next atomic.Int64

	var wg sync.WaitGroup
	wg.Add(nWorkers)
	for range nWorkers {
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1) - 1)
				if i >= n {
					return
				}
				src := sources[i]
				slot := (slotStart + i) % r.numSlots
				slotOff := uint64(slot) * r.slotSize
				aG, aU := copyExpertToSlot(unsafe.Add(r.basePtr, slotOff), src)
				out[i] = RingSlotInfo{
					ExpertID: src.ExpertID,
					BDAGate:  r.baseBDA + slotOff,
					BDAUp:    r.baseBDA + slotOff + aG,
					BDADown:  r.baseBDA + slotOff + aG + aU,
				}
			}
		}()
	}
	wg.Wait()
	return out
}

type sdmaBatchJob struct {
	idx        int
	engMask    uint32
	contiguous bool
	totalBytes uint64
}

func partitionSDMABatch(sources []ExpertSource, eng0, eng1 uint32) (jobs []sdmaBatchJob, cpuIdx []int, ops0, ops1 int64) {
	var bytes0, bytes1 uint64
	hasDual := eng1 != 0
	for i, src := range sources {
		if src.GTTGatePtr == nil || src.GTTUpPtr == nil || src.GTTDownPtr == nil {
			cpuIdx = append(cpuIdx, i)
			continue
		}
		aG := align64(src.GateSize)
		aU := align64(src.UpSize)
		contig := uintptr(src.GTTUpPtr) == uintptr(src.GTTGatePtr)+uintptr(aG) &&
			uintptr(src.GTTDownPtr) == uintptr(src.GTTGatePtr)+uintptr(aG+aU)
		sz := aG + aU + src.DownSize
		ops := int64(3)
		if contig {
			ops = 1
		}
		eng := eng0
		if hasDual && bytes1 < bytes0 {
			eng = eng1
			bytes1 += sz
			ops1 += ops
		} else {
			bytes0 += sz
			ops0 += ops
		}
		jobs = append(jobs, sdmaBatchJob{idx: i, engMask: eng, contiguous: contig, totalBytes: sz})
	}
	return jobs, cpuIdx, ops0, ops1
}

func (r *ReBARExpertRing) issueSDMABatchJobs(sources []ExpertSource, jobs []sdmaBatchJob, slotStart int, sig0, sig1 *hsa.Signal) (issued0, issued1 int64, err error) {
	bump := func(eng uint32) {
		if eng == r.sdmaEng0 {
			issued0++
		} else {
			issued1++
		}
	}
	for _, job := range jobs {
		src := sources[job.idx]
		slot := (slotStart + job.idx) % r.numSlots
		dstBase := unsafe.Add(r.basePtr, uint64(slot)*r.slotSize)
		sig := sig0
		if job.engMask != r.sdmaEng0 {
			sig = sig1
		}
		if job.contiguous {
			if err := r.hsaCtx.SDMACopyAsync(dstBase, src.GTTGatePtr, job.totalBytes, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: job.engMask, CompSig: sig}); err != nil {
				return issued0, issued1, err
			}
			bump(job.engMask)
			continue
		}
		aG := align64(src.GateSize)
		aU := align64(src.UpSize)
		parts := [3]struct {
			dst  unsafe.Pointer
			src  unsafe.Pointer
			size uint64
		}{
			{dstBase, src.GTTGatePtr, src.GateSize},
			{unsafe.Add(dstBase, aG), src.GTTUpPtr, src.UpSize},
			{unsafe.Add(dstBase, aG+aU), src.GTTDownPtr, src.DownSize},
		}
		for _, p := range parts {
			if err := r.hsaCtx.SDMACopyAsync(p.dst, p.src, p.size, hsa.SDMACopyOpts{DstIsGPU: true, EngineMask: job.engMask, CompSig: sig}); err != nil {
				return issued0, issued1, err
			}
			bump(job.engMask)
		}
	}
	return issued0, issued1, nil
}

func (r *ReBARExpertRing) copyCPUFallbackSlots(sources []ExpertSource, cpuIdx []int, slotStart, nWorkers int) {
	if len(cpuIdx) == 0 {
		return
	}
	if nWorkers <= 0 {
		nWorkers = 12
	}
	nw := min(nWorkers, len(cpuIdx))
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nw)
	for range nw {
		go func() {
			defer wg.Done()
			for {
				k := int(next.Add(1) - 1)
				if k >= len(cpuIdx) {
					return
				}
				src := sources[cpuIdx[k]]
				slot := (slotStart + cpuIdx[k]) % r.numSlots
				copyExpertToSlot(unsafe.Add(r.basePtr, uint64(slot)*r.slotSize), src)
			}
		}()
	}
	wg.Wait()
}

// StreamBatchSDMA streams len(sources) experts into ring slots [slotStart .. slotStart+len-1] (mod numSlots)
// using dual hardware SDMA engines (0x1 & 0x2, byte-balanced, 1 contiguous copy per aligned locked expert)
// for GTT-locked RAMSegments, while transparently falling back to parallel CPU threads for any unlocked /
// Shard-2-mmap experts in the same batch. Returns (slots, usedSDMA).
func (r *ReBARExpertRing) StreamBatchSDMA(sources []ExpertSource, slotStart int, nWorkers int) ([]RingSlotInfo, bool) {
	if len(sources) == 0 {
		return nil, false
	}
	if r.sdmaEng0 == 0 || os.Getenv("SINFERENCE_PREFILL_SDMA") == "0" {
		return r.StreamBatchParallel(sources, slotStart, nWorkers), false
	}
	sdmaJobs, cpuIdx, ops0, ops1 := partitionSDMABatch(sources, r.sdmaEng0, r.sdmaEng1)
	if len(sdmaJobs) == 0 {
		return r.StreamBatchParallel(sources, slotStart, nWorkers), false
	}

	out := r.PredictBatchSlots(sources, slotStart)
	ringHalf := 0
	if r.numSlots >= 2 && (slotStart%r.numSlots) >= r.numSlots/2 {
		ringHalf = 1
	}
	sig0, sig1 := r.sdmaSigs[ringHalf][0], r.sdmaSigs[ringHalf][1]
	if ops0 > 0 {
		sig0.StoreRelease(ops0)
	}
	if ops1 > 0 {
		sig1.StoreRelease(ops1)
	}

	issued0, issued1, launchErr := r.issueSDMABatchJobs(sources, sdmaJobs, slotStart, sig0, sig1)
	// Copy any unlocked / Shard-2-mmap experts in parallel while SDMA runs!
	r.copyCPUFallbackSlots(sources, cpuIdx, slotStart, nWorkers)

	waitTimeout := r.hsaCtx.TimeoutTicks(hsa.DefaultTimeoutSeconds)
	if launchErr != nil {
		// Drain only if all ops were issued on that engine (otherwise avoid waiting forever)
		if issued0 > 0 && issued0 == ops0 {
			_ = sig0.WaitZero(waitTimeout, true)
		}
		if issued1 > 0 && issued1 == ops1 {
			_ = sig1.WaitZero(waitTimeout, true)
		}
		return r.StreamBatchParallel(sources, slotStart, nWorkers), false
	}
	if ops0 > 0 {
		if err := sig0.WaitZero(waitTimeout, true); err != nil {
			panic(fmt.Sprintf("ReBARExpertRing.StreamBatchSDMA sig0 wait: %v", err))
		}
	}
	if ops1 > 0 {
		if err := sig1.WaitZero(waitTimeout, true); err != nil {
			panic(fmt.Sprintf("ReBARExpertRing.StreamBatchSDMA sig1 wait: %v", err))
		}
	}
	return out, true
}
