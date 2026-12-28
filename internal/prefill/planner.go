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
		maxBlocks := maxChunk / 4
		totalBlocks := totalTokens / 4
		remTok := totalTokens % 4
		if totalBlocks <= nChunks*maxBlocks {
			baseB := totalBlocks / nChunks
			remB := totalBlocks % nChunks
			spans := make([]ChunkSpan, nChunks)
			off := 0
			for i := 0; i < nChunks; i++ {
				b := baseB
				if i < remB {
					b++
				}
				sz := b * 4
				if i == nChunks-1 {
					sz += remTok
				}
				if sz > maxChunk {
					sz = maxChunk
				}
				spans[i] = ChunkSpan{Start: off, End: off + sz}
				off += sz
			}
			if off == totalTokens {
				return spans
			}
		}
	}
	base := totalTokens / nChunks
	rem := totalTokens % nChunks
	spans := make([]ChunkSpan, nChunks)
	off := 0
	for i := 0; i < nChunks; i++ {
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
	if eng0 := hsaCtx.DefaultSDMAEngine(); eng0 != 0 {
		rem := hsaCtx.Info.SDMAEngineMask &^ eng0
		eng1 := uint32(0)
		if rem != 0 {
			eng1 = rem & -rem
		}
		var sigs [2][2]*hsa.Signal
		ok := true
		for h := 0; h < 2 && ok; h++ {
			for e := 0; e < 2 && ok; e++ {
				s, errSig := hsaCtx.CreateSignal(0)
				if errSig != nil {
					ok = false
					break
				}
				sigs[h][e] = s
			}
		}
		if ok {
			r.sdmaEng0 = eng0
			r.sdmaEng1 = eng1
			r.sdmaSigs = sigs
		} else {
			for h := 0; h < 2; h++ {
				for e := 0; e < 2; e++ {
					if sigs[h][e] != nil {
						sigs[h][e].Destroy()
					}
				}
			}
		}
	}
	return r, nil
}

func (r *ReBARExpertRing) Close() {
	if r == nil {
		return
	}
	for h := 0; h < 2; h++ {
		for e := 0; e < 2; e++ {
			if r.sdmaSigs[h][e] != nil {
				r.sdmaSigs[h][e].Destroy()
				r.sdmaSigs[h][e] = nil
			}
		}
	}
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
	if nWorkers > n {
		nWorkers = n
	}
	out := make([]RingSlotInfo, n)
	var next atomic.Int64

	var wg sync.WaitGroup
	wg.Add(nWorkers)
	for w := 0; w < nWorkers; w++ {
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

				aG := align64(src.GateSize)
				aU := align64(src.UpSize)
				dstBase := unsafe.Add(r.basePtr, slotOff)

				if src.GateSize > 0 && src.GatePtr != nil {
					copy(unsafe.Slice((*byte)(dstBase), src.GateSize), unsafe.Slice((*byte)(src.GatePtr), src.GateSize))
				}
				if src.UpSize > 0 && src.UpPtr != nil {
					copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG)), src.UpSize), unsafe.Slice((*byte)(src.UpPtr), src.UpSize))
				}
				if src.DownSize > 0 && src.DownPtr != nil {
					copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG+aU)), src.DownSize), unsafe.Slice((*byte)(src.DownPtr), src.DownSize))
				}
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

// StreamBatchSDMA streams len(sources) experts into ring slots [slotStart .. slotStart+len-1] (mod numSlots)
// using dual hardware SDMA engines (0x1 & 0x2, byte-balanced, 1 contiguous copy per aligned locked expert)
// for GTT-locked RAMSegments, while transparently falling back to parallel CPU threads for any unlocked /
// Shard-2-mmap experts in the same batch. Returns (slots, usedSDMA).
func (r *ReBARExpertRing) StreamBatchSDMA(sources []ExpertSource, slotStart int, nWorkers int) ([]RingSlotInfo, bool) {
	n := len(sources)
	if n == 0 {
		return nil, false
	}
	if r.sdmaEng0 == 0 || os.Getenv("SINFERENCE_PREFILL_SDMA") == "0" {
		return r.StreamBatchParallel(sources, slotStart, nWorkers), false
	}
	type sdmaJob struct {
		idx        int
		engMask    uint32
		contiguous bool
		totalBytes uint64
	}
	var sdmaJobs []sdmaJob
	var cpuIdx []int
	var bytes0, bytes1 uint64
	var ops0, ops1 int64
	hasDual := r.sdmaEng1 != 0

	for i, src := range sources {
		if src.GTTGatePtr != nil && src.GTTUpPtr != nil && src.GTTDownPtr != nil {
			aG := align64(src.GateSize)
			aU := align64(src.UpSize)
			contig := uintptr(src.GTTUpPtr) == uintptr(src.GTTGatePtr)+uintptr(aG) &&
				uintptr(src.GTTDownPtr) == uintptr(src.GTTGatePtr)+uintptr(aG+aU)
			sz := aG + aU + src.DownSize
			ops := int64(3)
			if contig {
				ops = 1
			}
			eng := r.sdmaEng0
			if hasDual && bytes1 < bytes0 {
				eng = r.sdmaEng1
				bytes1 += sz
				ops1 += ops
			} else {
				bytes0 += sz
				ops0 += ops
			}
			sdmaJobs = append(sdmaJobs, sdmaJob{
				idx:        i,
				engMask:    eng,
				contiguous: contig,
				totalBytes: sz,
			})
		} else {
			cpuIdx = append(cpuIdx, i)
		}
	}
	if len(sdmaJobs) == 0 {
		return r.StreamBatchParallel(sources, slotStart, nWorkers), false
	}

	out := r.PredictBatchSlots(sources, slotStart)
	ringHalf := 0
	if r.numSlots >= 2 && (slotStart%r.numSlots) >= r.numSlots/2 {
		ringHalf = 1
	}
	sig0 := r.sdmaSigs[ringHalf][0]
	sig1 := r.sdmaSigs[ringHalf][1]
	if ops0 > 0 {
		sig0.StoreRelease(ops0)
	}
	if ops1 > 0 {
		sig1.StoreRelease(ops1)
	}

	var issued0, issued1 int64
	var launchErr error
	for _, job := range sdmaJobs {
		src := sources[job.idx]
		slot := (slotStart + job.idx) % r.numSlots
		dstBase := unsafe.Add(r.basePtr, uint64(slot)*r.slotSize)
		sig := sig0
		if job.engMask != r.sdmaEng0 {
			sig = sig1
		}
		if job.contiguous {
			if err := r.hsaCtx.SDMACopyAsync(dstBase, true, src.GTTGatePtr, false, job.totalBytes, job.engMask, nil, sig); err != nil {
				launchErr = err
				break
			}
			if job.engMask == r.sdmaEng0 {
				issued0++
			} else {
				issued1++
			}
		} else {
			aG := align64(src.GateSize)
			aU := align64(src.UpSize)
			if err := r.hsaCtx.SDMACopyAsync(dstBase, true, src.GTTGatePtr, false, src.GateSize, job.engMask, nil, sig); err != nil {
				launchErr = err
				break
			}
			if job.engMask == r.sdmaEng0 {
				issued0++
			} else {
				issued1++
			}
			if err := r.hsaCtx.SDMACopyAsync(unsafe.Add(dstBase, aG), true, src.GTTUpPtr, false, src.UpSize, job.engMask, nil, sig); err != nil {
				launchErr = err
				break
			}
			if job.engMask == r.sdmaEng0 {
				issued0++
			} else {
				issued1++
			}
			if err := r.hsaCtx.SDMACopyAsync(unsafe.Add(dstBase, aG+aU), true, src.GTTDownPtr, false, src.DownSize, job.engMask, nil, sig); err != nil {
				launchErr = err
				break
			}
			if job.engMask == r.sdmaEng0 {
				issued0++
			} else {
				issued1++
			}
		}
	}

	// Copy any unlocked / Shard-2-mmap experts in parallel while SDMA runs!
	if len(cpuIdx) > 0 {
		nw := nWorkers
		if nw <= 0 {
			nw = 12
		}
		if nw > len(cpuIdx) {
			nw = len(cpuIdx)
		}
		var next atomic.Int64
		var wg sync.WaitGroup
		wg.Add(nw)
		for w := 0; w < nw; w++ {
			go func() {
				defer wg.Done()
				for {
					k := int(next.Add(1) - 1)
					if k >= len(cpuIdx) {
						return
					}
					src := sources[cpuIdx[k]]
					slot := (slotStart + cpuIdx[k]) % r.numSlots
					dstBase := unsafe.Add(r.basePtr, uint64(slot)*r.slotSize)
					aG := align64(src.GateSize)
					aU := align64(src.UpSize)
					if src.GateSize > 0 && src.GatePtr != nil {
						copy(unsafe.Slice((*byte)(dstBase), src.GateSize), unsafe.Slice((*byte)(src.GatePtr), src.GateSize))
					}
					if src.UpSize > 0 && src.UpPtr != nil {
						copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG)), src.UpSize), unsafe.Slice((*byte)(src.UpPtr), src.UpSize))
					}
					if src.DownSize > 0 && src.DownPtr != nil {
						copy(unsafe.Slice((*byte)(unsafe.Add(dstBase, aG+aU)), src.DownSize), unsafe.Slice((*byte)(src.DownPtr), src.DownSize))
					}
				}
			}()
		}
		wg.Wait()
	}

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

// Workspace manages the dedicated VRAM `own_region` for chunked Prefill (Section 5.3 #2),
// sizing all intermediate tensors for up to maxT tokens cleanly in pure GDDR6 VRAM with buffer aliasing.
type Workspace struct {
	hsaCtx   *hsa.Context
	maxT     int
	bufs     []*hsa.Buffer
	hostBufs []*hsa.Buffer

	// Core activation buffers in pure GDDR6 VRAM:
	// RFull [maxT, 4, 2560] f32 is used for exact layers 0 & 40..47, and ALIASSES RQ16 + RQ16Scale
	// (21,760 B/tok <= 40,960 B/tok) in-place during layers 1..39 -> saves 425 MiB at 20K!
	RFull        *hsa.Buffer // [maxT, 4, 2560] f32 (also hosts RQ16 + RQ16Scale for layers 1..39!)
	RQ16BDA      uint64      // aliased to RFull.Addr
	RQ16ScaleBDA uint64      // aliased to RFull.Addr + align64(maxT * 10240 * 2)
	X            *hsa.Buffer // [maxT, 2560] f32 (mixed_h, also PLE decoded emb)
	XFP16        *hsa.Buffer // [maxT, 2560] fp16 (XCACHE 10-bit lossless FP16, reused across K=2560 Dense)

	// HC intermediates
	Lo      *hsa.Buffer // [maxT, 320] f32
	PrevOut *hsa.Buffer // [maxT, 2560] f32
	PrevInj *hsa.Buffer // [maxT, 4] f32

	// MoE Q16 combined output Dm (layers 1..39)
	DmQ16      *hsa.Buffer // [maxT, 2560] s16
	DmQ16Scale *hsa.Buffer // [maxT, 80] f32

	// Aliased large chunk activation buffers (mutually exclusive lifetimes across HC / PLE / GDN / QSA / Fused MoE!):
	Buf12K *hsa.Buffer
	Buf10K *hsa.Buffer
	Buf6K  *hsa.Buffer
	Alpha  *hsa.Buffer // [maxT, 48] f32
	Beta   *hsa.Buffer // [maxT, 48] f32
	ShDot  *hsa.Buffer // [maxT] f32

	// Fixed-size shared Dense FP16 scratch (60 MiB)
	WFP16 *hsa.Buffer // 12288 * 2560 * 2 B (60 MiB)

	// Compact ReBAR descriptors for Grouped Fused MoE (~180 KB total)
	MoEJobsBuf    *hsa.Buffer
	HMoEJobsBytes []byte
	MoETilesBuf   *hsa.Buffer
	HMoETilesU32  []uint32

	// Host-accessible staging buffers (HostFine SysRAM for CPU read/write, ReBAR write-only for bucket/reduce indices)
	HostR         *hsa.Buffer // [maxT, 10240] f32
	HHostR        []float32
	HHostRBytes   []byte
	Router        *hsa.Buffer // [maxT, 512] f32
	HRouter       []float32
	HostIdxK      *hsa.Buffer // [maxT, 128] f32
	HHostIdxK     []float32
	HostIdxQ      *hsa.Buffer // [maxT, 512] f32
	HHostIdxQ     []float32
	MoEBucketIdx  *hsa.Buffer // [maxT * 10] u32
	HMoEBucketI   []uint32
	MoEBucketWt   *hsa.Buffer // [maxT * 10] f32
	HMoEBucketW   []float32
	MoERedTokOff  *hsa.Buffer // [maxT * 10 * 2] u32
	HMoERedTokOff []uint32
	MoERedRow     *hsa.Buffer // [maxT * 10] u32
	HMoERedRow    []uint32
	MoERedWt      *hsa.Buffer // [maxT * 10] f32
	HMoERedWt     []float32
	Pos3D         *hsa.Buffer // [maxT * 3] u32
	HPos3D        []uint32

	// On-demand long-context QSA Block Indexer GPU buffers (grown lazily when nKV > 2051)
	qsaCapBlocks  int
	qsaVRAMBytes  uint64      // GDDR6 VRAM bytes currently held by QSA score buffers (included in TotalVRAMBytes!)
	QSAPooledK    *hsa.Buffer // [qsaCapBlocks, 128] f32 (HostFine staging for host<->GPU prefix sync)
	HQSAPooledK   []float32
	QSAPooledKDev *hsa.Buffer // [qsaCapBlocks, 128] f32 (PURE GDDR6)
	QSAPooledKS8  *hsa.Buffer // [qsaCapBlocks, 36 u32] packed S8+scale (144 B/block, PURE GDDR6)
	QSAScores     *hsa.Buffer // [QSAScoreBatch, qsaCapBlocks] f32 (PURE GDDR6)
	QSAGroupMax   *hsa.Buffer // [QSAScoreBatch, ceil(qsaCapBlocks/8)] f32 (PURE GDDR6)

	TotalVRAMBytes uint64
}

// EstimateWorkspaceBytes returns the pure DEVICE_LOCAL VRAM bytes required by NewWorkspace(maxT).
func EstimateWorkspaceBytes(maxT int) uint64 {
	return EstimateWorkspaceBytesExtra(maxT, 0)
}

// EstimateWorkspaceBytesExtra returns the pure DEVICE_LOCAL VRAM bytes required by NewWorkspaceWithExtraBuf10K.
func EstimateWorkspaceBytesExtra(maxT int, extraBuf10K uint64) uint64 {
	if maxT < 64 {
		maxT = 64
	}
	T := uint64(maxT)
	perTok := uint64(
		10240*4 + // RFull (aliases RQ16 + RQ16Scale for layers 1..39!)
			2560*4 + 2560*2 + // X + XFP16 (XCACHE)
			320*4 + 2560*4 + 4*4 + // Lo, PrevOut, PrevInj
			2560*2 + 80*4 + // DmQ16
			12800*4 + 10240*4 + 6144*4 + // Buf12K (exact 10*T FP16 rows for 1-flush MoE!), Buf10K, Buf6K (aliased for HC/GDN/QSA/FusedMoE!)
			48*4 + 48*4 + 4 + // Alpha, Beta, ShDot
			10*4*6, // ReBAR MoEBucketIdx/Wt + MoERedTokOff/Row/Wt
	)
	fixed := uint64(
		12288*2560*2 + // WFP16 (60 MiB)
			MoEGroupMaxJobs*48 + MoEGroupMaxTiles*8, // Grouped Fused MoE descriptors (~180 KB)
	)
	return T*perTok + fixed + align64(extraBuf10K)
}

// NewWorkspace allocates the dedicated `own_region` Prefill workspace for up to maxT tokens.
func NewWorkspace(hsaCtx *hsa.Context, maxT int) (*Workspace, error) {
	return NewWorkspaceWithExtraBuf10K(hsaCtx, maxT, 0)
}

// NewWorkspaceWithExtraBuf10K allocates the Prefill workspace with optional extra bytes appended to Buf10K.
func NewWorkspaceWithExtraBuf10K(hsaCtx *hsa.Context, maxT int, extraBuf10K uint64) (*Workspace, error) {
	if maxT < 64 {
		maxT = 64
	}
	w := &Workspace{hsaCtx: hsaCtx, maxT: maxT}

	allocDev := func(bytes uint64) (*hsa.Buffer, error) {
		bytes = align64(bytes)
		b, err := hsaCtx.AllocVRAM(bytes)
		if err != nil {
			return nil, err
		}
		w.bufs = append(w.bufs, b)
		w.TotalVRAMBytes += bytes
		return b, nil
	}
	allocHostF32 := func(nF32 int) (*hsa.Buffer, []float32, unsafe.Pointer, error) {
		bytes := align64(uint64(nF32) * 4)
		b, err := hsaCtx.AllocHostFine(bytes)
		if err != nil {
			return nil, nil, nil, err
		}
		w.hostBufs = append(w.hostBufs, b)
		return b, unsafe.Slice((*float32)(b.Ptr), nF32), b.Ptr, nil
	}
	allocReBAR := func(bytes uint64) (*hsa.Buffer, unsafe.Pointer, error) {
		bytes = align64(bytes)
		if b, err := hsaCtx.AllocVRAM(bytes); err == nil {
			if err := b.AllowCPUAccess(); err == nil {
				w.bufs = append(w.bufs, b)
				w.TotalVRAMBytes += bytes
				return b, b.Ptr, nil
			}
			b.Free()
		}
		b, err := hsaCtx.AllocHostFine(bytes)
		if err != nil {
			return nil, nil, err
		}
		w.hostBufs = append(w.hostBufs, b)
		return b, b.Ptr, nil
	}

	var err error
	T := uint64(maxT)
	if w.RFull, err = allocDev(T * 10240 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.RQ16BDA = w.RFull.Addr
	w.RQ16ScaleBDA = w.RFull.Addr + align64(T*10240*2)
	if w.X, err = allocDev(T * 2560 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.XFP16, err = allocDev(T * 2560 * 2); err != nil {
		w.Close()
		return nil, err
	}
	if w.Lo, err = allocDev(T * 320 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.PrevOut, err = allocDev(T * 2560 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.PrevInj, err = allocDev(T * 4 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.DmQ16, err = allocDev(T * 2560 * 2); err != nil {
		w.Close()
		return nil, err
	}
	if w.DmQ16Scale, err = allocDev(T * 80 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.Buf12K, err = allocDev(T * 12800 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.Buf10K, err = allocDev(T*10240*4 + align64(extraBuf10K)); err != nil {
		w.Close()
		return nil, err
	}
	if w.Buf6K, err = allocDev(T * 6144 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.Alpha, err = allocDev(T * 48 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.Beta, err = allocDev(T * 48 * 4); err != nil {
		w.Close()
		return nil, err
	}
	if w.ShDot, err = allocDev(T * 4); err != nil {
		w.Close()
		return nil, err
	}

	// Fixed-size Dense FP16 scratch (60 MiB) + compact Grouped Fused FP8 MoE ReBAR descriptors (~180 KB)
	if w.WFP16, err = allocDev(12288 * 2560 * 2); err != nil {
		w.Close()
		return nil, err
	}
	var pJobs, pTiles unsafe.Pointer
	if w.MoEJobsBuf, pJobs, err = allocReBAR(MoEGroupMaxJobs * 48); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoEJobsBytes = unsafe.Slice((*byte)(pJobs), MoEGroupMaxJobs*48)
	if w.MoETilesBuf, pTiles, err = allocReBAR(MoEGroupMaxTiles * 8); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoETilesU32 = unsafe.Slice((*uint32)(pTiles), MoEGroupMaxTiles*2)

	// Host-cached staging buffers (SysRAM)
	var pR unsafe.Pointer
	if w.HostR, w.HHostR, pR, err = allocHostF32(maxT * 10240); err != nil {
		w.Close()
		return nil, err
	}
	w.HHostRBytes = unsafe.Slice((*byte)(pR), maxT*10240*4)
	if w.Router, w.HRouter, _, err = allocHostF32(maxT * 512); err != nil {
		w.Close()
		return nil, err
	}
	if w.HostIdxK, w.HHostIdxK, _, err = allocHostF32(maxT * 128); err != nil {
		w.Close()
		return nil, err
	}
	if w.HostIdxQ, w.HHostIdxQ, _, err = allocHostF32(maxT * 512); err != nil {
		w.Close()
		return nil, err
	}

	var pBI, pBW, pRTO, pRR, pRW unsafe.Pointer
	if w.MoEBucketIdx, pBI, err = allocReBAR(T * 10 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoEBucketI = unsafe.Slice((*uint32)(pBI), maxT*10)
	if w.MoEBucketWt, pBW, err = allocReBAR(T * 10 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoEBucketW = unsafe.Slice((*float32)(pBW), maxT*10)
	if w.MoERedTokOff, pRTO, err = allocReBAR(T * 10 * 2 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoERedTokOff = unsafe.Slice((*uint32)(pRTO), maxT*10*2)
	if w.MoERedRow, pRR, err = allocReBAR(T * 10 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoERedRow = unsafe.Slice((*uint32)(pRR), maxT*10)
	if w.MoERedWt, pRW, err = allocReBAR(T * 10 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HMoERedWt = unsafe.Slice((*float32)(pRW), maxT*10)
	var pP3 unsafe.Pointer
	if w.Pos3D, pP3, err = allocReBAR(T * 3 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.HPos3D = unsafe.Slice((*uint32)(pP3), maxT*3)

	return w, nil
}

// EstimateQSAScoreBytes returns the DEVICE_LOCAL VRAM bytes and HOST_CACHED SysRAM bytes required
func qsaScoreBufSizes(capB int) (scoreBatch int, scBytes, gmBytes uint64) {
	nGrp := (capB + 7) / 8
	if capB <= 65536 {
		scoreBatch = QSAScoreBatchFast
		scBytes = align64(uint64(scoreBatch) * uint64(capB) * 2)
		gmBytes = align64(uint64(scoreBatch) * uint64(nGrp) * 4)
		// Coarse-to-Fine V5 (active at totalB > 24576) needs >= 76 MiB QSAScores (3072 tok x 12288 cand FP16 = 75.5 MiB)
		// and >= 32 MiB QSAGroupMax (CandBlocks 14.1 MiB + CoarseQ 2 MiB + Fine GM/SG 10.6 MiB).
		if capB > 24576 {
			if scBytes < (76 << 20) {
				scBytes = 76 << 20
			}
			if gmBytes < (32 << 20) {
				gmBytes = 32 << 20
			}
		}
		return
	}
	// >256K (512K..1M): Coarse-to-Fine V5 time-shares QSAScores between Coarse (<=288 tiles x capB FP16)
	// and Fine (2048 tok x 16384 cand FP16 = 64 MiB), saving 144 MiB VRAM at 1M while keeping fallback exact
	// scoring safe at scoreBatch=256 (256 x 262144 x 2 = 128 MiB <= 144 MiB, GM = 32 MiB)!
	scoreBatch = 256
	scBytes = align64(uint64(288) * uint64(capB) * 2)
	if minFine := uint64(76 << 20); scBytes < minFine {
		scBytes = minFine
	}
	gmBytes = 32 << 20
	if needGM := align64(uint64(scoreBatch) * uint64(nGrp) * 4); gmBytes < needGM {
		gmBytes = needGM
	}
	return
}

func qsaPooledKDevBytes(capB int) uint64 {
	// gpuIdxAligned writes only newB <= maxT/4 (~4,608 blocks = 2.3 MiB) relative to offset 0;
	// cap QSAPooledKDev at 8192 blocks (4 MiB) for >64K ctx -> saves 124 MiB VRAM at 1M!
	devB := capB
	if devB > 16384 {
		devB = 8192
	}
	return align64(uint64(devB * 128 * 4))
}

// EstimateQSAScoreBytes returns the (vramBytes, sysBytes) that will be allocated
// by EnsureQSAScoreBuffers(needBlocks).
func EstimateQSAScoreBytes(needBlocks int) (vramBytes, sysBytes uint64) {
	capB := 2048
	for capB < needBlocks {
		capB *= 2
	}
	pkBytes := align64(uint64(capB * 128 * 4))
	pkDevBytes := qsaPooledKDevBytes(capB)
	pkS8Bytes := align64(uint64(capB * 36 * 4))
	_, scBytes, gmBytes := qsaScoreBufSizes(capB)
	return pkDevBytes + pkS8Bytes + scBytes + gmBytes, pkBytes
}

// EnsureQSAScoreBuffers lazily allocates/grows the long-context QSA Block Indexer GPU buffers for >= needBlocks blocks.
// Accounts all DEVICE_LOCAL QSA score buffers into w.TotalVRAMBytes so own_region has zero off-book VRAM.
func (w *Workspace) EnsureQSAScoreBuffers(needBlocks int) error {
	if needBlocks <= w.qsaCapBlocks && w.QSAPooledK != nil {
		return nil
	}
	capB := 2048
	for capB < needBlocks {
		capB *= 2
	}
	if w.TotalVRAMBytes >= w.qsaVRAMBytes {
		w.TotalVRAMBytes -= w.qsaVRAMBytes
	} else {
		w.TotalVRAMBytes = 0
	}
	w.qsaVRAMBytes = 0
	if w.QSAPooledK != nil {
		w.QSAPooledK.Free()
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.QSAPooledKDev.Free()
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.QSAPooledKS8.Free()
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.QSAScores.Free()
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.QSAGroupMax.Free()
		w.QSAGroupMax = nil
	}
	w.qsaCapBlocks = 0

	pkBytes := align64(uint64(capB * 128 * 4))
	pk, err := w.hsaCtx.AllocHostFine(pkBytes)
	if err != nil {
		return err
	}
	pkDevBytes := qsaPooledKDevBytes(capB)
	pkDev, err := w.hsaCtx.AllocVRAM(pkDevBytes)
	if err != nil {
		pk.Free()
		return err
	}
	pkS8Bytes := align64(uint64(capB * 36 * 4))
	pkS8, err := w.hsaCtx.AllocVRAM(pkS8Bytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		return err
	}
	_, scBytes, gmBytes := qsaScoreBufSizes(capB)
	sc, err := w.hsaCtx.AllocVRAM(scBytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		pkS8.Free()
		return err
	}
	gm, err := w.hsaCtx.AllocVRAM(gmBytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		pkS8.Free()
		sc.Free()
		return err
	}
	w.QSAPooledK = pk
	w.HQSAPooledK = unsafe.Slice((*float32)(pk.Ptr), capB*128)
	w.QSAPooledKDev = pkDev
	w.QSAPooledKS8 = pkS8
	w.QSAScores = sc
	w.QSAGroupMax = gm
	w.qsaCapBlocks = capB
	w.qsaVRAMBytes = pkDevBytes + pkS8Bytes + scBytes + gmBytes
	w.TotalVRAMBytes += w.qsaVRAMBytes
	return nil
}

// QSACapBlocks returns the current block capacity of QSA score buffers (0 if unallocated).
func (w *Workspace) QSACapBlocks() int { return w.qsaCapBlocks }

// QSAVRAMBytes returns the currently allocated GDDR6 VRAM bytes for QSA score buffers.
func (w *Workspace) QSAVRAMBytes() uint64 { return w.qsaVRAMBytes }

// QSAScoreBatchTokens returns the active token batch size allocated in QSAScores/QSAGroupMax.
func (w *Workspace) QSAScoreBatchTokens() int {
	sb, _, _ := qsaScoreBufSizes(w.qsaCapBlocks)
	return sb
}

func (w *Workspace) MaxTokens() int { return w.maxT }

func (w *Workspace) Close() {
	if w == nil {
		return
	}
	if w.QSAPooledK != nil {
		w.QSAPooledK.Free()
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.QSAPooledKDev.Free()
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.QSAPooledKS8.Free()
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.QSAScores.Free()
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.QSAGroupMax.Free()
		w.QSAGroupMax = nil
	}
	for _, b := range w.bufs {
		b.Free()
	}
	for _, b := range w.hostBufs {
		b.Free()
	}
	w.bufs = nil
	w.hostBufs = nil
	w.qsaCapBlocks = 0
	w.qsaVRAMBytes = 0
	w.TotalVRAMBytes = 0
}
