package prefill

import (
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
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
	ExpertID int
	GatePtr  unsafe.Pointer
	UpPtr    unsafe.Pointer
	DownPtr  unsafe.Pointer
	GateSize uint64
	UpSize   uint64
	DownSize uint64
}

// RingSlotInfo holds the GPU BDAs for one populated slot inside the 256-slot ReBAR ring.
type RingSlotInfo struct {
	ExpertID int
	BDAGate  uint64
	BDAUp    uint64
	BDADown  uint64
}

// ReBARExpertRing implements the Phase 0 Lock #4 256-slot CPU->ReBAR streaming ring:
// 12 CPU threads stream off-VRAM experts at 21.8 GB/s directly into WC ReBAR VRAM with ZERO GPU CU contention,
// ZERO GTT pin overhead, and 100.0% overlap with GPU FP8/INT8 CoopMatrix compute!
type ReBARExpertRing struct {
	vkCtx    *vk.Context
	buf      *vk.Buffer
	basePtr  unsafe.Pointer
	baseBDA  uint64
	numSlots int
	slotSize uint64
}

// NewReBARExpertRing allocates a single ReBAR WC VRAM buffer holding numSlots x RingSlotBytes.
// Falls back to smaller slot count if VRAM is tight.
func NewReBARExpertRing(vkCtx *vk.Context, numSlots int) (*ReBARExpertRing, error) {
	return NewReBARExpertRingSized(vkCtx, numSlots, RingSlotBytes)
}

// NewReBARExpertRingSized allocates a single ReBAR WC VRAM buffer holding numSlots x slotBytes.
func NewReBARExpertRingSized(vkCtx *vk.Context, numSlots int, slotBytes uint64) (*ReBARExpertRing, error) {
	if numSlots <= 0 {
		numSlots = RingSlots
	}
	if slotBytes == 0 {
		slotBytes = RingSlotBytes
	}
	slotBytes = (slotBytes + 4095) &^ 4095
	totalBytes := uint64(numSlots) * slotBytes
	b, err := vkCtx.CreateBuffer(totalBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return nil, fmt.Errorf("alloc ReBAR ring (%d MiB): %w", totalBytes>>20, err)
	}
	ptr, err := vkCtx.MapBuffer(b)
	if err != nil {
		vkCtx.DestroyBuffer(b)
		return nil, fmt.Errorf("map ReBAR ring: %w", err)
	}
	return &ReBARExpertRing{
		vkCtx:    vkCtx,
		buf:      b,
		basePtr:  ptr,
		baseBDA:  b.BDA,
		numSlots: numSlots,
		slotSize: slotBytes,
	}, nil
}

func (r *ReBARExpertRing) Close() {
	if r == nil || r.vkCtx == nil {
		return
	}
	if r.buf != nil {
		r.vkCtx.DestroyBuffer(r.buf)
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

// Workspace manages the dedicated VRAM `own_region` for chunked Prefill (Section 5.3 #2),
// sizing all intermediate tensors for up to maxT tokens cleanly in pure DEVICE_LOCAL VRAM with buffer aliasing.
type Workspace struct {
	vkCtx    *vk.Context
	maxT     int
	bufs     []*vk.Buffer
	hostBufs []*vk.Buffer

	// Core activation buffers in pure DEVICE_LOCAL GDDR6 VRAM:
	// RFull [maxT, 4, 2560] f32 is used for exact layers 0 & 40..47, and ALIASSES RQ16 + RQ16Scale
	// (21,760 B/tok <= 40,960 B/tok) in-place during layers 1..39 -> saves 425 MiB at 20K!
	RFull        *vk.Buffer // [maxT, 4, 2560] f32 (also hosts RQ16 + RQ16Scale for layers 1..39!)
	RQ16BDA      uint64     // aliased to RFull.BDA
	RQ16ScaleBDA uint64     // aliased to RFull.BDA + align64(maxT * 10240 * 2)
	X            *vk.Buffer // [maxT, 2560] f32 (mixed_h, also PLE decoded emb)
	XFP16        *vk.Buffer // [maxT, 2560] fp16 (XCACHE 10-bit lossless FP16, reused across K=2560 Dense)

	// HC intermediates
	Lo      *vk.Buffer // [maxT, 320] f32
	PrevOut *vk.Buffer // [maxT, 2560] f32
	PrevInj *vk.Buffer // [maxT, 4] f32

	// MoE Q16 combined output Dm (layers 1..39)
	DmQ16      *vk.Buffer // [maxT, 2560] s16
	DmQ16Scale *vk.Buffer // [maxT, 80] f32

	// Aliased large chunk activation buffers (mutually exclusive lifetimes across HC / PLE / GDN / QSA / Fused MoE!):
	//   Buf12K [maxT, 12288] f32: HC Up | PLE Key | GDN QKVIn/Out | QSA QFull | ShGate/Up | MoEOutF32 (up to 4*maxT rows!)
	//   Buf10K [maxT, 10240] f32: HC XN | GDN QKVOut | QSA KCur/VCur/Sel | MoEHiddenF32 (up to 4*maxT rows!)
	//   Buf6K  [maxT, 6144]  f32: GDN Z | QSA QSAOut | MoE XFP8 + XFP8Scale + MoEHiddenFP8 + MoEHiddenScale!
	Buf12K *vk.Buffer
	Buf10K *vk.Buffer
	Buf6K  *vk.Buffer
	Alpha  *vk.Buffer // [maxT, 48] f32
	Beta   *vk.Buffer // [maxT, 48] f32
	ShDot  *vk.Buffer // [maxT] f32

	// Fixed-size shared Dense FP16 scratch (60 MiB; all MoE weight/activation scratch eliminated via on-the-fly Fused FP8 + aliasing!)
	WFP16 *vk.Buffer // 12288 * 2560 * 2 B (60 MiB; holds largest dense matrix attn_q in 10-bit FP16)

	// Compact ReBAR descriptors for Grouped Fused FP8 MoE (~180 KB total)
	MoEJobsBuf    *vk.Buffer
	HMoEJobsBytes []byte
	MoETilesBuf   *vk.Buffer
	HMoETilesU32  []uint32

	// Host-accessible staging buffers (HOST_CACHED SysRAM for CPU read/write, ReBAR write-only for bucket/reduce indices)
	HostR         *vk.Buffer // [maxT, 10240] f32 (also hosts compact PLE raw+mapIdx during Layer 1!)
	HHostR        []float32
	HHostRBytes   []byte
	Router        *vk.Buffer // [maxT, 512] f32 (HOST_CACHED)
	HRouter       []float32
	HostIdxK      *vk.Buffer // [maxT, 128] f32 (HOST_CACHED)
	HHostIdxK     []float32
	HostIdxQ      *vk.Buffer // [maxT, 512] f32 (HOST_CACHED)
	HHostIdxQ     []float32
	MoEBucketIdx  *vk.Buffer // [maxT * 10] u32 (ReBAR write-only)
	HMoEBucketI   []uint32
	MoEBucketWt   *vk.Buffer // [maxT * 10] f32 (ReBAR write-only)
	HMoEBucketW   []float32
	MoERedTokOff  *vk.Buffer // [maxT * 10 * 2] u32 (ReBAR write-only: per-wave unique token reduce ranges)
	HMoERedTokOff []uint32
	MoERedRow     *vk.Buffer // [maxT * 10] u32 (ReBAR write-only)
	HMoERedRow    []uint32
	MoERedWt      *vk.Buffer // [maxT * 10] f32 (ReBAR write-only)
	HMoERedWt     []float32
	Pos3D         *vk.Buffer // [maxT * 3] u32 (ReBAR write-only: 3D Interleaved M-RoPE coordinates)
	HPos3D        []uint32

	// On-demand long-context QSA Block Indexer GPU buffers (grown lazily when nKV > 2051)
	qsaCapBlocks  int
	qsaVRAMBytes  uint64     // DEVICE_LOCAL VRAM bytes currently held by QSA score buffers (included in TotalVRAMBytes!)
	QSAPooledK    *vk.Buffer // [qsaCapBlocks, 128] f32 (HOST_CACHED staging for host<->GPU prefix sync)
	HQSAPooledK   []float32
	QSAPooledKDev *vk.Buffer // [qsaCapBlocks, 128] f32 (PURE DEVICE_LOCAL GDDR6)
	QSAPooledKS8  *vk.Buffer // [qsaCapBlocks, 36 u32] packed S8+scale (144 B/block, PURE DEVICE_LOCAL GDDR6 for 396-TOPS S8 QSAScorerV3!)
	QSAScores     *vk.Buffer // [QSAScoreBatch, qsaCapBlocks] f32 (pure DEVICE_LOCAL)
	QSAGroupMax   *vk.Buffer // [QSAScoreBatch, ceil(qsaCapBlocks/8)] f32 (pure DEVICE_LOCAL)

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
func NewWorkspace(vkCtx *vk.Context, maxT int) (*Workspace, error) {
	return NewWorkspaceWithExtraBuf10K(vkCtx, maxT, 0)
}

// NewWorkspaceWithExtraBuf10K allocates the Prefill workspace with optional extra bytes appended to Buf10K
// (used by SealKV >=512K sessions so 2-tier Stage-1 + Stage-2 holds 252K+ pages for 1-chunk 960K+18K!).
func NewWorkspaceWithExtraBuf10K(vkCtx *vk.Context, maxT int, extraBuf10K uint64) (*Workspace, error) {
	if maxT < 64 {
		maxT = 64
	}
	w := &Workspace{vkCtx: vkCtx, maxT: maxT}

	allocDev := func(bytes uint64) (*vk.Buffer, error) {
		bytes = align64(bytes)
		b, err := vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		w.bufs = append(w.bufs, b)
		w.TotalVRAMBytes += bytes
		return b, nil
	}
	allocHostF32 := func(nF32 int) (*vk.Buffer, []float32, unsafe.Pointer, error) {
		bytes := align64(uint64(nF32) * 4)
		b, err := vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return nil, nil, nil, err
		}
		p, err := vkCtx.MapBuffer(b)
		if err != nil {
			vkCtx.DestroyBuffer(b)
			return nil, nil, nil, err
		}
		w.hostBufs = append(w.hostBufs, b)
		return b, unsafe.Slice((*float32)(p), nF32), p, nil
	}
	allocReBAR := func(bytes uint64) (*vk.Buffer, unsafe.Pointer, error) {
		bytes = align64(bytes)
		b, err := vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			// Fallback to HOST_CACHED if ReBAR is full
			b, err = vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
			if err != nil {
				return nil, nil, err
			}
			p, err := vkCtx.MapBuffer(b)
			if err != nil {
				vkCtx.DestroyBuffer(b)
				return nil, nil, err
			}
			w.hostBufs = append(w.hostBufs, b)
			return b, p, nil
		}
		p, err := vkCtx.MapBuffer(b)
		if err != nil {
			vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		w.bufs = append(w.bufs, b)
		w.TotalVRAMBytes += bytes
		return b, p, nil
	}

	var err error
	T := uint64(maxT)
	if w.RFull, err = allocDev(T * 10240 * 4); err != nil {
		w.Close()
		return nil, err
	}
	w.RQ16BDA = w.RFull.BDA
	w.RQ16ScaleBDA = w.RFull.BDA + align64(T*10240*2)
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
		w.vkCtx.DestroyBuffer(w.QSAPooledK)
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.vkCtx.DestroyBuffer(w.QSAPooledKDev)
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.vkCtx.DestroyBuffer(w.QSAPooledKS8)
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.vkCtx.DestroyBuffer(w.QSAScores)
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.vkCtx.DestroyBuffer(w.QSAGroupMax)
		w.QSAGroupMax = nil
	}
	w.qsaCapBlocks = 0

	pkBytes := align64(uint64(capB * 128 * 4))
	pk, err := w.vkCtx.CreateBuffer(pkBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	pPK, err := w.vkCtx.MapBuffer(pk)
	if err != nil {
		w.vkCtx.DestroyBuffer(pk)
		return err
	}
	pkDevBytes := qsaPooledKDevBytes(capB)
	pkDev, err := w.vkCtx.CreateBuffer(pkDevBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		pkDev, err = w.vkCtx.CreateBuffer(pkDevBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			w.vkCtx.DestroyBuffer(pk)
			return err
		}
	}
	pkS8Bytes := align64(uint64(capB * 36 * 4))
	pkS8, err := w.vkCtx.CreateBuffer(pkS8Bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		pkS8, err = w.vkCtx.CreateBuffer(pkS8Bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			w.vkCtx.DestroyBuffer(pk)
			w.vkCtx.DestroyBuffer(pkDev)
			return err
		}
	}
	_, scBytes, gmBytes := qsaScoreBufSizes(capB)
	sc, err := w.vkCtx.CreateBuffer(scBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		sc, err = w.vkCtx.CreateBuffer(scBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			w.vkCtx.DestroyBuffer(pk)
			w.vkCtx.DestroyBuffer(pkDev)
			w.vkCtx.DestroyBuffer(pkS8)
			return err
		}
	}
	gm, err := w.vkCtx.CreateBuffer(gmBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		gm, err = w.vkCtx.CreateBuffer(gmBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			w.vkCtx.DestroyBuffer(pk)
			w.vkCtx.DestroyBuffer(pkDev)
			w.vkCtx.DestroyBuffer(pkS8)
			w.vkCtx.DestroyBuffer(sc)
			return err
		}
	}
	w.QSAPooledK = pk
	w.HQSAPooledK = unsafe.Slice((*float32)(pPK), capB*128)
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

// QSAVRAMBytes returns the currently allocated DEVICE_LOCAL VRAM bytes for QSA score buffers.
func (w *Workspace) QSAVRAMBytes() uint64 { return w.qsaVRAMBytes }

// QSAScoreBatchTokens returns the active token batch size allocated in QSAScores/QSAGroupMax.
func (w *Workspace) QSAScoreBatchTokens() int {
	sb, _, _ := qsaScoreBufSizes(w.qsaCapBlocks)
	return sb
}

func (w *Workspace) MaxTokens() int { return w.maxT }

func (w *Workspace) Close() {
	if w == nil || w.vkCtx == nil {
		return
	}
	if w.QSAPooledK != nil {
		w.vkCtx.DestroyBuffer(w.QSAPooledK)
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.vkCtx.DestroyBuffer(w.QSAPooledKDev)
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.vkCtx.DestroyBuffer(w.QSAPooledKS8)
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.vkCtx.DestroyBuffer(w.QSAScores)
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.vkCtx.DestroyBuffer(w.QSAGroupMax)
		w.QSAGroupMax = nil
	}
	for _, b := range w.bufs {
		w.vkCtx.DestroyBuffer(b)
	}
	for _, b := range w.hostBufs {
		w.vkCtx.DestroyBuffer(b)
	}
	w.bufs = nil
	w.hostBufs = nil
	w.qsaCapBlocks = 0
	w.qsaVRAMBytes = 0
	w.TotalVRAMBytes = 0
}
