package engine

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/oracle"
	"github.com/sasasin/sinference/internal/prefill"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/speculative"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

const (
	MaxBatchT    = 16
	QSASelStride = 2064 // >= IdxTopK(2048) + 16
)

// ControlVectorSpec specifies one scaled control vector GGUF for ESP / steering (--control-vector-scaled <path:scale>).
type ControlVectorSpec struct {
	Path  string
	Scale float64
}

// Options configures loading and memory budgets for the 3-tier Vulkan engine.
type Options struct {
	Shard1Path           string
	Shard2Path           string
	PLEPath              string
	ProfilePath          string
	ESPPath              string              // legacy single ESP controlvector GGUF (scale=1.0)
	ControlVectors       []ControlVectorSpec // repeatable scaled control vectors summed per layer
	CVecLayerFirst       int                 // first steered layer inclusive (default 4 when First==0 && Last==0)
	CVecLayerLast        int                 // last steered layer inclusive (default 44 when First==0 && Last==0)
	CVecDir              string              // "per-layer" (default) or "single:L"
	CVecMode             string              // "project" (default: h -= s*(h.v)*v) or "add" (h += s*v)
	MTPPath              string              // optional mtp-q2_0.gguf for speculative decoding
	DraftVocabPath       string              // optional draft_vocab_ja_en_code.bin (58,625 vocab IDs)
	KeepVRAMMiB          uint64              // VRAM headroom reserved for desktop/OS (default 2048 MiB)
	ElasticSysRAMKeepMiB uint64              // optional initial SysRAM headroom for Phase 2 RAM load (0 = load all complement RAM)
	ElasticVRAMFloorMiB  uint64              // optional minimum VRAM expert floor in MiB (0 = default 1024 MiB = 2 segs)
	MaxVRAMSegments      int                 // if > 0, caps Tier 1 VRAM 512 MiB expert segments (useful for fixed-slot Gate A/B testing)
	CopyRAMExperts       bool                // if true, copies complement experts into 512 MiB off-heap mmap segments; if false, uses Shard 2 mmap zero-copy
	KVResidentCells      int                 // VRAM resident KV cells per QSA layer (default 32768)
	MaxContextLength     int                 // max context length (0 = native 262144; 1048576 enables 1M YaRN factor=4)
	KVQuant              string              // KV quantization mode: ""/"int8" (default), "k8v4", "q4_0"
	DeterministicPrefill bool                // OPTIN=0: strict deterministic FP32/FP16 Prefill (default false = OPTIN=1 fast)
	CheckpointInterval   int                 // off-heap prefix checkpoint interval in tokens (0 = default 16384; <0 = disable)
	CPUWorkers           int                 // physical-core AVX2 workers (0 = auto 11 on 3900XT)
	AuxCPUs              string              // auxiliary CPU set for background threads ("auto", "off", or list like "12-23")
	MTPSpec              int                 // optional MTP draft depth override (0 = default 3)
	MTPCum               float64             // optional MTP cumulative probability cutoff override (0 = default 0.2)
	VisionGate           <-chan struct{}     // optional gate waited on right before sizing Tier 1 VRAM expert segments
	Adapt                AdaptConfig         // dynamic VRAM expert cache with ADAPT_LAG=2 (default enabled unless AdaptSwaps==0)
	DisableSpeculative   bool                // if true, forces T=1 non-speculative decode (useful for Gate A A/B verification)
	CapturePipelineStats bool                // if true (or SINFERENCE_PIPE_STATS=1), captures RADV compiler stats for all pipelines
	DisablePLECache      bool                // if true, disables the 128 MiB slab PLE hot cache
	PLECacheMaxMiB       int                 // optional upper cap for PLE hot cache data slabs in MiB (0 = auto sweet spot)
	PLECacheFile         string              // optional opt-in path to persist/preload hot PLE n-gram sets (empty = disabled)
}

type gpuTensor struct {
	bda  uint64
	typ  gguf.TensorType
	rows uint32
	cols uint32
}

type gpuLayer struct {
	isQSA bool

	hcAttnNorm   uint64
	hcAttnDown   gpuTensor
	hcAttnUp     gpuTensor
	hcAttnInject gpuTensor

	hcFFNNorm   uint64
	hcFFNDown   gpuTensor
	hcFFNUp     gpuTensor
	hcFFNInject gpuTensor

	// PLE (layer 1 only)
	hasPLE          bool
	pleKey          gpuTensor
	pleValue        gpuTensor
	pleConv1D       []float32
	pleNormConv     []float32
	pleNormKey      []float32
	pleNormQuery    []float32
	pleConv1DGPU    uint64
	pleNormConvGPU  uint64
	pleNormKeyGPU   uint64
	pleNormQueryGPU uint64

	// GDN
	attnQKV   gpuTensor
	attnGate  gpuTensor
	ssmOut    gpuTensor
	ssmAlpha  gpuTensor
	ssmBeta   gpuTensor
	ssmConv1D uint64
	ssmA      uint64
	ssmDtBias uint64
	ssmNorm   uint64

	// QSA
	attnQ       gpuTensor
	attnK       gpuTensor
	attnV       gpuTensor
	attnOutput  gpuTensor
	attnQNorm   uint64
	attnKNorm   uint64
	idxQProj    gpuTensor
	idxKProj    gpuTensor
	idxQNorm    []float32
	idxKNorm    []float32
	idxQNormGPU uint64
	idxKNormGPU uint64

	// MoE
	ffnGateInp         gpuTensor
	ffnGateInpShexp    []float32
	ffnGateInpShexpGPU gpuTensor
	ffnGateShexp       gpuTensor
	ffnUpShexp         gpuTensor
	ffnDownShexp       gpuTensor
}

// ContextLengthError indicates a prompt exceeds the engine's configured max context length.
type ContextLengthError struct {
	PromptTokens int
	MaxContext   int
}

func (e *ContextLengthError) Error() string {
	return fmt.Sprintf("prompt length (%d tokens) exceeds maximum context length (%d tokens)", e.PromptTokens, e.MaxContext)
}

// Metrics tracks runtime counters for /metrics and benchmarks.
type Metrics struct {
	TotalPromptTokens  atomic.Int64
	TotalGenTokens     atomic.Int64
	ExpertVRAMHits     atomic.Int64
	ExpertRAMMisses    atomic.Int64
	VRAMExpertCount    int
	RAMExpertCount     int
	VRAMExpertSegs     int
	RAMExpertSegs      int
	vramExpertCount    atomic.Int64
	ramExpertCount     atomic.Int64
	vramExpertSegs     atomic.Int64
	ramExpertSegs      atomic.Int64
	LoadDurationSec    float64
	VisionGateWaitSec  float64
	Phase2RAMReady     atomic.Bool
	lastPrefillTokPerS atomic.Uint64
	lastDecodeTokPerS  atomic.Uint64
	lastPrefillMS      atomic.Uint64
	lastDecodeMS       atomic.Uint64
	ActiveRequests     atomic.Int64
	TotalRequests      atomic.Int64
	// Metrics for Phase 4 speculative decoding & adaptive cache
	SpecWindows          atomic.Int64
	SpecDraftTokens      atomic.Int64
	SpecAcceptedTokens   atomic.Int64
	SuffixHits           atomic.Int64
	AdaptSwaps           atomic.Int64
	PrefillTailCoalesced atomic.Int64
}

func (m *Metrics) SetLastPrefill(ms, tokPerS float64) {
	m.lastPrefillMS.Store(math.Float64bits(ms))
	if tokPerS > 0 {
		m.lastPrefillTokPerS.Store(math.Float64bits(tokPerS))
	}
}

func (m *Metrics) SetLastDecode(ms, tokPerS float64) {
	m.lastDecodeMS.Store(math.Float64bits(ms))
	if tokPerS > 0 {
		m.lastDecodeTokPerS.Store(math.Float64bits(tokPerS))
	}
}

func (m *Metrics) LastPrefillMS() float64 { return math.Float64frombits(m.lastPrefillMS.Load()) }
func (m *Metrics) LastDecodeMS() float64  { return math.Float64frombits(m.lastDecodeMS.Load()) }
func (m *Metrics) LastPrefillTokPerS() float64 {
	return math.Float64frombits(m.lastPrefillTokPerS.Load())
}
func (m *Metrics) LastDecodeTokPerS() float64 {
	return math.Float64frombits(m.lastDecodeTokPerS.Load())
}

func (m *Metrics) setTierCounts(vramExp, ramExp, vramSegs, ramSegs int) {
	m.VRAMExpertCount = vramExp
	m.RAMExpertCount = ramExp
	m.VRAMExpertSegs = vramSegs
	m.RAMExpertSegs = ramSegs
	m.vramExpertCount.Store(int64(vramExp))
	m.ramExpertCount.Store(int64(ramExp))
	m.vramExpertSegs.Store(int64(vramSegs))
	m.ramExpertSegs.Store(int64(ramSegs))
}

func (m *Metrics) GetTierCounts() (vramExp, ramExp, vramSegs, ramSegs int) {
	return int(m.vramExpertCount.Load()), int(m.ramExpertCount.Load()),
		int(m.vramExpertSegs.Load()), int(m.ramExpertSegs.Load())
}

// SessionState holds per-conversation GPU/CPU recurrent & KV state.
type SessionState struct {
	Pos         int
	Tokens      []int32
	ESPOn       bool
	ESPKey      string
	ImageDigest string
	MRoPEDelta  int32 // post-image 3D M-RoPE offset (ropePos = logicalPos + MRoPEDelta); 0 for pure text
	checkpoints []*PrefixCheckpoint
	suffix      *speculative.SuffixDrafter // persistent zero-GC n-gram suffix table (Issue #35)

	// Active multimodal prefill overlays (set for duration of prefill, cleared immediately after)
	activeImgEmbeds map[int][]float32 // logical token pos -> [2560] visual embedding
	activePos3D     []uint32          // [promptLen * 3] (posT, posH, posW)
	activeCtx       context.Context   // optional request cancellation context during prefill

	// Last layer (layer 47) post-MoE 4-stream residual R [MaxBatchT * 10240] for MTP drafter!
	LastR []float32

	// Pending speculative verify rollback state (valid between ForwardBatch(commit=false) and CommitBatch)
	pendingT          int
	pendingOldPos     int
	pendingOldTokLen  int
	pendingPLENormed  [MaxBatchT][]float32
	pendingIdxKLen    []int
	pendingIdxPoolLen []int

	// PLE 9-row conv history [9][10240] (both host fallback and pure DEVICE_LOCAL GPU buffers!)
	pleConvHist    [9][]float32
	pleConvHistBuf *vk.Buffer
	plePendingBuf  *vk.Buffer

	// GDN states in VRAM (36 layers)
	gdnStateBufs []*vk.Buffer // indexed by layer (nil for QSA)
	gdnHistBufs  []*vk.Buffer // [3 * 10240] F32 per GDN layer

	// QSA KV cache in VRAM (12 layers, paged [vPage][kvh][4][...]) + SysRAM full-context backing store + Block Indexer
	qsaKCache     []*vk.Buffer // [resPages * lay.kBytes]
	qsaVCache     []*vk.Buffer // [resPages * lay.vBytes]
	qsaKScale     []*vk.Buffer // [resPages * lay.kScBytes]
	qsaVScale     []*vk.Buffer // [resPages * lay.vScBytes]
	kvLayers      []*kvLayerStore
	sealLayers    []*sealLayerState // non-nil per QSA layer when e.kvQuant.IsSealKV()
	idxKRaw       []idxRawTail
	idxPooled     [][]float32 // flat [nBlocks * IdxKeyDim] contiguous per QSA layer (demand-paged mmap -> 0 GC/realloc!)
	idxPooledMmap [][]byte    // backing anonymous mmap per QSA layer (munmapped on DestroySession)
	idxPooledS8   [][]int8    // flat [nBlocks * IdxKeyDim] symmetric INT8 shadow (3.88x smaller DDR4 footprint for 190K decode!)
	idxPooledSc   [][]float32 // [nBlocks] per-block INT8 scale shadow
	idxDead       [][]float32

	// GPU-visible packed S8+scale Block Indexer buffers [capB, 36 u32] (144 B/block; ReBAR VRAM or GTT fallback)
	idxPoolS8Buf    []*vk.Buffer
	hIdxPoolS8U32   [][]uint32
	hIdxPoolS8F32   [][]float32
	idxPoolS8Cap    []int
	idxPoolS8Synced []int
	idxPoolS8VRAM          []bool
	idxPoolS8Gen           uint64
	idxPoolPromoteTriedGen uint64
	kvPromoteStep          uint64

	residentCells int
	residentPages int
}

// syncIdxPooledS8 lazily quantizes any newly appended F32 blocks in st.idxPooled[l] into the compact
// symmetric INT8 shadow buffers (st.idxPooledS8[l], st.idxPooledSc[l]) and truncates if rolled back.
func (st *SessionState) syncIdxPooledS8(l, kd int) {
	totalBlocks := len(st.idxPooled[l]) / kd
	curBlocks := len(st.idxPooledSc[l])
	if curBlocks > totalBlocks {
		st.idxPooledS8[l] = st.idxPooledS8[l][:totalBlocks*kd]
		st.idxPooledSc[l] = st.idxPooledSc[l][:totalBlocks]
		return
	}
	if curBlocks == totalBlocks {
		return
	}
	needS8 := totalBlocks * kd
	if cap(st.idxPooledS8[l]) < needS8 {
		newCap := cap(st.idxPooledS8[l]) * 2
		if newCap < needS8 {
			newCap = needS8
		}
		grown := make([]int8, needS8, newCap)
		copy(grown, st.idxPooledS8[l])
		st.idxPooledS8[l] = grown
	} else {
		st.idxPooledS8[l] = st.idxPooledS8[l][:needS8]
	}
	if cap(st.idxPooledSc[l]) < totalBlocks {
		newCap := cap(st.idxPooledSc[l]) * 2
		if newCap < totalBlocks {
			newCap = totalBlocks
		}
		grown := make([]float32, totalBlocks, newCap)
		copy(grown, st.idxPooledSc[l])
		st.idxPooledSc[l] = grown
	} else {
		st.idxPooledSc[l] = st.idxPooledSc[l][:totalBlocks]
	}
	nNew := totalBlocks - curBlocks
	if nNew < 4096 {
		cpuexec.QuantizeBlocksS8(st.idxPooled[l][curBlocks*kd:], st.idxPooledS8[l][curBlocks*kd:], st.idxPooledSc[l][curBlocks:], nNew, kd)
		return
	}
	const nW = 8
	blk := (nNew + nW - 1) / nW
	var wg sync.WaitGroup
	for w := 0; w < nW; w++ {
		lo := curBlocks + w*blk
		if lo >= totalBlocks {
			break
		}
		hi := lo + blk
		if hi > totalBlocks {
			hi = totalBlocks
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			cpuexec.QuantizeBlocksS8(st.idxPooled[l][lo*kd:hi*kd], st.idxPooledS8[l][lo*kd:hi*kd], st.idxPooledSc[l][lo:hi], hi-lo, kd)
		}(lo, hi)
	}
	wg.Wait()
}

// Engine is the 3-tier Vulkan + AVX2 + io_uring inference engine for Qwen3.8-Flash-Next UD-IQ2_XS.
type Engine struct {
	mu        sync.Mutex
	Cfg       oracle.Config
	Tokenizer *tokenizer.Tokenizer
	Metrics   Metrics

	vkCtx            *vk.Context
	cmdPool          *vk.CommandPool
	cbA              *vk.CommandBuffer
	cbB              *vk.CommandBuffer
	cbCommit         *vk.CommandBuffer
	commitQueue      uint32
	pendingCommitSig uint64
	commitCBSig      uint64
	semGPU           *vk.TimelineSemaphore
	semSeq           uint64

	cpuPool      *cpuexec.Pool
	auxCPUs      []int
	pinHostCore0 bool
	pleReader        *iouring.PLEReader
	pleType          gguf.TensorType
	pleRowBytes      uint64
	pleCacheFile     string
	pleCacheMeta     iouring.PLECacheMeta
	plePreloadCancel atomic.Bool
	plePreloadWG     sync.WaitGroup
	plePreloadOnce   sync.Once

	shard1  *gguf.File
	shard2  *gguf.File
	pleFile *gguf.File

	// Pipelines (Phase 2 fallback + Phase 4/22 optimized pure-FP32 batched T=1..6 kernels)
	matVecPipes          map[gguf.TensorType]*vk.ComputePipeline
	matVecBatchPipes     [6]map[gguf.TensorType]*vk.ComputePipeline
	matVecBF16SmallPipes [6]*vk.ComputePipeline
	matVecQ8SmallPipes   [6]*vk.ComputePipeline
	batchGateUpPipes     map[gguf.TensorType]*vk.ComputePipeline
	batchDownPipes       map[gguf.TensorType]*vk.ComputePipeline
	uniqGateUpPipes      map[gguf.TensorType]*vk.ComputePipeline
	uniqDownPipes        map[gguf.TensorType]*vk.ComputePipeline
	pipeReduceDown       *vk.ComputePipeline
	pipePLEApply         *vk.ComputePipeline
	pipePLECommit        *vk.ComputePipeline
	pipeMTPRouter        *vk.ComputePipeline
	pipeArgmaxTop1       *vk.ComputePipeline
	pipeArgmaxTop1S1     *vk.ComputePipeline
	pipeArgmaxTop1S2     *vk.ComputePipeline
	pipeArgmaxTop1S2Gate *vk.ComputePipeline
	pipeSamplePenalty    *vk.ComputePipeline
	pipeSampleTopKS1     *vk.ComputePipeline
	pipeSampleVerifyS2   *vk.ComputePipeline
	pipeMTPSampleS2Gate  *vk.ComputePipeline
	pipeQ8Coop           *vk.ComputePipeline
	pipeQ8CoopV4         *vk.ComputePipeline
	pipeQ6Coop           *vk.ComputePipeline
	pipeQ6Coop32         *vk.ComputePipeline
	pipeHCNorm           *vk.ComputePipeline
	pipeHCNormBatch      *vk.ComputePipeline
	pipeSiLUDiv4         *vk.ComputePipeline
	pipeHCMixUp          *vk.ComputePipeline
	pipeHCMixUpBatch     *vk.ComputePipeline
	pipeSwiGLU           *vk.ComputePipeline
	pipeVecAdd           *vk.ComputePipeline
	pipeGDNConv          *vk.ComputePipeline
	pipeGDNConvBatch     *vk.ComputePipeline
	pipeGDNConvCom       *vk.ComputePipeline
	pipeGDNL2            *vk.ComputePipeline
	pipeGDNL2Batch       *vk.ComputePipeline
	pipeGDNRec           *vk.ComputePipeline
	pipeGDNRecBatch      *vk.ComputePipeline
	pipeGDNStateCom      *vk.ComputePipeline
	pipeQSANorm          *vk.ComputePipeline
	pipeQSANormBatch     *vk.ComputePipeline
	pipeQSAAttn          *vk.ComputePipeline
	pipeQSAAttnBatch     *vk.ComputePipeline
	pipeQSAAttnSplitS1   *vk.ComputePipeline
	pipeQSAAttnSplitS2   *vk.ComputePipeline
	pipeZeroBuf          *vk.ComputePipeline
	pipeCopyVec4         *vk.ComputePipeline
	pipeMTPFuseR         *vk.ComputePipeline
	pipeMTPEmbNorm       *vk.ComputePipeline
	pipeMatVecQ4SoAT1    *vk.ComputePipeline

	// Phase 14: SysRAM KV Streaming + Queue 2 Async Prefetch + 1M YaRN + Hadamard Quant KV (INT8/K8V4/Q4_0)
	pipeKVScatter        *vk.ComputePipeline
	pipeKVGather         *vk.ComputePipeline
	pipeKVCompactEvicted *vk.ComputePipeline
	pipeQSANormQuant     *vk.ComputePipeline
	pipeQSAAttnQuant     *vk.ComputePipeline
	// SealKV (L=10 CPTC + INT4 BMS + RHT256) pipelines & shared scratch
	pipeSealPrep       *vk.ComputePipeline
	pipeSealMean       *vk.ComputePipeline
	pipeSealEnc4       *vk.ComputePipeline
	pipeSealEnc2       *vk.ComputePipeline
	pipeSealAttn       *vk.ComputePipeline
	pipeSealAttnV5     *vk.ComputePipeline
	pipeSealAttnF16Rot *vk.ComputePipeline
	pipeSealAttnV5Rot  *vk.ComputePipeline
	pipeSealStageFP16  *vk.ComputePipeline
	pipeSealStageI8Rot *vk.ComputePipeline
	pipeSealDecSplitS1 *vk.ComputePipeline
	pipeSealDecSplitS2 *vk.ComputePipeline
	sealCodebookBuf    *vk.Buffer
	sealStageKV        *vk.Buffer
	sealResNorm        *vk.Buffer
	sealResScale       *vk.Buffer
	scLiveSealEnd      *vk.Buffer // 64 B ReBAR [12] u32 live per-QSA-layer sealedEnd for 1-CB Megakernel
	hLiveSealEnd       []uint32
	sealStageCapToks   int
	sealBatchCapToks   int
	sealPfStageMode    int // 0=none, 1=linear Stage, 2=selective Stage no-overflow (V5Rot/F16Rot), 3=selective StageFP16 + V5 fallback
	sealStageActive    bool
	sealStageBasePos   int
	kvPfStage2KBDA     uint64
	kvPfStage2VBDA     uint64
	kvPfStage2KScBDA   uint64
	kvPfStage2VScBDA   uint64
	kvPfStage2CapP     int
	kvSelUsedBits        *vk.Buffer // [ceil(maxPages/32)] u32 DEVICE_LOCAL bitmask for selective KV staging (Pass 1)
	kvSelLogPages        *vk.Buffer // [maxPages] u32 DEVICE_LOCAL compacted evicted logical pages (Pass 1)
	kvSelIndirect        *vk.Buffer // 64 B DEVICE_LOCAL VkDispatchIndirectCommand {gridX, 1, 1, U} (Pass 1)
	kvSelUsedBits2       *vk.Buffer // [ceil(maxPages/32)] u32 DEVICE_LOCAL bitmask for Pass 2 disjoint tail staging
	kvSelLogPages2       *vk.Buffer // [maxPages] u32 DEVICE_LOCAL compacted evicted logical pages (Pass 2)
	kvSelIndirect2       *vk.Buffer // 64 B DEVICE_LOCAL VkDispatchIndirectCommand {gridX, 1, 1, U} (Pass 2)
	kvSelPageToStage     *vk.Buffer // [maxPages] u32 DEVICE_LOCAL logicalPage -> compact kvPfStage slot (0xFFFFFFFF=SysRAM fallback)
	kvPfStageDesc        *vk.Buffer // 64 B ReBAR [6]u64 descriptor {stageK, stageV, stageKSc, stageVSc, pageToStage, sysDir}
	hKVPfStageDesc       []uint64   // mapped view of kvPfStageDesc
	kvQuant              KVQuantMode
	kvFlags              uint32
	maxCtx               int
	ropeInvFreq          [32]float32
	ropeMScale           float32
	ropeInvFreqBuf       *vk.Buffer
	kvQueue              uint32
	kvPool               *vk.CommandPool
	kvCB                 *vk.CommandBuffer
	kvSem                *vk.TimelineSemaphore
	kvSemSeq             uint64
	kvPrefetchSig        uint64
	kvPrefetchLayer      int
	kvSlotMapBuf         *vk.Buffer
	hKVSlotMap           []uint32
	kvLogMapBuf          *vk.Buffer
	hKVLogMap            []uint32
	kvDecSlotBuf         [12]*vk.Buffer
	hKVDecSlot           [12][]uint32
	kvPfStageCapP        int // shared single-layer DEVICE_LOCAL GDDR6 prefix stage (fallback when ws.Buf10K tail < pStart)
	kvPfStageActiveCapP  int // active compact stage slot capacity (ws.Buf10K tail alias or kvPfStageCapP)
	kvPfStageReadyP      int // number of prefix pages staged for kvPfStageLayer
	kvPfStageLayer       int
	kvPfStageK           *vk.Buffer
	kvPfStageV           *vk.Buffer
	kvPfStageKSc         *vk.Buffer
	kvPfStageVSc         *vk.Buffer
	kvPfStageKBDA        uint64 // active stage BDAs (zero-VRAM aliased inside ws.Buf10K tail for INT8, or kvPfStage* buffers)
	kvPfStageVBDA        uint64
	kvPfStageKScBDA      uint64
	kvPfStageVScBDA      uint64
	cpStageBuf           *vk.Buffer // reusable HOST_CACHED staging buffer for off-heap 16K prefix checkpoints (~112 MiB, lazy)
	hCPStage             []byte
	checkpointIntv       int
	optInFast            bool  // true = OPTIN=1 (fast INT8/Q16 Prefill); false = OPTIN=0 (deterministic FP32/FP16 Prefill)
	qsaLayerIdx          []int // layer -> 0..11 index for QSA layers (-1 for GDN)

	// Phase 4 adaptive VRAM cache + speculative drafter + Phase 5 CoopMatrix Prefill + Phase 7 Resident Megakernel
	adapt              *AdaptiveCache
	mtp                *MTPDrafter
	pf                 *prefillState
	mega               *megaState
	dgcCommit          *dgcCommitState
	disableSpeculative bool
	disableGPUSampling bool
	disableMegakernel  bool
	mtpSpecOverride    int
	mtpCumOverride     float32
	ProfileDecode      *DecodeProfile
	ProfilePrefill     *PrefillProfile
	GPUProf            *GPUProfiler
	namedPipes         []*vk.ComputePipeline
	shard2ExpRaw       []struct {
		gRaw, uRaw, dRaw []byte
		gSz, uSz, dSz    uint64
	}
	gdnLayerIdx []int // layer -> 0..35 index for GDN layers (-1 for QSA)

	// Pre-recorded GDN Layer cbA command buffers (keyed by [batchT-1][withMiss 0..1][gdnIdx])
	preRecGDN [5][2][36]*vk.CommandBuffer

	// VRAM buffers owned by Engine
	denseBufs  []*vk.Buffer
	vramSegs   []*VRAMSegment
	ramSegs    []*RAMSegment
	expertLocs []ExpertLoc // [48 * 512]

	// Phase 6 Elastic Memory state (D2H unpinned spill pool, reusable 16 MiB bounce buffer, O_DIRECT reload metadata)
	shard2Path           string
	expertMeta           []expertFileMeta // [48 * 512] static file offsets & profile rank
	vramMaxSegs          int              // full-capacity upper bound for VRAM grow (even if started under pressure)
	vramFloorBytes       uint64           // unrounded floor bytes; floor_seg_bytes = ceilSeg(vramFloorBytes)
	keepVRAMMiB          uint64           // configured VRAM headroom in MiB (from Options.KeepVRAMMiB)
	elasticSysRAMKeepMiB uint64           // configured SysRAM headroom in MiB (from Options.ElasticSysRAMKeepMiB)
	ownRegionShed        bool             // true after Stage-2 own_region shed until VRAM expert cache fully recovers
	pfAutoSpilledSegs    int              // VRAM expert segments temporarily borrowed by large Prefill (restored on Decode entry)
	spillSegs            map[int]*SpillSegment
	nextSpillID          int
	elasticBounceBuf     [2]*vk.Buffer
	elasticBounceMem     [2][]byte
	elasticPool          *vk.CommandPool
	elasticCB            [2]*vk.CommandBuffer
	elasticSem           *vk.TimelineSemaphore
	elasticSemSeq        uint64
	spillCompactions     int64
	spillReclaimedBytes  int64

	// Phase 2 background RAM expansion coordination (cleanly cancelled on Close)
	elasticMu    sync.RWMutex // guards vramSegs, ramSegs, spillSegs, pf.ws/ring, vramFloorBytes, ownRegionShed (lock order: mu -> elasticMu -> locMu)
	locMu        sync.RWMutex
	phase2Cancel atomic.Bool
	phase2WG     sync.WaitGroup

	// LUT BDAs in VRAM
	lutXXSBDA         uint64
	lutSBDA           uint64
	lutSignsBDA       uint64
	lutIQ4BDA         uint64
	lutSF16BDA        uint64
	lutXXSF16BDA      uint64
	lutSignMaskF16BDA uint64
	lutXXSSignF16BDA  uint64

	// Non-layer weights
	tokenEmbdInfo *gguf.TensorInfo
	tokenEmbdData []byte
	outputWeight  gpuTensor
	outputHCNorm  uint64
	outputHCDown  gpuTensor
	outputHCUp    gpuTensor
	layers        []gpuLayer

	// ESP control vector in VRAM (optional)
	espLoaded  bool
	espModeAdd bool      // false = "project" (h -= s*(h.v)*v), true = "add" (h += s*v)
	espDigest  string    // SHA-256 digest of full ESP config & vectors for prefix cache isolation
	espDirs    []uint64  // [48] BDA (0 if not steered)
	espScales  []float32 // [48]

	// Reusable ReBAR scratch buffers (HOST_VISIBLE | DEVICE_LOCAL | HOST_COHERENT)
	scR           *vk.Buffer
	scRHost       *vk.Buffer
	scXN          *vk.Buffer
	scLo          *vk.Buffer
	scUp          *vk.Buffer
	scX           *vk.Buffer
	scXHost       *vk.Buffer
	scPrevOut     *vk.Buffer
	scPrevInj     *vk.Buffer
	scCPUMiss     *vk.Buffer
	scQKVIn       *vk.Buffer
	scQKVOut      *vk.Buffer
	scZ           *vk.Buffer
	scAlpha       *vk.Buffer
	scBeta        *vk.Buffer
	scGDNOut      *vk.Buffer
	scQFull       *vk.Buffer
	scKCur        *vk.Buffer
	scVCur        *vk.Buffer
	scQSAOut       *vk.Buffer
	scQSASplitPart *vk.Buffer // Pure DEVICE_LOCAL [max(2*32, MaxBatchT*16), NHead, 260] F32 for GQA Split-KV attention
	scIdxQ        *vk.Buffer
	scIdxKRaw     *vk.Buffer
	scSel         *vk.Buffer
	scSelIdent    *vk.Buffer // Read-only [MaxBatchT * QSASelStride] identity 0..QSASelStride-1 for zero-rewrite shortCtx QSA!
	scLiveBasePos *vk.Buffer // 64 B ReBAR live BasePos for pre-recorded Super47 QSA CBs!
	scRouter      *vk.Buffer
	scExpGate     *vk.Buffer
	scExpUp       *vk.Buffer
	scExpHid      *vk.Buffer
	scShGate      *vk.Buffer
	scShUp        *vk.Buffer
	scShHid       *vk.Buffer
	scPLEEmb      *vk.Buffer
	scPLEKey      *vk.Buffer
	scPLEVal      *vk.Buffer
	scLogits      *vk.Buffer
	scLogitsDev   *vk.Buffer // Pure DEVICE_LOCAL [MaxBatchT, VocabSize] F32 for zero-PCIe greedy GPU argmax!
	scArgmaxPart  *vk.Buffer // Pure DEVICE_LOCAL [MaxBatchT * 64 * 16] B Stage-1 partials
	scTop1Out     *vk.Buffer // HOST_CACHED [MaxBatchT * 16] B Stage-2 greedy top-1 token IDs
	scTopKPart    *vk.Buffer // Pure DEVICE_LOCAL [MaxBatchT * 4096 * 8] B Stage-1 Top-K partials

	// GPU Decode QSA Block Indexer (Issue #18 & #35: zero-sync 2K..1M OpSDot Scorer + Multi-WG 0-ULP Top-K)
	disableGPUDecodeIdx  bool
	pipeDecIdxNormQ      *vk.ComputePipeline
	pipeDecIdxPoolTail   *vk.ComputePipeline
	pipeDecIdxScorer     *vk.ComputePipeline
	pipeDecIdxTopK       *vk.ComputePipeline
	pipeDecIdxTopKHist   *vk.ComputePipeline
	pipeDecIdxTopKFilter *vk.ComputePipeline
	pipeDecIdxTopKFinish *vk.ComputePipeline
	useSDotDecodeIdx     bool
	scDecIdxQDev         *vk.Buffer // DEVICE_LOCAL [MaxBatchT, 4, 128] f32 (32 KiB)
	scDecIdxQS8          *vk.Buffer // DEVICE_LOCAL [MaxBatchT, 4, 36] u32 packed S8 Q + scale (9 KiB)
	scDecIdxHist         *vk.Buffer // DEVICE_LOCAL [MaxBatchT, 2052] u32 Multi-WG Top-K histogram & counters (128 KiB)
	scDecIdxCand         *vk.Buffer // DEVICE_LOCAL [MaxBatchT, 16384*2] u32 compacted Top-K candidates (2 MiB)
	scDecIdxTailK        *vk.Buffer // ReBAR/HOST_CACHED [12, 3, 128] f32 (18 KiB)
	hDecIdxTailK         []float32
	scDecIdxChosen       *vk.Buffer // HOST_CACHED [12, MaxBatchT, 512] u32 (384 KiB)
	hDecIdxChosen        []uint32
	scDecIdxScores       *vk.Buffer // DEVICE_LOCAL [MaxBatchT, capGroups] Vec4U32 (lazily grown, max 8 MiB at 1M)
	scDecIdxGroupMax     *vk.Buffer // DEVICE_LOCAL [MaxBatchT, capGroups] f32 (lazily grown, max 2 MiB at 1M)
	decIdxCapBlocks      int
	decIdxBufGen         uint64
	scSampleParam        *vk.Buffer // HOST_COHERENT 256 B GPUSampleParam for zero-rerecord CBs
	scPenaltyEntries     *vk.Buffer // HOST_COHERENT [GPUSampleMaxPenalties * 8] B (tokID, baseCnt) pairs
	scSampleOut          *vk.Buffer // HOST_CACHED 128 B GPUSampleOut
	scESPFlag            *vk.Buffer
	scWidths             *vk.Buffer
	scPos3D              *vk.Buffer
	scHitPlan            *vk.Buffer
	scHitRange           *vk.Buffer
	scUniqPlan           *vk.Buffer
	scHitReduce          *vk.Buffer
	scExpDownTmp         *vk.Buffer
	scShGateDot          *vk.Buffer
	scGDNWork            *vk.Buffer
	scGDNLog             [36]*vk.Buffer
	scGDNQKV             [36]*vk.Buffer
	scratchAll           []*vk.Buffer

	// Host mapped views of ReBAR scratch
	hR              []float32
	hX              []float32
	hCPUMiss        []float32
	hIdxQ           []float32
	hIdxKRaw        []float32
	hSel            []uint32
	hLiveBasePos    []uint32
	hWidths         []uint32
	hPos3D          []uint32
	hRouter         []float32
	hHitPlan        []spirv.BatchHitPlanEntry
	hHitRange       []spirv.BatchTokenRange
	hUniqPlan       []spirv.UniqueExpertPlanEntry
	hHitReduce      []spirv.HitReduceEntry
	hShGateDot      []float32
	hESPFlag        []uint32
	hPLEEmb         []float32
	hPLEKey         []float32
	hPLEVal         []float32
	hLogits         []float32
	hTop1Out        []uint32
	hSampleParam    *spirv.GPUSampleParam
	hPenaltyEntries []uint32
	hSampleOut      *spirv.GPUSampleOut

	// Active single session (with prefix cache support)
	activeSession     *SessionState
	qsaScoreScratch   []float32 // reusable [T * nBlocks] scratch for 12-core AVX2 QSA block scoring (0 heap allocs!)
	qsaNeedGen        []uint32  // reusable generation-stamp dedup table for >32K QSA KV page tracking (0 map allocs!)
	qsaNeedCur        uint32
	qsaNeedPages      []int32
	kvMissLogScratch  []int32
	kvMissSlotScratch []uint32
	pleMissScratch    []byte // reusable scratch for Decode PLE cache-miss O_DIRECT reads (<= 80 KiB)
	kvResCells        int
}

func Load(opts Options) (*Engine, error) {
	tStart := time.Now()
	if opts.KeepVRAMMiB == 0 {
		opts.KeepVRAMMiB = 2048
	}
	if opts.KVResidentCells == 0 {
		opts.KVResidentCells = 32768
	}

	s1, err := gguf.Open(opts.Shard1Path, gguf.OpenOptions{SkipLargeArrays: false, Mmap: false})
	if err != nil {
		return nil, fmt.Errorf("open shard1: %w", err)
	}
	s2, err := gguf.Open(opts.Shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		s1.Close()
		return nil, fmt.Errorf("open shard2: %w", err)
	}
	pleFile, err := gguf.Open(opts.PLEPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: false})
	if err != nil {
		s1.Close()
		s2.Close()
		return nil, fmt.Errorf("open ple: %w", err)
	}
	pleInfo := pleFile.TensorMap["per_layer_token_embd.weight"]
	pleRowBytes, err := gguf.ValidatePLETensor(pleInfo)
	if err != nil {
		s1.Close()
		s2.Close()
		pleFile.Close()
		return nil, err
	}
	tok, err := tokenizer.LoadFromGGUF(s1)
	if err != nil {
		s1.Close()
		s2.Close()
		pleFile.Close()
		return nil, err
	}

	// Spec §4.2 #4: Parallel Dense + MTP startup prefetch overlapped with vk.NewContext() & pipeline compilation!
	// Only active when MemAvailable >= 12 GiB so it never triggers THP compact_stall under memory pressure.
	var pfStop atomic.Bool
	var pfWG sync.WaitGroup
	if readMemAvailableGiB() >= 12.0 {
		pfWG.Add(1)
		go func() {
			defer pfWG.Done()
			var sink byte
			// Touch non-expert dense tensors in Shard 2 sequentially (4 KiB stride) + MTP file
			for _, ti := range s2.Tensors {
				if pfStop.Load() {
					return
				}
				if strings.Contains(ti.Name, "_exps.") {
					continue
				}
				raw, err := s2.RawBytes(ti)
				if err != nil {
					continue
				}
				for off := 0; off < len(raw); off += 4096 {
					sink ^= raw[off]
				}
			}
			if opts.MTPPath != "" && !pfStop.Load() {
				if f, err := os.Open(opts.MTPPath); err == nil {
					buf := make([]byte, 1<<20)
					for !pfStop.Load() {
						if _, err := f.Read(buf); err != nil {
							break
						}
					}
					_ = f.Close()
				}
			}
			_ = sink
		}()
	}
	stopPrefetch := func() {
		pfStop.Store(true)
		pfWG.Wait()
	}
	defer stopPrefetch()

	vkCtx, err := vk.NewContext()
	if err != nil {
		s1.Close()
		s2.Close()
		pleFile.Close()
		return nil, fmt.Errorf("vk init: %w", err)
	}
	if opts.CapturePipelineStats || os.Getenv("SINFERENCE_PIPE_STATS") == "1" {
		vkCtx.SetCapturePipelineStats(true)
	}

	pleReader, err := iouring.NewPLEReader(opts.PLEPath, pleInfo.FileOffset, pleRowBytes, 64)
	if err != nil {
		vkCtx.Close()
		s1.Close()
		s2.Close()
		pleFile.Close()
		return nil, fmt.Errorf("io_uring PLE init: %w", err)
	}
	if !opts.DisablePLECache {
		pleMaxMiB := -1 // auto sweet-spot default
		if opts.PLECacheMaxMiB > 0 {
			pleMaxMiB = opts.PLECacheMaxMiB
		}
		sc, errSC := iouring.NewPLESlabCache(iouring.PLECacheConfig{
			RowBytes: pleRowBytes,
			MaxMiB:   pleMaxMiB,
		})
		if errSC != nil {
			pleReader.Close()
			vkCtx.Close()
			s1.Close()
			s2.Close()
			pleFile.Close()
			return nil, fmt.Errorf("PLE hot cache init: %w", errSC)
		}
		pleReader.SetSlabCache(sc)
	}
	var pleFileSize uint64
	if stPLE, errStat := os.Stat(opts.PLEPath); errStat == nil {
		pleFileSize = uint64(stPLE.Size())
	}

	u64 := func(k string, def uint64) int {
		if v, ok := s1.Uint64(k); ok {
			return int(v)
		}
		return int(def)
	}
	f64 := func(k string, def float64) float64 {
		if v, ok := s1.Float64(k); ok {
			return v
		}
		return def
	}
	pleMults, _ := s1.Uint64Slice("qwen4exp.ple.layer_multipliers")
	pleSizes, _ := s1.Uint64Slice("qwen4exp.ple.head_vocab_sizes")
	pleOffsets, _ := s1.Uint64Slice("qwen4exp.ple.head_offsets")

	cfg := oracle.Config{
		BlockCount:      u64("qwen4exp.block_count", 48),
		ContextLength:   u64("qwen4exp.context_length", 262144),
		D:               u64("qwen4exp.embedding_length", 2560),
		HC:              u64("qwen4exp.hyper_connection.count", 4),
		HCLR:            u64("qwen4exp.hyper_connection.low_rank", 320),
		VocabSize:       tok.VocabSize(),
		RMSNormEps:      f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
		RoPEFreqBase:    f64("qwen4exp.rope.freq_base", 1e7),
		RoPEDim:         u64("qwen4exp.rope.dimension_count", 64),
		FullAttnIntv:    u64("qwen4exp.full_attention_interval", 4),
		SSMGroupCount:   u64("qwen4exp.ssm.group_count", 16),
		SSMTimeRank:     u64("qwen4exp.ssm.time_step_rank", 48),
		SSMStateSize:    u64("qwen4exp.ssm.state_size", 128),
		SSMConvKernel:   u64("qwen4exp.ssm.conv_kernel", 4),
		SSMInnerSize:    u64("qwen4exp.ssm.inner_size", 6144),
		NHead:           u64("qwen4exp.attention.head_count", 24),
		NHeadKV:         u64("qwen4exp.attention.head_count_kv", 2),
		HeadDim:         u64("qwen4exp.attention.key_length", 256),
		CompressRatio:   4,
		IdxHeads:        u64("qwen4exp.attention.indexer.head_count", 4),
		IdxKeyDim:       u64("qwen4exp.attention.indexer.key_length", 128),
		IdxTopK:         u64("qwen4exp.attention.indexer.top_k", 2048),
		ExpertCount:     u64("qwen4exp.expert_count", 512),
		ExpertUsedCount: u64("qwen4exp.expert_used_count", 10),
		ExpertFFNDim:    u64("qwen4exp.expert_feed_forward_length", 640),
		SharedFFNDim:    u64("qwen4exp.expert_shared_feed_forward_length", 640),
		PLELayer:        1,
		PLENGramSize:    u64("qwen4exp.ple.ngram_size", 3),
		PLEHeadsPerNG:   u64("qwen4exp.ple.heads_per_ngram", 8),
		PLEHeadDim:      u64("qwen4exp.embedding_length_per_layer_input", 160),
		PLEConvKernel:   u64("qwen4exp.ple.conv_kernel", 4),
		PLEEOSTokenID:   int32(u64("qwen4exp.ple.eos_token_id", 248044)),
		PLEMultipliers:  pleMults,
		PLEHeadSizes:    pleSizes,
		PLEHeadOffsets:  pleOffsets,
	}
	cfg.HCD = cfg.HC * cfg.D

	kvQuantMode, errKVQ := ParseKVQuantMode(opts.KVQuant)
	if errKVQ != nil {
		return nil, errKVQ
	}
	maxCtx := opts.MaxContextLength
	if maxCtx <= 0 {
		maxCtx = cfg.ContextLength
	}
	if maxCtx < cfg.ContextLength {
		maxCtx = cfg.ContextLength
	}
	// Align residentCells to a multiple of 4 (1 page = 4 cells)
	resCells := (opts.KVResidentCells / 4) * 4
	if resCells < 256 {
		resCells = 256
	}

	optInFast := !opts.DeterministicPrefill
	if os.Getenv("SINFERENCE_OPTIN") == "0" {
		optInFast = false
	}
	cpIntv := opts.CheckpointInterval
	if cpIntv == 0 {
		cpIntv = DefaultCheckpointInterval
	}

	pool := cpuexec.NewPool(opts.CPUWorkers)
	auxCPUs, errAux := cpuexec.ParseAuxCPUs(opts.AuxCPUs, pool.Workers())
	if errAux != nil {
		pool.Close()
		return nil, errAux
	}

	e := &Engine{
		Cfg:                cfg,
		Tokenizer:          tok,
		vkCtx:              vkCtx,
		cpuPool:            pool,
		auxCPUs:            auxCPUs,
		pinHostCore0:       len(auxCPUs) > 0,
		pleReader:          pleReader,
		pleType:            pleInfo.Type,
		pleRowBytes:        pleRowBytes,
		pleCacheFile:       opts.PLECacheFile,
		pleCacheMeta: iouring.PLECacheMeta{
			PLEType:     uint32(pleInfo.Type),
			RowBytes:    pleRowBytes,
			PLEFileSize: pleFileSize,
			ConfigHash:  iouring.ComputePLEConfigHash(cfg.PLEEOSTokenID, cfg.PLEMultipliers, cfg.PLEHeadSizes, cfg.PLEHeadOffsets),
		},
		shard1:             s1,
		shard2:             s2,
		pleFile:            pleFile,
		layers:             make([]gpuLayer, cfg.BlockCount),
		expertLocs:         make([]ExpertLoc, cfg.BlockCount*cfg.ExpertCount),
		gdnLayerIdx:        make([]int, cfg.BlockCount),
		qsaLayerIdx:        make([]int, cfg.BlockCount),
		kvResCells:         resCells,
		kvQuant:            kvQuantMode,
		kvFlags:            kvQuantMode.KVFlags(),
		maxCtx:             maxCtx,
		kvPrefetchLayer:    -1,
		kvPfStageLayer:     -1,
		optInFast:          optInFast,
		checkpointIntv:     cpIntv,
		disableSpeculative: opts.DisableSpeculative,
		mtpSpecOverride:    opts.MTPSpec,
		mtpCumOverride:     float32(opts.MTPCum),
	}
	gIdx, qIdx := 0, 0
	for l := 0; l < cfg.BlockCount; l++ {
		if l%cfg.FullAttnIntv == cfg.FullAttnIntv-1 {
			e.gdnLayerIdx[l] = -1
			e.qsaLayerIdx[l] = qIdx
			qIdx++
		} else {
			e.gdnLayerIdx[l] = gIdx
			e.qsaLayerIdx[l] = -1
			gIdx++
		}
	}
	e.initShard2ExpertRaw()

	var errInit error
	if e.cmdPool, errInit = vkCtx.CreateCommandPool(); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.cbA, errInit = vkCtx.AllocCommandBuffer(e.cmdPool); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.cbB, errInit = vkCtx.AllocCommandBuffer(e.cmdPool); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if e.cbCommit, errInit = vkCtx.AllocCommandBuffer(e.cmdPool); errInit != nil {
		e.Close()
		return nil, errInit
	}
	if vkCtx.Info.QueueCount > 1 {
		e.commitQueue = 1
	}
	if e.semGPU, errInit = vkCtx.CreateTimelineSemaphore(0); errInit != nil {
		e.Close()
		return nil, errInit
	}

	if err := e.compilePipelines(); err != nil {
		e.Close()
		return nil, fmt.Errorf("compile pipelines: %w", err)
	}
	if err := e.initKVStreamingResources(); err != nil {
		e.Close()
		return nil, fmt.Errorf("init KV streaming resources: %w", err)
	}
	if err := e.allocScratch(); err != nil {
		e.Close()
		return nil, fmt.Errorf("alloc scratch: %w", err)
	}

	uploader, err := NewStagingUploader(vkCtx)
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("staging uploader: %w", err)
	}
	defer uploader.Close()

	if err := e.uploadDenseAndLUTs(uploader, opts); err != nil {
		e.Close()
		return nil, fmt.Errorf("upload dense weights: %w", err)
	}
	stopPrefetch()

	// Create active session + optional MTP drafter BEFORE expert cache allocation so their VRAM is accounted for!
	sess, err := e.NewSession()
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("alloc session state: %w", err)
	}
	e.activeSession = sess

	if opts.MTPPath != "" {
		if e.mtp, err = LoadMTP(e, uploader, opts.MTPPath, opts.DraftVocabPath); err != nil {
			e.Close()
			return nil, fmt.Errorf("load MTP: %w", err)
		}
	}

	if err := e.loadExpertsFast2Stage(uploader, opts); err != nil {
		e.Close()
		return nil, fmt.Errorf("load experts 3-tier: %w", err)
	}

	if err := e.preRecordGDNBuffers(sess); err != nil {
		e.Close()
		return nil, fmt.Errorf("prerecord GDN command buffers: %w", err)
	}

	if err := e.initMegakernel(sess, uploader); err != nil {
		e.Close()
		return nil, fmt.Errorf("init Phase 7 megakernel: %w", err)
	}
	if err := e.initDGCCommit(); err != nil {
		e.Close()
		return nil, fmt.Errorf("init DGC commit: %w", err)
	}
	if err := e.initGPUDecodeIdx(); err != nil {
		e.Close()
		return nil, fmt.Errorf("init GPU Decode QSA indexer: %w", err)
	}
	if e.mtp != nil {
		if err := e.mtp.RebuildPreRecCB(); err != nil {
			e.Close()
			return nil, fmt.Errorf("rebuild MTP preRec CB: %w", err)
		}
	}

	if e.adapt, err = NewAdaptiveCache(vkCtx, cfg.BlockCount*cfg.ExpertCount, opts.Adapt); err != nil {
		e.Close()
		return nil, fmt.Errorf("adaptive cache: %w", err)
	}

	e.Metrics.LoadDurationSec = time.Since(tStart).Seconds()
	return e, nil
}

func (e *Engine) Close() {
	if e == nil {
		return
	}
	// Cancel and join Phase 2 background RAM expansion BEFORE freeing any RAM segments or files!
	e.phase2Cancel.Store(true)
	e.phase2WG.Wait()
	if e.adapt != nil {
		e.adapt.Close()
		e.adapt = nil
	}
	if e.mtp != nil {
		e.mtp.Close()
		e.mtp = nil
	}
	if e.vkCtx != nil {
		_ = e.vkCtx.DeviceWaitIdle()
	}
	if e.activeSession != nil {
		e.DestroySession(e.activeSession)
		e.activeSession = nil
	}
	e.elasticMu.Lock()
	for _, s := range e.ramSegs {
		s.Free()
	}
	e.ramSegs = nil
	for _, sp := range e.spillSegs {
		sp.Free()
	}
	e.spillSegs = nil
	if e.vkCtx != nil {
		e.closeCheckpointResources()
		e.closeKVStreamingResources()
		e.closeGPUDecodeIdx()
		e.closeDGCCommit()
		e.closeMegakernel()
		e.closeElasticBounce()
		e.closePrefill()
		for _, s := range e.vramSegs {
			e.vkCtx.DestroyBuffer(s.Buf)
		}
		e.vramSegs = nil
		for _, b := range e.denseBufs {
			e.vkCtx.DestroyBuffer(b)
		}
		e.denseBufs = nil
		for _, b := range e.scratchAll {
			e.vkCtx.DestroyBuffer(b)
		}
		e.scratchAll = nil
		for _, p := range e.matVecPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		for bt := 0; bt < 5; bt++ {
			for _, p := range e.matVecBatchPipes[bt] {
				e.vkCtx.DestroyComputePipeline(p)
			}
			e.vkCtx.DestroyComputePipeline(e.matVecBF16SmallPipes[bt])
			e.vkCtx.DestroyComputePipeline(e.matVecQ8SmallPipes[bt])
		}
		for _, p := range e.batchGateUpPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		for _, p := range e.batchDownPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		for _, p := range e.uniqGateUpPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		for _, p := range e.uniqDownPipes {
			e.vkCtx.DestroyComputePipeline(p)
		}
		e.vkCtx.DestroyComputePipeline(e.pipeReduceDown)
		e.vkCtx.DestroyComputePipeline(e.pipePLEApply)
		e.vkCtx.DestroyComputePipeline(e.pipePLECommit)
		e.vkCtx.DestroyComputePipeline(e.pipeMTPRouter)
		e.vkCtx.DestroyComputePipeline(e.pipeArgmaxTop1)
		e.vkCtx.DestroyComputePipeline(e.pipeArgmaxTop1S1)
		e.vkCtx.DestroyComputePipeline(e.pipeArgmaxTop1S2)
		e.vkCtx.DestroyComputePipeline(e.pipeArgmaxTop1S2Gate)
		e.vkCtx.DestroyComputePipeline(e.pipeSamplePenalty)
		e.vkCtx.DestroyComputePipeline(e.pipeSampleTopKS1)
		e.vkCtx.DestroyComputePipeline(e.pipeSampleVerifyS2)
		e.vkCtx.DestroyComputePipeline(e.pipeMTPSampleS2Gate)
		e.vkCtx.DestroyComputePipeline(e.pipeQ8Coop)
		e.vkCtx.DestroyComputePipeline(e.pipeQ8CoopV4)
		e.vkCtx.DestroyComputePipeline(e.pipeQ6Coop)
		e.vkCtx.DestroyComputePipeline(e.pipeQ6Coop32)
		e.vkCtx.DestroyComputePipeline(e.pipeHCNorm)
		e.vkCtx.DestroyComputePipeline(e.pipeHCNormBatch)
		e.vkCtx.DestroyComputePipeline(e.pipeSiLUDiv4)
		e.vkCtx.DestroyComputePipeline(e.pipeHCMixUp)
		e.vkCtx.DestroyComputePipeline(e.pipeHCMixUpBatch)
		e.vkCtx.DestroyComputePipeline(e.pipeSwiGLU)
		e.vkCtx.DestroyComputePipeline(e.pipeVecAdd)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNConv)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNConvBatch)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNConvCom)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNL2)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNL2Batch)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNRec)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNRecBatch)
		e.vkCtx.DestroyComputePipeline(e.pipeGDNStateCom)
		e.vkCtx.DestroyComputePipeline(e.pipeQSANorm)
		e.vkCtx.DestroyComputePipeline(e.pipeQSANormBatch)
		e.vkCtx.DestroyComputePipeline(e.pipeQSAAttn)
		e.vkCtx.DestroyComputePipeline(e.pipeQSAAttnBatch)
		if e.pipeQSAAttnSplitS1 != nil {
			e.vkCtx.DestroyComputePipeline(e.pipeQSAAttnSplitS1)
		}
		if e.pipeQSAAttnSplitS2 != nil {
			e.vkCtx.DestroyComputePipeline(e.pipeQSAAttnSplitS2)
		}
		e.vkCtx.DestroyComputePipeline(e.pipeZeroBuf)
		e.vkCtx.DestroyComputePipeline(e.pipeCopyVec4)
		e.vkCtx.DestroyComputePipeline(e.pipeMTPFuseR)
		e.vkCtx.DestroyComputePipeline(e.pipeMTPEmbNorm)
		e.vkCtx.DestroyComputePipeline(e.pipeMatVecQ4SoAT1)
		e.vkCtx.DestroySemaphore(e.semGPU)
		e.vkCtx.DestroyCommandPool(e.cmdPool)
		e.vkCtx.Close()
		e.vkCtx = nil
	}
	e.elasticMu.Unlock()
	if e.cpuPool != nil {
		e.cpuPool.Close()
		e.cpuPool = nil
	}
	e.plePreloadCancel.Store(true)
	e.plePreloadWG.Wait()
	if e.pleCacheFile != "" {
		e.SavePLECacheIfDirty(false)
	}
	if e.pleReader != nil {
		e.pleReader.Close()
		e.pleReader = nil
	}
	if e.shard1 != nil {
		_ = e.shard1.Close()
	}
	if e.shard2 != nil {
		_ = e.shard2.Close()
	}
	if e.pleFile != nil {
		_ = e.pleFile.Close()
	}
}

// PLEType returns the detected quantization type of per_layer_token_embd.weight (IQ4_NL, Q8_0, or BF16).
func (e *Engine) PLEType() gguf.TensorType {
	return e.pleType
}

// MaxContextLength returns the configured maximum context length in tokens.
func (e *Engine) MaxContextLength() int {
	if e == nil {
		return 0
	}
	return e.maxCtx
}

// PLERowBytes returns the byte stride of one 160-element PLE row (90, 170, or 320).
func (e *Engine) PLERowBytes() uint64 {
	return e.pleRowBytes
}

func (e *Engine) compilePipelines() error {
	e.matVecPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	types := []gguf.TensorType{
		gguf.TypeF32, gguf.TypeBF16, gguf.TypeQ8_0, gguf.TypeQ6_K,
		gguf.TypeQ5_0, gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S,
	}
	for _, tt := range types {
		p, err := e.vkCtx.CreateComputePipeline(spirv.MatVecShader(tt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("MatVec(%s): %w", tt, err)
		}
		e.registerPipeline(p, "MatVec_"+tt.String())
		e.matVecPipes[tt] = p
	}
	// Phase 4/22 optimized batched T=1..6 MatVec pipelines (Q8_0 Row-SoA, 600 GB/s Q6_K LDS, coalesced BF16 & F32)
	for bt := 1; bt <= 6; bt++ {
		m := make(map[gguf.TensorType]*vk.ComputePipeline)
		var err error
		if m[gguf.TypeQ8_0], err = e.vkCtx.CreateComputePipeline(spirv.MatVecQ8_0_SoA_BatchV2Shader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecQ8_0_SoA_V2(T=%d): %w", bt, err)
		}
		e.registerPipeline(m[gguf.TypeQ8_0], fmt.Sprintf("MatVecQ8_SoA_V2_T%d", bt))
		if m[gguf.TypeQ6_K], err = e.vkCtx.CreateComputePipeline(spirv.MatVecQ6_K_BatchShader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecQ6_K_Batch(T=%d): %w", bt, err)
		}
		e.registerPipeline(m[gguf.TypeQ6_K], fmt.Sprintf("MatVecQ6K_T%d", bt))
		if m[gguf.TypeBF16], err = e.vkCtx.CreateComputePipeline(spirv.MatVecBF16_BatchShader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecBF16_Batch(T=%d): %w", bt, err)
		}
		e.registerPipeline(m[gguf.TypeBF16], fmt.Sprintf("MatVecBF16_T%d", bt))
		if m[gguf.TypeF32], err = e.vkCtx.CreateComputePipeline(spirv.MatVecF32_BatchShader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecF32_Batch(T=%d): %w", bt, err)
		}
		e.registerPipeline(m[gguf.TypeF32], fmt.Sprintf("MatVecF32_T%d", bt))
		if e.matVecBF16SmallPipes[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.MatVecBF16_SmallRowsBatchShader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecBF16_SmallRows(T=%d): %w", bt, err)
		}
		e.registerPipeline(e.matVecBF16SmallPipes[bt-1], fmt.Sprintf("MatVecBF16_Small_T%d", bt))
		if e.matVecQ8SmallPipes[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.MatVecQ8_0_SoA_SmallRowsBatchShader(bt), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
			return fmt.Errorf("MatVecQ8_0_SmallRows(T=%d): %w", bt, err)
		}
		e.registerPipeline(e.matVecQ8SmallPipes[bt-1], fmt.Sprintf("MatVecQ8_Small_T%d", bt))
		e.matVecBatchPipes[bt-1] = m
	}
	e.batchGateUpPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	e.uniqGateUpPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, gt := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeQ2_0} {
		p, err := e.vkCtx.CreateComputePipeline(spirv.BatchMultiExpertGateUpSwiGLUV2Shader(gt), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchGateUpV2(%s): %w", gt, err)
		}
		e.registerPipeline(p, "BatchGateUpV2_"+gt.String())
		e.batchGateUpPipes[gt] = p
		pu, err := e.vkCtx.CreateComputePipeline(spirv.BatchUniqueExpertGateUpSwiGLUV2Shader(gt), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchUniqueGateUpV2(%s): %w", gt, err)
		}
		e.registerPipeline(pu, "UniqGateUpV2_"+gt.String())
		e.uniqGateUpPipes[gt] = pu
	}
	for _, gt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ8_0} {
		p, err := e.vkCtx.CreateComputePipeline(spirv.BatchMultiExpertGateUpSwiGLUV2Shader(gt), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchGateUpV2(%s): %w", gt, err)
		}
		e.registerPipeline(p, "BatchGateUpV2_"+gt.String())
		e.batchGateUpPipes[gt] = p
	}
	e.batchDownPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	e.uniqDownPipes = make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
		p, err := e.vkCtx.CreateComputePipeline(spirv.BatchMultiExpertDownAccumV2Shader(dt), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchDownV2(%s): %w", dt, err)
		}
		e.registerPipeline(p, "BatchDownV2_"+dt.String())
		e.batchDownPipes[dt] = p
		pu, err := e.vkCtx.CreateComputePipeline(spirv.BatchUniqueExpertDownV2Shader(dt), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchUniqueDownV2(%s): %w", dt, err)
		}
		e.registerPipeline(pu, "UniqDownV2_"+dt.String())
		e.uniqDownPipes[dt] = pu
	}
	{
		p, err := e.vkCtx.CreateComputePipeline(spirv.BatchMultiExpertDownAccumV2Shader(gguf.TypeQ8_0), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32)
		if err != nil {
			return fmt.Errorf("BatchDownV2(Q8_0): %w", err)
		}
		e.registerPipeline(p, "BatchDownV2_Q8_0")
		e.batchDownPipes[gguf.TypeQ8_0] = p
	}
	var errPipe error
	if e.pipeReduceDown, errPipe = e.vkCtx.CreateComputePipeline(spirv.ReduceExpertDownShader(), uint32(unsafe.Sizeof(spirv.BatchMultiExpertPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("ReduceExpertDown: %w", errPipe)
	}
	e.registerPipeline(e.pipeReduceDown, "ReduceExpertDown")
	if e.pipePLEApply, errPipe = e.vkCtx.CreateComputePipeline(spirv.PLEApplyBatchShader(), uint32(unsafe.Sizeof(spirv.PLEBatchPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("PLEApplyBatch: %w", errPipe)
	}
	e.registerPipeline(e.pipePLEApply, "PLEApplyBatch")
	if e.pipePLECommit, errPipe = e.vkCtx.CreateComputePipeline(spirv.PLECommitShader(), uint32(unsafe.Sizeof(spirv.PLEBatchPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("PLECommit: %w", errPipe)
	}
	e.registerPipeline(e.pipePLECommit, "PLECommit")
	if e.pipeMTPRouter, errPipe = e.vkCtx.CreateComputePipeline(spirv.MTPRouterTop10Shader(), uint32(unsafe.Sizeof(spirv.MTPRouterTop10PushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MTPRouterTop10: %w", errPipe)
	}
	e.registerPipeline(e.pipeMTPRouter, "MTPRouterTop10")
	if e.pipeArgmaxTop1, errPipe = e.vkCtx.CreateComputePipeline(spirv.ArgmaxTop1ProbShader(), uint32(unsafe.Sizeof(spirv.ArgmaxTop1ProbPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("ArgmaxTop1Prob: %w", errPipe)
	}
	e.registerPipeline(e.pipeArgmaxTop1, "ArgmaxTop1Prob")
	if e.pipeArgmaxTop1S1, errPipe = e.vkCtx.CreateComputePipeline(spirv.ArgmaxTop1ProbStage1Shader(), uint32(unsafe.Sizeof(spirv.ArgmaxTop1ProbPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("ArgmaxTop1ProbS1: %w", errPipe)
	}
	e.registerPipeline(e.pipeArgmaxTop1S1, "ArgmaxTop1ProbS1")
	if e.pipeArgmaxTop1S2, errPipe = e.vkCtx.CreateComputePipeline(spirv.ArgmaxTop1ProbStage2Shader(), uint32(unsafe.Sizeof(spirv.ArgmaxTop1ProbPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("ArgmaxTop1ProbS2: %w", errPipe)
	}
	e.registerPipeline(e.pipeArgmaxTop1S2, "ArgmaxTop1ProbS2")
	if e.pipeArgmaxTop1S2Gate, errPipe = e.vkCtx.CreateComputePipeline(spirv.ArgmaxTop1ProbStage2GateShader(), uint32(unsafe.Sizeof(spirv.ArgmaxTop1GatePushConst{})), 32); errPipe != nil {
		return fmt.Errorf("ArgmaxTop1ProbS2Gate: %w", errPipe)
	}
	e.registerPipeline(e.pipeArgmaxTop1S2Gate, "ArgmaxTop1ProbS2Gate")
	sampPcSz := uint32(unsafe.Sizeof(spirv.GPUSamplePushConst{}))
	if e.pipeSamplePenalty, errPipe = e.vkCtx.CreateComputePipeline(spirv.SamplePenaltyShader(), sampPcSz, 32); errPipe != nil {
		return fmt.Errorf("SamplePenalty: %w", errPipe)
	}
	e.registerPipeline(e.pipeSamplePenalty, "SamplePenalty")
	if e.pipeSampleTopKS1, errPipe = e.vkCtx.CreateComputePipeline(spirv.SampleTopKStage1Shader(), sampPcSz, 32); errPipe != nil {
		return fmt.Errorf("SampleTopKS1: %w", errPipe)
	}
	e.registerPipeline(e.pipeSampleTopKS1, "SampleTopKS1")
	if e.pipeSampleVerifyS2, errPipe = e.vkCtx.CreateComputePipeline(spirv.SampleVerifyStage2Shader(true), sampPcSz, 32); errPipe != nil {
		return fmt.Errorf("SampleVerifyS2: %w", errPipe)
	}
	e.registerPipeline(e.pipeSampleVerifyS2, "SampleVerifyS2")
	if e.pipeMTPSampleS2Gate, errPipe = e.vkCtx.CreateComputePipeline(spirv.MTPSampleStage2GateShader(true), uint32(unsafe.Sizeof(spirv.MTPSampleGatePushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MTPSampleS2Gate: %w", errPipe)
	}
	e.registerPipeline(e.pipeMTPSampleS2Gate, "MTPSampleS2Gate")
	if e.pipeQ8Coop, errPipe = e.vkCtx.CreateComputePipeline(spirv.MatVecQ8_0_SoA_CoopFP16V3Shader(), uint32(unsafe.Sizeof(spirv.MatVecCoopPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MatVecQ8_0_SoA_CoopFP16V3: %w", errPipe)
	}
	e.registerPipeline(e.pipeQ8Coop, "MatVecQ8_SoA_CoopFP16V3")
	if e.pipeQ8CoopV4, errPipe = e.vkCtx.CreateComputePipeline(spirv.MatVecQ8_0_SoA_CoopFP16V4Shader(), uint32(unsafe.Sizeof(spirv.MatVecCoopPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MatVecQ8_0_SoA_CoopFP16V4: %w", errPipe)
	}
	e.registerPipeline(e.pipeQ8CoopV4, "MatVecQ8_SoA_CoopFP16V4")
	if e.pipeQ6Coop, errPipe = e.vkCtx.CreateComputePipeline(spirv.MatVecQ6_K_CoopFP16V2Shader(), uint32(unsafe.Sizeof(spirv.MatVecCoopPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MatVecQ6_K_CoopFP16V2: %w", errPipe)
	}
	e.registerPipeline(e.pipeQ6Coop, "MatVecQ6K_CoopFP16V2")
	if e.pipeQ6Coop32, errPipe = e.vkCtx.CreateComputePipeline(spirv.MatVecQ6_K_CoopFP16V2_32RShader(), uint32(unsafe.Sizeof(spirv.MatVecCoopPushConst{})), 32); errPipe != nil {
		return fmt.Errorf("MatVecQ6_K_CoopFP16V2_32R: %w", errPipe)
	}
	e.registerPipeline(e.pipeQ6Coop32, "MatVecQ6K_CoopFP16V2_32R")

	var err error
	if e.pipeHCNorm, err = e.vkCtx.CreateComputePipeline(spirv.HCWriteNormShader(), uint32(unsafe.Sizeof(spirv.HCWriteNormPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeHCNorm, "HCWriteNorm")
	if e.pipeHCNormBatch, err = e.vkCtx.CreateComputePipeline(spirv.HCWriteNormBatchShader(), uint32(unsafe.Sizeof(spirv.HCWriteNormBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeHCNormBatch, "HCWriteNormBatch")
	if e.pipeSiLUDiv4, err = e.vkCtx.CreateComputePipeline(spirv.SiLUDiv4Shader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeSiLUDiv4, "SiLUDiv4")
	if e.pipeHCMixUp, err = e.vkCtx.CreateComputePipeline(spirv.HCMixUpShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeHCMixUp, "HCMixUp")
	if e.pipeHCMixUpBatch, err = e.vkCtx.CreateComputePipeline(spirv.HCMixUpBatchShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeHCMixUpBatch, "HCMixUpBatch")
	if e.pipeSwiGLU, err = e.vkCtx.CreateComputePipeline(spirv.SwiGLUShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeSwiGLU, "SwiGLU")
	if e.pipeVecAdd, err = e.vkCtx.CreateComputePipeline(spirv.VecAddScaledShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeVecAdd, "VecAddScaled")
	if e.pipeGDNConv, err = e.vkCtx.CreateComputePipeline(spirv.GDNConvShader(), uint32(unsafe.Sizeof(spirv.GDNConvPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNConv, "GDNConv")
	if e.pipeGDNConvBatch, err = e.vkCtx.CreateComputePipeline(spirv.GDNConvBatchShader(), uint32(unsafe.Sizeof(spirv.GDNConvBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNConvBatch, "GDNConvBatch")
	if e.pipeGDNConvCom, err = e.vkCtx.CreateComputePipeline(spirv.GDNConvCommitShader(), uint32(unsafe.Sizeof(spirv.GDNConvBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNConvCom, "GDNConvCommit")
	if e.pipeGDNL2, err = e.vkCtx.CreateComputePipeline(spirv.GDNL2NormShader(), 16, 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNL2, "GDNL2Norm")
	if e.pipeGDNL2Batch, err = e.vkCtx.CreateComputePipeline(spirv.GDNL2NormBatchShader(), 16, 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNL2Batch, "GDNL2NormBatch")
	if e.pipeGDNRec, err = e.vkCtx.CreateComputePipeline(spirv.GDNRecurrenceShader(), uint32(unsafe.Sizeof(spirv.GDNRecurrencePushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNRec, "GDNRecurrence")
	if e.pipeGDNRecBatch, err = e.vkCtx.CreateComputePipeline(spirv.GDNRecurrenceBatchShader(), uint32(unsafe.Sizeof(spirv.GDNRecurrenceBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNRecBatch, "GDNRecurrenceBatch")
	if e.pipeGDNStateCom, err = e.vkCtx.CreateComputePipeline(spirv.GDNStateCommitShader(), 24, 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeGDNStateCom, "GDNStateCommit")
	if e.pipeQSANorm, err = e.vkCtx.CreateComputePipeline(spirv.QSANormRoPEKVShader(), uint32(unsafe.Sizeof(spirv.QSANormRoPEKVPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeQSANorm, "QSANormRoPEKV")
	if e.pipeQSANormBatch, err = e.vkCtx.CreateComputePipeline(spirv.QSANormRoPEKVBatchShader(), uint32(unsafe.Sizeof(spirv.QSANormRoPEKVBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeQSANormBatch, "QSANormRoPEKVBatch")
	if e.pipeQSAAttn, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeQSAAttn, "QSAAttention")
	if e.pipeQSAAttnBatch, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionBatchV2Shader(), uint32(unsafe.Sizeof(spirv.QSAAttentionBatchPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeQSAAttnBatch, "QSAAttentionBatchV2")
	if pS1, errS1 := e.vkCtx.CreateComputePipeline(spirv.QSAAttentionGQASplitKVStage1Shader(), uint32(unsafe.Sizeof(spirv.QSAAttentionBatchPushConst{})), 32); errS1 == nil {
		if pS2, errS2 := e.vkCtx.CreateComputePipeline(spirv.QSAAttentionGQASplitKVReduceShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionSplitReducePushConst{})), 32); errS2 == nil {
			e.pipeQSAAttnSplitS1 = pS1
			e.pipeQSAAttnSplitS2 = pS2
			e.registerPipeline(e.pipeQSAAttnSplitS1, "QSAAttnGQASplitS1")
			e.registerPipeline(e.pipeQSAAttnSplitS2, "QSAAttnGQASplitS2")
		} else {
			e.vkCtx.DestroyComputePipeline(pS1)
		}
	}
	if e.pipeZeroBuf, err = e.vkCtx.CreateComputePipeline(spirv.ZeroBufShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeZeroBuf, "ZeroBuf")
	if e.pipeCopyVec4, err = e.vkCtx.CreateComputePipeline(spirv.CopyVec4Shader(256), uint32(unsafe.Sizeof(spirv.CopyVec4PushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeCopyVec4, "CopyVec4")
	if e.pipeMTPFuseR, err = e.vkCtx.CreateComputePipeline(spirv.MTPFuseRShader(), uint32(unsafe.Sizeof(spirv.ElemPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeMTPFuseR, "MTPFuseR")
	if e.pipeMTPEmbNorm, err = e.vkCtx.CreateComputePipeline(spirv.MTPEmbLookupNormShader(), uint32(unsafe.Sizeof(spirv.MTPEmbLookupNormPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeMTPEmbNorm, "MTPEmbLookupNorm")
	if e.pipeMatVecQ4SoAT1, err = e.vkCtx.CreateComputePipeline(spirv.MatVecQ4_0_SoA_T1Shader(), uint32(unsafe.Sizeof(spirv.MatVecPushConst{})), 32); err != nil {
		return err
	}
	e.registerPipeline(e.pipeMatVecQ4SoAT1, "MatVecQ4_0_SoA_T1")
	return nil
}

func (e *Engine) allocScratch() error {
	// CPU-cached WB SysRAM (memoryTypes[5]): 40+ GB/s CPU reads, zero WC ReBAR read stall!
	allocHostReadF32 := func(n int) (*vk.Buffer, []float32, error) {
		b, err := e.vkCtx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, unsafe.Slice((*float32)(p), n), nil
	}
	allocHostReadU32 := func(n int) (*vk.Buffer, []uint32, error) {
		b, err := e.vkCtx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, unsafe.Slice((*uint32)(p), n), nil
	}
	allocReBARWriteU32 := func(n int) (*vk.Buffer, []uint32, error) {
		b, err := e.vkCtx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, unsafe.Slice((*uint32)(p), n), nil
	}
	// Pure DEVICE_LOCAL GDDR6 VRAM (memoryTypes[0]): max 640 GB/s GPU R/W!
	allocDevOnly := func(bytes uint64) (*vk.Buffer, error) {
		b, err := e.vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = e.vkCtx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, nil
	}

	const T = MaxBatchT
	var err error
	if e.scR, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scRHost, e.hR, err = allocHostReadF32(T * e.Cfg.HCD); err != nil {
		return err
	}
	if e.scXN, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scLo, err = allocDevOnly(uint64(T * e.Cfg.HCLR * 4)); err != nil {
		return err
	}
	if e.scUp, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scX, err = allocDevOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scXHost, e.hX, err = allocHostReadF32(T * e.Cfg.D); err != nil {
		return err
	}
	if e.scPrevOut, err = allocDevOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scPrevInj, err = allocDevOnly(uint64(T * e.Cfg.HC * 4)); err != nil {
		return err
	}
	// Allocate per-layer page-aligned scCPUMiss slots [BlockCount][MaxBatchT * D] (48 x 160 KiB = 7.5 MiB)
	// in HOST_CACHED SysRAM so each layer in single-submit preRecChain47 reads a disjoint slot invalidated
	// ONCE at Layer 0 start -> zero per-layer 64 MB L2$ flushes AND 100% cache coherency!
	if e.scCPUMiss, e.hCPUMiss, err = allocHostReadF32(e.Cfg.BlockCount * T * e.Cfg.D); err != nil {
		return err
	}
	if e.scQKVIn, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scQKVOut, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scZ, err = allocDevOnly(uint64(T * e.Cfg.SSMInnerSize * 4)); err != nil {
		return err
	}
	if e.scAlpha, err = allocDevOnly(uint64(T * e.Cfg.SSMTimeRank * 4)); err != nil {
		return err
	}
	if e.scBeta, err = allocDevOnly(uint64(T * e.Cfg.SSMTimeRank * 4)); err != nil {
		return err
	}
	if e.scGDNOut, err = allocDevOnly(uint64(T * e.Cfg.SSMInnerSize * 4)); err != nil {
		return err
	}
	if e.scQFull, err = allocDevOnly(uint64(T * e.Cfg.NHead * e.Cfg.HeadDim * 2 * 4)); err != nil {
		return err
	}
	if e.scKCur, err = allocDevOnly(uint64(T * e.Cfg.NHeadKV * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	if e.scVCur, err = allocDevOnly(uint64(T * e.Cfg.NHeadKV * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	if e.scQSAOut, err = allocDevOnly(uint64(T * e.Cfg.NHead * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	splitSlots := T * 16
	if splitSlots < 2*32 {
		splitSlots = 2 * 32
	}
	if e.scQSASplitPart, err = allocDevOnly(uint64(splitSlots * e.Cfg.NHead * spirv.QSAAttentionSplitPartStrideF32 * 4)); err != nil {
		return err
	}
	if e.scIdxQ, e.hIdxQ, err = allocHostReadF32(T * e.Cfg.IdxHeads * e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scIdxKRaw, e.hIdxKRaw, err = allocHostReadF32(12 * T * e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scSel, e.hSel, err = allocReBARWriteU32(T * QSASelStride); err != nil {
		return err
	}
	var hSelIdent []uint32
	if e.scSelIdent, hSelIdent, err = allocReBARWriteU32(T * QSASelStride); err != nil {
		return err
	}
	for ti := 0; ti < T; ti++ {
		base := ti * QSASelStride
		for p := 0; p < QSASelStride; p++ {
			hSelIdent[base+p] = uint32(p)
		}
	}
	if e.scLiveBasePos, e.hLiveBasePos, err = allocHostReadU32(16); err != nil {
		return err
	}
	if e.scWidths, e.hWidths, err = allocHostReadU32(T); err != nil {
		return err
	}
	if e.scPos3D, e.hPos3D, err = allocReBARWriteU32(T * 3); err != nil {
		return err
	}
	if e.scRouter, e.hRouter, err = allocHostReadF32(T * e.Cfg.ExpertCount); err != nil {
		return err
	}
	if e.scExpGate, err = allocDevOnly(uint64(e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	if e.scExpUp, err = allocDevOnly(uint64(e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	// Up to T * 10 hits simultaneously
	if e.scExpHid, err = allocDevOnly(uint64(T * 10 * e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	if e.scShGate, err = allocDevOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scShUp, err = allocDevOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scShHid, err = allocDevOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scPLEEmb, e.hPLEEmb, err = allocHostReadF32(T * e.Cfg.D); err != nil {
		return err
	}
	if e.scPLEKey, err = allocDevOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scPLEVal, err = allocDevOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scShGateDot, e.hShGateDot, err = allocHostReadF32(T); err != nil {
		return err
	}
	if e.scExpDownTmp, err = allocDevOnly(uint64(T * 10 * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scLogits, e.hLogits, err = allocHostReadF32(T * e.Cfg.VocabSize); err != nil {
		return err
	}
	if e.scLogitsDev, err = allocDevOnly(uint64(T * e.Cfg.VocabSize * 4)); err != nil {
		return err
	}
	if e.scArgmaxPart, err = allocDevOnly(uint64(T * 64 * 16)); err != nil {
		return err
	}
	topBuf, err := e.vkCtx.CreateBuffer(uint64(T*16), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		topBuf, err = e.vkCtx.CreateBuffer(uint64(T*16), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			return err
		}
	}
	topPtr, err := e.vkCtx.MapBuffer(topBuf)
	if err != nil {
		e.vkCtx.DestroyBuffer(topBuf)
		return err
	}
	e.scratchAll = append(e.scratchAll, topBuf)
	e.scTop1Out = topBuf
	e.hTop1Out = unsafe.Slice((*uint32)(topPtr), T*4)
	if e.scTopKPart, err = allocDevOnly(uint64(T * spirv.GPUSamplePartStride * 8)); err != nil {
		return err
	}
	allocHostCoherent := func(size uint64) (*vk.Buffer, unsafe.Pointer, error) {
		b, bErr := e.vkCtx.CreateBuffer(size, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if bErr != nil {
			b, bErr = e.vkCtx.CreateBuffer(size, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			if bErr != nil {
				return nil, nil, bErr
			}
		}
		p, mErr := e.vkCtx.MapBuffer(b)
		if mErr != nil {
			e.vkCtx.DestroyBuffer(b)
			return nil, nil, mErr
		}
		e.scratchAll = append(e.scratchAll, b)
		return b, p, nil
	}
	if b, p, err := allocHostCoherent(256); err != nil {
		return err
	} else {
		e.scSampleParam = b
		e.hSampleParam = (*spirv.GPUSampleParam)(p)
	}
	if b, p, err := allocHostCoherent(uint64(spirv.GPUSampleMaxPenalties * 8)); err != nil {
		return err
	} else {
		e.scPenaltyEntries = b
		e.hPenaltyEntries = unsafe.Slice((*uint32)(p), spirv.GPUSampleMaxPenalties*2)
	}
	if b, p, err := allocHostCoherent(128); err != nil {
		return err
	} else {
		e.scSampleOut = b
		e.hSampleOut = (*spirv.GPUSampleOut)(p)
	}
	if e.scESPFlag, e.hESPFlag, err = allocHostReadU32(4); err != nil {
		return err
	}

	// HitPlan & HitRange ReBAR descriptors
	hpBytes := uint64(T * 10 * int(unsafe.Sizeof(spirv.BatchHitPlanEntry{})))
	hpBuf, err := e.vkCtx.CreateBuffer(hpBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	hpPtr, err := e.vkCtx.MapBuffer(hpBuf)
	if err != nil {
		e.vkCtx.DestroyBuffer(hpBuf)
		return err
	}
	e.scratchAll = append(e.scratchAll, hpBuf)
	e.scHitPlan = hpBuf
	e.hHitPlan = unsafe.Slice((*spirv.BatchHitPlanEntry)(hpPtr), T*10)

	hrBytes := uint64(T * int(unsafe.Sizeof(spirv.BatchTokenRange{})))
	hrBuf, err := e.vkCtx.CreateBuffer(hrBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	hrPtr, err := e.vkCtx.MapBuffer(hrBuf)
	if err != nil {
		e.vkCtx.DestroyBuffer(hrBuf)
		return err
	}
	e.scratchAll = append(e.scratchAll, hrBuf)
	e.scHitRange = hrBuf
	e.hHitRange = unsafe.Slice((*spirv.BatchTokenRange)(hrPtr), T)

	// UniqueExpertPlan & HitReduce ReBAR write-only descriptors for deduplicated batch MoE!
	upBytes := uint64(T * 10 * int(unsafe.Sizeof(spirv.UniqueExpertPlanEntry{})))
	upBuf, err := e.vkCtx.CreateBuffer(upBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	upPtr, err := e.vkCtx.MapBuffer(upBuf)
	if err != nil {
		e.vkCtx.DestroyBuffer(upBuf)
		return err
	}
	e.scratchAll = append(e.scratchAll, upBuf)
	e.scUniqPlan = upBuf
	e.hUniqPlan = unsafe.Slice((*spirv.UniqueExpertPlanEntry)(upPtr), T*10)

	redBytes := uint64(T * 10 * int(unsafe.Sizeof(spirv.HitReduceEntry{})))
	redBuf, err := e.vkCtx.CreateBuffer(redBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	redPtr, err := e.vkCtx.MapBuffer(redBuf)
	if err != nil {
		e.vkCtx.DestroyBuffer(redBuf)
		return err
	}
	e.scratchAll = append(e.scratchAll, redBuf)
	e.scHitReduce = redBuf
	e.hHitReduce = unsafe.Slice((*spirv.HitReduceEntry)(redPtr), T*10)

	// GDN speculative verify working state (3 MiB shared across all 36 layers) + per-layer rank-1 rollback logs (52 MiB total in pure DEVICE_LOCAL)
	gdnStateSz := uint64(e.Cfg.SSMTimeRank * e.Cfg.SSMStateSize * e.Cfg.SSMStateSize * 4)
	if e.scGDNWork, err = allocDevOnly(gdnStateSz); err != nil {
		return err
	}
	gdnLogSz := uint64(T * e.Cfg.SSMTimeRank * 257 * 4)
	gdnQKVSz := uint64(T * e.Cfg.HCD * 4)
	for g := 0; g < 36; g++ {
		if e.scGDNLog[g], err = allocDevOnly(gdnLogSz); err != nil {
			return err
		}
		if e.scGDNQKV[g], err = allocDevOnly(gdnQKVSz); err != nil {
			return err
		}
	}
	return nil
}

// uploadDenseAndLUTs packs all dense weights (~3.60 GiB + 521 MiB lm_head) into 512 MiB DEVICE_LOCAL slabs.
func (e *Engine) uploadDenseAndLUTs(uploader *StagingUploader, opts Options) error {
	var curSlab *vk.Buffer
	var curOff uint64
	const slabSz = SegmentBytes

	allocInSlab := func(data []byte) (uint64, error) {
		need := align64(uint64(len(data)))
		if curSlab == nil || curOff+need > slabSz {
			sz := uint64(slabSz)
			if need > sz {
				sz = need
			}
			b, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
			if err != nil {
				b, err = e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
				if err != nil {
					return 0, err
				}
			}
			e.denseBufs = append(e.denseBufs, b)
			curSlab = b
			curOff = 0
		}
		off := curOff
		if err := uploader.Upload(curSlab, off, data); err != nil {
			return 0, err
		}
		curOff += need
		return curSlab.BDA + off, nil
	}

	// Upload quantization LUTs
	var err error
	if e.lutXXSBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8)); err != nil {
		return err
	}
	if e.lutSBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8)); err != nil {
		return err
	}
	if e.lutSignsBDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128)); err != nil {
		return err
	}
	if e.lutIQ4BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16)); err != nil {
		return err
	}
	iq2sF16 := quant.IQ2SGridF16()
	if e.lutSF16BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&iq2sF16[0][0])), len(iq2sF16)*16)); err != nil {
		return err
	}
	iq2xxsF16 := quant.IQ2XXSGridF16()
	if e.lutXXSF16BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&iq2xxsF16[0][0])), len(iq2xxsF16)*16)); err != nil {
		return err
	}
	signF16 := quant.SignMaskF16()
	if e.lutSignMaskF16BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&signF16[0][0])), len(signF16)*16)); err != nil {
		return err
	}
	xxsSignF16 := quant.IQ2XXSSignMaskF16()
	if e.lutXXSSignF16BDA, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&xxsSignF16[0][0])), len(xxsSignF16)*16)); err != nil {
		return err
	}

	uploadTensor := func(name string) (gpuTensor, error) {
		ti, ok := e.shard2.TensorMap[name]
		if !ok {
			return gpuTensor{}, fmt.Errorf("missing tensor %s", name)
		}
		raw, err := e.shard2.RawBytes(ti)
		if err != nil {
			return gpuTensor{}, err
		}
		cols := uint32(ti.Dims[0])
		rows := uint32(1)
		if len(ti.Dims) > 1 {
			rows = uint32(ti.Dims[1])
		}
		// Phase 4: load-time 0-extra-byte, 0-ULP Q8_0 Row-SoA repack (~700 GB/s on R9700)!
		data := raw
		if ti.Type == gguf.TypeQ8_0 && len(ti.Dims) == 2 {
			repacked, err := quant.RepackQ8_0ToSoA(raw, int(rows), int(cols))
			if err != nil {
				return gpuTensor{}, fmt.Errorf("repack Q8_0 SoA %s: %w", name, err)
			}
			data = repacked
		}
		bda, err := allocInSlab(data)
		if err != nil {
			return gpuTensor{}, err
		}
		return gpuTensor{bda: bda, typ: ti.Type, rows: rows, cols: cols}, nil
	}

	decodeHostF32 := func(name string) ([]float32, error) {
		ti, ok := e.shard2.TensorMap[name]
		if !ok {
			return nil, fmt.Errorf("missing tensor %s", name)
		}
		raw, err := e.shard2.RawBytes(ti)
		if err != nil {
			return nil, err
		}
		out := make([]float32, ti.NumElements())
		if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
			return nil, err
		}
		return out, nil
	}

	// Keep token_embd on host mmap (single-row IQ4_XS decode is < 2 us)
	e.tokenEmbdInfo = e.shard2.TensorMap["token_embd.weight"]
	if e.tokenEmbdInfo == nil {
		return fmt.Errorf("missing token_embd.weight")
	}
	if e.tokenEmbdData, err = e.shard2.RawBytes(e.tokenEmbdInfo); err != nil {
		return err
	}

	if e.outputWeight, err = uploadTensor("output.weight"); err != nil {
		return err
	}
	tOutNorm, err := uploadTensor("output_hc_norm.weight")
	if err != nil {
		return err
	}
	e.outputHCNorm = tOutNorm.bda
	if e.outputHCDown, err = uploadTensor("output_hc_down.weight"); err != nil {
		return err
	}
	if e.outputHCUp, err = uploadTensor("output_hc_up.weight"); err != nil {
		return err
	}

	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		gl := &e.layers[l]
		gl.isQSA = (l%e.Cfg.FullAttnIntv == e.Cfg.FullAttnIntv-1)

		var gt gpuTensor
		if gt, err = uploadTensor(p + "hc_attn_norm.weight"); err != nil {
			return err
		}
		gl.hcAttnNorm = gt.bda
		if gl.hcAttnDown, err = uploadTensor(p + "hc_attn_down.weight"); err != nil {
			return err
		}
		if gl.hcAttnUp, err = uploadTensor(p + "hc_attn_up.weight"); err != nil {
			return err
		}
		if gl.hcAttnInject, err = uploadTensor(p + "hc_attn_inject.weight"); err != nil {
			return err
		}
		if gt, err = uploadTensor(p + "hc_ffn_norm.weight"); err != nil {
			return err
		}
		gl.hcFFNNorm = gt.bda
		if gl.hcFFNDown, err = uploadTensor(p + "hc_ffn_down.weight"); err != nil {
			return err
		}
		if gl.hcFFNUp, err = uploadTensor(p + "hc_ffn_up.weight"); err != nil {
			return err
		}
		if gl.hcFFNInject, err = uploadTensor(p + "hc_ffn_inject.weight"); err != nil {
			return err
		}

		if l == e.Cfg.PLELayer {
			gl.hasPLE = true
			if gl.pleKey, err = uploadTensor(p + "ple_key.weight"); err != nil {
				return err
			}
			if gl.pleValue, err = uploadTensor(p + "ple_value.weight"); err != nil {
				return err
			}
			if gl.pleConv1D, err = decodeHostF32(p + "ple_conv1d.weight"); err != nil {
				return err
			}
			if gl.pleNormConv, err = decodeHostF32(p + "ple_norm_conv.weight"); err != nil {
				return err
			}
			if gl.pleNormKey, err = decodeHostF32(p + "ple_norm_key.weight"); err != nil {
				return err
			}
			if gl.pleNormQuery, err = decodeHostF32(p + "ple_norm_query.weight"); err != nil {
				return err
			}
			if gl.pleConv1DGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleConv1D[0])), len(gl.pleConv1D)*4)); err != nil {
				return err
			}
			if gl.pleNormConvGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormConv[0])), len(gl.pleNormConv)*4)); err != nil {
				return err
			}
			if gl.pleNormKeyGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormKey[0])), len(gl.pleNormKey)*4)); err != nil {
				return err
			}
			if gl.pleNormQueryGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormQuery[0])), len(gl.pleNormQuery)*4)); err != nil {
				return err
			}
		}

		if gl.isQSA {
			if gl.attnQ, err = uploadTensor(p + "attn_q.weight"); err != nil {
				return err
			}
			if gl.attnK, err = uploadTensor(p + "attn_k.weight"); err != nil {
				return err
			}
			if gl.attnV, err = uploadTensor(p + "attn_v.weight"); err != nil {
				return err
			}
			if gl.attnOutput, err = uploadTensor(p + "attn_output.weight"); err != nil {
				return err
			}
			if gt, err = uploadTensor(p + "attn_q_norm.weight"); err != nil {
				return err
			}
			gl.attnQNorm = gt.bda
			if gt, err = uploadTensor(p + "attn_k_norm.weight"); err != nil {
				return err
			}
			gl.attnKNorm = gt.bda
			if gl.idxQProj, err = uploadTensor(p + "indexer.q_proj.weight"); err != nil {
				return err
			}
			if gl.idxKProj, err = uploadTensor(p + "indexer.k_proj.weight"); err != nil {
				return err
			}
			if gl.idxQNorm, err = decodeHostF32(p + "indexer.q_norm.weight"); err != nil {
				return err
			}
			if gl.idxKNorm, err = decodeHostF32(p + "indexer.k_norm.weight"); err != nil {
				return err
			}
			if gl.idxQNormGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.idxQNorm[0])), len(gl.idxQNorm)*4)); err != nil {
				return err
			}
			if gl.idxKNormGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.idxKNorm[0])), len(gl.idxKNorm)*4)); err != nil {
				return err
			}
		} else {
			if gl.attnQKV, err = uploadTensor(p + "attn_qkv.weight"); err != nil {
				return err
			}
			if gl.attnGate, err = uploadTensor(p + "attn_gate.weight"); err != nil {
				return err
			}
			if gl.ssmOut, err = uploadTensor(p + "ssm_out.weight"); err != nil {
				return err
			}
			if gl.ssmAlpha, err = uploadTensor(p + "ssm_alpha.weight"); err != nil {
				return err
			}
			if gl.ssmBeta, err = uploadTensor(p + "ssm_beta.weight"); err != nil {
				return err
			}
			if gt, err = uploadTensor(p + "ssm_conv1d.weight"); err != nil {
				return err
			}
			gl.ssmConv1D = gt.bda
			if gt, err = uploadTensor(p + "ssm_a"); err != nil {
				return err
			}
			gl.ssmA = gt.bda
			if gt, err = uploadTensor(p + "ssm_dt.bias"); err != nil {
				return err
			}
			gl.ssmDtBias = gt.bda
			if gt, err = uploadTensor(p + "ssm_norm.weight"); err != nil {
				return err
			}
			gl.ssmNorm = gt.bda
		}

		if gl.ffnGateInp, err = uploadTensor(p + "ffn_gate_inp.weight"); err != nil {
			return err
		}
		if gl.ffnGateInpShexp, err = decodeHostF32(p + "ffn_gate_inp_shexp.weight"); err != nil {
			return err
		}
		shBDA, err := allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.ffnGateInpShexp[0])), len(gl.ffnGateInpShexp)*4))
		if err != nil {
			return err
		}
		gl.ffnGateInpShexpGPU = gpuTensor{bda: shBDA, typ: gguf.TypeF32, rows: 1, cols: uint32(len(gl.ffnGateInpShexp))}
		if gl.ffnGateShexp, err = uploadTensor(p + "ffn_gate_shexp.weight"); err != nil {
			return err
		}
		if gl.ffnUpShexp, err = uploadTensor(p + "ffn_up_shexp.weight"); err != nil {
			return err
		}
		if gl.ffnDownShexp, err = uploadTensor(p + "ffn_down_shexp.weight"); err != nil {
			return err
		}
	}

	// Optional ESP / Control Vectors (supports repeatable scaled vectors, layer-range, per-layer|single:L, project|add)
	e.espDirs = make([]uint64, e.Cfg.BlockCount)
	e.espScales = make([]float32, e.Cfg.BlockCount)

	cvecs := opts.ControlVectors
	if len(cvecs) == 0 && opts.ESPPath != "" {
		cvecs = []ControlVectorSpec{{Path: opts.ESPPath, Scale: 1.0}}
	}
	if len(cvecs) > 0 {
		mode := strings.ToLower(strings.TrimSpace(opts.CVecMode))
		if mode == "" {
			mode = "project"
		}
		if mode != "project" && mode != "add" {
			return fmt.Errorf("invalid cvec-mode %q (want project or add)", opts.CVecMode)
		}
		e.espModeAdd = (mode == "add")

		dirMode := strings.ToLower(strings.TrimSpace(opts.CVecDir))
		if dirMode == "" {
			dirMode = "per-layer"
		}
		singleLayer := -1
		if strings.HasPrefix(dirMode, "single:") {
			lvl, err := strconv.Atoi(strings.TrimPrefix(dirMode, "single:"))
			if err != nil || lvl < 0 || lvl >= e.Cfg.BlockCount {
				return fmt.Errorf("invalid cvec-dir %q (layer must be 0..%d)", opts.CVecDir, e.Cfg.BlockCount-1)
			}
			singleLayer = lvl
		} else if dirMode != "per-layer" {
			return fmt.Errorf("invalid cvec-dir %q (want per-layer or single:L)", opts.CVecDir)
		}

		firstL, lastL := opts.CVecLayerFirst, opts.CVecLayerLast
		if firstL == 0 && lastL == 0 {
			firstL, lastL = 4, 44
		}
		if firstL < 0 {
			firstL = 0
		}
		if lastL >= e.Cfg.BlockCount {
			lastL = e.Cfg.BlockCount - 1
		}

		// Sum scaled vectors per layer across all configured control vector GGUFs
		sumVecs := make([][]float64, e.Cfg.BlockCount)
		negScaleOnly := true
		for _, cv := range cvecs {
			if cv.Scale >= 0 {
				negScaleOnly = false
			}
			ef, err := gguf.Open(cv.Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
			if err != nil {
				return fmt.Errorf("open control vector %s: %w", cv.Path, err)
			}
			loadLayer := func(srcLayer int) error {
				ti := ef.TensorMap[fmt.Sprintf("direction.%d", srcLayer)]
				if ti == nil {
					return nil
				}
				raw, err := ef.RawBytes(ti)
				if err != nil {
					return err
				}
				v := make([]float32, e.Cfg.D)
				if err := quant.DequantizeRow(ti.Type, raw, v); err != nil {
					return err
				}
				if sumVecs[srcLayer] == nil {
					sumVecs[srcLayer] = make([]float64, e.Cfg.D)
				}
				for i, x := range v {
					sumVecs[srcLayer][i] += cv.Scale * float64(x)
				}
				return nil
			}
			if singleLayer >= 0 {
				if err := loadLayer(singleLayer); err != nil {
					ef.Close()
					return err
				}
			} else {
				for l := firstL; l <= lastL; l++ {
					if err := loadLayer(l); err != nil {
						ef.Close()
						return err
					}
				}
			}
			ef.Close()
		}

		h := sha256.New()
		fmt.Fprintf(h, "esp:%s:%s:%d-%d:", mode, dirMode, firstL, lastL)
		for _, cv := range cvecs {
			fmt.Fprintf(h, "%s@%.6g;", cv.Path, cv.Scale)
		}
		var tmp [4]byte

		uploadVec := func(vec64 []float64) (uint64, float32, error) {
			var nsq float64
			for _, x := range vec64 {
				nsq += x * x
			}
			norm := math.Sqrt(nsq)
			if norm == 0 {
				return 0, 0, nil
			}
			v := make([]float32, e.Cfg.D)
			for i, x := range vec64 {
				v[i] = float32(x / norm)
			}
			bda, err := allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
			if err != nil {
				return 0, 0, err
			}
			sc := float32(norm)
			if !e.espModeAdd && negScaleOnly {
				sc = -sc // preserve negative project sign (amplification) when all scales < 0
			}
			return bda, sc, nil
		}

		if singleLayer >= 0 && sumVecs[singleLayer] != nil {
			bda, sc, err := uploadVec(sumVecs[singleLayer])
			if err != nil {
				return err
			}
			for l := firstL; l <= lastL; l++ {
				e.espDirs[l] = bda
				e.espScales[l] = sc
			}
		} else {
			for l := firstL; l <= lastL; l++ {
				if sumVecs[l] == nil {
					continue
				}
				bda, sc, err := uploadVec(sumVecs[l])
				if err != nil {
					return err
				}
				e.espDirs[l] = bda
				e.espScales[l] = sc
			}
		}
		for l := 0; l < e.Cfg.BlockCount; l++ {
			binary.LittleEndian.PutUint32(tmp[:], math.Float32bits(e.espScales[l]))
			h.Write(tmp[:])
		}
		e.espDigest = hex.EncodeToString(h.Sum(nil)[:8])
		e.espLoaded = true
	}

	return nil
}

// loadExperts3Tier loads experts into Tier 1 (Discrete 512 MiB BDA VRAM segments) and Tier 2 (Off-Heap mmap Complement Pool).
func (e *Engine) loadExperts3Tier(uploader *StagingUploader, opts Options) error {
	profile, err := LoadExpertProfile(opts.ProfilePath, e.Cfg.BlockCount, e.Cfg.ExpertCount)
	if err != nil {
		return err
	}

	// Query free VRAM budget to determine number of 512 MiB Tier 1 VRAM segments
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

	// Pre-resolve shard2 slices for all 48 layers' expert tensors
	type layerExpRaw struct {
		gType, dType     gguf.TensorType
		gRaw, uRaw, dRaw []byte
		gSz, uSz, dSz    uint64
	}
	lRaw := make([]layerExpRaw, e.Cfg.BlockCount)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		gTi := e.shard2.TensorMap[p+"ffn_gate_exps.weight"]
		uTi := e.shard2.TensorMap[p+"ffn_up_exps.weight"]
		dTi := e.shard2.TensorMap[p+"ffn_down_exps.weight"]
		gRaw, _ := e.shard2.RawBytes(gTi)
		uRaw, _ := e.shard2.RawBytes(uTi)
		dRaw, _ := e.shard2.RawBytes(dTi)
		lRaw[l] = layerExpRaw{
			gType: gTi.Type, dType: dTi.Type,
			gRaw: gRaw, uRaw: uRaw, dRaw: dRaw,
			gSz: gTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			uSz: uTi.SizeBytes / uint64(e.Cfg.ExpertCount),
			dSz: dTi.SizeBytes / uint64(e.Cfg.ExpertCount),
		}
	}

	// Fill Tier 1 VRAM segments in profile hotness order, batching uploads into 64 MiB host chunk for speed
	var curVRAM *VRAMSegment
	hostPack := make([]byte, 64<<20)
	packBaseOff := uint64(0)
	packLen := uint64(0)
	flushPack := func() error {
		if packLen == 0 || curVRAM == nil {
			return nil
		}
		if err := uploader.Upload(curVRAM.Buf, packBaseOff, hostPack[:packLen]); err != nil {
			return err
		}
		packLen = 0
		return nil
	}

	var curRAM *RAMSegment
	vramCount := 0
	ramCount := 0

	for _, pe := range profile {
		l := int(pe.Layer)
		eid := uint64(pe.Expert)
		flat := l*e.Cfg.ExpertCount + int(eid)
		lr := &lRaw[l]

		gOff := eid * lr.gSz
		uOff := eid * lr.uSz
		dOff := eid * lr.dSz
		gBytes := lr.gRaw[gOff : gOff+lr.gSz]
		uBytes := lr.uRaw[uOff : uOff+lr.uSz]
		dBytes := lr.dRaw[dOff : dOff+lr.dSz]

		aG := align64(lr.gSz)
		aU := align64(lr.uSz)
		aD := align64(lr.dSz)
		blobSz := aG + aU + aD

		placedVRAM := false
		if maxSegs > 0 {
			if curVRAM == nil || curVRAM.Used+blobSz > SegmentBytes {
				if err := flushPack(); err != nil {
					return err
				}
				if len(e.vramSegs) < maxSegs {
					b, err := e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
					if err != nil {
						b, err = e.vkCtx.CreateBuffer(SegmentBytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
					}
					if err == nil {
						curVRAM = &VRAMSegment{Buf: b}
						e.vramSegs = append(e.vramSegs, curVRAM)
						packBaseOff = 0
						packLen = 0
					}
				}
			}
			if curVRAM != nil && curVRAM.Used+blobSz <= SegmentBytes {
				if packLen+blobSz > uint64(len(hostPack)) {
					if err := flushPack(); err != nil {
						return err
					}
					packBaseOff = curVRAM.Used
				}
				segOff := curVRAM.Used
				copy(hostPack[packLen:packLen+lr.gSz], gBytes)
				copy(hostPack[packLen+aG:packLen+aG+lr.uSz], uBytes)
				copy(hostPack[packLen+aG+aU:packLen+aG+aU+lr.dSz], dBytes)
				packLen += blobSz
				curVRAM.Used += blobSz

				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierVRAM,
					SegIdx:   len(e.vramSegs) - 1,
					Offset:   segOff,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					BDAGate:  curVRAM.Buf.BDA + segOff,
					BDAUp:    curVRAM.Buf.BDA + segOff + aG,
					BDADown:  curVRAM.Buf.BDA + segOff + aG + aU,
				}
				vramCount++
				placedVRAM = true
			}
		}

		if !placedVRAM {
			if opts.CopyRAMExperts {
				if curRAM == nil || curRAM.Used+blobSz > SegmentBytes {
					seg, err := AllocRAMSegment(12)
					if err != nil {
						return err
					}
					e.ramSegs = append(e.ramSegs, seg)
					curRAM = seg
				}
				segOff := curRAM.Used
				copy(curRAM.Mem[segOff:segOff+lr.gSz], gBytes)
				copy(curRAM.Mem[segOff+aG:segOff+aG+lr.uSz], uBytes)
				copy(curRAM.Mem[segOff+aG+aU:segOff+aG+aU+lr.dSz], dBytes)
				curRAM.Used += blobSz
				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierRAM,
					SegIdx:   len(e.ramSegs) - 1,
					Offset:   segOff,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					PtrGate:  unsafe.Pointer(&curRAM.Mem[segOff]),
					PtrUp:    unsafe.Pointer(&curRAM.Mem[segOff+aG]),
					PtrDown:  unsafe.Pointer(&curRAM.Mem[segOff+aG+aU]),
				}
			} else {
				// Zero-copy Shard 2 mmap fallback (disjoint from VRAM, zero Go heap)
				e.expertLocs[flat] = ExpertLoc{
					Tier:     TierRAM,
					SegIdx:   -1,
					GateType: lr.gType,
					DownType: lr.dType,
					GateSize: lr.gSz,
					UpSize:   lr.uSz,
					DownSize: lr.dSz,
					PtrGate:  unsafe.Pointer(&gBytes[0]),
					PtrUp:    unsafe.Pointer(&uBytes[0]),
					PtrDown:  unsafe.Pointer(&dBytes[0]),
				}
			}
			ramCount++
		}
	}
	if err := flushPack(); err != nil {
		return err
	}

	e.Metrics.setTierCounts(vramCount, ramCount, len(e.vramSegs), len(e.ramSegs))
	return nil
}

// NewSession allocates VRAM GDN recurrent state (108 MiB) & QSA INT8 KV resident cache (~390 MiB).
func (e *Engine) NewSession() (*SessionState, error) {
	st := &SessionState{
		LastR:             make([]float32, MaxBatchT*e.Cfg.HCD),
		pendingIdxKLen:    make([]int, e.Cfg.BlockCount),
		pendingIdxPoolLen: make([]int, e.Cfg.BlockCount),
		gdnStateBufs:      make([]*vk.Buffer, e.Cfg.BlockCount),
		gdnHistBufs:       make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaKCache:         make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaVCache:         make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaKScale:         make([]*vk.Buffer, e.Cfg.BlockCount),
		qsaVScale:         make([]*vk.Buffer, e.Cfg.BlockCount),
		kvLayers:          make([]*kvLayerStore, e.Cfg.BlockCount),
		sealLayers:        make([]*sealLayerState, e.Cfg.BlockCount),
		idxKRaw:           make([]idxRawTail, e.Cfg.BlockCount),
		idxPooled:         make([][]float32, e.Cfg.BlockCount),
		idxPooledMmap:     make([][]byte, e.Cfg.BlockCount),
		idxPooledS8:       make([][]int8, e.Cfg.BlockCount),
		idxPooledSc:       make([][]float32, e.Cfg.BlockCount),
		idxDead:           make([][]float32, e.Cfg.BlockCount),
		idxPoolS8Buf:      make([]*vk.Buffer, e.Cfg.BlockCount),
		hIdxPoolS8U32:     make([][]uint32, e.Cfg.BlockCount),
		hIdxPoolS8F32:     make([][]float32, e.Cfg.BlockCount),
		idxPoolS8Cap:      make([]int, e.Cfg.BlockCount),
		idxPoolS8Synced:   make([]int, e.Cfg.BlockCount),
		idxPoolS8VRAM:     make([]bool, e.Cfg.BlockCount),
		residentCells:     e.kvResCells,
		residentPages:     e.kvResCells / 4,
	}
	for i := 0; i < MaxBatchT; i++ {
		st.pendingPLENormed[i] = make([]float32, e.Cfg.HCD)
	}
	for i := 0; i < 9; i++ {
		st.pleConvHist[i] = make([]float32, e.Cfg.HCD)
	}

	// Allocate GDN & KV caches in pure DEVICE_LOCAL GDDR6 VRAM (640 GB/s!) instead of ReBAR!
	allocDevOnly := func(sz uint64) (*vk.Buffer, error) {
		b, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		return b, nil
	}

	gdnStateSz := uint64(e.Cfg.SSMTimeRank * e.Cfg.SSMStateSize * e.Cfg.SSMStateSize * 4)
	gdnHistSz := uint64(3 * e.Cfg.HCD * 4)
	lay := e.kvQuant.pageLayout()
	resPages := uint64(st.residentPages)
	maxPages := (e.maxCtx + 3) / 4
	if maxPages < st.residentPages {
		maxPages = st.residentPages
	}
	kvKSz := resPages * lay.kBytes
	kvVSz := resPages * lay.vBytes
	kvKScSz := resPages * lay.kScBytes
	kvVScSz := resPages * lay.vScBytes

	var errPLE error
	if st.pleConvHistBuf, errPLE = allocDevOnly(uint64(9 * e.Cfg.HCD * 4)); errPLE != nil {
		e.DestroySession(st)
		return nil, errPLE
	}
	if st.plePendingBuf, errPLE = allocDevOnly(uint64(MaxBatchT * e.Cfg.HCD * 4)); errPLE != nil {
		e.DestroySession(st)
		return nil, errPLE
	}

	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			var err error
			if st.qsaKCache[l], err = allocDevOnly(kvKSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaVCache[l], err = allocDevOnly(kvVSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaKScale[l], err = allocDevOnly(kvKScSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.qsaVScale[l], err = allocDevOnly(kvVScSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.kvLayers[l], err = newKVLayerStore(e.vkCtx, maxPages, st.residentPages, e.kvQuant); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if e.kvQuant.IsSealKV() {
				if st.sealLayers[l], err = newSealLayerState(e.vkCtx); err != nil {
					e.DestroySession(st)
					return nil, err
				}
			}
			st.idxDead[l] = make([]float32, e.Cfg.IdxKeyDim)
			// Reserve demand-paged anonymous virtual memory for idxPooled[l] (up to maxPages blocks):
			// 0 physical RAM until touched, 0 bytes on Go heap (eliminates 1.5-2.9 GiB 2x append copies & GC pauses at 512K-1M!).
			capF32 := maxPages * e.Cfg.IdxKeyDim
			if capF32 > 0 {
				capBytes := ((capF32 * 4) + 4095) &^ 4095
				if raw, errM := syscall.Mmap(-1, 0, capBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS); errM == nil && len(raw) >= capF32*4 {
					st.idxPooledMmap[l] = raw
					st.idxPooled[l] = unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), capF32)[:0]
				}
			}
		} else {
			var err error
			if st.gdnStateBufs[l], err = allocDevOnly(gdnStateSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
			if st.gdnHistBufs[l], err = allocDevOnly(gdnHistSz); err != nil {
				e.DestroySession(st)
				return nil, err
			}
		}
	}
	e.ResetSession(st, false)
	return st, nil
}

func (e *Engine) DestroySession(st *SessionState) {
	if st == nil || e.vkCtx == nil {
		return
	}
	_ = e.waitKVPrefetch()
	e.closeSessionIdxPoolS8(st)
	clearSessionCheckpoints(st)
	e.kvPfStageLayer = -1
	e.kvPfStageReadyP = 0
	if e.kvPfStageCapP > 65536 {
		// Reclaim oversized (>256K, up to 1 GiB) Prefill staging VRAM immediately after long 1M sessions!
		e.freeKVPrefillStage()
	}
	e.vkCtx.DestroyBuffer(st.pleConvHistBuf)
	e.vkCtx.DestroyBuffer(st.plePendingBuf)
	for l := 0; l < len(st.gdnStateBufs); l++ {
		e.vkCtx.DestroyBuffer(st.gdnStateBufs[l])
		e.vkCtx.DestroyBuffer(st.gdnHistBufs[l])
		e.vkCtx.DestroyBuffer(st.qsaKCache[l])
		e.vkCtx.DestroyBuffer(st.qsaVCache[l])
		e.vkCtx.DestroyBuffer(st.qsaKScale[l])
		e.vkCtx.DestroyBuffer(st.qsaVScale[l])
		if l < len(st.kvLayers) && st.kvLayers[l] != nil {
			st.kvLayers[l].Close(e.vkCtx)
			st.kvLayers[l] = nil
		}
		if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			st.sealLayers[l].Close(e.vkCtx)
			st.sealLayers[l] = nil
		}
		if l < len(st.idxPooledMmap) && st.idxPooledMmap[l] != nil {
			_ = syscall.Munmap(st.idxPooledMmap[l])
			st.idxPooledMmap[l] = nil
			st.idxPooled[l] = nil
		}
	}
}

// waitPendingCommit waits for any asynchronous CommitBatch GPU work to complete before touching recurrent state.
func (e *Engine) waitPendingCommit() error {
	if e.pendingCommitSig == 0 {
		return nil
	}
	sig := e.pendingCommitSig
	e.pendingCommitSig = 0
	return e.vkCtx.WaitTimeline(e.semGPU, sig, math.MaxUint64)
}

// ResetSession zeroes all recurrent/conv/indexer state on GPU in ~0.18ms (reusing allocated pure DEVICE_LOCAL VRAM!).
func (e *Engine) ResetSession(st *SessionState, espOn bool) {
	_ = e.waitPendingCommit()
	_ = e.waitKVPrefetch()
	e.resetSessionIdxPoolS8(st)
	clearSessionCheckpoints(st)
	e.kvPfStageLayer = -1
	e.kvPfStageReadyP = 0
	if e.kvPfStageCapP > 65536 {
		// Reclaim oversized (>256K, up to 1 GiB) Prefill staging VRAM immediately after long 1M sessions!
		e.freeKVPrefillStage()
	}
	if e.mtp != nil {
		e.mtp.Reset()
	}
	if st.suffix != nil {
		st.suffix.Reset()
	}
	st.Pos = 0
	st.kvPromoteStep = 0
	st.Tokens = st.Tokens[:0]
	st.ESPOn = espOn
	st.ImageDigest = ""
	st.MRoPEDelta = 0
	st.activeImgEmbeds = nil
	st.activePos3D = nil
	if espOn {
		st.ESPKey = e.espDigest
	} else {
		st.ESPKey = ""
	}
	for i := 0; i < 9; i++ {
		clear(st.pleConvHist[i])
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			st.idxKRaw[l].Reset()
			if l < len(st.idxPooledMmap) && len(st.idxPooledMmap[l]) > 0 {
				if len(st.idxPooled[l]) > 0 {
					_ = syscall.Madvise(st.idxPooledMmap[l], syscall.MADV_DONTNEED)
				}
				st.idxPooled[l] = unsafe.Slice((*float32)(unsafe.Pointer(&st.idxPooledMmap[l][0])), len(st.idxPooledMmap[l])/4)[:0]
			} else {
				st.idxPooled[l] = st.idxPooled[l][:0]
			}
			st.idxPooledS8[l] = st.idxPooledS8[l][:0]
			st.idxPooledSc[l] = st.idxPooledSc[l][:0]
			if st.kvLayers[l] != nil {
				st.kvLayers[l].Reset(e.vkCtx)
			}
			if l < len(st.sealLayers) && st.sealLayers[l] != nil {
				st.sealLayers[l].Reset(e.vkCtx)
			}
		}
	}
	if e.vkCtx == nil || e.pipeZeroBuf == nil || e.cbA == nil {
		return
	}
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return
	}
	if b := st.pleConvHistBuf; b != nil {
		cnt := uint32(b.Size / 4)
		pc := spirv.ElemPushConst{AAddr: b.BDA, Count: cnt}
		e.vkCtx.CmdBindDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (cnt+255)/256, 1, 1)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			if b := st.gdnStateBufs[l]; b != nil {
				cnt := uint32(b.Size / 4)
				pc := spirv.ElemPushConst{AAddr: b.BDA, Count: cnt}
				e.vkCtx.CmdBindDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (cnt+255)/256, 1, 1)
			}
			if b := st.gdnHistBufs[l]; b != nil {
				cnt := uint32(b.Size / 4)
				pc := spirv.ElemPushConst{AAddr: b.BDA, Count: cnt}
				e.vkCtx.CmdBindDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (cnt+255)/256, 1, 1)
			}
		}
	}
	_ = e.vkCtx.EndCmd(e.cbA)
	_ = e.vkCtx.SubmitAndWait(0, e.cbA)
}

func (e *Engine) lutFor(t gguf.TensorType) (uint64, uint64) {
	switch t {
	case gguf.TypeIQ2_XXS:
		return e.lutXXSBDA, e.lutSignsBDA
	case gguf.TypeIQ2_S:
		return e.lutSBDA, 0
	case gguf.TypeIQ4_NL:
		return e.lutIQ4BDA, 0
	default:
		return 0, 0
	}
}

func (e *Engine) lutForUniqGateUp(t gguf.TensorType) (uint64, uint64) {
	switch t {
	case gguf.TypeIQ2_XXS:
		return e.lutXXSF16BDA, e.lutXXSSignF16BDA
	case gguf.TypeIQ2_S:
		return e.lutSF16BDA, e.lutSignMaskF16BDA
	default:
		return 0, 0
	}
}

func (e *Engine) cmdMatVec(cb *vk.CommandBuffer, gt gpuTensor, xBDA, yBDA uint64, scale float32, accum uint32) {
	l1, l2 := e.lutFor(gt.typ)
	pc := spirv.MatVecPushConst{
		WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: gt.rows, Cols: gt.cols,
		Scale: scale, Accum: accum,
	}
	e.vkCtx.CmdBindDispatch(cb, e.matVecPipes[gt.typ], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (gt.rows+3)/4, 1, 1)
}

func (e *Engine) cmdMatVecRaw(cb *vk.CommandBuffer, typ gguf.TensorType, wBDA uint64, rows, cols uint32, xBDA, yBDA uint64, scale float32, accum uint32) {
	l1, l2 := e.lutFor(typ)
	pc := spirv.MatVecPushConst{
		WAddr: wBDA, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: rows, Cols: cols,
		Scale: scale, Accum: accum,
	}
	e.vkCtx.CmdBindDispatch(cb, e.matVecPipes[typ], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (rows+3)/4, 1, 1)
}

func (e *Engine) pleHashKeys(tokens []int32, pos int) (k2, k3 uint64) {
	eos := e.Cfg.PLEEOSTokenID
	t0 := tokens[pos]
	prev1, prev2 := int32(-1), int32(-1)
	if pos >= 1 {
		prev1 = tokens[pos-1]
	}
	if pos >= 2 {
		prev2 = tokens[pos-2]
	}
	ctx0 := uint64(int64(t0))
	var ctx1, ctx2 uint64
	if prev1 < 0 || prev1 == eos {
		ctx1, ctx2 = uint64(int64(eos)), uint64(int64(eos))
	} else {
		ctx1 = uint64(int64(prev1))
		if prev2 < 0 || prev2 == eos {
			ctx2 = uint64(int64(eos))
		} else {
			ctx2 = uint64(int64(prev2))
		}
	}
	m0, m1, m2 := e.Cfg.PLEMultipliers[0], e.Cfg.PLEMultipliers[1], e.Cfg.PLEMultipliers[2]
	mixed2 := (ctx0 * m0) ^ (ctx1 * m1)
	mixed3 := mixed2 ^ (ctx2 * m2)
	return mixed2, mixed3
}

func (e *Engine) pleHashRows(tokens []int32, pos int) [16]uint64 {
	mixed2, mixed3 := e.pleHashKeys(tokens, pos)
	var rows [16]uint64
	for h := 0; h < 8; h++ {
		rows[h] = e.Cfg.PLEHeadOffsets[h] + (mixed2 % e.Cfg.PLEHeadSizes[h])
	}
	for h := 8; h < 16; h++ {
		rows[h] = e.Cfg.PLEHeadOffsets[h] + (mixed3 % e.Cfg.PLEHeadSizes[h])
	}
	return rows
}

func rmsNormCPU(dst, src, w []float32, eps float64) {
	var sq float64
	for _, v := range src {
		fv := float64(v)
		sq += fv * fv
	}
	rs := float32(1.0 / math.Sqrt(sq/float64(len(src))+eps))
	for i, v := range src {
		dst[i] = v * w[i] * rs
	}
}

func applyPartialRoPECPU(vec []float32, pos, ropeDim int, freqBase float64) {
	half := ropeDim / 2
	p := float64(pos)
	for i := 0; i < half; i++ {
		theta := p * math.Pow(freqBase, -2.0*float64(i)/float64(ropeDim))
		c, s := float32(math.Cos(theta)), float32(math.Sin(theta))
		x0, x1 := vec[i], vec[i+half]
		vec[i] = x0*c - x1*s
		vec[i+half] = x0*s + x1*c
	}
}

// TokenImagePad is the Qwen3.8-Flash-Next <|image_pad|> token ID (qwen4exp.ple.image_token_id).
const TokenImagePad int32 = 248056

// ImageSpan represents one Vision-encoded image to inject at <|image_pad|> positions in PromptTokens.
type ImageSpan struct {
	TokenOffset int         // index in PromptTokens of the first <|image_pad|> token for this image
	GridW       int         // merged visual grid width  (w / 32)
	GridH       int         // merged visual grid height (h / 32)
	Embeds      [][]float32 // [GridH * GridW][2560] visual token embeddings
}

// BuildMRoPEPositions computes 3D Interleaved M-RoPE coordinates [promptLen*3]uint32 (posT, posH, posW)
// and the post-prompt MRoPEDelta (nextRoPEPos - promptLen) for Decode continuation.
// Pure text (len(spans) == 0) returns (nil, 0) for zero-overhead 1D RoPE fast path.
func BuildMRoPEPositions(promptLen int, spans []ImageSpan) ([]uint32, int32) {
	if len(spans) == 0 {
		return nil, 0
	}
	pos3D := make([]uint32, promptLen*3)
	cur := uint32(0)
	spanIdx := 0
	for i := 0; i < promptLen; {
		if spanIdx < len(spans) && i == spans[spanIdx].TokenOffset {
			sp := spans[spanIdx]
			for my := 0; my < sp.GridH; my++ {
				for mx := 0; mx < sp.GridW; mx++ {
					if i < promptLen {
						pos3D[i*3+0] = cur
						pos3D[i*3+1] = cur + uint32(my)
						pos3D[i*3+2] = cur + uint32(mx)
						i++
					}
				}
			}
			adv := sp.GridH
			if sp.GridW > adv {
				adv = sp.GridW
			}
			if adv < 1 {
				adv = 1
			}
			cur += uint32(adv)
			spanIdx++
			continue
		}
		pos3D[i*3+0] = cur
		pos3D[i*3+1] = cur
		pos3D[i*3+2] = cur
		cur++
		i++
	}
	return pos3D, int32(int64(cur) - int64(promptLen))
}

func computeImageDigest(spans []ImageSpan) string {
	if len(spans) == 0 {
		return ""
	}
	h := sha256.New()
	var buf [8]byte
	for _, sp := range spans {
		binary.LittleEndian.PutUint32(buf[0:4], uint32(sp.TokenOffset))
		binary.LittleEndian.PutUint32(buf[4:8], uint32(sp.GridW<<16|sp.GridH))
		h.Write(buf[:])
		for _, vec := range sp.Embeds {
			for k := 0; k < len(vec); k += 64 {
				binary.LittleEndian.PutUint32(buf[0:4], math.Float32bits(vec[k]))
				h.Write(buf[0:4])
			}
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:8])
}

// GenerateRequest describes a generation call to the engine.
type GenerateRequest struct {
	Ctx          context.Context // optional cancellation context (aborts prefill/decode immediately on cancel)
	PromptTokens []int32
	ImageSpans   []ImageSpan // optional multimodal vision embeddings for <|image_pad|> tokens
	MaxTokens    int
	Sampling     SamplingParams
	ESPOn        bool
	StopTokens   []int32
	StopStrings  []string                          // optional stop sequences (UTF-8-safe rolling holdback; stops immediately & omits stop string)
	OnToken      func(tok int32, text string) bool // return false to stop early
}

// GenerateResult returns generated tokens and timing stats.
type GenerateResult struct {
	Tokens         []int32
	Text           string // UTF-8-clean emitted text (truncated before StoppedString when matched)
	StoppedString  string // non-empty when generation stopped due to matching a StopStrings entry
	StopToken      int32  // stop token ID (e.g. TokenEOS=248046 or TokenBOS=248044) when stopped by isStop
	StopSource     string // diagnostic source of termination (e.g. spec_gpu+mtp, t1_gpu, first_token, stop_string, max_tokens)
	PromptTokens   int
	CachedPrefix   int
	PrefillMS      float64
	PrefillTokPerS float64
	DecodeMS       float64
	DecodeTokPerS  float64
	FinishReason   string
}

// tokenStreamEmitter guarantees valid UTF-8 chunks and exact stop-string holdback/truncation across BPE token boundaries.
type tokenStreamEmitter struct {
	stops      []string
	maxStopLen int
	pending    []byte
	emitted    strings.Builder
	onToken    func(tok int32, text string) bool
	stoppedStr string
	aborted    bool
}

func newTokenStreamEmitter(stops []string, onToken func(int32, string) bool) *tokenStreamEmitter {
	var clean []string
	maxL := 0
	for _, s := range stops {
		if s == "" {
			continue
		}
		clean = append(clean, s)
		if len(s) > maxL {
			maxL = len(s)
		}
	}
	return &tokenStreamEmitter{stops: clean, maxStopLen: maxL, onToken: onToken}
}

// safeUTF8PrefixLen returns the largest prefix length <= lim that does not split a multi-byte UTF-8 rune.
func safeUTF8PrefixLen(b []byte, lim int) int {
	if lim <= 0 {
		return 0
	}
	if lim > len(b) {
		lim = len(b)
	}
	start := lim - 1
	for start >= 0 && start >= lim-3 && !utf8.RuneStart(b[start]) {
		start--
	}
	if start >= 0 && utf8.RuneStart(b[start]) {
		r, sz := utf8.DecodeRune(b[start:lim])
		if r == utf8.RuneError && sz == 1 && !utf8.FullRune(b[start:lim]) {
			return start
		}
	}
	return lim
}

// Push appends raw bytes for tok. Returns true to continue, false if a stop string matched or OnToken returned false.
func (em *tokenStreamEmitter) Push(tok int32, raw []byte) bool {
	em.pending = append(em.pending, raw...)
	if len(em.stops) > 0 {
		bestIdx := -1
		bestStop := ""
		pStr := string(em.pending)
		for _, s := range em.stops {
			if idx := strings.Index(pStr, s); idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
				bestIdx = idx
				bestStop = s
			}
		}
		if bestIdx >= 0 {
			em.stoppedStr = bestStop
			if bestIdx > 0 {
				chunk := string(em.pending[:bestIdx])
				em.emitted.WriteString(chunk)
				if em.onToken != nil {
					em.onToken(tok, chunk)
				}
			}
			em.pending = em.pending[:0]
			return false
		}
	}
	holdBack := 0
	if em.maxStopLen > 1 {
		holdBack = em.maxStopLen - 1
	}
	if len(em.pending) > holdBack {
		emitLen := safeUTF8PrefixLen(em.pending, len(em.pending)-holdBack)
		if emitLen > 0 {
			chunk := string(em.pending[:emitLen])
			em.emitted.WriteString(chunk)
			copy(em.pending, em.pending[emitLen:])
			em.pending = em.pending[:len(em.pending)-emitLen]
			if em.onToken != nil && !em.onToken(tok, chunk) {
				em.aborted = true
				return false
			}
		}
	}
	return true
}

// Flush emits any remaining held-back bytes at EOS / max_tokens (no-op if already stopped by a stop string).
func (em *tokenStreamEmitter) Flush() {
	if em.stoppedStr != "" || em.aborted || len(em.pending) == 0 {
		em.pending = em.pending[:0]
		return
	}
	chunk := string(em.pending)
	em.pending = em.pending[:0]
	em.emitted.WriteString(chunk)
	if em.onToken != nil {
		em.onToken(-1, chunk)
	}
}

// Generate runs prefill (with automatic prefix cache reuse when ESPOn & prefix match!) and decode.
func (e *Engine) Generate(req GenerateRequest) (*GenerateResult, error) {
	if req.Ctx != nil {
		if err := req.Ctx.Err(); err != nil {
			return nil, err
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if req.Ctx != nil {
		if err := req.Ctx.Err(); err != nil {
			return nil, err
		}
	}
	e.Metrics.ActiveRequests.Add(1)
	defer e.Metrics.ActiveRequests.Add(-1)
	e.Metrics.TotalRequests.Add(1)
	if e.cpuPool != nil {
		e.cpuPool.SetActive(true)
		defer e.cpuPool.SetActive(false)
	}
	if e.pinHostCore0 {
		restoreCore0 := cpuexec.PinCurrentThreadToCore(0)
		defer restoreCore0()
	}

	if len(req.PromptTokens) == 0 {
		return nil, fmt.Errorf("empty prompt tokens")
	}
	if e.maxCtx > 0 && len(req.PromptTokens) > e.maxCtx {
		return nil, &ContextLengthError{PromptTokens: len(req.PromptTokens), MaxContext: e.maxCtx}
	}
	st := e.activeSession
	st.activeCtx = req.Ctx
	defer func() { st.activeCtx = nil }()

	// Prefix cache & 16K off-heap checkpoint rollback (strictly enforces ESPOn + control-vector digest isolation per §3.6(D)!)
	reqESPKey := ""
	if req.ESPOn {
		reqESPKey = e.espDigest
	}
	reqImgDigest := computeImageDigest(req.ImageSpans)
	common := 0
	if st.ESPOn == req.ESPOn && st.ESPKey == reqESPKey && st.ImageDigest == reqImgDigest && len(st.Tokens) > 0 {
		lim := len(st.Tokens)
		if len(req.PromptTokens) < lim {
			lim = len(req.PromptTokens)
		}
		for common < lim && st.Tokens[common] == req.PromptTokens[common] {
			common++
		}
		// Need at least 1 token to run to obtain logits for next token
		maxReuse := common
		if maxReuse >= len(req.PromptTokens) {
			maxReuse = len(req.PromptTokens) - 1
		}
		if maxReuse == len(st.Tokens) && maxReuse > 0 {
			// Exact tail append: 0 ms reuse!
			common = maxReuse
		} else if maxReuse > 0 {
			// Diverged or truncated prompt: restore deepest matching off-heap checkpoint <= maxReuse!
			if cp := findBestCheckpoint(st, req.PromptTokens, maxReuse, req.ESPOn, reqESPKey); cp != nil {
				if err := e.RestoreCheckpoint(st, cp); err != nil {
					common = 0
				} else {
					common = cp.Pos
				}
			} else {
				common = 0
			}
		} else {
			common = 0
		}
	}
	if common == 0 {
		e.ResetSession(st, req.ESPOn)
		if e.mtp != nil {
			e.mtp.Reset()
		}
	}
	if len(req.ImageSpans) > 0 {
		st.ImageDigest = reqImgDigest
		imgMap := make(map[int][]float32)
		for _, sp := range req.ImageSpans {
			for k, vec := range sp.Embeds {
				if len(vec) == e.Cfg.D {
					imgMap[sp.TokenOffset+k] = vec
				}
			}
		}
		pos3D, mropeDelta := BuildMRoPEPositions(len(req.PromptTokens), req.ImageSpans)
		st.activeImgEmbeds = imgMap
		st.activePos3D = pos3D
		st.MRoPEDelta = mropeDelta
		defer func() {
			st.activeImgEmbeds = nil
			st.activePos3D = nil
		}()
	}

	tPrefill := time.Now()
	var logits []float32
	toPrefill := req.PromptTokens[common:]
	lastR := make([]float32, e.Cfg.HCD)
	if len(toPrefill) >= prefill.MinPrefillTokens {
		// Phase 5 Chunked CoopMatrix Prefill + Phase 19 Prefill Tail Coalescing (Spec §5.3 #5):
		// Do NOT call ensurePrefillReady(len(toPrefill)) here before PrefillChunk(); doing so
		// serializes VRAM auto-spill ahead of Chunk 0 PLE O_DIRECT prefetch and bypasses
		// planPrefillSpans workspace sizing! Predict maxChunk purely from live config/ws instead.
		hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
		predMax := 16384
		if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() > predMax {
			predMax = e.pf.ws.MaxTokens()
		}
		if st.residentCells >= 512 && predMax > st.residentCells-4 {
			predMax = ((st.residentCells - 4) / 4) * 4
			if predMax < 256 {
				predMax = 256
			}
		}
		tailRem := 0
		if predMax >= 256 && len(toPrefill) > predMax {
			// Only coalesce a tiny 1..MaxBatchT remainder when it would otherwise force an extra
			// full-model PCIe expert streaming pass (account for adaptive head-start chunk 0 when PLE is active).
			remLen := len(toPrefill)
			if hasPLE && e.pleType == gguf.TypeBF16 && len(toPrefill) > predMax && predMax >= 4096 {
				if e.shouldAllowPLEHeadStart(req.PromptTokens, common, len(toPrefill), predMax) {
					if ps := planPrefillSpans(len(toPrefill), predMax, true); len(ps) >= 2 {
						remLen = len(toPrefill) - (ps[0].End - ps[0].Start)
					}
				}
			}
			if remLen > predMax {
				if r := remLen % predMax; r >= 1 && r <= MaxBatchT {
					tailRem = r
				}
			}
		}
		if tailRem > 0 {
			mainPart := toPrefill[:len(toPrefill)-tailRem]
			tailPart := toPrefill[len(toPrefill)-tailRem:]
			if _, err := e.PrefillChunk(st, mainPart, false, req.ESPOn); err != nil {
				return nil, fmt.Errorf("PrefillChunk(%d tokens): %w", len(mainPart), err)
			}
			var prevLastR []float32
			if e.mtp != nil && !e.disableSpeculative && len(st.LastR) >= e.Cfg.HCD {
				prevLastR = make([]float32, e.Cfg.HCD)
				copy(prevLastR, st.LastR[:e.Cfg.HCD])
			}
			tailBasePos := common + len(mainPart)
			tailLogits, err := e.ForwardBatch(st, tailPart, true, req.ESPOn, true)
			if err != nil {
				return nil, fmt.Errorf("prefill tail coalesce (%d tokens): %w", len(tailPart), err)
			}
			if e.mtp != nil && !e.disableSpeculative {
				if len(prevLastR) == e.Cfg.HCD && tailBasePos > 0 {
					_ = e.mtp.PopulateKV(tailPart[0], prevLastR, tailBasePos-1)
				}
				if len(tailPart) > 1 {
					_ = e.mtp.PopulateKVBatch(tailPart[1:], st.LastR[:(len(tailPart)-1)*e.Cfg.HCD], tailBasePos)
				}
			}
			lastIdx := len(tailPart) - 1
			logits = tailLogits[lastIdx*e.Cfg.VocabSize : (lastIdx+1)*e.Cfg.VocabSize]
			copy(lastR, st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
			e.Metrics.PrefillTailCoalesced.Add(1)
		} else {
			var err error
			logits, err = e.PrefillChunk(st, toPrefill, true, req.ESPOn)
			if err != nil {
				return nil, fmt.Errorf("PrefillChunk(%d tokens): %w", len(toPrefill), err)
			}
			copy(lastR, st.LastR[:e.Cfg.HCD])
		}
	} else {
		prevChunkR := make([]float32, e.Cfg.HCD)
		hasPrevChunkR := false
		for off := 0; off < len(toPrefill); {
			if req.Ctx != nil {
				if err := req.Ctx.Err(); err != nil {
					return nil, err
				}
			}
			end := off + MaxBatchT
			if end > len(toPrefill) {
				end = len(toPrefill)
			}
			chunk := toPrefill[off:end]
			isLastChunk := (end == len(toPrefill))
			chunkLogits, err := e.ForwardBatch(st, chunk, isLastChunk, req.ESPOn, true)
			if err != nil {
				return nil, fmt.Errorf("prefill chunk [%d:%d]: %w", common+off, common+end, err)
			}
			// Populate MTP KV cache for (prompt[p+1], R_48[p]) at MTP position p in ONE batched GPU submit!
			if e.mtp != nil && !e.disableSpeculative {
				if hasPrevChunkR {
					_ = e.mtp.PopulateKV(chunk[0], prevChunkR, common+off-1)
				}
				if len(chunk) > 1 {
					_ = e.mtp.PopulateKVBatch(chunk[1:], st.LastR[:(len(chunk)-1)*e.Cfg.HCD], common+off)
				}
				lastIdx := len(chunk) - 1
				copy(prevChunkR, st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
				hasPrevChunkR = true
			}
			if isLastChunk {
				lastIdx := len(chunk) - 1
				logits = chunkLogits[lastIdx*e.Cfg.VocabSize : (lastIdx+1)*e.Cfg.VocabSize]
				copy(lastR, st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
			}
			off = end
		}
	}
	prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0
	st.activeImgEmbeds = nil
	st.activePos3D = nil
	// Save an off-heap prompt-end checkpoint when prompt is sizable so multi-turn branching/edits reuse the prefix!
	if e.checkpointIntv > 0 && st.Pos >= 128 {
		_ = e.SaveCheckpoint(st)
	}
	e.Metrics.TotalPromptTokens.Add(int64(len(toPrefill)))
	prefillTokPerS := 0.0
	if prefillMS > 0 {
		prefillTokPerS = float64(len(toPrefill)) / (prefillMS / 1000.0)
	}
	e.Metrics.SetLastPrefill(prefillMS, prefillTokPerS)

	// Track whether we start inside <think>
	inThinking := false
	for _, tid := range req.PromptTokens {
		inThinking = UpdateThinkingState(inThinking, tid)
	}

	isStop := func(t int32) bool {
		if t == tokenizer.TokenEOS || t == tokenizer.TokenBOS {
			return true
		}
		for _, s := range req.StopTokens {
			if t == s {
				return true
			}
		}
		return false
	}

	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	// Issue #35: If Prefill temporarily borrowed Tier-1 VRAM expert segments into TierSpill RAM,
	// release transient Prefill buffers and restore borrowed hot experts before entering Decode!
	e.reclaimAutoSpilledPrefillVRAM(st.Pos)

	tDecode := time.Now()
	var gen []int32
	savedThinkEndCP := false
	finishReason := "length"
	var stopToken int32
	stopSource := ""
	emitter := newTokenStreamEmitter(req.StopStrings, req.OnToken)
	hasPenalties := req.Sampling.HasPenalties()
	var genCounts map[int32]int
	var penIdx map[int32]int
	penCount := 0
	if hasPenalties {
		genCounts = make(map[int32]int, 64)
		penIdx = make(map[int32]int, 64)
	}
	addGenCount := func(tok int32) {
		if !hasPenalties {
			return
		}
		genCounts[tok]++
		if e.hPenaltyEntries == nil {
			return
		}
		if idx, ok := penIdx[tok]; ok {
			e.hPenaltyEntries[idx*2+1] = uint32(genCounts[tok])
		} else if penCount < spirv.GPUSampleMaxPenalties {
			penIdx[tok] = penCount
			e.hPenaltyEntries[penCount*2] = uint32(tok)
			e.hPenaltyEntries[penCount*2+1] = uint32(genCounts[tok])
			penCount++
		}
	}

	// Sample first token from prefill logits
	firstTok := SampleWithPenalties(logits, genCounts, req.Sampling, inThinking, uint64(st.Pos))
	if isStop(firstTok) {
		finishReason = "stop"
		stopToken = firstTok
		stopSource = "first_token"
	} else {
		gen = append(gen, firstTok)
		addGenCount(firstTok)
		inThinking = UpdateThinkingState(inThinking, firstTok)
		stoppedEarly := false
		if !emitter.Push(firstTok, e.Tokenizer.DecodeTokenBytes(firstTok)) {
			finishReason = "stop"
			if emitter.aborted {
				stopSource = "client_abort"
			} else {
				stopSource = "stop_string"
			}
			stoppedEarly = true
		}

		// Initialize/sync persistent zero-GC Suffix V2 + Wide Suffix (T=16) + lazy windowed Shadow Automaton
		tDraftInit := time.Now()
		if st.suffix == nil {
			st.suffix = speculative.NewSuffixDrafter()
		}
		st.suffix.SyncTokens(req.PromptTokens, common)
		suffix := st.suffix
		shadow := speculative.NewShadowAutomaton(
			func(s string) []int32 { return e.Tokenizer.Encode(s, false) },
			func(toks []int32) string { return e.Tokenizer.Decode(toks, false) },
		)
		shadow.SetSourceTokens(req.PromptTokens)
		if e.ProfileDecode != nil {
			e.ProfileDecode.DraftInitMS += float64(time.Since(tDraftInit).Microseconds()) / 1000.0
		}

		hasThinkTempSplit := req.Sampling.ThinkingTemperature >= 0 && req.Sampling.ThinkingTemperature != req.Sampling.Temperature
		isPureGreedy := !hasPenalties && req.Sampling.Temperature <= 0 && req.Sampling.ThinkingTemperature <= 0
		baseTok := firstTok
		var topIDsBuf [MaxBatchT]int32
		suffixCooldown := 0
		suffixStreak := 0
		gpuRValid := false

		for !stoppedEarly && len(gen) < maxTok {
			if req.Ctx != nil {
				if err := req.Ctx.Err(); err != nil {
					return nil, err
				}
			}
			if e.maxCtx > 0 && st.Pos >= e.maxCtx {
				finishReason = "length"
				stopSource = "max_ctx"
				break
			}
			rem := maxTok - len(gen)
			if e.maxCtx > 0 {
				if ctxRem := e.maxCtx - st.Pos; ctxRem < rem {
					rem = ctxRem
				}
			}
			var drafts []int32
			usedSuffixDraft := false
			draftDistSteps := 0
			var draftDistBDA uint64
			// Priority 7-1: When baseTok is </think> after a sizable thinking block (>=128 tok),
			// run a single T=1 commit so we can save a zero-copy checkpoint right at </think>
			// (before any <tool_call> formatting differences can trigger a full rollback).
			wantThinkEndBoundaryT1 := e.checkpointIntv > 0 && !savedThinkEndCP && baseTok == tokenizer.TokenThinkEnd && len(gen) >= 128
			if !e.disableSpeculative && rem > 1 && !wantThinkEndBoundaryT1 {
				tDH := time.Now()
				maxD := rem - 1
				if maxD > speculative.WideSuffixMaxK {
					maxD = speculative.WideSuffixMaxK
				}
				// 1. Context-aware Suffix V2 / Wide Suffix (T=16):
				// When neural MTP is active, scale minOrder with context length (4 -> 5 at 4K -> 6 at 16K+)
				// and apply short cooldown on low-acceptance false positives so random n-gram collisions
				// in 32K-1M prompts never hijack MTP with wasteful wide verify batches!
				trySuffix := true
				if e.mtp != nil && suffixCooldown > 0 {
					suffixCooldown--
					trySuffix = false
				}
				if trySuffix {
					minOrd := 2
					if e.mtp != nil {
						switch {
						case st.Pos >= 16384:
							minOrd = 6
						case st.Pos >= 4096:
							minOrd = 5
						default:
							minOrd = 4
						}
					}
					sd, matchOrd, isWide := suffix.DraftWithMinOrder(baseTok, minOrd, maxD)
					if len(sd) >= 2 || isWide {
						if e.mtp != nil && suffixStreak == 0 {
							// Probe conservatively on a cold long-context match before unleashing full T=16!
							if st.Pos >= 16384 && len(sd) > 8 {
								sd = sd[:8]
							} else if st.Pos >= 1024 && matchOrd == 4 && len(sd) > 6 {
								sd = sd[:6]
							}
						}
						drafts = sd
						usedSuffixDraft = true
						e.Metrics.SuffixHits.Add(1)
					} else {
						// 2. Shadow Automaton (JSON escape / unified diff prediction)
						recent := append(append([]int32(nil), gen...), baseTok)
						if len(recent) > 1 {
							recent = gen // baseTok is already last element of gen!
						}
						if sh := shadow.DraftJSONOrDiff(recent, maxD); len(sh) >= 2 {
							if e.mtp != nil && suffixStreak == 0 && st.Pos >= 4096 && len(sh) > 8 {
								sh = sh[:8]
							}
							drafts = sh
							usedSuffixDraft = true
							e.Metrics.SuffixHits.Add(1)
						}
					}
				}
				if e.ProfileDecode != nil {
					e.ProfileDecode.DraftHostMS += float64(time.Since(tDH).Microseconds()) / 1000.0
				}
				// 3. MTP Drafter (Phase 22: chains pending KV flush + GPU-loopback draft in ONE SubmitPairAndWait!)
				usedMTPDraft := false
				if len(drafts) == 0 && e.mtp != nil && st.MRoPEDelta == 0 {
					tMTP := time.Now()
					specK := MTPDefaultSpec
					if e.mtpSpecOverride > 0 {
						specK = e.mtpSpecOverride
					} else if v := os.Getenv("SINFERENCE_MTP_SPEC"); v != "" {
						if n, err := strconv.Atoi(v); err == nil && n > 0 && n <= 7 {
							specK = n
						}
					}
					if specK > maxD {
						specK = maxD
					}
					var mtpSamp *MTPDraftSampling
					if !isPureGreedy && effectiveTemperature(req.Sampling, inThinking) > 0 && os.Getenv("SINFERENCE_MTP_DIRAC") != "1" {
						mtpSamp = &MTPDraftSampling{
							Params:     req.Sampling,
							InThinking: inThinking,
							StartPos:   uint64(st.Pos) + 1,
						}
					}
					minCum := float32(MTPDefaultCum)
					if mtpSamp != nil {
						// Under full-distribution Leviathan/Chen sampling, step acceptance is 1-TVD(p,q)
						// rather than bounded by top1Prob; avoid premature early-stop on high-entropy tokens.
						minCum = 0.0
					}
					if e.mtpCumOverride > 0 {
						minCum = e.mtpCumOverride
					} else if v := os.Getenv("SINFERENCE_MTP_CUM"); v != "" {
						if f, err := strconv.ParseFloat(v, 32); err == nil && f >= 0 {
							minCum = float32(f)
						}
					}
					var md []int32
					var errMTP error
					if gpuRValid {
						md, errMTP = e.mtp.DraftFromGPURWithSampling(baseTok, lastR, st.Pos-1, specK, minCum, mtpSamp)
					} else {
						md, errMTP = e.mtp.DraftWithSampling(baseTok, lastR, st.Pos-1, specK, minCum, mtpSamp)
					}
					gpuRValid = false
					if errMTP == nil {
						usedMTPDraft = true // step 0 saved (baseTok, lastR) into MTP KV at st.Pos-1!
						if len(md) > 0 {
							drafts = md
							if e.mtp.lastDraftDistSteps > 0 && e.mtp.scDraftDist != nil {
								draftDistSteps = e.mtp.lastDraftDistSteps
								draftDistBDA = e.mtp.scDraftDist.BDA
							}
							// Phase 22 Hybrid MTP+Suffix Extension: if MTP's drafted tail lands on a high-confidence 6+-gram
							// from the prompt or prior output, extend for FREE (capped to T<=8 to stay on 1-CB VkEvent Chain47!).
							// MinOrder=6 prevents noisy 4-gram Prose false positives that would drop off the T<=5 fast path.
							capExtra := 7 - len(drafts)
							if capExtra > maxD-len(drafts) {
								capExtra = maxD - len(drafts)
							}
							if capExtra > 0 {
								var pend [24]int32
								pend[0] = baseTok
								nP := 1 + copy(pend[1:], drafts)
								if ext := suffix.DraftAfter(pend[:nP], 6, capExtra); len(ext) > 0 {
									drafts = append(drafts, ext...)
								}
							}
						}
					}
					if e.ProfileDecode != nil {
						e.ProfileDecode.MTPDraftMS += float64(time.Since(tMTP).Microseconds()) / 1000.0
						e.ProfileDecode.MTPDraftCalls++
						e.ProfileDecode.MTPActiveSteps += e.mtp.lastActiveSteps
						e.ProfileDecode.MTPGPUExecSteps += e.mtp.lastGPUExecSteps
					}
				}
				if len(drafts) > 0 && !usedMTPDraft && e.mtp != nil && st.Pos > 0 {
					// Fix Phase 15 MTP 1-token KV hole: Suffix/Shadow skipped MTP.Draft(step=0), so enqueue (baseTok, lastR) at basePos-1!
					e.mtp.EnqueueKV([]int32{baseTok}, lastR, st.Pos-1)
					gpuRValid = false
				}
			}

			if len(drafts) > 0 {
				win := make([]int32, 1+len(drafts))
				win[0] = baseTok
				copy(win[1:], drafts)
				basePos := uint64(st.Pos)

				var vr speculative.VerifyResult
				specPath := "spec_cpu"
				if isPureGreedy {
					specPath = "spec_greedy"
					if _, err := e.forwardBatchCore(st, win, true, req.ESPOn, false, true, false, false, topIDsBuf[:len(win)]); err != nil {
						return nil, fmt.Errorf("spec verify batch (T=%d): %w", len(win), err)
					}
					tVer := time.Now()
					vr = speculative.VerifyWindowTopIDs(topIDsBuf[:len(win)], drafts, inThinking)
					if e.ProfileDecode != nil {
						e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
					}
				} else if e.canUseGPUSampling(req.Sampling, penCount) {
					specPath = "spec_gpu"
					e.prepareGPUSampleParam(req.Sampling, len(win), drafts, basePos+1, inThinking, hasThinkTempSplit, true, penCount, penIdx, draftDistSteps, draftDistBDA)
					if _, err := e.forwardBatchCore(st, win, true, req.ESPOn, false, false, true, false, nil); err != nil {
						return nil, fmt.Errorf("spec verify batch gpu-sample (T=%d): %w", len(win), err)
					}
					tVer := time.Now()
					vr = e.readGPUSampleResult()
					if e.ProfileDecode != nil {
						e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
					}
				} else {
					winLogits, err := e.forwardBatchCore(st, win, true, req.ESPOn, false, false, false, true, nil)
					if err != nil {
						return nil, fmt.Errorf("spec verify batch (T=%d): %w", len(win), err)
					}
					tVer := time.Now()
					var winCounts map[int32]int
					if hasPenalties {
						winCounts = make(map[int32]int, len(genCounts)+len(drafts))
						for k, v := range genCounts {
							winCounts[k] = v
						}
					}
					vr = speculative.VerifyWindowStochastic(
						winLogits, e.Cfg.VocabSize, drafts, basePos, inThinking, hasThinkTempSplit,
						func(row []float32, draftTok int32, inThink bool, pos uint64) (bool, int32) {
							var qDist *spirv.DraftDistStep
							stepIdx := int(pos - (basePos + 1))
							if stepIdx >= 0 && stepIdx < draftDistSteps && e.mtp != nil && e.mtp.hDraftDist != nil {
								qDist = &e.mtp.hDraftDist[stepIdx]
							}
							ok, tok := VerifyDraftTokenStochasticFullDistWithPenalties(row, winCounts, draftTok, qDist, req.Sampling, inThink, pos)
							if hasPenalties {
								winCounts[tok]++
							}
							return ok, tok
						},
						func(row []float32, inThink bool, pos uint64) int32 {
							return SampleWithPenalties(row, winCounts, req.Sampling, inThink, pos)
						},
					)
					if e.ProfileDecode != nil {
						e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
					}
				}
				if err := e.CommitBatch(st, vr.CommitCount); err != nil {
					return nil, fmt.Errorf("spec commit (k=%d): %w", vr.CommitCount, err)
				}
				// Update Suffix index with committed window tokens [baseTok, accepted drafts...]
				suffix.Append(win[:vr.CommitCount])

				e.Metrics.SpecWindows.Add(1)
				e.Metrics.SpecDraftTokens.Add(int64(len(drafts)))
				e.Metrics.SpecAcceptedTokens.Add(int64(vr.CommitCount - 1))
				if usedSuffixDraft {
					if vr.CommitCount-1 >= 2 {
						suffixStreak++
						suffixCooldown = 0
					} else {
						suffixStreak = 0
						suffixCooldown = 4
					}
				}

				if usedSuffixDraft {
					specPath += "+suffix"
				} else {
					specPath += "+mtp"
				}

				// Emit all verified tokens (checking stop tokens, stop strings & maxTok)
				for _, tok := range vr.EmittedTokens {
					if isStop(tok) {
						finishReason = "stop"
						stopToken = tok
						stopSource = specPath
						stoppedEarly = true
						break
					}
					gen = append(gen, tok)
					addGenCount(tok)
					inThinking = UpdateThinkingState(inThinking, tok)
					if !emitter.Push(tok, e.Tokenizer.DecodeTokenBytes(tok)) {
						finishReason = "stop"
						if emitter.aborted {
							stopSource = "client_abort"
						} else {
							stopSource = "stop_string"
						}
						stoppedEarly = true
						break
					}
					if len(gen) >= maxTok {
						stopSource = "max_tokens"
						stoppedEarly = true
						break
					}
				}
				if !stoppedEarly {
					// Lazily queue accepted tokens for MTP KV sync (flushed only if MTP.Draft is actually invoked!)
					prevPendLen := 0
					if e.mtp != nil {
						prevPendLen = len(e.mtp.pendToks)
					}
					if e.mtp != nil && vr.CommitCount > 1 {
						e.mtp.EnqueueKV(win[1:vr.CommitCount], st.LastR[:(vr.CommitCount-1)*e.Cfg.HCD], int(basePos))
					}
					copy(lastR, st.LastR[vr.LastRIndex*e.Cfg.HCD:(vr.LastRIndex+1)*e.Cfg.HCD])
					baseTok = vr.NextBaseTok
					inThinking = vr.EndThinking
					// e.scR[0..CommitCount-1] STILL holds exact Layer-47 residuals in pure VRAM (CommitBatch never touches e.scR)!
					gpuRValid = (e.mtp != nil && prevPendLen == 0 && vr.CommitCount-1 <= 6 && vr.LastRIndex == vr.CommitCount-1)
					// Priority 7-1: If </think> was accepted inside this speculative window after >=128 generated tokens,
					// save a lightweight checkpoint right here so downstream <tool_call> diffs reuse all thinking tokens.
					if e.checkpointIntv > 0 && !savedThinkEndCP && len(gen) >= 128 {
						committedThinkEnd := false
						for _, t := range win[1:vr.CommitCount] {
							if t == tokenizer.TokenThinkEnd {
								committedThinkEnd = true
								break
							}
						}
						if committedThinkEnd {
							copy(st.LastR[:e.Cfg.HCD], lastR)
							if e.mtp != nil {
								_ = e.mtp.FlushPendingKV()
							}
							gpuRValid = false
							_ = e.SaveCheckpoint(st)
							savedThinkEndCP = true
						}
					}
				}
			} else {
				// Standard T=1 step (fast path!)
				suffix.Append([]int32{baseTok})
				var nextID int32
				t1Path := "t1_cpu"
				if isPureGreedy {
					t1Path = "t1_greedy"
					if _, err := e.forwardBatchCore(st, []int32{baseTok}, true, req.ESPOn, true, true, false, false, topIDsBuf[:1]); err != nil {
						return nil, fmt.Errorf("decode step: %w", err)
					}
					nextID = topIDsBuf[0]
				} else if e.canUseGPUSampling(req.Sampling, penCount) {
					t1Path = "t1_gpu"
					e.prepareGPUSampleParam(req.Sampling, 1, nil, uint64(st.Pos)+1, inThinking, hasThinkTempSplit, false, penCount, penIdx, 0, 0)
					if _, err := e.forwardBatchCore(st, []int32{baseTok}, true, req.ESPOn, true, false, true, false, nil); err != nil {
						return nil, fmt.Errorf("decode step gpu-sample: %w", err)
					}
					nextID = int32(e.hSampleOut.NextBaseTok)
				} else {
					stepLogits, err := e.forwardBatchCore(st, []int32{baseTok}, true, req.ESPOn, true, false, false, true, nil)
					if err != nil {
						return nil, fmt.Errorf("decode step: %w", err)
					}
					nextID = SampleWithPenalties(stepLogits, genCounts, req.Sampling, inThinking, uint64(st.Pos))
				}
				if e.mtp != nil && !e.disableSpeculative {
					// Fix Phase 15 MTP 1-token KV hole on T=1 fallback: persist (baseTok, lastR) at old basePos-1 before updating lastR!
					if st.Pos >= 2 && ((len(e.mtp.pendToks) == 0 && e.mtp.kvPos <= st.Pos-2) || (len(e.mtp.pendToks) > 0 && e.mtp.pendStartPos+len(e.mtp.pendToks) <= st.Pos-2)) {
						e.mtp.EnqueueKV([]int32{baseTok}, lastR, st.Pos-2)
					}
					copy(lastR, st.LastR[:e.Cfg.HCD])
					gpuRValid = (len(e.mtp.pendToks) == 0)
				}
				if wantThinkEndBoundaryT1 {
					if e.mtp != nil {
						_ = e.mtp.FlushPendingKV()
					}
					gpuRValid = false
					_ = e.SaveCheckpoint(st)
					savedThinkEndCP = true
				}
				if isStop(nextID) {
					finishReason = "stop"
					stopToken = nextID
					stopSource = t1Path
					break
				}
				gen = append(gen, nextID)
				addGenCount(nextID)
				inThinking = UpdateThinkingState(inThinking, nextID)
				if !emitter.Push(nextID, e.Tokenizer.DecodeTokenBytes(nextID)) {
					finishReason = "stop"
					if emitter.aborted {
						stopSource = "client_abort"
					} else {
						stopSource = "stop_string"
					}
					break
				}
				baseTok = nextID
			}
		}
	}
	if finishReason == "length" && stopSource == "" {
		stopSource = "max_tokens"
	}
	emitter.Flush()
	decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
	e.Metrics.TotalGenTokens.Add(int64(len(gen)))
	decodeTokPerS := 0.0
	if decodeMS > 0 && len(gen) > 0 {
		decodeTokPerS = float64(len(gen)) / (decodeMS / 1000.0)
	}
	e.Metrics.SetLastDecode(decodeMS, decodeTokPerS)

	return &GenerateResult{
		Tokens:         gen,
		Text:           emitter.emitted.String(),
		StoppedString:  emitter.stoppedStr,
		StopToken:      stopToken,
		StopSource:     stopSource,
		PromptTokens:   len(req.PromptTokens),
		CachedPrefix:   common,
		PrefillMS:      prefillMS,
		PrefillTokPerS: prefillTokPerS,
		DecodeMS:       decodeMS,
		DecodeTokPerS:  decodeTokPerS,
		FinishReason:   finishReason,
	}, nil
}
