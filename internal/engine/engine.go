package engine

import (
	"context"
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-core/speculative"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/oracle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
	"github.com/sasasin/sinference-rdna4/hsa"
)

const (
	MaxBatchT    = 16
	QSASelStride = 2064 // >= IdxTopK(2048) + 16
)

// ControlVectorSpec specifies one scaled control vector GGUF for ESP / steering.
type ControlVectorSpec struct {
	Path  string
	Scale float64
}

// Options configures loading and memory budgets for the 3-tier Raw HSA / RDNA4 engine.
type Options struct {
	Shard1Path           string
	Shard2Path           string
	PLEPath              string
	ProfilePath          string
	ESPPath              string
	ControlVectors       []ControlVectorSpec
	CVecLayerFirst       int
	CVecLayerLast        int
	CVecDir              string
	CVecMode             string
	MTPPath              string
	DraftVocabPath       string
	KeepVRAMMiB          uint64
	ElasticSysRAMKeepMiB uint64
	ElasticVRAMFloorMiB  uint64
	MaxVRAMSegments      int
	CopyRAMExperts       bool
	KVResidentCells      int
	MaxContextLength     int
	KVQuant              string
	DeterministicPrefill bool
	CheckpointInterval   int
	CPUWorkers           int
	AuxCPUs              string
	MTPSpec              int
	MTPCum               float64
	VisionGate           <-chan struct{}
	Adapt                AdaptConfig
	DisableSpeculative   bool
	CapturePipelineStats bool
	DisablePLECache      bool
	PLECacheMaxMiB       int
	PLECacheFile         string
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

	attnQKV   gpuTensor
	attnGate  gpuTensor
	ssmOut    gpuTensor
	ssmAlpha  gpuTensor
	ssmBeta   gpuTensor
	ssmConv1D uint64
	ssmA      uint64
	ssmDtBias uint64
	ssmNorm   uint64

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
	TotalPromptTokens    atomic.Int64
	TotalGenTokens       atomic.Int64
	ExpertVRAMHits       atomic.Int64
	ExpertRAMMisses      atomic.Int64
	VRAMExpertCount      int
	RAMExpertCount       int
	VRAMExpertSegs       int
	RAMExpertSegs        int
	vramExpertCount      atomic.Int64
	ramExpertCount       atomic.Int64
	vramExpertSegs       atomic.Int64
	ramExpertSegs        atomic.Int64
	LoadDurationSec      float64
	VisionGateWaitSec    float64
	Phase2RAMReady       atomic.Bool
	lastPrefillTokPerS   atomic.Uint64
	lastDecodeTokPerS    atomic.Uint64
	lastPrefillMS        atomic.Uint64
	lastDecodeMS         atomic.Uint64
	ActiveRequests       atomic.Int64
	TotalRequests        atomic.Int64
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
	MRoPEDelta  int32
	checkpoints []*PrefixCheckpoint
	suffix      *speculative.SuffixDrafter

	activeImgEmbeds map[int][]float32
	activePos3D     []uint32
	activeCtx       context.Context

	LastR []float32

	pendingT          int
	pendingOldPos     int
	pendingOldTokLen  int
	pendingPLENormed  [MaxBatchT][]float32
	pendingIdxKLen    []int
	pendingIdxPoolLen []int

	pleConvHist    [9][]float32
	pleConvHistBuf *hsa.Buffer
	plePendingBuf  *hsa.Buffer

	gdnStateBufs []*hsa.Buffer
	gdnHistBufs  []*hsa.Buffer

	qsaKCache     []*hsa.Buffer
	qsaVCache     []*hsa.Buffer
	qsaKScale     []*hsa.Buffer
	qsaVScale     []*hsa.Buffer
	kvLayers      []*kvLayerStore
	sealLayers    []*sealLayerState
	idxKRaw       []idxRawTail
	idxPooled     [][]float32
	idxPooledMmap [][]byte
	idxPooledS8   [][]int8
	idxPooledSc   [][]float32
	idxDead       [][]float32

	idxPoolS8Buf           []*hsa.Buffer
	hIdxPoolS8U32          [][]uint32
	hIdxPoolS8F32          [][]float32
	idxPoolS8Cap           []int
	idxPoolS8Synced        []int
	idxPoolS8VRAM          []bool
	idxPoolS8Gen           uint64
	idxPoolPromoteTriedGen uint64
	kvPromoteStep          uint64

	residentCells int
	residentPages int
}

// syncIdxPooledS8 lazily quantizes newly appended F32 blocks into compact symmetric INT8 shadow buffers.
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
		grown := make([]int8, needS8, max(cap(st.idxPooledS8[l])*2, needS8))
		copy(grown, st.idxPooledS8[l])
		st.idxPooledS8[l] = grown
	} else {
		st.idxPooledS8[l] = st.idxPooledS8[l][:needS8]
	}
	if cap(st.idxPooledSc[l]) < totalBlocks {
		grown := make([]float32, totalBlocks, max(cap(st.idxPooledSc[l])*2, totalBlocks))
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
	for w := range nW {
		lo := curBlocks + w*blk
		if lo >= totalBlocks {
			break
		}
		hi := min(lo+blk, totalBlocks)
		wg.Go(func() {
			cpuexec.QuantizeBlocksS8(st.idxPooled[l][lo*kd:hi*kd], st.idxPooledS8[l][lo*kd:hi*kd], st.idxPooledSc[l][lo:hi], hi-lo, kd)
		})
	}
	wg.Wait()
}

// Engine is the 3-tier Raw HSA + AVX2 + io_uring inference engine for Qwen3.8-Flash-Next UD-IQ2_XS.
type Engine struct {
	mu        sync.Mutex
	Cfg       oracle.Config
	Tokenizer *tokenizer.Tokenizer
	Metrics   Metrics

	hsaCtx           *hsa.Context
	cmdPool          *hsa.CmdPool
	cbA              *hsa.PM4Recorder
	cbB              *hsa.PM4Recorder
	cbCommit         *hsa.PM4Recorder
	commitQueue      uint32
	pendingCommitSig uint64
	commitCBSig      uint64
	semGPU           *hsa.Timeline
	semSeq           uint64

	cpuPool           *cpuexec.Pool
	auxCPUs           []int
	pinHostCore0      bool
	pleReader         *plecache.PLEReader
	pleType           gguf.TensorType
	pleRowBytes       uint64
	pleCacheFile      string
	pleCacheMeta      plecache.PLECacheMeta
	plePreloadCancel  atomic.Bool
	plePreloadWG      sync.WaitGroup
	plePreloadOnce    sync.Once
	expTableDirty     atomic.Bool
	hasPendingExpSync atomic.Bool
	pendingExpSync    []int

	shard1  *gguf.File
	shard2  *gguf.File
	pleFile *gguf.File

	matVecPipes           map[gguf.TensorType]*hsa.Kernel
	matVecBatchPipes      [6]map[gguf.TensorType]*hsa.Kernel
	matVecBF16SmallPipes  [6]*hsa.Kernel
	matVecQ8SmallPipes    [6]*hsa.Kernel
	batchGateUpPipes      map[gguf.TensorType]*hsa.Kernel
	batchDownPipes        map[gguf.TensorType]*hsa.Kernel
	uniqGateUpPipes       map[gguf.TensorType]*hsa.Kernel
	uniqDownPipes         map[gguf.TensorType]*hsa.Kernel
	pipeReduceDown        *hsa.Kernel
	pipePLEApply          *hsa.Kernel
	pipePLECommit         *hsa.Kernel
	pipeMTPRouter         *hsa.Kernel
	pipeArgmaxTop1        *hsa.Kernel
	pipeArgmaxTop1S1      *hsa.Kernel
	pipeArgmaxTop1S2      *hsa.Kernel
	pipeArgmaxTop1S2Gate  *hsa.Kernel
	pipeSamplePenalty     *hsa.Kernel
	pipeSampleTopKS1      *hsa.Kernel
	pipeSampleVerifyS2    *hsa.Kernel
	pipeMTPSampleS2Gate   *hsa.Kernel
	pipeQ8Coop            *hsa.Kernel
	pipeQ8CoopV4          *hsa.Kernel
	pipeQ6Coop            *hsa.Kernel
	pipeQ6Coop32          *hsa.Kernel
	pipeQ6CoopWMMA        *hsa.Kernel
	pipeQ6CoopWMMA16      *hsa.Kernel
	pipeQ6T1_8R           *hsa.Kernel
	pipeQ6T1_16R          *hsa.Kernel
	pipeQ6T1_32R          *hsa.Kernel
	pipeUniqGateUpIQ2S16R *hsa.Kernel
	pipeUniqDownIQ4NL64R  *hsa.Kernel
	pipeUniqDownQ20_64R   *hsa.Kernel
	pipeHCNorm            *hsa.Kernel
	pipeHCNormBatch       *hsa.Kernel
	pipeSiLUDiv4          *hsa.Kernel
	pipeHCMixUp           *hsa.Kernel
	pipeHCMixUpBatch      *hsa.Kernel
	pipeSwiGLU            *hsa.Kernel
	pipeVecAdd            *hsa.Kernel
	pipeGDNConv           *hsa.Kernel
	pipeGDNConvBatch      *hsa.Kernel
	pipeGDNConvCom        *hsa.Kernel
	pipeGDNL2             *hsa.Kernel
	pipeGDNL2Batch        *hsa.Kernel
	pipeGDNRec            *hsa.Kernel
	pipeGDNRecBatch       *hsa.Kernel
	pipeGDNStateCom       *hsa.Kernel
	pipeQSANorm           *hsa.Kernel
	pipeQSANormBatch      *hsa.Kernel
	pipeQSAAttn           *hsa.Kernel
	pipeQSAAttnBatch      *hsa.Kernel
	pipeQSAAttnSplitS1    *hsa.Kernel
	pipeQSAAttnSplitS2    *hsa.Kernel
	pipeZeroBuf           *hsa.Kernel
	pipeCopyVec4          *hsa.Kernel
	pipeMTPFuseR          *hsa.Kernel
	pipeMTPEmbNorm        *hsa.Kernel
	pipeMatVecQ4SoAT1     *hsa.Kernel

	pipeKVScatter        *hsa.Kernel
	pipeKVGather         *hsa.Kernel
	pipeKVCompactEvicted *hsa.Kernel
	pipeQSANormQuant     *hsa.Kernel
	pipeQSAAttnQuant     *hsa.Kernel
	pipeSealPrep         *hsa.Kernel
	pipeSealMean         *hsa.Kernel
	pipeSealEnc4         *hsa.Kernel
	pipeSealEnc2         *hsa.Kernel
	pipeSealAttn         *hsa.Kernel
	pipeSealAttnV5       *hsa.Kernel
	pipeSealAttnF16Rot   *hsa.Kernel
	pipeSealAttnV5Rot    *hsa.Kernel
	pipeSealStageFP16    *hsa.Kernel
	pipeSealStageI8Rot   *hsa.Kernel
	pipeSealDecSplitS1   *hsa.Kernel
	pipeSealDecSplitS2   *hsa.Kernel
	sealCodebookBuf      *hsa.Buffer
	sealStageKV          *hsa.Buffer
	sealResNorm          *hsa.Buffer
	sealResScale         *hsa.Buffer
	scLiveSealEnd        *hsa.Buffer
	hLiveSealEnd         []uint32
	sealStageCapToks     int
	sealBatchCapToks     int
	sealPfStageMode      int
	sealStageActive      bool
	sealStageBasePos     int
	kvPfStage2KBDA       uint64
	kvPfStage2VBDA       uint64
	kvPfStage2KScBDA     uint64
	kvPfStage2VScBDA     uint64
	kvPfStage2CapP       int
	kvSelUsedBits        *hsa.Buffer
	kvSelLogPages        *hsa.Buffer
	kvSelIndirect        *hsa.Buffer
	kvSelUsedBits2       *hsa.Buffer
	kvSelLogPages2       *hsa.Buffer
	kvSelIndirect2       *hsa.Buffer
	kvSelPageToStage     *hsa.Buffer
	kvPfStageDesc        *hsa.Buffer
	hKVPfStageDesc       []uint64
	kvQuant              KVQuantMode
	kvFlags              uint32
	maxCtx               int
	ropeInvFreq          [32]float32
	ropeMScale           float32
	ropeInvFreqBuf       *hsa.Buffer
	kvQueue              uint32
	kvPool               *hsa.CmdPool
	kvCB                 *hsa.PM4Recorder
	kvSem                *hsa.Timeline
	kvSemSeq             uint64
	kvPrefetchSig        uint64
	kvPrefetchLayer      int
	kvSlotMapBuf         *hsa.Buffer
	hKVSlotMap           []uint32
	kvLogMapBuf          *hsa.Buffer
	hKVLogMap            []uint32
	kvDecSlotBuf         [12]*hsa.Buffer
	hKVDecSlot           [12][]uint32
	kvPfStageCapP        int
	kvPfStageActiveCapP  int
	kvPfStageReadyP      int
	kvPfStageLayer       int
	kvPfStageK           *hsa.Buffer
	kvPfStageV           *hsa.Buffer
	kvPfStageKSc         *hsa.Buffer
	kvPfStageVSc         *hsa.Buffer
	kvPfStageKBDA        uint64
	kvPfStageVBDA        uint64
	kvPfStageKScBDA      uint64
	kvPfStageVScBDA      uint64
	cpStageBuf           *hsa.Buffer
	hCPStage             []byte
	checkpointIntv       int
	optInFast            bool
	qsaLayerIdx          []int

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
	namedPipes         []*hsa.Kernel
	shard2ExpRaw       []struct {
		gRaw, uRaw, dRaw []byte
		gSz, uSz, dSz    uint64
	}
	gdnLayerIdx []int

	preRecGDN [5][2][36]*hsa.PM4Recorder

	denseBufs  []*hsa.Buffer
	vramSegs   []*VRAMSegment
	ramSegs    []*RAMSegment
	expertLocs []ExpertLoc

	shard2Path           string
	expertMeta           []expertFileMeta
	vramMaxSegs          int
	vramFloorBytes       uint64
	keepVRAMMiB          uint64
	elasticSysRAMKeepMiB uint64
	ownRegionShed        bool
	pfAutoSpilledSegs    int
	spillSegs            map[int]*SpillSegment
	nextSpillID          int
	elasticBounceBuf     [2]*hsa.Buffer
	elasticBounceMem     [2][]byte
	elasticPool          *hsa.CmdPool
	elasticCB            [2]*hsa.PM4Recorder
	elasticSem           *hsa.Timeline
	elasticSemSeq        uint64
	spillCompactions     int64
	spillReclaimedBytes  int64

	elasticMu    sync.RWMutex
	locMu        sync.RWMutex
	phase2Cancel atomic.Bool
	phase2WG     sync.WaitGroup

	lutXXSBDA         uint64
	lutSBDA           uint64
	lutSignsBDA       uint64
	lutIQ4BDA         uint64
	lutSF16BDA        uint64
	lutXXSF16BDA      uint64
	lutSignMaskF16BDA uint64
	lutXXSSignF16BDA  uint64

	tokenEmbdInfo *gguf.TensorInfo
	tokenEmbdData []byte
	outputWeight  gpuTensor
	outputHCNorm  uint64
	outputHCDown  gpuTensor
	outputHCUp    gpuTensor
	layers        []gpuLayer

	espLoaded  bool
	espModeAdd bool
	espDigest  string
	espDirs    []uint64
	espScales  []float32

	scR            *hsa.Buffer
	scRHost        *hsa.Buffer
	scXN           *hsa.Buffer
	scLo           *hsa.Buffer
	scUp           *hsa.Buffer
	scX            *hsa.Buffer
	scXHost        *hsa.Buffer
	scPrevOut      *hsa.Buffer
	scPrevInj      *hsa.Buffer
	scCPUMiss      *hsa.Buffer
	scQKVIn        *hsa.Buffer
	scQKVOut       *hsa.Buffer
	scZ            *hsa.Buffer
	scAlpha        *hsa.Buffer
	scBeta         *hsa.Buffer
	scGDNOut       *hsa.Buffer
	scQFull        *hsa.Buffer
	scKCur         *hsa.Buffer
	scVCur         *hsa.Buffer
	scQSAOut       *hsa.Buffer
	scQSASplitPart *hsa.Buffer
	scIdxQ         *hsa.Buffer
	scIdxKRaw      *hsa.Buffer
	scSel          *hsa.Buffer
	scSelIdent     *hsa.Buffer
	scLiveBasePos  *hsa.Buffer
	scRouter       *hsa.Buffer
	scExpGate      *hsa.Buffer
	scExpUp        *hsa.Buffer
	scExpHid       *hsa.Buffer
	scShGate       *hsa.Buffer
	scShUp         *hsa.Buffer
	scShHid        *hsa.Buffer
	scPLEEmb       *hsa.Buffer
	scPLEKey       *hsa.Buffer
	scPLEVal       *hsa.Buffer
	scLogits       *hsa.Buffer
	scLogitsDev    *hsa.Buffer
	scArgmaxPart   *hsa.Buffer
	scTop1Out      *hsa.Buffer
	scTopKPart     *hsa.Buffer

	disableGPUDecodeIdx  bool
	pipeDecIdxNormQ      *hsa.Kernel
	pipeDecIdxPoolTail   *hsa.Kernel
	pipeDecIdxScorer     *hsa.Kernel
	pipeDecIdxTopK       *hsa.Kernel
	pipeDecIdxTopKHist   *hsa.Kernel
	pipeDecIdxTopKFilter *hsa.Kernel
	pipeDecIdxTopKFinish *hsa.Kernel
	useSDotDecodeIdx     bool
	scDecIdxQDev         *hsa.Buffer
	scDecIdxQS8          *hsa.Buffer
	scDecIdxHist         *hsa.Buffer
	scDecIdxCand         *hsa.Buffer
	scDecIdxTailK        *hsa.Buffer
	hDecIdxTailK         []float32
	scDecIdxChosen       *hsa.Buffer
	hDecIdxChosen        []uint32
	scDecIdxScores       *hsa.Buffer
	scDecIdxGroupMax     *hsa.Buffer
	decIdxCapBlocks      int
	decIdxBufGen         uint64
	scSampleParam        *hsa.Buffer
	scPenaltyEntries     *hsa.Buffer
	scSampleOut          *hsa.Buffer
	scESPFlag            *hsa.Buffer
	scWidths             *hsa.Buffer
	scPos3D              *hsa.Buffer
	scHitPlan            *hsa.Buffer
	scHitRange           *hsa.Buffer
	scUniqPlan           *hsa.Buffer
	scHitReduce          *hsa.Buffer
	scExpDownTmp         *hsa.Buffer
	scShGateDot          *hsa.Buffer
	scGDNWork            *hsa.Buffer
	scGDNLog             [36]*hsa.Buffer
	scGDNQKV             [36]*hsa.Buffer
	scratchAll           []*hsa.Buffer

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
	hHitPlan        []isa.BatchHitPlanEntry
	hHitRange       []isa.BatchTokenRange
	hUniqPlan       []isa.UniqueExpertPlanEntry
	hHitReduce      []isa.HitReduceEntry
	hShGateDot      []float32
	hESPFlag        []uint32
	hPLEEmb         []float32
	hLogits         []float32
	hTop1Out        []uint32
	hSampleParam    *isa.GPUSampleParam
	hPenaltyEntries []uint32
	hSampleOut      *isa.GPUSampleOut

	activeSession     *SessionState
	qsaScoreScratch   []float32
	qsaNeedGen        []uint32
	qsaNeedCur        uint32
	qsaNeedPages      []int32
	kvMissLogScratch  []int32
	kvMissSlotScratch []uint32
	pleMissScratch    []byte
	kvResCells        int
}

// PLEType returns the detected quantization type of per_layer_token_embd.weight.
func (e *Engine) PLEType() gguf.TensorType { return e.pleType }

// MaxContextLength returns the configured maximum context length in tokens.
func (e *Engine) MaxContextLength() int {
	if e == nil {
		return 0
	}
	return e.maxCtx
}

// PLERowBytes returns the byte stride of one 160-element PLE row.
func (e *Engine) PLERowBytes() uint64 { return e.pleRowBytes }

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
	return mixed2, mixed2 ^ (ctx2 * m2)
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
