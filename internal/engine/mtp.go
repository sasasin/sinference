package engine

import (
	"encoding/binary"
	"fmt"
	"os"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vk"
)

const (
	MTPDefaultSpec = 3    // Optimal balanced draft depth for both Greedy & Non-Greedy (use SINFERENCE_MTP_SPEC=5 for max Greedy tok/s)
	MTPDefaultCum  = 0.15 // GPU 0-WG indirect early-stop threshold (trims low-confidence tail steps with zero CPU sync)
)

// MTPDraftSampling specifies stochastic sampling parameters for full-distribution
// Leviathan/Chen speculative drafting on GPU. When nil or effective temperature <= 0,
// MTP uses the zero-overhead greedy ArgmaxTop1 path.
type MTPDraftSampling struct {
	Params     SamplingParams
	InThinking bool
	StartPos   uint64 // sequence position predicted by drafts[0] (= main basePos + 1)
}

// MTPDrafter runs the 1-layer Qwen3.8-Flash-Next Q2_0 MTP draft model + 58,625-vocab narrowed Q6_K head on GPU.
type MTPDrafter struct {
	eng *Engine
	f   *gguf.File

	// GPU buffers owned by MTPDrafter
	weightBufs []*vk.Buffer
	scratchAll []*vk.Buffer

	// Input fusion weights
	preFcNormEmb    []float32  // [2560] F32 on host for fast ReBAR prep
	preFcNormEmbGPU uint64     // [2560] F32 in pure DEVICE_LOCAL VRAM (for GPU-loopback step>=1!)
	preFcNormHid    []float32  // [10240] F32
	preFcNormHidGPU uint64     // [10240] F32 in pure DEVICE_LOCAL VRAM (for GPU-resident step>=1!)
	embTableBuf     *vk.Buffer // [nDraftVocab, 1360 B] raw IQ4_XS embeddings in HOST_CACHED GTT (0 MiB VRAM!)
	fcEmb           gpuTensor  // [2560, 2560] BF16/Q8_0
	fcHid           gpuTensor  // [2560, 2560] BF16/Q8_0

	// 1-layer QSA + MoE weights
	hcAttnNorm   uint64
	hcAttnDown   gpuTensor // [320, 10240] BF16
	hcAttnUp     gpuTensor // [10240, 320] BF16
	hcAttnInject gpuTensor // [4, 10240] BF16

	attnQ       gpuTensor // [12288, 2560] BF16
	attnK       gpuTensor // [512, 2560] BF16
	attnV       gpuTensor // [512, 2560] BF16
	attnOutput  gpuTensor // [2560, 6144] BF16
	attnQNorm   uint64
	attnKNorm   uint64
	idxQKProj   gpuTensor // [640, 2560] BF16 (512 Q + 128 K)
	idxQNorm    []float32
	idxKNorm    []float32
	idxQNormGPU uint64
	idxKNormGPU uint64

	hcFFNNorm   uint64
	hcFFNDown   gpuTensor
	hcFFNUp     gpuTensor
	hcFFNInject gpuTensor

	ffnGateInp      gpuTensor // [512, 2560] BF16
	ffnGateInpShexp []float32 // [2560]
	shGateWGPU      uint64    // [2560] F32 in pure DEVICE_LOCAL VRAM
	ffnGateShexp    gpuTensor // [640, 2560] BF16
	ffnUpShexp      gpuTensor // [640, 2560] BF16
	ffnDownShexp    gpuTensor // [2560, 640] BF16

	// All 512 MTP experts resident in pure DEVICE_LOCAL VRAM (Q2_0 / IQ4_NL / Q8_0 -> 100% VRAM hit!)
	expGateUpType gguf.TensorType
	expDownType   gguf.TensorType
	expGateUpBDA  uint64
	expDownBDA    uint64
	expGateBytes  uint64
	expUpOff      uint64
	expGUStride   uint64
	expDnStride   uint64

	// Output HC collapse
	outHCNorm uint64
	outHCDown gpuTensor
	outHCUp   gpuTensor

	// Narrowed 58,625-vocab draft head (84.4 MiB Q4_0 Row-SoA in pure DEVICE_LOCAL VRAM -> ~145 us, +39 MiB VRAM saved!)
	draftVocabIDs []int32
	draftIDMap    []int32    // [VocabSize] -> draftVocab index (or -1 if outside narrowed draft vocab)
	draftVocabBuf *vk.Buffer // [len(draftVocabIDs)] u32 in VRAM for GPU draftIdx -> fullVocabID mapping
	draftHead     gpuTensor
	draftHeadQ4   bool

	// MTP's own KV cache (1 QSA layer, residentCells cells)
	resCells  int
	kvPos     int
	kCache    *vk.Buffer
	vCache    *vk.Buffer
	kScale    *vk.Buffer
	vScale    *vk.Buffer
	idxKRaw   idxRawTail
	idxPool   []float32 // flat [nBlocks * IdxKeyDim] contiguous for 12-core AVX2 block scoring!
	idxPoolS8 []int8    // symmetric INT8 shadow for 3.88x smaller DDR4 footprint at 190K context
	idxPoolSc []float32
	idxDead   []float32
	// GPU-visible packed S8+scale ring buffer [resCells/4, 36 u32] (~1.125 MiB) + fixed 20 KiB Score/GroupMax
	// for 1-CB MTP long-context indexing across 2K..1M!
	idxPoolS8Buf    *vk.Buffer
	hIdxPoolS8U32   []uint32
	hIdxPoolS8F32   []float32
	idxPoolS8Synced int
	scIdxScores     *vk.Buffer // DEVICE_LOCAL [resCells/32] Vec4U32 (16 KiB fixed BDA!)
	scIdxGroupMax   *vk.Buffer // DEVICE_LOCAL [resCells/32] f32 (4 KiB fixed BDA!)
	scIdxTailK      *vk.Buffer // [3 * 128] f32 HOST_CACHED unpooled trailing raw K rows for GPU PoolTailS8
	hIdxTailK       []float32
	scIdxCurK       *vk.Buffer // [7 * 128] f32 DEVICE_LOCAL contiguous newly projected K rows for GPU PoolTailS8
	cbLongReady     bool
	scIdxQK         *vk.Buffer // [MaxBatchT * 640] F32 HOST_CACHED (512 Q + 128 K fused indexer projection!)
	hIdxQK          []float32

	// Reusable scratch for MTP (ReBAR write-only inputs, pure DEVICE_LOCAL logits, 8B HOST_CACHED top1 output!)
	scEmbIn            *vk.Buffer
	hEmbIn             []float32
	scEmbDev           *vk.Buffer // [MaxBatchT * D] F32 pure DEVICE_LOCAL VRAM for GPU-resident emb lookup+norm!
	scEmbProj          *vk.Buffer
	scHidIn            *vk.Buffer
	hHidIn             []float32
	scHidNormDev       *vk.Buffer // [MaxBatchT * HCD] F32 pure DEVICE_LOCAL output of GPU RMSNorm(e.scR)!
	scHidProj          *vk.Buffer
	scLogits           *vk.Buffer
	scArgmaxPart       *vk.Buffer // 64 x 16 B = 1 KB Stage-1 partials for 64-WG parallel ArgmaxTop1Prob!
	scTopKPart         *vk.Buffer // 64 x 64 x 8 B = 32 KB Stage-1 Top-K partials for stochastic MTP drafting!
	scMTPSampParam     *vk.Buffer // 256 B HOST_CACHED GPUSampleParam for stochastic MTP sampling
	hMTPSampParam      *spirv.GPUSampleParam
	scDraftDist        *vk.Buffer // [MaxBatchT] DraftDistStep (16 KB HOST_CACHED) for full-dist stochastic verification!
	hDraftDist         *[MaxBatchT]spirv.DraftDistStep
	scTop1Out          *vk.Buffer
	hTop1U32           []uint32
	hTop1F32           []float32
	scPosBuf           *vk.Buffer // 64 B HOST_CACHED live BasePos for pre-recorded SIMULTANEOUS_USE CBs!
	hPosU32            []uint32
	scPopPosBuf        *vk.Buffer // 64 B HOST_CACHED live BasePos for pre-recorded cbPrepAndPop!
	hPopPosU32         []uint32
	scStepToks         *vk.Buffer // 64 B HOST_CACHED draftVocab indices [baseTok, popToks[0..5]] for cbPrepAndPop!
	hStepToksU32       []uint32
	scDraftCtrl        *vk.Buffer // 1024 B pure DEVICE_LOCAL GPU early-stop control + VkDispatchIndirectCommand slots!
	scDraftCfg         *vk.Buffer // 1024 B HOST_CACHED runtime minCumProb + numSlots + template indirect grid table!
	hDraftCfgU32       []uint32
	hDraftCfgF32       []float32
	indirectGrids      [][3]uint32 // Unique (gx, gy, gz) dispatch tuples assigned to scDraftCtrl slots 0..N-1
	lastActiveSteps    int         // Last returned MTP draft steps (1..maxSpec) for diagnostics/tests
	lastGPUExecSteps   int         // Last GPU-executed non-zero-WG MTP steps (for Before/After profiling)
	lastDraftDistSteps int         // Number of valid full-dist steps written into scDraftDist (0 = Dirac-delta)
	cb                 *vk.CommandBuffer
	cbPre              *vk.CommandBuffer    // Pre-recorded SIMULTANEOUS_USE MTP Step 0 CB (host rIn)
	cbPreNext          *vk.CommandBuffer    // Pre-recorded SIMULTANEOUS_USE MTP Step >=1 CB (100% GPU-resident e.scR!)
	cbDraft            [7]*vk.CommandBuffer // Phase 22: Single-CB 1..7 step GPU-loopback draft (0 CPU sync between steps!)
	cbDraftCont        [5]*vk.CommandBuffer // Phase 22: Continuation 1..5 steps after 2-step prefix (for optional 2+N early-stop!)
	cbPrepAndPop       [7]*vk.CommandBuffer // Zero-CPU-prep GPU emb+R norm + optional 1..6 token KV populate from e.scR!
	cbDraftGPU         [7]*vk.CommandBuffer // 100% GPU-resident 1..7 step draft reading Step 0 from scEmbDev + scHidNormDev!
	cbPrepAndPopLong   [7]*vk.CommandBuffer // Issue #35: 2K..1M 1-CB GPU-indexed Prep+Pop+Step0 using 32K ring idxPoolS8Buf!
	cbDraftGPULong     [7]*vk.CommandBuffer // Issue #35: 2K..1M 1-CB GPU-indexed multi-step draft with GPU early-stop gate!
	cbDraftContGPU     [5]*vk.CommandBuffer // Continuation 1..5 steps reading/writing pure DEVICE_LOCAL scEmbDev!
	cbDraftStoch       [7]*vk.CommandBuffer // Full-dist stochastic equivalents of cbDraft / cbPrepAndPop / cbDraftGPU / Long
	cbPrepAndPopStoch  [7]*vk.CommandBuffer
	cbDraftGPUStoch    [7]*vk.CommandBuffer
	cbPrepAndPopLongSt [7]*vk.CommandBuffer
	cbDraftGPULongSt   [7]*vk.CommandBuffer

	// Lazy KV queue: avoids synchronous PopulateKVBatch on WideSuffix windows where MTP.Draft is not called!
	pendToks     []int32
	pendR        []float32
	pendStartPos int
	lastSelLen   int
}

// LoadMTP loads mtp-q2_0.gguf + optional 58,625-word draft_vocab_ja_en_code.bin into VRAM.
func LoadMTP(eng *Engine, uploader *StagingUploader, mtpPath, draftVocabPath string) (*MTPDrafter, error) {
	if mtpPath == "" {
		return nil, nil
	}
	f, err := gguf.Open(mtpPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return nil, fmt.Errorf("open MTP %s: %w", mtpPath, err)
	}
	m := &MTPDrafter{
		eng:      eng,
		f:        f,
		resCells: eng.kvResCells,
	}
	if m.resCells > 32768 {
		m.resCells = 32768
	}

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
			b, err := eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
			if err != nil {
				b, err = eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
				if err != nil {
					return 0, err
				}
			}
			m.weightBufs = append(m.weightBufs, b)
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

	uploadT := func(name string) (gpuTensor, error) {
		ti, ok := f.TensorMap[name]
		if !ok {
			return gpuTensor{}, fmt.Errorf("MTP missing tensor %s", name)
		}
		raw, err := f.RawBytes(ti)
		if err != nil {
			return gpuTensor{}, err
		}
		cols := uint32(ti.Dims[0])
		rows := uint32(1)
		if len(ti.Dims) > 1 {
			rows = uint32(ti.Dims[1])
		}
		typ := ti.Type
		// Quantize MTP BF16 dense matrices (rows >= 32, cols % 32 == 0) to Q8_0 Row-SoA at load time:
		// 47% less VRAM & GDDR6 traffic -> ~2x faster MTP MatVec with >99.9% draft token agreement (Gate A unaffected!).
		if typ == gguf.TypeBF16 && rows >= 32 && cols%32 == 0 {
			q8, qErr := quant.QuantizeBF16ToQ8_0SoA(raw, int(rows), int(cols))
			if qErr == nil {
				raw = q8
				typ = gguf.TypeQ8_0
			}
		}
		bda, err := allocInSlab(raw)
		if err != nil {
			return gpuTensor{}, err
		}
		return gpuTensor{bda: bda, typ: typ, rows: rows, cols: cols}, nil
	}
	// HuggingFace Qwen3NextRMSNorm stores 0-centered weights: y = x * (1.0 + w) * invRMS!
	// All 9 norm tensors in mtp-q2_0.gguf come directly from the HF BF16 checkpoint.
	uploadNormPlus1 := func(name string) (gpuTensor, error) {
		ti, ok := f.TensorMap[name]
		if !ok {
			return gpuTensor{}, fmt.Errorf("MTP missing tensor %s", name)
		}
		raw, err := f.RawBytes(ti)
		if err != nil {
			return gpuTensor{}, err
		}
		vals := make([]float32, ti.NumElements())
		if err := quant.DequantizeRow(ti.Type, raw, vals); err != nil {
			return gpuTensor{}, err
		}
		for i := range vals {
			vals[i] += 1.0
		}
		bda, err := allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		if err != nil {
			return gpuTensor{}, err
		}
		return gpuTensor{bda: bda, typ: gguf.TypeF32, rows: 1, cols: uint32(len(vals))}, nil
	}
	decodeNormPlus1 := func(name string) ([]float32, error) {
		ti, ok := f.TensorMap[name]
		if !ok {
			return nil, fmt.Errorf("MTP missing tensor %s", name)
		}
		raw, err := f.RawBytes(ti)
		if err != nil {
			return nil, err
		}
		out := make([]float32, ti.NumElements())
		if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
			return nil, err
		}
		for i := range out {
			out[i] += 1.0
		}
		return out, nil
	}
	decodeF32 := func(name string) ([]float32, error) {
		ti, ok := f.TensorMap[name]
		if !ok {
			return nil, fmt.Errorf("MTP missing tensor %s", name)
		}
		raw, err := f.RawBytes(ti)
		if err != nil {
			return nil, err
		}
		out := make([]float32, ti.NumElements())
		if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
			return nil, err
		}
		return out, nil
	}

	if m.preFcNormEmb, err = decodeNormPlus1("mtp.pre_fc_norm_embedding.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.preFcNormEmbGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.preFcNormEmb[0])), len(m.preFcNormEmb)*4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.preFcNormHid, err = decodeNormPlus1("mtp.pre_fc_norm_hidden.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.preFcNormHidGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.preFcNormHid[0])), len(m.preFcNormHid)*4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.fcEmb, err = uploadT("mtp.fc_embedding.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.fcHid, err = uploadT("mtp.fc_hidden.weight"); err != nil {
		m.Close()
		return nil, err
	}

	var gt gpuTensor
	if gt, err = uploadNormPlus1("mtp.layers.0.attn_hyper_connection.hc_norm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.hcAttnNorm = gt.bda
	if m.hcAttnDown, err = uploadT("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.hcAttnUp, err = uploadT("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.hcAttnInject, err = uploadT("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"); err != nil {
		m.Close()
		return nil, err
	}

	if m.attnQ, err = uploadT("mtp.layers.0.self_attn.q_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.attnK, err = uploadT("mtp.layers.0.self_attn.k_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.attnV, err = uploadT("mtp.layers.0.self_attn.v_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.attnOutput, err = uploadT("mtp.layers.0.self_attn.o_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if gt, err = uploadNormPlus1("mtp.layers.0.self_attn.q_norm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.attnQNorm = gt.bda
	if gt, err = uploadNormPlus1("mtp.layers.0.self_attn.k_norm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.attnKNorm = gt.bda
	if m.idxQKProj, err = uploadT("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.idxQNorm, err = decodeNormPlus1("mtp.layers.0.self_attn.indexer.q_layernorm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if gt, err = uploadNormPlus1("mtp.layers.0.self_attn.indexer.q_layernorm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.idxQNormGPU = gt.bda
	if m.idxKNorm, err = decodeNormPlus1("mtp.layers.0.self_attn.indexer.k_layernorm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if gt, err = uploadNormPlus1("mtp.layers.0.self_attn.indexer.k_layernorm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.idxKNormGPU = gt.bda

	if gt, err = uploadNormPlus1("mtp.layers.0.mlp_hyper_connection.hc_norm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.hcFFNNorm = gt.bda
	if m.hcFFNDown, err = uploadT("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.hcFFNUp, err = uploadT("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.hcFFNInject, err = uploadT("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"); err != nil {
		m.Close()
		return nil, err
	}

	if m.ffnGateInp, err = uploadT("mtp.layers.0.mlp.gate.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.ffnGateInpShexp, err = decodeF32("mtp.layers.0.mlp.shared_expert_gate.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.shGateWGPU, err = allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.ffnGateInpShexp[0])), len(m.ffnGateInpShexp)*4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.ffnGateShexp, err = uploadT("mtp.layers.0.mlp.shared_expert.gate_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.ffnUpShexp, err = uploadT("mtp.layers.0.mlp.shared_expert.up_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.ffnDownShexp, err = uploadT("mtp.layers.0.mlp.shared_expert.down_proj.weight"); err != nil {
		m.Close()
		return nil, err
	}

	// Upload all 512 MTP experts into pure DEVICE_LOCAL VRAM (supports Q2_0, IQ4_NL, Q8_0, etc.)
	guTi := f.TensorMap["mtp.layers.0.mlp.experts.gate_up_proj"]
	dnTi := f.TensorMap["mtp.layers.0.mlp.experts.down_proj"]
	if guTi == nil || dnTi == nil {
		m.Close()
		return nil, fmt.Errorf("MTP missing experts tensors")
	}
	if eng.batchGateUpPipes[guTi.Type] == nil {
		m.Close()
		return nil, fmt.Errorf("MTP unsupported gate_up_proj type %s", guTi.Type)
	}
	if eng.batchDownPipes[dnTi.Type] == nil {
		m.Close()
		return nil, fmt.Errorf("MTP unsupported down_proj type %s", dnTi.Type)
	}
	m.expGateUpType = guTi.Type
	m.expDownType = dnTi.Type
	guRaw, err := f.RawBytes(guTi)
	if err != nil {
		m.Close()
		return nil, err
	}
	dnRaw, err := f.RawBytes(dnTi)
	if err != nil {
		m.Close()
		return nil, err
	}
	guBuf, err := uploader.UploadNewBuffer(guRaw)
	if err != nil {
		m.Close()
		return nil, err
	}
	m.weightBufs = append(m.weightBufs, guBuf)
	m.expGateUpBDA = guBuf.BDA
	m.expGUStride = guTi.SizeBytes / 512
	m.expGateBytes = m.expGUStride / 2
	m.expUpOff = m.expGateBytes

	dnBuf, err := uploader.UploadNewBuffer(dnRaw)
	if err != nil {
		m.Close()
		return nil, err
	}
	m.weightBufs = append(m.weightBufs, dnBuf)
	m.expDownBDA = dnBuf.BDA
	m.expDnStride = dnTi.SizeBytes / 512

	// Output HC collapse (also HF 1+w RMSNorm!)
	if gt, err = uploadNormPlus1("mtp.hyper_connection_mixer.hc_norm.weight"); err != nil {
		m.Close()
		return nil, err
	}
	m.outHCNorm = gt.bda
	if m.outHCDown, err = uploadT("mtp.hyper_connection_mixer.input_mix_weight_down.weight"); err != nil {
		m.Close()
		return nil, err
	}
	if m.outHCUp, err = uploadT("mtp.hyper_connection_mixer.input_mix_weight_up.weight"); err != nil {
		m.Close()
		return nil, err
	}

	// Optional 58,625-vocab narrowed draft head (117.4 MiB Q6_K -> 0.20 ms at 600 GB/s!)
	if draftVocabPath != "" {
		if rawIDs, err := os.ReadFile(draftVocabPath); err == nil && len(rawIDs) >= 4 && len(rawIDs)%4 == 0 {
			nVocab := len(rawIDs) / 4
			ids := make([]int32, nVocab)
			for i := 0; i < nVocab; i++ {
				ids[i] = int32(binary.LittleEndian.Uint32(rawIDs[i*4 : i*4+4]))
			}
			outTi := eng.shard2.TensorMap["output.weight"]
			outRaw, err := eng.shard2.RawBytes(outTi)
			if err == nil {
				rb, _ := outTi.RowBytes()
				cols := int(outTi.Dims[0])
				// Keep full Q6_K precision on narrowed draft head (3.06 tok/win vs 2.88 tok/win with Q4_0!).
				// Optional Q4_0 mode via SINFERENCE_MTP_Q4_HEAD=1 saves 39 MiB VRAM when needed.
				if os.Getenv("SINFERENCE_MTP_Q4_HEAD") == "1" {
					if q4Data, qErr := quant.QuantizeRowsToQ4_0SoA(outTi.Type, outRaw, rb, ids, cols); qErr == nil {
						if hb, hErr := uploader.UploadNewBuffer(q4Data); hErr == nil {
							m.weightBufs = append(m.weightBufs, hb)
							m.draftVocabIDs = ids
							m.draftHeadQ4 = true
							m.draftHead = gpuTensor{
								bda:  hb.BDA,
								typ:  gguf.TypeQ4_0,
								rows: uint32(nVocab),
								cols: uint32(cols),
							}
						}
					}
				}
				if m.draftHead.bda == 0 {
					packed := make([]byte, uint64(nVocab)*rb)
					for i, tid := range ids {
						srcOff := uint64(tid) * rb
						copy(packed[uint64(i)*rb:uint64(i+1)*rb], outRaw[srcOff:srcOff+rb])
					}
					hb, err := uploader.UploadNewBuffer(packed)
					if err == nil {
						m.weightBufs = append(m.weightBufs, hb)
						m.draftVocabIDs = ids
						m.draftHead = gpuTensor{
							bda:  hb.BDA,
							typ:  outTi.Type,
							rows: uint32(nVocab),
							cols: uint32(cols),
						}
					}
				}
			}
		}
	}
	if m.draftHead.bda == 0 {
		m.draftHead = eng.outputWeight
	}
	if len(m.draftVocabIDs) > 0 {
		vmapBytes := unsafe.Slice((*byte)(unsafe.Pointer(&m.draftVocabIDs[0])), len(m.draftVocabIDs)*4)
		if vb, vErr := uploader.UploadNewBuffer(vmapBytes); vErr == nil {
			m.weightBufs = append(m.weightBufs, vb)
			m.draftVocabBuf = vb
		}
	}

	// Allocate MTP KV cache in pure DEVICE_LOCAL GDDR6 VRAM & host-read scratch in HOST_CACHED WB SysRAM (zero WC reads!)
	allocDevOnly := func(sz uint64) (*vk.Buffer, error) {
		b, err := eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		m.scratchAll = append(m.scratchAll, b)
		return b, nil
	}
	allocHostCached := func(sz uint64) (*vk.Buffer, unsafe.Pointer, error) {
		b, err := eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := eng.vkCtx.MapBuffer(b)
		if err != nil {
			eng.vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		clear(unsafe.Slice((*byte)(p), sz))
		m.scratchAll = append(m.scratchAll, b)
		return b, p, nil
	}

	kvDataSz := uint64(m.resCells * eng.Cfg.NHeadKV * eng.Cfg.HeadDim)
	kvScaleSz := uint64(m.resCells * eng.Cfg.NHeadKV * 4)
	if m.kCache, err = allocDevOnly(kvDataSz); err != nil {
		m.Close()
		return nil, err
	}
	if m.vCache, err = allocDevOnly(kvDataSz); err != nil {
		m.Close()
		return nil, err
	}
	if m.kScale, err = allocDevOnly(kvScaleSz); err != nil {
		m.Close()
		return nil, err
	}
	if m.vScale, err = allocDevOnly(kvScaleSz); err != nil {
		m.Close()
		return nil, err
	}

	var p unsafe.Pointer
	if m.scEmbIn, p, err = allocHostCached(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		m.Close()
		return nil, err
	}
	m.hEmbIn = unsafe.Slice((*float32)(p), MaxBatchT*eng.Cfg.D)
	if m.scEmbDev, err = allocDevOnly(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.scEmbProj, err = allocDevOnly(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.scHidIn, p, err = allocHostCached(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		m.Close()
		return nil, err
	}
	m.hHidIn = unsafe.Slice((*float32)(p), MaxBatchT*eng.Cfg.HCD)
	if m.scHidNormDev, err = allocDevOnly(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.scHidProj, err = allocDevOnly(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		m.Close()
		return nil, err
	}
	if m.scLogits, err = allocDevOnly(uint64(m.draftHead.rows) * 4); err != nil {
		m.Close()
		return nil, err
	}
	if m.scArgmaxPart, err = allocDevOnly(64 * 16); err != nil {
		m.Close()
		return nil, err
	}
	if m.scTopKPart, err = allocDevOnly(uint64(spirv.GPUSamplePartStride * 8)); err != nil {
		m.Close()
		return nil, err
	}
	if m.scMTPSampParam, p, err = allocHostCached(256); err != nil {
		m.Close()
		return nil, err
	}
	m.hMTPSampParam = (*spirv.GPUSampleParam)(p)
	if m.scDraftDist, p, err = allocHostCached(uint64(MaxBatchT * spirv.DraftDistStepBytes)); err != nil {
		m.Close()
		return nil, err
	}
	m.hDraftDist = (*[MaxBatchT]spirv.DraftDistStep)(p)
	if m.scTop1Out, p, err = allocHostCached(64); err != nil {
		m.Close()
		return nil, err
	}
	m.hTop1U32 = unsafe.Slice((*uint32)(p), 16)
	m.hTop1F32 = unsafe.Slice((*float32)(p), 16)
	// Phase 20: Pack raw IQ4_XS embeddings for draft vocab into HOST_CACHED GTT (79.7 MiB SysRAM, 0 MiB VRAM!)
	// so MTPEmbLookupNormShader can chain MTP draft steps purely on GPU with ZERO CPU-GPU sync!
	if eng.tokenEmbdInfo != nil && eng.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && len(eng.tokenEmbdData) > 0 {
		embRB, _ := eng.tokenEmbdInfo.RowBytes()
		if len(m.draftVocabIDs) > 0 {
			sz := uint64(len(m.draftVocabIDs)) * embRB
			if b, ep, bErr := allocHostCached(sz); bErr == nil {
				dst := unsafe.Slice((*byte)(ep), sz)
				for i, tid := range m.draftVocabIDs {
					srcOff := uint64(tid) * embRB
					copy(dst[uint64(i)*embRB:uint64(i+1)*embRB], eng.tokenEmbdData[srcOff:srcOff+embRB])
				}
				m.embTableBuf = b
				m.draftIDMap = make([]int32, eng.Cfg.VocabSize)
				for i := range m.draftIDMap {
					m.draftIDMap[i] = -1
				}
				for i, tid := range m.draftVocabIDs {
					if tid >= 0 && int(tid) < len(m.draftIDMap) {
						m.draftIDMap[tid] = int32(i)
					}
				}
			}
		} else {
			sz := uint64(len(eng.tokenEmbdData))
			if b, ep, bErr := allocHostCached(sz); bErr == nil {
				copy(unsafe.Slice((*byte)(ep), sz), eng.tokenEmbdData)
				m.embTableBuf = b
				m.draftIDMap = make([]int32, eng.Cfg.VocabSize)
				for i := range m.draftIDMap {
					m.draftIDMap[i] = int32(i)
				}
			}
		}
	}
	if m.scPosBuf, p, err = allocHostCached(64); err != nil {
		m.Close()
		return nil, err
	}
	m.hPosU32 = unsafe.Slice((*uint32)(p), 16)
	if m.scPopPosBuf, p, err = allocHostCached(64); err != nil {
		m.Close()
		return nil, err
	}
	m.hPopPosU32 = unsafe.Slice((*uint32)(p), 16)
	if m.scStepToks, p, err = allocHostCached(64); err != nil {
		m.Close()
		return nil, err
	}
	m.hStepToksU32 = unsafe.Slice((*uint32)(p), 16)
	{
		ctrlBuf, cErr := eng.vkCtx.CreateBuffer(1024, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if cErr != nil {
			ctrlBuf, cErr = eng.vkCtx.CreateBuffer(1024, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		}
		if cErr != nil {
			m.Close()
			return nil, cErr
		}
		m.scDraftCtrl = ctrlBuf
		m.scratchAll = append(m.scratchAll, ctrlBuf)
	}
	if m.scDraftCfg, p, err = allocHostCached(1024); err != nil {
		m.Close()
		return nil, err
	}
	m.hDraftCfgU32 = unsafe.Slice((*uint32)(p), 256)
	m.hDraftCfgF32 = unsafe.Slice((*float32)(p), 256)
	if m.scIdxQK, p, err = allocHostCached(uint64(MaxBatchT * (eng.Cfg.IdxHeads + 1) * eng.Cfg.IdxKeyDim * 4)); err != nil {
		m.Close()
		return nil, err
	}
	m.hIdxQK = unsafe.Slice((*float32)(p), MaxBatchT*(eng.Cfg.IdxHeads+1)*eng.Cfg.IdxKeyDim)
	m.idxDead = make([]float32, eng.Cfg.IdxKeyDim)
	{
		ringB := m.resCells / eng.Cfg.CompressRatio
		if ringB > 0 {
			sz := align64(uint64(ringB) * 36 * 4)
			var b *vk.Buffer
			var bp unsafe.Pointer
			if rb, bErr := eng.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0); bErr == nil {
				if mp, mErr := eng.vkCtx.MapBuffer(rb); mErr == nil {
					b, bp = rb, mp
				} else {
					eng.vkCtx.DestroyBuffer(rb)
				}
			}
			if b == nil {
				if hb, hp, hErr := allocHostCached(sz); hErr == nil {
					b, bp = hb, hp
				}
			} else {
				m.scratchAll = append(m.scratchAll, b)
			}
			if b != nil {
				m.idxPoolS8Buf = b
				m.hIdxPoolS8U32 = unsafe.Slice((*uint32)(bp), ringB*36)
				m.hIdxPoolS8F32 = unsafe.Slice((*float32)(bp), ringB*36)
				ringG := (ringB + 7) / 8
				if scB, sErr := allocDevOnly(uint64(ringG) * 16); sErr == nil {
					m.scIdxScores = scB
				}
				if gmB, gErr := allocDevOnly(uint64(ringG) * 4); gErr == nil {
					m.scIdxGroupMax = gmB
				}
				if tkB, tkP, tkErr := allocHostCached(uint64(3 * eng.Cfg.IdxKeyDim * 4)); tkErr == nil {
					m.scIdxTailK = tkB
					m.hIdxTailK = unsafe.Slice((*float32)(tkP), 3*eng.Cfg.IdxKeyDim)
				}
				if ckB, ckErr := allocDevOnly(uint64(len(m.cbPrepAndPopLong) * eng.Cfg.IdxKeyDim * 4)); ckErr == nil {
					m.scIdxCurK = ckB
				}
			}
		}
	}

	if m.cb, err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
		m.Close()
		return nil, err
	}
	if m.cbPre, err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
		m.Close()
		return nil, err
	}
	if m.cbPreNext, err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
		m.Close()
		return nil, err
	}
	for k := 0; k < len(m.cbDraft); k++ {
		if m.cbDraft[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbDraftCont); k++ {
		if m.cbDraftCont[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbPrepAndPop); k++ {
		if m.cbPrepAndPop[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbDraftGPU); k++ {
		if m.cbDraftGPU[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbPrepAndPopLong); k++ {
		if m.cbPrepAndPopLong[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbDraftGPULong); k++ {
		if m.cbDraftGPULong[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbDraftContGPU); k++ {
		if m.cbDraftContGPU[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	for k := 0; k < len(m.cbDraftStoch); k++ {
		if m.cbDraftStoch[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
		if m.cbPrepAndPopStoch[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
		if m.cbDraftGPUStoch[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
		if m.cbPrepAndPopLongSt[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
		if m.cbDraftGPULongSt[k], err = eng.vkCtx.AllocCommandBuffer(eng.cmdPool); err != nil {
			m.Close()
			return nil, err
		}
	}
	if err = m.RebuildPreRecCB(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

func (m *MTPDrafter) allocIndirectSlot(gx, gy, gz uint32) uint64 {
	for i, g := range m.indirectGrids {
		if g[0] == gx && g[1] == gy && g[2] == gz {
			return 16 + uint64(i)*12
		}
	}
	idx := len(m.indirectGrids)
	if idx >= 64 {
		panic(fmt.Sprintf("MTP indirect grid table overflow: %d slots", idx))
	}
	m.indirectGrids = append(m.indirectGrids, [3]uint32{gx, gy, gz})
	return 16 + uint64(idx)*12
}

func (m *MTPDrafter) stochReady() bool {
	return m != nil && m.scTopKPart != nil && m.scMTPSampParam != nil && m.scDraftDist != nil &&
		m.eng != nil && m.eng.pipeSampleTopKS1 != nil && m.eng.pipeMTPSampleS2Gate != nil
}

func (m *MTPDrafter) prepareMTPSampParam(samp *MTPDraftSampling) bool {
	if samp == nil || !m.stochReady() {
		return false
	}
	effTemp := effectiveTemperature(samp.Params, samp.InThinking)
	if effTemp <= 0 {
		return false
	}
	topK := samp.Params.TopK
	if topK <= 0 || topK > spirv.GPUSampleMaxTopK {
		topK = spirv.GPUSampleMaxTopK
	}
	var flags uint32
	if samp.InThinking {
		flags |= spirv.GPUSampleFlagInThinking
	}
	*m.hMTPSampParam = spirv.GPUSampleParam{
		Temperature:         samp.Params.Temperature,
		ThinkingTemperature: samp.Params.ThinkingTemperature,
		TopP:                samp.Params.TopP,
		Seed:                samp.Params.Seed,
		StartPos:            samp.StartPos,
		VocabSize:           m.draftHead.rows,
		BatchT:              1,
		TopK:                uint32(topK),
		Flags:               flags,
		TokenThinkStart:     uint32(tokenizer.TokenThinkStart),
		TokenThinkEnd:       uint32(tokenizer.TokenThinkEnd),
	}
	return true
}

// RebuildPreRecCB re-records SIMULTANEOUS_USE m.cbPre, m.cbPreNext, and multi-step GPU-loopback m.cbDraft CBs.
func (m *MTPDrafter) RebuildPreRecCB() error {
	if m == nil || m.cbPre == nil {
		return nil
	}
	e := m.eng
	cfg := &e.Cfg
	defer e.vkCtx.SetIndirectGate(nil, nil)
	m.indirectGrids = m.indirectGrids[:0]
	useGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil
	if err := e.vkCtx.BeginCmd(m.cbPre, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	m.recordStepCB(m.cbPre, 0xFFFFFFFF, m.scPosBuf.BDA, false, e.scSel.BDA, 0)
	if err := e.vkCtx.EndCmd(m.cbPre); err != nil {
		return err
	}
	if m.cbPreNext != nil {
		if err := e.vkCtx.BeginCmd(m.cbPreNext, vk.CmdUsageSimultaneous); err != nil {
			return err
		}
		m.recordStepCB(m.cbPreNext, 0xFFFFFFFF, m.scPosBuf.BDA, true, e.scSel.BDA, 0)
		if err := e.vkCtx.EndCmd(m.cbPreNext); err != nil {
			return err
		}
	}
	if m.embTableBuf != nil && e.pipeMTPEmbNorm != nil && e.scSelIdent != nil {
		recLoop := func(cb *vk.CommandBuffer, prevTop1Off uint64) {
			pcEmb := spirv.MTPEmbLookupNormPushConst{
				EmbRawAddr:   m.embTableBuf.BDA,
				LutAddr:      e.lutIQ4BDA,
				NormWAddr:    m.preFcNormEmbGPU,
				EmbOutAddr:   m.scEmbIn.BDA,
				PrevTop1Addr: m.scTop1Out.BDA + prevTop1Off,
				PosBufAddr:   m.scPosBuf.BDA,
				WidthsAddr:   e.scWidths.BDA,
				SelAddr:      0, // Uses read-only e.scSelIdent -> zero sel writes!
				D:            uint32(cfg.D),
				ResCells:     uint32(m.resCells),
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint32(unsafe.Sizeof(pcEmb)), 1, 1, 1)
			e.vkCtx.CmdBarrierCompute(cb)
		}
		for _, stoch := range []bool{false, true} {
			if stoch && !m.stochReady() {
				continue
			}
			cbDraftArr := &m.cbDraft
			if stoch {
				cbDraftArr = &m.cbDraftStoch
			}
			for k := 0; k < len(cbDraftArr); k++ {
				cb := cbDraftArr[k]
				if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					return err
				}
				for s := 0; s <= k; s++ {
					if s == 0 {
						e.vkCtx.SetIndirectGate(nil, nil)
					} else {
						if useGate {
							e.vkCtx.CmdBarrierComputeIndirect(cb)
							e.vkCtx.SetIndirectGate(m.scDraftCtrl, m.allocIndirectSlot)
						} else {
							e.vkCtx.CmdBarrierCompute(cb)
						}
						recLoop(cb, uint64(s-1)*8)
					}
					hidInBDA := m.scHidIn.BDA
					if s > 0 {
						hidInBDA = m.scHidNormDev.BDA
					}
					m.recordStepCBGatedEx(cb, 0xFFFFFFFF, m.scPosBuf.BDA, m.scEmbIn.BDA, hidInBDA, s > 0, e.scSelIdent.BDA, uint64(s)*8, useGate, uint32(s), s == k, stoch)
				}
				e.vkCtx.SetIndirectGate(nil, nil)
				if err := e.vkCtx.EndCmd(cb); err != nil {
					return err
				}
			}
		}
		// Continuation CBs after a 2-step prefix (steps 2..2+k, reading step 1's top1 at offset 8).
		for k := 0; k < len(m.cbDraftCont); k++ {
			cb := m.cbDraftCont[k]
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				return err
			}
			for s := 0; s <= k; s++ {
				if s > 0 {
					e.vkCtx.CmdBarrierCompute(cb)
				}
				recLoop(cb, uint64(1+s)*8)
				m.recordStepCB(cb, 0xFFFFFFFF, m.scPosBuf.BDA, true, e.scSelIdent.BDA, uint64(2+s)*8)
			}
			if err := e.vkCtx.EndCmd(cb); err != nil {
				return err
			}
		}

		// Fused Prep+PopulateKV+Step0 CBs (cbPrepAndPop[0..6]) + Steps 1..k CBs (cbDraftGPU[0..5]) + DraftContGPU[0..4]!
		// Batches popToks[0..popBT-1] AND baseTok (slot popBT) through ONE single fcEmb+fcHid+HCRead+attnK+attnV+QSANorm pass!
		recLoopDev := func(cb *vk.CommandBuffer, prevTop1Off uint64) {
			pcEmb := spirv.MTPEmbLookupNormPushConst{
				EmbRawAddr:   m.embTableBuf.BDA,
				LutAddr:      e.lutIQ4BDA,
				NormWAddr:    m.preFcNormEmbGPU,
				EmbOutAddr:   m.scEmbDev.BDA,
				PrevTop1Addr: m.scTop1Out.BDA + prevTop1Off,
				PosBufAddr:   m.scPosBuf.BDA,
				WidthsAddr:   e.scWidths.BDA,
				SelAddr:      0,
				D:            uint32(cfg.D),
				ResCells:     uint32(m.resCells),
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint32(unsafe.Sizeof(pcEmb)), 1, 1, 1)
			e.vkCtx.CmdBarrierCompute(cb)
		}
		for _, stoch := range []bool{false, true} {
			if stoch && !m.stochReady() {
				continue
			}
			cbPrepArr := &m.cbPrepAndPop
			cbGPUArr := &m.cbDraftGPU
			if stoch {
				cbPrepArr = &m.cbPrepAndPopStoch
				cbGPUArr = &m.cbDraftGPUStoch
			}
			for popBT := 0; popBT < len(cbPrepArr); popBT++ {
				cb := cbPrepArr[popBT]
				if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					return err
				}
				btAll := popBT + 1 // slots 0..popBT-1 = popToks, slot popBT = baseTok!
				// 1. RMSNorm all btAll residuals directly from pure-VRAM e.scR[0..popBT] -> m.scHidNormDev[0..popBT]
				pcRN := spirv.HCWriteNormBatchPushConst{
					RAddr: e.scR.BDA, XNAddr: m.scHidNormDev.BDA, NormWAddr: m.preFcNormHidGPU,
					PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
					ESPFlagAddr: e.scESPFlag.BDA,
					D:           uint32(cfg.D), HasPrev: 0, DoNorm: 1,
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint32(unsafe.Sizeof(pcRN)), 4, uint32(btAll), 1)
				// 2. Concurrently dequant+RMSNorm popToks[0..popBT-1] and baseTok (slot popBT) into m.scEmbDev[0..popBT]
				for i := 0; i < btAll; i++ {
					pcEmb := spirv.MTPEmbLookupNormPushConst{
						EmbRawAddr:   m.embTableBuf.BDA,
						LutAddr:      e.lutIQ4BDA,
						NormWAddr:    m.preFcNormEmbGPU,
						EmbOutAddr:   m.scEmbDev.BDA + uint64(i*cfg.D*4),
						PrevTop1Addr: m.scStepToks.BDA + uint64(i*4),
						PosBufAddr:   0,
						D:            uint32(cfg.D),
						ResCells:     uint32(m.resCells),
					}
					e.vkCtx.CmdBindDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint32(unsafe.Sizeof(pcEmb)), 1, 1, 1)
				}
				e.vkCtx.CmdBarrierCompute(cb)

				// 3. ONE fused batched pass for fcEmb, fcHid, MTPFuseR, HCRead, attnK, attnV, idxQKProj (+ attnQ on baseTok slot only!)
				e.cmdMatVecBatch(cb, m.fcEmb, m.scEmbDev.BDA, m.scEmbProj.BDA, btAll, 1.0, 0)
				e.cmdMatVecBatch(cb, m.fcHid, m.scHidNormDev.BDA, m.scHidProj.BDA, btAll*cfg.HC, 1.0, 0)
				e.vkCtx.CmdBarrierCompute(cb)
				for t := 0; t < btAll; t++ {
					pcFuse := spirv.ElemPushConst{
						AAddr: m.scEmbProj.BDA + uint64(t*cfg.D*4),
						BAddr: m.scHidProj.BDA + uint64(t*cfg.HCD*4),
						CAddr: e.scR.BDA + uint64(t*cfg.HCD*4),
						Count: uint32(cfg.D),
					}
					e.vkCtx.CmdBindDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
				}
				e.vkCtx.CmdBarrierCompute(cb)
				if e.mega != nil {
					e.cmdFusedHCRead(cb, btAll, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
				} else {
					e.recordHCReadBatch(cb, btAll, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
				}
				baseXOff := uint64(popBT * cfg.D * 4)
				qFullStride := uint64(cfg.NHead * cfg.HeadDim * 2 * 4)
				baseQFullBDA := e.scQFull.BDA + uint64(popBT)*qFullStride
				m.cmdMatVecT1(cb, m.attnQ, e.scX.BDA+baseXOff, baseQFullBDA)
				e.cmdMatVecBatch(cb, m.attnK, e.scX.BDA, e.scKCur.BDA, btAll, 1.0, 0)
				e.cmdMatVecBatch(cb, m.attnV, e.scX.BDA, e.scVCur.BDA, btAll, 1.0, 0)
				if popBT > 0 && m.idxQKProj.bda != 0 {
					e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.BDA, m.scIdxQK.BDA, popBT, 1.0, 0)
				}
				e.vkCtx.CmdBarrierCompute(cb)

				pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
					QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
					QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
					KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
					KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
					BasePos: 0xFFFFFFFF, ResidentCells: uint32(m.resCells), BasePosPtr: m.scPopPosBuf.BDA,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(btAll), 1)
				e.vkCtx.CmdBarrierCompute(cb)

				// 4. Step 0 QSA Attention on baseTok (slot popBT) + concurrent copy of scR[popBT]->scR[0] & scPrevInj[popBT]->[0]!
				if popBT > 0 {
					e.cmdCopyF32(cb, e.scR.BDA+uint64(popBT*cfg.HCD*4), e.scR.BDA, cfg.HCD)
					e.cmdCopyF32(cb, e.scPrevInj.BDA+uint64(popBT*cfg.HC*4), e.scPrevInj.BDA, cfg.HC)
				}
				m.recordStepPostQNormCBGatedEx(cb, baseQFullBDA, e.scSelIdent.BDA, 0, useGate, 0, false, stoch)
				if err := e.vkCtx.EndCmd(cb); err != nil {
					return err
				}
			}
			// cbDraftGPU[k] executes Steps 1 .. k+1 (total k+1 continuation steps after fused Step 0!)
			for k := 0; k < len(cbGPUArr); k++ {
				cb := cbGPUArr[k]
				if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					return err
				}
				if useGate {
					e.vkCtx.SetIndirectGate(m.scDraftCtrl, m.allocIndirectSlot)
				}
				for s := 0; s <= k; s++ {
					if useGate {
						e.vkCtx.CmdBarrierComputeIndirect(cb)
					} else {
						e.vkCtx.CmdBarrierCompute(cb)
					}
					recLoopDev(cb, uint64(s)*8)
					m.recordStepCBGatedEx(cb, 0xFFFFFFFF, m.scPosBuf.BDA, m.scEmbDev.BDA, m.scHidNormDev.BDA, true, e.scSelIdent.BDA, uint64(s+1)*8, useGate, uint32(s+1), s == k, stoch)
				}
				e.vkCtx.SetIndirectGate(nil, nil)
				if err := e.vkCtx.EndCmd(cb); err != nil {
					return err
				}
			}
		}
		// Issue #35: Pre-record 2K..1M 1-CB GPU-indexed MTP CBs (cbPrepAndPopLong + cbDraftGPULong)
		// using MTP's fixed 1.125 MiB 32K ring idxPoolS8Buf + fixed 20 KiB Score/GroupMax + GPU PoolTailS8 + GPU early-stop gate!
		m.cbLongReady = false
		if e.gpuDecodeIdxEnabled() && m.idxQKProj.bda != 0 && m.idxQNormGPU != 0 && m.idxKNormGPU != 0 &&
			m.idxPoolS8Buf != nil && m.scIdxScores != nil && m.scIdxGroupMax != nil &&
			m.scIdxTailK != nil && m.scIdxCurK != nil {
			ringB := uint32(m.resCells / cfg.CompressRatio)
			for _, stoch := range []bool{false, true} {
				if stoch && !m.stochReady() {
					continue
				}
				cbPrepLongArr := &m.cbPrepAndPopLong
				cbGPULongArr := &m.cbDraftGPULong
				if stoch {
					cbPrepLongArr = &m.cbPrepAndPopLongSt
					cbGPULongArr = &m.cbDraftGPULongSt
				}
				for popBT := 0; popBT < len(cbPrepLongArr); popBT++ {
					cb := cbPrepLongArr[popBT]
					if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
						return err
					}
					btAll := popBT + 1
					pcRN := spirv.HCWriteNormBatchPushConst{
						RAddr: e.scR.BDA, XNAddr: m.scHidNormDev.BDA, NormWAddr: m.preFcNormHidGPU,
						PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
						ESPFlagAddr: e.scESPFlag.BDA,
						D:           uint32(cfg.D), HasPrev: 0, DoNorm: 1,
					}
					e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint32(unsafe.Sizeof(pcRN)), 4, uint32(btAll), 1)
					for i := 0; i < btAll; i++ {
						pcEmb := spirv.MTPEmbLookupNormPushConst{
							EmbRawAddr:   m.embTableBuf.BDA,
							LutAddr:      e.lutIQ4BDA,
							NormWAddr:    m.preFcNormEmbGPU,
							EmbOutAddr:   m.scEmbDev.BDA + uint64(i*cfg.D*4),
							PrevTop1Addr: m.scStepToks.BDA + uint64(i*4),
							PosBufAddr:   0,
							D:            uint32(cfg.D),
							ResCells:     uint32(m.resCells),
						}
						e.vkCtx.CmdBindDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint32(unsafe.Sizeof(pcEmb)), 1, 1, 1)
					}
					e.vkCtx.CmdBarrierCompute(cb)

					e.cmdMatVecBatch(cb, m.fcEmb, m.scEmbDev.BDA, m.scEmbProj.BDA, btAll, 1.0, 0)
					e.cmdMatVecBatch(cb, m.fcHid, m.scHidNormDev.BDA, m.scHidProj.BDA, btAll*cfg.HC, 1.0, 0)
					e.vkCtx.CmdBarrierCompute(cb)
					for t := 0; t < btAll; t++ {
						pcFuse := spirv.ElemPushConst{
							AAddr: m.scEmbProj.BDA + uint64(t*cfg.D*4),
							BAddr: m.scHidProj.BDA + uint64(t*cfg.HCD*4),
							CAddr: e.scR.BDA + uint64(t*cfg.HCD*4),
							Count: uint32(cfg.D),
						}
						e.vkCtx.CmdBindDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
					}
					e.vkCtx.CmdBarrierCompute(cb)
					if e.mega != nil {
						e.cmdFusedHCRead(cb, btAll, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
					} else {
						e.recordHCReadBatch(cb, btAll, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
					}
					baseXOff := uint64(popBT * cfg.D * 4)
					qFullStride := uint64(cfg.NHead * cfg.HeadDim * 2 * 4)
					baseQFullBDA := e.scQFull.BDA + uint64(popBT)*qFullStride
					m.cmdMatVecT1(cb, m.attnQ, e.scX.BDA+baseXOff, baseQFullBDA)
					e.cmdMatVecBatch(cb, m.attnK, e.scX.BDA, e.scKCur.BDA, btAll, 1.0, 0)
					e.cmdMatVecBatch(cb, m.attnV, e.scX.BDA, e.scVCur.BDA, btAll, 1.0, 0)
					// Project idxQK for ALL btAll tokens into m.scIdxQK (for GPU PoolTailS8 + post-submit CPU recordIdxK)
					e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.BDA, m.scIdxQK.BDA, btAll, 1.0, 0)
					e.vkCtx.CmdBarrierCompute(cb)

					pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
						QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
						QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
						KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
						KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
						BasePos: 0xFFFFFFFF, ResidentCells: uint32(m.resCells), BasePosPtr: m.scPopPosBuf.BDA,
						RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
					}
					e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(btAll), 1)
					// Concurrently copy baseTok's 512 IdxQ floats into e.scDecIdxQDev, pack btAll IdxK rows -> scIdxCurK, and scR[popBT]->scR[0]!
					qkRowBytes := uint64((cfg.IdxHeads + 1) * cfg.IdxKeyDim * 4)
					kOffInRow := uint64(cfg.IdxHeads * cfg.IdxKeyDim * 4)
					baseIdxQBDA := m.scIdxQK.BDA + uint64(popBT)*qkRowBytes
					e.cmdCopyF32(cb, baseIdxQBDA, e.scDecIdxQDev.BDA, cfg.IdxHeads*cfg.IdxKeyDim)
					for i := 0; i < btAll; i++ {
						e.cmdCopyF32(cb, m.scIdxQK.BDA+uint64(i)*qkRowBytes+kOffInRow, m.scIdxCurK.BDA+uint64(i*cfg.IdxKeyDim*4), cfg.IdxKeyDim)
					}
					if popBT > 0 {
						e.cmdCopyF32(cb, e.scR.BDA+uint64(popBT*cfg.HCD*4), e.scR.BDA, cfg.HCD)
						e.cmdCopyF32(cb, e.scPrevInj.BDA+uint64(popBT*cfg.HC*4), e.scPrevInj.BDA, cfg.HC)
					}
					e.vkCtx.CmdBarrierCompute(cb)
					// Append any newly completed 4-token blocks from [popStartPos..mtpPos] into 32K ring idxPoolS8Buf on GPU!
					pcTail := spirv.QSADecodePoolTailPushConst{
						TailKAddr:       m.scIdxTailK.BDA,
						CurKAddr:        m.scIdxCurK.BDA,
						NormWAddr:       m.idxKNormGPU,
						DstS8Addr:       m.idxPoolS8Buf.BDA,
						RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
						LiveBasePosAddr: m.scPopPosBuf.BDA,
						T:               uint32(btAll),
						Eps:             float32(cfg.RMSNormEps),
						RoPEMScale:      e.ropeMScale,
						RingBlocks:      ringB,
					}
					e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxPoolTail, unsafe.Pointer(&pcTail), uint32(unsafe.Sizeof(pcTail)), uint32((btAll+3)/4+1), 1, 1)
					m.cmdMTPGPUIdx(cb, 0, m.scPosBuf.BDA)
					m.recordStepPostQNormCBGatedEx(cb, baseQFullBDA, e.scSel.BDA, 0, useGate, 0, false, stoch)
					if err := e.vkCtx.EndCmd(cb); err != nil {
						return err
					}
				}
				for k := 0; k < len(cbGPULongArr); k++ {
					cb := cbGPULongArr[k]
					if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
						return err
					}
					if useGate {
						e.vkCtx.SetIndirectGate(m.scDraftCtrl, m.allocIndirectSlot)
					}
					for s := 0; s <= k; s++ {
						if useGate {
							e.vkCtx.CmdBarrierComputeIndirect(cb)
						} else {
							e.vkCtx.CmdBarrierCompute(cb)
						}
						recLoopDev(cb, uint64(s)*8)
						m.recordStepCBGatedLongEx(cb, 0xFFFFFFFF, m.scPosBuf.BDA, m.scEmbDev.BDA, m.scHidNormDev.BDA, true, uint64(s+1)*8, useGate, uint32(s+1), s == k, stoch)
					}
					e.vkCtx.SetIndirectGate(nil, nil)
					if err := e.vkCtx.EndCmd(cb); err != nil {
						return err
					}
				}
			}
			m.cbLongReady = true
		}
		for k := 0; k < len(m.cbDraftContGPU); k++ {
			cb := m.cbDraftContGPU[k]
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				return err
			}
			for s := 0; s <= k; s++ {
				if s > 0 {
					e.vkCtx.CmdBarrierCompute(cb)
				}
				recLoopDev(cb, uint64(1+s)*8)
				m.recordStepCBEx(cb, 0xFFFFFFFF, m.scPosBuf.BDA, m.scEmbDev.BDA, m.scHidNormDev.BDA, true, e.scSelIdent.BDA, uint64(2+s)*8)
			}
			if err := e.vkCtx.EndCmd(cb); err != nil {
				return err
			}
		}
		if useGate {
			m.hDraftCfgU32[1] = uint32(len(m.indirectGrids))
			for i, g := range m.indirectGrids {
				off := 4 + i*3
				m.hDraftCfgU32[off] = g[0]
				m.hDraftCfgU32[off+1] = g[1]
				m.hDraftCfgU32[off+2] = g[2]
			}
		}
	}
	return nil
}

func (m *MTPDrafter) Close() {
	if m == nil {
		return
	}
	if m.eng != nil && m.eng.vkCtx != nil {
		for _, b := range m.weightBufs {
			m.eng.vkCtx.DestroyBuffer(b)
		}
		for _, b := range m.scratchAll {
			m.eng.vkCtx.DestroyBuffer(b)
		}
	}
	m.weightBufs = nil
	m.scratchAll = nil
	if m.f != nil {
		_ = m.f.Close()
		m.f = nil
	}
}

func (m *MTPDrafter) Reset() {
	if m == nil {
		return
	}
	m.kvPos = 0
	m.idxKRaw.Reset()
	m.idxPool = m.idxPool[:0]
	m.idxPoolS8 = m.idxPoolS8[:0]
	m.idxPoolSc = m.idxPoolSc[:0]
	m.idxPoolS8Synced = 0
	m.pendToks = m.pendToks[:0]
	m.pendR = m.pendR[:0]
	m.lastSelLen = 0
}

// Rollback truncates MTP's KV & Block Indexer state back to main-model position pos (MTP holds 0..pos-2).
func (m *MTPDrafter) Rollback(pos int) {
	m.RollbackWithTail(pos, nil)
}

// RollbackWithTail truncates MTP's KV & Block Indexer state back to main-model position pos,
// restoring the 0..3 unpooled raw K tail rows if provided from a PrefixCheckpoint.
func (m *MTPDrafter) RollbackWithTail(pos int, tail [][]float32) {
	if m == nil {
		return
	}
	mtpLen := pos - 1
	if mtpLen < 0 {
		mtpLen = 0
	}
	if m.kvPos > mtpLen {
		m.kvPos = mtpLen
	}
	poolLen := mtpLen / m.eng.Cfg.CompressRatio
	remStart := poolLen * m.eng.Cfg.CompressRatio
	if len(tail) > 0 {
		m.idxKRaw.ResetAt(remStart)
		for _, row := range tail {
			if row != nil {
				m.idxKRaw.Append(append([]float32(nil), row...))
			} else {
				m.idxKRaw.Append(nil)
			}
		}
	} else {
		m.idxKRaw.Truncate(mtpLen)
		m.idxKRaw.PrunePooled(mtpLen, m.eng.Cfg.CompressRatio, false)
	}
	poolFloats := poolLen * m.eng.Cfg.IdxKeyDim
	if len(m.idxPool) > poolFloats {
		m.idxPool = m.idxPool[:poolFloats]
	}
	if len(m.idxPoolS8) > poolFloats {
		m.idxPoolS8 = m.idxPoolS8[:poolFloats]
	}
	if len(m.idxPoolSc) > poolLen {
		m.idxPoolSc = m.idxPoolSc[:poolLen]
	}
	if m.idxPoolS8Synced > poolLen {
		m.idxPoolS8Synced = poolLen
	}
	m.pendToks = m.pendToks[:0]
	m.pendR = m.pendR[:0]
	m.lastSelLen = 0
}

// recordIdxK appends raw indexer K vectors from m.hIdxQK (offset 512 per token) at positions [startPos..startPos+bt-1].
func (m *MTPDrafter) recordIdxK(startPos, bt int) {
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	qDim := cfg.IdxHeads * kd // 512
	stride := qDim + kd       // 640
	for t := 0; t < bt; t++ {
		pos := startPos + t
		rawK := make([]float32, kd)
		copy(rawK, m.hIdxQK[t*stride+qDim:t*stride+stride])
		m.idxKRaw.Set(pos, rawK)
		if pos == 0 {
			rmsNormCPU(m.idxDead, rawK, m.idxKNorm, cfg.RMSNormEps)
			if m.eng.ropeMScale != 1.0 {
				for d := 0; d < cfg.RoPEDim; d++ {
					m.idxDead[d] *= m.eng.ropeMScale
				}
			}
		}
		nKV := pos + 1
		if nKV%cfg.CompressRatio == 0 {
			b := nKV/cfg.CompressRatio - 1
			var meanK [128]float32
			ok := true
			for j := 0; j < cfg.CompressRatio; j++ {
				src := m.idxKRaw.Get(b*cfg.CompressRatio + j)
				if len(src) < kd {
					ok = false
					break
				}
				for d := 0; d < kd; d++ {
					meanK[d] += src[d]
				}
			}
			if !ok {
				continue
			}
			invR := float32(1.0 / float64(cfg.CompressRatio))
			for d := 0; d < kd; d++ {
				meanK[d] *= invR
			}
			needLen := (b + 1) * kd
			if cap(m.idxPool) < needLen {
				newCap := cap(m.idxPool) * 2
				if newCap < needLen+1024*kd {
					newCap = needLen + 1024*kd
				}
				grown := make([]float32, needLen, newCap)
				copy(grown, m.idxPool)
				m.idxPool = grown
			} else if len(m.idxPool) < needLen {
				oldLen := len(m.idxPool)
				m.idxPool = m.idxPool[:needLen]
				clear(m.idxPool[oldLen:needLen])
			}
			dst := m.idxPool[b*kd : (b+1)*kd]
			rmsNormCPU(dst, meanK[:kd], m.idxKNorm, cfg.RMSNormEps)
			applyPartialRoPEYaRNCPU(dst, b*cfg.CompressRatio, cfg.RoPEDim, m.eng.ropeInvFreq[:], m.eng.ropeMScale)
		}
	}
	m.idxKRaw.PrunePooled(startPos+bt, cfg.CompressRatio, false)
}

// recordIdxKFlat ingests count contiguous [count, IdxKeyDim] raw indexer keys starting at startPos
// (from GPU-batched Prefill MTP population) and updates m.idxKRaw + flat m.idxPool in parallel.
func (m *MTPDrafter) recordIdxKFlat(startPos int, idxKFlat []float32, count int) {
	if m == nil || count <= 0 || len(m.idxKNorm) == 0 {
		return
	}
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	cr := cfg.CompressRatio
	endPos := startPos + count

	if startPos == 0 && count > 0 {
		rmsNormCPU(m.idxDead, idxKFlat[:kd], m.idxKNorm, cfg.RMSNormEps)
		if m.eng.ropeMScale != 1.0 {
			for d := 0; d < cfg.RoPEDim; d++ {
				m.idxDead[d] *= m.eng.ropeMScale
			}
		}
	}

	firstBlock := startPos / cr
	lastBlock := endPos/cr - 1

	// Store only unpooled boundary tokens (<= cr-1 head tokens if startPos%cr != 0, and <= cr-1 tail tokens)
	// into m.idxKRaw, instead of allocating & inserting all 16K tokens only to immediately prune them!
	headUnalignedEnd := startPos
	if startPos%cr != 0 {
		headUnalignedEnd = (firstBlock + 1) * cr
		if headUnalignedEnd > endPos {
			headUnalignedEnd = endPos
		}
		for pos := startPos; pos < headUnalignedEnd; pos++ {
			t := pos - startPos
			row := make([]float32, kd)
			copy(row, idxKFlat[t*kd:(t+1)*kd])
			m.idxKRaw.Set(pos, row)
		}
	}
	tailStart := (endPos / cr) * cr
	if tailStart < headUnalignedEnd {
		tailStart = headUnalignedEnd
	}
	for pos := tailStart; pos < endPos; pos++ {
		t := pos - startPos
		row := make([]float32, kd)
		copy(row, idxKFlat[t*kd:(t+1)*kd])
		m.idxKRaw.Set(pos, row)
	}

	if lastBlock >= firstBlock {
		needLen := (lastBlock + 1) * kd
		if cap(m.idxPool) < needLen {
			newCap := cap(m.idxPool) * 2
			if newCap < needLen {
				newCap = needLen
			}
			grown := make([]float32, needLen, newCap)
			copy(grown, m.idxPool)
			m.idxPool = grown
		} else if len(m.idxPool) < needLen {
			oldLen := len(m.idxPool)
			m.idxPool = m.idxPool[:needLen]
			clear(m.idxPool[oldLen:needLen])
		}
		invR := float32(1.0 / float64(cr))
		poolBlock := func(b int, meanK []float32) {
			clear(meanK[:kd])
			bStart := b * cr
			if bStart >= startPos && bStart+cr <= endPos {
				baseOff := (bStart - startPos) * kd
				for j := 0; j < cr; j++ {
					src := idxKFlat[baseOff+j*kd : baseOff+(j+1)*kd]
					for d := 0; d < kd; d++ {
						meanK[d] += src[d]
					}
				}
			} else {
				for j := 0; j < cr; j++ {
					src := m.idxKRaw.Get(bStart + j)
					if len(src) < kd {
						return
					}
					for d := 0; d < kd; d++ {
						meanK[d] += src[d]
					}
				}
			}
			for d := 0; d < kd; d++ {
				meanK[d] *= invR
			}
			dst := m.idxPool[b*kd : (b+1)*kd]
			rmsNormCPU(dst, meanK[:kd], m.idxKNorm, cfg.RMSNormEps)
			applyPartialRoPEYaRNCPU(dst, bStart, cfg.RoPEDim, m.eng.ropeInvFreq[:], m.eng.ropeMScale)
		}
		nBlks := lastBlock - firstBlock + 1
		if nBlks < 64 {
			var meanK [128]float32
			for b := firstBlock; b <= lastBlock; b++ {
				poolBlock(b, meanK[:])
			}
		} else {
			const nW = 12
			var wg sync.WaitGroup
			chunk := (nBlks + nW - 1) / nW
			for w := 0; w < nW; w++ {
				s := firstBlock + w*chunk
				if s > lastBlock {
					break
				}
				en := s + chunk - 1
				if en > lastBlock {
					en = lastBlock
				}
				wg.Add(1)
				go func(bs, be int) {
					defer wg.Done()
					var meanK [128]float32
					for b := bs; b <= be; b++ {
						poolBlock(b, meanK[:])
					}
				}(s, en)
			}
			wg.Wait()
		}
	}
	if m.eng.optInFast {
		m.syncIdxPoolS8(kd)
	}
	m.idxKRaw.PrunePooled(endPos, cr, true)
}

func (m *MTPDrafter) syncIdxPoolS8(kd int) {
	totalBlocks := len(m.idxPool) / kd
	curBlocks := len(m.idxPoolSc)
	if curBlocks > totalBlocks {
		m.idxPoolS8 = m.idxPoolS8[:totalBlocks*kd]
		m.idxPoolSc = m.idxPoolSc[:totalBlocks]
		return
	}
	if curBlocks == totalBlocks {
		return
	}
	needS8 := totalBlocks * kd
	if cap(m.idxPoolS8) < needS8 {
		newCap := cap(m.idxPoolS8) * 2
		if newCap < needS8+1024*kd {
			newCap = needS8 + 1024*kd
		}
		grown := make([]int8, needS8, newCap)
		copy(grown, m.idxPoolS8)
		m.idxPoolS8 = grown
	} else {
		m.idxPoolS8 = m.idxPoolS8[:needS8]
	}
	if cap(m.idxPoolSc) < totalBlocks {
		newCap := cap(m.idxPoolSc) * 2
		if newCap < totalBlocks+1024 {
			newCap = totalBlocks + 1024
		}
		grown := make([]float32, totalBlocks, newCap)
		copy(grown, m.idxPoolSc)
		m.idxPoolSc = grown
	} else {
		m.idxPoolSc = m.idxPoolSc[:totalBlocks]
	}
	cpuexec.QuantizeBlocksS8(m.idxPool[curBlocks*kd:], m.idxPoolS8[curBlocks*kd:], m.idxPoolSc[curBlocks:], totalBlocks-curBlocks, kd)
}

func (m *MTPDrafter) syncGPUIdxPoolS8(kd int) int {
	if m.idxPoolS8Buf == nil {
		return 0
	}
	totalBlocks := len(m.idxPool) / kd
	ringB := m.resCells / m.eng.Cfg.CompressRatio
	if ringB <= 0 || totalBlocks <= 0 {
		return 0
	}
	if m.idxPoolS8Synced > totalBlocks {
		m.idxPoolS8Synced = totalBlocks
	}
	cur := m.idxPoolS8Synced
	if cur < totalBlocks {
		m.syncIdxPoolS8(kd)
		// Only need to sync the latest ringB blocks if jump > ringB
		if totalBlocks-cur > ringB {
			cur = totalBlocks - ringB
		}
		for b := cur; b < totalBlocks; b++ {
			slot := b % ringB
			sBase := b * 128
			dBase := slot * 36
			srcU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&m.idxPoolS8[sBase])), 32)
			copy(m.hIdxPoolS8U32[dBase:dBase+32], srcU32)
			m.hIdxPoolS8F32[dBase+32] = m.idxPoolSc[b]
		}
		m.idxPoolS8Synced = totalBlocks
	}
	return totalBlocks
}

// EnqueueKV lazily queues committed (tokens, R_48) pairs for MTP KV cache population.
// Flushed automatically before Draft() runs, skipping redundant GPU work during WideSuffix bursts!
func (m *MTPDrafter) EnqueueKV(tokens []int32, rFlat []float32, startPos int) {
	if m == nil || len(tokens) == 0 {
		return
	}
	hcd := m.eng.Cfg.HCD
	if len(m.pendToks) == 0 {
		m.pendStartPos = startPos
	} else if m.pendStartPos+len(m.pendToks) != startPos {
		// Discontinuous position: flush existing queue first!
		_ = m.FlushPendingKV()
		m.pendStartPos = startPos
	}
	m.pendToks = append(m.pendToks, tokens...)
	m.pendR = append(m.pendR, rFlat[:len(tokens)*hcd]...)
}

// FlushPendingKV executes any lazily queued MTP KV updates in batched GPU submits.
func (m *MTPDrafter) FlushPendingKV() error {
	if m == nil || len(m.pendToks) == 0 {
		return nil
	}
	err := m.PopulateKVBatch(m.pendToks, m.pendR, m.pendStartPos)
	m.pendToks = m.pendToks[:0]
	m.pendR = m.pendR[:0]
	return err
}

// Step executes one 1-layer MTP forward pass given tokenID (e.g. x_{t+1}) and 4-stream hidden state R_in (e.g. R_48(x_t))
// at MTP KV position pos. When rIn == nil, reads GPU-resident e.scR directly in VRAM (ZERO PCIe roundtrip or CPU RMSNorm!).
// Returns (predictedTokenID, top1Prob, nextHiddenR_4streams, err).
func (m *MTPDrafter) Step(tokenID int32, rIn []float32, pos int, saveKV bool) (int32, float32, []float32, error) {
	return m.stepInternal(tokenID, rIn, pos, saveKV, false, 0)
}

func (m *MTPDrafter) stepInternal(tokenID int32, rIn []float32, pos int, saveKV bool, stochastic bool, stepIdx uint32) (int32, float32, []float32, error) {
	e := m.eng
	cfg := &e.Cfg
	gpuResR := (rIn == nil)

	// 1. Decode token embedding + RMSNorm(emb) into ReBAR; only RMSNorm rIn on CPU for step 0!
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	embOff := uint64(tokenID) * embRB
	var emb [2560]float32
	if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
		return 0, 0, nil, err
	}
	rmsNormCPU(m.hEmbIn[:cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
	if !gpuResR {
		for c := 0; c < cfg.HC; c++ {
			off := c * cfg.D
			rmsNormCPU(m.hHidIn[off:off+cfg.D], rIn[off:off+cfg.D], m.preFcNormHid[off:off+cfg.D], cfg.RMSNormEps)
		}
	}

	// Long-context path (pos > 2051): use MTP's trained Block Indexer (idxQKProj + idxQNorm/idxKNorm + ReLU Top-512)!
	useMTPIndexer := (pos+1) > (cfg.IdxTopK+cfg.CompressRatio-1) && m.idxQKProj.bda != 0 && len(m.idxPool)/cfg.IdxKeyDim >= cfg.IdxTopK/cfg.CompressRatio
	if useMTPIndexer {
		// Part 1: Fuse R + HC_Attn + attnQ/K/V + idxQKProj + QSANormRoPEKV
		e.hESPFlag[0] = 0
		if err := e.vkCtx.BeginCmd(m.cb, vk.CmdUsageOneTime); err != nil {
			return 0, 0, nil, err
		}
		hidInBDA := m.scHidIn.BDA
		if gpuResR {
			pcRN := spirv.HCWriteNormBatchPushConst{
				RAddr: e.scR.BDA, XNAddr: m.scHidNormDev.BDA, NormWAddr: m.preFcNormHidGPU,
				PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
				ESPFlagAddr: e.scESPFlag.BDA,
				D:           uint32(cfg.D), HasPrev: 0, DoNorm: 1,
			}
			e.vkCtx.CmdBindDispatch(m.cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint32(unsafe.Sizeof(pcRN)), 4, 1, 1)
			e.vkCtx.CmdBarrierCompute(m.cb)
			hidInBDA = m.scHidNormDev.BDA
		}
		e.cmdMatVecBatch(m.cb, m.fcEmb, m.scEmbIn.BDA, m.scEmbProj.BDA, 1, 1.0, 0)
		e.cmdMatVecBatch(m.cb, m.fcHid, hidInBDA, m.scHidProj.BDA, 4, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(m.cb)
		pcFuse := spirv.ElemPushConst{AAddr: m.scEmbProj.BDA, BAddr: m.scHidProj.BDA, CAddr: e.scR.BDA, Count: uint32(cfg.D)}
		e.vkCtx.CmdBindDispatch(m.cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
		e.vkCtx.CmdBarrierCompute(m.cb)
		if e.mega != nil {
			e.cmdFusedHCRead(m.cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
		} else {
			e.recordHCReadBatch(m.cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
		}
		m.cmdMatVecT1(m.cb, m.attnQ, e.scX.BDA, e.scQFull.BDA)
		e.cmdMatVecBatch(m.cb, m.attnK, e.scX.BDA, e.scKCur.BDA, 1, 1.0, 0)
		e.cmdMatVecBatch(m.cb, m.attnV, e.scX.BDA, e.scVCur.BDA, 1, 1.0, 0)
		e.cmdMatVecBatch(m.cb, m.idxQKProj, e.scX.BDA, m.scIdxQK.BDA, 1, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(m.cb)
		pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
			QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
			QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
			KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
			KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
			BasePos: uint32(pos), ResidentCells: uint32(m.resCells),
			RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
		}
		e.vkCtx.CmdBindDispatch(m.cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), 1, 1)

		// Issue #18 & #35 Fast Path: Fuse GPU Block Indexer (OpSDot Scorer + Multi-WG 0-ULP Top-K over 32K ring!)
		// directly into ONE CB for ALL 2K..1M contexts!
		kd := cfg.IdxKeyDim
		nKV := pos + 1
		nBlocksNeed := nKV / cfg.CompressRatio
		poolBlocks := len(m.idxPool) / kd
		useMTPGPUIdx := e.gpuDecodeIdxEnabled() && m.idxQNormGPU != 0 && m.idxPoolS8Buf != nil &&
			m.scIdxScores != nil && m.scIdxGroupMax != nil && poolBlocks >= nBlocksNeed
		if useMTPGPUIdx {
			m.syncGPUIdxPoolS8(kd)
			e.vkCtx.CmdBarrierCompute(m.cb)
			e.cmdCopyF32(m.cb, m.scIdxQK.BDA, e.scDecIdxQDev.BDA, cfg.IdxHeads*kd)
			e.vkCtx.CmdBarrierCompute(m.cb)
			m.cmdMTPGPUIdx(m.cb, pos, 0)
			m.recordStepPostQNormCBGatedEx(m.cb, e.scQFull.BDA, e.scSel.BDA, 0, false, stepIdx, true, stochastic)
			if err := e.vkCtx.EndCmd(m.cb); err != nil {
				return 0, 0, nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, m.cb); err != nil {
				return 0, 0, nil, err
			}
			if saveKV {
				m.recordIdxK(pos, 1)
				m.kvPos = pos + 1
			}
			m.lastSelLen = 0
			bestIdx := int(m.hTop1U32[0])
			topProb := m.hTop1F32[1]
			predTok := int32(bestIdx)
			if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
				predTok = m.draftVocabIDs[bestIdx]
			}
			return predTok, topProb, nil, nil
		}

		if err := e.vkCtx.EndCmd(m.cb); err != nil {
			return 0, 0, nil, err
		}
		if err := e.vkCtx.SubmitAndWait(0, m.cb); err != nil {
			return 0, 0, nil, err
		}
		if saveKV {
			m.recordIdxK(pos, 1)
			m.kvPos = pos + 1
		}
		// Score MTP pooled blocks via 12-core AVX2+FMA (restrict to resident ring window [pos-resCells+1 .. pos]!)
		var idxQBuf [8 * 128]float32
		idxQ := idxQBuf[:cfg.IdxHeads*kd]
		copy(idxQ, m.hIdxQK[:cfg.IdxHeads*kd])
		for ih := 0; ih < cfg.IdxHeads; ih++ {
			iq := idxQ[ih*kd : (ih+1)*kd]
			rmsNormCPU(iq, iq, m.idxQNorm, cfg.RMSNormEps)
			applyPartialRoPEYaRNCPU(iq, pos, cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
		}
		nBlocks := nKV / cfg.CompressRatio
		if poolBlocks := len(m.idxPool) / kd; nBlocks > poolBlocks {
			nBlocks = poolBlocks
		}
		minBlk := 0
		if pos+1 > m.resCells {
			minBlk = (pos + 1 - m.resCells + cfg.CompressRatio - 1) / cfg.CompressRatio
		}
		winBlocks := nBlocks - minBlk
		if cap(e.qsaScoreScratch) < winBlocks {
			e.qsaScoreScratch = make([]float32, winBlocks)
		}
		scoreBuf := e.qsaScoreScratch[:winBlocks]
		if winBlocks > 0 {
			if e.optInFast {
				m.syncIdxPoolS8(kd)
				e.cpuPool.ScoreQSABlocksS8(idxQ, m.idxPoolS8[minBlk*kd:nBlocks*kd], m.idxPoolSc[minBlk:nBlocks], scoreBuf, 1, cfg.IdxHeads, kd, winBlocks)
			} else {
				e.cpuPool.ScoreQSABlocks(idxQ, m.idxPool[minBlk*kd:nBlocks*kd], scoreBuf, 1, cfg.IdxHeads, kd, winBlocks)
			}
		}
		topB := cfg.IdxTopK / cfg.CompressRatio
		if topB > winBlocks {
			topB = winBlocks
		}
		var chosenBuf [512]int
		chosen := selectTopKBlocks(scoreBuf, minBlk, topB, chosenBuf[:0])
		idxCount := 0
		for _, b := range chosen {
			for j := 0; j < cfg.CompressRatio; j++ {
				e.hSel[idxCount] = uint32((b*cfg.CompressRatio + j) % m.resCells)
				idxCount++
			}
		}
		for p := nBlocks * cfg.CompressRatio; p <= pos; p++ {
			e.hSel[idxCount] = uint32(p % m.resCells)
			idxCount++
		}
		e.hWidths[0] = uint32(idxCount)
		m.lastSelLen = 0

		// Part 2: QSA Attention + Output + MoE + Draft Head + Argmax / Stochastic Top-K
		if err := e.vkCtx.BeginCmd(m.cb, vk.CmdUsageOneTime); err != nil {
			return 0, 0, nil, err
		}
		m.recordStepPostQNormCBGatedEx(m.cb, e.scQFull.BDA, e.scSel.BDA, 0, false, stepIdx, true, stochastic)
		if err := e.vkCtx.EndCmd(m.cb); err != nil {
			return 0, 0, nil, err
		}
		if err := e.vkCtx.SubmitAndWait(0, m.cb); err != nil {
			return 0, 0, nil, err
		}
		bestIdx := int(m.hTop1U32[0])
		topProb := m.hTop1F32[1]
		predTok := int32(bestIdx)
		if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
			predTok = m.draftVocabIDs[bestIdx]
		}
		return predTok, topProb, nil, nil
	}

	// Build MTP QSA selection list BEFORE GPU submit (O(1) incremental append on step>=1 when pos < IdxTopK!)
	nHist := m.kvPos
	if nHist > pos {
		nHist = pos
	}
	start := 0
	if nHist+1 > cfg.IdxTopK {
		start = (nHist + 1) - cfg.IdxTopK
	}
	if gpuResR && start == 0 && m.lastSelLen > 0 {
		idxCount := m.lastSelLen
		e.hSel[idxCount] = uint32(pos % m.resCells)
		idxCount++
		e.hWidths[0] = uint32(idxCount)
		m.lastSelLen = idxCount
	} else {
		idxCount := 0
		for p := start; p < nHist; p++ {
			e.hSel[idxCount] = uint32(p % m.resCells)
			idxCount++
		}
		for p := nHist; p <= pos; p++ {
			e.hSel[idxCount] = uint32(p % m.resCells)
			idxCount++
		}
		e.hWidths[0] = uint32(idxCount)
		m.lastSelLen = idxCount
	}
	if saveKV {
		m.kvPos = pos + 1
	}

	// FUSED SINGLE-SUBMIT MTP STEP: use pre-recorded SIMULTANEOUS_USE m.cbPre / m.cbPreNext when uninstrumented & greedy!
	e.hESPFlag[0] = 0
	if e.GPUProf == nil && !stochastic {
		m.hPosU32[0] = uint32(pos)
		cb := m.cbPre
		if gpuResR {
			cb = m.cbPreNext
		}
		if err := e.vkCtx.SubmitAndWait(0, cb); err != nil {
			return 0, 0, nil, err
		}
	} else {
		if err := e.vkCtx.BeginCmd(m.cb, vk.CmdUsageOneTime); err != nil {
			return 0, 0, nil, err
		}
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(m.cb, "Decode/MTP", -1)
		}
		hidInBDA := m.scHidIn.BDA
		if gpuResR {
			hidInBDA = m.scHidNormDev.BDA
		}
		m.recordStepCBGatedEx(m.cb, uint32(pos), 0, m.scEmbIn.BDA, hidInBDA, gpuResR, e.scSel.BDA, 0, false, stepIdx, true, stochastic)
		if e.GPUProf != nil {
			e.GPUProf.EndCB(m.cb)
		}
		if err := e.vkCtx.EndCmd(m.cb); err != nil {
			return 0, 0, nil, err
		}
		if err := e.vkCtx.SubmitAndWait(0, m.cb); err != nil {
			return 0, 0, nil, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
	}

	bestIdx := int(m.hTop1U32[0])
	topProb := m.hTop1F32[1]
	predTok := int32(bestIdx)
	if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
		predTok = m.draftVocabIDs[bestIdx]
	}
	return predTok, topProb, nil, nil
}

func (m *MTPDrafter) cmdMatVecT1(cb *vk.CommandBuffer, gt gpuTensor, xBDA, yBDA uint64) {
	e := m.eng
	if gt.typ == gguf.TypeQ4_0 && e.pipeMatVecQ4SoAT1 != nil {
		pcQ4 := spirv.MatVecPushConst{
			WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
			Rows: gt.rows, Cols: gt.cols, Scale: 1.0, Accum: 0,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeMatVecQ4SoAT1, unsafe.Pointer(&pcQ4), uint32(unsafe.Sizeof(pcQ4)), (gt.rows+7)/8, 1, 1)
		return
	}
	e.cmdMatVecBatch(cb, gt, xBDA, yBDA, 1, 1.0, 0)
}

func (m *MTPDrafter) recordStepCB(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, gpuResR bool, selBDA uint64, top1Off uint64) {
	hidInBDA := m.scHidIn.BDA
	if gpuResR {
		hidInBDA = m.scHidNormDev.BDA
	}
	m.recordStepCBEx(cb, basePos, basePosPtr, m.scEmbIn.BDA, hidInBDA, gpuResR, selBDA, top1Off)
}

func (m *MTPDrafter) recordStepCBEx(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, embInBDA, hidInBDA uint64, runHidNorm bool, selBDA uint64, top1Off uint64) {
	m.recordStepCBGated(cb, basePos, basePosPtr, embInBDA, hidInBDA, runHidNorm, selBDA, top1Off, false, 0, true)
}

func (m *MTPDrafter) recordStepCBGated(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, embInBDA, hidInBDA uint64, runHidNorm bool, selBDA uint64, top1Off uint64, gated bool, stepIdx uint32, isLast bool) {
	m.recordStepCBGatedEx(cb, basePos, basePosPtr, embInBDA, hidInBDA, runHidNorm, selBDA, top1Off, gated, stepIdx, isLast, false)
}

func (m *MTPDrafter) recordStepCBGatedEx(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, embInBDA, hidInBDA uint64, runHidNorm bool, selBDA uint64, top1Off uint64, gated bool, stepIdx uint32, isLast bool, stochastic bool) {
	e := m.eng
	cfg := &e.Cfg
	if runHidNorm {
		// Step >= 1: RMSNorm GPU-resident e.scR directly in GDDR6 VRAM (3 us, zero PCIe roundtrip or CPU RMSNorm!)
		pcRN := spirv.HCWriteNormBatchPushConst{
			RAddr: e.scR.BDA, XNAddr: m.scHidNormDev.BDA, NormWAddr: m.preFcNormHidGPU,
			PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
			ESPFlagAddr: e.scESPFlag.BDA,
			D:           uint32(cfg.D), HasPrev: 0, DoNorm: 1,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint32(unsafe.Sizeof(pcRN)), 4, 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
		hidInBDA = m.scHidNormDev.BDA
	}
	e.cmdMatVecBatch(cb, m.fcEmb, embInBDA, m.scEmbProj.BDA, 1, 1.0, 0)
	e.cmdMatVecBatch(cb, m.fcHid, hidInBDA, m.scHidProj.BDA, 4, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)
	pcFuse := spirv.ElemPushConst{AAddr: m.scEmbProj.BDA, BAddr: m.scHidProj.BDA, CAddr: e.scR.BDA, Count: uint32(cfg.D)}
	e.vkCtx.CmdBindDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if e.mega != nil {
		e.cmdFusedHCRead(cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
	} else {
		e.recordHCReadBatch(cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
	}
	m.cmdMatVecT1(cb, m.attnQ, e.scX.BDA, e.scQFull.BDA)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.BDA, e.scKCur.BDA, 1, 1.0, 0)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.BDA, e.scVCur.BDA, 1, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)

	pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
		KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
		BasePos: basePos, ResidentCells: uint32(m.resCells), BasePosPtr: basePosPtr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	m.recordStepPostQNormCBGatedEx(cb, e.scQFull.BDA, selBDA, top1Off, gated, stepIdx, isLast, stochastic)
}

// cmdMTPGPUIdx records MTP's 1-token GPU Block Indexer (NormQ+S8 -> OpSDot Scorer over 32K ring -> 16-WG 0-ULP Top-K)
// reading IdxQ[512] from e.scDecIdxQDev and writing selected ring cells into e.scSel / e.scWidths.
func (m *MTPDrafter) cmdMTPGPUIdx(cb *vk.CommandBuffer, pos int, liveBasePosBDA uint64) {
	e := m.eng
	cfg := &e.Cfg
	ringB := uint32(m.resCells / cfg.CompressRatio)
	nBlocks := uint32((pos + 1) / cfg.CompressRatio)

	qs8BDA := uint64(0)
	scorerQAddr := e.scDecIdxQDev.BDA
	if e.useSDotDecodeIdx && e.scDecIdxQS8 != nil {
		qs8BDA = e.scDecIdxQS8.BDA
		scorerQAddr = e.scDecIdxQS8.BDA
	}
	pcNQ := spirv.QSADecodeIdxNormQPushConst{
		QAddr:           e.scDecIdxQDev.BDA,
		NormWAddr:       m.idxQNormGPU,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		BasePos:         uint32(pos),
		T:               1,
		Eps:             float32(cfg.RMSNormEps),
		RoPEMScale:      e.ropeMScale,
		QS8Addr:         qs8BDA,
		HistZeroAddr:    e.scDecIdxHist.BDA,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	pcSc := spirv.QSADecodeScorerS8PushConst{
		IdxQAddr:        scorerQAddr,
		PoolS8Addr:      m.idxPoolS8Buf.BDA,
		ScoresAddr:      m.scIdxScores.BDA,
		GroupMaxAddr:    m.scIdxGroupMax.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		BasePos:         uint32(pos),
		T:               1,
		NBlocks:         nBlocks,
		GridStride:      64,
		RingBlocks:      ringB,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 64, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	pcMTK := spirv.QSADecodeTopKPushConst{
		ScoresAddr:      m.scIdxScores.BDA,
		GroupMaxAddr:    m.scIdxGroupMax.BDA,
		HistBufAddr:     e.scDecIdxHist.BDA,
		CandBufAddr:     e.scDecIdxCand.BDA,
		SelAddr:         e.scSel.BDA,
		WidthsAddr:      e.scWidths.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		BasePos:         uint32(pos),
		T:               1,
		NBlocks:         nBlocks,
		ResidentCells:   uint32(m.resCells),
		SelStride:       QSASelStride,
		TopKBlocks:      uint32(cfg.IdxTopK / cfg.CompressRatio),
		NumPartWGs:      16,
		CandCap:         decIdxCandCap,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKHist, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 16, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKFilter, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 16, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKFinish, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 1, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
}

func (m *MTPDrafter) recordStepCBGatedLong(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, embInBDA, hidInBDA uint64, runHidNorm bool, top1Off uint64, gated bool, stepIdx uint32, isLast bool) {
	m.recordStepCBGatedLongEx(cb, basePos, basePosPtr, embInBDA, hidInBDA, runHidNorm, top1Off, gated, stepIdx, isLast, false)
}

func (m *MTPDrafter) recordStepCBGatedLongEx(cb *vk.CommandBuffer, basePos uint32, basePosPtr uint64, embInBDA, hidInBDA uint64, runHidNorm bool, top1Off uint64, gated bool, stepIdx uint32, isLast bool, stochastic bool) {
	e := m.eng
	cfg := &e.Cfg
	if runHidNorm {
		pcRN := spirv.HCWriteNormBatchPushConst{
			RAddr: e.scR.BDA, XNAddr: m.scHidNormDev.BDA, NormWAddr: m.preFcNormHidGPU,
			PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
			ESPFlagAddr: e.scESPFlag.BDA,
			D:           uint32(cfg.D), HasPrev: 0, DoNorm: 1,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint32(unsafe.Sizeof(pcRN)), 4, 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
		hidInBDA = m.scHidNormDev.BDA
	}
	e.cmdMatVecBatch(cb, m.fcEmb, embInBDA, m.scEmbProj.BDA, 1, 1.0, 0)
	e.cmdMatVecBatch(cb, m.fcHid, hidInBDA, m.scHidProj.BDA, 4, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)
	pcFuse := spirv.ElemPushConst{AAddr: m.scEmbProj.BDA, BAddr: m.scHidProj.BDA, CAddr: e.scR.BDA, Count: uint32(cfg.D)}
	e.vkCtx.CmdBindDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if e.mega != nil {
		e.cmdFusedHCRead(cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
	} else {
		e.recordHCReadBatch(cb, 1, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
	}
	m.cmdMatVecT1(cb, m.attnQ, e.scX.BDA, e.scQFull.BDA)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.BDA, e.scKCur.BDA, 1, 1.0, 0)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.BDA, e.scVCur.BDA, 1, 1.0, 0)
	// Write IdxQK[640] directly to pure-VRAM e.scDecIdxQDev (preserves m.scIdxQK for post-submit recordIdxK!)
	e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.BDA, e.scDecIdxQDev.BDA, 1, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)

	pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
		KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
		BasePos: basePos, ResidentCells: uint32(m.resCells), BasePosPtr: basePosPtr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	m.cmdMTPGPUIdx(cb, 0, basePosPtr)
	m.recordStepPostQNormCBGatedEx(cb, e.scQFull.BDA, e.scSel.BDA, top1Off, gated, stepIdx, isLast, stochastic)
}

func (m *MTPDrafter) recordStepPostQNormCB(cb *vk.CommandBuffer, selBDA uint64, top1Off uint64) {
	m.recordStepPostQNormCBEx(cb, m.eng.scQFull.BDA, selBDA, top1Off)
}

func (m *MTPDrafter) recordStepPostQNormCBEx(cb *vk.CommandBuffer, qFullBDA, selBDA uint64, top1Off uint64) {
	m.recordStepPostQNormCBGated(cb, qFullBDA, selBDA, top1Off, false, 0, true)
}

func (m *MTPDrafter) recordStepPostQNormCBGated(cb *vk.CommandBuffer, qFullBDA, selBDA uint64, top1Off uint64, gated bool, stepIdx uint32, isLast bool) {
	m.recordStepPostQNormCBGatedEx(cb, qFullBDA, selBDA, top1Off, gated, stepIdx, isLast, false)
}

func (m *MTPDrafter) recordStepPostQNormCBGatedEx(cb *vk.CommandBuffer, qFullBDA, selBDA uint64, top1Off uint64, gated bool, stepIdx uint32, isLast bool, stochastic bool) {
	e := m.eng
	cfg := &e.Cfg
	pcAttn := spirv.QSAAttentionBatchPushConst{
		QFullAddr:  qFullBDA,
		KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
		KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
		SelAddr: selBDA, WidthsAddr: e.scWidths.BDA, OutAddr: e.scQSAOut.BDA,
		SelStride: QSASelStride,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeQSAAttnBatch, unsafe.Pointer(&pcAttn), uint32(unsafe.Sizeof(pcAttn)), uint32(cfg.NHead), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	m.cmdMatVecT1(cb, m.attnOutput, e.scQSAOut.BDA, e.scPrevOut.BDA)
	e.vkCtx.CmdBarrierCompute(cb)

	if e.mega != nil {
		e.cmdFusedHCRead(cb, 1, m.hcFFNNorm, m.hcFFNDown, m.hcFFNUp, m.hcFFNInject, true, 1, false, false, false, -1)
	} else {
		e.recordHCReadBatch(cb, 1, m.hcFFNNorm, m.hcFFNDown, m.hcFFNUp, m.hcFFNInject, true, 1, false, -1)
	}
	e.cmdMatVecBatch(cb, m.ffnGateInp, e.scX.BDA, e.scRouter.BDA, 1, 1.0, 0)
	if e.mega != nil && e.mega.pipeShGateUp[0] != nil && m.ffnGateShexp.typ == gguf.TypeQ8_0 && m.ffnUpShexp.typ == gguf.TypeQ8_0 {
		pcSh := spirv.DecodeSharedGateUpPushConst{
			XAddr:        e.scX.BDA,
			WShGateAddr:  m.ffnGateShexp.bda,
			WShUpAddr:    m.ffnUpShexp.bda,
			ShHidOutAddr: e.scShHid.BDA,
		}
		e.vkCtx.CmdBindDispatch(cb, e.mega.pipeShGateUp[0], unsafe.Pointer(&pcSh), uint32(unsafe.Sizeof(pcSh)), uint32(cfg.SharedFFNDim/4), 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
	} else {
		e.cmdMatVecBatch(cb, m.ffnGateShexp, e.scX.BDA, e.scShGate.BDA, 1, 1.0, 0)
		e.cmdMatVecBatch(cb, m.ffnUpShexp, e.scX.BDA, e.scShUp.BDA, 1, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(cb)

		pcShSwi := spirv.ElemPushConst{AAddr: e.scShGate.BDA, BAddr: e.scShUp.BDA, CAddr: e.scShHid.BDA, Count: uint32(cfg.SharedFFNDim)}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint32(unsafe.Sizeof(pcShSwi)), uint32((cfg.SharedFFNDim+63)/64), 1, 1)
	}

	// GPU Top-10 Router + SharedGate sigmoid -> populates e.scHitPlan & e.scHitRange directly in VRAM!
	pcRoute := spirv.MTPRouterTop10PushConst{
		RouterAddr: e.scRouter.BDA, XAddr: e.scX.BDA, ShGateWAddr: m.shGateWGPU,
		PlanAddr: e.scHitPlan.BDA, RangesAddr: e.scHitRange.BDA,
		ExpGateUpBDA: m.expGateUpBDA, ExpDownBDA: m.expDownBDA,
		ExpGUStride: m.expGUStride, ExpUpOff: m.expUpOff, ExpDnStride: m.expDnStride,
		D: uint32(cfg.D),
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeMTPRouter, unsafe.Pointer(&pcRoute), uint32(unsafe.Sizeof(pcRoute)), 1, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	// MoE Experts (Q2_0 / IQ4_NL / Q8_0) + Shared Down + Output HC + Narrowed Q6_K Draft Head + Parallel 64-WG ArgmaxTop1Prob!
	e.cmdMatVecBatch(cb, m.ffnDownShexp, e.scShHid.BDA, e.scPrevOut.BDA, 1, 1.0, 0)
	var guLut, dnLut uint64
	if m.expGateUpType == gguf.TypeIQ4_NL {
		guLut = e.lutIQ4BDA
	}
	if m.expDownType == gguf.TypeIQ4_NL {
		dnLut = e.lutIQ4BDA
	}
	pcGU := spirv.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.BDA, RangesAddr: e.scHitRange.BDA,
		XAddr: e.scX.BDA, OutAddr: e.scExpHid.BDA,
		LutAddr:   guLut,
		TotalHits: 10, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
	}
	e.vkCtx.CmdBindDispatch(cb, e.batchGateUpPipes[m.expGateUpType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), uint32(cfg.ExpertFFNDim/4), 10, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	pcDn := spirv.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.BDA, RangesAddr: e.scHitRange.BDA,
		XAddr: e.scExpHid.BDA, OutAddr: e.scPrevOut.BDA,
		LutAddr:   dnLut,
		TotalHits: 1, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
	}
	e.vkCtx.CmdBindDispatch(cb, e.batchDownPipes[m.expDownType], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), uint32(cfg.D/16), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if e.mega != nil {
		e.cmdFusedHCRead(cb, 1, m.outHCNorm, m.outHCDown, m.outHCUp, gpuTensor{}, false, 1, false, false, false, -1)
	} else {
		e.recordHCReadBatch(cb, 1, m.outHCNorm, m.outHCDown, m.outHCUp, gpuTensor{}, false, 1, false, -1)
	}
	// Notice: e.scR ALREADY holds the flushed post-MoE 4-stream residual in pure DEVICE_LOCAL VRAM for step>=1!
	if m.draftHeadQ4 && e.pipeMatVecQ4SoAT1 != nil {
		pcQ4 := spirv.MatVecPushConst{
			WAddr: m.draftHead.bda, XAddr: e.scX.BDA, YAddr: m.scLogits.BDA,
			Rows: m.draftHead.rows, Cols: m.draftHead.cols, Scale: 1.0, Accum: 0,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeMatVecQ4SoAT1, unsafe.Pointer(&pcQ4), uint32(unsafe.Sizeof(pcQ4)), (m.draftHead.rows+7)/8, 1, 1)
	} else {
		e.cmdMatVecBatch(cb, m.draftHead, e.scX.BDA, m.scLogits.BDA, 1, 1.0, 0)
	}
	e.vkCtx.CmdBarrierCompute(cb)

	if stochastic && m.stochReady() {
		pcS1 := spirv.GPUSamplePushConst{
			LogitsAddr: m.scLogits.BDA,
			PartAddr:   m.scTopKPart.BDA,
			ParamAddr:  m.scMTPSampParam.BDA,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSampleTopKS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), spirv.GPUSampleStage1WGs, 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		var vmapBDA, ctrlBDA, cfgBDA, hdrBDA uint64
		if m.draftVocabBuf != nil {
			vmapBDA = m.draftVocabBuf.BDA
		}
		if gated && m.scDraftCtrl != nil && m.scDraftCfg != nil {
			ctrlBDA = m.scDraftCtrl.BDA
			cfgBDA = m.scDraftCfg.BDA
			hdrBDA = m.scTop1Out.BDA + 56
		}
		var isLastU32 uint32
		if isLast {
			isLastU32 = 1
		}
		pcS2 := spirv.MTPSampleGatePushConst{
			PartAddr:     m.scTopKPart.BDA,
			ParamAddr:    m.scMTPSampParam.BDA,
			VocabMapAddr: vmapBDA,
			OutAddr:      m.scTop1Out.BDA + top1Off,
			OutHdrAddr:   hdrBDA,
			DistOutAddr:  m.scDraftDist.BDA + uint64(stepIdx)*spirv.DraftDistStepBytes,
			CtrlAddr:     ctrlBDA,
			CfgAddr:      cfgBDA,
			StepIdx:      stepIdx,
			IsLast:       isLastU32,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeMTPSampleS2Gate, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), 1, 1, 1)
		return
	}

	pcArg1 := spirv.ArgmaxTop1ProbPushConst{
		LogitsAddr: m.scLogits.BDA,
		OutAddr:    m.scArgmaxPart.BDA,
		Count:      m.draftHead.rows,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint32(unsafe.Sizeof(pcArg1)), 64, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	if gated && m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil {
		var isLastU32 uint32
		if isLast {
			isLastU32 = 1
		}
		pcGate := spirv.ArgmaxTop1GatePushConst{
			PartAddr:   m.scArgmaxPart.BDA,
			OutAddr:    m.scTop1Out.BDA + top1Off,
			OutHdrAddr: m.scTop1Out.BDA + 56,
			CtrlAddr:   m.scDraftCtrl.BDA,
			CfgAddr:    m.scDraftCfg.BDA,
			StepIdx:    stepIdx,
			IsLast:     isLastU32,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S2Gate, unsafe.Pointer(&pcGate), uint32(unsafe.Sizeof(pcGate)), 1, 1, 1)
	} else {
		pcArg2 := spirv.ArgmaxTop1ProbPushConst{
			LogitsAddr: m.scArgmaxPart.BDA,
			OutAddr:    m.scTop1Out.BDA + top1Off,
			Count:      64,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint32(unsafe.Sizeof(pcArg2)), 1, 1, 1)
	}
}

// PopulateKV populates MTP's 1-layer QSA KV cache at position pos for (tokenID, rIn) without running MoE or lm_head!
func (m *MTPDrafter) PopulateKV(tokenID int32, rIn []float32, pos int) error {
	return m.PopulateKVBatch([]int32{tokenID}, rIn, pos)
}

// PopulateKVBatch populates MTP's 1-layer QSA KV cache for n tokens [startPos .. startPos+n-1] in batched GPU submits!
// Skips attnQ (63 MB BF16) since only K/V caches are written!
func (m *MTPDrafter) PopulateKVBatch(tokens []int32, rFlat []float32, startPos int) error {
	if m == nil || len(tokens) == 0 {
		return nil
	}
	e := m.eng
	cfg := &e.Cfg
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	var emb [2560]float32

	for off := 0; off < len(tokens); off += MaxBatchT {
		bt := len(tokens) - off
		if bt > MaxBatchT {
			bt = MaxBatchT
		}
		for t := 0; t < bt; t++ {
			embOff := uint64(tokens[off+t]) * embRB
			if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
				return err
			}
			rmsNormCPU(m.hEmbIn[t*cfg.D:(t+1)*cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
			rSrc := rFlat[(off+t)*cfg.HCD : (off+t+1)*cfg.HCD]
			for c := 0; c < cfg.HC; c++ {
				cOff := c * cfg.D
				dstOff := t*cfg.HCD + cOff
				rmsNormCPU(m.hHidIn[dstOff:dstOff+cfg.D], rSrc[cOff:cOff+cfg.D], m.preFcNormHid[cOff:cOff+cfg.D], cfg.RMSNormEps)
			}
		}

		e.hESPFlag[0] = 0
		if err := e.vkCtx.BeginCmd(m.cb, vk.CmdUsageOneTime); err != nil {
			return err
		}
		e.cmdMatVecBatch(m.cb, m.fcEmb, m.scEmbIn.BDA, m.scEmbProj.BDA, bt, 1.0, 0)
		// fcHid projects each stream independently (4*bt vectors of size D)
		e.cmdMatVecBatch(m.cb, m.fcHid, m.scHidIn.BDA, m.scHidProj.BDA, bt*cfg.HC, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(m.cb)
		for t := 0; t < bt; t++ {
			pcFuse := spirv.ElemPushConst{
				AAddr: m.scEmbProj.BDA + uint64(t*cfg.D*4),
				BAddr: m.scHidProj.BDA + uint64(t*cfg.HCD*4),
				CAddr: e.scR.BDA + uint64(t*cfg.HCD*4),
				Count: uint32(cfg.D),
			}
			e.vkCtx.CmdBindDispatch(m.cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
		}
		e.vkCtx.CmdBarrierCompute(m.cb)
		if e.mega != nil {
			e.cmdFusedHCRead(m.cb, bt, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
		} else {
			e.recordHCReadBatch(m.cb, bt, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
		}
		// Skip m.attnQ (63 MB BF16): only K, V, and idxQKProj (3.2 MB) are needed to populate KV & Block Indexer!
		e.cmdMatVecBatch(m.cb, m.attnK, e.scX.BDA, e.scKCur.BDA, bt, 1.0, 0)
		e.cmdMatVecBatch(m.cb, m.attnV, e.scX.BDA, e.scVCur.BDA, bt, 1.0, 0)
		if m.idxQKProj.bda != 0 {
			e.cmdMatVecBatch(m.cb, m.idxQKProj, e.scX.BDA, m.scIdxQK.BDA, bt, 1.0, 0)
		}
		e.vkCtx.CmdBarrierCompute(m.cb)
		pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
			QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
			QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
			KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
			KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
			BasePos: uint32(startPos + off), ResidentCells: uint32(m.resCells),
			RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
		}
		e.vkCtx.CmdBindDispatch(m.cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1)
		if err := e.vkCtx.EndCmd(m.cb); err != nil {
			return err
		}
		if err := e.vkCtx.SubmitAndWait(0, m.cb); err != nil {
			return err
		}
		if m.idxQKProj.bda != 0 {
			m.recordIdxK(startPos+off, bt)
		}
		m.kvPos = startPos + off + bt
	}
	return nil
}

// recordPopulateKVCB records MTP KV population for bt tokens [startPos .. startPos+bt-1] into m.cb using input slot offset slotOff.
// When slotOff > 0, inputs are completely disjoint from slot 0 (used by MTP.Draft), enabling zero-sync Queue-0 FIFO chaining!
func (m *MTPDrafter) recordPopulateKVCB(tokens []int32, rFlat []float32, startPos int, slotOff int, addEndBarrier bool) error {
	e := m.eng
	cfg := &e.Cfg
	bt := len(tokens)
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	var emb [2560]float32
	for t := 0; t < bt; t++ {
		embOff := uint64(tokens[t]) * embRB
		if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
			return err
		}
		rmsNormCPU(m.hEmbIn[(slotOff+t)*cfg.D:(slotOff+t+1)*cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
		rSrc := rFlat[t*cfg.HCD : (t+1)*cfg.HCD]
		for c := 0; c < cfg.HC; c++ {
			cOff := c * cfg.D
			dstOff := (slotOff+t)*cfg.HCD + cOff
			rmsNormCPU(m.hHidIn[dstOff:dstOff+cfg.D], rSrc[cOff:cOff+cfg.D], m.preFcNormHid[cOff:cOff+cfg.D], cfg.RMSNormEps)
		}
	}

	e.hESPFlag[0] = 0
	if err := e.vkCtx.BeginCmd(m.cb, vk.CmdUsageOneTime); err != nil {
		return err
	}
	embInBDA := m.scEmbIn.BDA + uint64(slotOff*cfg.D*4)
	hidInBDA := m.scHidIn.BDA + uint64(slotOff*cfg.HCD*4)
	e.cmdMatVecBatch(m.cb, m.fcEmb, embInBDA, m.scEmbProj.BDA, bt, 1.0, 0)
	e.cmdMatVecBatch(m.cb, m.fcHid, hidInBDA, m.scHidProj.BDA, bt*cfg.HC, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(m.cb)
	for t := 0; t < bt; t++ {
		pcFuse := spirv.ElemPushConst{
			AAddr: m.scEmbProj.BDA + uint64(t*cfg.D*4),
			BAddr: m.scHidProj.BDA + uint64(t*cfg.HCD*4),
			CAddr: e.scR.BDA + uint64(t*cfg.HCD*4),
			Count: uint32(cfg.D),
		}
		e.vkCtx.CmdBindDispatch(m.cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint32(unsafe.Sizeof(pcFuse)), uint32((cfg.HCD+127)/128), 1, 1)
	}
	e.vkCtx.CmdBarrierCompute(m.cb)
	if e.mega != nil {
		e.cmdFusedHCRead(m.cb, bt, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, false, false, -1)
	} else {
		e.recordHCReadBatch(m.cb, bt, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, m.hcAttnInject, true, 0, false, -1)
	}
	e.cmdMatVecBatch(m.cb, m.attnK, e.scX.BDA, e.scKCur.BDA, bt, 1.0, 0)
	e.cmdMatVecBatch(m.cb, m.attnV, e.scX.BDA, e.scVCur.BDA, bt, 1.0, 0)
	if m.idxQKProj.bda != 0 {
		e.cmdMatVecBatch(m.cb, m.idxQKProj, e.scX.BDA, m.scIdxQK.BDA, bt, 1.0, 0)
	}
	e.vkCtx.CmdBarrierCompute(m.cb)
	pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.BDA, VCacheAddr: m.vCache.BDA,
		KScaleAddr: m.kScale.BDA, VScaleAddr: m.vScale.BDA,
		BasePos: uint32(startPos), ResidentCells: uint32(m.resCells),
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA, RoPEMScale: e.ropeMScale,
	}
	e.vkCtx.CmdBindDispatch(m.cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1)
	if addEndBarrier {
		e.vkCtx.CmdBarrierCompute(m.cb)
	}
	return e.vkCtx.EndCmd(m.cb)
}

// DraftFromGPUR executes 100% GPU-resident MTP KV prep + multi-step draft directly from e.scR[0..popBT] in VRAM
// (ZERO CPU IQ4_XS dequant, ZERO CPU RMSNorm, ZERO PCIe input copy, ZERO dynamic CB recording!).
// Falls back transparently to Draft() whenever a token lies outside draftVocabIDs or GPUProf/long-context is active.
func (m *MTPDrafter) DraftFromGPUR(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32) ([]int32, error) {
	return m.DraftFromGPURWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, nil)
}

// DraftFromGPURWithSampling executes 100% GPU-resident MTP KV prep + multi-step draft.
// When samp != nil and effective temperature > 0, uses full-distribution stochastic drafting
// (writing exact DraftDistStep per step to m.scDraftDist for lossless Leviathan/Chen verification).
func (m *MTPDrafter) DraftFromGPURWithSampling(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32, samp *MTPDraftSampling) ([]int32, error) {
	if m == nil || maxSpec <= 0 {
		return nil, nil
	}
	m.lastDraftDistSteps = 0
	useStoch := m.prepareMTPSampParam(samp)
	e := m.eng
	cfg := &e.Cfg
	popBT := len(m.pendToks)
	isShortMTP := mtpPos+maxSpec <= cfg.IdxTopK && mtpPos+maxSpec <= m.resCells
	isLongMTP1CB := !isShortMTP && m.cbLongReady && e.gpuDecodeIdxEnabled() &&
		(len(m.idxPool)/cfg.IdxKeyDim) >= cfg.IdxTopK/cfg.CompressRatio &&
		(len(m.idxPool)/cfg.IdxKeyDim) >= (mtpPos-popBT)/cfg.CompressRatio
	if e.GPUProf == nil && m.embTableBuf != nil && len(m.draftIDMap) > 0 && e.pipeMTPEmbNorm != nil && e.scSelIdent != nil &&
		popBT < len(m.cbPrepAndPop) && maxSpec <= len(m.cbDraftGPU) &&
		(isShortMTP || isLongMTP1CB) &&
		baseTok >= 0 && int(baseTok) < len(m.draftIDMap) && m.draftIDMap[baseTok] >= 0 {
		allInMap := true
		for t := 0; t < popBT; t++ {
			tok := m.pendToks[t]
			if tok < 0 || int(tok) >= len(m.draftIDMap) || m.draftIDMap[tok] < 0 {
				allInMap = false
				break
			}
		}
		if allInMap {
			for t := 0; t < popBT; t++ {
				m.hStepToksU32[t] = uint32(m.draftIDMap[m.pendToks[t]])
			}
			m.hStepToksU32[popBT] = uint32(m.draftIDMap[baseTok])
			popStartPos := mtpPos - popBT
			if popBT > 0 {
				popStartPos = m.pendStartPos
				m.pendToks = m.pendToks[:0]
				m.pendR = m.pendR[:0]
			}
			if isLongMTP1CB {
				m.syncGPUIdxPoolS8(cfg.IdxKeyDim)
				kd := cfg.IdxKeyDim
				rem := popStartPos & 3
				tailStart := popStartPos - rem
				for r := 0; r < rem; r++ {
					row := m.idxKRaw.Get(tailStart + r)
					if row != nil {
						copy(m.hIdxTailK[r*kd:(r+1)*kd], row)
					} else {
						clear(m.hIdxTailK[r*kd : (r+1)*kd])
					}
				}
			}
			m.hPopPosU32[0] = uint32(popStartPos)
			m.hPosU32[0] = uint32(mtpPos)
			e.hWidths[0] = uint32(mtpPos + 1)
			e.hESPFlag[0] = 0
			m.kvPos = mtpPos + 1
			m.lastSelLen = 0

			mapTok := func(bestIdx int) int32 {
				if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
					return m.draftVocabIDs[bestIdx]
				}
				return int32(bestIdx)
			}
			submitSteps := func(totalSteps int) error {
				prepCB := m.cbPrepAndPop[popBT]
				var draftCB *vk.CommandBuffer
				if totalSteps > 1 {
					draftCB = m.cbDraftGPU[totalSteps-2]
				}
				if useStoch {
					prepCB = m.cbPrepAndPopStoch[popBT]
					if totalSteps > 1 {
						draftCB = m.cbDraftGPUStoch[totalSteps-2]
					}
				}
				if isLongMTP1CB {
					if useStoch {
						prepCB = m.cbPrepAndPopLongSt[popBT]
						if totalSteps > 1 {
							draftCB = m.cbDraftGPULongSt[totalSteps-2]
						}
					} else {
						prepCB = m.cbPrepAndPopLong[popBT]
						if totalSteps > 1 {
							draftCB = m.cbDraftGPULong[totalSteps-2]
						}
					}
				}
				if totalSteps <= 1 {
					if err := e.vkCtx.SubmitAndWait(0, prepCB); err != nil {
						return err
					}
				} else {
					if err := e.vkCtx.SubmitPairAndWait(0, prepCB, draftCB); err != nil {
						return err
					}
				}
				if isLongMTP1CB {
					m.recordIdxK(popStartPos, popBT+1)
					// GPU pipeDecIdxPoolTail already wrote the newly pooled blocks into m.idxPoolS8Buf!
					m.idxPoolS8Synced = len(m.idxPool) / cfg.IdxKeyDim
				} else if popBT > 0 && m.idxQKProj.bda != 0 {
					m.recordIdxK(popStartPos, popBT)
				}
				return nil
			}

			force2Stage := !useStoch && !isLongMTP1CB && os.Getenv("SINFERENCE_MTP_2STAGE") == "1" && maxSpec >= 4 && os.Getenv("SINFERENCE_MTP_1CB") != "1"
			forceLegacy1CB := os.Getenv("SINFERENCE_MTP_1CB") == "1"
			useGPUGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil && !force2Stage && !forceLegacy1CB

			if force2Stage {
				if m.hDraftCfgF32 != nil {
					m.hDraftCfgF32[0] = 0.0
				}
				if err := submitSteps(2); err != nil {
					return nil, err
				}
				drafts := make([]int32, 0, maxSpec)
				cumProb := float32(1.0)
				for s := 0; s < 2; s++ {
					pred := mapTok(int(m.hTop1U32[2*s]))
					prob := m.hTop1F32[2*s+1]
					cumProb *= prob
					drafts = append(drafts, pred)
					if cumProb < minCumProb {
						m.lastActiveSteps = len(drafts)
						m.lastGPUExecSteps = 2
						return drafts, nil
					}
				}
				rem := maxSpec - 2
				if err := e.vkCtx.SubmitAndWait(0, m.cbDraftContGPU[rem-1]); err != nil {
					return drafts, err
				}
				for s := 2; s < maxSpec; s++ {
					pred := mapTok(int(m.hTop1U32[2*s]))
					prob := m.hTop1F32[2*s+1]
					cumProb *= prob
					drafts = append(drafts, pred)
					if cumProb < minCumProb {
						break
					}
				}
				m.lastActiveSteps = len(drafts)
				m.lastGPUExecSteps = maxSpec
				return drafts, nil
			}

			if useGPUGate {
				m.hDraftCfgF32[0] = minCumProb
				if err := submitSteps(maxSpec); err != nil {
					return nil, err
				}
				active := int(m.hTop1U32[14])
				if active < 1 {
					active = 1
				} else if active > maxSpec {
					active = maxSpec
				}
				m.lastActiveSteps = active
				m.lastGPUExecSteps = active
				if useStoch {
					m.lastDraftDistSteps = active
				}
				drafts := make([]int32, active)
				for s := 0; s < active; s++ {
					drafts[s] = mapTok(int(m.hTop1U32[2*s]))
				}
				return drafts, nil
			}

			if m.hDraftCfgF32 != nil {
				m.hDraftCfgF32[0] = 0.0
			}
			if err := submitSteps(maxSpec); err != nil {
				return nil, err
			}
			drafts := make([]int32, 0, maxSpec)
			cumProb := float32(1.0)
			for s := 0; s < maxSpec; s++ {
				pred := mapTok(int(m.hTop1U32[2*s]))
				prob := m.hTop1F32[2*s+1]
				cumProb *= prob
				drafts = append(drafts, pred)
				if !useStoch && cumProb < minCumProb {
					break
				}
			}
			m.lastActiveSteps = len(drafts)
			m.lastGPUExecSteps = maxSpec
			if useStoch {
				m.lastDraftDistSteps = len(drafts)
			}
			return drafts, nil
		}
	}
	return m.DraftWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, samp)
}

// Draft proposes up to maxSpec (default 4) draft tokens starting from (baseTok, baseR) at mtpPos (mainPos - 1),
// stopping early when cumulative MTP probability drops below minCumProb (default 0.20 per Section 6.2 #5).
func (m *MTPDrafter) Draft(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32) ([]int32, error) {
	return m.DraftWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, nil)
}

// DraftWithSampling proposes up to maxSpec draft tokens with optional full-distribution stochastic sampling.
func (m *MTPDrafter) DraftWithSampling(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32, samp *MTPDraftSampling) ([]int32, error) {
	if m == nil || maxSpec <= 0 {
		return nil, nil
	}
	m.lastDraftDistSteps = 0
	useStoch := m.prepareMTPSampParam(samp)
	e := m.eng
	cfg := &e.Cfg
	// Phase 20/22 Fast Path: GPU-loopback multi-step MTP CB + ZERO-SYNC chained pending KV flush!
	if e.GPUProf == nil && m.embTableBuf != nil && e.pipeMTPEmbNorm != nil && e.scSelIdent != nil &&
		maxSpec <= len(m.cbDraft) && mtpPos+maxSpec <= cfg.IdxTopK && mtpPos+maxSpec <= m.resCells {
		var chainedPop bool
		var popStartPos, popBT int
		if len(m.pendToks) > 0 {
			if len(m.pendToks) <= MaxBatchT-1 {
				popStartPos = m.pendStartPos
				popBT = len(m.pendToks)
				if err := m.recordPopulateKVCB(m.pendToks, m.pendR, popStartPos, 1, true); err != nil {
					return nil, err
				}
				m.pendToks = m.pendToks[:0]
				m.pendR = m.pendR[:0]
				chainedPop = true
			} else {
				if err := m.FlushPendingKV(); err != nil {
					return nil, err
				}
			}
		}

		embRB, _ := e.tokenEmbdInfo.RowBytes()
		embOff := uint64(baseTok) * embRB
		var emb [2560]float32
		if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
			return nil, err
		}
		rmsNormCPU(m.hEmbIn[:cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
		for c := 0; c < cfg.HC; c++ {
			off := c * cfg.D
			rmsNormCPU(m.hHidIn[off:off+cfg.D], baseR[off:off+cfg.D], m.preFcNormHid[off:off+cfg.D], cfg.RMSNormEps)
		}
		m.hPosU32[0] = uint32(mtpPos)
		e.hWidths[0] = uint32(mtpPos + 1)
		e.hESPFlag[0] = 0
		m.kvPos = mtpPos + 1
		m.lastSelLen = 0

		mapTok := func(bestIdx int) int32 {
			if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
				return m.draftVocabIDs[bestIdx]
			}
			return int32(bestIdx)
		}
		submitDraft := func(cb *vk.CommandBuffer) error {
			if chainedPop {
				chainedPop = false
				if err := e.vkCtx.SubmitPairAndWait(0, m.cb, cb); err != nil {
					return err
				}
				if m.idxQKProj.bda != 0 {
					m.recordIdxK(popStartPos, popBT)
				}
				return nil
			}
			return e.vkCtx.SubmitAndWait(0, cb)
		}
		draftCBFor := func(steps int) *vk.CommandBuffer {
			if useStoch {
				return m.cbDraftStoch[steps-1]
			}
			return m.cbDraft[steps-1]
		}

		force2Stage := !useStoch && os.Getenv("SINFERENCE_MTP_2STAGE") == "1" && maxSpec >= 4 && os.Getenv("SINFERENCE_MTP_1CB") != "1"
		forceLegacy1CB := os.Getenv("SINFERENCE_MTP_1CB") == "1"
		useGPUGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil && !force2Stage && !forceLegacy1CB

		if force2Stage {
			if m.hDraftCfgF32 != nil {
				m.hDraftCfgF32[0] = 0.0
			}
			if err := submitDraft(m.cbDraft[1]); err != nil {
				return nil, err
			}
			drafts := make([]int32, 0, maxSpec)
			cumProb := float32(1.0)
			for s := 0; s < 2; s++ {
				pred := mapTok(int(m.hTop1U32[2*s]))
				prob := m.hTop1F32[2*s+1]
				cumProb *= prob
				drafts = append(drafts, pred)
				if cumProb < minCumProb {
					m.lastActiveSteps = len(drafts)
					m.lastGPUExecSteps = 2
					return drafts, nil
				}
			}
			rem := maxSpec - 2
			if err := e.vkCtx.SubmitAndWait(0, m.cbDraftCont[rem-1]); err != nil {
				return drafts, err
			}
			for s := 2; s < maxSpec; s++ {
				pred := mapTok(int(m.hTop1U32[2*s]))
				prob := m.hTop1F32[2*s+1]
				cumProb *= prob
				drafts = append(drafts, pred)
				if cumProb < minCumProb {
					break
				}
			}
			m.lastActiveSteps = len(drafts)
			m.lastGPUExecSteps = maxSpec
			return drafts, nil
		}

		if useGPUGate {
			m.hDraftCfgF32[0] = minCumProb
			if err := submitDraft(draftCBFor(maxSpec)); err != nil {
				return nil, err
			}
			active := int(m.hTop1U32[14])
			if active < 1 {
				active = 1
			} else if active > maxSpec {
				active = maxSpec
			}
			m.lastActiveSteps = active
			m.lastGPUExecSteps = active
			if useStoch {
				m.lastDraftDistSteps = active
			}
			drafts := make([]int32, active)
			for s := 0; s < active; s++ {
				drafts[s] = mapTok(int(m.hTop1U32[2*s]))
			}
			return drafts, nil
		}

		if m.hDraftCfgF32 != nil {
			m.hDraftCfgF32[0] = 0.0
		}
		if err := submitDraft(draftCBFor(maxSpec)); err != nil {
			return nil, err
		}
		drafts := make([]int32, 0, maxSpec)
		cumProb := float32(1.0)
		for s := 0; s < maxSpec; s++ {
			pred := mapTok(int(m.hTop1U32[2*s]))
			prob := m.hTop1F32[2*s+1]
			cumProb *= prob
			drafts = append(drafts, pred)
			if !useStoch && cumProb < minCumProb {
				break
			}
		}
		m.lastActiveSteps = len(drafts)
		m.lastGPUExecSteps = maxSpec
		if useStoch {
			m.lastDraftDistSteps = len(drafts)
		}
		return drafts, nil
	}

	if len(m.pendToks) > 0 {
		if err := m.FlushPendingKV(); err != nil {
			return nil, err
		}
	}

	var drafts []int32
	curTok := baseTok
	curR := baseR
	cumProb := float32(1.0)
	curThink := samp != nil && samp.InThinking
	for step := 0; step < maxSpec; step++ {
		if useStoch {
			if curThink {
				m.hMTPSampParam.Flags |= spirv.GPUSampleFlagInThinking
			} else {
				m.hMTPSampParam.Flags &^= spirv.GPUSampleFlagInThinking
			}
		}
		pred, prob, nextR, err := m.stepInternal(curTok, curR, mtpPos+step, step == 0, useStoch, uint32(step))
		if err != nil {
			if useStoch {
				m.lastDraftDistSteps = len(drafts)
			}
			return drafts, err
		}
		cumProb *= prob
		drafts = append(drafts, pred)
		curThink = UpdateThinkingState(curThink, pred)
		if !useStoch && cumProb < minCumProb {
			break
		}
		curTok = pred
		curR = nextR
	}
	m.lastActiveSteps = len(drafts)
	m.lastGPUExecSteps = len(drafts)
	if useStoch {
		m.lastDraftDistSteps = len(drafts)
	}
	return drafts, nil
}
