package engine

import (
	"sync"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

const (
	MTPDefaultSpec = 3    // Optimal balanced draft depth for both Greedy & Non-Greedy (override via -mtp-spec)
	MTPDefaultCum  = 0.15 // GPU 0-WG indirect early-stop threshold (trims low-confidence tail steps with zero CPU sync)
)

// MTPDraftSampling specifies stochastic sampling parameters for full-distribution
// Leviathan/Chen speculative drafting on GPU.
type MTPDraftSampling struct {
	Params     SamplingParams
	InThinking bool
	StartPos   uint64
}

// MTPDrafter runs the 1-layer Qwen3.8-Flash-Next Q2_0 MTP draft model + narrowed draft head on GPU.
type MTPDrafter struct {
	eng *Engine
	f   *gguf.File

	weightBufs []*hsa.Buffer
	scratchAll []*hsa.Buffer

	preFcNormEmb    []float32
	preFcNormEmbGPU uint64
	preFcNormHid    []float32
	preFcNormHidGPU uint64
	embTableBuf     *hsa.Buffer
	fcEmb           gpuTensor
	fcHid           gpuTensor

	hcAttnNorm   uint64
	hcAttnDown   gpuTensor
	hcAttnUp     gpuTensor
	hcAttnInject gpuTensor

	attnQ       gpuTensor
	attnK       gpuTensor
	attnV       gpuTensor
	attnOutput  gpuTensor
	attnQNorm   uint64
	attnKNorm   uint64
	idxQKProj   gpuTensor
	idxQNorm    []float32
	idxKNorm    []float32
	idxQNormGPU uint64
	idxKNormGPU uint64

	hcFFNNorm   uint64
	hcFFNDown   gpuTensor
	hcFFNUp     gpuTensor
	hcFFNInject gpuTensor

	ffnGateInp      gpuTensor
	ffnGateInpShexp []float32
	shGateWGPU      uint64
	ffnGateShexp    gpuTensor
	ffnUpShexp      gpuTensor
	ffnDownShexp    gpuTensor

	expGateUpType gguf.TensorType
	expDownType   gguf.TensorType
	expGateUpBDA  uint64
	expDownBDA    uint64
	expGateBytes  uint64
	expUpOff      uint64
	expGUStride   uint64
	expDnStride   uint64

	outHCNorm uint64
	outHCDown gpuTensor
	outHCUp   gpuTensor

	draftVocabIDs []int32
	draftIDMap    []int32
	draftVocabBuf *hsa.Buffer
	draftHead     gpuTensor
	draftHeadQ4   bool

	resCells        int
	kvPos           int
	kCache          *hsa.Buffer
	vCache          *hsa.Buffer
	kScale          *hsa.Buffer
	vScale          *hsa.Buffer
	idxKRaw         idxRawTail
	idxPool         []float32
	idxPoolS8       []int8
	idxPoolSc       []float32
	idxDead         []float32
	idxPoolS8Buf    *hsa.Buffer
	hIdxPoolS8U32   []uint32
	hIdxPoolS8F32   []float32
	idxPoolS8Synced int
	scIdxScores     *hsa.Buffer
	scIdxGroupMax   *hsa.Buffer
	scIdxTailK      *hsa.Buffer
	hIdxTailK       []float32
	scIdxCurK       *hsa.Buffer
	cbLongReady     bool
	scIdxQK         *hsa.Buffer
	hIdxQK          []float32

	scEmbIn            *hsa.Buffer
	hEmbIn             []float32
	scEmbDev           *hsa.Buffer
	scEmbProj          *hsa.Buffer
	scHidIn            *hsa.Buffer
	hHidIn             []float32
	scHidNormDev       *hsa.Buffer
	scHidProj          *hsa.Buffer
	scLogits           *hsa.Buffer
	scArgmaxPart       *hsa.Buffer
	scTopKPart         *hsa.Buffer
	scMTPSampParam     *hsa.Buffer
	hMTPSampParam      *isa.GPUSampleParam
	scDraftDist        *hsa.Buffer
	hDraftDist         *[MaxBatchT]isa.DraftDistStep
	scTop1Out          *hsa.Buffer
	hTop1U32           []uint32
	hTop1F32           []float32
	scPosBuf           *hsa.Buffer
	hPosU32            []uint32
	scPopPosBuf        *hsa.Buffer
	hPopPosU32         []uint32
	scStepToks         *hsa.Buffer
	hStepToksU32       []uint32
	scDraftCtrl        *hsa.Buffer
	scDraftCfg         *hsa.Buffer
	hDraftCfgU32       []uint32
	hDraftCfgF32       []float32
	indirectGrids      [][3]uint32
	lastActiveSteps    int
	lastGPUExecSteps   int
	lastDraftDistSteps int
	cb                 *hsa.PM4Recorder
	cbPre              *hsa.PM4Recorder
	cbPreNext          *hsa.PM4Recorder
	cbDraft            [7]*hsa.PM4Recorder
	cbDraftCont        [5]*hsa.PM4Recorder
	cbPrepAndPop       [7]*hsa.PM4Recorder
	cbDraftGPU         [7]*hsa.PM4Recorder
	cbPrepAndPopLong   [7]*hsa.PM4Recorder
	cbDraftGPULong     [7]*hsa.PM4Recorder
	cbDraftContGPU     [5]*hsa.PM4Recorder
	cbDraftStoch       [7]*hsa.PM4Recorder
	cbPrepAndPopStoch  [7]*hsa.PM4Recorder
	cbDraftGPUStoch    [7]*hsa.PM4Recorder
	cbPrepAndPopLongSt [7]*hsa.PM4Recorder
	cbDraftGPULongSt   [7]*hsa.PM4Recorder

	pendToks     []int32
	pendR        []float32
	pendStartPos int
	lastSelLen   int
}

func (m *MTPDrafter) Close() {
	if m == nil {
		return
	}
	if m.eng != nil && m.eng.hsaCtx != nil {
		for _, b := range m.weightBufs {
			b.Free()
		}
		for _, b := range m.scratchAll {
			b.Free()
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

// Rollback truncates MTP's KV & Block Indexer state back to main-model position pos.
func (m *MTPDrafter) Rollback(pos int) {
	m.RollbackWithTail(pos, nil)
}

// RollbackWithTail truncates MTP's KV & Block Indexer state back to main-model position pos.
func (m *MTPDrafter) RollbackWithTail(pos int, tail [][]float32) {
	if m == nil {
		return
	}
	mtpLen := max(pos-1, 0)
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

func (m *MTPDrafter) ensureIdxPoolLen(needLen, extra int) {
	if cap(m.idxPool) < needLen {
		grown := make([]float32, needLen, max(cap(m.idxPool)*2, needLen+extra))
		copy(grown, m.idxPool)
		m.idxPool = grown
		return
	}
	if len(m.idxPool) < needLen {
		oldLen := len(m.idxPool)
		m.idxPool = m.idxPool[:needLen]
		clear(m.idxPool[oldLen:needLen])
	}
}

func (m *MTPDrafter) updateIdxDead(rawK []float32) {
	cfg := &m.eng.Cfg
	rmsNormCPU(m.idxDead, rawK, m.idxKNorm, cfg.RMSNormEps)
	if m.eng.ropeMScale != 1.0 {
		for d := range cfg.RoPEDim {
			m.idxDead[d] *= m.eng.ropeMScale
		}
	}
}

func (m *MTPDrafter) poolIdxKBlock(b int) {
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	var meanK [128]float32
	for j := range cfg.CompressRatio {
		src := m.idxKRaw.Get(b*cfg.CompressRatio + j)
		if len(src) < kd {
			return
		}
		for d := range kd {
			meanK[d] += src[d]
		}
	}
	invR := float32(1.0 / float64(cfg.CompressRatio))
	for d := range kd {
		meanK[d] *= invR
	}
	m.ensureIdxPoolLen((b+1)*kd, 1024*kd)
	dst := m.idxPool[b*kd : (b+1)*kd]
	rmsNormCPU(dst, meanK[:kd], m.idxKNorm, cfg.RMSNormEps)
	applyPartialRoPEYaRNCPU(dst, b*cfg.CompressRatio, cfg.RoPEDim, m.eng.ropeInvFreq[:], m.eng.ropeMScale)
}

func (m *MTPDrafter) recordIdxK(startPos, bt int) {
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	qDim := cfg.IdxHeads * kd
	stride := qDim + kd
	for t := range bt {
		pos := startPos + t
		rawK := make([]float32, kd)
		copy(rawK, m.hIdxQK[t*stride+qDim:t*stride+stride])
		m.idxKRaw.Set(pos, rawK)
		if pos == 0 {
			m.updateIdxDead(rawK)
		}
		if nKV := pos + 1; nKV%cfg.CompressRatio == 0 {
			m.poolIdxKBlock(nKV/cfg.CompressRatio - 1)
		}
	}
	m.idxKRaw.PrunePooled(startPos+bt, cfg.CompressRatio, false)
}

func (m *MTPDrafter) storeIdxKBoundary(startPos, endPos, firstBlock, kd, cr int, idxKFlat []float32) {
	headUnalignedEnd := startPos
	if startPos%cr != 0 {
		headUnalignedEnd = min((firstBlock+1)*cr, endPos)
		for pos := startPos; pos < headUnalignedEnd; pos++ {
			t := pos - startPos
			row := make([]float32, kd)
			copy(row, idxKFlat[t*kd:(t+1)*kd])
			m.idxKRaw.Set(pos, row)
		}
	}
	tailStart := max((endPos/cr)*cr, headUnalignedEnd)
	for pos := tailStart; pos < endPos; pos++ {
		t := pos - startPos
		row := make([]float32, kd)
		copy(row, idxKFlat[t*kd:(t+1)*kd])
		m.idxKRaw.Set(pos, row)
	}
}

func (m *MTPDrafter) poolIdxKFlatBlock(b, startPos, endPos int, idxKFlat []float32, meanK []float32) {
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	cr := cfg.CompressRatio
	clear(meanK[:kd])
	bStart := b * cr
	if bStart >= startPos && bStart+cr <= endPos {
		baseOff := (bStart - startPos) * kd
		for j := range cr {
			src := idxKFlat[baseOff+j*kd : baseOff+(j+1)*kd]
			for d := range kd {
				meanK[d] += src[d]
			}
		}
	} else {
		for j := range cr {
			src := m.idxKRaw.Get(bStart + j)
			if len(src) < kd {
				return
			}
			for d := range kd {
				meanK[d] += src[d]
			}
		}
	}
	invR := float32(1.0 / float64(cr))
	for d := range kd {
		meanK[d] *= invR
	}
	dst := m.idxPool[b*kd : (b+1)*kd]
	rmsNormCPU(dst, meanK[:kd], m.idxKNorm, cfg.RMSNormEps)
	applyPartialRoPEYaRNCPU(dst, bStart, cfg.RoPEDim, m.eng.ropeInvFreq[:], m.eng.ropeMScale)
}

func (m *MTPDrafter) poolIdxKFlatRange(firstBlock, lastBlock, startPos, endPos int, idxKFlat []float32) {
	nBlks := lastBlock - firstBlock + 1
	if nBlks < 64 {
		var meanK [128]float32
		for b := firstBlock; b <= lastBlock; b++ {
			m.poolIdxKFlatBlock(b, startPos, endPos, idxKFlat, meanK[:])
		}
		return
	}
	const nW = 12
	var wg sync.WaitGroup
	chunk := (nBlks + nW - 1) / nW
	for w := range nW {
		s := firstBlock + w*chunk
		if s > lastBlock {
			break
		}
		en := min(s+chunk-1, lastBlock)
		wg.Go(func() {
			var meanK [128]float32
			for b := s; b <= en; b++ {
				m.poolIdxKFlatBlock(b, startPos, endPos, idxKFlat, meanK[:])
			}
		})
	}
	wg.Wait()
}

func (m *MTPDrafter) recordIdxKFlat(startPos int, idxKFlat []float32, count int) {
	if m == nil || count <= 0 || len(m.idxKNorm) == 0 {
		return
	}
	cfg := &m.eng.Cfg
	kd := cfg.IdxKeyDim
	cr := cfg.CompressRatio
	endPos := startPos + count
	if startPos == 0 {
		m.updateIdxDead(idxKFlat[:kd])
	}
	firstBlock := startPos / cr
	lastBlock := endPos/cr - 1
	m.storeIdxKBoundary(startPos, endPos, firstBlock, kd, cr, idxKFlat)
	if lastBlock >= firstBlock {
		m.ensureIdxPoolLen((lastBlock+1)*kd, 0)
		m.poolIdxKFlatRange(firstBlock, lastBlock, startPos, endPos, idxKFlat)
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
		grown := make([]int8, needS8, max(cap(m.idxPoolS8)*2, needS8+1024*kd))
		copy(grown, m.idxPoolS8)
		m.idxPoolS8 = grown
	} else {
		m.idxPoolS8 = m.idxPoolS8[:needS8]
	}
	if cap(m.idxPoolSc) < totalBlocks {
		grown := make([]float32, totalBlocks, max(cap(m.idxPoolSc)*2, totalBlocks+1024))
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
func (m *MTPDrafter) EnqueueKV(tokens []int32, rFlat []float32, startPos int) {
	if m == nil || len(tokens) == 0 {
		return
	}
	hcd := m.eng.Cfg.HCD
	if len(m.pendToks) == 0 {
		m.pendStartPos = startPos
	} else if m.pendStartPos+len(m.pendToks) != startPos {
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
