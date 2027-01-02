package engine

import (
	"os"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (m *MTPDrafter) mapDraftTok(bestIdx int) int32 {
	if len(m.draftVocabIDs) > 0 && bestIdx < len(m.draftVocabIDs) {
		return m.draftVocabIDs[bestIdx]
	}
	return int32(bestIdx)
}

func (m *MTPDrafter) prepareStepInputs(tokenID int32, rIn []float32) error {
	e := m.eng
	cfg := &e.Cfg
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	embOff := uint64(tokenID) * embRB
	var emb [2560]float32
	if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
		return err
	}
	rmsNormCPU(m.hEmbIn[:cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
	if rIn != nil {
		for c := range cfg.HC {
			off := c * cfg.D
			rmsNormCPU(m.hHidIn[off:off+cfg.D], rIn[off:off+cfg.D], m.preFcNormHid[off:off+cfg.D], cfg.RMSNormEps)
		}
	}
	return nil
}

// Step executes one 1-layer MTP forward pass given tokenID and hidden state R_in at MTP KV position pos.
func (m *MTPDrafter) Step(tokenID int32, rIn []float32, pos int, saveKV bool) (int32, float32, []float32, error) {
	return m.stepInternal(tokenID, rIn, pos, saveKV, false, 0)
}

func (m *MTPDrafter) recordIndexedStepFront(pos int, gpuResR bool) {
	e := m.eng
	cfg := &e.Cfg
	e.hESPFlag[0] = 0
	e.hsaCtx.BeginCmd(m.cb)
	hidInBDA := m.scHidIn.Addr
	if gpuResR {
		pcRN := isa.HCWriteNormBatchPushConst{
			RAddr: e.scR.Addr, XNAddr: m.scHidNormDev.Addr, NormWAddr: m.preFcNormHidGPU,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: 0, DoNorm: 1,
		}
		_ = e.hsaCtx.RecordDispatch(m.cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint64(uint32(unsafe.Sizeof(pcRN))), hsa.D3(4, 1, 1))
		e.hsaCtx.RecordBarrierCompute(m.cb)
		hidInBDA = m.scHidNormDev.Addr
	}
	e.cmdMatVecBatch(m.cb, m.fcEmb, m.scEmbIn.Addr, m.scEmbProj.Addr, 1)
	e.cmdMatVecBatch(m.cb, m.fcHid, hidInBDA, m.scHidProj.Addr, 4)
	e.hsaCtx.RecordBarrierCompute(m.cb)
	pcFuse := isa.ElemPushConst{AAddr: m.scEmbProj.Addr, BAddr: m.scHidProj.Addr, CAddr: e.scR.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(m.cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), hsa.D3(uint32((cfg.HCD+127)/128), 1, 1))
	e.hsaCtx.RecordBarrierCompute(m.cb)
	if e.mega != nil {
		e.cmdFusedHCRead(m.cb, fusedHCReadArgs{T: 1, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, espLayer: -1})
	} else {
		e.recordHCReadBatch(m.cb, hcReadBatchArgs{T: 1, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, hasPrev: 0, addCPUMiss: false, espLayer: -1})
	}
	m.cmdMatVecT1(m.cb, m.attnQ, e.scX.Addr, e.scQFull.Addr)
	e.cmdMatVecBatch(m.cb, m.attnK, e.scX.Addr, e.scKCur.Addr, 1)
	e.cmdMatVecBatch(m.cb, m.attnV, e.scX.Addr, e.scVCur.Addr, 1)
	e.cmdMatVecBatch(m.cb, m.idxQKProj, e.scX.Addr, m.scIdxQK.Addr, 1)
	e.hsaCtx.RecordBarrierCompute(m.cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: uint32(pos), ResidentCells: uint32(m.resCells),
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(m.cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), 1, 1))
}

func (m *MTPDrafter) selectMTPCPUIdx(pos int) {
	e := m.eng
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	var idxQBuf [8 * 128]float32
	idxQ := idxQBuf[:cfg.IdxHeads*kd]
	copy(idxQ, m.hIdxQK[:cfg.IdxHeads*kd])
	for ih := range cfg.IdxHeads {
		iq := idxQ[ih*kd : (ih+1)*kd]
		rmsNormCPU(iq, iq, m.idxQNorm, cfg.RMSNormEps)
		applyPartialRoPEYaRNCPU(iq, pos, cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
	}
	nBlocks := min((pos+1)/cfg.CompressRatio, len(m.idxPool)/kd)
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
		dims := cpuexec.QSAIndexDims{BatchT: 1, NHeads: cfg.IdxHeads, KeyDim: kd, NBlocks: winBlocks}
		if e.optInFast {
			m.syncIdxPoolS8(kd)
			e.cpuPool.ScoreQSABlocksS8(idxQ, m.idxPoolS8[minBlk*kd:nBlocks*kd], m.idxPoolSc[minBlk:nBlocks], scoreBuf, dims)
		} else {
			e.cpuPool.ScoreQSABlocks(idxQ, m.idxPool[minBlk*kd:nBlocks*kd], scoreBuf, dims)
		}
	}
	var chosenBuf [512]int
	chosen := selectTopKBlocks(scoreBuf, minBlk, min(cfg.IdxTopK/cfg.CompressRatio, winBlocks), chosenBuf[:0])
	idxCount := 0
	for _, b := range chosen {
		for j := range cfg.CompressRatio {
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
}

func (m *MTPDrafter) stepInternalIndexed(pos int, gpuResR, saveKV, stochastic bool, stepIdx uint32) (int32, float32, []float32, error) {
	e := m.eng
	cfg := &e.Cfg
	m.recordIndexedStepFront(pos, gpuResR)
	kd := cfg.IdxKeyDim
	nBlocksNeed := (pos + 1) / cfg.CompressRatio
	useMTPGPUIdx := e.gpuDecodeIdxEnabled() && m.idxQNormGPU != 0 && m.idxPoolS8Buf != nil &&
		m.scIdxScores != nil && m.scIdxGroupMax != nil && len(m.idxPool)/kd >= nBlocksNeed
	if useMTPGPUIdx {
		m.syncGPUIdxPoolS8(kd)
		e.hsaCtx.RecordBarrierCompute(m.cb)
		e.cmdCopyF32(m.cb, m.scIdxQK.Addr, e.scDecIdxQDev.Addr, cfg.IdxHeads*kd)
		e.hsaCtx.RecordBarrierCompute(m.cb)
		m.cmdMTPGPUIdx(m.cb, pos, 0)
		m.recordStepPostQNormCBGatedEx(m.cb, mtpPostQNormArgs{qFullBDA: e.scQFull.Addr, selBDA: e.scSel.Addr, stepIdx: stepIdx, isLast: true, stochastic: stochastic})
		if err := e.hsaCtx.EndCmd(m.cb); err != nil {
			return 0, 0, nil, err
		}
		if err := e.hsaCtx.SubmitAndWait(0, m.cb); err != nil {
			return 0, 0, nil, err
		}
		if saveKV {
			m.recordIdxK(pos, 1)
			m.kvPos = pos + 1
		}
		m.lastSelLen = 0
		return m.mapDraftTok(int(m.hTop1U32[0])), m.hTop1F32[1], nil, nil
	}
	if err := e.hsaCtx.EndCmd(m.cb); err != nil {
		return 0, 0, nil, err
	}
	if err := e.hsaCtx.SubmitAndWait(0, m.cb); err != nil {
		return 0, 0, nil, err
	}
	if saveKV {
		m.recordIdxK(pos, 1)
		m.kvPos = pos + 1
	}
	m.selectMTPCPUIdx(pos)
	e.hsaCtx.BeginCmd(m.cb)
	m.recordStepPostQNormCBGatedEx(m.cb, mtpPostQNormArgs{qFullBDA: e.scQFull.Addr, selBDA: e.scSel.Addr, stepIdx: stepIdx, isLast: true, stochastic: stochastic})
	if err := e.hsaCtx.EndCmd(m.cb); err != nil {
		return 0, 0, nil, err
	}
	if err := e.hsaCtx.SubmitAndWait(0, m.cb); err != nil {
		return 0, 0, nil, err
	}
	return m.mapDraftTok(int(m.hTop1U32[0])), m.hTop1F32[1], nil, nil
}

func (m *MTPDrafter) updateShortMTPSel(pos int, gpuResR bool) {
	e := m.eng
	nHist := min(m.kvPos, pos)
	start := 0
	if nHist+1 > e.Cfg.IdxTopK {
		start = (nHist + 1) - e.Cfg.IdxTopK
	}
	if gpuResR && start == 0 && m.lastSelLen > 0 {
		e.hSel[m.lastSelLen] = uint32(pos % m.resCells)
		m.lastSelLen++
		e.hWidths[0] = uint32(m.lastSelLen)
		return
	}
	idxCount := 0
	for p := start; p <= pos; p++ {
		e.hSel[idxCount] = uint32(p % m.resCells)
		idxCount++
	}
	e.hWidths[0] = uint32(idxCount)
	m.lastSelLen = idxCount
}

func (m *MTPDrafter) stepInternal(tokenID int32, rIn []float32, pos int, saveKV bool, stochastic bool, stepIdx uint32) (int32, float32, []float32, error) {
	e := m.eng
	cfg := &e.Cfg
	gpuResR := (rIn == nil)
	if err := m.prepareStepInputs(tokenID, rIn); err != nil {
		return 0, 0, nil, err
	}
	useMTPIndexer := (pos+1) > (cfg.IdxTopK+cfg.CompressRatio-1) && m.idxQKProj.bda != 0 && len(m.idxPool)/cfg.IdxKeyDim >= cfg.IdxTopK/cfg.CompressRatio
	if useMTPIndexer {
		return m.stepInternalIndexed(pos, gpuResR, saveKV, stochastic, stepIdx)
	}
	m.updateShortMTPSel(pos, gpuResR)
	if saveKV {
		m.kvPos = pos + 1
	}
	e.hESPFlag[0] = 0
	if e.GPUProf == nil && !stochastic {
		if err := m.submitStepPreRec(pos, gpuResR); err != nil {
			return 0, 0, nil, err
		}
		return m.mapDraftTok(int(m.hTop1U32[0])), m.hTop1F32[1], nil, nil
	}
	if err := m.submitStepDynamic(pos, gpuResR, stepIdx, stochastic); err != nil {
		return 0, 0, nil, err
	}
	return m.mapDraftTok(int(m.hTop1U32[0])), m.hTop1F32[1], nil, nil
}

func (m *MTPDrafter) submitStepPreRec(pos int, gpuResR bool) error {
	m.hPosU32[0] = uint32(pos)
	cb := m.cbPre
	if gpuResR {
		cb = m.cbPreNext
	}
	return m.eng.hsaCtx.SubmitAndWait(0, cb)
}

func (m *MTPDrafter) submitStepDynamic(pos int, gpuResR bool, stepIdx uint32, stochastic bool) error {
	e := m.eng
	e.hsaCtx.BeginCmd(m.cb)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(m.cb, "Decode/MTP", -1)
	}
	hidInBDA := m.scHidIn.Addr
	if gpuResR {
		hidInBDA = m.scHidNormDev.Addr
	}
	m.recordStepCBGatedEx(m.cb, mtpStepCBArgs{basePos: uint32(pos), embInBDA: m.scEmbIn.Addr, hidInBDA: hidInBDA, runHidNorm: gpuResR, selBDA: e.scSel.Addr, stepIdx: stepIdx, isLast: true, stochastic: stochastic})
	if e.GPUProf != nil {
		e.GPUProf.EndCB(m.cb)
	}
	if err := e.hsaCtx.EndCmd(m.cb); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, m.cb); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	return nil
}

// PopulateKV populates MTP's 1-layer QSA KV cache at position pos.
func (m *MTPDrafter) PopulateKV(tokenID int32, rIn []float32, pos int) error {
	return m.PopulateKVBatch([]int32{tokenID}, rIn, pos)
}

func (m *MTPDrafter) fillPopulateKVHostInputs(tokens []int32, rFlat []float32, slotOff int) error {
	e := m.eng
	cfg := &e.Cfg
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	var emb [2560]float32
	for t, tok := range tokens {
		embOff := uint64(tok) * embRB
		if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
			return err
		}
		rmsNormCPU(m.hEmbIn[(slotOff+t)*cfg.D:(slotOff+t+1)*cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
		rSrc := rFlat[t*cfg.HCD : (t+1)*cfg.HCD]
		for c := range cfg.HC {
			cOff := c * cfg.D
			dstOff := (slotOff+t)*cfg.HCD + cOff
			rmsNormCPU(m.hHidIn[dstOff:dstOff+cfg.D], rSrc[cOff:cOff+cfg.D], m.preFcNormHid[cOff:cOff+cfg.D], cfg.RMSNormEps)
		}
	}
	return nil
}

func (m *MTPDrafter) recordPopulateKVDispatches(bt, startPos, slotOff int, addEndBarrier bool) {
	e := m.eng
	cfg := &e.Cfg
	embInBDA := m.scEmbIn.Addr + uint64(slotOff*cfg.D*4)
	hidInBDA := m.scHidIn.Addr + uint64(slotOff*cfg.HCD*4)
	e.cmdMatVecBatch(m.cb, m.fcEmb, embInBDA, m.scEmbProj.Addr, bt)
	e.cmdMatVecBatch(m.cb, m.fcHid, hidInBDA, m.scHidProj.Addr, bt*cfg.HC)
	e.hsaCtx.RecordBarrierCompute(m.cb)
	for t := range bt {
		pcFuse := isa.ElemPushConst{
			AAddr: m.scEmbProj.Addr + uint64(t*cfg.D*4), BAddr: m.scHidProj.Addr + uint64(t*cfg.HCD*4),
			CAddr: e.scR.Addr + uint64(t*cfg.HCD*4), Count: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(m.cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), hsa.D3(uint32((cfg.HCD+127)/128), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(m.cb)
	if e.mega != nil {
		e.cmdFusedHCRead(m.cb, fusedHCReadArgs{T: bt, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, espLayer: -1})
	} else {
		e.recordHCReadBatch(m.cb, hcReadBatchArgs{T: bt, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, hasPrev: 0, addCPUMiss: false, espLayer: -1})
	}
	e.cmdMatVecBatch(m.cb, m.attnK, e.scX.Addr, e.scKCur.Addr, bt)
	e.cmdMatVecBatch(m.cb, m.attnV, e.scX.Addr, e.scVCur.Addr, bt)
	if m.idxQKProj.bda != 0 {
		e.cmdMatVecBatch(m.cb, m.idxQKProj, e.scX.Addr, m.scIdxQK.Addr, bt)
	}
	e.hsaCtx.RecordBarrierCompute(m.cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: uint32(startPos), ResidentCells: uint32(m.resCells),
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(m.cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1))
	if addEndBarrier {
		e.hsaCtx.RecordBarrierCompute(m.cb)
	}
}

// PopulateKVBatch populates MTP's 1-layer QSA KV cache for n tokens in batched GPU submits.
func (m *MTPDrafter) PopulateKVBatch(tokens []int32, rFlat []float32, startPos int) error {
	if m == nil || len(tokens) == 0 {
		return nil
	}
	e := m.eng
	cfg := &e.Cfg
	for off := 0; off < len(tokens); off += MaxBatchT {
		bt := min(len(tokens)-off, MaxBatchT)
		if err := m.fillPopulateKVHostInputs(tokens[off:off+bt], rFlat[off*cfg.HCD:(off+bt)*cfg.HCD], 0); err != nil {
			return err
		}
		e.hESPFlag[0] = 0
		e.hsaCtx.BeginCmd(m.cb)
		m.recordPopulateKVDispatches(bt, startPos+off, 0, false)
		if err := e.hsaCtx.EndCmd(m.cb); err != nil {
			return err
		}
		if err := e.hsaCtx.SubmitAndWait(0, m.cb); err != nil {
			return err
		}
		if m.idxQKProj.bda != 0 {
			m.recordIdxK(startPos+off, bt)
		}
		m.kvPos = startPos + off + bt
	}
	return nil
}

func (m *MTPDrafter) recordPopulateKVCB(tokens []int32, rFlat []float32, startPos int, slotOff int, addEndBarrier bool) error {
	if err := m.fillPopulateKVHostInputs(tokens, rFlat, slotOff); err != nil {
		return err
	}
	m.eng.hESPFlag[0] = 0
	m.eng.hsaCtx.BeginCmd(m.cb)
	m.recordPopulateKVDispatches(len(tokens), startPos, slotOff, addEndBarrier)
	return m.eng.hsaCtx.EndCmd(m.cb)
}

func (m *MTPDrafter) readDraft2Stage(maxSpec int, minCumProb float32, contCB *hsa.PM4Recorder, submitFirst func(int) error) ([]int32, error) {
	if m.hDraftCfgF32 != nil {
		m.hDraftCfgF32[0] = 0.0
	}
	if err := submitFirst(2); err != nil {
		return nil, err
	}
	drafts := make([]int32, 0, maxSpec)
	cumProb := float32(1.0)
	for s := range 2 {
		cumProb *= m.hTop1F32[2*s+1]
		drafts = append(drafts, m.mapDraftTok(int(m.hTop1U32[2*s])))
		if cumProb < minCumProb {
			m.lastActiveSteps, m.lastGPUExecSteps = len(drafts), 2
			return drafts, nil
		}
	}
	if err := m.eng.hsaCtx.SubmitAndWait(0, contCB); err != nil {
		return drafts, err
	}
	for s := 2; s < maxSpec; s++ {
		cumProb *= m.hTop1F32[2*s+1]
		drafts = append(drafts, m.mapDraftTok(int(m.hTop1U32[2*s])))
		if cumProb < minCumProb {
			break
		}
	}
	m.lastActiveSteps, m.lastGPUExecSteps = len(drafts), maxSpec
	return drafts, nil
}

func (m *MTPDrafter) finishDraftGatedOrUncapped(maxSpec int, minCumProb float32, useGPUGate, useStoch bool, submit func(int) error) ([]int32, error) {
	if useGPUGate {
		m.hDraftCfgF32[0] = minCumProb
		if err := submit(maxSpec); err != nil {
			return nil, err
		}
		active := min(max(int(m.hTop1U32[14]), 1), maxSpec)
		m.lastActiveSteps, m.lastGPUExecSteps = active, active
		if useStoch {
			m.lastDraftDistSteps = active
		}
		drafts := make([]int32, active)
		for s := range active {
			drafts[s] = m.mapDraftTok(int(m.hTop1U32[2*s]))
		}
		return drafts, nil
	}
	if m.hDraftCfgF32 != nil {
		m.hDraftCfgF32[0] = 0.0
	}
	if err := submit(maxSpec); err != nil {
		return nil, err
	}
	drafts := make([]int32, 0, maxSpec)
	cumProb := float32(1.0)
	for s := range maxSpec {
		cumProb *= m.hTop1F32[2*s+1]
		drafts = append(drafts, m.mapDraftTok(int(m.hTop1U32[2*s])))
		if !useStoch && cumProb < minCumProb {
			break
		}
	}
	m.lastActiveSteps, m.lastGPUExecSteps = len(drafts), maxSpec
	if useStoch {
		m.lastDraftDistSteps = len(drafts)
	}
	return drafts, nil
}

// DraftFromGPUR executes 100% GPU-resident MTP KV prep + multi-step draft directly from e.scR[0..popBT].
func (m *MTPDrafter) DraftFromGPUR(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32) ([]int32, error) {
	return m.DraftFromGPURWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, nil)
}

func (m *MTPDrafter) canDraftFromGPUR(baseTok int32, mtpPos, maxSpec int) (popBT int, isLongMTP1CB, ok bool) {
	e := m.eng
	cfg := &e.Cfg
	popBT = len(m.pendToks)
	isShort := mtpPos+maxSpec <= cfg.IdxTopK && mtpPos+maxSpec <= m.resCells
	isLongMTP1CB = !isShort && m.cbLongReady && e.gpuDecodeIdxEnabled() &&
		(len(m.idxPool)/cfg.IdxKeyDim) >= cfg.IdxTopK/cfg.CompressRatio &&
		(len(m.idxPool)/cfg.IdxKeyDim) >= (mtpPos-popBT)/cfg.CompressRatio
	if e.GPUProf != nil || m.embTableBuf == nil || len(m.draftIDMap) == 0 || e.pipeMTPEmbNorm == nil || e.scSelIdent == nil ||
		popBT >= len(m.cbPrepAndPop) || maxSpec > len(m.cbDraftGPU) || (!isShort && !isLongMTP1CB) ||
		baseTok < 0 || int(baseTok) >= len(m.draftIDMap) || m.draftIDMap[baseTok] < 0 {
		return 0, false, false
	}
	for t := range popBT {
		tok := m.pendToks[t]
		if tok < 0 || int(tok) >= len(m.draftIDMap) || m.draftIDMap[tok] < 0 {
			return 0, false, false
		}
	}
	return popBT, isLongMTP1CB, true
}

func (m *MTPDrafter) selectDraftGPURCBs(popBT, totalSteps int, isLongMTP1CB, useStoch bool) (*hsa.PM4Recorder, *hsa.PM4Recorder) {
	if isLongMTP1CB {
		if useStoch {
			if totalSteps > 1 {
				return m.cbPrepAndPopLongSt[popBT], m.cbDraftGPULongSt[totalSteps-2]
			}
			return m.cbPrepAndPopLongSt[popBT], nil
		}
		if totalSteps > 1 {
			return m.cbPrepAndPopLong[popBT], m.cbDraftGPULong[totalSteps-2]
		}
		return m.cbPrepAndPopLong[popBT], nil
	}
	if useStoch {
		if totalSteps > 1 {
			return m.cbPrepAndPopStoch[popBT], m.cbDraftGPUStoch[totalSteps-2]
		}
		return m.cbPrepAndPopStoch[popBT], nil
	}
	if totalSteps > 1 {
		return m.cbPrepAndPop[popBT], m.cbDraftGPU[totalSteps-2]
	}
	return m.cbPrepAndPop[popBT], nil
}

func (m *MTPDrafter) prepareDraftGPURState(baseTok int32, popBT, mtpPos int, isLongMTP1CB bool) int {
	e := m.eng
	cfg := &e.Cfg
	for t := range popBT {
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
		kd := cfg.IdxKeyDim
		m.syncGPUIdxPoolS8(kd)
		rem := popStartPos & 3
		tailStart := popStartPos - rem
		for r := range rem {
			if row := m.idxKRaw.Get(tailStart + r); row != nil {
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
	return popStartPos
}

// DraftFromGPURWithSampling executes 100% GPU-resident MTP KV prep + multi-step draft.
func (m *MTPDrafter) DraftFromGPURWithSampling(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32, samp *MTPDraftSampling) ([]int32, error) {
	if m == nil || maxSpec <= 0 {
		return nil, nil
	}
	m.lastDraftDistSteps = 0
	useStoch := m.prepareMTPSampParam(samp)
	popBT, isLongMTP1CB, ok := m.canDraftFromGPUR(baseTok, mtpPos, maxSpec)
	if !ok {
		return m.DraftWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, samp)
	}
	e := m.eng
	popStartPos := m.prepareDraftGPURState(baseTok, popBT, mtpPos, isLongMTP1CB)
	submitSteps := func(totalSteps int) error {
		prepCB, draftCB := m.selectDraftGPURCBs(popBT, totalSteps, isLongMTP1CB, useStoch)
		var err error
		if totalSteps <= 1 {
			err = e.hsaCtx.SubmitAndWait(0, prepCB)
		} else {
			err = e.hsaCtx.SubmitPairAndWait(0, prepCB, draftCB)
		}
		if err != nil {
			return err
		}
		if isLongMTP1CB {
			m.recordIdxK(popStartPos, popBT+1)
			m.idxPoolS8Synced = len(m.idxPool) / e.Cfg.IdxKeyDim
		} else if popBT > 0 && m.idxQKProj.bda != 0 {
			m.recordIdxK(popStartPos, popBT)
		}
		return nil
	}
	force2Stage := !useStoch && !isLongMTP1CB && os.Getenv("SINFERENCE_MTP_2STAGE") == "1" && maxSpec >= 4 && os.Getenv("SINFERENCE_MTP_1CB") != "1"
	if force2Stage {
		return m.readDraft2Stage(maxSpec, minCumProb, m.cbDraftContGPU[maxSpec-3], submitSteps)
	}
	useGPUGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil && os.Getenv("SINFERENCE_MTP_1CB") != "1"
	return m.finishDraftGatedOrUncapped(maxSpec, minCumProb, useGPUGate, useStoch, submitSteps)
}

// Draft proposes up to maxSpec draft tokens starting from (baseTok, baseR) at mtpPos.
func (m *MTPDrafter) Draft(baseTok int32, baseR []float32, mtpPos int, maxSpec int, minCumProb float32) ([]int32, error) {
	return m.DraftWithSampling(baseTok, baseR, mtpPos, maxSpec, minCumProb, nil)
}

func (m *MTPDrafter) runDraftLoopback(baseTok int32, baseR []float32, mtpPos, maxSpec int, minCumProb float32, useStoch bool) ([]int32, error) {
	e := m.eng
	var chainedPop bool
	var popStartPos, popBT int
	if len(m.pendToks) > 0 {
		if len(m.pendToks) <= MaxBatchT-1 {
			popStartPos, popBT = m.pendStartPos, len(m.pendToks)
			if err := m.recordPopulateKVCB(m.pendToks, m.pendR, popStartPos, 1, true); err != nil {
				return nil, err
			}
			m.pendToks, m.pendR = m.pendToks[:0], m.pendR[:0]
			chainedPop = true
		} else if err := m.FlushPendingKV(); err != nil {
			return nil, err
		}
	}
	if err := m.prepareStepInputs(baseTok, baseR); err != nil {
		return nil, err
	}
	m.hPosU32[0] = uint32(mtpPos)
	e.hWidths[0] = uint32(mtpPos + 1)
	e.hESPFlag[0] = 0
	m.kvPos = mtpPos + 1
	m.lastSelLen = 0
	submitDraft := func(steps int) error {
		cb := m.cbDraft[steps-1]
		if useStoch {
			cb = m.cbDraftStoch[steps-1]
		}
		if chainedPop {
			chainedPop = false
			if err := e.hsaCtx.SubmitPairAndWait(0, m.cb, cb); err != nil {
				return err
			}
			if m.idxQKProj.bda != 0 {
				m.recordIdxK(popStartPos, popBT)
			}
			return nil
		}
		return e.hsaCtx.SubmitAndWait(0, cb)
	}
	force2Stage := !useStoch && os.Getenv("SINFERENCE_MTP_2STAGE") == "1" && maxSpec >= 4 && os.Getenv("SINFERENCE_MTP_1CB") != "1"
	if force2Stage {
		return m.readDraft2Stage(maxSpec, minCumProb, m.cbDraftCont[maxSpec-3], submitDraft)
	}
	useGPUGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil && os.Getenv("SINFERENCE_MTP_1CB") != "1"
	return m.finishDraftGatedOrUncapped(maxSpec, minCumProb, useGPUGate, useStoch, submitDraft)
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
	if e.GPUProf == nil && m.embTableBuf != nil && e.pipeMTPEmbNorm != nil && e.scSelIdent != nil &&
		maxSpec <= len(m.cbDraft) && mtpPos+maxSpec <= cfg.IdxTopK && mtpPos+maxSpec <= m.resCells {
		return m.runDraftLoopback(baseTok, baseR, mtpPos, maxSpec, minCumProb, useStoch)
	}
	if len(m.pendToks) > 0 {
		if err := m.FlushPendingKV(); err != nil {
			return nil, err
		}
	}
	var drafts []int32
	curTok, curR := baseTok, baseR
	cumProb := float32(1.0)
	curThink := samp != nil && samp.InThinking
	for step := range maxSpec {
		if useStoch {
			if curThink {
				m.hMTPSampParam.Flags |= isa.GPUSampleFlagInThinking
			} else {
				m.hMTPSampParam.Flags &^= isa.GPUSampleFlagInThinking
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
		curTok, curR = pred, nextR
	}
	m.lastActiveSteps, m.lastGPUExecSteps = len(drafts), len(drafts)
	if useStoch {
		m.lastDraftDistSteps = len(drafts)
	}
	return drafts, nil
}
