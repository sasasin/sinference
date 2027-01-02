package engine

import (
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (m *MTPDrafter) stochReady() bool {
	return m != nil && m.scTopKPart != nil && m.scMTPSampParam != nil && m.scDraftDist != nil &&
		m.eng != nil && m.eng.pipeSampleTopKS1 != nil && m.eng.pipeMTPSampleS2Gate != nil
}

func (m *MTPDrafter) prepareMTPSampParam(samp *MTPDraftSampling) bool {
	if samp == nil || !m.stochReady() {
		return false
	}
	if effectiveTemperature(samp.Params, samp.InThinking) <= 0 {
		return false
	}
	topK := samp.Params.TopK
	if topK <= 0 || topK > isa.GPUSampleMaxTopK {
		topK = isa.GPUSampleMaxTopK
	}
	var flags uint32
	if samp.InThinking {
		flags |= isa.GPUSampleFlagInThinking
	}
	*m.hMTPSampParam = isa.GPUSampleParam{
		Temperature: samp.Params.Temperature, ThinkingTemperature: samp.Params.ThinkingTemperature,
		TopP: samp.Params.TopP, Seed: samp.Params.Seed, StartPos: samp.StartPos,
		VocabSize: m.draftHead.rows, BatchT: 1, TopK: uint32(topK), Flags: flags,
		TokenThinkStart: uint32(tokenizer.TokenThinkStart), TokenThinkEnd: uint32(tokenizer.TokenThinkEnd),
	}
	return true
}

func (m *MTPDrafter) recordMTPLoopEmbNorm(cb *hsa.PM4Recorder, embOutAddr, prevTop1Off uint64) {
	e := m.eng
	pcEmb := isa.MTPEmbLookupNormPushConst{
		EmbRawAddr: m.embTableBuf.Addr, LutAddr: e.lutIQ4BDA, NormWAddr: m.preFcNormEmbGPU,
		EmbOutAddr: embOutAddr, PrevTop1Addr: m.scTop1Out.Addr + prevTop1Off,
		PosBufAddr: m.scPosBuf.Addr, WidthsAddr: e.scWidths.Addr,
		D: uint32(e.Cfg.D), ResCells: uint32(m.resCells),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (m *MTPDrafter) recordMTPBatchPrepFront(cb *hsa.PM4Recorder, btAll int) {
	e := m.eng
	cfg := &e.Cfg
	pcRN := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: m.scHidNormDev.Addr, NormWAddr: m.preFcNormHidGPU,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: 0, DoNorm: 1,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint64(uint32(unsafe.Sizeof(pcRN))), hsa.D3(4, uint32(btAll), 1))
	for i := range btAll {
		pcEmb := isa.MTPEmbLookupNormPushConst{
			EmbRawAddr: m.embTableBuf.Addr, LutAddr: e.lutIQ4BDA, NormWAddr: m.preFcNormEmbGPU,
			EmbOutAddr:   m.scEmbDev.Addr + uint64(i*cfg.D*4),
			PrevTop1Addr: m.scStepToks.Addr + uint64(i*4),
			D:            uint32(cfg.D), ResCells: uint32(m.resCells),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPEmbNorm, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), hsa.D3(1, 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdMatVecBatch(cb, m.fcEmb, m.scEmbDev.Addr, m.scEmbProj.Addr, btAll)
	e.cmdMatVecBatch(cb, m.fcHid, m.scHidNormDev.Addr, m.scHidProj.Addr, btAll*cfg.HC)
	e.hsaCtx.RecordBarrierCompute(cb)
	for t := range btAll {
		pcFuse := isa.ElemPushConst{
			AAddr: m.scEmbProj.Addr + uint64(t*cfg.D*4), BAddr: m.scHidProj.Addr + uint64(t*cfg.HCD*4),
			CAddr: e.scR.Addr + uint64(t*cfg.HCD*4), Count: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), hsa.D3(uint32((cfg.HCD+127)/128), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	if e.mega != nil {
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: btAll, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, espLayer: -1})
	} else {
		e.recordHCReadBatch(cb, hcReadBatchArgs{T: btAll, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, hasPrev: 0, addCPUMiss: false, espLayer: -1})
	}
}

func (m *MTPDrafter) recordSingleDraftLoopCB(cb *hsa.PM4Recorder, k int, useGate, stoch bool) error {
	e := m.eng
	e.hsaCtx.BeginCmd(cb)
	e.hsaCtx.SetIndirectGate(nil, nil)
	for s := 0; s <= k; s++ {
		var pIdx int
		gatedStep := useGate && s > 0
		if s > 0 {
			e.hsaCtx.RecordBarrierCompute(cb)
			if gatedStep {
				pIdx = cb.CondExecBegin(m.scDraftCtrl.Addr + 1020)
			}
			m.recordMTPLoopEmbNorm(cb, m.scEmbIn.Addr, uint64(s-1)*8)
		}
		hidInBDA := m.scHidIn.Addr
		if s > 0 {
			hidInBDA = m.scHidNormDev.Addr
		}
		m.recordStepCBGatedEx(cb, mtpStepCBArgs{
			basePos: 0xFFFFFFFF, basePosPtr: m.scPosBuf.Addr, embInBDA: m.scEmbIn.Addr,
			hidInBDA: hidInBDA, runHidNorm: s > 0, selBDA: e.scSelIdent.Addr,
			top1Off: uint64(s) * 8, gated: useGate, stepIdx: uint32(s), isLast: s == k, stochastic: stoch,
		})
		if gatedStep {
			cb.CondExecEnd(pIdx)
		}
	}
	return e.hsaCtx.EndCmd(cb)
}

func (m *MTPDrafter) recordPreRecDraftLoops(useGate bool) error {
	for _, stoch := range []bool{false, true} {
		if stoch && !m.stochReady() {
			continue
		}
		cbDraftArr := &m.cbDraft
		if stoch {
			cbDraftArr = &m.cbDraftStoch
		}
		for k := range len(cbDraftArr) {
			if err := m.recordSingleDraftLoopCB(cbDraftArr[k], k, useGate, stoch); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *MTPDrafter) recordPreRecPrepAndPopShort(cb *hsa.PM4Recorder, popBT int, useGate, stoch bool) error {
	e := m.eng
	cfg := &e.Cfg
	btAll := popBT + 1
	e.hsaCtx.BeginCmd(cb)
	m.recordMTPBatchPrepFront(cb, btAll)
	baseXOff := uint64(popBT * cfg.D * 4)
	qFullStride := uint64(cfg.NHead * cfg.HeadDim * 2 * 4)
	baseQFullBDA := e.scQFull.Addr + uint64(popBT)*qFullStride
	m.cmdMatVecT1(cb, m.attnQ, e.scX.Addr+baseXOff, baseQFullBDA)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.Addr, e.scKCur.Addr, btAll)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.Addr, e.scVCur.Addr, btAll)
	if popBT > 0 && m.idxQKProj.bda != 0 {
		e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.Addr, m.scIdxQK.Addr, popBT)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: 0xFFFFFFFF, ResidentCells: uint32(m.resCells), BasePosPtr: m.scPopPosBuf.Addr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(btAll), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if popBT > 0 {
		e.cmdCopyF32(cb, e.scR.Addr+uint64(popBT*cfg.HCD*4), e.scR.Addr, cfg.HCD)
		e.cmdCopyF32(cb, e.scPrevInj.Addr+uint64(popBT*cfg.HC*4), e.scPrevInj.Addr, cfg.HC)
	}
	m.recordStepPostQNormCBGatedEx(cb, mtpPostQNormArgs{qFullBDA: baseQFullBDA, selBDA: e.scSelIdent.Addr, gated: useGate, stochastic: stoch})
	return e.hsaCtx.EndCmd(cb)
}

func (m *MTPDrafter) recordPreRecDraftGPUShort(cb *hsa.PM4Recorder, k int, useGate, stoch bool) error {
	e := m.eng
	e.hsaCtx.BeginCmd(cb)
	e.hsaCtx.SetIndirectGate(nil, nil)
	for s := 0; s <= k; s++ {
		e.hsaCtx.RecordBarrierCompute(cb)
		var pIdx int
		if useGate {
			pIdx = cb.CondExecBegin(m.scDraftCtrl.Addr + 1020)
		}
		m.recordMTPLoopEmbNorm(cb, m.scEmbDev.Addr, uint64(s)*8)
		m.recordStepCBGatedEx(cb, mtpStepCBArgs{
			basePos: 0xFFFFFFFF, basePosPtr: m.scPosBuf.Addr, embInBDA: m.scEmbDev.Addr,
			hidInBDA: m.scHidNormDev.Addr, runHidNorm: true, selBDA: e.scSelIdent.Addr,
			top1Off: uint64(s+1) * 8, gated: useGate, stepIdx: uint32(s + 1), isLast: s == k, stochastic: stoch,
		})
		if useGate {
			cb.CondExecEnd(pIdx)
		}
	}
	return e.hsaCtx.EndCmd(cb)
}

func (m *MTPDrafter) recordPreRecPrepAndPopLong(cb *hsa.PM4Recorder, popBT int, ringB uint32, useGate, stoch bool) error {
	e := m.eng
	cfg := &e.Cfg
	btAll := popBT + 1
	e.hsaCtx.BeginCmd(cb)
	m.recordMTPBatchPrepFront(cb, btAll)
	baseXOff := uint64(popBT * cfg.D * 4)
	qFullStride := uint64(cfg.NHead * cfg.HeadDim * 2 * 4)
	baseQFullBDA := e.scQFull.Addr + uint64(popBT)*qFullStride
	m.cmdMatVecT1(cb, m.attnQ, e.scX.Addr+baseXOff, baseQFullBDA)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.Addr, e.scKCur.Addr, btAll)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.Addr, e.scVCur.Addr, btAll)
	e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.Addr, m.scIdxQK.Addr, btAll)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: 0xFFFFFFFF, ResidentCells: uint32(m.resCells), BasePosPtr: m.scPopPosBuf.Addr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(btAll), 1))
	qkRowBytes := uint64((cfg.IdxHeads + 1) * cfg.IdxKeyDim * 4)
	kOffInRow := uint64(cfg.IdxHeads * cfg.IdxKeyDim * 4)
	e.cmdCopyF32(cb, m.scIdxQK.Addr+uint64(popBT)*qkRowBytes, e.scDecIdxQDev.Addr, cfg.IdxHeads*cfg.IdxKeyDim)
	for i := range btAll {
		e.cmdCopyF32(cb, m.scIdxQK.Addr+uint64(i)*qkRowBytes+kOffInRow, m.scIdxCurK.Addr+uint64(i*cfg.IdxKeyDim*4), cfg.IdxKeyDim)
	}
	if popBT > 0 {
		e.cmdCopyF32(cb, e.scR.Addr+uint64(popBT*cfg.HCD*4), e.scR.Addr, cfg.HCD)
		e.cmdCopyF32(cb, e.scPrevInj.Addr+uint64(popBT*cfg.HC*4), e.scPrevInj.Addr, cfg.HC)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcTail := isa.QSADecodePoolTailPushConst{
		TailKAddr: m.scIdxTailK.Addr, CurKAddr: m.scIdxCurK.Addr, NormWAddr: m.idxKNormGPU,
		DstS8Addr: m.idxPoolS8Buf.Addr, RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		LiveBasePosAddr: m.scPopPosBuf.Addr, T: uint32(btAll),
		Eps: float32(cfg.RMSNormEps), RoPEMScale: e.ropeMScale, RingBlocks: ringB,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxPoolTail, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), hsa.D3(uint32((btAll+3)/4+1), 1, 1))
	m.cmdMTPGPUIdx(cb, 0, m.scPosBuf.Addr)
	m.recordStepPostQNormCBGatedEx(cb, mtpPostQNormArgs{qFullBDA: baseQFullBDA, selBDA: e.scSel.Addr, gated: useGate, stochastic: stoch})
	return e.hsaCtx.EndCmd(cb)
}

func (m *MTPDrafter) recordSingleDraftGPULongCB(cb *hsa.PM4Recorder, k int, useGate, stoch bool) error {
	e := m.eng
	e.hsaCtx.BeginCmd(cb)
	e.hsaCtx.SetIndirectGate(nil, nil)
	for s := 0; s <= k; s++ {
		e.hsaCtx.RecordBarrierCompute(cb)
		var pIdx int
		if useGate {
			pIdx = cb.CondExecBegin(m.scDraftCtrl.Addr + 1020)
		}
		m.recordMTPLoopEmbNorm(cb, m.scEmbDev.Addr, uint64(s)*8)
		m.recordStepCBGatedLongEx(cb, mtpStepCBArgs{
			basePos: 0xFFFFFFFF, basePosPtr: m.scPosBuf.Addr, embInBDA: m.scEmbDev.Addr,
			hidInBDA: m.scHidNormDev.Addr, runHidNorm: true, top1Off: uint64(s+1) * 8,
			gated: useGate, stepIdx: uint32(s + 1), isLast: s == k, stochastic: stoch,
		})
		if useGate {
			cb.CondExecEnd(pIdx)
		}
	}
	return e.hsaCtx.EndCmd(cb)
}

func (m *MTPDrafter) recordPreRecLongCBs(useGate bool) error {
	e := m.eng
	m.cbLongReady = false
	if !e.gpuDecodeIdxEnabled() || m.idxQKProj.bda == 0 || m.idxQNormGPU == 0 || m.idxKNormGPU == 0 ||
		m.idxPoolS8Buf == nil || m.scIdxScores == nil || m.scIdxGroupMax == nil ||
		m.scIdxTailK == nil || m.scIdxCurK == nil {
		return nil
	}
	ringB := uint32(m.resCells / e.Cfg.CompressRatio)
	for _, stoch := range []bool{false, true} {
		if stoch && !m.stochReady() {
			continue
		}
		cbPrepArr, cbGPUArr := &m.cbPrepAndPopLong, &m.cbDraftGPULong
		if stoch {
			cbPrepArr, cbGPUArr = &m.cbPrepAndPopLongSt, &m.cbDraftGPULongSt
		}
		for popBT := range len(cbPrepArr) {
			if err := m.recordPreRecPrepAndPopLong(cbPrepArr[popBT], popBT, ringB, useGate, stoch); err != nil {
				return err
			}
		}
		for k := range len(cbGPUArr) {
			if err := m.recordSingleDraftGPULongCB(cbGPUArr[k], k, useGate, stoch); err != nil {
				return err
			}
		}
	}
	m.cbLongReady = true
	return nil
}

func (m *MTPDrafter) recordPreRecContCBs() error {
	e := m.eng
	for k := range len(m.cbDraftCont) {
		cb := m.cbDraftCont[k]
		e.hsaCtx.BeginCmd(cb)
		for s := 0; s <= k; s++ {
			if s > 0 {
				e.hsaCtx.RecordBarrierCompute(cb)
			}
			m.recordMTPLoopEmbNorm(cb, m.scEmbIn.Addr, uint64(1+s)*8)
			m.recordStepCB(cb, 0xFFFFFFFF, m.scPosBuf.Addr, true, e.scSelIdent.Addr, uint64(2+s)*8)
		}
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			return err
		}
	}
	for k := range len(m.cbDraftContGPU) {
		cb := m.cbDraftContGPU[k]
		e.hsaCtx.BeginCmd(cb)
		for s := 0; s <= k; s++ {
			if s > 0 {
				e.hsaCtx.RecordBarrierCompute(cb)
			}
			m.recordMTPLoopEmbNorm(cb, m.scEmbDev.Addr, uint64(1+s)*8)
			m.recordStepCBEx(cb, mtpStepCBArgs{
				basePos: 0xFFFFFFFF, basePosPtr: m.scPosBuf.Addr, embInBDA: m.scEmbDev.Addr,
				hidInBDA: m.scHidNormDev.Addr, runHidNorm: true, selBDA: e.scSelIdent.Addr,
				top1Off: uint64(2+s) * 8,
			})
		}
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			return err
		}
	}
	return nil
}

func (m *MTPDrafter) recordPreRecShortCBs(useGate bool) error {
	for _, stoch := range []bool{false, true} {
		if stoch && !m.stochReady() {
			continue
		}
		cbPrepArr, cbGPUArr := &m.cbPrepAndPop, &m.cbDraftGPU
		if stoch {
			cbPrepArr, cbGPUArr = &m.cbPrepAndPopStoch, &m.cbDraftGPUStoch
		}
		for popBT := range len(cbPrepArr) {
			if err := m.recordPreRecPrepAndPopShort(cbPrepArr[popBT], popBT, useGate, stoch); err != nil {
				return err
			}
		}
		for k := range len(cbGPUArr) {
			if err := m.recordPreRecDraftGPUShort(cbGPUArr[k], k, useGate, stoch); err != nil {
				return err
			}
		}
	}
	return nil
}

// RebuildPreRecCB re-records SIMULTANEOUS_USE MTP command buffers.
func (m *MTPDrafter) RebuildPreRecCB() error {
	if m == nil || m.cbPre == nil {
		return nil
	}
	e := m.eng
	defer e.hsaCtx.SetIndirectGate(nil, nil)
	m.indirectGrids = m.indirectGrids[:0]
	useGate := m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil
	e.hsaCtx.BeginCmd(m.cbPre)
	m.recordStepCB(m.cbPre, 0xFFFFFFFF, m.scPosBuf.Addr, false, e.scSel.Addr, 0)
	if err := e.hsaCtx.EndCmd(m.cbPre); err != nil {
		return err
	}
	if m.cbPreNext != nil {
		e.hsaCtx.BeginCmd(m.cbPreNext)
		m.recordStepCB(m.cbPreNext, 0xFFFFFFFF, m.scPosBuf.Addr, true, e.scSel.Addr, 0)
		if err := e.hsaCtx.EndCmd(m.cbPreNext); err != nil {
			return err
		}
	}
	if m.embTableBuf == nil || e.pipeMTPEmbNorm == nil || e.scSelIdent == nil {
		return nil
	}
	if err := m.recordPreRecDraftLoops(useGate); err != nil {
		return err
	}
	if err := m.recordPreRecShortCBs(useGate); err != nil {
		return err
	}
	if err := m.recordPreRecLongCBs(useGate); err != nil {
		return err
	}
	if err := m.recordPreRecContCBs(); err != nil {
		return err
	}
	if useGate {
		m.hDraftCfgU32[1] = uint32(len(m.indirectGrids))
		for i, g := range m.indirectGrids {
			off := 4 + i*3
			m.hDraftCfgU32[off], m.hDraftCfgU32[off+1], m.hDraftCfgU32[off+2] = g[0], g[1], g[2]
		}
	}
	return nil
}

func (m *MTPDrafter) cmdMatVecT1(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA uint64) {
	e := m.eng
	if gt.typ == gguf.TypeQ4_0 && e.pipeMatVecQ4SoAT1 != nil {
		pcQ4 := isa.MatVecPushConst{WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA, Rows: gt.rows, Cols: gt.cols, Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeMatVecQ4SoAT1, unsafe.Pointer(&pcQ4), uint64(uint32(unsafe.Sizeof(pcQ4))), hsa.D3((gt.rows+7)/8, 1, 1))
		return
	}
	e.cmdMatVecBatch(cb, gt, xBDA, yBDA, 1)
}

type mtpStepCBArgs struct {
	basePos    uint32
	basePosPtr uint64
	embInBDA   uint64
	hidInBDA   uint64
	runHidNorm bool
	selBDA     uint64
	top1Off    uint64
	gated      bool
	stepIdx    uint32
	isLast     bool
	stochastic bool
}

type mtpPostQNormArgs struct {
	qFullBDA   uint64
	selBDA     uint64
	top1Off    uint64
	gated      bool
	stepIdx    uint32
	isLast     bool
	stochastic bool
}

func (m *MTPDrafter) recordStepCB(cb *hsa.PM4Recorder, basePos uint32, basePosPtr uint64, gpuResR bool, selBDA uint64, top1Off uint64) {
	hidInBDA := m.scHidIn.Addr
	if gpuResR {
		hidInBDA = m.scHidNormDev.Addr
	}
	m.recordStepCBEx(cb, mtpStepCBArgs{basePos: basePos, basePosPtr: basePosPtr, embInBDA: m.scEmbIn.Addr, hidInBDA: hidInBDA, runHidNorm: gpuResR, selBDA: selBDA, top1Off: top1Off})
}

func (m *MTPDrafter) recordStepCBEx(cb *hsa.PM4Recorder, a mtpStepCBArgs) {
	a.gated, a.stepIdx, a.isLast, a.stochastic = false, 0, true, false
	m.recordStepCBGated(cb, a)
}

func (m *MTPDrafter) recordStepCBGated(cb *hsa.PM4Recorder, a mtpStepCBArgs) {
	a.stochastic = false
	m.recordStepCBGatedEx(cb, a)
}

func (m *MTPDrafter) recordStepFront(cb *hsa.PM4Recorder, a mtpStepCBArgs) {
	e := m.eng
	cfg := &e.Cfg
	hidInBDA := a.hidInBDA
	if a.runHidNorm {
		pcRN := isa.HCWriteNormBatchPushConst{
			RAddr: e.scR.Addr, XNAddr: m.scHidNormDev.Addr, NormWAddr: m.preFcNormHidGPU,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: 0, DoNorm: 1,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcRN), uint64(uint32(unsafe.Sizeof(pcRN))), hsa.D3(4, 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		hidInBDA = m.scHidNormDev.Addr
	}
	e.cmdMatVecBatch(cb, m.fcEmb, a.embInBDA, m.scEmbProj.Addr, 1)
	e.cmdMatVecBatch(cb, m.fcHid, hidInBDA, m.scHidProj.Addr, 4)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcFuse := isa.ElemPushConst{AAddr: m.scEmbProj.Addr, BAddr: m.scHidProj.Addr, CAddr: e.scR.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), hsa.D3(uint32((cfg.HCD+127)/128), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if e.mega != nil {
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: 1, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, espLayer: -1})
	} else {
		e.recordHCReadBatch(cb, hcReadBatchArgs{T: 1, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, inj: m.hcAttnInject, withInj: true, hasPrev: 0, addCPUMiss: false, espLayer: -1})
	}
}

func (m *MTPDrafter) recordStepCBGatedEx(cb *hsa.PM4Recorder, a mtpStepCBArgs) {
	e := m.eng
	cfg := &e.Cfg
	m.recordStepFront(cb, a)
	m.cmdMatVecT1(cb, m.attnQ, e.scX.Addr, e.scQFull.Addr)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.Addr, e.scKCur.Addr, 1)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.Addr, e.scVCur.Addr, 1)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: a.basePos, ResidentCells: uint32(m.resCells), BasePosPtr: a.basePosPtr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	m.recordStepPostQNormCBGatedEx(cb, mtpPostQNormArgs{qFullBDA: e.scQFull.Addr, selBDA: a.selBDA, top1Off: a.top1Off, gated: a.gated, stepIdx: a.stepIdx, isLast: a.isLast, stochastic: a.stochastic})
}

func (m *MTPDrafter) cmdMTPGPUIdx(cb *hsa.PM4Recorder, pos int, liveBasePosBDA uint64) {
	e := m.eng
	cfg := &e.Cfg
	ringB := uint32(m.resCells / cfg.CompressRatio)
	nBlocks := uint32((pos + 1) / cfg.CompressRatio)
	var qs8BDA uint64
	scorerQAddr := e.scDecIdxQDev.Addr
	if e.useSDotDecodeIdx && e.scDecIdxQS8 != nil {
		qs8BDA, scorerQAddr = e.scDecIdxQS8.Addr, e.scDecIdxQS8.Addr
	}
	pcNQ := isa.QSADecodeIdxNormQPushConst{
		QAddr: e.scDecIdxQDev.Addr, NormWAddr: m.idxQNormGPU, RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		LiveBasePosAddr: liveBasePosBDA, BasePos: uint32(pos), T: 1,
		Eps: float32(cfg.RMSNormEps), RoPEMScale: e.ropeMScale, QS8Addr: qs8BDA, HistZeroAddr: e.scDecIdxHist.Addr,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxNormQ, unsafe.Pointer(&pcNQ), uint64(uint32(unsafe.Sizeof(pcNQ))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	pcSc := isa.QSADecodeScorerS8PushConst{
		IdxQAddr: scorerQAddr, PoolS8Addr: m.idxPoolS8Buf.Addr,
		ScoresAddr: m.scIdxScores.Addr, GroupMaxAddr: m.scIdxGroupMax.Addr,
		LiveBasePosAddr: liveBasePosBDA, BasePos: uint32(pos), T: 1,
		NBlocks: nBlocks, GridStride: 64, RingBlocks: ringB,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxScorer, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(64, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	pcMTK := isa.QSADecodeTopKPushConst{
		ScoresAddr: m.scIdxScores.Addr, GroupMaxAddr: m.scIdxGroupMax.Addr,
		HistBufAddr: e.scDecIdxHist.Addr, CandBufAddr: e.scDecIdxCand.Addr,
		SelAddr: e.scSel.Addr, WidthsAddr: e.scWidths.Addr,
		LiveBasePosAddr: liveBasePosBDA, BasePos: uint32(pos), T: 1, NBlocks: nBlocks,
		ResidentCells: uint32(m.resCells), SelStride: QSASelStride,
		TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio), NumPartWGs: 16, CandCap: decIdxCandCap,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKHist, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(16, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKFilter, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(16, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKFinish, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (m *MTPDrafter) recordStepCBGatedLongEx(cb *hsa.PM4Recorder, a mtpStepCBArgs) {
	e := m.eng
	cfg := &e.Cfg
	m.recordStepFront(cb, a)
	m.cmdMatVecT1(cb, m.attnQ, e.scX.Addr, e.scQFull.Addr)
	e.cmdMatVecBatch(cb, m.attnK, e.scX.Addr, e.scKCur.Addr, 1)
	e.cmdMatVecBatch(cb, m.attnV, e.scX.Addr, e.scVCur.Addr, 1)
	e.cmdMatVecBatch(cb, m.idxQKProj, e.scX.Addr, e.scDecIdxQDev.Addr, 1)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: a.basePos, ResidentCells: uint32(m.resCells), BasePosPtr: a.basePosPtr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	m.cmdMTPGPUIdx(cb, 0, a.basePosPtr)
	m.recordStepPostQNormCBGatedEx(cb, mtpPostQNormArgs{qFullBDA: e.scQFull.Addr, selBDA: e.scSel.Addr, top1Off: a.top1Off, gated: a.gated, stepIdx: a.stepIdx, isLast: a.isLast, stochastic: a.stochastic})
}

func (m *MTPDrafter) recordMTPSampleOrArgmax(cb *hsa.PM4Recorder, a mtpPostQNormArgs) {
	e := m.eng
	var isLastU32 uint32
	if a.isLast {
		isLastU32 = 1
	}
	if a.stochastic && m.stochReady() {
		pcS1 := isa.GPUSamplePushConst{LogitsAddr: m.scLogits.Addr, PartAddr: m.scTopKPart.Addr, ParamAddr: m.scMTPSampParam.Addr}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSampleTopKS1, unsafe.Pointer(&pcS1), uint64(uint32(unsafe.Sizeof(pcS1))), hsa.D3(isa.GPUSampleStage1WGs, 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		var vmapBDA, ctrlBDA, cfgBDA, hdrBDA uint64
		if m.draftVocabBuf != nil {
			vmapBDA = m.draftVocabBuf.Addr
		}
		if a.gated && m.scDraftCtrl != nil && m.scDraftCfg != nil {
			ctrlBDA, cfgBDA, hdrBDA = m.scDraftCtrl.Addr, m.scDraftCfg.Addr, m.scTop1Out.Addr+56
		}
		pcS2 := isa.MTPSampleGatePushConst{
			PartAddr: m.scTopKPart.Addr, ParamAddr: m.scMTPSampParam.Addr, VocabMapAddr: vmapBDA,
			OutAddr: m.scTop1Out.Addr + a.top1Off, OutHdrAddr: hdrBDA,
			DistOutAddr: m.scDraftDist.Addr + uint64(a.stepIdx)*isa.DraftDistStepBytes,
			CtrlAddr:    ctrlBDA, CfgAddr: cfgBDA, StepIdx: a.stepIdx, IsLast: isLastU32,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPSampleS2Gate, unsafe.Pointer(&pcS2), uint64(uint32(unsafe.Sizeof(pcS2))), hsa.D3(1, 1, 1))
		return
	}
	pcArg1 := isa.ArgmaxTop1ProbPushConst{LogitsAddr: m.scLogits.Addr, OutAddr: m.scArgmaxPart.Addr, Count: m.draftHead.rows}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint64(uint32(unsafe.Sizeof(pcArg1))), hsa.D3(64, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if a.gated && m.scDraftCtrl != nil && m.scDraftCfg != nil && e.pipeArgmaxTop1S2Gate != nil {
		pcGate := isa.ArgmaxTop1GatePushConst{
			PartAddr: m.scArgmaxPart.Addr, OutAddr: m.scTop1Out.Addr + a.top1Off,
			OutHdrAddr: m.scTop1Out.Addr + 56, CtrlAddr: m.scDraftCtrl.Addr,
			CfgAddr: m.scDraftCfg.Addr, StepIdx: a.stepIdx, IsLast: isLastU32,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S2Gate, unsafe.Pointer(&pcGate), uint64(uint32(unsafe.Sizeof(pcGate))), hsa.D3(1, 1, 1))
		return
	}
	pcArg2 := isa.ArgmaxTop1ProbPushConst{LogitsAddr: m.scArgmaxPart.Addr, OutAddr: m.scTop1Out.Addr + a.top1Off, Count: 64}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint64(uint32(unsafe.Sizeof(pcArg2))), hsa.D3(1, 1, 1))
}

func (m *MTPDrafter) recordStepPostQNormCBGatedEx(cb *hsa.PM4Recorder, a mtpPostQNormArgs) {
	e := m.eng
	cfg := &e.Cfg
	pcAttn := isa.QSAAttentionBatchPushConst{
		QFullAddr: a.qFullBDA, KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		SelAddr: a.selBDA, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr, SelStride: QSASelStride,
	}
	e.cmdQSAAttentionDecode(cb, &pcAttn, 1)
	e.hsaCtx.RecordBarrierCompute(cb)
	m.cmdMatVecT1(cb, m.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr)
	e.hsaCtx.RecordBarrierCompute(cb)
	if e.mega != nil {
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: 1, normBDA: m.hcFFNNorm, down: m.hcFFNDown, up: m.hcFFNUp, inj: m.hcFFNInject, withInj: true, hasPrev: 1, espLayer: -1})
	} else {
		e.recordHCReadBatch(cb, hcReadBatchArgs{T: 1, normBDA: m.hcFFNNorm, down: m.hcFFNDown, up: m.hcFFNUp, inj: m.hcFFNInject, withInj: true, hasPrev: 1, addCPUMiss: false, espLayer: -1})
	}
	e.cmdMatVecBatch(cb, m.ffnGateInp, e.scX.Addr, e.scRouter.Addr, 1)
	if e.mega != nil && e.mega.pipeShGateUp[0] != nil && m.ffnGateShexp.typ == gguf.TypeQ8_0 && m.ffnUpShexp.typ == gguf.TypeQ8_0 {
		pcSh := isa.DecodeSharedGateUpPushConst{XAddr: e.scX.Addr, WShGateAddr: m.ffnGateShexp.bda, WShUpAddr: m.ffnUpShexp.bda, ShHidOutAddr: e.scShHid.Addr}
		_ = e.hsaCtx.RecordDispatch(cb, e.mega.pipeShGateUp[0], unsafe.Pointer(&pcSh), uint64(uint32(unsafe.Sizeof(pcSh))), hsa.D3(uint32(cfg.SharedFFNDim/4), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		e.cmdMatVecBatch(cb, m.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, 1)
		e.cmdMatVecBatch(cb, m.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, 1)
		e.hsaCtx.RecordBarrierCompute(cb)
		pcShSwi := isa.ElemPushConst{AAddr: e.scShGate.Addr, BAddr: e.scShUp.Addr, CAddr: e.scShHid.Addr, Count: uint32(cfg.SharedFFNDim)}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint64(uint32(unsafe.Sizeof(pcShSwi))), hsa.D3(uint32((cfg.SharedFFNDim+63)/64), 1, 1))
	}
	pcRoute := isa.MTPRouterTop10PushConst{
		RouterAddr: e.scRouter.Addr, XAddr: e.scX.Addr, ShGateWAddr: m.shGateWGPU,
		PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
		ExpGateUpBDA: m.expGateUpBDA, ExpDownBDA: m.expDownBDA,
		ExpGUStride: m.expGUStride, ExpUpOff: m.expUpOff, ExpDnStride: m.expDnStride, D: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPRouter, unsafe.Pointer(&pcRoute), uint64(uint32(unsafe.Sizeof(pcRoute))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdMatVecBatch(cb, m.ffnDownShexp, e.scShHid.Addr, e.scPrevOut.Addr, 1)
	var guLut, dnLut uint64
	if m.expGateUpType == gguf.TypeIQ4_NL {
		guLut = e.lutIQ4BDA
	}
	if m.expDownType == gguf.TypeIQ4_NL {
		dnLut = e.lutIQ4BDA
	}
	pcGU := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
		XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr, LutAddr: guLut,
		TotalHits: 10, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.batchGateUpPipes[m.expGateUpType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/4), 10, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	pcDn := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
		XAddr: e.scExpHid.Addr, OutAddr: e.scPrevOut.Addr, LutAddr: dnLut,
		TotalHits: 1, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.batchDownPipes[m.expDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if e.mega != nil {
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: 1, normBDA: m.outHCNorm, down: m.outHCDown, up: m.outHCUp, hasPrev: 1, espLayer: -1})
	} else {
		e.recordHCReadBatch(cb, hcReadBatchArgs{T: 1, normBDA: m.outHCNorm, down: m.outHCDown, up: m.outHCUp, inj: gpuTensor{}, withInj: false, hasPrev: 1, addCPUMiss: false, espLayer: -1})
	}
	if m.draftHeadQ4 && e.pipeMatVecQ4SoAT1 != nil {
		pcQ4 := isa.MatVecPushConst{WAddr: m.draftHead.bda, XAddr: e.scX.Addr, YAddr: m.scLogits.Addr, Rows: m.draftHead.rows, Cols: m.draftHead.cols, Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeMatVecQ4SoAT1, unsafe.Pointer(&pcQ4), uint64(uint32(unsafe.Sizeof(pcQ4))), hsa.D3((m.draftHead.rows+7)/8, 1, 1))
	} else {
		e.cmdMatVecBatch(cb, m.draftHead, e.scX.Addr, m.scLogits.Addr, 1)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	m.recordMTPSampleOrArgmax(cb, a)
}
