package engine

import (
	"math"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (s *forwardBatchState) runPLELayerStep(gl *gpuLayer, l int) error {
	e := s.e
	cfg := &e.Cfg
	if s.prof != nil {
		s.t0 = time.Now()
	}
	if err := s.finishPLEMisses(); err != nil {
		return err
	}
	pleCB, pleSlot, err := s.acquireCB()
	if err != nil {
		return err
	}
	e.hsaCtx.BeginCmd(pleCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(pleCB, "Decode/PLE", l)
	}
	if s.pendingCPUMiss {
		pcAdd := isa.ElemPushConst{AAddr: e.scCPUMiss.Addr, BAddr: e.scPrevOut.Addr, Count: uint32(s.T * cfg.D), Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(pleCB, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((s.T*cfg.D+127)/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(pleCB)
		s.pendingCPUMiss = false
	}
	pcFlush := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: gl.hcAttnNorm,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: s.hasPrev, DoNorm: 0,
	}
	_ = e.hsaCtx.RecordDispatch(pleCB, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(s.T), 1))
	e.cmdMatVecBatch(pleCB, gl.pleKey, e.scPLEEmb.Addr, e.scPLEKey.Addr, s.T)
	e.cmdMatVecBatch(pleCB, gl.pleValue, e.scPLEEmb.Addr, e.scPLEVal.Addr, s.T)
	e.hsaCtx.RecordBarrierCompute(pleCB)

	pcPLE := isa.PLEBatchPushConst{
		RAddr: e.scR.Addr, KeyAddr: e.scPLEKey.Addr, ValAddr: e.scPLEVal.Addr,
		NormKeyAddr: gl.pleNormKeyGPU, NormQAddr: gl.pleNormQueryGPU, NormConvAddr: gl.pleNormConvGPU,
		ConvWAddr: gl.pleConv1DGPU, HistAddr: s.st.pleConvHistBuf.Addr, PendingAddr: s.st.plePendingBuf.Addr,
		BatchT: uint32(s.T),
	}
	_ = e.hsaCtx.RecordDispatch(pleCB, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(4, 1, 1))
	if s.args.commit {
		e.hsaCtx.RecordBarrierCompute(pleCB)
		_ = e.hsaCtx.RecordDispatch(pleCB, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(pleCB)
	}
	if err := e.hsaCtx.EndCmd(pleCB); err != nil {
		return err
	}
	if s.useMega && e.GPUProf == nil {
		if err := s.submitPLEMegaCB(pleCB, pleSlot); err != nil {
			return err
		}
	} else if err := s.submitPLESyncCB(pleCB); err != nil {
		return err
	}
	s.hasPrev = 0
	if s.prof != nil {
		s.prof.PLEMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	return nil
}

func (s *forwardBatchState) submitPLEMegaCB(pleCB *hsa.PM4Recorder, pleSlot int) error {
	e := s.e
	e.semSeq++
	pleSig := e.semSeq
	var wSem *hsa.Timeline
	if s.megaChainWait != 0 {
		wSem = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, pleCB, wSem, s.megaChainWait, e.semGPU, pleSig); err != nil {
		return err
	}
	s.cbSig[pleSlot] = pleSig
	s.megaChainWait = pleSig
	return nil
}

func (s *forwardBatchState) submitPLESyncCB(pleCB *hsa.PM4Recorder) error {
	e := s.e
	if err := e.hsaCtx.SubmitAndWait(0, pleCB); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	return nil
}

func (s *forwardBatchState) chainNextGDN(sigVal uint64, l int) error {
	e := s.e
	nextWM := 0
	if s.pendingCPUMiss {
		nextWM = 1
		s.pendingCPUMiss = false
	}
	nextCB := e.mega.preRecFullGDN[s.T-1][nextWM][e.gdnLayerIdx[l+1]]
	e.semSeq++
	nextSig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, nextCB, e.semGPU, sigVal, e.semGPU, nextSig); err != nil {
		return err
	}
	s.megaInFlightSig = nextSig
	return nil
}

func (s *forwardBatchState) submitGDNMegaCB(l int) (uint64, error) {
	e := s.e
	if s.megaInFlightSig != 0 {
		sig := s.megaInFlightSig
		s.megaInFlightSig = 0
		return sig, nil
	}
	wm := 0
	if s.pendingCPUMiss {
		wm = 1
	}
	var targetCB *hsa.PM4Recorder
	dynSlot := -1
	if s.usePreRec {
		targetCB = e.mega.preRecFullGDN[s.T-1][wm][e.gdnLayerIdx[l]]
	} else {
		var err error
		targetCB, dynSlot, err = s.recordDynGDNMegaCB(l, wm)
		if err != nil {
			return 0, err
		}
	}
	e.semSeq++
	sigVal := e.semSeq
	var wSem *hsa.Timeline
	wVal := s.megaChainWait
	s.megaChainWait = 0
	if wVal != 0 {
		wSem = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, targetCB, wSem, wVal, e.semGPU, sigVal); err != nil {
		return 0, err
	}
	if dynSlot >= 0 {
		s.cbSig[dynSlot] = sigVal
	}
	return sigVal, nil
}

func (s *forwardBatchState) recordDynGDNMegaCB(l, wm int) (*hsa.PM4Recorder, int, error) {
	e := s.e
	targetCB, dynSlot, err := s.acquireCB()
	if err != nil {
		return nil, -1, err
	}
	e.hsaCtx.BeginCmd(targetCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(targetCB, "Decode/GDN_PartA", l)
	}
	e.cmdMegaGDNPartA(targetCB, s.st, l, s.T, s.args.commit, wm == 1)
	e.hsaCtx.RecordBarrierCompute(targetCB)
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Decode/GDN_MoE", l)
	}
	e.cmdGPURouterAndIndirectMoE(targetCB, l, s.T)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(targetCB)
	}
	if err := e.hsaCtx.EndCmd(targetCB); err != nil {
		return nil, -1, err
	}
	return targetCB, dynSlot, nil
}

func (s *forwardBatchState) runGDNMegaStep(l int) error {
	e := s.e
	sigVal, err := s.submitGDNMegaCB(l)
	if err != nil {
		return err
	}
	s.pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(l, s.T, s.prof)
	switch {
	case s.usePreRec && l+1 < e.Cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != e.Cfg.PLELayer:
		if err := s.chainNextGDN(sigVal, l); err != nil {
			return err
		}
	case e.GPUProf == nil && l+1 < e.Cfg.BlockCount:
		s.megaChainWait = sigVal
	default:
		var tWait time.Time
		if e.GPUProf != nil {
			tWait = time.Now()
		}
		if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
			return err
		}
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Decode/GDN", "WaitGPU_AfterDoorbell", float64(time.Since(tWait).Microseconds()))
			_ = e.GPUProf.Flush()
		}
	}
	if s.prof != nil {
		s.prof.GDNPartAMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	s.hasPrev = 1
	return nil
}

func (s *forwardBatchState) runGDNClassicStep(l int) error {
	e := s.e
	if s.usePreRec {
		wm := 0
		if s.pendingCPUMiss {
			wm = 1
			s.pendingCPUMiss = false
		}
		if err := e.hsaCtx.SubmitAndWait(0, e.preRecGDN[s.T-1][wm][e.gdnLayerIdx[l]]); err != nil {
			return err
		}
	} else if err := s.runGDNClassicDynCB(l); err != nil {
		return err
	}
	if s.prof != nil {
		s.prof.GDNPartAMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	return nil
}

func (s *forwardBatchState) runGDNClassicDynCB(l int) error {
	e := s.e
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Decode/GDN_PartA", l)
	}
	e.recordGDNLayerPartA(e.cbA, s.st, l, s.T, s.args.commit, s.pendingCPUMiss)
	s.pendingCPUMiss = false
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	return nil
}

type qsaStepPlan struct {
	l              int
	gl             *gpuLayer
	qIdx           int
	ks             *kvLayerStore
	pStart         int
	pEnd           int
	nWriteP        int
	shortCtx       bool
	useLayerGPUIdx bool
	qsaDoorbell    bool
	allResident    bool
	sealMinP       int
	sealMaxP       int
	needGen        uint32
	needPages      []int32
}

func (s *forwardBatchState) prepareQSAStep(l int) (*qsaStepPlan, error) {
	e := s.e
	cfg := &e.Cfg
	q := &qsaStepPlan{
		l:      l,
		gl:     &e.layers[l],
		qIdx:   e.qsaLayerIdx[l],
		ks:     s.st.kvLayers[l],
		pStart: s.basePos / 4,
		pEnd:   (s.basePos + s.T - 1) / 4,
	}
	if !e.kvQuant.IsSealKV() {
		var err error
		q.pStart, q.pEnd, err = e.ensureKVWritePages(s.st, l, s.basePos, s.T)
		if err != nil {
			return nil, err
		}
		q.nWriteP = q.pEnd - q.pStart + 1
	}
	q.shortCtx = (s.basePos + s.T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
	q.useLayerGPUIdx = !q.shortCtx && e.gpuDecodeIdxEnabled() && s.batchPos3DAddr == 0
	if q.useLayerGPUIdx && !s.layerGPUIdxPrepared {
		if errPrep := e.prepareGPUDecodeIdxStep(s.st, s.basePos, s.T); errPrep != nil {
			q.useLayerGPUIdx = false
		} else {
			s.layerGPUIdxPrepared = true
		}
	}
	if q.shortCtx {
		if !e.kvQuant.IsSealKV() {
			if err := e.ensureShortCtxResident(s.st, l, q.pStart); err != nil {
				return nil, err
			}
		}
		for t := range s.T {
			e.hWidths[t] = uint32(s.basePos + t + 1)
		}
	}
	if !e.kvQuant.IsSealKV() {
		decSlots := e.hKVDecSlot[q.qIdx]
		for pi := 0; pi < q.nWriteP; pi++ {
			decSlots[pi] = uint32(q.ks.pageToSlot[q.pStart+pi])
		}
	}
	q.qsaDoorbell = (q.shortCtx || q.useLayerGPUIdx) && s.useMega
	return q, nil
}

func (e *Engine) recordQSAFFNPrepClassic(cb *hsa.PM4Recorder, gl *gpuLayer, T int) {
	cfg := &e.Cfg
	e.recordHCReadBatch(cb, hcReadBatchArgs{T: T, normBDA: gl.hcFFNNorm, down: gl.hcFFNDown, up: gl.hcFFNUp, inj: gl.hcFFNInject, withInj: true, hasPrev: 1, espLayer: -1})
	e.cmdMatVecBatch(cb, gl.ffnGateInp, e.scX.Addr, e.scRouter.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnGateInpShexpGPU, e.scX.Addr, e.scShGateDot.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, T)
	e.cmdCopyF32(cb, e.scX.Addr, e.scXHost.Addr, T*cfg.D)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcShSwi := isa.ElemPushConst{AAddr: e.scShGate.Addr, BAddr: e.scShUp.Addr, CAddr: e.scShHid.Addr, Count: uint32(T * cfg.SharedFFNDim)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint64(uint32(unsafe.Sizeof(pcShSwi))), hsa.D3(uint32((T*cfg.SharedFFNDim+63)/64), 1, 1))
}

func (s *forwardBatchState) recordQSAPart1KV(cb *hsa.PM4Recorder, q *qsaStepPlan) error {
	e := s.e
	cfg := &e.Cfg
	if e.kvQuant.IsSealKV() {
		return e.cmdSealKVPrepAndSeal(cb, sealPrepArgs{st: s.st, layer: q.l, gl: q.gl, basePos: s.basePos, T: s.T, qFullAddr: e.scQFull.Addr, kInAddr: e.scKCur.Addr, vInAddr: e.scVCur.Addr, pos3DAddr: s.batchPos3DAddr, isDecode: true})
	}
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: q.gl.attnQNorm, KNormWAddr: q.gl.attnKNorm,
		KCacheAddr: s.st.qsaKCache[q.l].Addr, VCacheAddr: s.st.qsaVCache[q.l].Addr,
		KScaleAddr: s.st.qsaKScale[q.l].Addr, VScaleAddr: s.st.qsaVScale[q.l].Addr,
		BasePos: uint32(s.basePos), ResidentCells: uint32(s.st.residentCells),
		PageToSlotAddr: q.ks.pageToSlotBuf.Addr, RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		RoPEMScale: e.ropeMScale, KVFlags: e.kvFlags, Pos3DAddr: s.batchPos3DAddr,
	}
	if e.kvQuant == KVQuantINT8 {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(s.T), 1))
	} else {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormQuant, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(s.T), 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcGath := e.kvDirectTransferPC(s.st, q.l, e.kvDecSlotBuf[q.qIdx].Addr, 0, q.pStart, q.nWriteP)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(uint32(q.nWriteP), 1, 1))
	if q.pStart+q.nWriteP > q.ks.touchedPages {
		q.ks.touchedPages = q.pStart + q.nWriteP
	}
	return nil
}

func (s *forwardBatchState) recordQSAPart1Body(cb *hsa.PM4Recorder, q *qsaStepPlan) error {
	e := s.e
	gl := q.gl
	if s.useMega {
		e.cmdMegaQSAHC(cb, e.mega.qsaLayerIdx[q.l], s.T, s.pendingCPUMiss)
	} else {
		e.recordHCReadBatch(cb, hcReadBatchArgs{T: s.T, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: s.hasPrev, addCPUMiss: s.pendingCPUMiss, espLayer: q.l - 1})
	}
	s.pendingCPUMiss = false

	e.cmdMatVecBatch(cb, gl.attnQ, e.scX.Addr, e.scQFull.Addr, s.T)
	e.cmdMatVecBatch(cb, gl.attnK, e.scX.Addr, e.scKCur.Addr, s.T)
	e.cmdMatVecBatch(cb, gl.attnV, e.scX.Addr, e.scVCur.Addr, s.T)
	if !q.shortCtx {
		idxQDst := e.scIdxQ.Addr
		if q.useLayerGPUIdx {
			idxQDst = e.scDecIdxQDev.Addr
		}
		e.cmdMatVecBatch(cb, gl.idxQProj, e.scX.Addr, idxQDst, s.T)
	}
	e.cmdMatVecBatch(cb, gl.idxKProj, e.scX.Addr, e.scIdxKRaw.Addr, s.T)
	e.hsaCtx.RecordBarrierCompute(cb)

	if err := s.recordQSAPart1KV(cb, q); err != nil {
		return err
	}
	if !q.shortCtx && !q.useLayerGPUIdx {
		return nil
	}
	return s.recordQSAPart1FusedAttn(cb, q)
}

func (s *forwardBatchState) recordQSAPart1FusedAttn(cb *hsa.PM4Recorder, q *qsaStepPlan) error {
	e := s.e
	selBDA := e.scSelIdent.Addr
	if q.useLayerGPUIdx {
		if e.GPUProf != nil {
			e.GPUProf.SetScope("Decode/QSA_GPUIdx", q.l)
		}
		e.cmdGPUDecodeIdx(cb, gpuDecodeIdxArgs{st: s.st, layer: q.l, T: s.T, idxKCurBDA: e.scIdxKRaw.Addr, basePos: s.basePos, pos3DAddr: s.batchPos3DAddr})
		selBDA = e.scSel.Addr
	}
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Decode/QSA_Attn", q.l)
	}
	sysK, sysV, sysKSc, sysVSc, attnKVFlags := q.ks.sysBDAs(e.kvFlags)
	pcAttn := isa.QSAAttentionBatchPushConst{
		QFullAddr: e.scQFull.Addr, KCacheAddr: s.st.qsaKCache[q.l].Addr, VCacheAddr: s.st.qsaVCache[q.l].Addr,
		KScaleAddr: s.st.qsaKScale[q.l].Addr, VScaleAddr: s.st.qsaVScale[q.l].Addr,
		SelAddr: selBDA, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
		SelStride: QSASelStride, PageToSlotAddr: q.ks.pageToSlotBuf.Addr, KVFlags: attnKVFlags,
		SysKCacheAddr: sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
	}
	if e.kvQuant.IsSealKV() {
		e.cmdSealKVAttention(cb, sealAttnArgs{st: s.st, layer: q.l, qFullAddr: e.scQFull.Addr, selAddr: selBDA, widthsAddr: e.scWidths.Addr, outAddr: e.scQSAOut.Addr, selStride: QSASelStride, T: uint32(s.T)})
	} else {
		e.cmdQSAAttentionDecode(cb, &pcAttn, s.T)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdMatVecBatch(cb, q.gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, s.T)
	e.hsaCtx.RecordBarrierCompute(cb)
	if s.useMega {
		if e.GPUProf != nil {
			e.GPUProf.SetScope("Decode/QSA_MoE", q.l)
		}
		e.cmdMegaQSAFFNPrep(cb, e.mega.qsaLayerIdx[q.l], s.T)
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdGPURouterAndIndirectMoE(cb, q.l, s.T)
	} else {
		e.recordQSAFFNPrepClassic(cb, q.gl, s.T)
	}
	return nil
}

func (s *forwardBatchState) submitQSAPart1(qsaCB *hsa.PM4Recorder, qsaSlot int, q *qsaStepPlan) error {
	if q.qsaDoorbell {
		return s.submitQSAPart1Doorbell(qsaCB, qsaSlot, q)
	}
	e := s.e
	if s.megaChainWait != 0 {
		e.semSeq++
		qsaSigVal := e.semSeq
		wVal := s.megaChainWait
		s.megaChainWait = 0
		if err := e.hsaCtx.SubmitTimeline(0, qsaCB, e.semGPU, wVal, e.semGPU, qsaSigVal); err != nil {
			return err
		}
		if err := e.hsaCtx.WaitTimeline(e.semGPU, qsaSigVal, math.MaxUint64); err != nil {
			return err
		}
	} else if err := e.hsaCtx.SubmitAndWait(0, qsaCB); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	return nil
}

func (s *forwardBatchState) submitQSAPart1Doorbell(qsaCB *hsa.PM4Recorder, qsaSlot int, q *qsaStepPlan) error {
	e := s.e
	e.semSeq++
	qsaSigVal := e.semSeq
	var wSem *hsa.Timeline
	wVal := s.megaChainWait
	s.megaChainWait = 0
	if wVal != 0 {
		wSem = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, qsaCB, wSem, wVal, e.semGPU, qsaSigVal); err != nil {
		return err
	}
	s.cbSig[qsaSlot] = qsaSigVal
	s.pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(q.l, s.T, s.prof)
	if s.usePreRec && q.l+1 < e.Cfg.BlockCount && !e.layers[q.l+1].isQSA && q.l+1 != e.Cfg.PLELayer {
		if err := s.chainNextGDN(qsaSigVal, q.l); err != nil {
			return err
		}
	}
	var tWait time.Time
	if e.GPUProf != nil {
		tWait = time.Now()
	}
	if err := e.hsaCtx.WaitTimeline(e.semGPU, qsaSigVal, math.MaxUint64); err != nil {
		return err
	}
	s.cbSig[qsaSlot] = 0
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/QSA", "WaitGPU_AfterDoorbell", float64(time.Since(tWait).Microseconds()))
		_ = e.GPUProf.Flush()
	}
	return nil
}

func (s *forwardBatchState) initQSANeedPages(q *qsaStepPlan) {
	e := s.e
	q.sealMinP, q.sealMaxP = 0, q.pEnd+1
	if e.kvQuant.IsSealKV() {
		q.sealMinP = isa.SealKVSinkTokens / 4
		q.sealMaxP = s.st.sealLayers[q.l].sealedEnd / 4
	}
	q.allResident = !e.kvQuant.IsSealKV() && q.pEnd < q.ks.resPages
	if q.allResident {
		for p := 0; p <= q.pEnd; p++ {
			if q.ks.pageToSlot[p] < 0 {
				q.allResident = false
				break
			}
		}
	}
	if q.allResident {
		return
	}
	if len(e.qsaNeedGen) <= q.pEnd {
		e.qsaNeedGen = make([]uint32, max(q.pEnd+1024, len(e.qsaNeedGen)*2))
	}
	e.qsaNeedCur++
	if e.qsaNeedCur == 0 {
		clear(e.qsaNeedGen)
		e.qsaNeedCur = 1
	}
	q.needGen = e.qsaNeedCur
	q.needPages = e.qsaNeedPages[:0]
	if !e.kvQuant.IsSealKV() {
		for p := q.pStart; p <= q.pEnd; p++ {
			e.qsaNeedGen[p] = q.needGen
			q.needPages = append(q.needPages, int32(p))
		}
	}
}

func (e *Engine) addQSANeedPage(q *qsaStepPlan, lp int32) {
	if q.allResident {
		return
	}
	p := int(lp)
	if e.kvQuant.IsSealKV() && (p < q.sealMinP || p >= q.sealMaxP) {
		return
	}
	if p >= len(e.qsaNeedGen) {
		grown := make([]uint32, p+1024)
		copy(grown, e.qsaNeedGen)
		e.qsaNeedGen = grown
	}
	if e.qsaNeedGen[p] != q.needGen {
		e.qsaNeedGen[p] = q.needGen
		q.needPages = append(q.needPages, lp)
	}
}

func (s *forwardBatchState) scoreQSAHostIndexer(q *qsaStepPlan) {
	e := s.e
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	qDim := cfg.IdxHeads * kd
	totalBlocks := len(s.st.idxPooled[q.l]) / kd
	var qBuf [MaxBatchT * 8 * 128]float32
	qSlice := qBuf[:s.T*qDim]
	for t := range s.T {
		pos := s.basePos + t
		qOff := t * qDim
		copy(qSlice[qOff:qOff+qDim], e.hIdxQ[qOff:qOff+qDim])
		for ih := 0; ih < cfg.IdxHeads; ih++ {
			iq := qSlice[qOff+ih*kd : qOff+(ih+1)*kd]
			rmsNormCPU(iq, iq, q.gl.idxQNorm, cfg.RMSNormEps)
			applyPartialMRoPEYaRNCPU(iq, s.st.ropePos3D(pos), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
		}
	}
	var tSub time.Time
	if s.prof != nil {
		tSub = time.Now()
		s.prof.QSAIdxPrepMS += float64(tSub.Sub(s.t0).Microseconds()) / 1000.0
	}
	needScores := s.T * totalBlocks
	if cap(e.qsaScoreScratch) < needScores {
		e.qsaScoreScratch = make([]float32, needScores)
	}
	scoreBuf := e.qsaScoreScratch[:needScores]
	if totalBlocks > 0 {
		if e.optInFast {
			s.st.syncIdxPooledS8(q.l, kd)
			e.cpuPool.ScoreQSABlocksS8(qSlice, s.st.idxPooledS8[q.l][:totalBlocks*kd], s.st.idxPooledSc[q.l][:totalBlocks], scoreBuf, cpuBatchDims(s.T, cfg.IdxHeads, kd, totalBlocks))
		} else {
			e.cpuPool.ScoreQSABlocks(qSlice, s.st.idxPooled[q.l][:totalBlocks*kd], scoreBuf, cpuBatchDims(s.T, cfg.IdxHeads, kd, totalBlocks))
		}
	}
	if s.prof != nil {
		nowSub := time.Now()
		s.prof.QSAIdxScoMS += float64(nowSub.Sub(tSub).Microseconds()) / 1000.0
	}
	s.selectQSATopKAndPages(q, scoreBuf, totalBlocks)
}

func (s *forwardBatchState) appendQSASelectedBlocks(q *qsaStepPlan, selBase int, blocks []int32) int {
	ratio := s.e.Cfg.CompressRatio
	idx := 0
	for _, b32 := range blocks {
		s.e.addQSANeedPage(q, b32)
		baseCell := uint32(b32) * uint32(ratio)
		for j := 0; j < ratio; j++ {
			s.e.hSel[selBase+idx] = baseCell + uint32(j)
			idx++
		}
	}
	return idx
}

func (s *forwardBatchState) fillQSATopKToken(q *qsaStepPlan, t int, scores []float32, chosenFlat []int32, chosenCnt int, chosenBuf *[512]int) {
	e := s.e
	cfg := &e.Cfg
	nKV := s.basePos + t + 1
	selBase := t * QSASelStride
	if nKV <= cfg.IdxTopK+cfg.CompressRatio-1 {
		e.hWidths[t] = uint32(nKV)
		for p := range nKV {
			e.hSel[selBase+p] = uint32(p)
		}
		for pg := 0; pg <= (nKV-1)/4; pg++ {
			e.addQSANeedPage(q, int32(pg))
		}
		return
	}
	var tSel time.Time
	if s.prof != nil {
		tSel = time.Now()
	}
	topBMax := cfg.IdxTopK / cfg.CompressRatio
	nBlocksT := len(scores)
	var idx int
	if topBMax <= 512 && nBlocksT > 0 {
		idx = s.appendQSASelectedBlocks(q, selBase, chosenFlat[:chosenCnt])
	} else {
		for _, b := range selectTopKBlocks(scores, 0, min(topBMax, nBlocksT), chosenBuf[:0]) {
			e.addQSANeedPage(q, int32(b))
			baseCell := uint32(b * cfg.CompressRatio)
			for j := 0; j < cfg.CompressRatio; j++ {
				e.hSel[selBase+idx] = baseCell + uint32(j)
				idx++
			}
		}
	}
	if nBlocksT*cfg.CompressRatio < nKV {
		e.addQSANeedPage(q, int32(nBlocksT))
		for p := nBlocksT * cfg.CompressRatio; p < nKV; p++ {
			e.hSel[selBase+idx] = uint32(p)
			idx++
		}
	}
	e.hWidths[t] = uint32(idx)
	if s.prof != nil {
		s.prof.QSAIdxSelMS += float64(time.Since(tSel).Microseconds()) / 1000.0
	}
}

func (s *forwardBatchState) selectQSATopKAndPages(q *qsaStepPlan, scoreBuf []float32, totalBlocks int) {
	e := s.e
	cfg := &e.Cfg
	topBMax := cfg.IdxTopK / cfg.CompressRatio
	var nBlocksTok [MaxBatchT]int32
	var chosenFlat [MaxBatchT * 512]int32
	var chosenCnt [MaxBatchT]int32
	needParallelTopK := false
	for t := range s.T {
		nKV := s.basePos + t + 1
		if nKV > cfg.IdxTopK+cfg.CompressRatio-1 {
			nBlocksTok[t] = int32(min(nKV/cfg.CompressRatio, totalBlocks))
			needParallelTopK = true
		}
	}
	if needParallelTopK && topBMax <= 512 && totalBlocks > 0 {
		var tTK time.Time
		if s.prof != nil {
			tTK = time.Now()
		}
		e.cpuPool.SelectTopKBatch(scoreBuf, nBlocksTok[:s.T], chosenFlat[:s.T*topBMax], chosenCnt[:s.T], topKArgs(totalBlocks, topBMax, s.T))
		if s.prof != nil {
			s.prof.QSAIdxTopKMS += float64(time.Since(tTK).Microseconds()) / 1000.0
		}
	}
	var chosenBuf [512]int
	for t := range s.T {
		nBlocksT := int(nBlocksTok[t])
		var rowScores []float32
		if totalBlocks > 0 {
			rowScores = scoreBuf[t*totalBlocks : t*totalBlocks+nBlocksT]
		}
		s.fillQSATopKToken(q, t, rowScores, chosenFlat[t*topBMax:(t+1)*topBMax], int(chosenCnt[t]), &chosenBuf)
	}
}

type qsaSysKV struct {
	sysK, sysV, sysKSc, sysVSc uint64
	attnKVFlags                uint32
}

func (s *forwardBatchState) runQSAAttnPerToken(q *qsaStepPlan, sys qsaSysKV) error {
	e := s.e
	cfg := &e.Cfg
	for ti := range s.T {
		w := int(e.hWidths[ti])
		selBase := ti * QSASelStride
		seen := make(map[int32]struct{}, 520)
		var tokPages []int32
		for j := range w {
			pg := int32(e.hSel[selBase+j] >> 2)
			if e.kvQuant.IsSealKV() && (int(pg) < q.sealMinP || int(pg) >= q.sealMaxP) {
				continue
			}
			if _, ok := seen[pg]; !ok {
				seen[pg] = struct{}{}
				tokPages = append(tokPages, pg)
			}
		}
		if err := e.ensurePagesResidentForAttn(s.st, q.l, tokPages); err != nil {
			return err
		}
		e.hsaCtx.BeginCmd(e.cbA)
		pcA := isa.QSAAttentionBatchPushConst{
			QFullAddr:  e.scQFull.Addr + uint64(ti)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
			KCacheAddr: s.st.qsaKCache[q.l].Addr, VCacheAddr: s.st.qsaVCache[q.l].Addr,
			KScaleAddr: s.st.qsaKScale[q.l].Addr, VScaleAddr: s.st.qsaVScale[q.l].Addr,
			SelAddr: e.scSel.Addr + uint64(ti)*QSASelStride*4, WidthsAddr: e.scWidths.Addr + uint64(ti)*4,
			OutAddr:   e.scQSAOut.Addr + uint64(ti)*uint64(cfg.NHead*cfg.HeadDim)*4,
			SelStride: QSASelStride, PageToSlotAddr: q.ks.pageToSlotBuf.Addr, KVFlags: sys.attnKVFlags,
			SysKCacheAddr: sys.sysK, SysVCacheAddr: sys.sysV, SysKScaleAddr: sys.sysKSc, SysVScaleAddr: sys.sysVSc,
		}
		if e.kvQuant.IsSealKV() {
			e.cmdSealKVAttention(e.cbA, sealAttnArgs{st: s.st, layer: q.l, qFullAddr: pcA.QFullAddr, selAddr: pcA.SelAddr, widthsAddr: pcA.WidthsAddr, outAddr: pcA.OutAddr, selStride: QSASelStride, T: 1})
		} else {
			e.cmdQSAAttentionDecode(e.cbA, &pcA, 1)
		}
		if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
			return err
		}
		if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
			return err
		}
	}
	return nil
}

func (s *forwardBatchState) prepareQSAPart2Pages(q *qsaStepPlan, attnPerTok bool, sys qsaSysKV) (int, error) {
	e := s.e
	if attnPerTok {
		return 0, s.runQSAAttnPerToken(q, sys)
	}
	if len(q.needPages) == 0 {
		return 0, nil
	}
	var tKVP time.Time
	if s.prof != nil {
		tKVP = time.Now()
	}
	kvMissCnt, err := e.prepareMissPagesForAttn(s.st, q.l, q.needPages)
	if err != nil {
		return 0, err
	}
	if s.prof != nil {
		s.prof.KVPrepMS += float64(time.Since(tKVP).Microseconds()) / 1000.0
		s.prof.KVPageMisses += int64(kvMissCnt)
		s.prof.KVPageHits += int64(len(q.needPages) - kvMissCnt)
	}
	return kvMissCnt, nil
}

func (s *forwardBatchState) submitQSAPart2Mega(q *qsaStepPlan) error {
	e := s.e
	e.semSeq++
	sigVal := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, e.cbA, nil, 0, e.semGPU, sigVal); err != nil {
		return err
	}
	s.pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(q.l, s.T, s.prof)
	if s.usePreRec && q.l+1 < e.Cfg.BlockCount && !e.layers[q.l+1].isQSA && q.l+1 != e.Cfg.PLELayer {
		if err := s.chainNextGDN(sigVal, q.l); err != nil {
			return err
		}
	}
	if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	if s.prof != nil {
		s.prof.QSAPart2MS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	s.hasPrev = 1
	return nil
}

func (s *forwardBatchState) runQSAPart2(q *qsaStepPlan) (bool, error) {
	e := s.e
	attnPerTok := len(q.needPages) > q.ks.resPages
	var sys qsaSysKV
	sys.sysK, sys.sysV, sys.sysKSc, sys.sysVSc, sys.attnKVFlags = q.ks.sysBDAs(e.kvFlags)
	kvMissCnt, err := s.prepareQSAPart2Pages(q, attnPerTok, sys)
	if err != nil {
		return false, err
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Decode/QSA_Part2", q.l)
	}
	if !attnPerTok {
		if kvMissCnt > 0 {
			pcSc := e.kvDirectTransferPC(s.st, q.l, e.kvSlotMapBuf.Addr, e.kvLogMapBuf.Addr, 0, kvMissCnt)
			_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVScatter, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(kvMissCnt), 1, 1))
			e.hsaCtx.RecordBarrierCompute(e.cbA)
		}
		pcAttn := isa.QSAAttentionBatchPushConst{
			QFullAddr: e.scQFull.Addr, KCacheAddr: s.st.qsaKCache[q.l].Addr, VCacheAddr: s.st.qsaVCache[q.l].Addr,
			KScaleAddr: s.st.qsaKScale[q.l].Addr, VScaleAddr: s.st.qsaVScale[q.l].Addr,
			SelAddr: e.scSel.Addr, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
			SelStride: QSASelStride, PageToSlotAddr: q.ks.pageToSlotBuf.Addr, KVFlags: sys.attnKVFlags,
			SysKCacheAddr: sys.sysK, SysVCacheAddr: sys.sysV, SysKScaleAddr: sys.sysKSc, SysVScaleAddr: sys.sysVSc,
		}
		if e.kvQuant.IsSealKV() {
			e.cmdSealKVAttention(e.cbA, sealAttnArgs{st: s.st, layer: q.l, qFullAddr: e.scQFull.Addr, selAddr: e.scSel.Addr, widthsAddr: e.scWidths.Addr, outAddr: e.scQSAOut.Addr, selStride: QSASelStride, T: uint32(s.T)})
		} else {
			e.cmdQSAAttentionDecode(e.cbA, &pcAttn, s.T)
		}
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	e.cmdMatVecBatch(e.cbA, q.gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, s.T)
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	if s.useMega {
		e.cmdMegaQSAFFNPrep(e.cbA, e.mega.qsaLayerIdx[q.l], s.T)
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		e.cmdGPURouterAndIndirectMoE(e.cbA, q.l, s.T)
	} else {
		e.recordQSAFFNPrepClassic(e.cbA, q.gl, s.T)
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return false, err
	}
	if s.useMega {
		return true, s.submitQSAPart2Mega(q)
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return false, err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	return false, nil
}

func (s *forwardBatchState) runQSALayerStep(l int) (bool, error) {
	e := s.e
	if s.prof != nil {
		s.t0 = time.Now()
	}
	q, err := s.prepareQSAStep(l)
	if err != nil {
		return false, err
	}
	qsaCB, qsaSlot, err := s.acquireCB()
	if err != nil {
		return false, err
	}
	e.hsaCtx.BeginCmd(qsaCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(qsaCB, "Decode/QSA_Part1", l)
	}
	if err := s.recordQSAPart1Body(qsaCB, q); err != nil {
		return false, err
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(qsaCB)
	}
	if err := e.hsaCtx.EndCmd(qsaCB); err != nil {
		return false, err
	}
	if err := s.submitQSAPart1(qsaCB, qsaSlot, q); err != nil {
		return false, err
	}
	if s.prof != nil {
		s.prof.QSAPart1MS += float64(time.Since(s.t0).Microseconds()) / 1000.0
		s.t0 = time.Now()
	}
	e.updateHostIdxLayer(s.st, hostIdxUpdateArgs{l: l, basePos: s.basePos, T: s.T, rawSrc: e.hIdxKRaw, commit: s.args.commit, syncS8: q.useLayerGPUIdx})
	s.initQSANeedPages(q)
	if !q.shortCtx && !q.useLayerGPUIdx {
		s.scoreQSAHostIndexer(q)
	}
	if s.prof != nil {
		s.prof.QSAIdxMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
		s.t0 = time.Now()
	}
	if q.qsaDoorbell {
		if s.prof != nil {
			s.prof.QSAPart2MS += float64(time.Since(s.t0).Microseconds()) / 1000.0
		}
		s.hasPrev = 1
		return true, nil
	}
	if !q.allResident {
		e.qsaNeedPages = q.needPages
	}
	if !q.shortCtx && !q.useLayerGPUIdx {
		done, err := s.runQSAPart2(q)
		if err != nil || done {
			return done, err
		}
	}
	if s.prof != nil {
		s.prof.QSAPart2MS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	return false, nil
}
