package engine

import (
	"math"
	"sync/atomic"
	"time"

	"github.com/sasasin/sinference/internal/hsa"
)

func (e *Engine) ensureShortCtxResident(st *SessionState, l, pStart int) error {
	ks := st.kvLayers[l]
	var shortMiss []int32
	for p := range pStart {
		if ks.pageToSlot[p] < 0 {
			shortMiss = append(shortMiss, int32(p))
		}
	}
	if len(shortMiss) == 0 {
		return nil
	}
	mSlots := make([]uint32, 0, len(shortMiss))
	for _, lp := range shortMiss {
		vs, _ := ks.PinOrAlloc(lp)
		mSlots = append(mSlots, uint32(vs))
	}
	return e.stageMissPagesToVRAM(st, l, shortMiss, mSlots, false)
}

func (e *Engine) prepareChain47KVPages(st *SessionState, basePos, T int, shortCtxAll bool) error {
	if e.kvQuant.IsSealKV() {
		return e.preSealPendingDecodeBlocks(st, basePos, T)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		pStart, pEnd, err := e.ensureKVWritePages(st, l, basePos, T)
		if err != nil {
			return err
		}
		if shortCtxAll {
			if err := e.ensureShortCtxResident(st, l, pStart); err != nil {
				return err
			}
		}
		ks := st.kvLayers[l]
		if pEnd+1 > ks.touchedPages {
			ks.touchedPages = pEnd + 1
		}
	}
	return nil
}

func (e *Engine) selectChain47Mode(greedyArgmax, gpuSample bool) int {
	if greedyArgmax && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil {
		return 0
	}
	if gpuSample && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil {
		return 2
	}
	return 1
}

func (e *Engine) unblockChain47Layers(syncMode int) {
	ms := e.mega
	e.signalLayerDone(0)
	if syncMode == syncModeEvent || syncMode == syncModeFast {
		for dl := 1; dl < e.Cfg.BlockCount; dl++ {
			e.signalLayerDone(dl)
		}
		return
	}
	for dl := 0; dl < e.Cfg.BlockCount; dl++ {
		atomic.StoreUint32(&ms.hCPUDoneSeq[dl*32], 0xFFFFFFFF)
	}
}

func (e *Engine) runChain47LayerSyncLoop(syncMode, T int, curWinSeq uint32, prof *DecodeProfile) int {
	if syncMode == syncModeSparse {
		e.runSparseCPUMissLoop(T, curWinSeq, prof)
		return syncModeSparse
	}
	for l := 1; l < e.Cfg.BlockCount; l++ {
		var tL time.Time
		if prof != nil {
			tL = time.Now()
		}
		switch syncMode {
		case syncModeFast:
			e.waitDoorbellAndRunCPUMissesFast(l, T, curWinSeq, prof)
		case syncModeEvent:
			_ = e.waitDoorbellAndRunCPUMisses(l, T, prof)
		case syncModeIndirect:
			e.waitDoorbellAndRunCPUMissesIndirect(l, T, curWinSeq, prof)
		}
		if prof != nil {
			dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
			if e.layers[l].isQSA {
				prof.QSAPart1MS += dtMS
			} else {
				prof.GDNPartAMS += dtMS
			}
		}
	}
	if syncMode == syncModeFast {
		return syncModeFast
	}
	if syncMode == syncModeIndirect {
		// All 48 layers' ChosenEID lines are already fenced: overlap RecordAccess with GPU LMHead!
		e.recordDeferredAdaptAndMetrics(T, false)
	}
	return -1
}

func (s *forwardBatchState) submitChain47SingleCB(shortCtxAll bool, mode int, tChain time.Time) (uint64, int, error) {
	e := s.e
	ms := e.mega
	syncMode := e.currentSyncMode()
	var curWinSeq uint32
	if syncMode == syncModeEvent || syncMode == syncModeFast {
		for l := 0; l < e.Cfg.BlockCount; l++ {
			ms.layerEv[l].Reset()
		}
		if syncMode == syncModeFast {
			ms.winSeq++
			curWinSeq = ms.winSeq
			ms.hWinSeq[0] = curWinSeq
		}
	} else {
		ms.layerEv[0].Reset()
		ms.winSeq++
		curWinSeq = ms.winSeq
		ms.hWinSeq[0] = curWinSeq
	}
	e.semSeq++
	curSig := e.semSeq
	chainCB := ms.preRecChain47[s.T-1][0][mode]
	if !shortCtxAll {
		chainCB = ms.preRecChain47Long[s.T-1][mode]
		if s.prof != nil {
			s.prof.Long1CBHits++
		}
	}
	var wSem *hsa.Timeline
	if s.megaChainWait != 0 {
		wSem = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, chainCB, wSem, s.megaChainWait, e.semGPU, curSig); err != nil {
		return 0, -1, err
	}
	// TDR / hang safety valve: if PLE read or anything panics/returns early, unblock all waiting GPU layers immediately!
	chainCompleted := false
	defer func() {
		if !chainCompleted {
			e.unblockChain47Layers(syncMode)
		}
	}()
	_, _ = e.waitDoorbellAndRunCPUMissesFull(0, s.T, s.prof, true, syncMode != syncModeEvent)
	if err := s.finishPLEMisses(); err != nil {
		return 0, -1, err
	}
	e.signalLayerDone(0)
	if s.prof != nil {
		s.prof.GDNPartAMS += float64(time.Since(tChain).Microseconds()) / 1000.0
	}
	deferredPostWaitMode := e.runChain47LayerSyncLoop(syncMode, s.T, curWinSeq, s.prof)
	chainCompleted = true
	return curSig, deferredPostWaitMode, nil
}

func (s *forwardBatchState) submitChain47MultiLoop(mode int) (uint64, error) {
	e := s.e
	cfg := &e.Cfg
	var curSig uint64
	for l := 1; l < cfg.BlockCount; l++ {
		var tL time.Time
		if s.prof != nil {
			tL = time.Now()
		}
		wm := 0
		if e.waitDoorbellAndRunCPUMisses(l, s.T, s.prof) {
			wm = 1
		}
		nextSig, err := s.submitChainNextCB(l, wm, mode)
		if err != nil {
			return 0, err
		}
		if nextSig != 0 {
			curSig = nextSig
		}
		if s.prof != nil {
			dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
			if e.layers[l].isQSA {
				s.prof.QSAPart1MS += dtMS
			} else {
				s.prof.GDNPartAMS += dtMS
			}
		}
	}
	return curSig, nil
}

func (s *forwardBatchState) submitChainNextCB(l, wm, mode int) (uint64, error) {
	e := s.e
	ms := e.mega
	if l+1 < e.Cfg.BlockCount {
		var nextCB *hsa.PM4Recorder
		if e.layers[l+1].isQSA {
			nextCB = ms.preRecFullQSA[s.T-1][wm][e.qsaLayerIdx[l+1]]
		} else {
			nextCB = ms.preRecFullGDN[s.T-1][wm][e.gdnLayerIdx[l+1]]
		}
		return 0, e.hsaCtx.SubmitTimeline(0, nextCB, nil, 0, nil, 0)
	}
	e.semSeq++
	sig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, ms.preRecLMHead[s.T-1][wm][mode], nil, 0, e.semGPU, sig); err != nil {
		return 0, err
	}
	return sig, nil
}

func (s *forwardBatchState) submitChain47MultiCB(mode int, tChain time.Time) (uint64, error) {
	e := s.e
	ms := e.mega
	cfg := &e.Cfg
	var wSem *hsa.Timeline
	if s.megaChainWait != 0 {
		wSem = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, ms.preRecFullGDN[s.T-1][0][0], wSem, s.megaChainWait, nil, 0); err != nil {
		return 0, err
	}
	hasMiss := e.waitDoorbellAndRunCPUMisses(0, s.T, s.prof)
	if err := s.finishPLEMisses(); err != nil {
		return 0, err
	}
	wmPLE := 0
	if hasMiss {
		wmPLE = 1
		hasMiss = false
	}
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		if err := e.hsaCtx.SubmitTimeline(0, ms.preRecPLE[s.T-1][wmPLE], nil, 0, nil, 0); err != nil {
			return 0, err
		}
	}
	wm1 := 0
	if hasMiss {
		wm1 = 1
	}
	if err := e.hsaCtx.SubmitTimeline(0, ms.preRecFullGDN[s.T-1][wm1][e.gdnLayerIdx[1]], nil, 0, nil, 0); err != nil {
		return 0, err
	}
	if s.prof != nil {
		s.prof.GDNPartAMS += float64(time.Since(tChain).Microseconds()) / 1000.0
	}
	return s.submitChain47MultiLoop(mode)
}

type hostIdxUpdateArgs struct {
	l       int
	basePos int
	T       int
	rawSrc  []float32
	commit  bool
	syncS8  bool
}

func (e *Engine) updateHostIdxLayer(st *SessionState, a hostIdxUpdateArgs) {
	cfg := &e.Cfg
	gl := &e.layers[a.l]
	kd := cfg.IdxKeyDim
	var meanK [128]float32
	var pooled [128]float32
	for t := range a.T {
		pos := a.basePos + t
		rawK := make([]float32, kd)
		copy(rawK, a.rawSrc[t*kd:(t+1)*kd])
		st.idxKRaw[a.l].Append(rawK)
		if pos == 0 {
			rmsNormCPU(st.idxDead[a.l], rawK, gl.idxKNorm, cfg.RMSNormEps)
			if e.ropeMScale != 1.0 {
				for d := 0; d < cfg.RoPEDim; d++ {
					st.idxDead[a.l][d] *= e.ropeMScale
				}
			}
		}
		nKV := pos + 1
		if nKV%cfg.CompressRatio != 0 {
			continue
		}
		b := nKV/cfg.CompressRatio - 1
		clear(meanK[:kd])
		for j := 0; j < cfg.CompressRatio; j++ {
			src := st.idxKRaw[a.l].Get(b*cfg.CompressRatio + j)
			for d := range kd {
				meanK[d] += src[d]
			}
		}
		invR := float32(1.0 / float64(cfg.CompressRatio))
		for d := range kd {
			meanK[d] *= invR
		}
		rmsNormCPU(pooled[:kd], meanK[:kd], gl.idxKNorm, cfg.RMSNormEps)
		applyPartialMRoPEYaRNCPU(pooled[:kd], st.ropePos3D(b*cfg.CompressRatio), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
		st.idxPooled[a.l] = append(st.idxPooled[a.l], pooled[:kd]...)
	}
	if a.commit {
		st.idxKRaw[a.l].PrunePooled(a.basePos+a.T, cfg.CompressRatio, false)
	}
	if a.syncS8 {
		st.idxPoolS8Synced[a.l] = len(st.idxPooled[a.l]) / kd
	}
}

func (s *forwardBatchState) finalizeChain47Output(mode int) []float32 {
	e := s.e
	tCopy := time.Now()
	if e.mtp != nil {
		copy(s.st.LastR[:s.T*e.Cfg.HCD], e.hR[:s.T*e.Cfg.HCD])
	}
	if mode == 0 {
		for t := range s.T {
			s.args.outTopIDs[t] = int32(e.hTop1Out[t*4])
		}
		if s.prof != nil {
			s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil
	}
	if mode == 2 {
		if s.prof != nil {
			s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil
	}
	if s.args.borrowLogits {
		return e.hLogits[:s.T*e.Cfg.VocabSize]
	}
	out := make([]float32, s.T*e.Cfg.VocabSize)
	copy(out, e.hLogits[:s.T*e.Cfg.VocabSize])
	if s.prof != nil {
		s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
	}
	return out
}

func (s *forwardBatchState) prepareChain47CB(shortCtxAll, useSingleCB bool, mode int) bool {
	e := s.e
	switch {
	case !shortCtxAll:
		if err := e.prepareGPUDecodeIdxStep(s.st, s.basePos, s.T); err != nil {
			return false
		}
		return e.ensurePreRecChain47Long(s.st, s.T, mode) == nil
	case useSingleCB:
		return e.ensurePreRecChain47(s.st, s.T, mode) == nil
	default:
		return e.ensurePreRecFullChain(s.st, s.T, mode) == nil
	}
}

func (s *forwardBatchState) tryFastChain47(shortCtxAll, useSingleCB bool) (bool, []float32, error) {
	e := s.e
	mode := e.selectChain47Mode(s.args.greedyArgmax, s.args.gpuSample)
	var tChain time.Time
	if s.prof != nil {
		tChain = time.Now()
	}
	if err := e.prepareChain47KVPages(s.st, s.basePos, s.T, shortCtxAll); err != nil {
		return false, nil, err
	}
	if !s.prepareChain47CB(shortCtxAll, useSingleCB, mode) {
		return false, nil, nil
	}
	e.hLiveBasePos[0] = uint32(s.basePos)
	if shortCtxAll {
		for t := range s.T {
			e.hWidths[t] = uint32(s.basePos + t + 1)
		}
	}
	var curSig uint64
	deferredPostWaitMode := -1
	var err error
	if useSingleCB {
		curSig, deferredPostWaitMode, err = s.submitChain47SingleCB(shortCtxAll, mode, tChain)
	} else {
		curSig, err = s.submitChain47MultiCB(mode, tChain)
	}
	if err != nil {
		return false, nil, err
	}
	var tLM time.Time
	if s.prof != nil {
		tLM = time.Now()
	}
	if err := e.hsaCtx.WaitTimeline(e.semGPU, curSig, math.MaxUint64); err != nil {
		return false, nil, err
	}
	if deferredPostWaitMode == syncModeSparse || deferredPostWaitMode == syncModeFast {
		e.recordDeferredAdaptAndMetrics(s.T, true)
	}
	if s.prof != nil {
		s.prof.LMHeadMS += float64(time.Since(tLM).Microseconds()) / 1000.0
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		qBase := e.qsaLayerIdx[l] * MaxBatchT * e.Cfg.IdxKeyDim
		e.updateHostIdxLayer(s.st, hostIdxUpdateArgs{l: l, basePos: s.basePos, T: s.T, rawSrc: e.hIdxKRaw[qBase:], commit: s.args.commit, syncS8: !shortCtxAll})
	}
	if !shortCtxAll {
		e.scheduleAsyncKVPromote(s.st, s.basePos, s.T, s.prof)
	}
	if s.args.commit {
		s.st.Pos += s.T
		if e.adapt != nil {
			e.adapt.StepWindow(e)
			e.Metrics.AdaptSwaps.Store(e.adapt.TotalSwaps())
		}
	}
	return true, s.finalizeChain47Output(mode), nil
}
