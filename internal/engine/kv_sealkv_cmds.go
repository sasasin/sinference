package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type sealDeferredJob struct {
	active       bool
	layer        int
	oldSealed    int
	targetSealed int
	stageBasePos int
	stageT       int
}

type sealPrepArgs struct {
	st            *SessionState
	layer         int
	gl            *gpuLayer
	basePos       int
	T             int
	qFullAddr     uint64
	kInAddr       uint64
	vInAddr       uint64
	pos3DAddr     uint64
	isDecode      bool
	deferSealToQ2 bool
}

type sealEncodeArgs struct {
	st            *SessionState
	layer         int
	oldSealed     int
	targetSealed  int
	stageMeanAddr uint64
	stageBasePos  int
	stageT        int
	isDecode      bool
	q2ThrottleWGs uint32
}

type sealAttnArgs struct {
	st             *SessionState
	layer          int
	qFullAddr      uint64
	selAddr        uint64
	widthsAddr     uint64
	outAddr        uint64
	selStride      uint32
	T              uint32
	padOutF16      uint32
	liveSealEndBDA uint64
}

type sealStageSelectiveArgs struct {
	st          *SessionState
	layer       int
	pStart      int
	pEnd        int
	stage2BDA   uint64
	stage2Bytes uint64
}

// cmdSealKVPrepAndSeal runs Q/K RMSNorm + YaRN RoPE + RHT256 rotation into exact FP16 Sink/Win,
// then seals any complete 16-token blocks older than the 256-token Recent Window.
func (e *Engine) cmdSealKVPrepAndSeal(cb *hsa.PM4Recorder, a sealPrepArgs) error {
	a.deferSealToQ2 = false
	_, err := e.cmdSealKVPrepAndSealEx(cb, a)
	return err
}

func (e *Engine) sealPreRotQEnabled() bool {
	return true
}

func (e *Engine) prepareSealStageCopy(cb *hsa.PM4Recorder, sl *sealLayerState, oldSealed, basePos, T int) (stageBasePos, stageT int, stagePrepAddr, stageMeanAddr uint64, err error) {
	preLen := 0
	stageBasePos = basePos
	stageT = T
	if basePos > oldSealed {
		preLen = basePos - oldSealed
		stageBasePos = oldSealed
		stageT = preLen + T
	}
	if err := e.ensureSealScratch(stageT, 0); err != nil {
		return 0, 0, 0, 0, err
	}
	if preLen > 0 {
		w0 := oldSealed & (isa.SealKVRingTokens - 1)
		firstPart := min(isa.SealKVRingTokens-w0, preLen)
		e.cmdCopyBytes(cb, sl.winBuf.Addr+uint64(w0)*sealTokBytes, e.sealStageKV.Addr, uint64(firstPart)*sealTokBytes)
		if secondPart := preLen - firstPart; secondPart > 0 {
			e.cmdCopyBytes(cb, sl.winBuf.Addr, e.sealStageKV.Addr+uint64(firstPart)*sealTokBytes, uint64(secondPart)*sealTokBytes)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	return stageBasePos, stageT, e.sealStageKV.Addr + uint64(preLen)*sealTokBytes, e.sealStageKV.Addr, nil
}

func (e *Engine) cmdSealKVPrepAndSealEx(cb *hsa.PM4Recorder, a sealPrepArgs) (sealDeferredJob, error) {
	cfg := &e.Cfg
	sl := a.st.sealLayers[a.layer]
	oldSealed := sl.sealedEnd
	newEnd := a.basePos + a.T
	e.sealStageActive = false
	e.sealStageBasePos = 0

	targetSealed := oldSealed
	if newEnd >= isa.SealKVSinkTokens+isa.SealKVWindowTokens+isa.SealKVBlockTokens {
		cand := ((newEnd - isa.SealKVWindowTokens) / isa.SealKVBlockTokens) * isa.SealKVBlockTokens
		if cand > targetSealed {
			targetSealed = cand
		}
	}

	useStage := (newEnd-oldSealed) >= isa.SealKVRingTokens || a.T > 240 || a.deferSealToQ2
	stageBasePos, stageT := a.basePos, a.T
	var stagePrepAddr, stageMeanAddr uint64
	if useStage {
		var err error
		stageBasePos, stageT, stagePrepAddr, stageMeanAddr, err = e.prepareSealStageCopy(cb, sl, oldSealed, a.basePos, a.T)
		if err != nil {
			return sealDeferredJob{}, err
		}
	}

	prepFlags := uint32(0)
	if e.sealPreRotQEnabled() {
		prepFlags = 1
	}
	pcPrep := isa.SealKVPrepPushConst{
		QFullAddr:       a.qFullAddr,
		KInAddr:         a.kInAddr,
		VInAddr:         a.vInAddr,
		QNormWAddr:      a.gl.attnQNorm,
		KNormWAddr:      a.gl.attnKNorm,
		SinkKVAddr:      sl.sinkBuf.Addr,
		WinKVAddr:       sl.winBuf.Addr,
		StageKVAddr:     stagePrepAddr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		Pos3DAddr:       a.pos3DAddr,
		BasePos:         uint32(a.basePos),
		T:               uint32(a.T),
		RoPEMScale:      e.ropeMScale,
		Flags:           prepFlags,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealPrep, unsafe.Pointer(&pcPrep), uint64(uint32(unsafe.Sizeof(pcPrep))), hsa.D3(uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	if targetSealed <= oldSealed {
		return sealDeferredJob{}, nil
	}
	if a.deferSealToQ2 && useStage {
		e.sealStageActive = true
		e.sealStageBasePos = stageBasePos
		return sealDeferredJob{
			active:       true,
			layer:        a.layer,
			oldSealed:    oldSealed,
			targetSealed: targetSealed,
			stageBasePos: stageBasePos,
			stageT:       stageT,
		}, nil
	}
	err := e.cmdSealEncodeRange(cb, sealEncodeArgs{
		st:            a.st,
		layer:         a.layer,
		oldSealed:     oldSealed,
		targetSealed:  targetSealed,
		stageMeanAddr: stageMeanAddr,
		stageBasePos:  stageBasePos,
		stageT:        stageT,
		isDecode:      a.isDecode,
	})
	return sealDeferredJob{}, err
}

func (e *Engine) prepareSealSlotMap(st *SessionState, l, pStart, nSealP int, isDecode bool) (uint64, error) {
	ks := st.kvLayers[l]
	qIdx := e.qsaLayerIdx[l]
	if isDecode && nSealP <= len(e.hKVDecSlot[qIdx]) {
		decSlots := e.hKVDecSlot[qIdx]
		for pi := range nSealP {
			decSlots[pi] = uint32(ks.pageToSlot[pStart+pi])
		}
		return e.kvDecSlotBuf[qIdx].Addr, nil
	}
	if err := e.ensureKVIndexMaps(nSealP); err != nil {
		return 0, err
	}
	for pi := range nSealP {
		e.hKVSlotMap[pi] = uint32(ks.pageToSlot[pStart+pi])
	}
	return e.kvSlotMapBuf.Addr, nil
}

func (e *Engine) sealEncPipe(bits int) *hsa.Kernel {
	if bits == 2 {
		return e.pipeSealEnc2
	}
	return e.pipeSealEnc4
}

func (e *Engine) recordSealBatchEncode(cb *hsa.PM4Recorder, a sealEncodeArgs, sTok, bTok int) {
	sl := a.st.sealLayers[a.layer]
	ks := a.st.kvLayers[a.layer]
	bBlk := bTok / isa.SealKVBlockTokens
	sBlk := sTok / isa.SealKVBlockTokens
	pcMean := isa.SealKVBlockMeanPushConst{
		WinKVAddr:    sl.winBuf.Addr,
		StageKVAddr:  a.stageMeanAddr,
		MeanAddr:     sl.meanBuf.Addr,
		ResNormAddr:  e.sealResNorm.Addr,
		ResScaleAddr: e.sealResScale.Addr,
		StartBlock:   uint32(sBlk),
		StageBasePos: uint32(a.stageBasePos),
		StageT:       uint32(a.stageT),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealMean, unsafe.Pointer(&pcMean), uint64(uint32(unsafe.Sizeof(pcMean))), hsa.D3(uint32(bBlk), 2, 2))
	e.hsaCtx.RecordBarrierCompute(cb)

	kBits, vBits := e.kvQuant.SealBits()
	totalJobs := uint32(bTok * 4)
	kWaves := isa.SealKVViterbiEncodeV2WavesPerWG(kBits)
	vWaves := isa.SealKVViterbiEncodeV2WavesPerWG(vBits)
	kGrid := (totalJobs + kWaves - 1) / kWaves
	vGrid := (totalJobs + vWaves - 1) / vWaves
	var kTot, kStride, vTot, vStride uint32
	if a.q2ThrottleWGs > 0 && kGrid > a.q2ThrottleWGs {
		kGrid, kTot, kStride = a.q2ThrottleWGs, totalJobs, a.q2ThrottleWGs
	}
	if a.q2ThrottleWGs > 0 && vGrid > a.q2ThrottleWGs {
		vGrid, vTot, vStride = a.q2ThrottleWGs, totalJobs, a.q2ThrottleWGs
	}
	pcEncK := isa.SealKVViterbiPushConst{
		ResNormAddr:    e.sealResNorm.Addr,
		ResScaleAddr:   e.sealResScale.Addr,
		CodebookAddr:   e.sealCodebookBuf.Addr,
		CacheCodeAddr:  a.st.qsaKCache[a.layer].Addr,
		CacheScaleAddr: a.st.qsaKScale[a.layer].Addr,
		PageToSlotAddr: ks.pageToSlotBuf.Addr,
		SysDirAddr:     ks.sysDirBuf.Addr,
		StartTok:       uint32(sTok),
		Side:           0,
		TotalJobs:      kTot,
		GridStride:     kStride,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.sealEncPipe(kBits), unsafe.Pointer(&pcEncK), uint64(uint32(unsafe.Sizeof(pcEncK))), hsa.D3(kGrid, 1, 1))
	pcEncV := isa.SealKVViterbiPushConst{
		ResNormAddr:    e.sealResNorm.Addr,
		ResScaleAddr:   e.sealResScale.Addr,
		CodebookAddr:   e.sealCodebookBuf.Addr,
		CacheCodeAddr:  a.st.qsaVCache[a.layer].Addr,
		CacheScaleAddr: a.st.qsaVScale[a.layer].Addr,
		PageToSlotAddr: ks.pageToSlotBuf.Addr,
		SysDirAddr:     ks.sysDirBuf.Addr,
		StartTok:       uint32(sTok),
		Side:           1,
		TotalJobs:      vTot,
		GridStride:     vStride,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.sealEncPipe(vBits), unsafe.Pointer(&pcEncV), uint64(uint32(unsafe.Sizeof(pcEncV))), hsa.D3(vGrid, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdSealEncodeRange(cb *hsa.PM4Recorder, a sealEncodeArgs) error {
	sl := a.st.sealLayers[a.layer]
	ks := a.st.kvLayers[a.layer]
	nSealToks := a.targetSealed - a.oldSealed
	needBlocks := a.targetSealed / isa.SealKVBlockTokens
	if growMean := sl.EstimateMeanGrowBytes(needBlocks); growMean > 0 {
		e.ensureGTTBudget(growMean)
		e.ensureSysRAMBudget(a.st, growMean, true)
	}
	if err := sl.EnsureMeanBlocks(e.hsaCtx, needBlocks); err != nil {
		return err
	}
	pStart, pEnd, err := e.ensureKVWritePages(a.st, a.layer, a.oldSealed, nSealToks)
	if err != nil {
		return err
	}
	nSealP := pEnd - pStart + 1
	slotMapBDA, err := e.prepareSealSlotMap(a.st, a.layer, pStart, nSealP, a.isDecode)
	if err != nil {
		return err
	}
	const maxBatchToks = 4096
	if err := e.ensureSealScratch(0, min(nSealToks, maxBatchToks)); err != nil {
		return err
	}
	for off := 0; off < nSealToks; off += maxBatchToks {
		bTok := min(nSealToks-off, maxBatchToks)
		e.recordSealBatchEncode(cb, a, a.oldSealed+off, bTok)
	}
	pcGath := e.kvDirectTransferPC(a.st, a.layer, slotMapBDA, 0, pStart, nSealP)
	gathGrid := uint32(nSealP)
	if a.q2ThrottleWGs > 0 && gathGrid > 4 {
		gathGrid = 4
		pcGath.Flags |= 4 << 16
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(gathGrid, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if pStart+nSealP > ks.touchedPages {
		ks.touchedPages = pStart + nSealP
	}
	sl.sealedEnd = a.targetSealed
	return nil
}

// configureSealKVQueue applies hardware queue priority to Queue 2 for SealKV background Viterbi sealing.
func (e *Engine) configureSealKVQueue() error {
	if e.kvQueue == 0 {
		return nil
	}
	q, err := e.hsaCtx.Queue(e.kvQueue)
	if err != nil {
		return err
	}
	prio := hsa.QueuePriorityLow
	if err := q.SetPriority(prio); err != nil {
		return fmt.Errorf("SealKV Queue2 SetPriority(%d): %w", prio, err)
	}
	if err := q.SetCUMask(nil); err != nil {
		return fmt.Errorf("SealKV Queue2 SetCUMask(clear): %w", err)
	}
	return nil
}

// parseSealQ2SEMask returns the hardware COMPUTE_STATIC_THREAD_MGMT_SE0..SE3 mask to apply
// on Queue-2 SealKV background sealing for layers l < BlockCount-1.
func parseSealQ2SEMask() ([4]uint32, bool) {
	return [4]uint32{0x00030003, 0x00030003, 0x00030003, 0x00030003}, true
}

// recordSealDeferredQ2 records the deferred SealBlockMean + SealViterbi4 + SealViterbi2 + KVGather into e.kvCB.
func (e *Engine) recordSealDeferredQ2(st *SessionState, job sealDeferredJob) (*hsa.PM4Recorder, error) {
	if !job.active {
		return nil, nil
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	e.hsaCtx.BeginCmd(e.kvCB)
	if job.layer < e.Cfg.BlockCount-1 {
		if se, active := parseSealQ2SEMask(); active {
			e.kvCB.SetSEMask(se[0], se[1], se[2], se[3])
		}
	}
	err := e.cmdSealEncodeRange(e.kvCB, sealEncodeArgs{
		st:            st,
		layer:         job.layer,
		oldSealed:     job.oldSealed,
		targetSealed:  job.targetSealed,
		stageMeanAddr: e.sealStageKV.Addr,
		stageBasePos:  job.stageBasePos,
		stageT:        job.stageT,
	})
	if err != nil {
		return nil, err
	}
	if err := e.hsaCtx.EndCmd(e.kvCB); err != nil {
		return nil, err
	}
	return e.kvCB, nil
}

type decodeSealJob struct {
	layer        int
	oldSealed    int
	targetSealed int
	pStart       int
	nSealP       int
	slotMapBDA   uint64
}

func (e *Engine) ensureSealLayerBacking(st *SessionState, sl *sealLayerState, ks *kvLayerStore) error {
	if ks.sysSegCount == 0 {
		if growBytes := ks.EstimateSysGrowBytes(1); growBytes > 0 {
			e.ensureGTTBudget(growBytes)
			e.ensureSysRAMBudget(st, growBytes, true)
		}
		if err := ks.EnsureSysPages(e.hsaCtx, 1); err != nil {
			return err
		}
	}
	if sl.meanBuf == nil {
		if growMean := sl.EstimateMeanGrowBytes(2048); growMean > 0 {
			e.ensureGTTBudget(growMean)
			e.ensureSysRAMBudget(st, growMean, true)
		}
		if err := sl.EnsureMeanBlocks(e.hsaCtx, 2048); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) collectDecodeSealJobs(st *SessionState, newEnd int) ([12]decodeSealJob, int, int, error) {
	var jobs [12]decodeSealJob
	nJobs := 0
	maxSealToks := 0
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		sl := st.sealLayers[l]
		ks := st.kvLayers[l]
		if err := e.ensureSealLayerBacking(st, sl, ks); err != nil {
			return jobs, 0, 0, err
		}
		oldSealed := sl.sealedEnd
		targetSealed := oldSealed
		if newEnd >= isa.SealKVSinkTokens+isa.SealKVWindowTokens+isa.SealKVBlockTokens {
			cand := ((newEnd - isa.SealKVWindowTokens) / isa.SealKVBlockTokens) * isa.SealKVBlockTokens
			if cand > targetSealed {
				targetSealed = cand
			}
		}
		if targetSealed <= oldSealed {
			continue
		}
		nToks := targetSealed - oldSealed
		if nToks > maxSealToks {
			maxSealToks = nToks
		}
		needBlocks := targetSealed / isa.SealKVBlockTokens
		if growMean := sl.EstimateMeanGrowBytes(needBlocks); growMean > 0 {
			e.ensureGTTBudget(growMean)
			e.ensureSysRAMBudget(st, growMean, true)
		}
		if err := sl.EnsureMeanBlocks(e.hsaCtx, needBlocks); err != nil {
			return jobs, 0, 0, err
		}
		pStart, pEnd, err := e.ensureKVWritePages(st, l, oldSealed, nToks)
		if err != nil {
			return jobs, 0, 0, err
		}
		nSealP := pEnd - pStart + 1
		qIdx := e.qsaLayerIdx[l]
		if nSealP > len(e.hKVDecSlot[qIdx]) {
			return jobs, 0, 0, fmt.Errorf("preSealPendingDecodeBlocks: nSealP=%d exceeds hKVDecSlot", nSealP)
		}
		decSlots := e.hKVDecSlot[qIdx]
		for pi := range nSealP {
			decSlots[pi] = uint32(ks.pageToSlot[pStart+pi])
		}
		jobs[nJobs] = decodeSealJob{layer: l, oldSealed: oldSealed, targetSealed: targetSealed, pStart: pStart, nSealP: nSealP, slotMapBDA: e.kvDecSlotBuf[qIdx].Addr}
		nJobs++
	}
	return jobs, nJobs, maxSealToks, nil
}

func (e *Engine) recordDecodeSealBatch(st *SessionState, jobs []decodeSealJob) error {
	kBits, vBits := e.kvQuant.SealBits()
	kPipe := e.sealEncPipe(kBits)
	vPipe := e.sealEncPipe(vBits)
	e.hsaCtx.BeginCmd(e.cbA)
	for _, jb := range jobs {
		l := jb.layer
		sl := st.sealLayers[l]
		ks := st.kvLayers[l]
		nToks := jb.targetSealed - jb.oldSealed
		nBlks := nToks / isa.SealKVBlockTokens
		sBlk := jb.oldSealed / isa.SealKVBlockTokens
		pcMean := isa.SealKVBlockMeanPushConst{
			WinKVAddr:    sl.winBuf.Addr,
			StageKVAddr:  0,
			MeanAddr:     sl.meanBuf.Addr,
			ResNormAddr:  e.sealResNorm.Addr,
			ResScaleAddr: e.sealResScale.Addr,
			StartBlock:   uint32(sBlk),
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeSealMean, unsafe.Pointer(&pcMean), uint64(uint32(unsafe.Sizeof(pcMean))), hsa.D3(uint32(nBlks), 2, 2))
		e.hsaCtx.RecordBarrierCompute(e.cbA)

		pcEncK := isa.SealKVViterbiPushConst{
			ResNormAddr:    e.sealResNorm.Addr,
			ResScaleAddr:   e.sealResScale.Addr,
			CodebookAddr:   e.sealCodebookBuf.Addr,
			CacheCodeAddr:  st.qsaKCache[l].Addr,
			CacheScaleAddr: st.qsaKScale[l].Addr,
			PageToSlotAddr: ks.pageToSlotBuf.Addr,
			SysDirAddr:     ks.sysDirBuf.Addr,
			StartTok:       uint32(jb.oldSealed),
			Side:           0,
		}
		kGrid := (uint32(nToks*4) + isa.SealKVViterbiEncodeV2WavesPerWG(kBits) - 1) / isa.SealKVViterbiEncodeV2WavesPerWG(kBits)
		vGrid := (uint32(nToks*4) + isa.SealKVViterbiEncodeV2WavesPerWG(vBits) - 1) / isa.SealKVViterbiEncodeV2WavesPerWG(vBits)
		_ = e.hsaCtx.RecordDispatch(e.cbA, kPipe, unsafe.Pointer(&pcEncK), uint64(uint32(unsafe.Sizeof(pcEncK))), hsa.D3(kGrid, 1, 1))
		pcEncV := pcEncK
		pcEncV.CacheCodeAddr = st.qsaVCache[l].Addr
		pcEncV.CacheScaleAddr = st.qsaVScale[l].Addr
		pcEncV.Side = 1
		_ = e.hsaCtx.RecordDispatch(e.cbA, vPipe, unsafe.Pointer(&pcEncV), uint64(uint32(unsafe.Sizeof(pcEncV))), hsa.D3(vGrid, 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)

		pcGath := e.kvDirectTransferPC(st, l, jb.slotMapBDA, 0, jb.pStart, jb.nSealP)
		_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(uint32(jb.nSealP), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		if jb.pStart+jb.nSealP > ks.touchedPages {
			ks.touchedPages = jb.pStart + jb.nSealP
		}
		sl.sealedEnd = jb.targetSealed
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	return e.hsaCtx.SubmitAndWait(0, e.cbA)
}

// preSealPendingDecodeBlocks ensures SealKV SysRAM/meanBuf backing exists for all 12 QSA layers,
// seals any newly eligible 16-token blocks, and updates live ReBAR hLiveSealEnd.
func (e *Engine) preSealPendingDecodeBlocks(st *SessionState, basePos, T int) error {
	jobs, nJobs, maxSealToks, err := e.collectDecodeSealJobs(st, basePos+T)
	if err != nil {
		return err
	}
	if nJobs > 0 {
		if err := e.waitKVPrefetch(); err != nil {
			return err
		}
		if err := e.ensureSealScratch(0, maxSealToks); err != nil {
			return err
		}
		if err := e.recordDecodeSealBatch(st, jobs[:nJobs]); err != nil {
			return err
		}
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			e.hLiveSealEnd[e.qsaLayerIdx[l]] = uint32(st.sealLayers[l].sealedEnd)
		}
	}
	return nil
}

// cmdSealKVAttentionDecode dispatches 12:1 GQA Split-KV SealKV decode attention.
func (e *Engine) cmdSealKVAttentionDecode(cb *hsa.PM4Recorder, a sealAttnArgs) {
	sl := a.st.sealLayers[a.layer]
	ks := a.st.kvLayers[a.layer]
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.Addr
	}
	if ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.Addr
	}
	T := int(a.T)
	if e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil && T >= 1 && T <= MaxBatchT && e.Cfg.NHead == 24 && e.Cfg.NHeadKV == 2 && e.Cfg.HeadDim == 256 {
		numSplits := uint32(16)
		if T <= 2 {
			numSplits = 32
		}
		pcS1 := isa.SealKVSplitS1PushConst{
			QFullAddr:         a.qFullAddr,
			KCacheAddr:        a.st.qsaKCache[a.layer].Addr,
			VCacheAddr:        a.st.qsaVCache[a.layer].Addr,
			KScaleAddr:        a.st.qsaKScale[a.layer].Addr,
			VScaleAddr:        a.st.qsaVScale[a.layer].Addr,
			SelAddr:           a.selAddr,
			WidthsAddr:        a.widthsAddr,
			PartAddr:          e.scQSASplitPart.Addr,
			PageToSlotAddr:    ks.pageToSlotBuf.Addr,
			SysDirAddr:        sysDirAddr,
			SinkKVAddr:        sl.sinkBuf.Addr,
			WinKVAddr:         sl.winBuf.Addr,
			MeanAddr:          meanAddr,
			CodebookAddr:      e.sealCodebookBuf.Addr,
			SealedEndPtr:      a.liveSealEndBDA,
			SelStrideAndSplit: isa.PackSealSplitStrideNum(a.selStride, numSplits),
			SealedEnd:         uint32(sl.sealedEnd),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealDecSplitS1, unsafe.Pointer(&pcS1), uint64(uint32(unsafe.Sizeof(pcS1))), hsa.D3(uint32(e.Cfg.NHeadKV), a.T, numSplits))
		e.hsaCtx.RecordBarrierCompute(cb)
		pcS2 := isa.QSAAttentionSplitReducePushConst{
			PartAddr:  e.scQSASplitPart.Addr,
			QFullAddr: a.qFullAddr,
			OutAddr:   a.outAddr,
			NumSplits: numSplits,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealDecSplitS2, unsafe.Pointer(&pcS2), uint64(uint32(unsafe.Sizeof(pcS2))), hsa.D3(uint32(e.Cfg.NHead), a.T, 1))
		return
	}
	a.padOutF16 = 0
	a.liveSealEndBDA = 0
	e.cmdSealKVAttention(cb, a)
}

// cmdSealKVAttention dispatches 3-region SealKV attention (exact FP16 Sink + exact FP16 Window + sealed CPTC+BMS middle).
func (e *Engine) cmdSealKVAttention(cb *hsa.PM4Recorder, a sealAttnArgs) {
	if a.padOutF16 == 0 && a.T >= 1 && a.T <= MaxBatchT && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil {
		a.liveSealEndBDA = 0
		e.cmdSealKVAttentionDecode(cb, a)
		return
	}
	sl := a.st.sealLayers[a.layer]
	ks := a.st.kvLayers[a.layer]
	var meanAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.Addr
	}
	pc := isa.SealKVAttnPushConst{
		QFullAddr:      a.qFullAddr,
		KCacheAddr:     a.st.qsaKCache[a.layer].Addr,
		VCacheAddr:     a.st.qsaVCache[a.layer].Addr,
		KScaleAddr:     a.st.qsaKScale[a.layer].Addr,
		VScaleAddr:     a.st.qsaVScale[a.layer].Addr,
		SelAddr:        a.selAddr,
		WidthsAddr:     a.widthsAddr,
		OutAddr:        a.outAddr,
		PageToSlotAddr: ks.pageToSlotBuf.Addr,
		SysDirAddr:     ks.sysDirBuf.Addr,
		SinkKVAddr:     sl.sinkBuf.Addr,
		WinKVAddr:      sl.winBuf.Addr,
		MeanAddr:       meanAddr,
		CodebookAddr:   e.sealCodebookBuf.Addr,
		SelStride:      a.selStride,
		SealedEnd:      uint32(sl.sealedEnd),
		PadOutF16:      a.padOutF16,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttn, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(e.Cfg.NHead), a.T, 1))
}

// cmdSealStageFP16Linear decodes contiguous 3-region SealKV pages [0 .. totalPages) into lossless rotated FP16.
func (e *Engine) cmdSealStageFP16Linear(cb *hsa.PM4Recorder, st *SessionState, l int, totalPages int) {
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", l)
	}
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
	clear(e.hKVPfStageDesc)
	e.kvPfStage2KBDA, e.kvPfStage2VBDA, e.kvPfStage2KScBDA, e.kvPfStage2VScBDA = 0, 0, 0, 0
	e.kvPfStage2CapP = 0
	e.hKVPfStageDesc[0] = e.kvPfStageKBDA
	e.hKVPfStageDesc[1] = e.kvPfStageVBDA
	e.hKVPfStageDesc[2] = e.kvPfStageKScBDA
	e.hKVPfStageDesc[3] = e.kvPfStageVScBDA
	if e.sealStageActive && e.sealStageKV != nil {
		e.hKVPfStageDesc[8] = e.sealStageKV.Addr
		e.hKVPfStageDesc[9] = uint64(uint32(e.sealStageBasePos))
	}
	stagePipe := e.pipeSealStageFP16
	if e.sealUseINT8Rot() {
		stagePipe = e.pipeSealStageI8Rot
	}
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.Addr
	}
	if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.Addr
	}
	pc := isa.SealStageToFP16RotPushConst{
		KCacheAddr:     st.qsaKCache[l].Addr,
		VCacheAddr:     st.qsaVCache[l].Addr,
		KScaleAddr:     st.qsaKScale[l].Addr,
		VScaleAddr:     st.qsaVScale[l].Addr,
		PageToSlotAddr: ks.pageToSlotBuf.Addr,
		SysDirAddr:     sysDirAddr,
		SinkKVAddr:     sl.sinkBuf.Addr,
		WinKVAddr:      sl.winBuf.Addr,
		MeanAddr:       meanAddr,
		CodebookAddr:   e.sealCodebookBuf.Addr,
		DstDescAddr:    e.kvPfStageDesc.Addr,
		StartPageOrDst: 0,
		PageCount:      uint32(totalPages),
		SealedEnd:      uint32(sl.sealedEnd),
		Flags:          1,
	}
	_ = e.hsaCtx.RecordDispatch(cb, stagePipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(totalPages), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	e.kvPfStageLayer = l
	e.kvPfStageReadyP = totalPages
	e.sealPfStageMode = 1
}

func (e *Engine) bindSealStage2(pStart, cap1, nChunkP int, stage2BDA, stage2Bytes uint64) int {
	e.kvPfStage2KBDA, e.kvPfStage2VBDA, e.kvPfStage2KScBDA, e.kvPfStage2VScBDA = 0, 0, 0, 0
	e.kvPfStage2CapP = 0
	if !e.sealUseINT8Rot() || pStart <= cap1-nChunkP || stage2BDA == 0 || stage2Bytes <= 256 {
		return cap1
	}
	lay8 := KVQuantINT8.pageLayout()
	pb := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
	cap2 := int((stage2Bytes - 256) / pb)
	if cap2 <= 0 {
		return cap1
	}
	s2K := stage2BDA
	s2V := s2K + align64(uint64(cap2)*lay8.kBytes)
	s2KSc := s2V + align64(uint64(cap2)*lay8.vBytes)
	s2VSc := s2KSc + align64(uint64(cap2)*lay8.kScBytes)
	e.kvPfStage2KBDA = s2K
	e.kvPfStage2VBDA = s2V
	e.kvPfStage2KScBDA = s2KSc
	e.kvPfStage2VScBDA = s2VSc
	e.kvPfStage2CapP = cap2
	return cap1 + cap2
}

func (e *Engine) configureSealStageDesc(useI8Rot bool, cap1, nChunkP, prefixCap int, sysDirAddr uint64) (*hsa.Kernel, int, bool) {
	clear(e.hKVPfStageDesc)
	e.hKVPfStageDesc[0] = e.kvPfStageKBDA
	e.hKVPfStageDesc[1] = e.kvPfStageVBDA
	if useI8Rot {
		e.hKVPfStageDesc[2] = e.kvPfStageKScBDA
		e.hKVPfStageDesc[3] = e.kvPfStageVScBDA
		if e.kvPfStage2CapP > 0 {
			e.hKVPfStageDesc[4] = e.kvPfStage2KBDA
			e.hKVPfStageDesc[5] = e.kvPfStage2VBDA
			e.hKVPfStageDesc[6] = e.kvPfStage2KScBDA
			e.hKVPfStageDesc[7] = e.kvPfStage2VScBDA
		}
		var stgKV uint64
		var stgBase uint32
		if e.sealStageActive && e.sealStageKV != nil {
			stgKV = e.sealStageKV.Addr
			stgBase = uint32(e.sealStageBasePos)
		}
		e.hKVPfStageDesc[8] = stgKV
		e.hKVPfStageDesc[9] = uint64(stgBase) | (uint64(uint32(cap1)) << 32)
		return e.pipeSealStageI8Rot, prefixCap, true
	}
	e.kvPfStage2KBDA, e.kvPfStage2VBDA, e.kvPfStage2KScBDA, e.kvPfStage2VScBDA = 0, 0, 0, 0
	e.kvPfStage2CapP = 0
	fp16Cap := (cap1 * 4160) / 8192
	if e.sealUseINT8Rot() {
		e.kvPfStageVBDA = e.kvPfStageKBDA + align64(uint64(fp16Cap)*4096)
		e.hKVPfStageDesc[1] = e.kvPfStageVBDA
		prefixCap = fp16Cap - nChunkP
		if prefixCap < 1 {
			return nil, 0, false
		}
	}
	e.hKVPfStageDesc[2] = e.kvSelPageToStage.Addr
	e.hKVPfStageDesc[3] = sysDirAddr
	return e.pipeSealStageFP16, prefixCap, true
}

func (e *Engine) cmdSealStageFP16Selective(cb *hsa.PM4Recorder, a sealStageSelectiveArgs) {
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", a.layer)
	}
	sl := a.st.sealLayers[a.layer]
	ks := a.st.kvLayers[a.layer]
	nChunkP := a.pEnd - a.pStart + 1
	cap1 := e.kvPfStageActiveCapP
	totalCap := e.bindSealStage2(a.pStart, cap1, nChunkP, a.stage2BDA, a.stage2Bytes)
	prefixCap := totalCap - nChunkP
	if prefixCap < 1 {
		e.kvPfStageLayer, e.kvPfStageReadyP, e.sealPfStageMode = -1, 0, 0
		return
	}
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.Addr
	}
	if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.Addr
	}
	useI8Rot := e.sealUseINT8Rot() && a.pStart <= prefixCap
	stagePipe, newPrefixCap, ok := e.configureSealStageDesc(useI8Rot, cap1, nChunkP, prefixCap, sysDirAddr)
	if !ok {
		e.kvPfStageLayer, e.kvPfStageReadyP, e.sealPfStageMode = -1, 0, 0
		return
	}
	prefixCap = newPrefixCap

	nWords := (a.pStart + 31) / 32
	compactWGs := min(max(uint32((nWords+255)/256), 1), 32)
	pcComp := isa.KVCompactEvictedPushConst{
		UsedBitsAddr:    e.kvSelUsedBits.Addr,
		PageToSlotAddr:  0,
		OutLogPages:     e.kvSelLogPages.Addr,
		IndirectCmd:     e.kvSelIndirect.Addr,
		PStart:          uint32(a.pStart),
		PageToStageAddr: e.kvSelPageToStage.Addr,
		StageCapP:       uint32(prefixCap),
		NumWGs:          compactWGs,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVCompactEvicted, unsafe.Pointer(&pcComp), uint64(uint32(unsafe.Sizeof(pcComp))), hsa.D3(compactWGs, 1, 1))
	e.hsaCtx.RecordBarrierIndirect(cb)

	preP2Stage := uint64(0)
	if useI8Rot && e.kvPfStage2CapP > 0 {
		preP2Stage = e.kvSelPageToStage.Addr
	}
	pcPre := isa.SealStageToFP16RotPushConst{
		KCacheAddr:      a.st.qsaKCache[a.layer].Addr,
		VCacheAddr:      a.st.qsaVCache[a.layer].Addr,
		KScaleAddr:      a.st.qsaKScale[a.layer].Addr,
		VScaleAddr:      a.st.qsaVScale[a.layer].Addr,
		PageToSlotAddr:  ks.pageToSlotBuf.Addr,
		SysDirAddr:      sysDirAddr,
		SinkKVAddr:      sl.sinkBuf.Addr,
		WinKVAddr:       sl.winBuf.Addr,
		MeanAddr:        meanAddr,
		CodebookAddr:    e.sealCodebookBuf.Addr,
		DstDescAddr:     e.kvPfStageDesc.Addr,
		LogPagesAddr:    e.kvSelLogPages.Addr,
		PageToStageAddr: preP2Stage,
		CountPtrAddr:    e.kvSelIndirect.Addr,
		PageCount:       uint32(prefixCap),
		SealedEnd:       uint32(sl.sealedEnd),
	}
	_ = e.hsaCtx.RecordDispatchIndirect(cb, stagePipe, unsafe.Pointer(&pcPre), uint64(uint32(unsafe.Sizeof(pcPre))), hsa.IndirectTarget{Buf: e.kvSelIndirect, Off: 0}, hsa.D3(uint32(a.pStart), 1, 1))

	pcCur := pcPre
	pcCur.LogPagesAddr = 0
	pcCur.PageToStageAddr = e.kvSelPageToStage.Addr
	pcCur.CountPtrAddr = 0
	pcCur.StartPageOrDst = uint32(a.pStart)
	pcCur.PageCount = uint32(nChunkP)
	pcCur.Flags = uint32(prefixCap) << 1
	_ = e.hsaCtx.RecordDispatch(cb, stagePipe, unsafe.Pointer(&pcCur), uint64(uint32(unsafe.Sizeof(pcCur))), hsa.D3(uint32(nChunkP), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.kvPfStageLayer = a.layer
	e.kvPfStageReadyP = prefixCap + nChunkP
	if useI8Rot || (!e.sealUseINT8Rot() && a.pStart <= prefixCap) {
		e.sealPfStageMode = 2
	} else {
		e.sealPfStageMode = 3
	}
}
