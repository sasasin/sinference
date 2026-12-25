package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

const (
	sealSinkBytes = uint64(spirv.SealKVSinkTokens) * 2 * 2 * 128 * 4 // 256 KiB/layer (exact FP16 rotated K/V)
	sealWinBytes  = uint64(spirv.SealKVRingTokens) * 2 * 2 * 128 * 4 // 1 MiB/layer (512-tok ring, exact FP16)
	sealTokBytes  = uint64(2 * 2 * 128 * 4)                          // 2,048 B/tok (2 kvh * 2 sides * 256 FP16)
	sealBlkBytes  = uint64(2 * spirv.SealKVMeanU32PerH * 4)          // 544 B / 16-tok block (INT4 BMS + scales)
)

// sealLayerState holds per-QSA-layer SealKV auxiliary buffers:
//   - sinkBuf: exact FP16 rotated K/V for positions [0 .. 128) in VRAM (256 KiB)
//   - winBuf:  exact FP16 rotated K/V 512-token ring for unsealed positions >= sealedEnd in VRAM (1 MiB)
//   - meanBuf: INT4 Block-Mean Subtraction (BMS) records [capBlocks, 2 kvh, 68 u32] in SysRAM GTT
//   - sealedEnd: logical token boundary; [128 .. sealedEnd) are sealed in paged VRAM + SysRAM GTT
type sealLayerState struct {
	sinkBuf       *vk.Buffer
	winBuf        *vk.Buffer
	meanBuf       *vk.Buffer
	hMeanU32      []uint32
	meanCapBlocks int
	sealedEnd     int
}

func newSealLayerState(vkCtx *vk.Context) (*sealLayerState, error) {
	allocDev := func(sz uint64) (*vk.Buffer, error) {
		b, err := vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		return b, nil
	}
	sl := &sealLayerState{
		sealedEnd: spirv.SealKVSinkTokens,
	}
	var err error
	if sl.sinkBuf, err = allocDev(sealSinkBytes); err != nil {
		sl.Close(vkCtx)
		return nil, err
	}
	if sl.winBuf, err = allocDev(sealWinBytes); err != nil {
		sl.Close(vkCtx)
		return nil, err
	}
	return sl, nil
}

func (sl *sealLayerState) EstimateMeanGrowBytes(needBlocks int) uint64 {
	if sl == nil || (needBlocks <= sl.meanCapBlocks && sl.meanBuf != nil) {
		return 0
	}
	newCap := 2048 // 32K tokens = 1.06 MiB/layer initial
	for newCap < needBlocks {
		newCap *= 2
	}
	return align64(uint64(newCap) * sealBlkBytes)
}

func (sl *sealLayerState) EnsureMeanBlocks(vkCtx *vk.Context, needBlocks int) error {
	if needBlocks <= sl.meanCapBlocks && sl.meanBuf != nil {
		return nil
	}
	newCap := 2048
	for newCap < needBlocks {
		newCap *= 2
	}
	newBytes := align64(uint64(newCap) * sealBlkBytes)
	b, err := vkCtx.CreateBuffer(newBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return fmt.Errorf("seal meanBuf (%d blocks): %w", newCap, err)
	}
	p, err := vkCtx.MapBuffer(b)
	if err != nil {
		vkCtx.DestroyBuffer(b)
		return err
	}
	newU32 := unsafe.Slice((*uint32)(p), newCap*2*spirv.SealKVMeanU32PerH)
	if sl.meanBuf != nil && len(sl.hMeanU32) > 0 {
		copy(newU32, sl.hMeanU32)
		vkCtx.DestroyBuffer(sl.meanBuf)
	}
	sl.meanBuf = b
	sl.hMeanU32 = newU32
	sl.meanCapBlocks = newCap
	return nil
}

func (sl *sealLayerState) MeanBytes() uint64 {
	if sl == nil || sl.meanBuf == nil {
		return 0
	}
	return sl.meanBuf.Size
}

func (sl *sealLayerState) Reset(vkCtx *vk.Context) {
	if sl == nil {
		return
	}
	sl.sealedEnd = spirv.SealKVSinkTokens
	if sl.meanCapBlocks > 4096 && sl.meanBuf != nil && vkCtx != nil {
		vkCtx.DestroyBuffer(sl.meanBuf)
		sl.meanBuf = nil
		sl.hMeanU32 = nil
		sl.meanCapBlocks = 0
	}
}

func (sl *sealLayerState) Close(vkCtx *vk.Context) {
	if sl == nil || vkCtx == nil {
		return
	}
	if sl.sinkBuf != nil {
		vkCtx.DestroyBuffer(sl.sinkBuf)
		sl.sinkBuf = nil
	}
	if sl.winBuf != nil {
		vkCtx.DestroyBuffer(sl.winBuf)
		sl.winBuf = nil
	}
	if sl.meanBuf != nil {
		vkCtx.DestroyBuffer(sl.meanBuf)
		sl.meanBuf = nil
		sl.hMeanU32 = nil
		sl.meanCapBlocks = 0
	}
}

func (e *Engine) initSealKVResources() error {
	if !e.kvQuant.IsSealKV() {
		return nil
	}
	var err error
	cbData, _ := spirv.BuildSealKVCodebookL10()
	cbBytes := align64(uint64(len(cbData)) * 4)
	e.sealCodebookBuf, err = e.vkCtx.CreateBuffer(cbBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		e.sealCodebookBuf, err = e.vkCtx.CreateBuffer(cbBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return fmt.Errorf("sealCodebookBuf: %w", err)
		}
	}
	pCB, err := e.vkCtx.MapBuffer(e.sealCodebookBuf)
	if err != nil {
		return fmt.Errorf("map sealCodebookBuf: %w", err)
	}
	copy(unsafe.Slice((*float32)(pCB), len(cbData)), cbData[:])

	if e.pipeSealPrep, err = e.vkCtx.CreateComputePipeline(spirv.QSANormRoPEKVSealPrepShader(), uint32(unsafe.Sizeof(spirv.SealKVPrepPushConst{})), 32); err != nil {
		return fmt.Errorf("QSANormRoPEKVSealPrep: %w", err)
	}
	e.registerPipeline(e.pipeSealPrep, "QSANormRoPEKVSealPrep")

	if e.pipeSealMean, err = e.vkCtx.CreateComputePipeline(spirv.SealKVBlockMeanShader(), uint32(unsafe.Sizeof(spirv.SealKVBlockMeanPushConst{})), 32); err != nil {
		return fmt.Errorf("SealKVBlockMean: %w", err)
	}
	e.registerPipeline(e.pipeSealMean, "SealKVBlockMean")

	kBits, vBits := e.kvQuant.SealBits()
	if kBits == 4 || vBits == 4 {
		if e.pipeSealEnc4, err = e.vkCtx.CreateComputePipeline(spirv.SealKVViterbiEncodeShader(4), uint32(unsafe.Sizeof(spirv.SealKVViterbiPushConst{})), 32); err != nil {
			return fmt.Errorf("SealKVViterbiEncode4: %w", err)
		}
		e.registerPipeline(e.pipeSealEnc4, "SealKVViterbiEncode4")
	}
	if kBits == 2 || vBits == 2 {
		if e.pipeSealEnc2, err = e.vkCtx.CreateComputePipeline(spirv.SealKVViterbiEncodeShader(2), uint32(unsafe.Sizeof(spirv.SealKVViterbiPushConst{})), 32); err != nil {
			return fmt.Errorf("SealKVViterbiEncode2: %w", err)
		}
		e.registerPipeline(e.pipeSealEnc2, "SealKVViterbiEncode2")
	}
	if e.pipeSealAttn, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionSealKVShader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealKVAttnPushConst{})), 32); err != nil {
		return fmt.Errorf("QSAAttentionSealKV(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealAttn, fmt.Sprintf("QSAAttentionSealKV_%d_%d", kBits, vBits))
	return nil
}

func (e *Engine) ensureSealScratch(needStageToks, needBatchToks int) error {
	allocDev := func(sz uint64) (*vk.Buffer, error) {
		b, err := e.vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = e.vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				return nil, err
			}
		}
		return b, nil
	}
	if needStageToks > 0 && (e.sealStageKV == nil || e.sealStageCapToks < needStageToks) {
		capT := 1024
		for capT < needStageToks {
			capT *= 2
		}
		if e.sealStageKV != nil {
			e.vkCtx.DestroyBuffer(e.sealStageKV)
			e.sealStageKV = nil
			e.sealStageCapToks = 0
		}
		b, err := allocDev(uint64(capT) * sealTokBytes)
		if err != nil {
			return fmt.Errorf("sealStageKV (%d toks): %w", capT, err)
		}
		e.sealStageKV = b
		e.sealStageCapToks = capT
	}
	if needBatchToks > 0 && (e.sealResNorm == nil || e.sealBatchCapToks < needBatchToks) {
		capB := 256
		for capB < needBatchToks {
			capB *= 2
		}
		if e.sealResNorm != nil {
			e.vkCtx.DestroyBuffer(e.sealResNorm)
			e.sealResNorm = nil
		}
		if e.sealResScale != nil {
			e.vkCtx.DestroyBuffer(e.sealResScale)
			e.sealResScale = nil
		}
		e.sealBatchCapToks = 0
		rn, err := allocDev(uint64(capB) * 2 * 2 * 256 * 4)
		if err != nil {
			return fmt.Errorf("sealResNorm (%d toks): %w", capB, err)
		}
		rs, err := allocDev(uint64(capB) * 2 * 2 * 4)
		if err != nil {
			e.vkCtx.DestroyBuffer(rn)
			return fmt.Errorf("sealResScale (%d toks): %w", capB, err)
		}
		e.sealResNorm = rn
		e.sealResScale = rs
		e.sealBatchCapToks = capB
	}
	return nil
}

func (e *Engine) closeSealKVResources() {
	if e.vkCtx == nil {
		return
	}
	for _, b := range []*vk.Buffer{e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale} {
		if b != nil {
			e.vkCtx.DestroyBuffer(b)
		}
	}
	e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale = nil, nil, nil, nil
	e.sealStageCapToks, e.sealBatchCapToks = 0, 0
	for _, p := range []*vk.ComputePipeline{e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn} {
		if p != nil {
			e.vkCtx.DestroyComputePipeline(p)
		}
	}
	e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn = nil, nil, nil, nil, nil
}

// cmdSealKVPrepAndSeal runs Q/K RMSNorm + YaRN RoPE + RHT256 rotation into exact FP16 Sink/Win (and Stage for Prefill),
// then seals any complete 16-token blocks older than the 256-token Recent Window via INT4 BMS + two-pass tail-biting
// L=10 CPTC Viterbi encoding + direct GPU KVPageGather to SysRAM GTT.
func (e *Engine) cmdSealKVPrepAndSeal(cb *vk.CommandBuffer, st *SessionState, l int, gl *gpuLayer, basePos, T int, qFullAddr, kInAddr, vInAddr, pos3DAddr uint64, isDecode bool) error {
	cfg := &e.Cfg
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
	oldSealed := sl.sealedEnd
	newEnd := basePos + T

	targetSealed := oldSealed
	if newEnd >= spirv.SealKVSinkTokens+spirv.SealKVWindowTokens+spirv.SealKVBlockTokens {
		cand := ((newEnd - spirv.SealKVWindowTokens) / spirv.SealKVBlockTokens) * spirv.SealKVBlockTokens
		if cand > targetSealed {
			targetSealed = cand
		}
	}

	// Stage into linear StageKV whenever the span [oldSealed .. newEnd) could wrap the 512-token WinKV ring.
	useStage := (newEnd-oldSealed) >= spirv.SealKVRingTokens || T > 240
	preLen := 0
	stageBasePos := basePos
	stageT := T
	stagePrepAddr := uint64(0)
	stageMeanAddr := uint64(0)
	if useStage {
		if basePos > oldSealed {
			preLen = basePos - oldSealed
			stageBasePos = oldSealed
			stageT = preLen + T
		}
		if err := e.ensureSealScratch(stageT, 0); err != nil {
			return err
		}
		if preLen > 0 {
			// Copy unsealed tail [oldSealed .. basePos) out of WinKV ring before SealPrep overwrites WinKV!
			w0 := oldSealed & (spirv.SealKVRingTokens - 1)
			firstPart := spirv.SealKVRingTokens - w0
			if firstPart > preLen {
				firstPart = preLen
			}
			e.cmdCopyBytes(cb, sl.winBuf.BDA+uint64(w0)*sealTokBytes, e.sealStageKV.BDA, uint64(firstPart)*sealTokBytes)
			if secondPart := preLen - firstPart; secondPart > 0 {
				e.cmdCopyBytes(cb, sl.winBuf.BDA, e.sealStageKV.BDA+uint64(firstPart)*sealTokBytes, uint64(secondPart)*sealTokBytes)
			}
			e.vkCtx.CmdBarrierCompute(cb)
		}
		stagePrepAddr = e.sealStageKV.BDA + uint64(preLen)*sealTokBytes
		stageMeanAddr = e.sealStageKV.BDA
	}

	// 1. Q/K RMSNorm + YaRN/3D M-RoPE + RHT256 -> SinkKV / WinKV / optional StageKV
	pcPrep := spirv.SealKVPrepPushConst{
		QFullAddr:       qFullAddr,
		KInAddr:         kInAddr,
		VInAddr:         vInAddr,
		QNormWAddr:      gl.attnQNorm,
		KNormWAddr:      gl.attnKNorm,
		SinkKVAddr:      sl.sinkBuf.BDA,
		WinKVAddr:       sl.winBuf.BDA,
		StageKVAddr:     stagePrepAddr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
		Pos3DAddr:       pos3DAddr,
		BasePos:         uint32(basePos),
		T:               uint32(T),
		RoPEMScale:      e.ropeMScale,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeSealPrep, unsafe.Pointer(&pcPrep), uint32(unsafe.Sizeof(pcPrep)), uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if targetSealed <= oldSealed {
		return nil
	}

	// 2. Seal [oldSealed .. targetSealed) in sub-batches of up to 4,096 tokens (256 blocks = 16 MiB scratch).
	nSealToks := targetSealed - oldSealed
	needBlocks := targetSealed / spirv.SealKVBlockTokens
	if growMean := sl.EstimateMeanGrowBytes(needBlocks); growMean > 0 {
		e.ensureSysRAMBudget(st, growMean, true)
	}
	if err := sl.EnsureMeanBlocks(e.vkCtx, needBlocks); err != nil {
		return err
	}

	pStart, pEnd, err := e.ensureKVWritePages(st, l, oldSealed, nSealToks)
	if err != nil {
		return err
	}
	nSealP := pEnd - pStart + 1
	qIdx := e.qsaLayerIdx[l]
	var slotMapBDA uint64
	if isDecode && nSealP <= len(e.hKVDecSlot[qIdx]) {
		decSlots := e.hKVDecSlot[qIdx]
		for pi := 0; pi < nSealP; pi++ {
			decSlots[pi] = uint32(ks.pageToSlot[pStart+pi])
		}
		slotMapBDA = e.kvDecSlotBuf[qIdx].BDA
	} else {
		if err := e.ensureKVIndexMaps(nSealP); err != nil {
			return err
		}
		for pi := 0; pi < nSealP; pi++ {
			e.hKVSlotMap[pi] = uint32(ks.pageToSlot[pStart+pi])
		}
		slotMapBDA = e.kvSlotMapBuf.BDA
	}

	const maxBatchToks = 4096
	needBatch := nSealToks
	if needBatch > maxBatchToks {
		needBatch = maxBatchToks
	}
	if err := e.ensureSealScratch(0, needBatch); err != nil {
		return err
	}

	kBits, vBits := e.kvQuant.SealBits()
	kPipe := e.pipeSealEnc4
	if kBits == 2 {
		kPipe = e.pipeSealEnc2
	}
	vPipe := e.pipeSealEnc4
	if vBits == 2 {
		vPipe = e.pipeSealEnc2
	}

	for off := 0; off < nSealToks; off += maxBatchToks {
		bTok := nSealToks - off
		if bTok > maxBatchToks {
			bTok = maxBatchToks
		}
		bBlk := bTok / spirv.SealKVBlockTokens
		sTok := oldSealed + off
		sBlk := sTok / spirv.SealKVBlockTokens

		pcMean := spirv.SealKVBlockMeanPushConst{
			WinKVAddr:    sl.winBuf.BDA,
			StageKVAddr:  stageMeanAddr,
			MeanAddr:     sl.meanBuf.BDA,
			ResNormAddr:  e.sealResNorm.BDA,
			ResScaleAddr: e.sealResScale.BDA,
			StartBlock:   uint32(sBlk),
			StageBasePos: uint32(stageBasePos),
			StageT:       uint32(stageT),
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSealMean, unsafe.Pointer(&pcMean), uint32(unsafe.Sizeof(pcMean)), uint32(bBlk), 2, 2)
		e.vkCtx.CmdBarrierCompute(cb)

		pcEncK := spirv.SealKVViterbiPushConst{
			ResNormAddr:    e.sealResNorm.BDA,
			ResScaleAddr:   e.sealResScale.BDA,
			CodebookAddr:   e.sealCodebookBuf.BDA,
			CacheCodeAddr:  st.qsaKCache[l].BDA,
			CacheScaleAddr: st.qsaKScale[l].BDA,
			PageToSlotAddr: ks.pageToSlotBuf.BDA,
			SysDirAddr:     ks.sysDirBuf.BDA,
			StartTok:       uint32(sTok),
			Side:           0,
		}
		e.vkCtx.CmdBindDispatch(cb, kPipe, unsafe.Pointer(&pcEncK), uint32(unsafe.Sizeof(pcEncK)), uint32(bTok*4), 1, 1)

		pcEncV := spirv.SealKVViterbiPushConst{
			ResNormAddr:    e.sealResNorm.BDA,
			ResScaleAddr:   e.sealResScale.BDA,
			CodebookAddr:   e.sealCodebookBuf.BDA,
			CacheCodeAddr:  st.qsaVCache[l].BDA,
			CacheScaleAddr: st.qsaVScale[l].BDA,
			PageToSlotAddr: ks.pageToSlotBuf.BDA,
			SysDirAddr:     ks.sysDirBuf.BDA,
			StartTok:       uint32(sTok),
			Side:           1,
		}
		e.vkCtx.CmdBindDispatch(cb, vPipe, unsafe.Pointer(&pcEncV), uint32(unsafe.Sizeof(pcEncV)), uint32(bTok*4), 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
	}

	// 3. Direct GPU Write-Through of all newly sealed pages into SysRAM GTT backing store!
	pcGath := e.kvDirectTransferPC(st, l, slotMapBDA, 0, pStart, nSealP)
	e.vkCtx.CmdBindDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), uint32(nSealP), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if pStart+nSealP > ks.touchedPages {
		ks.touchedPages = pStart + nSealP
	}
	sl.sealedEnd = targetSealed
	return nil
}

// cmdSealKVAttention dispatches 3-region SealKV attention (exact FP16 Sink + exact FP16 Window + sealed CPTC+BMS middle).
func (e *Engine) cmdSealKVAttention(cb *vk.CommandBuffer, st *SessionState, l int, qFullAddr, selAddr, widthsAddr, outAddr uint64, selStride, T, padOutF16 uint32) {
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
	var meanAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.BDA
	}
	pc := spirv.SealKVAttnPushConst{
		QFullAddr:      qFullAddr,
		KCacheAddr:     st.qsaKCache[l].BDA,
		VCacheAddr:     st.qsaVCache[l].BDA,
		KScaleAddr:     st.qsaKScale[l].BDA,
		VScaleAddr:     st.qsaVScale[l].BDA,
		SelAddr:        selAddr,
		WidthsAddr:     widthsAddr,
		OutAddr:        outAddr,
		PageToSlotAddr: ks.pageToSlotBuf.BDA,
		SysDirAddr:     ks.sysDirBuf.BDA,
		SinkKVAddr:     sl.sinkBuf.BDA,
		WinKVAddr:      sl.winBuf.BDA,
		MeanAddr:       meanAddr,
		CodebookAddr:   e.sealCodebookBuf.BDA,
		SelStride:      selStride,
		SealedEnd:      uint32(sl.sealedEnd),
		PadOutF16:      padOutF16,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeSealAttn, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(e.Cfg.NHead), T, 1)
}
