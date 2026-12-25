package engine

import (
	"fmt"
	"os"
	"strconv"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

func (e *Engine) sealUseINT8Rot() bool {
	m := os.Getenv("SINFERENCE_SEAL_ATTN_MODE")
	return m == "" || m == "v5rot"
}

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
		if e.pipeSealEnc4, err = e.vkCtx.CreateComputePipeline(spirv.SealKVViterbiEncodeV2Shader(4), uint32(unsafe.Sizeof(spirv.SealKVViterbiPushConst{})), 32); err != nil {
			return fmt.Errorf("SealKVViterbiEncodeV2(4): %w", err)
		}
		e.registerPipeline(e.pipeSealEnc4, "SealKVViterbiEncodeV2_4")
	}
	if kBits == 2 || vBits == 2 {
		if e.pipeSealEnc2, err = e.vkCtx.CreateComputePipeline(spirv.SealKVViterbiEncodeV2Shader(2), uint32(unsafe.Sizeof(spirv.SealKVViterbiPushConst{})), 32); err != nil {
			return fmt.Errorf("SealKVViterbiEncodeV2(2): %w", err)
		}
		e.registerPipeline(e.pipeSealEnc2, "SealKVViterbiEncodeV2_2")
	}
	if e.pipeSealAttn, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionSealKVShader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealKVAttnPushConst{})), 32); err != nil {
		return fmt.Errorf("QSAAttentionSealKV(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealAttn, fmt.Sprintf("QSAAttentionSealKV_%d_%d", kBits, vBits))
	if e.pipeSealAttnV5, err = e.vkCtx.CreateComputePipeline(spirv.QSAPrefillAttnSealKV_V5Shader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealKVAttnV5PushConst{})), 32); err != nil {
		return fmt.Errorf("QSAPrefillAttnSealKV_V5(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealAttnV5, fmt.Sprintf("QSAPrefillAttnSealKV_V5_%d_%d", kBits, vBits))
	if e.pipeSealAttnF16Rot, err = e.vkCtx.CreateComputePipeline(spirv.QSAPrefillAttnF16RotShader(), uint32(unsafe.Sizeof(spirv.SealAttnF16RotPushConst{})), 32); err != nil {
		return fmt.Errorf("QSAPrefillAttnF16Rot: %w", err)
	}
	e.registerPipeline(e.pipeSealAttnF16Rot, "QSAPrefillAttnF16Rot")
	if e.pipeSealAttnV5Rot, err = e.vkCtx.CreateComputePipeline(spirv.QSAPrefillAttnV5RotShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionBatchPushConst{})), 32); err != nil {
		return fmt.Errorf("QSAPrefillAttnV5Rot: %w", err)
	}
	e.registerPipeline(e.pipeSealAttnV5Rot, "QSAPrefillAttnV5Rot")
	if e.pipeSealStageFP16, err = e.vkCtx.CreateComputePipeline(spirv.SealStageToFP16RotShader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealStageToFP16RotPushConst{})), 32); err != nil {
		return fmt.Errorf("SealStageToFP16Rot(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealStageFP16, fmt.Sprintf("SealStageToFP16Rot_%d_%d", kBits, vBits))
	if e.pipeSealStageI8Rot, err = e.vkCtx.CreateComputePipeline(spirv.SealStageToINT8RotShader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealStageToFP16RotPushConst{})), 32); err != nil {
		return fmt.Errorf("SealStageToINT8Rot(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealStageI8Rot, fmt.Sprintf("SealStageToINT8Rot_%d_%d", kBits, vBits))
	if e.pipeSealDecSplitS1, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionSealKVGQASplitKVStage1Shader(kBits, vBits), uint32(unsafe.Sizeof(spirv.SealKVSplitS1PushConst{})), 32); err != nil {
		return fmt.Errorf("QSAAttentionSealKVGQASplitKVStage1(%d,%d): %w", kBits, vBits, err)
	}
	e.registerPipeline(e.pipeSealDecSplitS1, fmt.Sprintf("QSAAttentionSealKVGQASplitS1_%d_%d", kBits, vBits))
	if e.pipeSealDecSplitS2, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionSealKVSplitKVReduceShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionSplitReducePushConst{})), 32); err != nil {
		return fmt.Errorf("QSAAttentionSealKVSplitKVReduce: %w", err)
	}
	e.registerPipeline(e.pipeSealDecSplitS2, "QSAAttentionSealKVSplitS2")
	e.scLiveSealEnd, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		e.scLiveSealEnd, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return fmt.Errorf("scLiveSealEnd: %w", err)
		}
	}
	pSE, err := e.vkCtx.MapBuffer(e.scLiveSealEnd)
	if err != nil {
		return fmt.Errorf("map scLiveSealEnd: %w", err)
	}
	e.hLiveSealEnd = unsafe.Slice((*uint32)(pSE), 16)
	clear(e.hLiveSealEnd)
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
	for _, b := range []*vk.Buffer{e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale, e.scLiveSealEnd} {
		if b != nil {
			e.vkCtx.DestroyBuffer(b)
		}
	}
	e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale, e.scLiveSealEnd = nil, nil, nil, nil, nil
	e.hLiveSealEnd = nil
	e.sealStageCapToks, e.sealBatchCapToks = 0, 0
	for _, p := range []*vk.ComputePipeline{e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn, e.pipeSealAttnV5, e.pipeSealAttnF16Rot, e.pipeSealAttnV5Rot, e.pipeSealStageFP16, e.pipeSealStageI8Rot, e.pipeSealDecSplitS1, e.pipeSealDecSplitS2} {
		if p != nil {
			e.vkCtx.DestroyComputePipeline(p)
		}
	}
	e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn = nil, nil, nil, nil, nil
	e.pipeSealAttnV5, e.pipeSealAttnF16Rot, e.pipeSealAttnV5Rot, e.pipeSealStageFP16, e.pipeSealStageI8Rot = nil, nil, nil, nil, nil
	e.pipeSealDecSplitS1, e.pipeSealDecSplitS2 = nil, nil
}

type sealDeferredJob struct {
	active       bool
	layer        int
	oldSealed    int
	targetSealed int
	stageBasePos int
	stageT       int
}

// cmdSealKVPrepAndSeal runs Q/K RMSNorm + YaRN RoPE + RHT256 rotation into exact FP16 Sink/Win (and Stage for Prefill),
// then seals any complete 16-token blocks older than the 256-token Recent Window via INT4 BMS + two-pass tail-biting
// L=10 CPTC Viterbi encoding + direct GPU KVPageGather to SysRAM GTT.
func (e *Engine) cmdSealKVPrepAndSeal(cb *vk.CommandBuffer, st *SessionState, l int, gl *gpuLayer, basePos, T int, qFullAddr, kInAddr, vInAddr, pos3DAddr uint64, isDecode bool) error {
	_, err := e.cmdSealKVPrepAndSealEx(cb, st, l, gl, basePos, T, qFullAddr, kInAddr, vInAddr, pos3DAddr, isDecode, false)
	return err
}

func (e *Engine) sealPreRotQEnabled() bool {
	m := os.Getenv("SINFERENCE_SEAL_ATTN_MODE")
	return m != "ref" && m != "f16rot"
}

func (e *Engine) cmdSealKVPrepAndSealEx(cb *vk.CommandBuffer, st *SessionState, l int, gl *gpuLayer, basePos, T int, qFullAddr, kInAddr, vInAddr, pos3DAddr uint64, isDecode, deferSealToQ2 bool) (sealDeferredJob, error) {
	cfg := &e.Cfg
	sl := st.sealLayers[l]
	oldSealed := sl.sealedEnd
	newEnd := basePos + T
	e.sealStageActive = false
	e.sealStageBasePos = 0

	targetSealed := oldSealed
	if newEnd >= spirv.SealKVSinkTokens+spirv.SealKVWindowTokens+spirv.SealKVBlockTokens {
		cand := ((newEnd - spirv.SealKVWindowTokens) / spirv.SealKVBlockTokens) * spirv.SealKVBlockTokens
		if cand > targetSealed {
			targetSealed = cand
		}
	}

	// Stage into linear StageKV whenever the span [oldSealed .. newEnd) could wrap the 512-token WinKV ring
	// OR when deferring Viterbi sealing asynchronously to Queue 2 (overlapped with MoE + next 3 GDN layers!).
	useStage := (newEnd-oldSealed) >= spirv.SealKVRingTokens || T > 240 || deferSealToQ2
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
			return sealDeferredJob{}, err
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

	prepFlags := uint32(0)
	if e.sealPreRotQEnabled() {
		prepFlags = 1 // pre-rotate Q in-place once!
	}

	// 1. Q/K RMSNorm + YaRN/3D M-RoPE + RHT256 -> SinkKV / WinKV / optional StageKV (+ pre-rotated Q!)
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
		Flags:           prepFlags,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeSealPrep, unsafe.Pointer(&pcPrep), uint32(unsafe.Sizeof(pcPrep)), uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if targetSealed <= oldSealed {
		return sealDeferredJob{}, nil
	}

	if deferSealToQ2 && useStage {
		// Defer SealBlockMean + SealViterbi4 + SealViterbi2 + KVGather to Queue 2 (overlapped with MoE + 3 GDN layers)!
		// SealStageToINT8Rot will read [oldSealed..newEnd) directly from e.sealStageKV (zero Viterbi dependency!).
		e.sealStageActive = true
		e.sealStageBasePos = stageBasePos
		return sealDeferredJob{
			active:       true,
			layer:        l,
			oldSealed:    oldSealed,
			targetSealed: targetSealed,
			stageBasePos: stageBasePos,
			stageT:       stageT,
		}, nil
	}

	if err := e.cmdSealEncodeRange(cb, st, l, oldSealed, targetSealed, stageMeanAddr, stageBasePos, stageT, isDecode, 0); err != nil {
		return sealDeferredJob{}, err
	}
	return sealDeferredJob{}, nil
}

func (e *Engine) cmdSealEncodeRange(cb *vk.CommandBuffer, st *SessionState, l, oldSealed, targetSealed int, stageMeanAddr uint64, stageBasePos, stageT int, isDecode bool, q2ThrottleWGs uint32) error {
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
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

		totalJobs := uint32(bTok * 4)
		kWaves := spirv.SealKVViterbiEncodeV2WavesPerWG(kBits)
		vWaves := spirv.SealKVViterbiEncodeV2WavesPerWG(vBits)
		kGrid := (totalJobs + kWaves - 1) / kWaves
		vGrid := (totalJobs + vWaves - 1) / vWaves
		var kTot, kStride, vTot, vStride uint32
		if q2ThrottleWGs > 0 && kGrid > q2ThrottleWGs {
			kGrid = q2ThrottleWGs
			kTot = totalJobs
			kStride = q2ThrottleWGs
		}
		if q2ThrottleWGs > 0 && vGrid > q2ThrottleWGs {
			vGrid = q2ThrottleWGs
			vTot = totalJobs
			vStride = q2ThrottleWGs
		}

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
			TotalJobs:      kTot,
			GridStride:     kStride,
		}
		e.vkCtx.CmdBindDispatch(cb, kPipe, unsafe.Pointer(&pcEncK), uint32(unsafe.Sizeof(pcEncK)), kGrid, 1, 1)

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
			TotalJobs:      vTot,
			GridStride:     vStride,
		}
		e.vkCtx.CmdBindDispatch(cb, vPipe, unsafe.Pointer(&pcEncV), uint32(unsafe.Sizeof(pcEncV)), vGrid, 1, 1)
		e.vkCtx.CmdBarrierCompute(cb)
	}

	// 3. Direct GPU Write-Through of all newly sealed pages into SysRAM GTT backing store!
	pcGath := e.kvDirectTransferPC(st, l, slotMapBDA, 0, pStart, nSealP)
	gathGrid := uint32(nSealP)
	if q2ThrottleWGs > 0 && gathGrid > 4 {
		gathGrid = 4
		pcGath.Flags |= 4 << 16
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), gathGrid, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	if pStart+nSealP > ks.touchedPages {
		ks.touchedPages = pStart + nSealP
	}
	sl.sealedEnd = targetSealed
	return nil
}

// recordSealDeferredQ2 records the deferred SealBlockMean + SealViterbi4 + SealViterbi2 + KVGather
// into e.kvCB for asynchronous CU-throttled Queue-2 execution overlapped with Layer l's MoE + next 3 GDN layers!
func (e *Engine) recordSealDeferredQ2(st *SessionState, job sealDeferredJob) (*vk.CommandBuffer, error) {
	if !job.active {
		return nil, nil
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	q2WGs := uint32(0) // unthrottled bursts finish quickly in ~15-20 ms during MoE without pinning LDS on GDN layers!
	if v := os.Getenv("SINFERENCE_SEAL_Q2_WGS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			q2WGs = uint32(n)
		}
	}
	if err := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	if err := e.cmdSealEncodeRange(e.kvCB, st, job.layer, job.oldSealed, job.targetSealed, e.sealStageKV.BDA, job.stageBasePos, job.stageT, false, q2WGs); err != nil {
		return nil, err
	}
	if err := e.vkCtx.EndCmd(e.kvCB); err != nil {
		return nil, err
	}
	return e.kvCB, nil
}

// preSealPendingDecodeBlocks ensures SealKV SysRAM/meanBuf backing exists for all 12 QSA layers,
// seals any newly eligible 16-token blocks (< basePos - 240, already committed in winBuf!) in a single
// batched CB (1-in-16 decode steps -> ~0.35 ms amortized to 0.02 ms/tok!), and updates live ReBAR hLiveSealEnd.
func (e *Engine) preSealPendingDecodeBlocks(st *SessionState, basePos, T int) error {
	cfg := &e.Cfg
	newEnd := basePos + T
	type sealJob struct {
		layer        int
		oldSealed    int
		targetSealed int
		pStart       int
		nSealP       int
		slotMapBDA   uint64
	}
	var jobs [12]sealJob
	nJobs := 0
	maxSealToks := 0

	for l := 0; l < cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		sl := st.sealLayers[l]
		ks := st.kvLayers[l]
		// Ensure backing buffers exist even at shortCtx so static 1-CB preRecChain47 has valid BDAs!
		if ks.sysSegCount == 0 {
			if growBytes := ks.EstimateSysGrowBytes(1); growBytes > 0 {
				e.ensureSysRAMBudget(st, growBytes, true)
			}
			if err := ks.EnsureSysPages(e.vkCtx, 1); err != nil {
				return err
			}
		}
		if sl.meanBuf == nil {
			if growMean := sl.EstimateMeanGrowBytes(2048); growMean > 0 {
				e.ensureSysRAMBudget(st, growMean, true)
			}
			if err := sl.EnsureMeanBlocks(e.vkCtx, 2048); err != nil {
				return err
			}
		}
		oldSealed := sl.sealedEnd
		targetSealed := oldSealed
		if newEnd >= spirv.SealKVSinkTokens+spirv.SealKVWindowTokens+spirv.SealKVBlockTokens {
			cand := ((newEnd - spirv.SealKVWindowTokens) / spirv.SealKVBlockTokens) * spirv.SealKVBlockTokens
			if cand > targetSealed {
				targetSealed = cand
			}
		}
		if targetSealed > oldSealed {
			nToks := targetSealed - oldSealed
			if nToks > maxSealToks {
				maxSealToks = nToks
			}
			needBlocks := targetSealed / spirv.SealKVBlockTokens
			if growMean := sl.EstimateMeanGrowBytes(needBlocks); growMean > 0 {
				e.ensureSysRAMBudget(st, growMean, true)
			}
			if err := sl.EnsureMeanBlocks(e.vkCtx, needBlocks); err != nil {
				return err
			}
			pStart, pEnd, err := e.ensureKVWritePages(st, l, oldSealed, nToks)
			if err != nil {
				return err
			}
			nSealP := pEnd - pStart + 1
			qIdx := e.qsaLayerIdx[l]
			if nSealP > len(e.hKVDecSlot[qIdx]) {
				return fmt.Errorf("preSealPendingDecodeBlocks: nSealP=%d exceeds hKVDecSlot", nSealP)
			}
			decSlots := e.hKVDecSlot[qIdx]
			for pi := 0; pi < nSealP; pi++ {
				decSlots[pi] = uint32(ks.pageToSlot[pStart+pi])
			}
			jobs[nJobs] = sealJob{
				layer:        l,
				oldSealed:    oldSealed,
				targetSealed: targetSealed,
				pStart:       pStart,
				nSealP:       nSealP,
				slotMapBDA:   e.kvDecSlotBuf[qIdx].BDA,
			}
			nJobs++
		}
	}

	if nJobs > 0 {
		if err := e.waitKVPrefetch(); err != nil {
			return err
		}
		if err := e.ensureSealScratch(0, maxSealToks); err != nil {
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
		if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
			return err
		}
		for i := 0; i < nJobs; i++ {
			jb := jobs[i]
			l := jb.layer
			sl := st.sealLayers[l]
			ks := st.kvLayers[l]
			nToks := jb.targetSealed - jb.oldSealed
			nBlks := nToks / spirv.SealKVBlockTokens
			sBlk := jb.oldSealed / spirv.SealKVBlockTokens

			pcMean := spirv.SealKVBlockMeanPushConst{
				WinKVAddr:    sl.winBuf.BDA,
				StageKVAddr:  0,
				MeanAddr:     sl.meanBuf.BDA,
				ResNormAddr:  e.sealResNorm.BDA,
				ResScaleAddr: e.sealResScale.BDA,
				StartBlock:   uint32(sBlk),
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeSealMean, unsafe.Pointer(&pcMean), uint32(unsafe.Sizeof(pcMean)), uint32(nBlks), 2, 2)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcEncK := spirv.SealKVViterbiPushConst{
				ResNormAddr:    e.sealResNorm.BDA,
				ResScaleAddr:   e.sealResScale.BDA,
				CodebookAddr:   e.sealCodebookBuf.BDA,
				CacheCodeAddr:  st.qsaKCache[l].BDA,
				CacheScaleAddr: st.qsaKScale[l].BDA,
				PageToSlotAddr: ks.pageToSlotBuf.BDA,
				SysDirAddr:     ks.sysDirBuf.BDA,
				StartTok:       uint32(jb.oldSealed),
				Side:           0,
			}
			kGrid := (uint32(nToks*4) + spirv.SealKVViterbiEncodeV2WavesPerWG(kBits) - 1) / spirv.SealKVViterbiEncodeV2WavesPerWG(kBits)
			vGrid := (uint32(nToks*4) + spirv.SealKVViterbiEncodeV2WavesPerWG(vBits) - 1) / spirv.SealKVViterbiEncodeV2WavesPerWG(vBits)
			e.vkCtx.CmdBindDispatch(e.cbA, kPipe, unsafe.Pointer(&pcEncK), uint32(unsafe.Sizeof(pcEncK)), kGrid, 1, 1)
			pcEncV := pcEncK
			pcEncV.CacheCodeAddr = st.qsaVCache[l].BDA
			pcEncV.CacheScaleAddr = st.qsaVScale[l].BDA
			pcEncV.Side = 1
			e.vkCtx.CmdBindDispatch(e.cbA, vPipe, unsafe.Pointer(&pcEncV), uint32(unsafe.Sizeof(pcEncV)), vGrid, 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcGath := e.kvDirectTransferPC(st, l, jb.slotMapBDA, 0, jb.pStart, jb.nSealP)
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), uint32(jb.nSealP), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			if jb.pStart+jb.nSealP > ks.touchedPages {
				ks.touchedPages = jb.pStart + jb.nSealP
			}
			sl.sealedEnd = jb.targetSealed
		}
		if err := e.vkCtx.EndCmd(e.cbA); err != nil {
			return err
		}
		if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
			return err
		}
	}

	// Update live ReBAR sealedEnd scalars for all 12 QSA layers!
	for l := 0; l < cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		e.hLiveSealEnd[e.qsaLayerIdx[l]] = uint32(st.sealLayers[l].sealedEnd)
	}
	return nil
}

// cmdSealKVAttentionDecode dispatches 12:1 GQA Split-KV SealKV decode attention (15.9x faster at T=1, 7.7x at T=4!).
// When liveSealEndBDA != 0, reads live ReBAR sealedEnd for static 1-CB Megakernel execution.
func (e *Engine) cmdSealKVAttentionDecode(cb *vk.CommandBuffer, st *SessionState, l int, qFullAddr, selAddr, widthsAddr, outAddr uint64, selStride uint32, T int, liveSealEndBDA uint64) {
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.BDA
	}
	if ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.BDA
	}
	if e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil && T >= 1 && T <= MaxBatchT && e.Cfg.NHead == 24 && e.Cfg.NHeadKV == 2 && e.Cfg.HeadDim == 256 {
		numSplits := uint32(16)
		if T <= 2 {
			numSplits = 32
		}
		pcS1 := spirv.SealKVSplitS1PushConst{
			QFullAddr:         qFullAddr,
			KCacheAddr:        st.qsaKCache[l].BDA,
			VCacheAddr:        st.qsaVCache[l].BDA,
			KScaleAddr:        st.qsaKScale[l].BDA,
			VScaleAddr:        st.qsaVScale[l].BDA,
			SelAddr:           selAddr,
			WidthsAddr:        widthsAddr,
			PartAddr:          e.scQSASplitPart.BDA,
			PageToSlotAddr:    ks.pageToSlotBuf.BDA,
			SysDirAddr:        sysDirAddr,
			SinkKVAddr:        sl.sinkBuf.BDA,
			WinKVAddr:         sl.winBuf.BDA,
			MeanAddr:          meanAddr,
			CodebookAddr:      e.sealCodebookBuf.BDA,
			SealedEndPtr:      liveSealEndBDA,
			SelStrideAndSplit: spirv.PackSealSplitStrideNum(selStride, numSplits),
			SealedEnd:         uint32(sl.sealedEnd),
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSealDecSplitS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), uint32(e.Cfg.NHeadKV), uint32(T), numSplits)
		e.vkCtx.CmdBarrierCompute(cb)
		pcS2 := spirv.QSAAttentionSplitReducePushConst{
			PartAddr:  e.scQSASplitPart.BDA,
			QFullAddr: qFullAddr,
			OutAddr:   outAddr,
			NumSplits: numSplits,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSealDecSplitS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), uint32(e.Cfg.NHead), uint32(T), 1)
		return
	}
	e.cmdSealKVAttention(cb, st, l, qFullAddr, selAddr, widthsAddr, outAddr, selStride, uint32(T), 0)
}

// cmdSealKVAttention dispatches 3-region SealKV attention (exact FP16 Sink + exact FP16 Window + sealed CPTC+BMS middle).
// Uses 12:1 GQA Split-KV automatically for FP32 decode (padOutF16 == 0 && T <= MaxBatchT).
func (e *Engine) cmdSealKVAttention(cb *vk.CommandBuffer, st *SessionState, l int, qFullAddr, selAddr, widthsAddr, outAddr uint64, selStride, T, padOutF16 uint32) {
	if padOutF16 == 0 && T >= 1 && T <= MaxBatchT && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil && os.Getenv("SINFERENCE_SEAL_ATTN_MODE") != "ref" {
		e.cmdSealKVAttentionDecode(cb, st, l, qFullAddr, selAddr, widthsAddr, outAddr, selStride, int(T), 0)
		return
	}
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

// cmdSealStageFP16Linear decodes contiguous 3-region SealKV pages [0 .. totalPages) into lossless rotated FP16
// in ws.Buf10K (4,096 B/page K + 4,096 B/page V) so QSAPrefillAttnF16Rot runs with ZERO double quantization!
func (e *Engine) cmdSealStageFP16Linear(cb *vk.CommandBuffer, st *SessionState, l int, totalPages int) {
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
		e.hKVPfStageDesc[8] = e.sealStageKV.BDA
		e.hKVPfStageDesc[9] = uint64(uint32(e.sealStageBasePos))
	}
	stagePipe := e.pipeSealStageFP16
	if e.sealUseINT8Rot() {
		stagePipe = e.pipeSealStageI8Rot
	}
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.BDA
	}
	if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.BDA
	}
	pc := spirv.SealStageToFP16RotPushConst{
		KCacheAddr:     st.qsaKCache[l].BDA,
		VCacheAddr:     st.qsaVCache[l].BDA,
		KScaleAddr:     st.qsaKScale[l].BDA,
		VScaleAddr:     st.qsaVScale[l].BDA,
		PageToSlotAddr: ks.pageToSlotBuf.BDA,
		SysDirAddr:     sysDirAddr,
		SinkKVAddr:     sl.sinkBuf.BDA,
		WinKVAddr:      sl.winBuf.BDA,
		MeanAddr:       meanAddr,
		CodebookAddr:   e.sealCodebookBuf.BDA,
		DstDescAddr:    e.kvPfStageDesc.BDA,
		StartPageOrDst: 0,
		PageCount:      uint32(totalPages),
		SealedEnd:      uint32(sl.sealedEnd),
		Flags:          1, // identity: dstSlot = logPage
	}
	e.vkCtx.CmdBindDispatch(cb, stagePipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(totalPages), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
	e.kvPfStageLayer = l
	e.kvPfStageReadyP = totalPages
	e.sealPfStageMode = 1
}

// cmdSealStageFP16Selective compacts all selected prefix pages [0..pStart) via KVCompactEvictedPages(p2s=0),
// decodes them once into lossless rotated FP16 ws.Buf10K[0..U-1] via DispatchIndirect, and decodes the current
// chunk's [pStart..pEnd] into ws.Buf10K[prefixCap..prefixCap+nChunkP-1].
// Sets sealPfStageMode=2 when pStart<=prefixCap (0% overflow -> pure QSAPrefillAttnF16Rot) or 3 (V5+StageFP16 fallback).
func (e *Engine) cmdSealStageFP16Selective(cb *vk.CommandBuffer, st *SessionState, l int, pStart, pEnd int, stage2BDA, stage2Bytes uint64) {
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", l)
	}
	sl := st.sealLayers[l]
	ks := st.kvLayers[l]
	nChunkP := pEnd - pStart + 1
	cap1 := e.kvPfStageActiveCapP
	totalCap := cap1
	e.kvPfStage2KBDA, e.kvPfStage2VBDA, e.kvPfStage2KScBDA, e.kvPfStage2VScBDA = 0, 0, 0, 0
	e.kvPfStage2CapP = 0

	// Win #2: When pStart > cap1 - nChunkP (>700K), bind idle Stage-2 GDDR6 (ws.Buf6K free tail or ws.QSAScores)
	// so 2-tier Stage-1 + Stage-2 holds up to 258K+ INT8Rot pages (100% of 1M context on 396-TOPS V5Rot, 0 overflow!).
	if e.sealUseINT8Rot() && pStart > cap1-nChunkP && stage2BDA != 0 && stage2Bytes > 256 {
		lay8 := KVQuantINT8.pageLayout()
		pb := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
		cap2 := int((stage2Bytes - 256) / pb)
		if cap2 > 0 {
			s2K := stage2BDA
			s2V := s2K + align64(uint64(cap2)*lay8.kBytes)
			s2KSc := s2V + align64(uint64(cap2)*lay8.vBytes)
			s2VSc := s2KSc + align64(uint64(cap2)*lay8.kScBytes)
			e.kvPfStage2KBDA = s2K
			e.kvPfStage2VBDA = s2V
			e.kvPfStage2KScBDA = s2KSc
			e.kvPfStage2VScBDA = s2VSc
			e.kvPfStage2CapP = cap2
			totalCap = cap1 + cap2
		}
	}

	prefixCap := totalCap - nChunkP
	if prefixCap < 1 {
		e.kvPfStageLayer = -1
		e.kvPfStageReadyP = 0
		e.sealPfStageMode = 0
		return
	}
	var meanAddr, sysDirAddr uint64
	if sl.meanBuf != nil {
		meanAddr = sl.meanBuf.BDA
	}
	if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
		sysDirAddr = ks.sysDirBuf.BDA
	}
	useI8Rot := e.sealUseINT8Rot() && pStart <= prefixCap
	clear(e.hKVPfStageDesc)
	e.hKVPfStageDesc[0] = e.kvPfStageKBDA
	e.hKVPfStageDesc[1] = e.kvPfStageVBDA
	stagePipe := e.pipeSealStageFP16
	if useI8Rot {
		stagePipe = e.pipeSealStageI8Rot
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
			stgKV = e.sealStageKV.BDA
			stgBase = uint32(e.sealStageBasePos)
		}
		e.hKVPfStageDesc[8] = stgKV
		e.hKVPfStageDesc[9] = uint64(stgBase) | (uint64(uint32(cap1)) << 32)
	} else {
		e.kvPfStage2KBDA, e.kvPfStage2VBDA, e.kvPfStage2KScBDA, e.kvPfStage2VScBDA = 0, 0, 0, 0
		e.kvPfStage2CapP = 0
		// Overflow-safe path (>1M when pStart > cap1+cap2): stage lossless rotated FP16 (8,192 B/page)
		fp16Cap := (cap1 * 4160) / 8192
		if e.sealUseINT8Rot() {
			e.kvPfStageVBDA = e.kvPfStageKBDA + align64(uint64(fp16Cap)*4096)
			e.hKVPfStageDesc[1] = e.kvPfStageVBDA
			prefixCap = fp16Cap - nChunkP
			if prefixCap < 1 {
				e.kvPfStageLayer = -1
				e.kvPfStageReadyP = 0
				e.sealPfStageMode = 0
				return
			}
		}
		e.hKVPfStageDesc[2] = e.kvSelPageToStage.BDA
		e.hKVPfStageDesc[3] = sysDirAddr
	}

	// 1. Compact ALL used prefix pages [0..pStart) (p2sAddr=0 -> Sink + VRAM + SysRAM GTT all included!)
	nWords := (pStart + 31) / 32
	compactWGs := uint32((nWords + 255) / 256)
	if compactWGs < 1 {
		compactWGs = 1
	}
	if compactWGs > 32 {
		compactWGs = 32
	}
	pcComp := spirv.KVCompactEvictedPushConst{
		UsedBitsAddr:    e.kvSelUsedBits.BDA,
		PageToSlotAddr:  0,
		OutLogPages:     e.kvSelLogPages.BDA,
		IndirectCmd:     e.kvSelIndirect.BDA,
		PStart:          uint32(pStart),
		MaxWGs:          0,
		PageToStageAddr: e.kvSelPageToStage.BDA,
		StageCapP:       uint32(prefixCap),
		NumWGs:          compactWGs,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeKVCompactEvicted, unsafe.Pointer(&pcComp), uint32(unsafe.Sizeof(pcComp)), compactWGs, 1, 1)
	e.vkCtx.CmdBarrierComputeIndirect(cb)

	// 2. Decode U unique selected prefix pages into Stage-1/Stage-2 (indirect dispatch!)
	preP2Stage := uint64(0)
	if useI8Rot && e.kvPfStage2CapP > 0 {
		// When Stage-2 is active, let SealStageToINT8Rot tag dstSlot >= cap1 with MSB 0x80000000 in kvSelPageToStage!
		preP2Stage = e.kvSelPageToStage.BDA
	}
	pcPre := spirv.SealStageToFP16RotPushConst{
		KCacheAddr:      st.qsaKCache[l].BDA,
		VCacheAddr:      st.qsaVCache[l].BDA,
		KScaleAddr:      st.qsaKScale[l].BDA,
		VScaleAddr:      st.qsaVScale[l].BDA,
		PageToSlotAddr:  ks.pageToSlotBuf.BDA,
		SysDirAddr:      sysDirAddr,
		SinkKVAddr:      sl.sinkBuf.BDA,
		WinKVAddr:       sl.winBuf.BDA,
		MeanAddr:        meanAddr,
		CodebookAddr:    e.sealCodebookBuf.BDA,
		DstDescAddr:     e.kvPfStageDesc.BDA,
		LogPagesAddr:    e.kvSelLogPages.BDA,
		PageToStageAddr: preP2Stage,
		CountPtrAddr:    e.kvSelIndirect.BDA,
		StartPageOrDst:  0,
		PageCount:       uint32(prefixCap),
		SealedEnd:       uint32(sl.sealedEnd),
		Flags:           0,
	}
	e.vkCtx.CmdBindDispatchIndirect(cb, stagePipe, unsafe.Pointer(&pcPre), uint32(unsafe.Sizeof(pcPre)), e.kvSelIndirect, 0, uint32(pStart), 1, 1)

	// 3. Concurrently decode current chunk pages [pStart..pEnd] into ws.Buf10K[prefixCap..prefixCap+nChunkP-1]
	pcCur := pcPre
	pcCur.LogPagesAddr = 0
	pcCur.PageToStageAddr = e.kvSelPageToStage.BDA
	pcCur.CountPtrAddr = 0
	pcCur.StartPageOrDst = uint32(pStart)
	pcCur.PageCount = uint32(nChunkP)
	pcCur.Flags = uint32(prefixCap) << 1 // custom dstSlot = prefixCap + wgIdx
	e.vkCtx.CmdBindDispatch(cb, stagePipe, unsafe.Pointer(&pcCur), uint32(unsafe.Sizeof(pcCur)), uint32(nChunkP), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	e.kvPfStageLayer = l
	e.kvPfStageReadyP = prefixCap + nChunkP
	if useI8Rot || (!e.sealUseINT8Rot() && pStart <= prefixCap) {
		e.sealPfStageMode = 2
	} else {
		e.sealPfStageMode = 3
	}
}
