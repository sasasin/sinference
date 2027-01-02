package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func (e *Engine) sealUseINT8Rot() bool {
	return true
}

const (
	sealSinkBytes = uint64(isa.SealKVSinkTokens) * 2 * 2 * 128 * 4 // 256 KiB/layer (exact FP16 rotated K/V)
	sealWinBytes  = uint64(isa.SealKVRingTokens) * 2 * 2 * 128 * 4 // 1 MiB/layer (512-tok ring, exact FP16)
	sealTokBytes  = uint64(2 * 2 * 128 * 4)                        // 2,048 B/tok (2 kvh * 2 sides * 256 FP16)
	sealBlkBytes  = uint64(2 * isa.SealKVMeanU32PerH * 4)          // 544 B / 16-tok block (INT4 BMS + scales)
)

// sealLayerState holds per-QSA-layer SealKV auxiliary buffers:
//   - sinkBuf: exact FP16 rotated K/V for positions [0 .. 128) in VRAM (256 KiB)
//   - winBuf:  exact FP16 rotated K/V 512-token ring for unsealed positions >= sealedEnd in VRAM (1 MiB)
//   - meanBuf: INT4 Block-Mean Subtraction (BMS) records [capBlocks, 2 kvh, 68 u32] in SysRAM GTT
//   - sealedEnd: logical token boundary; [128 .. sealedEnd) are sealed in paged VRAM + SysRAM GTT
type sealLayerState struct {
	sinkBuf       *hsa.Buffer
	winBuf        *hsa.Buffer
	meanBuf       *hsa.Buffer
	hMeanU32      []uint32
	meanCapBlocks int
	sealedEnd     int
}

func newSealLayerState(hsaCtx *hsa.Context) (*sealLayerState, error) {
	allocDev := func(sz uint64) (*hsa.Buffer, error) {
		b, err := hsaCtx.AllocVRAM(align64(sz))
		if err != nil {
			b, err = hsaCtx.AllocVRAM(align64(sz))
			if err != nil {
				return nil, err
			}
		}
		return b, nil
	}
	sl := &sealLayerState{
		sealedEnd: isa.SealKVSinkTokens,
	}
	var err error
	if sl.sinkBuf, err = allocDev(sealSinkBytes); err != nil {
		sl.Close(hsaCtx)
		return nil, err
	}
	if sl.winBuf, err = allocDev(sealWinBytes); err != nil {
		sl.Close(hsaCtx)
		return nil, err
	}
	return sl, nil
}

func (sl *sealLayerState) EstimateMeanGrowBytes(needBlocks int) uint64 {
	if sl == nil || (needBlocks <= sl.meanCapBlocks && sl.meanBuf != nil) {
		return 0
	}
	newCap := 2048
	for newCap < needBlocks {
		newCap *= 2
	}
	return align64(uint64(newCap) * sealBlkBytes)
}

func (sl *sealLayerState) EnsureMeanBlocks(hsaCtx *hsa.Context, needBlocks int) error {
	if needBlocks <= sl.meanCapBlocks && sl.meanBuf != nil {
		return nil
	}
	newCap := 2048
	for newCap < needBlocks {
		newCap *= 2
	}
	newBytes := align64(uint64(newCap) * sealBlkBytes)
	b, err := hsaCtx.AllocHostFine(newBytes)
	if err != nil {
		return fmt.Errorf("seal meanBuf (%d blocks): %w", newCap, err)
	}
	p := b.Ptr
	newU32 := unsafe.Slice((*uint32)(p), newCap*2*isa.SealKVMeanU32PerH)
	if sl.meanBuf != nil && len(sl.hMeanU32) > 0 {
		copy(newU32, sl.hMeanU32)
		sl.meanBuf.Free()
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

func (sl *sealLayerState) Reset(hsaCtx *hsa.Context) {
	if sl == nil {
		return
	}
	sl.sealedEnd = isa.SealKVSinkTokens
	if sl.meanCapBlocks > 4096 && sl.meanBuf != nil && hsaCtx != nil {
		sl.meanBuf.Free()
		sl.meanBuf = nil
		sl.hMeanU32 = nil
		sl.meanCapBlocks = 0
	}
}

func (sl *sealLayerState) Close(hsaCtx *hsa.Context) {
	if sl == nil || hsaCtx == nil {
		return
	}
	if sl.sinkBuf != nil {
		sl.sinkBuf.Free()
		sl.sinkBuf = nil
	}
	if sl.winBuf != nil {
		sl.winBuf.Free()
		sl.winBuf = nil
	}
	if sl.meanBuf != nil {
		sl.meanBuf.Free()
		sl.meanBuf = nil
		sl.hMeanU32 = nil
		sl.meanCapBlocks = 0
	}
}

func (e *Engine) loadSealPipeline(spec rdna4.KernelSpec, label string) (*hsa.Kernel, error) {
	p, err := e.hsaCtx.LoadSpec(spec)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	e.registerPipeline(p, label)
	return p, nil
}

func (e *Engine) initSealEncodePipelines(kBits, vBits int) error {
	var err error
	if e.pipeSealPrep, err = e.loadSealPipeline(isa.QSANormRoPEKVSealPrepSpec(), "QSANormRoPEKVSealPrep"); err != nil {
		return err
	}
	if e.pipeSealMean, err = e.loadSealPipeline(isa.SealKVBlockMeanSpec(), "SealKVBlockMean"); err != nil {
		return err
	}
	if kBits == 4 || vBits == 4 {
		if e.pipeSealEnc4, err = e.loadSealPipeline(isa.SealKVViterbiEncodeV3FastSpec(4), "SealKVViterbiEncodeV2_4"); err != nil {
			return err
		}
	}
	if kBits == 2 || vBits == 2 {
		if e.pipeSealEnc2, err = e.loadSealPipeline(isa.SealKVViterbiEncodeV3FastSpec(2), "SealKVViterbiEncodeV2_2"); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) initSealAttnPipelines(kBits, vBits int) error {
	var err error
	if e.pipeSealAttn, err = e.loadSealPipeline(isa.QSAAttentionSealKVSpec(kBits, vBits), fmt.Sprintf("QSAAttentionSealKV_%d_%d", kBits, vBits)); err != nil {
		return err
	}
	if e.pipeSealAttnV5, err = e.loadSealPipeline(isa.QSAPrefillAttnSealKV_V5Spec(kBits, vBits), fmt.Sprintf("QSAPrefillAttnSealKV_V5_%d_%d", kBits, vBits)); err != nil {
		return err
	}
	if e.pipeSealAttnF16Rot, err = e.loadSealPipeline(isa.QSAPrefillAttnF16RotSpec(), "QSAPrefillAttnF16Rot"); err != nil {
		return err
	}
	if e.pipeSealAttnV5Rot, err = e.loadSealPipeline(isa.QSAPrefillAttnV5RotSpec(), "QSAPrefillAttnV5Rot"); err != nil {
		return err
	}
	if e.pipeSealStageFP16, err = e.loadSealPipeline(isa.SealStageToFP16RotSpec(kBits, vBits), fmt.Sprintf("SealStageToFP16Rot_%d_%d", kBits, vBits)); err != nil {
		return err
	}
	if e.pipeSealStageI8Rot, err = e.loadSealPipeline(isa.SealStageToINT8RotSpec(kBits, vBits), fmt.Sprintf("SealStageToINT8Rot_%d_%d", kBits, vBits)); err != nil {
		return err
	}
	if e.pipeSealDecSplitS1, err = e.loadSealPipeline(isa.QSAAttentionSealKVGQASplitKVStage1Spec(kBits, vBits), fmt.Sprintf("QSAAttentionSealKVGQASplitS1_%d_%d", kBits, vBits)); err != nil {
		return err
	}
	e.pipeSealDecSplitS2, err = e.loadSealPipeline(isa.QSAAttentionSealKVSplitKVReduceSpec(), "QSAAttentionSealKVSplitS2")
	return err
}

func (e *Engine) initSealKVResources() error {
	if !e.kvQuant.IsSealKV() {
		return nil
	}
	cbData, _ := isa.BuildSealKVCodebookL10()
	cbBytes := align64(uint64(len(cbData)) * 4)
	var err error
	e.sealCodebookBuf, err = allocReBAR(e.hsaCtx, cbBytes)
	if err != nil {
		e.sealCodebookBuf, err = e.hsaCtx.AllocHostFine(cbBytes)
		if err != nil {
			return fmt.Errorf("sealCodebookBuf: %w", err)
		}
	}
	copy(unsafe.Slice((*float32)(e.sealCodebookBuf.Ptr), len(cbData)), cbData[:])

	kBits, vBits := e.kvQuant.SealBits()
	if err := e.initSealEncodePipelines(kBits, vBits); err != nil {
		return err
	}
	if err := e.configureSealKVQueue(); err != nil {
		return err
	}
	if err := e.initSealAttnPipelines(kBits, vBits); err != nil {
		return err
	}
	e.scLiveSealEnd, err = allocReBAR(e.hsaCtx, 64)
	if err != nil {
		e.scLiveSealEnd, err = e.hsaCtx.AllocHostFine(64)
		if err != nil {
			return fmt.Errorf("scLiveSealEnd: %w", err)
		}
	}
	e.hLiveSealEnd = unsafe.Slice((*uint32)(e.scLiveSealEnd.Ptr), 16)
	clear(e.hLiveSealEnd)
	return nil
}

func (e *Engine) allocSealVRAM(sz uint64) (*hsa.Buffer, error) {
	b, err := e.hsaCtx.AllocVRAM(align64(sz))
	if err != nil {
		b, err = e.hsaCtx.AllocVRAM(align64(sz))
	}
	return b, err
}

func (e *Engine) ensureSealStageKV(needStageToks int) error {
	if needStageToks <= 0 || (e.sealStageKV != nil && e.sealStageCapToks >= needStageToks) {
		return nil
	}
	capT := 1024
	for capT < needStageToks {
		capT *= 2
	}
	if e.sealStageKV != nil {
		e.sealStageKV.Free()
		e.sealStageKV = nil
		e.sealStageCapToks = 0
	}
	b, err := e.allocSealVRAM(uint64(capT) * sealTokBytes)
	if err != nil {
		return fmt.Errorf("sealStageKV (%d toks): %w", capT, err)
	}
	e.sealStageKV = b
	e.sealStageCapToks = capT
	return nil
}

func (e *Engine) ensureSealBatchScratch(needBatchToks int) error {
	if needBatchToks <= 0 || (e.sealResNorm != nil && e.sealBatchCapToks >= needBatchToks) {
		return nil
	}
	capB := 256
	for capB < needBatchToks {
		capB *= 2
	}
	if e.sealResNorm != nil {
		e.sealResNorm.Free()
		e.sealResNorm = nil
	}
	if e.sealResScale != nil {
		e.sealResScale.Free()
		e.sealResScale = nil
	}
	e.sealBatchCapToks = 0
	rn, err := e.allocSealVRAM(uint64(capB) * 2 * 2 * 256 * 4)
	if err != nil {
		return fmt.Errorf("sealResNorm (%d toks): %w", capB, err)
	}
	rs, err := e.allocSealVRAM(uint64(capB) * 2 * 2 * 4)
	if err != nil {
		rn.Free()
		return fmt.Errorf("sealResScale (%d toks): %w", capB, err)
	}
	e.sealResNorm = rn
	e.sealResScale = rs
	e.sealBatchCapToks = capB
	return nil
}

func (e *Engine) ensureSealScratch(needStageToks, needBatchToks int) error {
	if err := e.ensureSealStageKV(needStageToks); err != nil {
		return err
	}
	return e.ensureSealBatchScratch(needBatchToks)
}

func (e *Engine) closeSealKVResources() {
	if e.hsaCtx == nil {
		return
	}
	for _, b := range []*hsa.Buffer{e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale, e.scLiveSealEnd} {
		if b != nil {
			b.Free()
		}
	}
	e.sealCodebookBuf, e.sealStageKV, e.sealResNorm, e.sealResScale, e.scLiveSealEnd = nil, nil, nil, nil, nil
	e.hLiveSealEnd = nil
	e.sealStageCapToks, e.sealBatchCapToks = 0, 0
	for _, p := range []*hsa.Kernel{e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn, e.pipeSealAttnV5, e.pipeSealAttnF16Rot, e.pipeSealAttnV5Rot, e.pipeSealStageFP16, e.pipeSealStageI8Rot, e.pipeSealDecSplitS1, e.pipeSealDecSplitS2} {
		if p != nil {
			p.Destroy()
		}
	}
	e.pipeSealPrep, e.pipeSealMean, e.pipeSealEnc4, e.pipeSealEnc2, e.pipeSealAttn = nil, nil, nil, nil, nil
	e.pipeSealAttnV5, e.pipeSealAttnF16Rot, e.pipeSealAttnV5Rot, e.pipeSealStageFP16, e.pipeSealStageI8Rot = nil, nil, nil, nil, nil
	e.pipeSealDecSplitS1, e.pipeSealDecSplitS2 = nil, nil
}
