package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func (e *Engine) loadEnginePipe(spec rdna4.KernelSpec, label string) (*hsa.Kernel, error) {
	p, err := e.hsaCtx.LoadSpec(spec)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	e.registerPipeline(p, label)
	return p, nil
}

func (e *Engine) compileMatVecPipelines() error {
	e.matVecPipes = make(map[gguf.TensorType]*hsa.Kernel)
	types := []gguf.TensorType{
		gguf.TypeF32, gguf.TypeBF16, gguf.TypeQ8_0, gguf.TypeQ6_K,
		gguf.TypeQ5_0, gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S,
	}
	for _, tt := range types {
		p, err := e.loadEnginePipe(isa.MatVecSpec(tt), "MatVec_"+tt.String())
		if err != nil {
			return err
		}
		e.matVecPipes[tt] = p
	}
	for bt := 1; bt <= 6; bt++ {
		m := make(map[gguf.TensorType]*hsa.Kernel)
		var err error
		if m[gguf.TypeQ8_0], err = e.loadEnginePipe(isa.MatVecQ8_0_SoA_BatchV2Spec(bt), fmt.Sprintf("MatVecQ8_SoA_V2_T%d", bt)); err != nil {
			return err
		}
		if m[gguf.TypeQ6_K], err = e.loadEnginePipe(isa.MatVecQ6_K_BatchSpec(bt), fmt.Sprintf("MatVecQ6K_T%d", bt)); err != nil {
			return err
		}
		if m[gguf.TypeBF16], err = e.loadEnginePipe(isa.MatVecBF16_BatchSpec(bt), fmt.Sprintf("MatVecBF16_T%d", bt)); err != nil {
			return err
		}
		if m[gguf.TypeF32], err = e.loadEnginePipe(isa.MatVecF32_BatchSpec(bt), fmt.Sprintf("MatVecF32_T%d", bt)); err != nil {
			return err
		}
		if e.matVecBF16SmallPipes[bt-1], err = e.loadEnginePipe(isa.MatVecBF16_SmallRowsBatchSpec(bt), fmt.Sprintf("MatVecBF16_Small_T%d", bt)); err != nil {
			return err
		}
		if e.matVecQ8SmallPipes[bt-1], err = e.loadEnginePipe(isa.MatVecQ8_0_SoA_SmallRowsBatchSpec(bt), fmt.Sprintf("MatVecQ8_Small_T%d", bt)); err != nil {
			return err
		}
		e.matVecBatchPipes[bt-1] = m
	}
	return nil
}

func (e *Engine) compileMoEPipelines() error {
	e.batchGateUpPipes = make(map[gguf.TensorType]*hsa.Kernel)
	e.uniqGateUpPipes = make(map[gguf.TensorType]*hsa.Kernel)
	for _, gt := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeQ2_0} {
		p, err := e.loadEnginePipe(isa.BatchMultiExpertGateUpSwiGLUV2Spec(gt), "BatchGateUpV2_"+gt.String())
		if err != nil {
			return err
		}
		e.batchGateUpPipes[gt] = p
		pu, err := e.loadEnginePipe(isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gt), "UniqGateUpV2_"+gt.String())
		if err != nil {
			return err
		}
		e.uniqGateUpPipes[gt] = pu
	}
	var err error
	if e.pipeUniqGateUpIQ2S16R, err = e.loadEnginePipe(isa.BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4), "UniqGateUpV2_IQ2_S_VX_16R"); err != nil {
		return err
	}
	if e.pipeUniqDownIQ4NL64R, err = e.loadEnginePipe(isa.BuildMoEUniqDownV2IQ4NLFastRawSpec(8), "UniqDownV2_IQ4_NL_64R"); err != nil {
		return err
	}
	if e.pipeUniqDownQ20_64R, err = e.loadEnginePipe(isa.BuildMoEUniqDownV2Q20FastRawSpec(4, true), "UniqDownV2_Q2_0_64R_VU"); err != nil {
		return err
	}
	for _, gt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ8_0} {
		p, err := e.loadEnginePipe(isa.BatchMultiExpertGateUpSwiGLUV2Spec(gt), "BatchGateUpV2_"+gt.String())
		if err != nil {
			return err
		}
		e.batchGateUpPipes[gt] = p
	}
	e.batchDownPipes = make(map[gguf.TensorType]*hsa.Kernel)
	e.uniqDownPipes = make(map[gguf.TensorType]*hsa.Kernel)
	for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
		p, err := e.loadEnginePipe(isa.BatchMultiExpertDownAccumV2Spec(dt), "BatchDownV2_"+dt.String())
		if err != nil {
			return err
		}
		e.batchDownPipes[dt] = p
		pu, err := e.loadEnginePipe(isa.BatchUniqueExpertDownV2Spec(dt), "UniqDownV2_"+dt.String())
		if err != nil {
			return err
		}
		e.uniqDownPipes[dt] = pu
	}
	e.batchDownPipes[gguf.TypeQ8_0], err = e.loadEnginePipe(isa.BatchMultiExpertDownAccumV2Spec(gguf.TypeQ8_0), "BatchDownV2_Q8_0")
	return err
}

func (e *Engine) compileSamplingAndCoopPipelines() error {
	var err error
	if e.pipeReduceDown, err = e.loadEnginePipe(isa.ReduceExpertDownSpec(), "ReduceExpertDown"); err != nil {
		return err
	}
	if e.pipePLEApply, err = e.loadEnginePipe(isa.PLEApplyBatchSpec(), "PLEApplyBatch"); err != nil {
		return err
	}
	if e.pipePLECommit, err = e.loadEnginePipe(isa.PLECommitSpec(), "PLECommit"); err != nil {
		return err
	}
	if e.pipeMTPRouter, err = e.loadEnginePipe(isa.MTPRouterTop10Spec(), "MTPRouterTop10"); err != nil {
		return err
	}
	if e.pipeArgmaxTop1, err = e.loadEnginePipe(isa.ArgmaxTop1ProbSpec(), "ArgmaxTop1Prob"); err != nil {
		return err
	}
	if e.pipeArgmaxTop1S1, err = e.loadEnginePipe(isa.ArgmaxTop1ProbStage1Spec(), "ArgmaxTop1ProbS1"); err != nil {
		return err
	}
	if e.pipeArgmaxTop1S2, err = e.loadEnginePipe(isa.ArgmaxTop1ProbStage2Spec(), "ArgmaxTop1ProbS2"); err != nil {
		return err
	}
	if e.pipeArgmaxTop1S2Gate, err = e.loadEnginePipe(isa.ArgmaxTop1ProbStage2GateSpec(), "ArgmaxTop1ProbS2Gate"); err != nil {
		return err
	}
	if e.pipeSamplePenalty, err = e.loadEnginePipe(isa.SamplePenaltySpec(), "SamplePenalty"); err != nil {
		return err
	}
	if e.pipeSampleTopKS1, err = e.loadEnginePipe(isa.SampleTopKStage1Spec(), "SampleTopKS1"); err != nil {
		return err
	}
	if e.pipeSampleVerifyS2, err = e.loadEnginePipe(isa.SampleVerifyStage2Spec(true), "SampleVerifyS2"); err != nil {
		return err
	}
	if e.pipeMTPSampleS2Gate, err = e.loadEnginePipe(isa.MTPSampleStage2GateSpec(true), "MTPSampleS2Gate"); err != nil {
		return err
	}
	if e.pipeQ8Coop, err = e.loadEnginePipe(isa.MatVecQ8_0_SoA_CoopFP16V3Spec(), "MatVecQ8_SoA_CoopFP16V3"); err != nil {
		return err
	}
	if e.pipeQ8CoopV4, err = e.loadEnginePipe(isa.MatVecQ8_0_SoA_CoopFP16V4Spec(), "MatVecQ8_SoA_CoopFP16V4"); err != nil {
		return err
	}
	if e.pipeQ6Coop, err = e.loadEnginePipe(isa.MatVecQ6_K_CoopFP16V2_16RSpec(), "MatVecQ6K_CoopFP16V2"); err != nil {
		return err
	}
	if e.pipeQ6Coop32, err = e.loadEnginePipe(isa.MatVecQ6_K_CoopFP16V2_32RSpec(), "MatVecQ6K_CoopFP16V2_32R"); err != nil {
		return err
	}
	if e.pipeQ6CoopWMMA, err = e.loadEnginePipe(isa.MatVecQ6_K_CoopWMMA64Spec(), "MatVecQ6K_CoopWMMA64"); err != nil {
		return err
	}
	if e.pipeQ6CoopWMMA16, err = e.loadEnginePipe(isa.MatVecQ6_K_CoopWMMA16Spec(), "MatVecQ6K_CoopWMMA16"); err != nil {
		return err
	}
	if e.pipeQ6T1_8R, err = e.loadEnginePipe(isa.BuildMatVecQ6KT1FastSpec(2), "MatVecQ6K_T1_8R"); err != nil {
		return err
	}
	if e.pipeQ6T1_16R, err = e.loadEnginePipe(isa.BuildMatVecQ6KT1FastSpec(4), "MatVecQ6K_T1_16R"); err != nil {
		return err
	}
	e.pipeQ6T1_32R, err = e.loadEnginePipe(isa.BuildMatVecQ6KT1FastSpec(8), "MatVecQ6K_T1_32R")
	return err
}

func (e *Engine) compileLayerOpPipelines() error {
	var err error
	if e.pipeHCNorm, err = e.loadEnginePipe(isa.HCWriteNormSpec(), "HCWriteNorm"); err != nil {
		return err
	}
	if e.pipeHCNormBatch, err = e.loadEnginePipe(isa.HCWriteNormBatchSpec(), "HCWriteNormBatch"); err != nil {
		return err
	}
	if e.pipeSiLUDiv4, err = e.loadEnginePipe(isa.SiLUDiv4Spec(), "SiLUDiv4"); err != nil {
		return err
	}
	if e.pipeHCMixUp, err = e.loadEnginePipe(isa.HCMixUpSpec(), "HCMixUp"); err != nil {
		return err
	}
	if e.pipeHCMixUpBatch, err = e.loadEnginePipe(isa.HCMixUpBatchSpec(), "HCMixUpBatch"); err != nil {
		return err
	}
	if e.pipeSwiGLU, err = e.loadEnginePipe(isa.SwiGLUSpec(), "SwiGLU"); err != nil {
		return err
	}
	if e.pipeVecAdd, err = e.loadEnginePipe(isa.VecAddScaledSpec(), "VecAddScaled"); err != nil {
		return err
	}
	if e.pipeGDNConv, err = e.loadEnginePipe(isa.GDNConvSpec(), "GDNConv"); err != nil {
		return err
	}
	if e.pipeGDNConvBatch, err = e.loadEnginePipe(isa.GDNConvBatchSpec(), "GDNConvBatch"); err != nil {
		return err
	}
	if e.pipeGDNConvCom, err = e.loadEnginePipe(isa.GDNConvCommitSpec(), "GDNConvCommit"); err != nil {
		return err
	}
	if e.pipeGDNL2, err = e.loadEnginePipe(isa.GDNL2NormSpec(), "GDNL2Norm"); err != nil {
		return err
	}
	if e.pipeGDNL2Batch, err = e.loadEnginePipe(isa.GDNL2NormBatchSpec(), "GDNL2NormBatch"); err != nil {
		return err
	}
	if e.pipeGDNRec, err = e.loadEnginePipe(isa.GDNRecurrenceSpec(), "GDNRecurrence"); err != nil {
		return err
	}
	if e.pipeGDNRecBatch, err = e.loadEnginePipe(isa.GDNRecurrenceBatchSpec(), "GDNRecurrenceBatch"); err != nil {
		return err
	}
	e.pipeGDNStateCom, err = e.loadEnginePipe(isa.GDNStateCommitSpec(), "GDNStateCommit")
	return err
}

func (e *Engine) compileQSAAuxPipelines() error {
	var err error
	if e.pipeQSANorm, err = e.loadEnginePipe(isa.QSANormRoPEKVSpec(), "QSANormRoPEKV"); err != nil {
		return err
	}
	if e.pipeQSANormBatch, err = e.loadEnginePipe(isa.QSANormRoPEKVBatchSpec(), "QSANormRoPEKVBatch"); err != nil {
		return err
	}
	if e.pipeQSAAttn, err = e.loadEnginePipe(isa.QSAAttentionSpec(), "QSAAttention"); err != nil {
		return err
	}
	if e.pipeQSAAttnBatch, err = e.loadEnginePipe(isa.QSAAttentionBatchV2Spec(), "QSAAttentionBatchV2"); err != nil {
		return err
	}
	if pS1, errS1 := e.hsaCtx.LoadSpec(isa.QSAAttentionGQASplitKVStage1Spec()); errS1 == nil {
		if pS2, errS2 := e.hsaCtx.LoadSpec(isa.QSAAttentionGQASplitKVReduceSpec()); errS2 == nil {
			e.pipeQSAAttnSplitS1, e.pipeQSAAttnSplitS2 = pS1, pS2
			e.registerPipeline(pS1, "QSAAttnGQASplitS1")
			e.registerPipeline(pS2, "QSAAttnGQASplitS2")
		} else {
			pS1.Destroy()
		}
	}
	if e.pipeZeroBuf, err = e.loadEnginePipe(isa.ZeroBufSpec(), "ZeroBuf"); err != nil {
		return err
	}
	if e.pipeCopyVec4, err = e.loadEnginePipe(isa.CopyVec4Spec(256), "CopyVec4"); err != nil {
		return err
	}
	if e.pipeMTPFuseR, err = e.loadEnginePipe(isa.MTPFuseRSpec(), "MTPFuseR"); err != nil {
		return err
	}
	if e.pipeMTPEmbNorm, err = e.loadEnginePipe(isa.MTPEmbLookupNormSpec(), "MTPEmbLookupNorm"); err != nil {
		return err
	}
	e.pipeMatVecQ4SoAT1, err = e.loadEnginePipe(isa.MatVecQ4_0_SoA_T1Spec(), "MatVecQ4_0_SoA_T1")
	return err
}

func (e *Engine) compilePipelines() error {
	if err := e.compileMatVecPipelines(); err != nil {
		return err
	}
	if err := e.compileMoEPipelines(); err != nil {
		return err
	}
	if err := e.compileSamplingAndCoopPipelines(); err != nil {
		return err
	}
	if err := e.compileLayerOpPipelines(); err != nil {
		return err
	}
	return e.compileQSAAuxPipelines()
}

type scratchAlloc struct {
	e *Engine
}

func (sa scratchAlloc) hostF32(n int) (*hsa.Buffer, []float32, error) {
	b, err := sa.e.hsaCtx.AllocHostFine(uint64(n * 4))
	if err != nil {
		return nil, nil, err
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, unsafe.Slice((*float32)(b.Ptr), n), nil
}

func (sa scratchAlloc) hostU32(n int) (*hsa.Buffer, []uint32, error) {
	b, err := sa.e.hsaCtx.AllocHostFine(uint64(n * 4))
	if err != nil {
		return nil, nil, err
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, unsafe.Slice((*uint32)(b.Ptr), n), nil
}

func (sa scratchAlloc) rebarU32(n int) (*hsa.Buffer, []uint32, error) {
	b, err := allocReBAR(sa.e.hsaCtx, uint64(n*4))
	if err != nil {
		return nil, nil, err
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, unsafe.Slice((*uint32)(b.Ptr), n), nil
}

func (sa scratchAlloc) rebarBytes(bytes uint64) (*hsa.Buffer, unsafe.Pointer, error) {
	b, err := allocReBAR(sa.e.hsaCtx, bytes)
	if err != nil {
		return nil, nil, err
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, b.Ptr, nil
}

func (sa scratchAlloc) devOnly(bytes uint64) (*hsa.Buffer, error) {
	b, err := sa.e.hsaCtx.AllocVRAM(bytes)
	if err != nil {
		if b, err = sa.e.hsaCtx.AllocVRAM(bytes); err != nil {
			return nil, err
		}
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, nil
}

func (sa scratchAlloc) hostCoherent(size uint64) (*hsa.Buffer, unsafe.Pointer, error) {
	b, err := sa.e.hsaCtx.AllocHostFine(size)
	if err != nil {
		if b, err = sa.e.hsaCtx.AllocHostFine(size); err != nil {
			return nil, nil, err
		}
	}
	sa.e.scratchAll = append(sa.e.scratchAll, b)
	return b, b.Ptr, nil
}

func (e *Engine) allocCoreScratch(sa scratchAlloc) error {
	const T = MaxBatchT
	var err error
	if e.scR, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scRHost, e.hR, err = sa.hostF32(T * e.Cfg.HCD); err != nil {
		return err
	}
	if e.scXN, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scLo, err = sa.devOnly(uint64(T * e.Cfg.HCLR * 4)); err != nil {
		return err
	}
	if e.scUp, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scX, err = sa.devOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scXHost, e.hX, err = sa.hostF32(T * e.Cfg.D); err != nil {
		return err
	}
	if e.scPrevOut, err = sa.devOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scPrevInj, err = sa.devOnly(uint64(T * e.Cfg.HC * 4)); err != nil {
		return err
	}
	if e.scCPUMiss, e.hCPUMiss, err = sa.hostF32(e.Cfg.BlockCount * T * e.Cfg.D); err != nil {
		return err
	}
	if e.scQKVIn, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scQKVOut, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scZ, err = sa.devOnly(uint64(T * e.Cfg.SSMInnerSize * 4)); err != nil {
		return err
	}
	if e.scAlpha, err = sa.devOnly(uint64(T * e.Cfg.SSMTimeRank * 4)); err != nil {
		return err
	}
	if e.scBeta, err = sa.devOnly(uint64(T * e.Cfg.SSMTimeRank * 4)); err != nil {
		return err
	}
	e.scGDNOut, err = sa.devOnly(uint64(T * e.Cfg.SSMInnerSize * 4))
	return err
}

func (e *Engine) allocAttentionScratch(sa scratchAlloc) error {
	const T = MaxBatchT
	var err error
	if e.scQFull, err = sa.devOnly(uint64(T * e.Cfg.NHead * e.Cfg.HeadDim * 2 * 4)); err != nil {
		return err
	}
	if e.scKCur, err = sa.devOnly(uint64(T * e.Cfg.NHeadKV * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	if e.scVCur, err = sa.devOnly(uint64(T * e.Cfg.NHeadKV * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	if e.scQSAOut, err = sa.devOnly(uint64(T * e.Cfg.NHead * e.Cfg.HeadDim * 4)); err != nil {
		return err
	}
	splitSlots := max(T*16, 2*32)
	if e.scQSASplitPart, err = sa.devOnly(uint64(splitSlots * e.Cfg.NHead * isa.QSAAttentionSplitPartStrideF32 * 4)); err != nil {
		return err
	}
	if e.scIdxQ, e.hIdxQ, err = sa.hostF32(T * e.Cfg.IdxHeads * e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scIdxKRaw, e.hIdxKRaw, err = sa.hostF32(12 * T * e.Cfg.IdxKeyDim); err != nil {
		return err
	}
	if e.scSel, e.hSel, err = sa.rebarU32(T * QSASelStride); err != nil {
		return err
	}
	var hSelIdent []uint32
	if e.scSelIdent, hSelIdent, err = sa.rebarU32(T * QSASelStride); err != nil {
		return err
	}
	for ti := range T {
		base := ti * QSASelStride
		for p := range QSASelStride {
			hSelIdent[base+p] = uint32(p)
		}
	}
	if e.scLiveBasePos, e.hLiveBasePos, err = sa.hostU32(16); err != nil {
		return err
	}
	if e.scWidths, e.hWidths, err = sa.hostU32(T); err != nil {
		return err
	}
	e.scPos3D, e.hPos3D, err = sa.rebarU32(T * 3)
	return err
}

func (e *Engine) allocOutputAndSampleScratch(sa scratchAlloc) error {
	const T = MaxBatchT
	var err error
	if e.scRouter, e.hRouter, err = sa.hostF32(T * e.Cfg.ExpertCount); err != nil {
		return err
	}
	if e.scExpGate, err = sa.devOnly(uint64(e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	if e.scExpUp, err = sa.devOnly(uint64(e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	if e.scExpHid, err = sa.devOnly(uint64(T * 10 * e.Cfg.ExpertFFNDim * 4)); err != nil {
		return err
	}
	if e.scShGate, err = sa.devOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scShUp, err = sa.devOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scShHid, err = sa.devOnly(uint64(T * e.Cfg.SharedFFNDim * 4)); err != nil {
		return err
	}
	if e.scPLEEmb, e.hPLEEmb, err = sa.hostF32(T * e.Cfg.D); err != nil {
		return err
	}
	if e.scPLEKey, err = sa.devOnly(uint64(T * e.Cfg.HCD * 4)); err != nil {
		return err
	}
	if e.scPLEVal, err = sa.devOnly(uint64(T * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scShGateDot, e.hShGateDot, err = sa.hostF32(T); err != nil {
		return err
	}
	if e.scExpDownTmp, err = sa.devOnly(uint64(T * 10 * e.Cfg.D * 4)); err != nil {
		return err
	}
	if e.scLogits, e.hLogits, err = sa.hostF32(T * e.Cfg.VocabSize); err != nil {
		return err
	}
	if e.scLogitsDev, err = sa.devOnly(uint64(T * e.Cfg.VocabSize * 4)); err != nil {
		return err
	}
	if e.scArgmaxPart, err = sa.devOnly(uint64(T * 64 * 16)); err != nil {
		return err
	}
	var topPtr unsafe.Pointer
	if e.scTop1Out, topPtr, err = sa.hostCoherent(uint64(T * 16)); err != nil {
		return err
	}
	e.hTop1Out = unsafe.Slice((*uint32)(topPtr), T*4)
	if e.scTopKPart, err = sa.devOnly(uint64(T * isa.GPUSamplePartStride * 8)); err != nil {
		return err
	}
	var pSP, pPE, pSO unsafe.Pointer
	if e.scSampleParam, pSP, err = sa.hostCoherent(256); err != nil {
		return err
	}
	e.hSampleParam = (*isa.GPUSampleParam)(pSP)
	if e.scPenaltyEntries, pPE, err = sa.hostCoherent(uint64(isa.GPUSampleMaxPenalties * 8)); err != nil {
		return err
	}
	e.hPenaltyEntries = unsafe.Slice((*uint32)(pPE), isa.GPUSampleMaxPenalties*2)
	if e.scSampleOut, pSO, err = sa.hostCoherent(128); err != nil {
		return err
	}
	e.hSampleOut = (*isa.GPUSampleOut)(pSO)
	e.scESPFlag, e.hESPFlag, err = sa.hostU32(4)
	return err
}

func (e *Engine) allocMoEPlanAndGDNScratch(sa scratchAlloc) error {
	const T = MaxBatchT
	var p unsafe.Pointer
	var err error
	if e.scHitPlan, p, err = sa.rebarBytes(uint64(T * 10 * int(unsafe.Sizeof(isa.BatchHitPlanEntry{})))); err != nil {
		return err
	}
	e.hHitPlan = unsafe.Slice((*isa.BatchHitPlanEntry)(p), T*10)
	if e.scHitRange, p, err = sa.rebarBytes(uint64(T * int(unsafe.Sizeof(isa.BatchTokenRange{})))); err != nil {
		return err
	}
	e.hHitRange = unsafe.Slice((*isa.BatchTokenRange)(p), T)
	if e.scUniqPlan, p, err = sa.rebarBytes(uint64(T * 10 * int(unsafe.Sizeof(isa.UniqueExpertPlanEntry{})))); err != nil {
		return err
	}
	e.hUniqPlan = unsafe.Slice((*isa.UniqueExpertPlanEntry)(p), T*10)
	if e.scHitReduce, p, err = sa.rebarBytes(uint64(T * 10 * int(unsafe.Sizeof(isa.HitReduceEntry{})))); err != nil {
		return err
	}
	e.hHitReduce = unsafe.Slice((*isa.HitReduceEntry)(p), T*10)
	gdnStateSz := uint64(e.Cfg.SSMTimeRank * e.Cfg.SSMStateSize * e.Cfg.SSMStateSize * 4)
	if e.scGDNWork, err = sa.devOnly(gdnStateSz); err != nil {
		return err
	}
	gdnLogSz := uint64(T * e.Cfg.SSMTimeRank * 257 * 4)
	gdnQKVSz := uint64(T * e.Cfg.HCD * 4)
	for g := range 36 {
		if e.scGDNLog[g], err = sa.devOnly(gdnLogSz); err != nil {
			return err
		}
		if e.scGDNQKV[g], err = sa.devOnly(gdnQKVSz); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) allocScratch() error {
	sa := scratchAlloc{e: e}
	if err := e.allocCoreScratch(sa); err != nil {
		return err
	}
	if err := e.allocAttentionScratch(sa); err != nil {
		return err
	}
	if err := e.allocOutputAndSampleScratch(sa); err != nil {
		return err
	}
	return e.allocMoEPlanAndGDNScratch(sa)
}
