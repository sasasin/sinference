package isa

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

type structFieldInfo struct {
	name string
	size uint32
	kind uint8 // 1=U64/S64, 2=U32, 3=F32, 4=S32, 0=other
}

// flattenStructFields maps every byte offset of a Go PushConst struct to its leaf scalar field.
func flattenStructFields(t reflect.Type, baseOff uintptr, out map[uint32]structFieldInfo) {
	switch t.Kind() {
	case reflect.Struct:
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			flattenStructFields(f.Type, baseOff+f.Offset, out)
		}
	case reflect.Array:
		elem := t.Elem()
		es := elem.Size()
		for i := 0; i < t.Len(); i++ {
			flattenStructFields(elem, baseOff+uintptr(i)*es, out)
		}
	case reflect.Uint64, reflect.Int64:
		out[uint32(baseOff)] = structFieldInfo{name: t.String(), size: 8, kind: 1}
	case reflect.Uint32:
		out[uint32(baseOff)] = structFieldInfo{name: t.String(), size: 4, kind: 2}
	case reflect.Float32:
		out[uint32(baseOff)] = structFieldInfo{name: t.String(), size: 4, kind: 3}
	case reflect.Int32:
		out[uint32(baseOff)] = structFieldInfo{name: t.String(), size: 4, kind: 4}
	default:
		out[uint32(baseOff)] = structFieldInfo{name: t.String(), size: uint32(t.Size()), kind: 0}
	}
}

func checkKernelStructLayout(t *testing.T, spec rdna4.KernelSpec, pushConst any) {
	t.Helper()
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		t.Errorf("kernel %q failed ValidateKernelSpec: %v", spec.Name, err)
		return
	}
	if pushConst == nil {
		if len(spec.KernargFields) != 0 {
			t.Errorf("kernel %q loads %d kernarg fields but no PushConst struct supplied", spec.Name, len(spec.KernargFields))
		}
		return
	}
	rt := reflect.TypeOf(pushConst)
	if rt.Kind() == reflect.Pointer {
		rt = rt.Elem()
	}
	structSize := uint32(rt.Size())
	if structSize > spec.KernargSize {
		t.Errorf("kernel %q: PushConst %s size=%d > spec.KernargSize=%d", spec.Name, rt.Name(), structSize, spec.KernargSize)
	}
	if len(spec.KernargFields) == 0 {
		t.Errorf("kernel %q: PushConst %s supplied (%d B) but spec.KernargFields is empty", spec.Name, rt.Name(), structSize)
	}
	if spec.DirectUserSGPR > 0 {
		limit := spec.DirectUserSGPR * 4
		if structSize > limit {
			t.Errorf("kernel %q: PushConst %s size=%d > DirectUserSGPR*4=%d", spec.Name, rt.Name(), structSize, limit)
		}
		if spec.KernargSize > limit {
			t.Errorf("kernel %q: spec.KernargSize=%d > DirectUserSGPR*4=%d", spec.Name, spec.KernargSize, limit)
		}
	}
	fields := make(map[uint32]structFieldInfo)
	flattenStructFields(rt, 0, fields)

	for _, kf := range spec.KernargFields {
		if kf.Offset+kf.Size > structSize {
			t.Errorf("kernel %q: IR loads kernarg [%d..%d) beyond PushConst %s size=%d",
				spec.Name, kf.Offset, kf.Offset+kf.Size, rt.Name(), structSize)
			continue
		}
		sf, ok := fields[kf.Offset]
		if !ok {
			t.Errorf("kernel %q: IR loads kernarg offset %d (size=%d, kind=%d) which does not align to any field in %s",
				spec.Name, kf.Offset, kf.Size, kf.Kind, rt.Name())
			continue
		}
		if sf.size != kf.Size {
			t.Errorf("kernel %q: offset %d size mismatch: IR loads %d bytes, %s field has %d bytes (%s)",
				spec.Name, kf.Offset, kf.Size, rt.Name(), sf.size, sf.name)
			continue
		}
		// Kind compatibility:
		// - U64 (1) must match uint64/int64 (1)
		// - F32 (3) must match float32 (3) or uint32 bit-pattern (2)
		// - U32 (2) / S32 (4) must match uint32 (2) or int32 (4)
		compatible := false
		switch kf.Kind {
		case 0:
			compatible = true
		case 1:
			compatible = sf.kind == 1
		case 3:
			compatible = sf.kind == 3 || sf.kind == 2
		case 2, 4:
			compatible = sf.kind == 2 || sf.kind == 4
		}
		if !compatible {
			t.Errorf("kernel %q: offset %d type mismatch: IR kind=%d, %s field has %s (kind=%d)",
				spec.Name, kf.Offset, kf.Kind, rt.Name(), sf.name, sf.kind)
		}
	}
}

// Inline push-const structs used by engine/prefill helper kernels that share compact ABI layouts.
type gdnL2NormPC struct {
	QKVOutAddr uint64
	C          uint32
	Pad        uint32
}

type gdnL2NormBatchPC struct {
	QKVOutAddr uint64
	C          uint32
	BatchT     uint32
}

type gdnStateCommitPC struct {
	StateAddr uint64
	LogAddr   uint64
	AcceptedK uint32
	Pad       uint32
}

type reduceExpertDownPC struct {
	PrevOutAddr   uint64
	DownTmpAddr   uint64
	HitMapAddr    uint64
	HitCountAddr  uint64
	RouterWAddr   uint64
	ScaleAddr     uint64
	D             uint32
	BatchT        uint32
	TopK          uint32
	Flags         uint32
}

func TestPushConstLayoutAllKernels(t *testing.T) {
	gemmRawSpec, err := BuildGemmS8RowSpec("gemm_s8_raw_test", GemmS8ISAOpts{VGPRCount: 120, SchedMode: SchedSplit120})
	if err != nil {
		t.Fatalf("BuildGemmS8RowSpec: %v", err)
	}

	type entry struct {
		spec rdna4.KernelSpec
		pc   any
	}

	var entries []entry
	add := func(spec rdna4.KernelSpec, pc any) {
		entries = append(entries, entry{spec: spec, pc: pc})
	}

	// 1. Hand-assembled raw ISA GEMM
	add(gemmRawSpec, GemmS8Kernarg{})

	// 2. Prefill GEMM & Quantization (kernels_prefill_gemm.go)
	add(ConvertF32ToFP16Spec(), QuantPushConst{})
	add(QuantizePerRowFP16ToS8Spec(), QuantPushConst{})
	add(QuantizePerBlock256S8Spec(), QuantPushConst{})
	add(QuantizePerBlock256FP16ToS8Spec(), QuantPushConst{})
	add(DequantBF16ToFP16Spec(), QuantPushConst{})
	add(DequantBF16ToInt8Spec(), QuantPushConst{})
	add(DequantBF16ToInt8Block256Spec(), QuantPushConst{})
	add(DequantQ8_0SoAToFP16Spec(), QuantPushConst{})
	add(DequantQ8_0SoAToInt8Spec(false), QuantPushConst{})
	add(DequantQ8_0SoAToInt8Spec(true), QuantPushConst{})
	add(DequantQ6_KToFP16Spec(), QuantPushConst{})
	add(DequantQ6_KToInt8Spec(false), QuantPushConst{})
	add(DequantQ6_KToInt8Spec(true), QuantPushConst{})
	add(GemmS8Coop128x128Spec(false), PrefillGemmPushConst{})
	add(GemmS8Coop128x128Spec(true), PrefillGemmPushConst{})
	add(GemmFP16Coop128x128Spec(false), PrefillGemmPushConst{})
	add(GemmFP16Coop128x128Spec(true), PrefillGemmPushConst{})
	add(GemmFP16F16XF32OutSpec(), PrefillGemmF16XPushConst{})

	// 3. Prefill HC Fused & Ops (kernels_prefill_hc_fused.go, kernels_prefill_ops.go)
	add(FusedHCDownInjectSingleReadSpec(), PrefillGemmF16XPushConst{})
	add(FusedHCDownInjectSmallTSpec(), PrefillGemmF16XPushConst{})
	add(FusedHCUpMixQuant256Spec(), FusedHCUpMixQuant256PushConst{})
	add(FusedHCUpMixQuant256F16XSpec(), FusedHCUpMixQuant256PushConst{})
	add(PLEDecodeIQ4NLSpec(), PLEDecodePushConst{})
	add(PLEDecodeQ8_0Spec(), PLEDecodePushConst{})
	add(PLEDecodeBF16Spec(), PLEDecodePushConst{})
	add(CompressQ16Spec(), Q16PushConst{})
	add(PrefillMTPEmbNormF16Spec(), PrefillMTPEmbNormPushConst{})
	add(PrefillHCWriteNormQ16Spec(), PrefillHCWriteNormPushConst{})
	add(PrefillGDNConvHistUpdateSpec(), PrefillGDNConvPushConst{})
	add(PrefillBroadcastEmbSpec(), PrefillBroadcastEmbPushConst{})
	add(PrefillBroadcastEmbIQ4XSSpec(), PrefillBroadcastEmbIQ4XSPushConst{})
	add(PrefillDotRowF16XSigmoidSpec(), MoEBucketOpPushConst{})
	add(PrefillSwiGLUF16Spec(), ElemPushConst{})

	// 4. Prefill GDN Chunk (kernels_prefill_gdn_chunk.go, kernels_prefill_gdn_stage23.go)
	add(GDNChunkPrepSpec(), GDNChunkPushConst{})
	add(GDNChunkPrepF16Spec(), GDNChunkPushConst{})
	add(GDNChunkStateSpec(), GDNChunkPushConst{})
	add(GDNChunkStateF16Spec(), GDNChunkPushConst{})
	add(GDNChunkOutNormSpec(), GDNChunkPushConst{})
	add(GDNChunkOutNormF16Spec(), GDNChunkPushConst{})
	add(GDNChunkOutNormS8Spec(), GDNChunkPushConst{})
	add(PrefillGDNConvL2Spec(), PrefillGDNConvPushConst{})
	add(PrefillGDNConvL2F16Spec(), PrefillGDNConvPushConst{})

	// 5. Prefill MoE S8 V2 + Tail + PLE (kernels_prefill_fused_moe_s8_v2*.go)
	for _, qt := range []gguf.TensorType{gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeQ2_0} {
		for _, qb := range []int{0, 256} {
			add(GroupedFusedMoEGateUpS8V2Spec(qt, qb), GroupedFusedMoEV2PushConst{})
			add(GroupedFusedMoEGateUpS8V2M256Spec(qt, qb), GroupedFusedMoEV2PushConst{})
			add(GroupedFusedMoEGateUpS8V2TailSpec(qt, qb), GroupedFusedMoEV2PushConst{})
		}
	}
	for _, qt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0, gguf.TypeQ8_0} {
		add(GroupedFusedMoEDownS8V2Spec(qt), GroupedFusedMoEV2PushConst{})
		add(GroupedFusedMoEDownS8V2TailSpec(qt), GroupedFusedMoEV2PushConst{})
	}
	add(MoEWaveReduceF16Q16Spec(), MoEWaveReduceQ16PushConst{})
	add(MoEWaveReduceHCWriteNormSpec(), MoEWaveReduceHCWriteNormPushConst{})
	add(PrefillRouterTop10Spec(), PrefillRouterTop10PushConst{})
	add(PrefillPLEPrepSpec(), PLEBatchPushConst{})
	add(PrefillPLEConvAddSpec(), PLEBatchPushConst{})

	// 6. Prefill QSA V2 / V4 / V5 (kernels_prefill_qsa_v*.go)
	add(QSAIdxPoolKSpec(), QSAIdxPoolPushConst{})
	add(QSAIdxNormQSpec(), QSAIdxPoolPushConst{})
	add(PrefillQSANormRoPEKVSpec(), QSANormRoPEKVBatchPushConst{})
	add(QSAQuantPoolKS8Spec(), QSAIdxPoolPushConst{})
	add(QSAPrefillAttnV5Spec(), QSAAttentionBatchPushConst{})
	add(QSAPrefillAttnV5RotSpec(), QSAAttentionBatchPushConst{})
	add(QSABlockScorerCoopV2Spec(), QSAScorerPushConst{})
	add(QSABlockScorerS8CoopV3Spec(), QSAScorerPushConst{})
	add(QSATopKSelectV2Spec(), QSAScorerPushConst{})
	add(QSABlockScorerS8CoopV4Spec(), QSAScorerPushConst{})
	add(QSATopKSelectV3Spec(), QSAScorerPushConst{})
	add(QSAIdxPoolCoarseQSpec(), QSAIdxPoolCoarseQPushConst{})
	add(QSACoarseScorerS8Spec(), QSACoarseScorerPushConst{})
	add(QSACoarseTopCSpec(), QSACoarseTopCPushConst{})
	add(QSABlockScorerS8IndirectV4Spec(), QSAScorerPushConst{})

	// 7. Ops & Basic Decode (kernels_ops.go)
	add(NoopComputeSpec(64), nil)
	add(FillU32Spec(256), FillU32PushConst{})
	add(CopyVec4Spec(256), CopyVec4PushConst{})
	add(DGCPatchCommitKSpec(), DGCPatchCommitKPushConst{})
	add(HCWriteNormSpec(), HCWriteNormPushConst{})
	add(SiLUDiv4Spec(), ElemPushConst{})
	add(HCMixUpSpec(), ElemPushConst{})
	add(SwiGLUSpec(), ElemPushConst{})
	add(VecAddScaledSpec(), ElemPushConst{})
	add(ZeroBufSpec(), ElemPushConst{})
	add(MTPFuseRSpec(), ElemPushConst{})
	add(GDNConvSpec(), GDNConvPushConst{})
	add(GDNL2NormSpec(), gdnL2NormPC{})
	add(GDNRecurrenceSpec(), GDNRecurrencePushConst{})
	add(MTPRouterTop10Spec(), MTPRouterTop10PushConst{})
	add(ArgmaxTop1ProbSpec(), ArgmaxTop1ProbPushConst{})
	add(ArgmaxTop1ProbStage1Spec(), ArgmaxTop1ProbPushConst{})
	add(ArgmaxTop1ProbStage2Spec(), ArgmaxTop1ProbPushConst{})
	add(ArgmaxTop1ProbStage2GateSpec(), ArgmaxTop1GatePushConst{})

	// 8. Batch Decode & Fused Decode (kernels_batch_decode.go, kernels_decode_fused.go)
	add(HCWriteNormBatchSpec(), HCWriteNormBatchPushConst{})
	add(HCMixUpBatchSpec(), ElemPushConst{})
	add(GDNConvBatchSpec(), GDNConvBatchPushConst{})
	add(GDNConvCommitSpec(), GDNConvBatchPushConst{})
	add(GDNConvL2BatchSpec(), GDNConvBatchPushConst{})
	add(GDNL2NormBatchSpec(), gdnL2NormBatchPC{})
	add(GDNRecurrenceBatchSpec(), GDNRecurrenceBatchPushConst{})
	add(GDNConvRecurrenceBatchSpec(), GDNConvRecurrenceBatchPushConst{})
	add(GDNStateCommitSpec(), gdnStateCommitPC{})
	add(ReduceExpertDownSpec(), reduceExpertDownPC{})
	add(PLEApplyBatchSpec(), PLEBatchPushConst{})
	add(PLECommitSpec(), PLEBatchPushConst{})
	add(MTPEmbLookupNormSpec(), MTPEmbLookupNormPushConst{})

	for _, bt := range []int{1, 2, 4, 8} {
		add(DecodeHCDownSiLUSpec(bt), DecodeHCDownSiLUPushConst{})
		add(DecodeHCUpMixSpec(bt, false), DecodeHCUpMixPushConst{})
		add(DecodeHCUpMixSpec(bt, true), DecodeHCUpMixPushConst{})
		add(DecodeRouterShDotSpec(bt), DecodeRouterShDotPushConst{})
		add(DecodeSharedGateUpSwiGLUSpec(bt), DecodeSharedGateUpPushConst{})
		add(GPURouterPlanSpec(bt), GPURouterPushConst{})
		add(MegaQSAHCSpec(bt, false), MegaLayerPushConst{})
		add(MegaQSAHCSpec(bt, true), MegaLayerPushConst{})
	}
	add(DecodeHCUpMixWMMADynSpec(false), DecodeHCUpMixDynPushConst{})
	add(DecodeHCUpMixWMMADynSpec(true), DecodeHCUpMixDynPushConst{})
	add(DecodeRouterShDotDynSpec(), DecodeRouterShDotDynPushConst{})
	add(DecodeHCDownSiLUInjDynSpec(), DecodeHCWriteNormDownDynPushConst{})
	add(DecodeHCWriteNormDownInjDynSpec(), DecodeHCWriteNormDownDynPushConst{})
	add(DecodeSharedGateUpSwiGLUDynSpec(), DecodeSharedGateUpDynPushConst{})
	add(WaitCPUMissSpec(), WaitCPUMissPushConst{})

	// 9. MatVec & Coop MMVQ & Decode MoE V2
	for _, qt := range []gguf.TensorType{
		gguf.TypeF32, gguf.TypeBF16,
		gguf.TypeQ2_0, gguf.TypeQ5_0, gguf.TypeQ8_0, gguf.TypeQ6_K,
		gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeIQ4_NL,
	} {
		add(MatVecSpec(qt), MatVecPushConst{})
	}
	for _, bt := range []int{1, 2, 4, 8} {
		add(MatVecF32_BatchSpec(bt), MatVecPushConst{})
		add(MatVecBF16_BatchSpec(bt), MatVecPushConst{})
		add(MatVecBF16_SmallRowsBatchSpec(bt), MatVecPushConst{})
		add(MatVecQ8_0_SoA_BatchV2Spec(bt), MatVecPushConst{})
		add(MatVecQ8_0_SoA_SmallRowsBatchSpec(bt), MatVecPushConst{})
		add(MatVecQ6_K_BatchSpec(bt), MatVecPushConst{})
	}
	add(MatVecQ4_0_SoA_T1Spec(), MatVecPushConst{})
	add(BuildMatVecQ6KT1FastSpec(2), MatVecPushConst{})
	add(BuildMatVecQ6KT1FastSpec(4), MatVecPushConst{})
	add(BuildMatVecQ6KT1FastSpec(8), MatVecPushConst{})
	add(MatVecQ6_K_CoopFP16V2_16RSpec(), MatVecCoopPushConst{})
	add(MatVecQ6_K_CoopFP16V2Spec(), MatVecCoopPushConst{})
	add(MatVecQ6_K_CoopFP16V2_32RSpec(), MatVecCoopPushConst{})
	add(MatVecQ6_K_CoopWMMA64Spec(), MatVecCoopPushConst{})
	add(MatVecQ6_K_CoopWMMA16Spec(), MatVecCoopPushConst{})
	add(MatVecQ8_0_SoA_CoopFP16V3Spec(), MatVecCoopPushConst{})
	add(MatVecQ8_0_SoA_CoopFP16V4Spec(), MatVecCoopPushConst{})
	add(BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4), BatchMultiExpertPushConst{})
	add(BuildMoEUniqDownV2IQ4NLFastRawSpec(8), BatchMultiExpertPushConst{})
	add(BuildMoEUniqDownV2Q20FastRawSpec(4, true), BatchMultiExpertPushConst{})

	for _, qt := range []gguf.TensorType{
		gguf.TypeQ2_0, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeIQ4_NL, gguf.TypeQ8_0,
	} {
		add(BatchUniqueExpertGateUpSwiGLUV2Spec(qt), BatchMultiExpertPushConst{})
		add(BatchMultiExpertGateUpSwiGLUV2Spec(qt), BatchMultiExpertPushConst{})
	}
	for _, qt := range []gguf.TensorType{
		gguf.TypeQ2_0, gguf.TypeIQ4_NL, gguf.TypeQ5_0, gguf.TypeQ8_0,
	} {
		add(BatchUniqueExpertDownV2Spec(qt), BatchMultiExpertPushConst{})
		add(BatchMultiExpertDownAccumV2Spec(qt), BatchMultiExpertPushConst{})
	}

	// 10. Decode QSA Attention & Indexer & KV Stream & SealKV
	add(QSANormRoPEKVSpec(), QSANormRoPEKVPushConst{})
	add(QSANormRoPEKVBatchSpec(), QSANormRoPEKVBatchPushConst{})
	add(QSAAttentionSpec(), QSAAttentionPushConst{})
	add(QSAAttentionBatchV2Spec(), QSAAttentionBatchPushConst{})
	add(QSAAttentionGQASplitKVStage1Spec(), QSAAttentionBatchPushConst{})
	add(QSAAttentionGQASplitKVReduceSpec(), QSAAttentionSplitReducePushConst{})
	add(QSADecodeIdxNormQSpec(), QSADecodeIdxNormQPushConst{})
	add(QSADecodePoolTailS8Spec(), QSADecodePoolTailPushConst{})
	add(QSADecodeScorerS8Spec(), QSADecodeScorerS8PushConst{})
	add(QSADecodeScorerSDotSpec(), QSADecodeScorerS8PushConst{})
	add(QSADecodeTopKHistSpec(), QSADecodeTopKPushConst{})
	add(QSADecodeTopKFilterSpec(), QSADecodeTopKPushConst{})
	add(QSADecodeTopKFinishSpec(), QSADecodeTopKPushConst{})

	add(KVPageScatterSpec(), KVPageTransferPushConst{})
	add(KVPageGatherSpec(), KVPageTransferPushConst{})
	add(KVCompactEvictedPagesSpec(), KVCompactEvictedPushConst{})
	add(QSANormRoPEKVQuantSpec(), QSANormRoPEKVBatchPushConst{})
	add(QSAAttentionQuantSpec(), QSAAttentionBatchPushConst{})

	add(QSANormRoPEKVSealPrepSpec(), SealKVPrepPushConst{})
	add(SealKVBlockMeanSpec(), SealKVBlockMeanPushConst{})
	for _, bits := range []int{2, 4} {
		add(SealKVViterbiEncodeV2Spec(bits), SealKVViterbiPushConst{})
		add(SealKVViterbiEncodeV3FastSpec(bits), SealKVViterbiPushConst{})
	}
	for _, kb := range []int{2, 4} {
		for _, vb := range []int{2, 4} {
			add(QSAAttentionSealKVSpec(kb, vb), SealKVAttnPushConst{})
			add(QSAPrefillAttnSealKV_V5Spec(kb, vb), SealKVAttnV5PushConst{})
			add(SealStageToFP16RotSpec(kb, vb), SealStageToFP16RotPushConst{})
			add(SealStageToINT8RotSpec(kb, vb), SealStageToFP16RotPushConst{})
			add(QSAAttentionSealKVGQASplitKVStage1Spec(kb, vb), SealKVSplitS1PushConst{})
		}
	}
	add(QSAPrefillAttnF16RotSpec(), SealAttnF16RotPushConst{})
	add(QSAAttentionSealKVSplitKVReduceSpec(), QSAAttentionSplitReducePushConst{})

	// 11. GPU Sampling & Vision
	add(SamplePenaltySpec(), GPUSamplePushConst{})
	add(SampleTopKStage1Spec(), GPUSamplePushConst{})
	add(SampleVerifyStage2Spec(false), GPUSamplePushConst{})
	add(SampleVerifyStage2Spec(true), GPUSamplePushConst{})
	add(MTPSampleStage2GateSpec(false), MTPSampleGatePushConst{})
	add(MTPSampleStage2GateSpec(true), MTPSampleGatePushConst{})

	add(ViTLayerNormSpec(), ViTLayerNormPushConst{})
	add(ViTBF16GemmSpec(), ViTBF16GemmPushConst{})
	add(ViT2DRoPESpec(), ViT2DRoPEPushConst{})
	add(ViTAttentionSpec(), ViTAttentionPushConst{})
	add(ViTSpatialMergeSpec(), ViTSpatialMergePushConst{})

	for _, e := range entries {
		t.Run(fmt.Sprintf("%s", e.spec.Name), func(t *testing.T) {
			checkKernelStructLayout(t, e.spec, e.pc)
		})
	}
	t.Logf("Verified PushConst layout & hardware limits across %d kernel specs", len(entries))
}

func TestLayoutVerifyCoversAllProdSpecs(t *testing.T) {
	root := filepath.Join("..", "..")
	fset := token.NewFileSet()

	used := make(map[string]bool)
	for _, dir := range []string{"internal/engine", "internal/prefill", "internal/vision", "cmd"} {
		base := filepath.Join(root, dir)
		err := filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			f, err := parser.ParseFile(fset, path, nil, 0)
			if err != nil {
				return err
			}
			ast.Inspect(f, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				sel, ok := call.Fun.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				pkg, ok := sel.X.(*ast.Ident)
				if ok && pkg.Name == "isa" && strings.HasSuffix(sel.Sel.Name, "Spec") {
					used[sel.Sel.Name] = true
				}
				return true
			})
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", base, err)
		}
	}

	selfFile, err := parser.ParseFile(fset, "layout_verify_test.go", nil, 0)
	if err != nil {
		t.Fatalf("parse layout_verify_test.go: %v", err)
	}
	tested := make(map[string]bool)
	for _, decl := range selfFile.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "TestPushConstLayoutAllKernels" {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if id, ok := call.Fun.(*ast.Ident); ok && strings.HasSuffix(id.Name, "Spec") {
				tested[id.Name] = true
			}
			return true
		})
	}

	var missing []string
	for name := range used {
		if !tested[name] {
			missing = append(missing, name)
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		t.Fatalf("production *Spec functions missing from TestPushConstLayoutAllKernels (%d): %s",
			len(missing), strings.Join(missing, ", "))
	}
	t.Logf("All %d production isa.*Spec constructors are covered by TestPushConstLayoutAllKernels", len(used))
}
