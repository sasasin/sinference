package main

// Production structural quality target limits (enforced by quality_test.go).
const (
	MaxNestDepth = 4
	MaxCognit    = 25
	MaxCyclo     = 25
	MaxFuncLines = 120
	MaxParams    = 6
	MaxFileLines = 1000
)

type funcBaseline struct {
	Lines  int
	Cyclo  int
	Cognit int
	Depth  int
	Params int
}

// fileLineBaselines records existing production files exceeding MaxFileLines.
// Entries may not grow and must be removed once the file is brought within MaxFileLines.
var fileLineBaselines = map[string]int{
	"internal/isa/kernels_mega_router_moe.go":         1647,
	"internal/isa/kernels_prefill_fused_moe_s8_v2.go": 1507,
	"internal/isa/kernels_prefill_gemm.go":            1034,
	"internal/isa/kernels_prefill_qsa_v2.go":          1330,
	"internal/isa/kernels_prefill_qsa_v5.go":          1093,
	"internal/isa/matvec_q6k_raw.go":                  1178,
	"internal/isa/prefill_fused_moe_down_raw.go":      1165,
	"internal/isa/prefill_fused_moe_gateup_raw.go":    1838,
	"internal/isa/prefill_gdn_prep_raw.go":            1393,
	"internal/isa/prefill_hc_fused_raw.go":            1114,
	"internal/isa/prefill_qsa_topk_raw.go":            1612,
	"internal/isa/prefill_qsa_v5_raw.go":              1672,
	"internal/isa/sealkv_helpers_raw.go":              1087,
}

// funcQualityBaselines records existing production functions exceeding any target limit.
// Key format: "<slash-relative-path>::<FuncName>" or "<slash-relative-path>::(<Recv>).<Method>".
var funcQualityBaselines = map[string]funcBaseline{
	"internal/isa/gemm_s8_256_raw.go::buildGemmS8ProdSpecTH":                                       {Lines: 926, Cyclo: 48, Cognit: 115, Depth: 5, Params: 3},
	"internal/isa/kernels_mega_router_moe.go::GPURouterPlanIRSpec":                                 {Lines: 685, Cyclo: 23, Cognit: 39, Depth: 4, Params: 1},
	"internal/isa/kernels_mega_router_moe.go::emitMegaBF16MatVec":                                  {Lines: 61, Cyclo: 7, Cognit: 24, Depth: 5, Params: 14},
	"internal/isa/kernels_mega_router_moe.go::emitMegaHCUpMixLDS":                                  {Lines: 82, Cyclo: 9, Cognit: 28, Depth: 5, Params: 15},
	"internal/isa/kernels_mega_router_moe.go::emitMegaHCWriteNorm":                                 {Lines: 72, Cyclo: 1, Cognit: 0, Depth: 0, Params: 16},
	"internal/isa/kernels_mega_router_moe.go::emitMegaQ8SmallRows":                                 {Lines: 98, Cyclo: 15, Cognit: 42, Depth: 5, Params: 13},
	"internal/isa/kernels_mega_router_moe.go::emitMegaRouterAndSharedTiled":                        {Lines: 243, Cyclo: 24, Cognit: 98, Depth: 6, Params: 16},
	"internal/isa/kernels_prefill_fused_moe_s8_v2.go::GroupedFusedMoEDownS8V2Spec":                 {Lines: 465, Cyclo: 47, Cognit: 147, Depth: 6, Params: 1},
	"internal/isa/kernels_prefill_fused_moe_s8_v2.go::groupedFusedMoEGateUpS8V2Spec":               {Lines: 605, Cyclo: 71, Cognit: 230, Depth: 7, Params: 3},
	"internal/isa/kernels_prefill_fused_moe_s8_v2_tail.go::GroupedFusedMoEGateUpS8V2TailSpec":      {Lines: 490, Cyclo: 55, Cognit: 176, Depth: 8, Params: 2},
	"internal/isa/kernels_prefill_fused_moe_s8_v2_tail.go::groupedFusedMoEDownS8V2TailM64N256Spec": {Lines: 368, Cyclo: 39, Cognit: 130, Depth: 7, Params: 1},
	"internal/isa/kernels_prefill_gdn_chunk.go::gdnChunkPrepSpec":                                  {Lines: 404, Cyclo: 24, Cognit: 49, Depth: 3, Params: 2},
	"internal/isa/kernels_prefill_gdn_stage23.go::gdnChunkOutNormSpec":                             {Lines: 368, Cyclo: 38, Cognit: 85, Depth: 4, Params: 2},
	"internal/isa/kernels_prefill_gdn_stage23.go::gdnChunkStateSpec":                               {Lines: 325, Cyclo: 37, Cognit: 111, Depth: 6, Params: 2},
	"internal/isa/kernels_prefill_gemm.go::GemmFP16Coop128x128Spec":                                {Lines: 144, Cyclo: 12, Cognit: 28, Depth: 4, Params: 1},
	"internal/isa/kernels_prefill_gemm.go::dequantQ6_KToInt8IRSpec":                                {Lines: 152, Cyclo: 8, Cognit: 24, Depth: 5, Params: 1},
	"internal/isa/kernels_prefill_gemm.go::gemmFP16F16XF32OutIRSpec":                               {Lines: 148, Cyclo: 12, Cognit: 27, Depth: 4, Params: 0},
	"internal/isa/kernels_prefill_hc_fused.go::FusedHCDownInjectSmallTSpec":                        {Lines: 152, Cyclo: 7, Cognit: 13, Depth: 4, Params: 0},
	"internal/isa/kernels_prefill_hc_fused.go::fusedHCDownInjectSingleReadIRSpec":                  {Lines: 189, Cyclo: 13, Cognit: 21, Depth: 3, Params: 0},
	"internal/isa/kernels_prefill_hc_fused.go::fusedHCUpMixQuant256Spec":                           {Lines: 259, Cyclo: 28, Cognit: 61, Depth: 4, Params: 2},
	"internal/isa/kernels_prefill_ops.go::prefillHCWriteNormQ16IRSpec":                             {Lines: 252, Cyclo: 25, Cognit: 98, Depth: 6, Params: 0},
	"internal/isa/kernels_prefill_qsa_v2.go::PrefillQSANormRoPEKVSpec":                             {Lines: 161, Cyclo: 9, Cognit: 24, Depth: 3, Params: 0},
	"internal/isa/kernels_prefill_qsa_v2.go::QSABlockScorerCoopV2Spec":                             {Lines: 235, Cyclo: 25, Cognit: 95, Depth: 6, Params: 0},
	"internal/isa/kernels_prefill_qsa_v2.go::QSATopKSelectV2Spec":                                  {Lines: 447, Cyclo: 12, Cognit: 62, Depth: 9, Params: 0},
	"internal/isa/kernels_prefill_qsa_v4.go::qsaBlockScorerS8CoopV4IRSpec":                         {Lines: 284, Cyclo: 24, Cognit: 71, Depth: 5, Params: 0},
	"internal/isa/kernels_prefill_qsa_v4.go::qsaTopKSelectV3IRSpec":                                {Lines: 623, Cyclo: 15, Cognit: 95, Depth: 12, Params: 0},
	"internal/isa/kernels_prefill_qsa_v5.go::qsaBlockScorerS8IndirectV4IRSpec":                     {Lines: 298, Cyclo: 24, Cognit: 71, Depth: 5, Params: 0},
	"internal/isa/kernels_prefill_qsa_v5.go::qsaCoarseScorerS8IRSpec":                              {Lines: 313, Cyclo: 26, Cognit: 75, Depth: 5, Params: 0},
	"internal/isa/kernels_prefill_qsa_v5.go::qsaCoarseTopCIRSpec":                                  {Lines: 331, Cyclo: 10, Cognit: 47, Depth: 7, Params: 0},
	"internal/isa/matvec_bf16_raw.go::BuildMatVecBF16BatchRawSpec":                                 {Lines: 292, Cyclo: 23, Cognit: 35, Depth: 3, Params: 1},
	"internal/isa/matvec_q6k_coop_wmma_raw.go::BuildMatVecQ6KCoopWMMARawSpec":                      {Lines: 499, Cyclo: 18, Cognit: 32, Depth: 4, Params: 2},
	"internal/isa/matvec_q6k_raw.go::buildMatVecQ6K1RRawCore":                                      {Lines: 284, Cyclo: 14, Cognit: 20, Depth: 3, Params: 2},
	"internal/isa/matvec_q6k_raw.go::buildMatVecQ6K2RCoopRawCoreTH":                                {Lines: 404, Cyclo: 27, Cognit: 41, Depth: 4, Params: 4},
	"internal/isa/matvec_q6k_raw.go::buildMatVecQ6K2RT1RawCoreTH":                                  {Lines: 295, Cyclo: 7, Cognit: 15, Depth: 4, Params: 4},
	"internal/isa/matvec_q6k_raw.go::emitQ6KLaneOffsets":                                           {Lines: 41, Cyclo: 2, Cognit: 1, Depth: 1, Params: 11},
	"internal/isa/matvec_q6k_raw.go::emitQ6KRowPlanePtrs":                                          {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 18},
	"internal/isa/matvec_q6k_raw.go::emitQ6KRowPtr":                                                {Lines: 6, Cyclo: 1, Cognit: 0, Depth: 0, Params: 9},
	"internal/isa/matvec_q8_coop_wmma_raw.go::BuildMatVecQ8SoACoopV4WMMARawSpec":                   {Lines: 432, Cyclo: 13, Cognit: 15, Depth: 3, Params: 0},
	"internal/isa/matvec_q8_raw.go::buildMatVecQ8SoARawCoreTH":                                     {Lines: 893, Cyclo: 85, Cognit: 206, Depth: 5, Params: 6},
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ6S8256RawSpec":                              {Lines: 282, Cyclo: 8, Cognit: 11, Depth: 3, Params: 0},
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ8FP16RawSpec":                               {Lines: 186, Cyclo: 5, Cognit: 5, Depth: 2, Params: 0},
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ8S8256RawSpec":                              {Lines: 192, Cyclo: 8, Cognit: 12, Depth: 3, Params: 0},
	"internal/isa/prefill_dequant_raw.go::emitExactFDiv32":                                         {Lines: 8, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32MaxF32":                                        {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32MinU32":                                        {Lines: 12, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32PrefixSumU32":                                  {Lines: 12, Cyclo: 1, Cognit: 0, Depth: 0, Params: 8},
	"internal/isa/prefill_dequant_raw.go::emitWave32SumF32":                                        {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32SumU32":                                        {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_fused_moe_down_raw.go::BuildGroupedFusedMoEDownRawSpec":                  {Lines: 1145, Cyclo: 122, Cognit: 291, Depth: 5, Params: 2},
	"internal/isa/prefill_fused_moe_gateup_raw.go::BuildGroupedFusedMoEGateUpRawSpec":              {Lines: 1813, Cyclo: 121, Cognit: 330, Depth: 6, Params: 3},
	"internal/isa/prefill_gdn_outnorm_raw.go::BuildGDNChunkOutNormS8RawSpec":                       {Lines: 806, Cyclo: 50, Cognit: 83, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_prep_raw.go::BuildGDNChunkPrepF16RawSpec":                            {Lines: 1050, Cyclo: 84, Cognit: 184, Depth: 6, Params: 0},
	"internal/isa/prefill_gdn_prep_raw.go::BuildPrefillGDNConvL2F16RawSpec":                        {Lines: 311, Cyclo: 21, Cognit: 36, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_state_raw.go::BuildGDNChunkStateF16RawSpec":                          {Lines: 577, Cyclo: 38, Cognit: 74, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_state_raw.go::gdnEmitExactDiv":                                       {Lines: 8, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_gemm_fp16_raw.go::BuildGemmFP16F16X128x128RawSpec":                       {Lines: 742, Cyclo: 27, Cognit: 45, Depth: 3, Params: 0},
	"internal/isa/prefill_hc_fused_raw.go::BuildFusedHCDownInjectSingleReadRawSpec":                {Lines: 408, Cyclo: 22, Cognit: 47, Depth: 5, Params: 0},
	"internal/isa/prefill_hc_fused_raw.go::BuildFusedHCUpMixQuant256RawSpec":                       {Lines: 674, Cyclo: 41, Cognit: 106, Depth: 4, Params: 2},
	"internal/isa/prefill_hc_writenorm_raw.go::BuildPrefillHCWriteNormQ16RawSpec":                  {Lines: 597, Cyclo: 17, Cognit: 29, Depth: 3, Params: 0},
	"internal/isa/prefill_moe_hc_fused_raw.go::BuildMoEWaveReduceHCWriteNormRawSpec":               {Lines: 674, Cyclo: 17, Cognit: 30, Depth: 3, Params: 0},
	"internal/isa/prefill_qsa_coarse_topc_raw.go::BuildQSACoarseTopCRawSpec":                       {Lines: 826, Cyclo: 18, Cognit: 24, Depth: 2, Params: 0},
	"internal/isa/prefill_qsa_scorer_raw.go::BuildQSAScorerS8RawSpec":                              {Lines: 924, Cyclo: 41, Cognit: 87, Depth: 4, Params: 1},
	"internal/isa/prefill_qsa_topk_raw.go::BuildQSATopKSelectV3RawSpec":                            {Lines: 1591, Cyclo: 25, Cognit: 42, Depth: 3, Params: 0},
	"internal/isa/prefill_qsa_v5_raw.go::BuildQSAPrefillAttnV5RawSpec":                             {Lines: 1646, Cyclo: 99, Cognit: 178, Depth: 5, Params: 2},
	"internal/isa/prefill_wave_reduce_raw.go::BuildMoEWaveReduceF16Q16RawSpec":                     {Lines: 405, Cyclo: 7, Cognit: 7, Depth: 2, Params: 0},
	"internal/isa/qsa_idx_raw.go::BuildQSADecodeScorerSDotRawSpec":                                 {Lines: 423, Cyclo: 9, Cognit: 11, Depth: 2, Params: 0},
	"internal/isa/sealkv_decode_raw.go::BuildQSAAttentionSealKVGQASplitKVStage1RawSpec":            {Lines: 621, Cyclo: 16, Cognit: 32, Depth: 4, Params: 2},
	"internal/isa/sealkv_decode_raw.go::BuildQSAAttentionSealKVSplitKVReduceRawSpec":               {Lines: 248, Cyclo: 26, Cognit: 31, Depth: 3, Params: 0},
	"internal/isa/sealkv_helpers_raw.go::BuildSealKVBlockMeanRawSpec":                              {Lines: 401, Cyclo: 13, Cognit: 14, Depth: 2, Params: 0},
	"internal/isa/sealkv_helpers_raw.go::BuildSealStageToINT8RotRawSpec":                           {Lines: 656, Cyclo: 23, Cognit: 52, Depth: 4, Params: 2},
	"internal/isa/sealkv_prep_raw.go::BuildQSANormRoPEKVSealPrepRawSpec":                           {Lines: 469, Cyclo: 32, Cognit: 50, Depth: 4, Params: 0},
	"internal/isa/sealkv_viterbi_mw_raw.go::buildSealKVViterbiMWRawSpec":                           {Lines: 772, Cyclo: 44, Cognit: 119, Depth: 6, Params: 2},
}
