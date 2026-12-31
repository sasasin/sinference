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
	"internal/isa/prefill_fused_moe_down_raw.go":   1165,
	"internal/isa/prefill_fused_moe_gateup_raw.go": 1838,
	"internal/isa/prefill_gdn_prep_raw.go":         1393,
	"internal/isa/prefill_hc_fused_raw.go":         1114,
	"internal/isa/prefill_qsa_topk_raw.go":         1612,
	"internal/isa/prefill_qsa_v5_raw.go":           1672,
}

// funcQualityBaselines records existing production functions exceeding any target limit.
// Key format: "<slash-relative-path>::<FuncName>" or "<slash-relative-path>::(<Recv>).<Method>".
var funcQualityBaselines = map[string]funcBaseline{
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ6S8256RawSpec":                 {Lines: 282, Cyclo: 8, Cognit: 11, Depth: 3, Params: 0},
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ8FP16RawSpec":                  {Lines: 186, Cyclo: 5, Cognit: 5, Depth: 2, Params: 0},
	"internal/isa/prefill_dequant_raw.go::BuildDequantQ8S8256RawSpec":                 {Lines: 192, Cyclo: 8, Cognit: 12, Depth: 3, Params: 0},
	"internal/isa/prefill_dequant_raw.go::emitExactFDiv32":                            {Lines: 8, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32MaxF32":                           {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32MinU32":                           {Lines: 12, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32PrefixSumU32":                     {Lines: 12, Cyclo: 1, Cognit: 0, Depth: 0, Params: 8},
	"internal/isa/prefill_dequant_raw.go::emitWave32SumF32":                           {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_dequant_raw.go::emitWave32SumU32":                           {Lines: 10, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_fused_moe_down_raw.go::BuildGroupedFusedMoEDownRawSpec":     {Lines: 1145, Cyclo: 122, Cognit: 291, Depth: 5, Params: 2},
	"internal/isa/prefill_fused_moe_gateup_raw.go::BuildGroupedFusedMoEGateUpRawSpec": {Lines: 1813, Cyclo: 121, Cognit: 330, Depth: 6, Params: 3},
	"internal/isa/prefill_gdn_outnorm_raw.go::BuildGDNChunkOutNormS8RawSpec":          {Lines: 806, Cyclo: 50, Cognit: 83, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_prep_raw.go::BuildGDNChunkPrepF16RawSpec":               {Lines: 1050, Cyclo: 84, Cognit: 184, Depth: 6, Params: 0},
	"internal/isa/prefill_gdn_prep_raw.go::BuildPrefillGDNConvL2F16RawSpec":           {Lines: 311, Cyclo: 21, Cognit: 36, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_state_raw.go::BuildGDNChunkStateF16RawSpec":             {Lines: 577, Cyclo: 38, Cognit: 74, Depth: 3, Params: 0},
	"internal/isa/prefill_gdn_state_raw.go::gdnEmitExactDiv":                          {Lines: 8, Cyclo: 1, Cognit: 0, Depth: 0, Params: 7},
	"internal/isa/prefill_gemm_fp16_raw.go::BuildGemmFP16F16X128x128RawSpec":          {Lines: 742, Cyclo: 27, Cognit: 45, Depth: 3, Params: 0},
	"internal/isa/prefill_hc_fused_raw.go::BuildFusedHCDownInjectSingleReadRawSpec":   {Lines: 408, Cyclo: 22, Cognit: 47, Depth: 5, Params: 0},
	"internal/isa/prefill_hc_fused_raw.go::BuildFusedHCUpMixQuant256RawSpec":          {Lines: 674, Cyclo: 41, Cognit: 106, Depth: 4, Params: 2},
	"internal/isa/prefill_hc_writenorm_raw.go::BuildPrefillHCWriteNormQ16RawSpec":     {Lines: 597, Cyclo: 17, Cognit: 29, Depth: 3, Params: 0},
	"internal/isa/prefill_moe_hc_fused_raw.go::BuildMoEWaveReduceHCWriteNormRawSpec":  {Lines: 674, Cyclo: 17, Cognit: 30, Depth: 3, Params: 0},
	"internal/isa/prefill_qsa_coarse_topc_raw.go::BuildQSACoarseTopCRawSpec":          {Lines: 826, Cyclo: 18, Cognit: 24, Depth: 2, Params: 0},
	"internal/isa/prefill_qsa_scorer_raw.go::BuildQSAScorerS8RawSpec":                 {Lines: 924, Cyclo: 41, Cognit: 87, Depth: 4, Params: 1},
	"internal/isa/prefill_qsa_topk_raw.go::BuildQSATopKSelectV3RawSpec":               {Lines: 1591, Cyclo: 25, Cognit: 42, Depth: 3, Params: 0},
	"internal/isa/prefill_qsa_v5_raw.go::BuildQSAPrefillAttnV5RawSpec":                {Lines: 1646, Cyclo: 99, Cognit: 178, Depth: 5, Params: 2},
	"internal/isa/prefill_wave_reduce_raw.go::BuildMoEWaveReduceF16Q16RawSpec":        {Lines: 405, Cyclo: 7, Cognit: 7, Depth: 2, Params: 0},
}
