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
	"internal/isa/prefill_qsa_topk_raw.go":         1612,
	"internal/isa/prefill_qsa_v5_raw.go":           1672,
}

// funcQualityBaselines records existing production functions exceeding any target limit.
// Key format: "<slash-relative-path>::<FuncName>" or "<slash-relative-path>::(<Recv>).<Method>".
var funcQualityBaselines = map[string]funcBaseline{
	"internal/isa/prefill_fused_moe_down_raw.go::BuildGroupedFusedMoEDownRawSpec":     {Lines: 1145, Cyclo: 122, Cognit: 291, Depth: 5, Params: 2},
	"internal/isa/prefill_fused_moe_gateup_raw.go::BuildGroupedFusedMoEGateUpRawSpec": {Lines: 1813, Cyclo: 121, Cognit: 330, Depth: 6, Params: 3},
	"internal/isa/prefill_qsa_coarse_topc_raw.go::BuildQSACoarseTopCRawSpec":          {Lines: 826, Cyclo: 18, Cognit: 24, Depth: 2, Params: 0},
	"internal/isa/prefill_qsa_scorer_raw.go::BuildQSAScorerS8RawSpec":                 {Lines: 924, Cyclo: 41, Cognit: 87, Depth: 4, Params: 1},
	"internal/isa/prefill_qsa_topk_raw.go::BuildQSATopKSelectV3RawSpec":               {Lines: 1591, Cyclo: 25, Cognit: 42, Depth: 3, Params: 0},
	"internal/isa/prefill_qsa_v5_raw.go::BuildQSAPrefillAttnV5RawSpec":                {Lines: 1646, Cyclo: 99, Cognit: 178, Depth: 5, Params: 2},
}
