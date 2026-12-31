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
var fileLineBaselines = map[string]int{}

// funcQualityBaselines records existing production functions exceeding any target limit.
// Key format: "<slash-relative-path>::<FuncName>" or "<slash-relative-path>::(<Recv>).<Method>".
var funcQualityBaselines = map[string]funcBaseline{}
