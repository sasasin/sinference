package main

// Production structural quality target limits (hard-locked by quality_test.go).
const (
	MaxNestDepth = 4
	MaxCognit    = 25
	MaxCyclo     = 25
	MaxFuncLines = 120
	MaxParams    = 6
	MaxFileLines = 1000
)
