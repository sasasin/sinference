package testutil

import (
	"os"
	"strconv"
	"strings"
)

// BenchKVQuant returns the unified KV quantization mode for benchmark suites.
// Reads SINFERENCE_KV_QUANT and defaults to "int8".
func BenchKVQuant() string {
	if v := strings.TrimSpace(os.Getenv("SINFERENCE_KV_QUANT")); v != "" {
		return v
	}
	return "int8"
}

// BenchGPUProf reports whether 10 ns hardware GPUProfiler breakdowns should run
// during benchmark suites. Reads SINFERENCE_GPUPROF and defaults to false (clean mode).
func BenchGPUProf() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("SINFERENCE_GPUPROF"))) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

// BenchDepths returns the context depth list for benchmark suites.
// Reads SINFERENCE_BENCH_DEPTHS as comma-separated non-negative integers;
// falls back to a copy of defaults when unset or when no valid entries remain.
func BenchDepths(defaults []int) []int {
	raw := strings.TrimSpace(os.Getenv("SINFERENCE_BENCH_DEPTHS"))
	if raw == "" {
		return append([]int(nil), defaults...)
	}
	var out []int
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		v, err := strconv.Atoi(part)
		if err != nil || v < 0 {
			continue
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return append([]int(nil), defaults...)
	}
	return out
}

// BenchDepthStrings returns SINFERENCE_BENCH_DEPTHS as validated decimal strings
// (e.g. for `llama-benchy --depth`). Invalid or negative entries are ignored;
// falls back to a copy of defaults when unset or when no valid entries remain.
func BenchDepthStrings(defaults []string) []string {
	raw := strings.TrimSpace(os.Getenv("SINFERENCE_BENCH_DEPTHS"))
	if raw == "" {
		return append([]string(nil), defaults...)
	}
	var out []string
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		v, err := strconv.Atoi(part)
		if err != nil || v < 0 {
			continue
		}
		out = append(out, strconv.Itoa(v))
	}
	if len(out) == 0 {
		return append([]string(nil), defaults...)
	}
	return out
}
