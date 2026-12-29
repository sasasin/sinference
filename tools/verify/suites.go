package main

import (
	"fmt"
	"strings"
)

// Step defines one sequential verification command.
type Step struct {
	ID         string   `json:"id"`
	Kind       string   `json:"kind"` // "gate" or "bench"
	Tier       string   `json:"tier"` // "fast", "standard", "full", or "bench"
	KVQuant    string   `json:"kv_quant,omitempty"`
	Cmd        string   `json:"cmd"`
	Args       []string `json:"args"`
	Env        []string `json:"env,omitempty"`
	Note       string   `json:"note,omitempty"`
	TimeoutSec int      `json:"timeout_sec,omitempty"`
}

// BenchOptions controls benchmark plan generation.
type BenchOptions struct {
	Prof   bool
	Only   []string
	KVList []string // e.g. ["int8"], ["sealkv42"], or nil for suite defaults
	Depths string
}

// GateOptions controls quality gate plan generation.
type GateOptions struct {
	Tier string // "fast", "standard", "full"
	Only []string
}

type benchSpec struct {
	ID          string
	Pkg         string
	TestName    string
	DefaultKVs  []string
	TimeoutSec  int
	ExtraEnv    []string
	Description string
}

var gateCatalog = []Step{
	{
		ID:         "vet",
		Kind:       "gate",
		Tier:       "fast",
		Cmd:        "go",
		Args:       []string{"vet", "./..."},
		TimeoutSec: 120,
		Note:       "Static analysis across all packages",
	},
	{
		ID:         "unit",
		Kind:       "gate",
		Tier:       "fast",
		Cmd:        "go",
		Args:       []string{"test", "-short", "-count=1", "./internal/rdna4", "./internal/quant", "./internal/testutil", "./internal/cpuexec", "./internal/envcheck", "./internal/hsa", "./tools/verify", "./tools/rdna4audit"},
		TimeoutSec: 180,
		Note:       "Model-free unit tests (rdna4, quant, testutil, cpuexec, envcheck, hsa, tools/verify, tools/rdna4audit)",
	},
	{
		ID:         "isa",
		Kind:       "gate",
		Tier:       "fast",
		Cmd:        "go",
		Args:       []string{"test", "-count=1", "./internal/isa"},
		TimeoutSec: 180,
		Note:       "All ISA kernel static & GPU differential tests",
	},
	{
		ID:         "gate-issue23",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestIssue23MTPEarlyStopExactMatch$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "MTP early-stop exact match",
	},
	{
		ID:         "gate-issue24",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestIssue24SyncModeExactMatch$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "Sync mode exact match",
	},
	{
		ID:         "gate-phase4",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestPhase4MTPAcceptanceAndGateA$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "MTP acceptance & Gate A",
	},
	{
		ID:         "gate-phase5-optin0",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestPhase5GateBQualityAndESP$", "./internal/engine"},
		Env:        []string{"SINFERENCE_OPTIN=0"},
		TimeoutSec: 330,
		Note:       "OPTIN=0 reference path",
	},
	{
		ID:         "gate-phase5-optin1",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestPhase5GateBQualityAndESP$", "./internal/engine"},
		Env:        []string{"SINFERENCE_OPTIN=1"},
		TimeoutSec: 330,
		Note:       "OPTIN=1 fast path",
	},
	{
		ID:         "gate-phase6",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestPhase6ElasticVRAMSpillCompactionAndRAMGrow$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "Elastic VRAM spill/compaction & RAM grow",
	},
	{
		ID:         "gate-phase7",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestPhase7MegakernelGateAAndLayerSpeed$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "Megakernel Gate A & layer speed",
	},
	{
		ID:         "gate-sealkv",
		Kind:       "gate",
		Tier:       "standard",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestSealKVGuardrailMTPAndCheckpoint$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "SealKV MTP & checkpoint guardrail",
	},
	{
		ID:         "gate-issue39",
		Kind:       "gate",
		Tier:       "full",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "600s", "-run", "^TestIssue39LongCtxCoarseFineQualityAndKL$", "./internal/engine"},
		Env:        []string{"SINFERENCE_OPTIN=0"},
		TimeoutSec: 630,
		Note:       "132K 5-domain Needle+KL (OPTIN=0)",
	},
	{
		ID:         "gate-issue18-idx",
		Kind:       "gate",
		Tier:       "full",
		Cmd:        "go",
		Args:       []string{"test", "-v", "-count=1", "-timeout", "300s", "-run", "^TestIssue18GPUDecodeIdxExactMatch$", "./internal/engine"},
		TimeoutSec: 330,
		Note:       "4K/40K GPU decode indexer exact match",
	},
}

var benchCatalog = []benchSpec{
	{
		ID:          "phase8-prefill",
		Pkg:         "./internal/engine",
		TestName:    "TestPhase8PrefillProfile",
		DefaultKVs:  []string{"int8"},
		TimeoutSec:  300,
		Description: "Full-VRAM 4K/18K Prefill micro-profile",
	},
	{
		ID:          "phase8-decode",
		Pkg:         "./internal/engine",
		TestName:    "TestPhase8DecodeProfile",
		DefaultKVs:  []string{"int8"},
		TimeoutSec:  300,
		Description: "Full-VRAM Decode (Prose/JSON, T=1/MTP+Suffix/WideSuffix) micro-profile",
	},
	{
		ID:          "startup",
		Pkg:         "./internal/engine",
		TestName:    "TestPrefillStartup0To128KBench",
		DefaultKVs:  []string{"int8", "sealkv42"},
		TimeoutSec:  300,
		Description: "Cold-start elastic Prefill 2K..128K",
	},
	{
		ID:          "pi",
		Pkg:         "./internal/engine",
		TestName:    "TestPiAgentWorkloadProfile",
		DefaultKVs:  []string{"int8", "sealkv42"},
		TimeoutSec:  600,
		Description: "PiAgent 0..190K workload (aliases: pi-1, pi-2, pi-3)",
	},
	{
		ID:          "issue17",
		Pkg:         "./internal/engine",
		TestName:    "TestIssue17LongCtxPrefillProfileBench",
		DefaultKVs:  []string{"int8", "sealkv42"},
		TimeoutSec:  600,
		Description: "Long-context Prefill 0K..960K (+18K / +2K)",
	},
	{
		ID:          "issue18",
		Pkg:         "./internal/engine",
		TestName:    "TestIssue18LongCtxDecodeProfileBench",
		DefaultKVs:  []string{"int8", "sealkv42"},
		TimeoutSec:  600,
		Description: "Long-context Decode 512..960K (T=1 / Spec / kvMiss)",
	},
	{
		ID:          "issue63",
		Pkg:         "./internal/server",
		TestName:    "TestIssue63ExternalBenchWithProfiler",
		DefaultKVs:  []string{"int8", "sealkv42"},
		TimeoutSec:  1200,
		ExtraEnv:    []string{"SINFERENCE_ISSUE63_BENCH=all"},
		Description: "External HTTP llama-benchy + AIPerf (aliases: issue63-empty, issue63-depth, issue63-aiperf)",
	},
}

func tierRank(tier string) int {
	switch tier {
	case "fast":
		return 1
	case "standard":
		return 2
	case "full":
		return 3
	default:
		return 0
	}
}

func buildGatePlan(opts GateOptions) ([]Step, error) {
	tier := opts.Tier
	if tier == "" {
		tier = "standard"
	}
	if tier == "env-check" {
		byID := make(map[string]Step, len(gateCatalog))
		for _, s := range gateCatalog {
			byID[s.ID] = s
		}
		return []Step{
			byID["vet"],
			byID["unit"],
			{
				ID:         "abi-check",
				Kind:       "gate",
				Tier:       "env-check",
				Cmd:        "go",
				Args:       []string{"run", "./tools/rdna4audit", "check-abi"},
				TimeoutSec: 120,
				Note:       "Verify hsa_abi.h and loader struct offsets against installed ROCm headers",
			},
			{
				ID:         "doctor",
				Kind:       "gate",
				Tier:       "env-check",
				Cmd:        "go",
				Args:       []string{"run", "./cmd/sinference", "doctor", "-strict"},
				TimeoutSec: 120,
				Note:       "OS/BIOS/FW/io_uring health, side-effect probes, and full 7-check GPU POST",
			},
			byID["gate-phase7"],
		}, nil
	}
	maxRank := tierRank(tier)
	if maxRank == 0 {
		return nil, fmt.Errorf("unknown gate tier %q (want fast, env-check, standard, or full)", tier)
	}

	if len(opts.Only) > 0 {
		byID := make(map[string]Step, len(gateCatalog))
		for _, s := range gateCatalog {
			byID[s.ID] = s
		}
		var out []Step
		for _, id := range opts.Only {
			s, ok := byID[id]
			if !ok {
				return nil, fmt.Errorf("unknown gate id %q (run `go run ./tools/verify list`)", id)
			}
			out = append(out, s)
		}
		return out, nil
	}

	var out []Step
	for _, s := range gateCatalog {
		if tierRank(s.Tier) <= maxRank {
			out = append(out, s)
		}
	}
	return out, nil
}

func buildBenchPlan(opts BenchOptions) ([]Step, error) {
	byID := make(map[string]benchSpec, len(benchCatalog))
	for _, b := range benchCatalog {
		byID[b.ID] = b
	}

	targets := opts.Only
	if len(targets) == 0 {
		for _, b := range benchCatalog {
			targets = append(targets, b.ID)
		}
	}

	profVal := "0"
	if opts.Prof {
		profVal = "1"
	}

	var out []Step
	for _, rawID := range targets {
		spec, stepID, extraEnv, err := resolveBenchTarget(byID, rawID)
		if err != nil {
			return nil, err
		}
		kvs := spec.DefaultKVs
		if len(opts.KVList) > 0 {
			if len(opts.KVList) == 1 && opts.KVList[0] == "all" {
				kvs = []string{"int8", "sealkv42"}
			} else {
				kvs = opts.KVList
			}
		}
		for _, kv := range kvs {
			env := make([]string, 0, len(spec.ExtraEnv)+len(extraEnv)+3)
			env = append(env, spec.ExtraEnv...)
			env = append(env, extraEnv...)
			env = append(env, "SINFERENCE_KV_QUANT="+kv)
			env = append(env, "SINFERENCE_GPUPROF="+profVal)
			if strings.TrimSpace(opts.Depths) != "" {
				env = append(env, "SINFERENCE_BENCH_DEPTHS="+strings.TrimSpace(opts.Depths))
			}
			id := fmt.Sprintf("bench-%s-%s", stepID, kv)
			out = append(out, Step{
				ID:      id,
				Kind:    "bench",
				Tier:    "bench",
				KVQuant: kv,
				Cmd:     "go",
				Args: []string{
					"test", "-v", "-count=1",
					"-timeout", fmt.Sprintf("%ds", spec.TimeoutSec),
					"-run", "^" + spec.TestName + "$",
					spec.Pkg,
				},
				Env:        env,
				TimeoutSec: spec.TimeoutSec + 60,
			})
		}
	}
	return out, nil
}

func resolveBenchTarget(byID map[string]benchSpec, rawID string) (benchSpec, string, []string, error) {
	id := strings.TrimSpace(rawID)
	if spec, ok := byID[id]; ok {
		return spec, spec.ID, nil, nil
	}
	switch id {
	case "pi-1":
		spec := byID["pi"]
		return spec, "pi-1", []string{"SINFERENCE_PI_SUITE=1"}, nil
	case "pi-2":
		spec := byID["pi"]
		return spec, "pi-2", []string{"SINFERENCE_PI_SUITE=2"}, nil
	case "pi-3":
		spec := byID["pi"]
		return spec, "pi-3", []string{"SINFERENCE_PI_SUITE=3"}, nil
	case "issue63-empty":
		spec := byID["issue63"]
		spec.ExtraEnv = nil
		spec.TimeoutSec = 300
		return spec, "issue63-empty", []string{"SINFERENCE_ISSUE63_BENCH=benchy_empty"}, nil
	case "issue63-depth":
		spec := byID["issue63"]
		spec.ExtraEnv = nil
		spec.TimeoutSec = 900
		return spec, "issue63-depth", []string{"SINFERENCE_ISSUE63_BENCH=benchy_depth"}, nil
	case "issue63-aiperf":
		spec := byID["issue63"]
		spec.ExtraEnv = nil
		spec.TimeoutSec = 300
		return spec, "issue63-aiperf", []string{"SINFERENCE_ISSUE63_BENCH=aiperf"}, nil
	default:
		return benchSpec{}, "", nil, fmt.Errorf("unknown bench id %q (run `go run ./tools/verify list`)", id)
	}
}

func splitCSV(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	var out []string
	for _, p := range strings.Split(s, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}
