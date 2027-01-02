package main

import (
	"strings"
	"testing"
)

func TestBuildPlans(t *testing.T) {
	fast, err := buildGatePlan(GateOptions{Tier: "fast"})
	if err != nil {
		t.Fatal(err)
	}
	if len(fast) != 3 {
		t.Fatalf("fast tier: got %d steps, want 3", len(fast))
	}

	envChk, err := buildGatePlan(GateOptions{Tier: "env-check"})
	if err != nil {
		t.Fatal(err)
	}
	wantEnvIDs := []string{"vet", "unit", "abi-check", "doctor", "gate-phase7"}
	if len(envChk) != len(wantEnvIDs) {
		t.Fatalf("env-check tier: got %d steps, want %d", len(envChk), len(wantEnvIDs))
	}
	for i, w := range wantEnvIDs {
		if envChk[i].ID != w {
			t.Fatalf("env-check step %d: got %q, want %q", i, envChk[i].ID, w)
		}
	}

	std, err := buildGatePlan(GateOptions{Tier: "standard"})
	if err != nil {
		t.Fatal(err)
	}
	if len(std) != 11 {
		t.Fatalf("standard tier: got %d steps, want 11", len(std))
	}

	full, err := buildGatePlan(GateOptions{Tier: "full"})
	if err != nil {
		t.Fatal(err)
	}
	if len(full) != 13 {
		t.Fatalf("full tier: got %d steps, want 13", len(full))
	}

	bench, err := buildBenchPlan(BenchOptions{
		Prof:   true,
		Only:   []string{"issue18", "issue63-aiperf"},
		KVList: []string{"int8"},
		Depths: "983040",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(bench) != 2 {
		t.Fatalf("bench plan: got %d steps, want 2", len(bench))
	}
	for _, s := range bench {
		envJoined := strings.Join(s.Env, " ")
		if !strings.Contains(envJoined, "SINFERENCE_KV_QUANT=int8") {
			t.Errorf("step %s missing SINFERENCE_KV_QUANT=int8: %s", s.ID, envJoined)
		}
		if !strings.Contains(envJoined, "SINFERENCE_GPUPROF=1") {
			t.Errorf("step %s missing SINFERENCE_GPUPROF=1: %s", s.ID, envJoined)
		}
		if !strings.Contains(envJoined, "SINFERENCE_BENCH_DEPTHS=983040") {
			t.Errorf("step %s missing SINFERENCE_BENCH_DEPTHS=983040: %s", s.ID, envJoined)
		}
	}
	if !strings.Contains(strings.Join(bench[1].Env, " "), "SINFERENCE_ISSUE63_BENCH=aiperf") {
		t.Errorf("issue63-aiperf missing BENCH=aiperf: %v", bench[1].Env)
	}
}
