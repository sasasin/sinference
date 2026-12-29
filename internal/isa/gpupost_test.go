package isa

import (
	"testing"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestGPUPOSTFullAndInjectedFailures(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU POST test in -short mode")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	// 1. Full 7-check report must PASS.
	full := RunGPUPOST(ctx, GPUPOSTOptions{Full: true})
	for _, line := range full.SummaryLines() {
		t.Log(line)
	}
	if !full.Passed {
		t.Fatalf("RunGPUPOST(Full=true) failed")
	}

	// 2. Startup lightweight 5-check report must PASS quickly (< 1s).
	light := RunGPUPOST(ctx, GPUPOSTOptions{Full: false})
	if !light.Passed {
		t.Fatalf("RunGPUPOST(Full=false) failed: %+v", light.Checks)
	}
	t.Logf("Startup lightweight GPU POST: %d checks in %.2f ms", len(light.Checks), float64(light.Duration.Microseconds())/1000.0)
	if light.Duration.Milliseconds() >= 1000 {
		t.Fatalf("startup GPU POST too slow: %v", light.Duration)
	}

	// 3. Injected failures must reliably flip Passed=false on the targeted check.
	for _, target := range []string{"pm4_direct_sgpr", "acquire_mem_coherence", "pm4_timestamp_freq", "queue_ring_wrap", "canary_kernels", "compute_sdma_overlap", "vram_free_reclaim"} {
		rep := RunGPUPOST(ctx, GPUPOSTOptions{Full: true, InjectFailure: target})
		if rep.Passed {
			t.Fatalf("expected failure when InjectFailure=%q", target)
		}
		caught := false
		for _, c := range rep.Checks {
			if c.Name == target && !c.Passed {
				caught = true
				break
			}
		}
		if !caught {
			t.Fatalf("InjectFailure=%q did not fail targeted check: %+v", target, rep.Checks)
		}
	}
}
