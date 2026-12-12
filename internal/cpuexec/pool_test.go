package cpuexec

import (
	"fmt"
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
)

func TestAVX2MissPoolMatchesQuantReference(t *testing.T) {
	const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	pool := NewPool(11)
	defer pool.Close()

	// Test layers covering all 5 MoE quant combinations:
	// L0: IQ2_XXS + IQ4_NL
	// L1: IQ2_XXS + Q2_0
	// L3: IQ2_S   + IQ4_NL
	// L4: IQ2_S   + Q5_0
	testLayers := []int{0, 1, 3, 4}
	const D, FFN = 2560, 640
	x := make([]float32, D)
	for i := range x {
		x[i] = float32(((i*17)%23)-11) * 0.05
	}

	for _, l := range testLayers {
		gTi := f.TensorMap[fmt.Sprintf("blk.%d.ffn_gate_exps.weight", l)]
		uTi := f.TensorMap[fmt.Sprintf("blk.%d.ffn_up_exps.weight", l)]
		dTi := f.TensorMap[fmt.Sprintf("blk.%d.ffn_down_exps.weight", l)]
		gRaw, _ := f.RawBytes(gTi)
		uRaw, _ := f.RawBytes(uTi)
		dRaw, _ := f.RawBytes(dTi)
		gSz := gTi.SizeBytes / 512
		uSz := uTi.SizeBytes / 512
		dSz := dTi.SizeBytes / 512

		// Run 2 experts (id=3 and id=17)
		eids := []uint64{3, 17}
		weights := []float32{0.6, 0.4}
		var exps []MissExpert
		refOut := make([]float32, D)
		for k, eid := range eids {
			gSlice := gRaw[eid*gSz : (eid+1)*gSz]
			uSlice := uRaw[eid*uSz : (eid+1)*uSz]
			dSlice := dRaw[eid*dSz : (eid+1)*dSz]
			exps = append(exps, MissExpert{
				GatePtr:  unsafe.Pointer(&gSlice[0]),
				UpPtr:    unsafe.Pointer(&uSlice[0]),
				DownPtr:  unsafe.Pointer(&dSlice[0]),
				GateType: gTi.Type,
				DownType: dTi.Type,
				Weight:   weights[k],
			})
			gv := make([]float32, FFN)
			uv := make([]float32, FFN)
			dv := make([]float32, D)
			quant.MatVecF32(gTi.Type, gSlice, FFN, D, x, gv)
			quant.MatVecF32(uTi.Type, uSlice, FFN, D, x, uv)
			for i := 0; i < FFN; i++ {
				gv[i] = float32(float64(gv[i])/(1.0+math.Exp(-float64(gv[i])))) * uv[i]
			}
			quant.MatVecF32(dTi.Type, dSlice, D, FFN, gv, dv)
			for i := 0; i < D; i++ {
				refOut[i] += weights[k] * dv[i]
			}
		}

		gotOut := make([]float32, D)
		// Warmup + benchmark
		pool.RunExperts(exps, x, gotOut, D, FFN)
		t0 := time.Now()
		const reps = 10
		for r := 0; r < reps; r++ {
			pool.RunExperts(exps, x, gotOut, D, FFN)
		}
		avgUS := float64(time.Since(t0).Microseconds()) / float64(reps)

		maxDiff := 0.0
		for i := 0; i < D; i++ {
			diff := math.Abs(float64(gotOut[i] - refOut[i]))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("layer %d (%s/%s) mismatch: maxDiff=%v", l, gTi.Type, dTi.Type, maxDiff)
		}
		t.Logf("Layer %d (%-7s + %-6s) 2 experts: maxDiff=%.2e, avg=%.0f us (11 physical cores AVX2+FMA)",
			l, gTi.Type, dTi.Type, maxDiff, avgUS)
	}
}
