package cpuexec

import (
	"math"
	"math/rand"
	"sort"
	"testing"
	"time"
)

func TestScoreQSABlocksAVX2(t *testing.T) {
	pool := NewPool(0)
	defer pool.Close()
	pool.SetActive(true)
	defer pool.SetActive(false)

	rng := rand.New(rand.NewSource(42))
	for _, nHeads := range []int{4, 8} {
		const (
			batchT  = 5
			keyDim  = 128
			nBlocks = 8000 // 32K context
		)
		q := make([]float32, batchT*nHeads*keyDim)
		k := make([]float32, nBlocks*keyDim)
		for i := range q {
			q[i] = rng.Float32()*2 - 1
		}
		for i := range k {
			k[i] = rng.Float32()*2 - 1
		}

		got := make([]float32, batchT*nBlocks)
		pool.ScoreQSABlocks(q, k, got, batchT, nHeads, keyDim, nBlocks)

		// Verify exact numerical parity against scalar reference
		var maxDiff float64
		for tok := 0; tok < batchT; tok++ {
			for b := 0; b < nBlocks; b++ {
				var want float32
				kOff := b * keyDim
				for h := 0; h < nHeads; h++ {
					qOff := (tok*nHeads + h) * keyDim
					var dot float32
					for d := 0; d < keyDim; d++ {
						dot += q[qOff+d] * k[kOff+d]
					}
					if dot > 0 {
						want += dot
					}
				}
				diff := math.Abs(float64(got[tok*nBlocks+b] - want))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("nh=%d maxDiff=%g exceeds 1e-4", nHeads, maxDiff)
		}

		// Benchmark 12 QSA layers (one full 48-layer forward step at 32K context)
		const iters = 20
		t0 := time.Now()
		for it := 0; it < iters; it++ {
			for l := 0; l < 12; l++ {
				pool.ScoreQSABlocks(q, k, got, batchT, nHeads, keyDim, nBlocks)
			}
		}
		perStepMS := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t.Logf("ScoreQSABlocksAVX2 (nh=%d, T=%d, nBlocks=%d [32K]): 12 QSA layers = %.3f ms (%.3f ms/layer), maxDiff=%.2e",
			nHeads, batchT, nBlocks, perStepMS, perStepMS/12.0, maxDiff)

		// Also verify SelectTopKBatch matches exact sort.Slice reference with tie-breaking!
		const topK = 512
		nBlocksTok := []int32{7996, 7997, 7998, 7999, 8000}
		chosen := make([]int32, batchT*topK)
		counts := make([]int32, batchT)
		pool.SelectTopKBatch(got, nBlocks, nBlocksTok, 0, topK, batchT, chosen, counts)

		type pair struct {
			b int32
			s float32
		}
		for tok := 0; tok < batchT; tok++ {
			nb := int(nBlocksTok[tok])
			if int(counts[tok]) != topK {
				t.Fatalf("nh=%d tok=%d count=%d want=%d", nHeads, tok, counts[tok], topK)
			}
			cands := make([]pair, nb)
			for b := 0; b < nb; b++ {
				cands[b] = pair{b: int32(b), s: got[tok*nBlocks+b]}
			}
			sort.Slice(cands, func(i, j int) bool {
				if cands[i].s != cands[j].s {
					return cands[i].s > cands[j].s
				}
				return cands[i].b < cands[j].b
			})
			want := make([]int32, topK)
			for i := 0; i < topK; i++ {
				want[i] = cands[i].b
			}
			sort.Slice(want, func(i, j int) bool { return want[i] < want[j] })
			for i := 0; i < topK; i++ {
				if chosen[tok*topK+i] != want[i] {
					t.Fatalf("nh=%d tok=%d idx=%d got=%d want=%d", nHeads, tok, i, chosen[tok*topK+i], want[i])
				}
			}
		}

		t1 := time.Now()
		for it := 0; it < iters; it++ {
			for l := 0; l < 12; l++ {
				pool.SelectTopKBatch(got, nBlocks, nBlocksTok, 0, topK, batchT, chosen, counts)
			}
		}
		topKStepMS := float64(time.Since(t1).Microseconds()) / (1000.0 * iters)
		t.Logf("SelectTopKBatch C parallel (T=%d, nBlocks=%d, topK=%d): 12 QSA layers = %.3f ms (%.3f ms/layer)",
			batchT, nBlocks, topK, topKStepMS, topKStepMS/12.0)
	}
}
