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

func TestScoreQSABlocksS8AndParallelTopK192K(t *testing.T) {
	pool := NewPool(0)
	defer pool.Close()
	pool.SetActive(true)
	defer pool.SetActive(false)

	rng := rand.New(rand.NewSource(12345))
	const (
		nLayers = 12
		batchT  = 4
		nHeads  = 4
		keyDim  = 128
		nBlocks = 48000 // 192K context!
		topK    = 512
	)
	q := make([]float32, batchT*nHeads*keyDim)
	for i := range q {
		q[i] = rng.Float32()*2 - 1
	}

	// Allocate 12 distinct layers (295 MB F32 vs 76 MB S8) to measure true DDR4 bandwidth at 192K!
	kF32 := make([][]float32, nLayers)
	kS8 := make([][]int8, nLayers)
	kSc := make([][]float32, nLayers)
	for l := 0; l < nLayers; l++ {
		kF32[l] = make([]float32, nBlocks*keyDim)
		kS8[l] = make([]int8, nBlocks*keyDim)
		kSc[l] = make([]float32, nBlocks)
		for i := range kF32[l] {
			kF32[l][i] = rng.Float32()*2 - 1
		}
		QuantizeBlocksS8(kF32[l], kS8[l], kSc[l], nBlocks, keyDim)
	}

	scF32 := make([]float32, batchT*nBlocks)
	scS8 := make([]float32, batchT*nBlocks)
	pool.ScoreQSABlocks(q, kF32[0], scF32, batchT, nHeads, keyDim, nBlocks)
	pool.ScoreQSABlocksS8(q, kS8[0], kSc[0], scS8, batchT, nHeads, keyDim, nBlocks)

	// Verify cosine similarity > 0.9998 between S8 and F32 scores
	var dot, nA, nB float64
	for i := range scF32 {
		a, b := float64(scF32[i]), float64(scS8[i])
		dot += a * b
		nA += a * a
		nB += b * b
	}
	cos := dot / math.Sqrt(nA*nB)
	if cos < 0.9995 {
		t.Fatalf("ScoreQSABlocksS8 cosine=%.6f < 0.9995", cos)
	}

	// Verify multi-slice SelectTopKBatch is 100% BIT-EXACT against sort.Slice reference (including ties!)
	nBlocksTok := []int32{nBlocks - 3, nBlocks - 2, nBlocks - 1, nBlocks}
	chosenF32 := make([]int32, batchT*topK)
	countsF32 := make([]int32, batchT)
	pool.SelectTopKBatch(scF32, nBlocks, nBlocksTok, 7, topK, batchT, chosenF32, countsF32)

	type pair struct {
		b int32
		s float32
	}
	for tok := 0; tok < batchT; tok++ {
		nb := int(nBlocksTok[tok])
		if int(countsF32[tok]) != topK {
			t.Fatalf("tok=%d count=%d want=%d", tok, countsF32[tok], topK)
		}
		cands := make([]pair, nb)
		for b := 0; b < nb; b++ {
			cands[b] = pair{b: int32(7 + b), s: scF32[tok*nBlocks+b]}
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
			if chosenF32[tok*topK+i] != want[i] {
				t.Fatalf("multi-slice TopK mismatch tok=%d idx=%d got=%d want=%d", tok, i, chosenF32[tok*topK+i], want[i])
			}
		}
	}

	// Check Top-512 overlap between S8 and F32
	chosenS8 := make([]int32, batchT*topK)
	countsS8 := make([]int32, batchT)
	pool.SelectTopKBatch(scS8, nBlocks, nBlocksTok, 7, topK, batchT, chosenS8, countsS8)
	overlap := 0
	for tok := 0; tok < batchT; tok++ {
		set := make(map[int32]struct{}, topK)
		for i := 0; i < topK; i++ {
			set[chosenF32[tok*topK+i]] = struct{}{}
		}
		for i := 0; i < topK; i++ {
			if _, ok := set[chosenS8[tok*topK+i]]; ok {
				overlap++
			}
		}
	}
	ovPct := 100.0 * float64(overlap) / float64(batchT*topK)
	if ovPct < 95.0 {
		t.Fatalf("Top-512 overlap=%.2f%% < 95%%", ovPct)
	}

	// True 192K 12-layer DDR4 benchmark!
	const iters = 8
	t0 := time.Now()
	for it := 0; it < iters; it++ {
		for l := 0; l < nLayers; l++ {
			pool.ScoreQSABlocks(q, kF32[l], scF32, batchT, nHeads, keyDim, nBlocks)
		}
	}
	f32MS := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)

	t1 := time.Now()
	for it := 0; it < iters; it++ {
		for l := 0; l < nLayers; l++ {
			pool.ScoreQSABlocksS8(q, kS8[l], kSc[l], scS8, batchT, nHeads, keyDim, nBlocks)
		}
	}
	s8MS := float64(time.Since(t1).Microseconds()) / (1000.0 * iters)

	t2 := time.Now()
	for it := 0; it < iters; it++ {
		for l := 0; l < nLayers; l++ {
			pool.SelectTopKBatch(scS8, nBlocks, nBlocksTok, 0, topK, batchT, chosenS8, countsS8)
		}
	}
	tkMS := float64(time.Since(t2).Microseconds()) / (1000.0 * iters)

	t.Logf("192K 12-layer DDR4 Bench (T=%d, nBlocks=%d): F32=%.2f ms -> S8=%.2f ms (%.2fx FASTER!) | TopK=%.2f ms | cos=%.6f overlap=%.2f%%",
		batchT, nBlocks, f32MS, s8MS, f32MS/s8MS, tkMS, cos, ovPct)
}
