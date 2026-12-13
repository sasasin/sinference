package engine

import (
	"math/rand"
	"sort"
	"testing"
)

func referenceSelectTopKBlocks(scores []float32, blockOffset, topK int) []int {
	n := len(scores)
	if n == 0 || topK <= 0 {
		return nil
	}
	if topK >= n {
		out := make([]int, n)
		for i := 0; i < n; i++ {
			out[i] = blockOffset + i
		}
		return out
	}
	cands := make([]qsaBlockScore, n)
	for i := 0; i < n; i++ {
		cands[i] = qsaBlockScore{b: blockOffset + i, s: scores[i]}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].s != cands[j].s {
			return cands[i].s > cands[j].s
		}
		return cands[i].b < cands[j].b
	})
	out := make([]int, topK)
	for i := 0; i < topK; i++ {
		out[i] = cands[i].b
	}
	sort.Ints(out)
	return out
}

func TestSelectTopKBlocksParity(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	cases := []struct {
		name   string
		n      int
		offset int
		topK   int
		mode   string
	}{
		{"empty", 0, 0, 512, "rand"},
		{"topK_ge_n", 100, 0, 512, "rand"},
		{"exact_equal_n", 512, 0, 512, "rand"},
		{"random_32k", 8000, 0, 512, "rand"},
		{"random_with_offset", 8000, 17, 512, "rand"},
		{"all_ties", 4000, 3, 512, "zero"},
		{"many_ties", 4000, 0, 512, "quant"},
		{"descending", 4000, 5, 512, "desc"},
		{"ascending", 4000, 5, 512, "asc"},
		{"large_topK_heap_alloc", 2000, 0, 600, "rand"},
	}

	var outBuf [640]int
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			scores := make([]float32, tc.n)
			for i := 0; i < tc.n; i++ {
				switch tc.mode {
				case "rand":
					scores[i] = rng.Float32()*100 - 10
				case "zero":
					scores[i] = 0
				case "quant":
					scores[i] = float32(rng.Intn(8))
				case "desc":
					scores[i] = float32(tc.n - i)
				case "asc":
					scores[i] = float32(i)
				}
			}
			want := referenceSelectTopKBlocks(scores, tc.offset, tc.topK)
			got := selectTopKBlocks(scores, tc.offset, tc.topK, outBuf[:0])
			if len(got) != len(want) {
				t.Fatalf("len mismatch: got=%d want=%d", len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("idx %d: got=%d want=%d", i, got[i], want[i])
				}
			}
		})
	}
}
