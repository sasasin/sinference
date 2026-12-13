package engine

import "sort"

type qsaBlockScore struct {
	b int
	s float32
}

// selectTopKBlocks picks the topK highest-scoring block IDs from scores (corresponding to block IDs
// blockOffset..blockOffset+len(scores)-1) in O(N) time using a fixed-size min-heap, with exact tie-breaking
// matching descending score then ascending block ID, and returns them sorted in ascending block ID order.
func selectTopKBlocks(scores []float32, blockOffset, topK int, out []int) []int {
	n := len(scores)
	if n == 0 || topK <= 0 {
		return out[:0]
	}
	if topK >= n {
		out = out[:0]
		for i := 0; i < n; i++ {
			out = append(out, blockOffset+i)
		}
		return out
	}

	// Min-heap of size topK where heap[0] is the WORST block among the kept topK
	// (smallest score, or on equal score the largest block ID).
	var heapBuf [512]qsaBlockScore
	var h []qsaBlockScore
	if topK <= len(heapBuf) {
		h = heapBuf[:topK]
	} else {
		h = make([]qsaBlockScore, topK)
	}
	for i := 0; i < topK; i++ {
		h[i] = qsaBlockScore{b: blockOffset + i, s: scores[i]}
	}
	isWorse := func(a, b qsaBlockScore) bool {
		if a.s != b.s {
			return a.s < b.s
		}
		return a.b > b.b
	}
	siftDown := func(i int) {
		for {
			l := 2*i + 1
			if l >= topK {
				break
			}
			w := l
			if r := l + 1; r < topK && isWorse(h[r], h[l]) {
				w = r
			}
			if !isWorse(h[w], h[i]) {
				break
			}
			h[i], h[w] = h[w], h[i]
			i = w
		}
	}
	for i := topK/2 - 1; i >= 0; i-- {
		siftDown(i)
	}

	rootS := h[0].s
	rootB := h[0].b
	for i := topK; i < n; i++ {
		sc := scores[i]
		// Fast reject (~95%+ of blocks at 32K, ~99.8% at 1M)
		if sc < rootS {
			continue
		}
		blk := blockOffset + i
		if sc == rootS && blk > rootB {
			continue
		}
		h[0] = qsaBlockScore{b: blk, s: sc}
		siftDown(0)
		rootS = h[0].s
		rootB = h[0].b
	}

	out = out[:0]
	for i := 0; i < topK; i++ {
		out = append(out, h[i].b)
	}
	sort.Ints(out)
	return out
}
