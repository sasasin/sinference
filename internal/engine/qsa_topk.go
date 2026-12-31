package engine

import "sort"

type qsaBlockScore struct {
	b int
	s float32
}

func qsaBlockWorse(a, b qsaBlockScore) bool {
	if a.s != b.s {
		return a.s < b.s
	}
	return a.b > b.b
}

func qsaHeapSiftDown(h []qsaBlockScore, i int) {
	topK := len(h)
	for {
		l := 2*i + 1
		if l >= topK {
			return
		}
		w := l
		if r := l + 1; r < topK && qsaBlockWorse(h[r], h[l]) {
			w = r
		}
		if !qsaBlockWorse(h[w], h[i]) {
			return
		}
		h[i], h[w] = h[w], h[i]
		i = w
	}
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
		for i := range n {
			out = append(out, blockOffset+i)
		}
		return out
	}

	var heapBuf [512]qsaBlockScore
	var h []qsaBlockScore
	if topK <= len(heapBuf) {
		h = heapBuf[:topK]
	} else {
		h = make([]qsaBlockScore, topK)
	}
	for i := range topK {
		h[i] = qsaBlockScore{b: blockOffset + i, s: scores[i]}
	}
	for i := topK/2 - 1; i >= 0; i-- {
		qsaHeapSiftDown(h, i)
	}
	rootS, rootB := h[0].s, h[0].b
	for i := topK; i < n; i++ {
		sc := scores[i]
		if sc < rootS {
			continue
		}
		blk := blockOffset + i
		if sc == rootS && blk > rootB {
			continue
		}
		h[0] = qsaBlockScore{b: blk, s: sc}
		qsaHeapSiftDown(h, 0)
		rootS, rootB = h[0].s, h[0].b
	}
	out = out[:0]
	for i := range topK {
		out = append(out, h[i].b)
	}
	sort.Ints(out)
	return out
}
