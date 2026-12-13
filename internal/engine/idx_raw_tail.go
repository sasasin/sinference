package engine

// idxRawTail stores ONLY the unpooled trailing raw QSA Block Indexer K vectors
// (plus any tentative speculative tokens before CommitBatch), discarding pooled
// past rows so Go heap stays O(1) (~1.5 KB/layer) even at 1M context length.
type idxRawTail struct {
	base int         // logical token index of rows[0]
	rows [][]float32 // logical indices [base .. base+len(rows)-1]
}

func (rt *idxRawTail) Len() int {
	return rt.base + len(rt.rows)
}

func (rt *idxRawTail) Reset() {
	clear(rt.rows)
	rt.rows = rt.rows[:0]
	rt.base = 0
}

func (rt *idxRawTail) ResetAt(basePos int) {
	clear(rt.rows)
	rt.rows = rt.rows[:0]
	if basePos < 0 {
		basePos = 0
	}
	rt.base = basePos
}

func (rt *idxRawTail) Append(row []float32) {
	rt.rows = append(rt.rows, row)
}

func (rt *idxRawTail) Get(pos int) []float32 {
	if pos < rt.base || pos >= rt.base+len(rt.rows) {
		return nil
	}
	return rt.rows[pos-rt.base]
}

// Set writes row at logical index pos, extending with nil slots if needed.
// If pos < rt.base (should only happen after rollback), resets base to pos.
func (rt *idxRawTail) Set(pos int, row []float32) {
	if pos < 0 {
		return
	}
	if len(rt.rows) == 0 && rt.base == 0 && pos > 0 {
		rt.base = pos
	}
	if pos < rt.base {
		rt.ResetAt(pos)
	}
	rel := pos - rt.base
	if rel < len(rt.rows) {
		rt.rows[rel] = row
		return
	}
	for len(rt.rows) < rel {
		rt.rows = append(rt.rows, nil)
	}
	rt.rows = append(rt.rows, row)
}

// Truncate truncates logical length to newLen (used by CommitBatch and Rollback).
func (rt *idxRawTail) Truncate(newLen int) {
	if newLen < 0 {
		newLen = 0
	}
	if newLen <= rt.base {
		clear(rt.rows)
		rt.rows = rt.rows[:0]
		rt.base = newLen
		return
	}
	keep := newLen - rt.base
	if keep < len(rt.rows) {
		clear(rt.rows[keep:])
		rt.rows = rt.rows[:keep]
	}
}

// PrunePooled discards all rows strictly below (committedNKV / compressRatio) * compressRatio
// that have already been mean-pooled into idxPooled, optionally detaching surviving tail slices
// from any large chunk slab so GC reclaims the slab immediately.
func (rt *idxRawTail) PrunePooled(committedNKV, compressRatio int, detach bool) {
	if compressRatio <= 0 || committedNKV <= 0 {
		return
	}
	keepFrom := (committedNKV / compressRatio) * compressRatio
	if keepFrom <= rt.base {
		return
	}
	drop := keepFrom - rt.base
	if drop >= len(rt.rows) {
		clear(rt.rows)
		rt.rows = rt.rows[:0]
		rt.base = keepFrom
		return
	}
	rem := len(rt.rows) - drop
	for i := 0; i < rem; i++ {
		row := rt.rows[drop+i]
		if detach && row != nil {
			cp := make([]float32, len(row))
			copy(cp, row)
			row = cp
		}
		rt.rows[i] = row
	}
	clear(rt.rows[rem:])
	rt.rows = rt.rows[:rem]
	rt.base = keepFrom
}
