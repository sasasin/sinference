package engine

import "testing"

func TestIdxRawTailLifecycle(t *testing.T) {
	var rt idxRawTail
	for i := 0; i < 10; i++ {
		rt.Append([]float32{float32(i)})
	}
	if rt.Len() != 10 {
		t.Fatalf("len=%d want 10", rt.Len())
	}
	// Simulate speculative rollback from 10 -> 7 (block 0 [0..3] pooled, [4..6] tail)
	rt.Truncate(7)
	rt.PrunePooled(7, 4, true)
	if rt.Len() != 7 || rt.base != 4 || len(rt.rows) != 3 {
		t.Fatalf("after prune(7): len=%d base=%d rows=%d", rt.Len(), rt.base, len(rt.rows))
	}
	if rt.Get(3) != nil {
		t.Fatalf("expected pooled pos 3 to be nil")
	}
	for pos := 4; pos < 7; pos++ {
		v := rt.Get(pos)
		if len(v) != 1 || v[0] != float32(pos) {
			t.Fatalf("pos %d: got %v", pos, v)
		}
	}
	// Append pos 7 -> completes block 1 [4..7] -> prune(8) leaves 0 rows!
	rt.Append([]float32{7})
	rt.PrunePooled(8, 4, false)
	if rt.Len() != 8 || rt.base != 8 || len(rt.rows) != 0 {
		t.Fatalf("after prune(8): len=%d base=%d rows=%d", rt.Len(), rt.base, len(rt.rows))
	}
}
