package engine

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
)

func TestDropOldestCheckpointPriorityOrder(t *testing.T) {
	eng := &Engine{}
	st := &SessionState{
		checkpoints: []*PrefixCheckpoint{
			{Pos: DefaultCheckpointInterval, gpuSlab: nil},       // 16K-aligned
			{Pos: DefaultCheckpointInterval + 500, gpuSlab: nil}, // non-aligned turn checkpoint (should evict first!)
			{Pos: 2 * DefaultCheckpointInterval, gpuSlab: nil},   // 32K-aligned
		},
	}
	// Fake non-empty slices via heap bytes just to measure order (Close checks len>0 -> syscall.Munmap,
	// so keep gpuSlab nil to avoid unmapping Go heap memory in unit test).
	eng.dropOldestCheckpoint(st)
	if len(st.checkpoints) != 2 || st.checkpoints[0].Pos != DefaultCheckpointInterval || st.checkpoints[1].Pos != 2*DefaultCheckpointInterval {
		t.Fatalf("expected non-aligned checkpoint evicted first, got %+v", st.checkpoints)
	}
	eng.dropOldestCheckpoint(st)
	if len(st.checkpoints) != 1 || st.checkpoints[0].Pos != 2*DefaultCheckpointInterval {
		t.Fatalf("expected oldest aligned checkpoint evicted second, got %+v", st.checkpoints)
	}
	eng.dropOldestCheckpoint(st)
	if len(st.checkpoints) != 0 {
		t.Fatalf("expected all checkpoints evicted, got %d", len(st.checkpoints))
	}
}

func TestEstimateQSAScoreBytes(t *testing.T) {
	v32k, s32k := prefill.EstimateQSAScoreBytes(8192)
	v256k, s256k := prefill.EstimateQSAScoreBytes(65536)
	v1m, s1m := prefill.EstimateQSAScoreBytes(262144)
	if v32k == 0 || s32k == 0 || v256k <= v32k || s256k <= s32k || v1m <= v256k || s1m <= s256k {
		t.Fatalf("unexpected QSA score byte estimates: 32K=(%d,%d) 256K=(%d,%d) 1M=(%d,%d)",
			v32k, s32k, v256k, s256k, v1m, s1m)
	}
	t.Logf("QSA score estimates: 32K=(VRAM %d MiB, Sys %d MiB), 256K=(VRAM %d MiB, Sys %d MiB), 1M=(VRAM %d MiB, Sys %d MiB)",
		v32k>>20, s32k>>20, v256k>>20, s256k>>20, v1m>>20, s1m>>20)
}

func TestSaveExpertProfileCreatesParentDir(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nested", "dir", "expert-profile.bin")
	entries := []ExpertProfileEntry{
		{Layer: 1, Expert: 1},
		{Layer: 0, Expert: 1},
		{Layer: 1, Expert: 0},
		{Layer: 0, Expert: 0},
	}
	if err := SaveExpertProfile(path, entries, 2, 2); err != nil {
		t.Fatalf("SaveExpertProfile: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("expected profile file at %s: %v", path, err)
	}
	loaded, err := LoadExpertProfile(path, 2, 2)
	if err != nil {
		t.Fatalf("LoadExpertProfile: %v", err)
	}
	if len(loaded) != len(entries) {
		t.Fatalf("len mismatch: got %d want %d", len(loaded), len(entries))
	}
	for i := range entries {
		if loaded[i] != entries[i] {
			t.Fatalf("entry[%d] mismatch: got %+v want %+v", i, loaded[i], entries[i])
		}
	}
}
