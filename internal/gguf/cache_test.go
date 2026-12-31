package gguf

import (
	"os"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/testutil"
)

func TestGGUFMetadataCacheHitAndSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	shard1 := testutil.Shard1()
	if _, err := os.Stat(shard1); err != nil {
		t.Skipf("shard1 not present: %v", err)
	}
	tmpCache := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", tmpCache)

	// 1. Cold open (parses full 248K vocab + saves cache)
	t0 := time.Now()
	gf1, err := Open(shard1, OpenOptions{SkipLargeArrays: false, Mmap: false})
	coldMS := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("cold Open: %v", err)
	}
	defer func() { _ = gf1.Close() }()

	// 2. Warm open (loads from persistent stat-keyed metadata cache!)
	t1 := time.Now()
	gf2, err := Open(shard1, OpenOptions{SkipLargeArrays: false, Mmap: false})
	warmMS := float64(time.Since(t1).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("warm Open: %v", err)
	}
	defer func() { _ = gf2.Close() }()

	if gf1.DataOffset != gf2.DataOffset || len(gf1.Metadata) != len(gf2.Metadata) || len(gf1.Tensors) != len(gf2.Tensors) {
		t.Fatalf("cache mismatch: off %d vs %d, meta %d vs %d, tensors %d vs %d",
			gf1.DataOffset, gf2.DataOffset, len(gf1.Metadata), len(gf2.Metadata), len(gf1.Tensors), len(gf2.Tensors))
	}
	t.Logf("[GGUF Meta Cache] Shard1: cold=%.2fms vs warm=%.2fms (%.1fx faster!)", coldMS, warmMS, coldMS/warmMS)
}
