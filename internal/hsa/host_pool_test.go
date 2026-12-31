package hsa

import (
	"testing"
	"unsafe"
)

func TestAlignHostPoolPage(t *testing.T) {
	cases := []struct {
		in   uint64
		want uint64
	}{
		{0, 4096},
		{1, 4096},
		{4096, 4096},
		{4097, 8192},
		{32768, 32768},
		{34078720, 34078720},
	}
	for _, tc := range cases {
		if got := alignHostPoolPage(tc.in); got != tc.want {
			t.Errorf("alignHostPoolPage(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestHostPoolCacheReuseLimitsAndIsolation(t *testing.T) {
	cache := newHostPoolCache(8192, 16384)
	var b1, b2, b3 [4096]byte
	p1 := unsafe.Pointer(&b1[0])
	p2 := unsafe.Pointer(&b2[0])
	p3 := unsafe.Pointer(&b3[0])

	// VRAM and LockedHost are never pooled.
	if cache.put(BufVRAM, p1, 4096) || cache.put(BufVRAMExec, p1, 4096) || cache.put(BufLockedHost, p1, 4096) {
		t.Fatal("non-host buffer kinds must not be cached")
	}

	// Oversized entry rejected.
	if cache.put(BufHostFine, p1, 16384) {
		t.Fatal("entry exceeding maxEntry must be rejected")
	}

	// Kind separation: HostFine vs Kernarg.
	if !cache.put(BufHostFine, p1, 4096) {
		t.Fatal("expected first HostFine put to succeed")
	}
	if _, ok := cache.take(BufKernarg, 4096); ok {
		t.Fatal("HostFine entry must not satisfy Kernarg take")
	}
	if !cache.put(BufKernarg, p2, 8192) {
		t.Fatal("expected Kernarg put to succeed within total budget")
	}

	// Total budget check (4096 + 8192 = 12288; adding 8192 exceeds 16384).
	if cache.put(BufHostFine, p3, 8192) {
		t.Fatal("put exceeding maxTotal must be rejected")
	}

	// LIFO take frees budget and returns the exact pointer.
	got, ok := cache.take(BufHostFine, 4096)
	if !ok || got != p1 {
		t.Fatalf("take(HostFine, 4096) = (%p, %v), want (%p, true)", got, ok, p1)
	}
	if !cache.put(BufHostFine, p3, 8192) {
		t.Fatal("expected put to succeed after budget was freed")
	}
}

func TestKernargArenaBorrowedFreeLeavesInitialChunkAlive(t *testing.T) {
	var slab [4096]byte
	base := unsafe.Pointer(&slab[0])
	arena := newKernargArenaBorrowed(nil, base, 0x1000, uint64(len(slab)), 4096)
	p, va, err := arena.Alloc(128)
	if err != nil {
		t.Fatalf("Alloc(128): %v", err)
	}
	if p != base || va != 0x1000 {
		t.Fatalf("Alloc(128) = (%p, 0x%x), want (%p, 0x1000)", p, va, base)
	}
	if len(arena.owned) != 0 {
		t.Fatalf("borrowed initial chunk must not be in owned slice, got %d", len(arena.owned))
	}
	// Free must not attempt to call C hsa_rt_free on the borrowed Go stack/heap slice.
	arena.Free()
	if arena.chunks != nil || arena.owned != nil {
		t.Fatal("expected arena slices to be nil after Free")
	}
}
