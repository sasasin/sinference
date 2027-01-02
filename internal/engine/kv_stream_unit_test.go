package engine

import (
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
)

func TestKVLayerStoreResetRetainsBaseSegment(t *testing.T) {
	const maxP = 32768
	const resP = 512 // resP*2 = 1024 < KVSysSegPages (8192)
	ks := &kvLayerStore{
		maxPages:    maxP,
		resPages:    resP,
		slotToPage:  make([]int32, resP),
		slotPinGen:  make([]uint32, resP),
		slotRef:     make([]uint8, resP),
		pageToSlot:  make([]int32, maxP),
		hPageToSlot: make([]int32, maxP),
		hSysDir:     make([]uint64, isa.KVSysMaxSegs*4),
		pinGen:      1,
	}

	// Single base segment must be retained across Reset even when resPages*2 < KVSysSegPages.
	ks.sysSegCount = 1
	ks.sysCapPages = isa.KVSysSegPages
	ks.sysSegs[0].bdaK = 0x1111
	ks.hSysDir[0] = 0x1111
	ks.Reset(nil)
	if ks.sysSegCount != 1 || ks.sysCapPages != isa.KVSysSegPages {
		t.Fatalf("single base segment dropped on Reset: segCount=%d capPages=%d", ks.sysSegCount, ks.sysCapPages)
	}
	if ks.sysSegs[0].bdaK != 0x1111 || ks.hSysDir[0] != 0x1111 {
		t.Fatalf("base segment directory entry corrupted on Reset: bdaK=0x%x dir0=0x%x", ks.sysSegs[0].bdaK, ks.hSysDir[0])
	}

	// Extra segments beyond keepSegs (1) must be released and zeroed in hSysDir.
	ks.sysSegCount = 3
	ks.sysCapPages = 3 * isa.KVSysSegPages
	for s := range 3 {
		ks.sysSegs[s].bdaK = uint64(0x1000 * (s + 1))
		for j := range 4 {
			ks.hSysDir[s*4+j] = uint64(0x1000*(s+1) + j)
		}
	}
	ks.Reset(nil)
	if ks.sysSegCount != 1 || ks.sysCapPages != isa.KVSysSegPages {
		t.Fatalf("expected trim to 1 segment on Reset, got segCount=%d capPages=%d", ks.sysSegCount, ks.sysCapPages)
	}
	if ks.hSysDir[0] != 0x1000 || ks.sysSegs[0].bdaK != 0x1000 {
		t.Fatalf("segment 0 lost after trim: bdaK=0x%x dir0=0x%x", ks.sysSegs[0].bdaK, ks.hSysDir[0])
	}
	for i := 4; i < 12; i++ {
		if ks.hSysDir[i] != 0 {
			t.Fatalf("expected hSysDir[%d]=0 after trim, got 0x%x", i, ks.hSysDir[i])
		}
	}
	if ks.sysSegs[1].bdaK != 0 || ks.sysSegs[2].bdaK != 0 {
		t.Fatalf("expected trimmed sysSegs to be zeroed, got %+v %+v", ks.sysSegs[1], ks.sysSegs[2])
	}
}
