package engine

import (
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

func readProcessRSSBytes() uint64 {
	b, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(b))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return pages * uint64(os.Getpagesize())
}

func TestPhase6ElasticVRAMSpillCompactionAndRAMGrow(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 Phase 6 elastic gate in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	eng, err := Load(Options{
		Shard1Path:          testShard1,
		Shard2Path:          testShard2,
		PLEPath:             testPLE,
		ProfilePath:         testProfile,
		KeepVRAMMiB:         2048,
		MaxVRAMSegments:     10,   // 5 GiB Tier 1 VRAM
		ElasticVRAMFloorMiB: 1024, // 2 x 512 MiB floor
		CopyRAMExperts:      true, // Tier 2 512 MiB mmap complement pool
		KVResidentCells:     4096,
		DisableSpeculative:  true,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	// Wait for Phase 2 background RAM load so Tier 2 segments are populated before testing shrink/grow.
	eng.WaitPhase2RAM()

	// Helper to run greedy inference and assert accurate output
	checkInfer := func(label string, promptText string, wantSub string) {
		t.Helper()
		p := tokenizer.FormatChatPrompt("", promptText, false)
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: eng.Tokenizer.Encode(p, true),
			MaxTokens:    16,
			Sampling:     SamplingParams{Temperature: 0},
		})
		if err != nil {
			t.Fatalf("%s Generate failed: %v", label, err)
		}
		out := eng.Tokenizer.Decode(res.Tokens, true)
		t.Logf("[%s] output=%q (prefill=%.1fms decode=%.1fms)", label, out, res.PrefillMS, res.DecodeMS)
		if !strings.Contains(out, wantSub) {
			t.Fatalf("[%s] expected %q in output, got %q", label, wantSub, out)
		}
	}

	// Trigger a Prefill (>= MinPrefillTokens=64) so Prefill own_region Workspace + ReBAR ring are allocated!
	longPrompt := "Please read the following short geography context carefully and answer concisely in one sentence without extra preamble. Context: Japan is an island country in East Asia located in the northwest Pacific Ocean, known for its rich history, modern technology, high-speed rail network, and diverse cuisine across Hokkaido, Honshu, Shikoku, and Kyushu. Question: What is the capital city of Japan?"
	checkInfer("baseline-prefill", longPrompt, "Tokyo")

	snap0 := eng.ElasticSnapshot()
	_, vramUsed0, _, hasSys0 := ReadSysfsVRAM()
	t.Logf("Baseline: vramSegs=%d/%d ownRegion=%dMiB ramSegs=%d/%d spillSegs=%d atVRAMFloor=%v sysfsUsed=%dMiB",
		snap0.VRAMSegs, snap0.VRAMMaxSegs, snap0.OwnRegionBytes>>20,
		snap0.RAMLoadedSegs, snap0.RAMTotalSegs, snap0.SpillSegs, snap0.AtVRAMFloor, vramUsed0>>20)
	if snap0.VRAMSegs != 10 || snap0.OwnRegionBytes == 0 || snap0.AtVRAMFloor {
		t.Fatalf("unexpected baseline snapshot: %+v", snap0)
	}

	// --- 1. Tier 1 VRAM Shrink (10 -> 6 segs = -2 GiB) with D2H Unpinned 4 KiB Spill ---
	tShrink := time.Now()
	shrunk, spilled, ssdDrop, err := eng.ShrinkVRAMSegments(4, 2048)
	shrinkMS := float64(time.Since(tShrink).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("ShrinkVRAMSegments: %v", err)
	}
	snap1 := eng.ElasticSnapshot()
	_, vramUsed1, _, _ := ReadSysfsVRAM()
	t.Logf("VRAM Shrink -4 segs (-2 GiB) in %.1f ms (%.1f ms/seg): shrunk=%d spilled=%d ssdDrop=%d | spillSegs=%d spillMiB=%d sysfsDelta=%dMiB",
		shrinkMS, shrinkMS/4.0, shrunk, spilled, ssdDrop, snap1.SpillSegs, snap1.SpillBytes>>20, int64(vramUsed1>>20)-int64(vramUsed0>>20))
	if shrunk != 4 || snap1.VRAMSegs != 6 || snap1.SpillSegs != 4 || spilled == 0 || ssdDrop != 0 {
		t.Fatalf("unexpected post-shrink state: shrunk=%d spilled=%d ssdDrop=%d snap=%+v", shrunk, spilled, ssdDrop, snap1)
	}
	if hasSys0 && vramUsed0 > vramUsed1 && (vramUsed0-vramUsed1) < (1500<<20) {
		t.Fatalf("expected sysfs VRAM drop >= 1500 MiB after -2 GiB shrink, got %d MiB", (vramUsed0-vramUsed1)>>20)
	}
	// Inference MUST remain exact while hottest evicted experts reside in unpinned 4 KiB Spill RAM!
	checkInfer("after-vram-shrink-spill", "What is the capital of Japan? One word.", "Tokyo")

	// --- 2. Shrink to VRAM floor (6 -> 2 segs) + Stage-2 own_region Shed ---
	shrunk2, _, _, err := eng.ShrinkVRAMSegments(10, 2048) // requests 10, must stop cleanly at floor=2!
	if err != nil {
		t.Fatalf("ShrinkVRAMSegments to floor: %v", err)
	}
	if shrunk2 != 4 {
		t.Fatalf("expected shrink to stop at floor (shrunk=4), got %d", shrunk2)
	}
	snapPreShed := eng.ElasticSnapshot()
	if snapPreShed.AtVRAMFloor {
		t.Fatalf("at_vram_floor MUST be false while own_region_bytes=%d > 0", snapPreShed.OwnRegionBytes)
	}
	freedOwn := eng.ShedPrefillWorkspace()
	snapFloor := eng.ElasticSnapshot()
	t.Logf("At VRAM floor + Stage-2 own_region shed: vramSegs=%d freedOwn=%dMiB ownRegion=%d atVRAMFloor=%v spillSegs=%d",
		snapFloor.VRAMSegs, freedOwn>>20, snapFloor.OwnRegionBytes, snapFloor.AtVRAMFloor, snapFloor.SpillSegs)
	if freedOwn == 0 || !snapFloor.AtVRAMFloor || !snapFloor.OwnRegionShed || snapFloor.VRAMSegs != 2 {
		t.Fatalf("unexpected floor+shed state: freed=%d snap=%+v", freedOwn, snapFloor)
	}
	checkInfer("at-vram-floor-shed", "What is the capital of France? One word.", "Paris")

	// --- 3. Simulate fragmented spill (< 50% survival) & verify Auto-Compaction + VRAM Grow ---
	// Promote 1 segment -> verify H2D recovery speed & ownRegionShed stays true until full recovery
	tGrow1 := time.Now()
	restored1, comp1, rec1, err := eng.GrowVRAMOneSegment()
	grow1MS := float64(time.Since(tGrow1).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("GrowVRAMOneSegment #1: %v", err)
	}
	t.Logf("VRAM Grow +1 seg (from Spill RAM) in %.1f ms: restored=%d compacted=%d reclaimed=%dMiB",
		grow1MS, restored1, comp1, rec1>>20)
	if restored1 == 0 {
		t.Fatalf("expected restored > 0")
	}

	// Artificially scatter-promote 60% of experts across 2 spill segments (mimicking Adaptive Swap fragmentation
	// during shrink per Spec 7.3) and verify CompactSpillSegments() packs survivors & reclaims > 50% RAM!
	eng.mu.Lock()
	var fragTargets []int
	for id, sp := range eng.spillSegs {
		if sp.LiveCount > 10 {
			fragTargets = append(fragTargets, id)
			if len(fragTargets) == 2 {
				break
			}
		}
	}
	demotedToTest := 0
	eng.locMu.Lock()
	for _, id := range fragTargets {
		sp := eng.spillSegs[id]
		dropTarget := (sp.LiveCount * 7) / 10 // leave 30% survivors (< 50% threshold!)
		dropped := 0
		for flat := range eng.expertLocs {
			loc := &eng.expertLocs[flat]
			if loc.Tier == TierSpill && loc.SegIdx == id {
				l := flat / eng.Cfg.ExpertCount
				eid := uint64(flat % eng.Cfg.ExpertCount)
				pG, pU, pD := eng.shard2ExpertPtrs(l, eid)
				loc.Tier = TierSSD
				loc.SegIdx = -1
				loc.PtrGate, loc.PtrUp, loc.PtrDown = pG, pU, pD
				dropped++
				demotedToTest++
				if dropped >= dropTarget {
					break
				}
			}
		}
	}
	eng.locMu.Unlock()
	eng.mu.Unlock()

	if len(fragTargets) == 2 && demotedToTest > 0 {
		compSegs, recBytes, err := eng.CompactSpillSegments()
		if err != nil {
			t.Fatalf("CompactSpillSegments: %v", err)
		}
		t.Logf("Auto-Compaction (<50%% survival on 2 fragmented segs): compactedSegs=%d reclaimed=%dMiB", compSegs, recBytes>>20)
		if compSegs < 2 || recBytes < (400<<20) {
			t.Fatalf("expected compaction of 2 fragmented segs reclaiming >=400 MiB, got segs=%d rec=%dMiB", compSegs, recBytes>>20)
		}
	}

	// Grow remaining VRAM segments back to full (10/10) -> MUST re-arm ownRegionShed = false!
	for i := range 10 {
		if eng.ElasticSnapshot().VRAMSegs >= 10 {
			break
		}
		if _, _, _, err := eng.GrowVRAMOneSegment(); err != nil {
			t.Fatalf("GrowVRAMOneSegment loop %d: %v", i, err)
		}
	}
	snapRegrown := eng.ElasticSnapshot()
	t.Logf("After full VRAM recovery: vramSegs=%d/%d ownRegionShed=%v spillSegs=%d spillCompactions=%d spillReclaimed=%dMiB",
		snapRegrown.VRAMSegs, snapRegrown.VRAMMaxSegs, snapRegrown.OwnRegionShed,
		snapRegrown.SpillSegs, snapRegrown.SpillCompactions, snapRegrown.SpillReclaimedBytes>>20)
	if snapRegrown.VRAMSegs != 10 || snapRegrown.OwnRegionShed {
		t.Fatalf("expected full VRAM recovery & own_region re-armed, got %+v", snapRegrown)
	}
	checkInfer("after-full-vram-grow", "What is the capital of Japan? One word.", "Tokyo")

	// --- 4. Tier 2 SysRAM Shrink (munmap -> Tier 3 SSD) & O_DIRECT FASTLOAD GrowRAMOneSegment ---
	rssBefore := readProcessRSSBytes()
	ramLoadedBefore := snapRegrown.RAMLoadedSegs
	if ramLoadedBefore >= 4 {
		tRAMShrink := time.Now()
		rShrunk, rFreed := eng.ShrinkRAMSegments(4)
		ramShrinkMS := float64(time.Since(tRAMShrink).Microseconds()) / 1000.0
		rssAfterShrink := readProcessRSSBytes()
		snapRAMShrink := eng.ElasticSnapshot()
		t.Logf("SysRAM Shrink -4 segs (-2 GiB) in %.1f ms: shrunk=%d freed=%dMiB | RSS delta=%dMiB ramLoaded=%d->%d ssdExperts=%d",
			ramShrinkMS, rShrunk, rFreed>>20, int64(rssAfterShrink>>20)-int64(rssBefore>>20),
			ramLoadedBefore, snapRAMShrink.RAMLoadedSegs, snapRAMShrink.SSDExperts)
		if rShrunk != 4 || snapRAMShrink.RAMLoadedSegs != ramLoadedBefore-4 {
			t.Fatalf("unexpected RAM shrink: shrunk=%d loaded=%d", rShrunk, snapRAMShrink.RAMLoadedSegs)
		}
		if rssBefore > rssAfterShrink && (rssBefore-rssAfterShrink) < (1500<<20) {
			t.Fatalf("expected RSS drop >= 1500 MiB after -2 GiB munmap, got %d MiB", (rssBefore-rssAfterShrink)>>20)
		}
		// Inference MUST work cleanly with shrunk experts falling back to Tier 3 SSD!
		checkInfer("after-ram-shrink-ssd", "What is the capital of Germany? One word.", "Berlin")

		// Grow 2 segments back via parallel O_DIRECT FASTLOAD
		tRAMGrow := time.Now()
		loaded1, err := eng.GrowRAMOneSegment()
		if err != nil {
			t.Fatalf("GrowRAMOneSegment #1: %v", err)
		}
		loaded2, err := eng.GrowRAMOneSegment()
		if err != nil {
			t.Fatalf("GrowRAMOneSegment #2: %v", err)
		}
		ramGrowMS := float64(time.Since(tRAMGrow).Microseconds()) / 1000.0
		snapRAMGrow := eng.ElasticSnapshot()
		t.Logf("SysRAM O_DIRECT Grow +2 segs in %.1f ms (%.1f ms/seg): loaded=%d+%d ramLoaded=%d",
			ramGrowMS, ramGrowMS/2.0, loaded1, loaded2, snapRAMGrow.RAMLoadedSegs)
		if snapRAMGrow.RAMLoadedSegs != ramLoadedBefore-2 || loaded1 == 0 || loaded2 == 0 {
			t.Fatalf("unexpected RAM grow state: loaded=%d,%d snap=%+v", loaded1, loaded2, snapRAMGrow)
		}
		checkInfer("after-ram-grow", "What is the capital of Japan? One word.", "Tokyo")
	}
}
