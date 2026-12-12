package elastic

import (
	"testing"
	"time"
)

type fakeBackend struct {
	loaded          bool
	vramTotalMiB    uint64
	vramFreeMiB     uint64
	vramSegs        int
	vramFloorSegs   int
	vramMaxSegs     int
	ownRegionMiB    uint64
	ownRegionShed   bool
	ramAvailMiB     uint64
	ramLoadedSegs   int
	ramTotalSegs    int
	spillMiB        uint64
	unloadCalls     int
	lastUnloadWhy   string
	shrinkVRAMCalls int
	growVRAMCalls   int
	shedCalls       int
	shrinkRAMCalls  int
	growRAMCalls    int
}

func (f *fakeBackend) Snapshot() Snapshot {
	vMap := uint64(f.vramSegs) * SegmentMiB * (1 << 20)
	vFloor := uint64(f.vramFloorSegs) * SegmentMiB * (1 << 20)
	ownB := f.ownRegionMiB * (1 << 20)
	rMap := uint64(f.ramLoadedSegs) * SegmentMiB * (1 << 20)
	spB := f.spillMiB * (1 << 20)
	return Snapshot{
		Loaded:            f.loaded,
		VRAMTotalBytes:    f.vramTotalMiB << 20,
		VRAMFreeBytes:     f.vramFreeMiB << 20,
		VRAMMappedBytes:   vMap,
		VRAMFloorSegBytes: vFloor,
		VRAMMaxSegBytes:   uint64(f.vramMaxSegs) * SegmentMiB * (1 << 20),
		VRAMSegs:          f.vramSegs,
		VRAMMaxSegs:       f.vramMaxSegs,
		OwnRegionBytes:    ownB,
		OwnRegionShed:     f.ownRegionShed,
		AtVRAMFloor:       vMap <= vFloor && ownB == 0,
		RAMAvailBytes:     f.ramAvailMiB << 20,
		RAMMappedBytes:    rMap,
		RAMLoadedSegs:     f.ramLoadedSegs,
		RAMTotalSegs:      f.ramTotalSegs,
		SpillBytes:        spB,
		AtRAMFloor:        rMap == 0 && spB == 0,
		CanGrowVRAM:       f.vramSegs < f.vramMaxSegs,
		CanGrowRAM:        f.ramLoadedSegs < f.ramTotalSegs,
		Phase2RAMReady:    true,
	}
}

func (f *fakeBackend) ShrinkVRAM(segs int, _ uint64) (int, error) {
	f.shrinkVRAMCalls++
	can := f.vramSegs - f.vramFloorSegs
	if can <= 0 {
		return 0, nil
	}
	if segs > can {
		segs = can
	}
	f.vramSegs -= segs
	f.vramFreeMiB += uint64(segs) * SegmentMiB
	return segs, nil
}

func (f *fakeBackend) ShedOwnRegion() uint64 {
	f.shedCalls++
	freed := f.ownRegionMiB << 20
	f.vramFreeMiB += f.ownRegionMiB
	f.ownRegionMiB = 0
	f.ownRegionShed = true
	return freed
}

func (f *fakeBackend) GrowVRAMOne() (int, error) {
	f.growVRAMCalls++
	if f.vramSegs >= f.vramMaxSegs {
		return 0, nil
	}
	f.vramSegs++
	if f.vramFreeMiB >= SegmentMiB {
		f.vramFreeMiB -= SegmentMiB
	}
	if f.vramSegs >= f.vramMaxSegs {
		f.ownRegionShed = false
	}
	return 300, nil
}

func (f *fakeBackend) ShrinkRAM(segs int) int {
	f.shrinkRAMCalls++
	if segs > f.ramLoadedSegs {
		segs = f.ramLoadedSegs
	}
	f.ramLoadedSegs -= segs
	f.ramAvailMiB += uint64(segs) * SegmentMiB
	return segs
}

func (f *fakeBackend) GrowRAMOne() (int, error) {
	f.growRAMCalls++
	if f.ramLoadedSegs >= f.ramTotalSegs {
		return 0, nil
	}
	f.ramLoadedSegs++
	if f.ramAvailMiB >= SegmentMiB {
		f.ramAvailMiB -= SegmentMiB
	}
	return 300, nil
}

func (f *fakeBackend) UnloadForPressure(reason string) error {
	f.unloadCalls++
	f.lastUnloadWhy = reason
	f.loaded = false
	return nil
}

func TestThresholds(t *testing.T) {
	cases := []struct {
		keep, low, target, high uint64
	}{
		{0, 0, 0, 0},
		{1280, 1088, 1280, 2304},
		{4096, 3584, 4096, 5120},
		{512, 435, 512, 1536},
	}
	for _, tc := range cases {
		low, target, high := Thresholds(tc.keep)
		if low != tc.low || target != tc.target || high != tc.high {
			t.Fatalf("Thresholds(%d) = (%d,%d,%d), want (%d,%d,%d)", tc.keep, low, target, high, tc.low, tc.target, tc.high)
		}
	}
}

func TestHysteresisDwellQuietStepGapAndVRAMFirst(t *testing.T) {
	fb := &fakeBackend{
		loaded:        true,
		vramTotalMiB:  32768,
		vramFreeMiB:   800, // below low(1280)=1088
		vramSegs:      10,
		vramFloorSegs: 2,
		vramMaxSegs:   10,
		ownRegionMiB:  2048,
		ramAvailMiB:   8000,
		ramLoadedSegs: 8,
		ramTotalSegs:  10,
	}
	ctrl := NewController(Config{
		VRAMKeepMiB:       1280,
		SysRAMKeepMiB:     4096,
		PressureUnloadSec: 30,
	}, fb)

	t0 := time.Date(2026, 12, 12, 12, 0, 0, 0, time.UTC)

	// Dwell = 3s: ticks at 0s..2.5s must NOT shrink yet
	for ms := 0; ms < 3000; ms += 500 {
		if act := ctrl.Step(t0.Add(time.Duration(ms) * time.Millisecond)); act != ActionNone {
			t.Fatalf("t=%dms: unexpected action %s before 3s dwell", ms, act)
		}
	}
	// At t=3.0s: deficit = 1280 - 800 = 480 MiB -> shrinks 1 seg (512 MiB) -> free = 1312 MiB
	if act := ctrl.Step(t0.Add(3 * time.Second)); act != ActionShrinkVRAM {
		t.Fatalf("t=3.0s: got %s, want %s", act, ActionShrinkVRAM)
	}
	if fb.vramSegs != 9 || fb.vramFreeMiB != 1312 {
		t.Fatalf("after shrink: segs=%d free=%d", fb.vramSegs, fb.vramFreeMiB)
	}

	// Now release external GPU pressure -> free jumps to 6000 MiB (>= high=2304) AND RAM has 8000 MiB (>= high=5120)
	fb.vramFreeMiB = 6000
	// Quiet = 5s after shrink (t=3.0s .. t=7.9s): must NOT grow yet!
	for ms := 3500; ms < 8000; ms += 500 {
		if act := ctrl.Step(t0.Add(time.Duration(ms) * time.Millisecond)); act != ActionNone {
			t.Fatalf("t=%dms: unexpected grow %s during 5s quiet window", ms, act)
		}
	}
	// At t=8.0s: quiet elapsed (5s) AND high dwell elapsed (>=3s) -> MUST grow VRAM FIRST (not RAM!)
	if act := ctrl.Step(t0.Add(8 * time.Second)); act != ActionGrowVRAM {
		t.Fatalf("t=8.0s: got %s, want %s (VRAM-first!)", act, ActionGrowVRAM)
	}
	if fb.vramSegs != 10 || fb.ramLoadedSegs != 8 {
		t.Fatalf("after VRAM grow: vramSegs=%d ramLoaded=%d", fb.vramSegs, fb.ramLoadedSegs)
	}

	// At t=8.5s: within 1s step_gap -> no grow
	if act := ctrl.Step(t0.Add(8500 * time.Millisecond)); act != ActionNone {
		t.Fatalf("t=8.5s: got %s, want none (step_gap=1s)", act)
	}
	// At t=9.0s: VRAM is now full (10/10), step_gap elapsed -> NOW SysRAM grows 1 segment!
	if act := ctrl.Step(t0.Add(9 * time.Second)); act != ActionGrowRAM {
		t.Fatalf("t=9.0s: got %s, want %s", act, ActionGrowRAM)
	}
	if fb.ramLoadedSegs != 9 {
		t.Fatalf("after RAM grow: ramLoaded=%d, want 9", fb.ramLoadedSegs)
	}
}

func TestStage2OwnRegionShedAndPhase4PressureUnload(t *testing.T) {
	fb := &fakeBackend{
		loaded:        true,
		vramTotalMiB:  32768,
		vramFreeMiB:   200, // extreme pressure
		vramSegs:      3,
		vramFloorSegs: 2,
		vramMaxSegs:   10,
		ownRegionMiB:  512,
		ramAvailMiB:   16000,
		ramLoadedSegs: 4,
		ramTotalSegs:  4,
	}
	ctrl := NewController(Config{
		VRAMKeepMiB:       1280,
		SysRAMKeepMiB:     4096,
		PressureUnloadSec: 10,
	}, fb)

	t0 := time.Date(2026, 12, 12, 12, 0, 0, 0, time.UTC)
	ctrl.Step(t0)
	// After 3s dwell: shrinks 1 seg (3->2 floor, free=712) AND still <1280 -> immediately triggers Stage-2 own_region shed!
	act := ctrl.Step(t0.Add(3 * time.Second))
	if act != ActionShedOwnRegion {
		t.Fatalf("got %s, want %s", act, ActionShedOwnRegion)
	}
	if fb.vramSegs != 2 || fb.ownRegionMiB != 0 || !fb.ownRegionShed {
		t.Fatalf("expected floor+shed: segs=%d own=%d shed=%v", fb.vramSegs, fb.ownRegionMiB, fb.ownRegionShed)
	}
	// Free is now 200+512+512 = 1224 MiB (< 1280 keep) AND at_vram_floor == true!
	// Accumulate extreme pressure for 9.5s -> should NOT unload yet, pressure_reason == "vram"
	ctrl.Step(t0.Add(4 * time.Second))
	st := ctrl.Status(t0.Add(9 * time.Second))
	if !st.AtVRAMFloor || st.PressureReason != "vram" {
		t.Fatalf("unexpected pressure status: atFloor=%v reason=%q", st.AtVRAMFloor, st.PressureReason)
	}
	// Ease pressure briefly -> timer MUST reset immediately!
	fb.vramFreeMiB = 1500
	ctrl.Step(t0.Add(10 * time.Second))
	if st2 := ctrl.Status(t0.Add(10 * time.Second)); st2.PressureElapsedSec != 0 || st2.PressureReason != "" {
		t.Fatalf("pressure timer did not reset: elapsed=%.2f reason=%q", st2.PressureElapsedSec, st2.PressureReason)
	}

	// Re-apply extreme pressure at t=11s for 10s -> MUST fire Phase 4 early unload at t=21s!
	fb.vramFreeMiB = 600
	ctrl.Step(t0.Add(11 * time.Second))
	if act := ctrl.Step(t0.Add(20500 * time.Millisecond)); act != ActionNone {
		t.Fatalf("unloaded too early at 9.5s: %s", act)
	}
	if act := ctrl.Step(t0.Add(21 * time.Second)); act != ActionPressureUnload {
		t.Fatalf("at 10s extreme pressure: got %s, want %s", act, ActionPressureUnload)
	}
	// Status must be safe when unloaded and report cumulative count + reason
	stFinal := ctrl.Status(t0.Add(22 * time.Second))
	if stFinal.Loaded || stFinal.PressureUnloadCount != 1 || stFinal.LastUnloadReason != "vram" {
		t.Fatalf("unexpected post-unload status: %+v", stFinal)
	}
}

func TestManualReserveOverride(t *testing.T) {
	fb := &fakeBackend{
		loaded:        true,
		vramTotalMiB:  32768,
		vramFreeMiB:   2000,
		vramSegs:      10,
		vramFloorSegs: 2,
		vramMaxSegs:   10,
	}
	ctrl := NewController(Config{VRAMKeepMiB: 1280}, fb)
	if eff := ctrl.SetManualReserve(3072); eff != 3072 {
		t.Fatalf("effective keep = %d, want 3072", eff)
	}
	if act := ctrl.ApplyManualReserveNow(time.Now()); act != ActionShrinkVRAM {
		t.Fatalf("manual reserve apply got %s, want shrink_vram", act)
	}
	if fb.vramFreeMiB < 3072 {
		t.Fatalf("expected vramFree >= 3072, got %d", fb.vramFreeMiB)
	}
	// Clearing manual reserve reverts effective_keep back to auto 1280
	if eff := ctrl.SetManualReserve(0); eff != 1280 {
		t.Fatalf("effective keep after clear = %d, want 1280", eff)
	}
}
