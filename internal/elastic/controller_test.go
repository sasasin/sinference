package elastic

import (
	"bytes"
	"log"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/diag"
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
	vramExperts     int
	ramExperts      int
	spillExperts    int
	ssdExperts      int
	dropToSSDOnVRAM bool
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
		VRAMExperts:       f.vramExperts,
		RAMExperts:        f.ramExperts,
		SpillExperts:      f.spillExperts,
		SSDExperts:        f.ssdExperts,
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
	movedExp := segs * 300
	if f.vramExperts >= movedExp {
		f.vramExperts -= movedExp
		if f.dropToSSDOnVRAM {
			f.ssdExperts += movedExp
		} else {
			f.spillExperts += movedExp
		}
	}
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
	if f.spillExperts >= 300 {
		f.spillExperts -= 300
		f.vramExperts += 300
	} else if f.ssdExperts >= 300 {
		f.ssdExperts -= 300
		f.vramExperts += 300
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

func TestElasticEventLogsOnlyOnMovementAndPressureUnload(t *testing.T) {
	var buf bytes.Buffer
	origOut := log.Writer()
	origFlags := log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() {
		log.SetOutput(origOut)
		log.SetFlags(origFlags)
	}()

	// Default (diag.None) or unrelated category (diag.Req) must emit NO [elastic] logs.
	prevDiag := diag.Set(diag.Req)
	defer diag.Set(prevDiag)
	fbMuted := &fakeBackend{
		loaded:        true,
		vramTotalMiB:  32768,
		vramFreeMiB:   800,
		vramSegs:      10,
		vramFloorSegs: 2,
		vramMaxSegs:   10,
	}
	ctrlMuted := NewController(Config{VRAMKeepMiB: 1280}, fbMuted)
	tMuted := time.Date(2026, 12, 19, 11, 0, 0, 0, time.UTC)
	ctrlMuted.Step(tMuted)
	if act := ctrlMuted.Step(tMuted.Add(3 * time.Second)); act != ActionShrinkVRAM {
		t.Fatalf("muted shrink got %s, want %s", act, ActionShrinkVRAM)
	}
	if buf.Len() != 0 {
		t.Fatalf("expected no [elastic] log when diag=req, got %q", buf.String())
	}

	diag.Set(diag.Elastic)

	fb := &fakeBackend{
		loaded:        true,
		vramTotalMiB:  32768,
		vramFreeMiB:   800,
		vramSegs:      10,
		vramFloorSegs: 2,
		vramMaxSegs:   10,
		ownRegionMiB:  512,
		ramAvailMiB:   8000,
		ramLoadedSegs: 8,
		ramTotalSegs:  10,
		vramExperts:   3000,
		ramExperts:    2400,
		ssdExperts:    600,
	}
	ctrl := NewController(Config{
		VRAMKeepMiB:       1280,
		SysRAMKeepMiB:     4096,
		PressureUnloadSec: 10,
	}, fb)

	t0 := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)

	// Dwell ticks before 3s: no movement -> must emit NO logs.
	for ms := 0; ms < 3000; ms += 500 {
		if act := ctrl.Step(t0.Add(time.Duration(ms) * time.Millisecond)); act != ActionNone {
			t.Fatalf("t=%dms: unexpected action %s", ms, act)
		}
	}
	if buf.Len() != 0 {
		t.Fatalf("expected no log output on idle dwell ticks, got %q", buf.String())
	}

	// 1. Auto VRAM shrink (VRAM -> SysRAM)
	if act := ctrl.Step(t0.Add(3 * time.Second)); act != ActionShrinkVRAM {
		t.Fatalf("got %s, want %s", act, ActionShrinkVRAM)
	}
	line := strings.TrimSpace(buf.String())
	for _, want := range []string{
		"[elastic] event=move",
		"dir=vram->sysram",
		"action=shrink_vram",
		"trigger=auto",
		"segs=1",
		"vram_free_mib=800->1312",
		"vram_keep_mib=1280",
		"vram_segs=10->9/10",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("shrink_vram log missing %q:\n%s", want, line)
		}
	}
	buf.Reset()

	// 2. Auto SysRAM shrink (SysRAM -> Storage)
	fb.ramAvailMiB = 3000 // below low(4096)=3584
	ctrl.Step(t0.Add(4 * time.Second))
	if buf.Len() != 0 {
		t.Fatalf("expected no log during ram dwell, got %q", buf.String())
	}
	if act := ctrl.Step(t0.Add(7 * time.Second)); act != ActionShrinkRAM {
		t.Fatalf("got %s, want %s", act, ActionShrinkRAM)
	}
	line = strings.TrimSpace(buf.String())
	for _, want := range []string{
		"[elastic] event=move",
		"dir=sysram->storage",
		"action=shrink_ram",
		"trigger=auto",
		"segs=3",
		"ram_avail_mib=3000->4536",
		"sysram_keep_mib=4096",
		"ram_segs=8->5/10",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("shrink_ram log missing %q:\n%s", want, line)
		}
	}
	buf.Reset()

	// 3. Auto VRAM grow (SysRAM -> VRAM) after quiet(5s) + dwell(3s)
	fb.vramFreeMiB = 6000
	fb.ramAvailMiB = 9000
	ctrl.Step(t0.Add(8 * time.Second)) // starts vramHighSince & ramHighSince
	if buf.Len() != 0 {
		t.Fatalf("expected no log during quiet window, got %q", buf.String())
	}
	if act := ctrl.Step(t0.Add(12 * time.Second)); act != ActionGrowVRAM {
		t.Fatalf("got %s, want %s", act, ActionGrowVRAM)
	}
	line = strings.TrimSpace(buf.String())
	for _, want := range []string{
		"[elastic] event=move",
		"dir=sysram->vram",
		"action=grow_vram",
		"trigger=auto",
		"segs=1",
		"restored_experts=300",
		"vram_segs=9->10/10",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("grow_vram log missing %q:\n%s", want, line)
		}
	}
	buf.Reset()

	// 4. Auto SysRAM grow (Storage -> SysRAM) after step_gap(1s)
	if act := ctrl.Step(t0.Add(13 * time.Second)); act != ActionGrowRAM {
		t.Fatalf("got %s, want %s", act, ActionGrowRAM)
	}
	line = strings.TrimSpace(buf.String())
	for _, want := range []string{
		"[elastic] event=move",
		"dir=storage->sysram",
		"action=grow_ram",
		"trigger=auto",
		"segs=1",
		"loaded_experts=300",
		"ram_segs=5->6/10",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("grow_ram log missing %q:\n%s", want, line)
		}
	}
	buf.Reset()

	// 5. Manual reserve shrink to floor + own_region shed + pressure unload
	fb.vramSegs = 3
	fb.vramFreeMiB = 200
	fb.dropToSSDOnVRAM = true
	ctrl.SetManualReserve(2048)
	if act := ctrl.ApplyManualReserveNow(t0.Add(14 * time.Second)); act != ActionShedOwnRegion {
		t.Fatalf("manual reserve got %s, want %s", act, ActionShedOwnRegion)
	}
	out := buf.String()
	for _, want := range []string{
		"[elastic] event=move dir=vram->storage action=shrink_vram trigger=manual_reserve",
		"[elastic] event=shed action=shed_own_region trigger=manual_reserve freed_mib=512",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("manual shrink+shed logs missing %q:\n%s", want, out)
		}
	}
	buf.Reset()

	// 6. Extreme pressure unload after 10s at floor
	fb.vramFreeMiB = 600
	ctrl.Step(t0.Add(15 * time.Second))
	if buf.Len() != 0 {
		t.Fatalf("expected no log before pressure timeout, got %q", buf.String())
	}
	if act := ctrl.Step(t0.Add(25 * time.Second)); act != ActionPressureUnload {
		t.Fatalf("got %s, want %s", act, ActionPressureUnload)
	}
	line = strings.TrimSpace(buf.String())
	for _, want := range []string{
		"[elastic] event=pressure_unload",
		"reason=vram",
		"pressure_s=10.0",
		"threshold_s=10",
		"vram_keep_mib=2048",
		"unload_count=1",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("pressure_unload log missing %q:\n%s", want, line)
		}
	}
}

type fakePLEBackend struct {
	fakeBackend
	pleSlabs       int
	pleMaxSlabs    int
	canGrowPLE     bool
	shrinkPLECalls int
	growPLECalls   int
}

func (f *fakePLEBackend) Snapshot() Snapshot {
	s := f.fakeBackend.Snapshot()
	s.PLECacheEnabled = true
	s.PLESlabs = f.pleSlabs
	s.PLEMaxSlabs = f.pleMaxSlabs
	s.PLEMappedBytes = uint64(f.pleSlabs) * (128 << 20)
	s.CanGrowPLE = f.canGrowPLE && f.pleSlabs < f.pleMaxSlabs
	s.AtRAMFloor = s.RAMMappedBytes == 0 && s.SpillBytes == 0 && s.PLEMappedBytes == 0
	return s
}

func (f *fakePLEBackend) ShrinkPLE(deficitMiB uint64) (int, uint64) {
	f.shrinkPLECalls++
	want := int((deficitMiB + 127) / 128)
	if want < 1 {
		want = 1
	}
	if want > f.pleSlabs {
		want = f.pleSlabs
	}
	f.pleSlabs -= want
	freedMiB := uint64(want) * 128
	f.ramAvailMiB += freedMiB
	return want, freedMiB << 20
}

func (f *fakePLEBackend) GrowPLEOne() (int, string) {
	f.growPLECalls++
	if !f.canGrowPLE || f.pleSlabs >= f.pleMaxSlabs {
		return 0, ""
	}
	f.pleSlabs++
	if f.ramAvailMiB >= 128 {
		f.ramAvailMiB -= 128
	}
	return 1, "2g"
}

func TestControllerPLEElasticArbitration(t *testing.T) {
	fb := &fakePLEBackend{
		fakeBackend: fakeBackend{
			loaded:        true,
			vramTotalMiB:  32768,
			vramFreeMiB:   4000,
			vramSegs:      10,
			vramFloorSegs: 2,
			vramMaxSegs:   10,
			ramAvailMiB:   30000, // plenty of free SysRAM (30 GiB!)
			ramLoadedSegs: 10,
			ramTotalSegs:  10,
		},
		pleSlabs:    4,  // 512 MiB
		pleMaxSlabs: 32, // 4 GiB max
		canGrowPLE:  false,
	}
	ctrl := NewController(Config{
		VRAMKeepMiB:       1280,
		SysRAMKeepMiB:     4096, // low=3584, target=4096, high=5120, pleHigh=6144
		PressureUnloadSec: 10,
	}, fb)
	t0 := time.Date(2026, 12, 26, 12, 0, 0, 0, time.UTC)

	// 1. Even with 30 GiB free SysRAM, when CanGrowPLE==false (no eviction demand), MUST NOT grow!
	for s := 0; s <= 10; s++ {
		if act := ctrl.Step(t0.Add(time.Duration(s) * time.Second)); act != ActionNone {
			t.Fatalf("t=%ds: unexpected grow without demand: %s", s, act)
		}
	}
	if fb.pleSlabs != 4 {
		t.Fatalf("pleSlabs=%d, want 4", fb.pleSlabs)
	}

	// 2. With demand, if ramAvail is between rHigh (5120) and pleHigh (6144), MUST NOT grow PLE yet!
	fb.canGrowPLE = true
	fb.ramAvailMiB = 5600
	for s := 11; s <= 16; s++ {
		if act := ctrl.Step(t0.Add(time.Duration(s) * time.Second)); act != ActionNone {
			t.Fatalf("t=%ds: PLE grew below pleHigh headroom: %s", s, act)
		}
	}

	// 3. Above pleHigh (6144), if MoE RAM still needs to grow, MoE RAM MUST take priority over PLE!
	fb.ramAvailMiB = 8000
	fb.ramLoadedSegs = 9 // 1 MoE segment still unloaded
	ctrl.Step(t0.Add(17 * time.Second))
	if act := ctrl.Step(t0.Add(20 * time.Second)); act != ActionGrowRAM {
		t.Fatalf("expected MoE GrowRAM before PLE GrowPLE, got %s", act)
	}
	// Now MoE RAM is full (10/10); after step_gap(1s), PLE grows by 1 slab (128 MiB)!
	if act := ctrl.Step(t0.Add(21 * time.Second)); act != ActionGrowPLE {
		t.Fatalf("expected ActionGrowPLE once VRAM & MoE RAM are full, got %s", act)
	}
	if fb.pleSlabs != 5 {
		t.Fatalf("pleSlabs=%d, want 5", fb.pleSlabs)
	}

	// 4. SysRAM pressure (ramAvail=3500 < low=3584, deficit=596 MiB): MUST shrink PLE FIRST, zero MoE shrink!
	fb.ramAvailMiB = 3500
	ctrl.Step(t0.Add(22 * time.Second))
	if act := ctrl.Step(t0.Add(25 * time.Second)); act != ActionShrinkPLE {
		t.Fatalf("expected ActionShrinkPLE first under mild SysRAM pressure, got %s", act)
	}
	if fb.shrinkRAMCalls != 0 {
		t.Fatalf("MoE ShrinkRAM called (%d) while PLE slabs were enough!", fb.shrinkRAMCalls)
	}
	if fb.pleSlabs != 0 {
		t.Fatalf("expected all 5 PLE slabs (640 MiB >= 596 MiB) shrunk, got pleSlabs=%d", fb.pleSlabs)
	}

	// 5. Severe SysRAM pressure (deficit exceeds remaining PLE): shrinks PLE then falls through to MoE in same tick!
	fb.pleSlabs = 2 // 256 MiB
	fb.ramAvailMiB = 3000 // deficit = 1096 MiB -> 256 MiB PLE + 2x512 MiB MoE
	ctrl.Step(t0.Add(26 * time.Second))
	if act := ctrl.Step(t0.Add(29 * time.Second)); act != ActionShrinkRAM {
		t.Fatalf("expected fallthrough ActionShrinkRAM after exhausting PLE, got %s", act)
	}
	if fb.pleSlabs != 0 || fb.ramLoadedSegs != 8 {
		t.Fatalf("expected pleSlabs=0 and ramLoadedSegs=8, got ple=%d ram=%d", fb.pleSlabs, fb.ramLoadedSegs)
	}
}
