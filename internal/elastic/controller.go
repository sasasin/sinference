package elastic

import (
	"sync"
	"time"

	"github.com/sasasin/sinference/internal/diag"
)

const SegmentMiB uint64 = 512

// Config holds the declarative 3-parameter Elastic Memory settings (Spec Section 7.1 & 7.4).
type Config struct {
	VRAMKeepMiB       uint64        // --elastic-vram-keep-mib (0 = disabled; typical 1280)
	SysRAMKeepMiB     uint64        // --elastic-sysram-keep-mib (0 = disabled; typical 4096)
	PressureUnloadSec int           // --elastic-pressure-unload-s (default 30, 0 = disabled)
	TickInterval      time.Duration // default 500ms
	DwellDuration     time.Duration // default 3s
	QuietDuration     time.Duration // default 5s
	StepGapDuration   time.Duration // default 1s
}

func (c Config) Normalized() Config {
	if c.TickInterval <= 0 {
		c.TickInterval = 500 * time.Millisecond
	}
	if c.DwellDuration <= 0 {
		c.DwellDuration = 3 * time.Second
	}
	if c.QuietDuration <= 0 {
		c.QuietDuration = 5 * time.Second
	}
	if c.StepGapDuration <= 0 {
		c.StepGapDuration = 1 * time.Second
	}
	return c
}

func (c Config) Enabled() bool {
	return c.VRAMKeepMiB > 0 || c.SysRAMKeepMiB > 0
}

// Thresholds computes the 3-threshold hysteresis band from a single keep value (Spec 7.4, S = 512 MiB):
//   - low    = max(keep - 512, floor(0.85 * keep))
//   - target = keep
//   - high   = keep + 1024
func Thresholds(keepMiB uint64) (lowMiB, targetMiB, highMiB uint64) {
	if keepMiB == 0 {
		return 0, 0, 0
	}
	var sub uint64
	if keepMiB > SegmentMiB {
		sub = keepMiB - SegmentMiB
	}
	pct85 := (keepMiB * 85) / 100
	lowMiB = max(pct85, sub)
	targetMiB = keepMiB
	highMiB = keepMiB + 2*SegmentMiB
	return lowMiB, targetMiB, highMiB
}

// Snapshot is the backend telemetry observed by the controller on each idle tick (or GET /v1/elastic).
type Snapshot struct {
	Loaded              bool    `json:"loaded"`
	VRAMTotalBytes      uint64  `json:"vram_total_bytes"`
	VRAMFreeBytes       uint64  `json:"vram_free_bytes"`
	VRAMMappedBytes     uint64  `json:"vram_mapped_bytes"`
	VRAMFloorSegBytes   uint64  `json:"vram_floor_seg_bytes"`
	VRAMMaxSegBytes     uint64  `json:"vram_max_seg_bytes"`
	VRAMSegs            int     `json:"vram_segs"`
	VRAMMaxSegs         int     `json:"vram_max_segs"`
	OwnRegionBytes      uint64  `json:"own_region_bytes"`
	OwnRegionShed       bool    `json:"own_region_shed"`
	AtVRAMFloor         bool    `json:"at_vram_floor"`
	RAMAvailBytes       uint64  `json:"ram_avail_bytes"`
	RAMMappedBytes      uint64  `json:"ram_mapped_bytes"`
	RAMMaxSegBytes      uint64  `json:"ram_max_seg_bytes"`
	RAMLoadedSegs       int     `json:"ram_loaded_segs"`
	RAMTotalSegs        int     `json:"ram_total_segs"`
	SpillBytes          uint64  `json:"spill_bytes"`
	SpillSegs           int     `json:"spill_segs"`
	SpillExperts        int     `json:"spill_experts"`
	AtRAMFloor          bool    `json:"at_ram_floor"`
	VRAMExperts         int     `json:"vram_experts"`
	RAMExperts          int     `json:"ram_experts"`
	SSDExperts          int     `json:"ssd_experts"`
	CanGrowVRAM         bool    `json:"can_grow_vram"`
	CanGrowRAM          bool    `json:"can_grow_ram"`
	Phase2RAMReady      bool    `json:"phase2_ram_ready"`
	SpillCompactions    int64   `json:"spill_compactions"`
	SpillReclaimedBytes int64   `json:"spill_reclaimed_bytes"`
	PLECacheEnabled     bool    `json:"ple_cache_enabled"`
	PLEMappedBytes      uint64  `json:"ple_mapped_bytes"`
	PLESlabs            int     `json:"ple_slabs"`
	PLEMaxSlabs         int     `json:"ple_max_slabs"`
	PLE2gSlabs          int     `json:"ple_2g_slabs"`
	PLE3gSlabs          int     `json:"ple_3g_slabs"`
	CanGrowPLE          bool    `json:"can_grow_ple"`
	PLESaturated        bool    `json:"ple_saturated"`
	PLEHitRate          float64 `json:"ple_hit_rate"`
	PLELookups          int64   `json:"ple_lookups"`
	PLEHits             int64   `json:"ple_hits"`
	PLEEvictions        int64   `json:"ple_evictions"`
}

// Backend abstracts Engine + Lifecycle operations so the hysteresis state machine is 100% unit-testable.
type Backend interface {
	Snapshot() Snapshot
	ShrinkVRAM(segs int, sysRAMKeepMiB uint64) (shrunk int, err error)
	ShedOwnRegion() (freedBytes uint64)
	GrowVRAMOne() (restored int, err error)
	ShrinkRAM(segs int) (shrunk int)
	GrowRAMOne() (loaded int, err error)
	UnloadForPressure(reason string) error
}

// PLEBackend is an optional Backend extension for elastic 128 MiB PLE hot cache arbitration (Tier 2c).
type PLEBackend interface {
	ShrinkPLE(deficitMiB uint64) (shrunkSlabs int, freedBytes uint64)
	GrowPLEOne() (grown int, poolKind string)
}

// Action describes what Step() executed on a given tick (helpful for tests and observability).
type Action string

const (
	ActionNone           Action = "none"
	ActionShrinkVRAM     Action = "shrink_vram"
	ActionShedOwnRegion  Action = "shed_own_region"
	ActionGrowVRAM       Action = "grow_vram"
	ActionShrinkRAM      Action = "shrink_ram"
	ActionGrowRAM        Action = "grow_ram"
	ActionShrinkPLE      Action = "shrink_ple"
	ActionGrowPLE        Action = "grow_ple"
	ActionPressureUnload Action = "pressure_unload"
)

// Status is the complete JSON payload returned by GET /v1/elastic (safe even when loaded: false).
type Status struct {
	Enabled             bool    `json:"enabled"`
	Loaded              bool    `json:"loaded"`
	VRAMKeepMiB         uint64  `json:"vram_keep_mib"`
	ManualReserveMiB    uint64  `json:"manual_reserve_mib"`
	EffectiveVRAMKeep   uint64  `json:"effective_vram_keep_mib"`
	VRAMLowMiB          uint64  `json:"vram_low_mib"`
	VRAMHighMiB         uint64  `json:"vram_high_mib"`
	VRAMTotalMiB        uint64  `json:"vram_total_mib"`
	VRAMFreeMiB         uint64  `json:"vram_free_mib"`
	VRAMMappedBytes     uint64  `json:"vram_mapped_bytes"`
	VRAMFloorSegBytes   uint64  `json:"vram_floor_seg_bytes"`
	VRAMMaxSegBytes     uint64  `json:"vram_max_seg_bytes"`
	VRAMSegs            int     `json:"vram_segs"`
	VRAMMaxSegs         int     `json:"vram_max_segs"`
	OwnRegionBytes      uint64  `json:"own_region_bytes"`
	OwnRegionShed       bool    `json:"own_region_shed"`
	AtVRAMFloor         bool    `json:"at_vram_floor"`
	SysRAMKeepMiB       uint64  `json:"sysram_keep_mib"`
	SysRAMLowMiB        uint64  `json:"sysram_low_mib"`
	SysRAMHighMiB       uint64  `json:"sysram_high_mib"`
	RAMAvailMiB         uint64  `json:"ram_avail_mib"`
	RAMMappedBytes      uint64  `json:"ram_mapped_bytes"`
	RAMLoadedSegs       int     `json:"ram_loaded_segs"`
	RAMTotalSegs        int     `json:"ram_total_segs"`
	SpillBytes          uint64  `json:"spill_bytes"`
	SpillSegs           int     `json:"spill_segs"`
	SpillExperts        int     `json:"spill_experts"`
	AtRAMFloor          bool    `json:"at_ram_floor"`
	VRAMExperts         int     `json:"vram_experts"`
	RAMExperts          int     `json:"ram_experts"`
	SSDExperts          int     `json:"ssd_experts"`
	SpillCompactions    int64   `json:"spill_compactions"`
	SpillReclaimedBytes int64   `json:"spill_reclaimed_bytes"`
	PressureUnloadSec   int     `json:"pressure_unload_s"`
	PressureElapsedSec  float64 `json:"pressure_elapsed_s"`
	PressureReason      string  `json:"pressure_reason"`
	PressureUnloadCount int64   `json:"pressure_unload_count"`
	LastUnloadReason    string  `json:"last_pressure_unload_reason"`
	VRAMShrinkCount     int64   `json:"vram_shrink_count"`
	VRAMGrowCount       int64   `json:"vram_grow_count"`
	OwnRegionShedCount  int64   `json:"own_region_shed_count"`
	RAMShrinkCount      int64   `json:"ram_shrink_count"`
	RAMGrowCount        int64   `json:"ram_grow_count"`
	PLECacheEnabled     bool    `json:"ple_cache_enabled"`
	PLEMappedBytes      uint64  `json:"ple_mapped_bytes"`
	PLESlabs            int     `json:"ple_slabs"`
	PLEMaxSlabs         int     `json:"ple_max_slabs"`
	PLE2gSlabs          int     `json:"ple_2g_slabs"`
	PLE3gSlabs          int     `json:"ple_3g_slabs"`
	PLESaturated        bool    `json:"ple_saturated"`
	PLEHitRate          float64 `json:"ple_hit_rate"`
	PLELookups          int64   `json:"ple_lookups"`
	PLEHits             int64   `json:"ple_hits"`
	PLEEvictions        int64   `json:"ple_evictions"`
	PLEShrinkCount      int64   `json:"ple_shrink_count"`
	PLEGrowCount        int64   `json:"ple_grow_count"`
}

// Controller implements the Section 7.4 hysteresis arbitration state machine + Phase 4 extreme-pressure unload.
type Controller struct {
	mu      sync.Mutex
	cfg     Config
	backend Backend

	manualReserveMiB uint64

	vramLowSince  time.Time
	vramHighSince time.Time
	ramLowSince   time.Time
	ramHighSince  time.Time
	pleHighSince  time.Time
	lastShrinkAt  time.Time
	lastGrowAt    time.Time

	pressureSince       time.Time
	pressureReason      string
	pressureUnloadCount int64
	lastUnloadReason    string

	vramShrinkCount    int64
	vramGrowCount      int64
	ownRegionShedCount int64
	ramShrinkCount     int64
	ramGrowCount       int64
	pleShrinkCount     int64
	pleGrowCount       int64
}

func NewController(cfg Config, backend Backend) *Controller {
	return &Controller{
		cfg:     cfg.Normalized(),
		backend: backend,
	}
}

func (c *Controller) effectiveVRAMKeepLocked() uint64 {
	if c.manualReserveMiB > c.cfg.VRAMKeepMiB {
		return c.manualReserveMiB
	}
	return c.cfg.VRAMKeepMiB
}

// SetManualReserve sets manual VRAM reserve from POST /v1/vram {"reserve_mib": X}.
// effective_vram_keep = max(auto_vram_keep, manual_reserve) per Spec 7.4.
func (c *Controller) SetManualReserve(reserveMiB uint64) uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.manualReserveMiB = reserveMiB
	return c.effectiveVRAMKeepLocked()
}

// ApplyManualReserveNow immediately applies a manual reserve shrink when idle (no dwell wait).
func (c *Controller) ApplyManualReserveNow(now time.Time) Action {
	c.mu.Lock()
	defer c.mu.Unlock()
	effVRAM := c.effectiveVRAMKeepLocked()
	if effVRAM == 0 || c.backend == nil {
		return ActionNone
	}
	snap := c.backend.Snapshot()
	if !snap.Loaded {
		return ActionNone
	}
	vFreeMiB := snap.VRAMFreeBytes >> 20
	if vFreeMiB >= effVRAM || snap.AtVRAMFloor {
		return ActionNone
	}
	deficitMiB := effVRAM - vFreeMiB
	segs := max(int((deficitMiB+SegmentMiB-1)/SegmentMiB), 1)
	shrunk, _ := c.backend.ShrinkVRAM(segs, c.cfg.SysRAMKeepMiB)
	snapAfter := c.backend.Snapshot()
	if shrunk > 0 {
		c.vramShrinkCount++
		c.lastShrinkAt = now
		c.vramLowSince = time.Time{}
		c.vramHighSince = time.Time{}
		c.ramHighSince = time.Time{}
		logShrinkVRAM("manual_reserve", shrunk, effVRAM, snap, snapAfter)
	}
	if snapAfter.VRAMFreeBytes>>20 < effVRAM && snapAfter.VRAMMappedBytes <= snapAfter.VRAMFloorSegBytes && snapAfter.OwnRegionBytes > 0 {
		if freed := c.backend.ShedOwnRegion(); freed > 0 {
			c.ownRegionShedCount++
			c.lastShrinkAt = now
			if diag.Enabled(diag.Elastic) {
				snapPostShed := c.backend.Snapshot()
				logShedOwnRegion("manual_reserve", freed, effVRAM, snapAfter, snapPostShed)
			}
			return ActionShedOwnRegion
		}
	}
	if shrunk > 0 {
		return ActionShrinkVRAM
	}
	return ActionNone
}

// Step executes one 500ms idle tick of the hysteresis state machine.
// Caller MUST guarantee no inference is in flight (idle-only principle #1).
func (c *Controller) Step(now time.Time) Action {
	c.mu.Lock()
	defer c.mu.Unlock()

	effVRAM := c.effectiveVRAMKeepLocked()
	sysKeep := c.cfg.SysRAMKeepMiB
	if (effVRAM == 0 && sysKeep == 0) || c.backend == nil {
		return ActionNone
	}

	snap := c.backend.Snapshot()
	if !snap.Loaded {
		c.resetTimersLocked()
		return ActionNone
	}

	vLow, vTarget, vHigh := Thresholds(effVRAM)
	rLow, rTarget, rHigh := Thresholds(sysKeep)

	if act := c.stepPressureUnloadLocked(now, snap, effVRAM, sysKeep); act != ActionNone {
		return act
	}
	if effVRAM > 0 && !snap.AtVRAMFloor && (snap.VRAMFreeBytes>>20) < vLow {
		return c.stepShrinkVRAMLocked(now, snap, effVRAM, sysKeep, vTarget)
	}
	c.vramLowSince = time.Time{}

	if sysKeep > 0 && !snap.AtRAMFloor && (snap.RAMAvailBytes>>20) < rLow {
		return c.stepShrinkRAMLocked(now, snap, sysKeep, rTarget)
	}
	c.ramLowSince = time.Time{}

	return c.stepGrowLocked(now, snap, effVRAM, sysKeep, vHigh, rHigh)
}

func (c *Controller) resetTimersLocked() {
	c.vramLowSince = time.Time{}
	c.vramHighSince = time.Time{}
	c.ramLowSince = time.Time{}
	c.ramHighSince = time.Time{}
	c.pleHighSince = time.Time{}
	c.pressureSince = time.Time{}
	c.pressureReason = ""
}

func (c *Controller) stepPressureUnloadLocked(now time.Time, snap Snapshot, effVRAM, sysKeep uint64) Action {
	vFreeMiB := snap.VRAMFreeBytes >> 20
	rAvailMiB := snap.RAMAvailBytes >> 20
	vramExtreme := effVRAM > 0 && snap.AtVRAMFloor && vFreeMiB < effVRAM
	ramExtreme := sysKeep > 0 && snap.AtRAMFloor && rAvailMiB < sysKeep
	if !vramExtreme && !ramExtreme {
		c.pressureSince = time.Time{}
		c.pressureReason = ""
		return ActionNone
	}
	if c.pressureSince.IsZero() {
		c.pressureSince = now
	}
	switch {
	case vramExtreme && ramExtreme:
		c.pressureReason = "vram+sysram"
	case vramExtreme:
		c.pressureReason = "vram"
	default:
		c.pressureReason = "sysram"
	}
	if c.cfg.PressureUnloadSec <= 0 || now.Sub(c.pressureSince) < time.Duration(c.cfg.PressureUnloadSec)*time.Second {
		return ActionNone
	}
	reason := c.pressureReason
	elapsedSec := now.Sub(c.pressureSince).Seconds()
	if err := c.backend.UnloadForPressure(reason); err != nil {
		return ActionNone
	}
	c.pressureUnloadCount++
	c.lastUnloadReason = reason
	c.resetTimersLocked()
	if diag.Enabled(diag.Elastic) {
		snapAfter := c.backend.Snapshot()
		diag.Printf(diag.Elastic, "[elastic] event=pressure_unload reason=%s pressure_s=%.1f threshold_s=%d vram_free_mib=%d->%d vram_keep_mib=%d ram_avail_mib=%d->%d sysram_keep_mib=%d unload_count=%d",
			reason, elapsedSec, c.cfg.PressureUnloadSec,
			vFreeMiB, snapAfter.VRAMFreeBytes>>20, effVRAM,
			rAvailMiB, snapAfter.RAMAvailBytes>>20, sysKeep,
			c.pressureUnloadCount)
	}
	return ActionPressureUnload
}

func (c *Controller) stepShrinkVRAMLocked(now time.Time, snap Snapshot, effVRAM, sysKeep, vTarget uint64) Action {
	c.vramHighSince = time.Time{}
	if c.vramLowSince.IsZero() {
		c.vramLowSince = now
	}
	if now.Sub(c.vramLowSince) < c.cfg.DwellDuration {
		return ActionNone
	}
	vFreeMiB := snap.VRAMFreeBytes >> 20
	action := ActionNone
	shrunk := 0
	if snap.VRAMMappedBytes > snap.VRAMFloorSegBytes {
		var deficitMiB uint64
		if vTarget > vFreeMiB {
			deficitMiB = vTarget - vFreeMiB
		}
		segs := max(int((deficitMiB+SegmentMiB-1)/SegmentMiB), 1)
		shrunk, _ = c.backend.ShrinkVRAM(segs, sysKeep)
		if shrunk > 0 {
			c.vramShrinkCount++
			c.lastShrinkAt = now
			action = ActionShrinkVRAM
		}
	}
	snapAfter := c.backend.Snapshot()
	if shrunk > 0 {
		logShrinkVRAM("auto", shrunk, effVRAM, snap, snapAfter)
	}
	if snapAfter.VRAMFreeBytes>>20 < effVRAM && snapAfter.VRAMMappedBytes <= snapAfter.VRAMFloorSegBytes && snapAfter.OwnRegionBytes > 0 {
		if freed := c.backend.ShedOwnRegion(); freed > 0 {
			c.ownRegionShedCount++
			c.lastShrinkAt = now
			if diag.Enabled(diag.Elastic) {
				snapPostShed := c.backend.Snapshot()
				logShedOwnRegion("auto", freed, effVRAM, snapAfter, snapPostShed)
			}
			action = ActionShedOwnRegion
		}
	}
	c.vramLowSince = time.Time{}
	c.vramHighSince = time.Time{}
	c.ramHighSince = time.Time{}
	return action
}

func (c *Controller) stepShrinkPLELocked(now time.Time, snap Snapshot, sysKeep, rTarget uint64) (int, bool, Snapshot, uint64) {
	rAvailMiB := snap.RAMAvailBytes >> 20
	if snap.PLEMappedBytes == 0 {
		return 0, false, snap, rAvailMiB
	}
	pb, ok := c.backend.(PLEBackend)
	if !ok {
		return 0, false, snap, rAvailMiB
	}
	var deficitMiB uint64
	if rTarget > rAvailMiB {
		deficitMiB = rTarget - rAvailMiB
	}
	pleShrunk, freed := pb.ShrinkPLE(deficitMiB)
	if pleShrunk <= 0 {
		return 0, false, snap, rAvailMiB
	}
	c.pleShrinkCount++
	c.lastShrinkAt = now
	snapAfterPLE := c.backend.Snapshot()
	if diag.Enabled(diag.Elastic) {
		diag.Printf(diag.Elastic, "[elastic] event=move dir=sysram->storage action=%s trigger=auto slabs=%d freed_mib=%d ram_avail_mib=%d->%d sysram_keep_mib=%d ple_slabs=%d->%d/%d",
			ActionShrinkPLE, pleShrunk, freed>>20,
			rAvailMiB, snapAfterPLE.RAMAvailBytes>>20, sysKeep,
			snap.PLESlabs, snapAfterPLE.PLESlabs, snapAfterPLE.PLEMaxSlabs)
	}
	rAvailAfter := snapAfterPLE.RAMAvailBytes >> 20
	if est := rAvailMiB + (freed >> 20); est > rAvailAfter {
		rAvailAfter = est
	}
	if rAvailAfter >= rTarget || snapAfterPLE.AtRAMFloor {
		c.ramLowSince = time.Time{}
		c.vramHighSince = time.Time{}
		c.ramHighSince = time.Time{}
		c.pleHighSince = time.Time{}
		return pleShrunk, true, snapAfterPLE, rAvailAfter
	}
	return pleShrunk, false, snapAfterPLE, rAvailAfter
}

func (c *Controller) stepShrinkRAMLocked(now time.Time, snap Snapshot, sysKeep, rTarget uint64) Action {
	c.ramHighSince = time.Time{}
	c.pleHighSince = time.Time{}
	if c.ramLowSince.IsZero() {
		c.ramLowSince = now
	}
	if now.Sub(c.ramLowSince) < c.cfg.DwellDuration {
		return ActionNone
	}
	pleShrunk, done, snap, rAvailMiB := c.stepShrinkPLELocked(now, snap, sysKeep, rTarget)
	if done {
		return ActionShrinkPLE
	}
	var deficitMiB uint64
	if rTarget > rAvailMiB {
		deficitMiB = rTarget - rAvailMiB
	}
	segs := max(int((deficitMiB+SegmentMiB-1)/SegmentMiB), 1)
	if shrunk := c.backend.ShrinkRAM(segs); shrunk > 0 {
		c.ramShrinkCount++
		c.lastShrinkAt = now
		c.ramLowSince = time.Time{}
		c.vramHighSince = time.Time{}
		c.ramHighSince = time.Time{}
		c.pleHighSince = time.Time{}
		if diag.Enabled(diag.Elastic) {
			snapAfter := c.backend.Snapshot()
			diag.Printf(diag.Elastic, "[elastic] event=move dir=sysram->storage action=%s trigger=auto segs=%d ram_avail_mib=%d->%d sysram_keep_mib=%d ram_segs=%d->%d/%d spill_segs=%d->%d experts=vram:%d/ram:%d/spill:%d/ssd:%d",
				ActionShrinkRAM, shrunk,
				rAvailMiB, snapAfter.RAMAvailBytes>>20, sysKeep,
				snap.RAMLoadedSegs, snapAfter.RAMLoadedSegs, snapAfter.RAMTotalSegs,
				snap.SpillSegs, snapAfter.SpillSegs,
				snapAfter.VRAMExperts, snapAfter.RAMExperts, snapAfter.SpillExperts, snapAfter.SSDExperts)
		}
		return ActionShrinkRAM
	}
	c.ramLowSince = time.Time{}
	if pleShrunk > 0 {
		return ActionShrinkPLE
	}
	return ActionNone
}

func updateHighTimer(since *time.Time, cand bool, now time.Time) {
	if cand {
		if since.IsZero() {
			*since = now
		}
		return
	}
	*since = time.Time{}
}

func (c *Controller) stepGrowLocked(now time.Time, snap Snapshot, effVRAM, sysKeep, vHigh, rHigh uint64) Action {
	vFreeMiB := snap.VRAMFreeBytes >> 20
	rAvailMiB := snap.RAMAvailBytes >> 20
	vramGrowCand := effVRAM > 0 && snap.CanGrowVRAM && vFreeMiB >= vHigh
	ramGrowCand := sysKeep > 0 && snap.CanGrowRAM && rAvailMiB >= rHigh
	pleHigh := rHigh + 2*SegmentMiB
	pleGrowCand := sysKeep > 0 && snap.CanGrowPLE && rAvailMiB >= pleHigh

	updateHighTimer(&c.vramHighSince, vramGrowCand, now)
	updateHighTimer(&c.ramHighSince, ramGrowCand, now)
	updateHighTimer(&c.pleHighSince, pleGrowCand, now)

	quietOK := c.lastShrinkAt.IsZero() || now.Sub(c.lastShrinkAt) >= c.cfg.QuietDuration
	stepGapOK := c.lastGrowAt.IsZero() || now.Sub(c.lastGrowAt) >= c.cfg.StepGapDuration
	if !quietOK || !stepGapOK {
		return ActionNone
	}

	if vramGrowCand && now.Sub(c.vramHighSince) >= c.cfg.DwellDuration {
		if act := c.tryGrowVRAMLocked(now, snap, effVRAM); act != ActionNone {
			return act
		}
	}
	if !vramGrowCand && ramGrowCand && now.Sub(c.ramHighSince) >= c.cfg.DwellDuration {
		if act := c.tryGrowRAMLocked(now, snap, sysKeep); act != ActionNone {
			return act
		}
	}
	if !vramGrowCand && !ramGrowCand && pleGrowCand && now.Sub(c.pleHighSince) >= c.cfg.DwellDuration {
		return c.tryGrowPLELocked(now, snap)
	}
	return ActionNone
}

func (c *Controller) tryGrowVRAMLocked(now time.Time, snap Snapshot, effVRAM uint64) Action {
	restored, err := c.backend.GrowVRAMOne()
	if err != nil || restored <= 0 {
		return ActionNone
	}
	c.vramGrowCount++
	c.lastGrowAt = now
	if diag.Enabled(diag.Elastic) {
		snapAfter := c.backend.Snapshot()
		movedSegs := max(snapAfter.VRAMSegs-snap.VRAMSegs, 1)
		diag.Printf(diag.Elastic, "[elastic] event=move dir=%s action=%s trigger=auto segs=%d restored_experts=%d vram_free_mib=%d->%d vram_keep_mib=%d vram_segs=%d->%d/%d ram_avail_mib=%d->%d experts=vram:%d/ram:%d/spill:%d/ssd:%d",
			growVRAMDir(snap, snapAfter), ActionGrowVRAM, movedSegs, restored,
			snap.VRAMFreeBytes>>20, snapAfter.VRAMFreeBytes>>20, effVRAM,
			snap.VRAMSegs, snapAfter.VRAMSegs, snapAfter.VRAMMaxSegs,
			snap.RAMAvailBytes>>20, snapAfter.RAMAvailBytes>>20,
			snapAfter.VRAMExperts, snapAfter.RAMExperts, snapAfter.SpillExperts, snapAfter.SSDExperts)
	}
	return ActionGrowVRAM
}

func (c *Controller) tryGrowRAMLocked(now time.Time, snap Snapshot, sysKeep uint64) Action {
	loaded, err := c.backend.GrowRAMOne()
	if err != nil || loaded <= 0 {
		return ActionNone
	}
	c.ramGrowCount++
	c.lastGrowAt = now
	if diag.Enabled(diag.Elastic) {
		snapAfter := c.backend.Snapshot()
		movedSegs := max(snapAfter.RAMLoadedSegs-snap.RAMLoadedSegs, 1)
		diag.Printf(diag.Elastic, "[elastic] event=move dir=storage->sysram action=%s trigger=auto segs=%d loaded_experts=%d ram_avail_mib=%d->%d sysram_keep_mib=%d ram_segs=%d->%d/%d experts=vram:%d/ram:%d/spill:%d/ssd:%d",
			ActionGrowRAM, movedSegs, loaded,
			snap.RAMAvailBytes>>20, snapAfter.RAMAvailBytes>>20, sysKeep,
			snap.RAMLoadedSegs, snapAfter.RAMLoadedSegs, snapAfter.RAMTotalSegs,
			snapAfter.VRAMExperts, snapAfter.RAMExperts, snapAfter.SpillExperts, snapAfter.SSDExperts)
	}
	return ActionGrowRAM
}

func (c *Controller) tryGrowPLELocked(now time.Time, snap Snapshot) Action {
	pb, ok := c.backend.(PLEBackend)
	if !ok {
		return ActionNone
	}
	grown, kind := pb.GrowPLEOne()
	if grown <= 0 {
		return ActionNone
	}
	c.pleGrowCount++
	c.lastGrowAt = now
	if diag.Enabled(diag.Elastic) {
		snapAfter := c.backend.Snapshot()
		diag.Printf(diag.Elastic, "[elastic] event=move dir=storage->sysram action=%s trigger=auto pool=%s slabs=%d ram_avail_mib=%d->%d ple_slabs=%d->%d/%d hit_rate=%.2f%%",
			ActionGrowPLE, kind, grown,
			snap.RAMAvailBytes>>20, snapAfter.RAMAvailBytes>>20,
			snap.PLESlabs, snapAfter.PLESlabs, snapAfter.PLEMaxSlabs,
			snapAfter.PLEHitRate*100)
	}
	return ActionGrowPLE
}

// Status returns a JSON-ready snapshot of the elastic controller state (safe even when unloaded).
func (c *Controller) Status(now time.Time) Status {
	c.mu.Lock()
	defer c.mu.Unlock()

	var snap Snapshot
	if c.backend != nil {
		snap = c.backend.Snapshot()
	}
	effVRAM := c.effectiveVRAMKeepLocked()
	vLow, _, vHigh := Thresholds(effVRAM)
	rLow, _, rHigh := Thresholds(c.cfg.SysRAMKeepMiB)

	var pElapsed float64
	if !c.pressureSince.IsZero() {
		pElapsed = now.Sub(c.pressureSince).Seconds()
	}

	return Status{
		Enabled:             c.cfg.Enabled() || c.manualReserveMiB > 0,
		Loaded:              snap.Loaded,
		VRAMKeepMiB:         c.cfg.VRAMKeepMiB,
		ManualReserveMiB:    c.manualReserveMiB,
		EffectiveVRAMKeep:   effVRAM,
		VRAMLowMiB:          vLow,
		VRAMHighMiB:         vHigh,
		VRAMTotalMiB:        snap.VRAMTotalBytes >> 20,
		VRAMFreeMiB:         snap.VRAMFreeBytes >> 20,
		VRAMMappedBytes:     snap.VRAMMappedBytes,
		VRAMFloorSegBytes:   snap.VRAMFloorSegBytes,
		VRAMMaxSegBytes:     snap.VRAMMaxSegBytes,
		VRAMSegs:            snap.VRAMSegs,
		VRAMMaxSegs:         snap.VRAMMaxSegs,
		OwnRegionBytes:      snap.OwnRegionBytes,
		OwnRegionShed:       snap.OwnRegionShed,
		AtVRAMFloor:         snap.AtVRAMFloor,
		SysRAMKeepMiB:       c.cfg.SysRAMKeepMiB,
		SysRAMLowMiB:        rLow,
		SysRAMHighMiB:       rHigh,
		RAMAvailMiB:         snap.RAMAvailBytes >> 20,
		RAMMappedBytes:      snap.RAMMappedBytes,
		RAMLoadedSegs:       snap.RAMLoadedSegs,
		RAMTotalSegs:        snap.RAMTotalSegs,
		SpillBytes:          snap.SpillBytes,
		SpillSegs:           snap.SpillSegs,
		SpillExperts:        snap.SpillExperts,
		AtRAMFloor:          snap.AtRAMFloor,
		VRAMExperts:         snap.VRAMExperts,
		RAMExperts:          snap.RAMExperts,
		SSDExperts:          snap.SSDExperts,
		SpillCompactions:    snap.SpillCompactions,
		SpillReclaimedBytes: snap.SpillReclaimedBytes,
		PressureUnloadSec:   c.cfg.PressureUnloadSec,
		PressureElapsedSec:  pElapsed,
		PressureReason:      c.pressureReason,
		PressureUnloadCount: c.pressureUnloadCount,
		LastUnloadReason:    c.lastUnloadReason,
		VRAMShrinkCount:     c.vramShrinkCount,
		VRAMGrowCount:       c.vramGrowCount,
		OwnRegionShedCount:  c.ownRegionShedCount,
		RAMShrinkCount:      c.ramShrinkCount,
		RAMGrowCount:        c.ramGrowCount,
		PLECacheEnabled:     snap.PLECacheEnabled,
		PLEMappedBytes:      snap.PLEMappedBytes,
		PLESlabs:            snap.PLESlabs,
		PLEMaxSlabs:         snap.PLEMaxSlabs,
		PLE2gSlabs:          snap.PLE2gSlabs,
		PLE3gSlabs:          snap.PLE3gSlabs,
		PLESaturated:        snap.PLESaturated,
		PLEHitRate:          snap.PLEHitRate,
		PLELookups:          snap.PLELookups,
		PLEHits:             snap.PLEHits,
		PLEEvictions:        snap.PLEEvictions,
		PLEShrinkCount:      c.pleShrinkCount,
		PLEGrowCount:        c.pleGrowCount,
	}
}

func shrinkVRAMDir(before, after Snapshot) string {
	spilled := after.SpillExperts > before.SpillExperts
	dropped := after.SSDExperts > before.SSDExperts
	switch {
	case spilled && dropped:
		return "vram->sysram+storage"
	case dropped:
		return "vram->storage"
	default:
		return "vram->sysram"
	}
}

func growVRAMDir(before, after Snapshot) string {
	fromRAM := (before.SpillExperts + before.RAMExperts) > (after.SpillExperts + after.RAMExperts)
	fromSSD := before.SSDExperts > after.SSDExperts
	switch {
	case fromRAM && fromSSD:
		return "sysram+storage->vram"
	case fromSSD:
		return "storage->vram"
	default:
		return "sysram->vram"
	}
}

func logShrinkVRAM(trigger string, shrunk int, effVRAM uint64, before, after Snapshot) {
	diag.Printf(diag.Elastic, "[elastic] event=move dir=%s action=%s trigger=%s segs=%d vram_free_mib=%d->%d vram_keep_mib=%d vram_segs=%d->%d/%d ram_avail_mib=%d->%d ram_segs=%d->%d/%d experts=vram:%d/ram:%d/spill:%d/ssd:%d",
		shrinkVRAMDir(before, after), ActionShrinkVRAM, trigger, shrunk,
		before.VRAMFreeBytes>>20, after.VRAMFreeBytes>>20, effVRAM,
		before.VRAMSegs, after.VRAMSegs, after.VRAMMaxSegs,
		before.RAMAvailBytes>>20, after.RAMAvailBytes>>20,
		before.RAMLoadedSegs, after.RAMLoadedSegs, after.RAMTotalSegs,
		after.VRAMExperts, after.RAMExperts, after.SpillExperts, after.SSDExperts)
}

func logShedOwnRegion(trigger string, freedBytes, effVRAM uint64, before, after Snapshot) {
	diag.Printf(diag.Elastic, "[elastic] event=shed action=%s trigger=%s freed_mib=%d vram_free_mib=%d->%d vram_keep_mib=%d vram_segs=%d/%d",
		ActionShedOwnRegion, trigger, freedBytes>>20,
		before.VRAMFreeBytes>>20, after.VRAMFreeBytes>>20, effVRAM,
		after.VRAMSegs, after.VRAMMaxSegs)
}
