package elastic

import (
	"sync"
	"time"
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
	lowMiB = sub
	if pct85 > lowMiB {
		lowMiB = pct85
	}
	targetMiB = keepMiB
	highMiB = keepMiB + 2*SegmentMiB
	return lowMiB, targetMiB, highMiB
}

// Snapshot is the backend telemetry observed by the controller on each idle tick (or GET /v1/elastic).
type Snapshot struct {
	Loaded              bool   `json:"loaded"`
	VRAMTotalBytes      uint64 `json:"vram_total_bytes"`
	VRAMFreeBytes       uint64 `json:"vram_free_bytes"`
	VRAMMappedBytes     uint64 `json:"vram_mapped_bytes"`
	VRAMFloorSegBytes   uint64 `json:"vram_floor_seg_bytes"`
	VRAMMaxSegBytes     uint64 `json:"vram_max_seg_bytes"`
	VRAMSegs            int    `json:"vram_segs"`
	VRAMMaxSegs         int    `json:"vram_max_segs"`
	OwnRegionBytes      uint64 `json:"own_region_bytes"`
	OwnRegionShed       bool   `json:"own_region_shed"`
	AtVRAMFloor         bool   `json:"at_vram_floor"`
	RAMAvailBytes       uint64 `json:"ram_avail_bytes"`
	RAMMappedBytes      uint64 `json:"ram_mapped_bytes"`
	RAMMaxSegBytes      uint64 `json:"ram_max_seg_bytes"`
	RAMLoadedSegs       int    `json:"ram_loaded_segs"`
	RAMTotalSegs        int    `json:"ram_total_segs"`
	SpillBytes          uint64 `json:"spill_bytes"`
	SpillSegs           int    `json:"spill_segs"`
	SpillExperts        int    `json:"spill_experts"`
	AtRAMFloor          bool   `json:"at_ram_floor"`
	VRAMExperts         int    `json:"vram_experts"`
	RAMExperts          int    `json:"ram_experts"`
	SSDExperts          int    `json:"ssd_experts"`
	CanGrowVRAM         bool   `json:"can_grow_vram"`
	CanGrowRAM          bool   `json:"can_grow_ram"`
	Phase2RAMReady      bool   `json:"phase2_ram_ready"`
	SpillCompactions    int64  `json:"spill_compactions"`
	SpillReclaimedBytes int64  `json:"spill_reclaimed_bytes"`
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

// Action describes what Step() executed on a given tick (helpful for tests and observability).
type Action string

const (
	ActionNone           Action = "none"
	ActionShrinkVRAM     Action = "shrink_vram"
	ActionShedOwnRegion  Action = "shed_own_region"
	ActionGrowVRAM       Action = "grow_vram"
	ActionShrinkRAM      Action = "shrink_ram"
	ActionGrowRAM        Action = "grow_ram"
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
	segs := int((deficitMiB + SegmentMiB - 1) / SegmentMiB)
	if segs < 1 {
		segs = 1
	}
	shrunk, _ := c.backend.ShrinkVRAM(segs, c.cfg.SysRAMKeepMiB)
	if shrunk > 0 {
		c.vramShrinkCount++
		c.lastShrinkAt = now
		c.vramLowSince = time.Time{}
		c.vramHighSince = time.Time{}
		c.ramHighSince = time.Time{}
	}
	snapAfter := c.backend.Snapshot()
	if snapAfter.VRAMFreeBytes>>20 < effVRAM && snapAfter.VRAMMappedBytes <= snapAfter.VRAMFloorSegBytes && snapAfter.OwnRegionBytes > 0 {
		if freed := c.backend.ShedOwnRegion(); freed > 0 {
			c.ownRegionShedCount++
			c.lastShrinkAt = now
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
		c.vramLowSince = time.Time{}
		c.vramHighSince = time.Time{}
		c.ramLowSince = time.Time{}
		c.ramHighSince = time.Time{}
		c.pressureSince = time.Time{}
		c.pressureReason = ""
		return ActionNone
	}

	vLow, vTarget, vHigh := Thresholds(effVRAM)
	rLow, rTarget, rHigh := Thresholds(sysKeep)
	vFreeMiB := snap.VRAMFreeBytes >> 20
	rAvailMiB := snap.RAMAvailBytes >> 20

	// 1. Phase 4 Extreme-Pressure Early idle-unload safety valve (Spec 7.4)
	vramExtreme := effVRAM > 0 && snap.AtVRAMFloor && vFreeMiB < effVRAM
	ramExtreme := sysKeep > 0 && snap.AtRAMFloor && rAvailMiB < sysKeep
	if vramExtreme || ramExtreme {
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
		if c.cfg.PressureUnloadSec > 0 && now.Sub(c.pressureSince) >= time.Duration(c.cfg.PressureUnloadSec)*time.Second {
			reason := c.pressureReason
			if err := c.backend.UnloadForPressure(reason); err == nil {
				c.pressureUnloadCount++
				c.lastUnloadReason = reason
				c.pressureSince = time.Time{}
				c.pressureReason = ""
				c.vramLowSince = time.Time{}
				c.vramHighSince = time.Time{}
				c.ramLowSince = time.Time{}
				c.ramHighSince = time.Time{}
				return ActionPressureUnload
			}
		}
	} else {
		c.pressureSince = time.Time{}
		c.pressureReason = ""
	}

	// 2. Shrink checks (dwell = 3s)
	// 2a. Tier 1 VRAM shrink + Stage-2 own_region shed
	if effVRAM > 0 && !snap.AtVRAMFloor && vFreeMiB < vLow {
		c.vramHighSince = time.Time{}
		if c.vramLowSince.IsZero() {
			c.vramLowSince = now
		}
		if now.Sub(c.vramLowSince) >= c.cfg.DwellDuration {
			var action Action = ActionNone
			if snap.VRAMMappedBytes > snap.VRAMFloorSegBytes {
				deficitMiB := uint64(0)
				if vTarget > vFreeMiB {
					deficitMiB = vTarget - vFreeMiB
				}
				segs := int((deficitMiB + SegmentMiB - 1) / SegmentMiB)
				if segs < 1 {
					segs = 1
				}
				shrunk, _ := c.backend.ShrinkVRAM(segs, sysKeep)
				if shrunk > 0 {
					c.vramShrinkCount++
					c.lastShrinkAt = now
					action = ActionShrinkVRAM
				}
			}
			// Re-check for Stage-2 own_region shed ONLY if at VRAM expert floor AND still vram_free < keep
			snapAfter := c.backend.Snapshot()
			if snapAfter.VRAMFreeBytes>>20 < effVRAM && snapAfter.VRAMMappedBytes <= snapAfter.VRAMFloorSegBytes && snapAfter.OwnRegionBytes > 0 {
				if freed := c.backend.ShedOwnRegion(); freed > 0 {
					c.ownRegionShedCount++
					c.lastShrinkAt = now
					action = ActionShedOwnRegion
				}
			}
			c.vramLowSince = time.Time{}
			c.vramHighSince = time.Time{}
			c.ramHighSince = time.Time{}
			if action != ActionNone {
				return action
			}
		}
		return ActionNone
	}
	c.vramLowSince = time.Time{}

	// 2b. Tier 2 SysRAM shrink
	if sysKeep > 0 && !snap.AtRAMFloor && rAvailMiB < rLow {
		c.ramHighSince = time.Time{}
		if c.ramLowSince.IsZero() {
			c.ramLowSince = now
		}
		if now.Sub(c.ramLowSince) >= c.cfg.DwellDuration {
			deficitMiB := uint64(0)
			if rTarget > rAvailMiB {
				deficitMiB = rTarget - rAvailMiB
			}
			segs := int((deficitMiB + SegmentMiB - 1) / SegmentMiB)
			if segs < 1 {
				segs = 1
			}
			if shrunk := c.backend.ShrinkRAM(segs); shrunk > 0 {
				c.ramShrinkCount++
				c.lastShrinkAt = now
				c.ramLowSince = time.Time{}
				c.vramHighSince = time.Time{}
				c.ramHighSince = time.Time{}
				return ActionShrinkRAM
			}
			c.ramLowSince = time.Time{}
		}
		return ActionNone
	}
	c.ramLowSince = time.Time{}

	// 3. Grow checks (quiet = 5s after any shrink, step_gap = 1s between grows, max 1 seg = 512 MiB/step, VRAM-first!)
	vramGrowCand := effVRAM > 0 && snap.CanGrowVRAM && vFreeMiB >= vHigh
	ramGrowCand := sysKeep > 0 && snap.CanGrowRAM && rAvailMiB >= rHigh

	if vramGrowCand {
		if c.vramHighSince.IsZero() {
			c.vramHighSince = now
		}
	} else {
		c.vramHighSince = time.Time{}
	}
	if ramGrowCand {
		if c.ramHighSince.IsZero() {
			c.ramHighSince = now
		}
	} else {
		c.ramHighSince = time.Time{}
	}

	quietOK := c.lastShrinkAt.IsZero() || now.Sub(c.lastShrinkAt) >= c.cfg.QuietDuration
	stepGapOK := c.lastGrowAt.IsZero() || now.Sub(c.lastGrowAt) >= c.cfg.StepGapDuration
	if !quietOK || !stepGapOK {
		return ActionNone
	}

	// Priority 1: VRAM grow (1 segment = 512 MiB per step)
	if vramGrowCand && now.Sub(c.vramHighSince) >= c.cfg.DwellDuration {
		if restored, err := c.backend.GrowVRAMOne(); err == nil && restored > 0 {
			c.vramGrowCount++
			c.lastGrowAt = now
			return ActionGrowVRAM
		}
	}

	// Priority 2: SysRAM grow (only after VRAM is satisfied/unable to grow further)
	if !vramGrowCand && ramGrowCand && now.Sub(c.ramHighSince) >= c.cfg.DwellDuration {
		if loaded, err := c.backend.GrowRAMOne(); err == nil && loaded > 0 {
			c.ramGrowCount++
			c.lastGrowAt = now
			return ActionGrowRAM
		}
	}

	return ActionNone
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
	}
}
