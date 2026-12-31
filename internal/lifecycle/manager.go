package lifecycle

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/vision"
)

type State string

const (
	StateUnloaded  State = "unloaded"
	StateLoading   State = "loading"
	StateReady     State = "ready"
	StateUnloading State = "unloading"
)

// Config configures the unified Engine + Vision lifecycle manager (lazy-load, idle-unload, parallel startup, elastic memory).
type Config struct {
	EngineOpts    engine.Options
	MMProjPath    string // optional Vision encoder mmproj path
	LazyLoad      bool
	IdleUnloadSec int            // 0 = disabled
	Elastic       elastic.Config // Phase 6 declarative 3-tier elastic memory settings
}

// Status reports current lifecycle telemetry for /health and /v1/elastic.
type Status struct {
	State             State   `json:"state"`
	Loaded            bool    `json:"loaded"`
	VisionLoaded      bool    `json:"vision_loaded"`
	Phase2RAMReady    bool    `json:"phase2_ram_ready"`
	InFlight          int64   `json:"in_flight"`
	IdleSec           float64 `json:"idle_sec"`
	LastLoadSec       float64 `json:"last_load_sec"`
	VisionLoadSec     float64 `json:"vision_load_sec"`
	VisionGateWaitSec float64 `json:"vision_gate_wait_sec"`
	VRAMExperts       int     `json:"vram_experts"`
	RAMExperts        int     `json:"ram_experts"`
	VRAMExpertSegs    int     `json:"vram_expert_segs"`
	RAMExpertSegs     int     `json:"ram_expert_segs"`
	UnloadCount       int64   `json:"unload_count"`
}

// Manager coordinates gated parallel Engine + Vision loading, lazy-load, /v1/load, /v1/unload, idle-unload,
// and idle-only Phase 6 Elastic Memory arbitration.
// Lock order: opMu (RLock during inference, Lock during idle elastic/unload) -> mu (short state transitions).
type Manager struct {
	cfg Config

	loadMu         sync.Mutex
	opMu           sync.RWMutex
	mu             sync.Mutex
	state          State
	eng            *engine.Engine
	vis            *vision.Encoder
	lastActive     time.Time
	lastPLEPersist time.Time
	lastLoadSec    float64
	unloadCount    int64
	inFlight       atomic.Int64

	elasticCtrl *elastic.Controller

	// Test hooks (nil in production -> engine.Load / vision.Load).
	loadEngineFn func(engine.Options) (*engine.Engine, error)
	loadVisionFn func(string) (*vision.Encoder, error)

	stopCh chan struct{}
	stopWG sync.WaitGroup
}

type managerElasticBackend struct {
	m *Manager
}

func (b *managerElasticBackend) Snapshot() elastic.Snapshot {
	b.m.mu.Lock()
	eng := b.m.eng
	loaded := b.m.state == StateReady && eng != nil
	b.m.mu.Unlock()

	if !loaded {
		vTot, _, vFree, _ := engine.ReadSysfsVRAM()
		return elastic.Snapshot{
			Loaded:         false,
			VRAMTotalBytes: vTot,
			VRAMFreeBytes:  vFree,
			RAMAvailBytes:  engine.ReadMemAvailableBytes(),
		}
	}
	es := eng.ElasticSnapshot()
	return elastic.Snapshot{
		Loaded:              true,
		VRAMTotalBytes:      es.VRAMTotalBytes,
		VRAMFreeBytes:       es.VRAMFreeBytes,
		VRAMMappedBytes:     es.VRAMMappedBytes,
		VRAMFloorSegBytes:   es.VRAMFloorSegBytes,
		VRAMMaxSegBytes:     es.VRAMMaxSegBytes,
		VRAMSegs:            es.VRAMSegs,
		VRAMMaxSegs:         es.VRAMMaxSegs,
		OwnRegionBytes:      es.OwnRegionBytes,
		OwnRegionShed:       es.OwnRegionShed,
		AtVRAMFloor:         es.AtVRAMFloor,
		RAMAvailBytes:       es.RAMAvailBytes,
		RAMMappedBytes:      es.RAMMappedBytes,
		RAMMaxSegBytes:      es.RAMMaxSegBytes,
		RAMLoadedSegs:       es.RAMLoadedSegs,
		RAMTotalSegs:        es.RAMTotalSegs,
		SpillBytes:          es.SpillBytes,
		SpillSegs:           es.SpillSegs,
		SpillExperts:        es.SpillExperts,
		AtRAMFloor:          es.AtRAMFloor,
		VRAMExperts:         es.VRAMExperts,
		RAMExperts:          es.RAMExperts,
		SSDExperts:          es.SSDExperts,
		CanGrowVRAM:         es.CanGrowVRAM,
		CanGrowRAM:          es.CanGrowRAM,
		Phase2RAMReady:      es.Phase2RAMReady,
		SpillCompactions:    es.SpillCompactions,
		SpillReclaimedBytes: es.SpillReclaimedBytes,
		PLECacheEnabled:     es.PLECacheEnabled,
		PLEMappedBytes:      es.PLEMappedBytes,
		PLESlabs:            es.PLESlabs,
		PLEMaxSlabs:         es.PLEMaxSlabs,
		PLE2gSlabs:          es.PLE2gSlabs,
		PLE3gSlabs:          es.PLE3gSlabs,
		CanGrowPLE:          es.CanGrowPLE,
		PLESaturated:        es.PLESaturated,
		PLEHitRate:          es.PLEHitRate,
		PLELookups:          es.PLELookups,
		PLEHits:             es.PLEHits,
		PLEEvictions:        es.PLEEvictions,
	}
}

func (b *managerElasticBackend) ShrinkVRAM(segs int, sysRAMKeepMiB uint64) (int, error) {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0, nil
	}
	shrunk, _, _, err := eng.ShrinkVRAMSegments(segs, sysRAMKeepMiB)
	return shrunk, err
}

func (b *managerElasticBackend) ShedOwnRegion() uint64 {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0
	}
	return eng.ShedPrefillWorkspace()
}

func (b *managerElasticBackend) GrowVRAMOne() (int, error) {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0, nil
	}
	restored, _, _, err := eng.GrowVRAMOneSegment()
	return restored, err
}

func (b *managerElasticBackend) ShrinkRAM(segs int) int {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0
	}
	shrunk, _ := eng.ShrinkRAMSegments(segs)
	return shrunk
}

func (b *managerElasticBackend) GrowRAMOne() (int, error) {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0, nil
	}
	return eng.GrowRAMOneSegment()
}

func (b *managerElasticBackend) ShrinkPLE(deficitMiB uint64) (int, uint64) {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0, 0
	}
	return eng.ShrinkPLESlabs(deficitMiB)
}

func (b *managerElasticBackend) GrowPLEOne() (int, string) {
	eng := b.m.EngineSnapshot()
	if eng == nil {
		return 0, ""
	}
	return eng.GrowPLEOneSlab()
}

func (b *managerElasticBackend) UnloadForPressure(_ string) error {
	// Caller holds b.m.opMu.Lock(), guaranteeing inFlight == 0.
	return b.m.unloadWithOpMuHeld()
}

func NewManager(cfg Config) (*Manager, error) {
	cfg.Elastic = cfg.Elastic.Normalized()
	m := &Manager{
		cfg:            cfg,
		state:          StateUnloaded,
		lastActive:     time.Now(),
		lastPLEPersist: time.Now(),
		stopCh:         make(chan struct{}),
	}
	m.elasticCtrl = elastic.NewController(cfg.Elastic, &managerElasticBackend{m: m})

	if !cfg.LazyLoad {
		if err := m.Load(); err != nil {
			return nil, err
		}
	}

	// Always run the lightweight 500ms idle watchdog when idle-unload OR elastic OR manual /v1/vram may be used.
	m.stopWG.Add(1)
	go m.idleWatchdog()
	return m, nil
}

func (m *Manager) Close() {
	close(m.stopCh)
	m.stopWG.Wait()
	_ = m.Unload()
}

func (m *Manager) idleWatchdog() {
	defer m.stopWG.Done()
	tick := time.NewTicker(m.cfg.Elastic.TickInterval)
	defer tick.Stop()
	for {
		select {
		case <-m.stopCh:
			return
		case now := <-tick.C:
			m.runIdleTick(now)
		}
	}
}

func (m *Manager) runIdleTick(now time.Time) {
	// Principle #1: NEVER shrink/grow/unload during inference!
	// TryLock returns false immediately whenever any request holds opMu.RLock().
	if !m.opMu.TryLock() {
		return
	}
	defer m.opMu.Unlock()

	if m.tryIdleUnloadWithOpMuHeld() {
		return
	}
	// Phase 6 Elastic hysteresis tick (idle-only!)
	if m.elasticCtrl != nil {
		_ = m.elasticCtrl.Step(now)
	}
	// Periodic idle persistence of opt-in PLE cache file (at most once per 30m when >= 50K new sets)
	if m.cfg.EngineOpts.PLECacheFile == "" || now.Sub(m.lastPLEPersist) < 30*time.Minute {
		return
	}
	if eng := m.EngineSnapshot(); eng != nil {
		if saved, err := eng.SavePLECacheIfDirty(true); err == nil && saved > 0 {
			m.lastPLEPersist = now
		}
	}
}

func (m *Manager) tryIdleUnloadWithOpMuHeld() bool {
	m.mu.Lock()
	idleDur := time.Since(m.lastActive)
	shouldIdleUnload := m.cfg.IdleUnloadSec > 0 &&
		m.state == StateReady &&
		m.inFlight.Load() == 0 &&
		idleDur >= time.Duration(m.cfg.IdleUnloadSec)*time.Second
	m.mu.Unlock()
	if !shouldIdleUnload {
		return false
	}
	if err := m.unloadWithOpMuHeld(); err == nil {
		m.mu.Lock()
		unloadCount := m.unloadCount
		m.mu.Unlock()
		diag.Printf(diag.Lifecycle, "[lifecycle] event=idle_unload idle_s=%.1f timeout_s=%d unload_count=%d",
			idleDur.Seconds(), m.cfg.IdleUnloadSec, unloadCount)
	}
	return true
}

// Load runs gated parallel startup of Engine + Vision (Section 4.2 #5).
// Both initialize concurrently; Engine waits on visionGate right before sizing Tier 1 Expert Cache.
// If either fails, the other is cleanly unloaded and the gate closed to prevent deadlock.
func (m *Manager) Load() error {
	m.loadMu.Lock()
	defer m.loadMu.Unlock()

	m.mu.Lock()
	if m.state == StateReady {
		m.mu.Unlock()
		return nil
	}
	m.state = StateLoading
	reload := m.unloadCount > 0
	m.mu.Unlock()

	diag.Printf(diag.Lifecycle, "[lifecycle] event=load_start reload=%v lazy=%v vision=%v",
		reload, m.cfg.LazyLoad, m.cfg.MMProjPath != "")

	tStart := time.Now()
	engOpts := m.cfg.EngineOpts

	loadEng := m.loadEngineFn
	if loadEng == nil {
		loadEng = engine.Load
	}
	loadVis := m.loadVisionFn
	if loadVis == nil {
		loadVis = vision.Load
	}

	var vis *vision.Encoder
	var visErr error
	var visWG sync.WaitGroup

	if m.cfg.MMProjPath != "" {
		gate := make(chan struct{})
		engOpts.VisionGate = gate
		visWG.Go(func() {
			defer close(gate) // always close gate so Engine can never deadlock!
			vis, visErr = loadVis(m.cfg.MMProjPath)
		})
	}

	eng, engErr := loadEng(engOpts)
	visWG.Wait()

	if engErr != nil || visErr != nil {
		if eng != nil {
			eng.Close()
		}
		if vis != nil {
			vis.Close()
		}
		m.mu.Lock()
		m.state = StateUnloaded
		m.mu.Unlock()
		var loadErr error
		if engErr != nil {
			loadErr = fmt.Errorf("engine load: %w", engErr)
		} else {
			loadErr = fmt.Errorf("vision load: %w", visErr)
		}
		diag.Printf(diag.Lifecycle, "[lifecycle] event=load_failed reload=%v dur_s=%.2f err=%v",
			reload, time.Since(tStart).Seconds(), loadErr)
		return loadErr
	}

	loadSec := time.Since(tStart).Seconds()

	m.mu.Lock()
	m.eng = eng
	m.vis = vis
	m.state = StateReady
	m.lastActive = time.Now()
	m.lastLoadSec = loadSec
	m.mu.Unlock()

	if diag.Enabled(diag.Lifecycle) {
		vramExp, ramExp, vramSegs, ramSegs := eng.Metrics.GetTierCounts()
		phase2Ready := eng.Metrics.Phase2RAMReady.Load()
		visionGateWait := eng.Metrics.VisionGateWaitSec
		var visionDur float64
		if vis != nil {
			visionDur = vis.LoadDurationS
		}
		diag.Printf(diag.Lifecycle, "[lifecycle] event=load_ready reload=%v dur_s=%.2f vision=%v vision_s=%.2f gate_wait_s=%.2f vram_experts=%d vram_segs=%d ram_experts=%d ram_segs=%d phase2_ram_ready=%v",
			reload, loadSec, vis != nil, visionDur, visionGateWait,
			vramExp, vramSegs, ramExp, ramSegs, phase2Ready)
	}
	return nil
}

// Unload cleanly stops Phase 2 background RAM expansion and frees 100% of Engine + Vision VRAM & SysRAM.
// Blocks/refuses if requests are currently in flight.
func (m *Manager) Unload() error {
	if !m.opMu.TryLock() {
		return fmt.Errorf("cannot unload while requests are in flight or elastic maintenance is active")
	}
	defer m.opMu.Unlock()
	return m.unloadWithOpMuHeld()
}

func (m *Manager) unloadWithOpMuHeld() error {
	m.mu.Lock()
	if m.state == StateUnloaded {
		m.mu.Unlock()
		return nil
	}
	if m.inFlight.Load() > 0 {
		m.mu.Unlock()
		return fmt.Errorf("cannot unload while %d requests are in flight", m.inFlight.Load())
	}
	m.state = StateUnloading
	eng := m.eng
	vis := m.vis
	m.eng = nil
	m.vis = nil
	m.mu.Unlock()

	if eng != nil {
		eng.Close()
	}
	if vis != nil {
		vis.Close()
	}

	m.mu.Lock()
	m.state = StateUnloaded
	m.unloadCount++
	m.mu.Unlock()
	return nil
}

// Acquire ensures the Engine (and Vision if configured) is loaded and increments the in-flight reference count.
// Holds opMu.RLock() until Release() so Elastic Memory NEVER shrinks/grows/unloads during active inference.
// If Phase 4 extreme-pressure unload ran at the request boundary, Acquire transparently reloads via Load().
func (m *Manager) Acquire() (*engine.Engine, *vision.Encoder, error) {
	for {
		if err := m.Load(); err != nil {
			return nil, nil, err
		}
		m.opMu.RLock()
		m.mu.Lock()
		if m.state == StateReady && m.eng != nil {
			m.inFlight.Add(1)
			m.lastActive = time.Now()
			eng, vis := m.eng, m.vis
			m.mu.Unlock()
			return eng, vis, nil
		}
		m.mu.Unlock()
		m.opMu.RUnlock()
	}
}

func (m *Manager) Release() {
	m.mu.Lock()
	m.lastActive = time.Now()
	m.mu.Unlock()
	m.inFlight.Add(-1)
	m.opMu.RUnlock()
}

// ElasticStatus returns live Elastic Memory telemetry (safe even when unloaded).
func (m *Manager) ElasticStatus() elastic.Status {
	return m.elasticCtrl.Status(time.Now())
}

// SetManualVRAMReserve sets the manual reserve override from POST /v1/vram {"reserve_mib": X},
// applying an immediate shrink if currently idle (never interrupting in-flight inference).
func (m *Manager) SetManualVRAMReserve(reserveMiB uint64) elastic.Status {
	m.elasticCtrl.SetManualReserve(reserveMiB)
	if m.opMu.TryLock() {
		_ = m.elasticCtrl.ApplyManualReserveNow(time.Now())
		m.opMu.Unlock()
	}
	return m.elasticCtrl.Status(time.Now())
}

// StepElasticNow runs a single idle elastic tick immediately (useful for deterministic testing).
func (m *Manager) StepElasticNow(now time.Time) elastic.Action {
	if !m.opMu.TryLock() {
		return elastic.ActionNone
	}
	defer m.opMu.Unlock()
	return m.elasticCtrl.Step(now)
}

func (m *Manager) Status() Status {
	m.mu.Lock()
	defer m.mu.Unlock()
	st := Status{
		State:        m.state,
		Loaded:       m.state == StateReady && m.eng != nil,
		VisionLoaded: m.vis != nil,
		InFlight:     m.inFlight.Load(),
		IdleSec:      time.Since(m.lastActive).Seconds(),
		LastLoadSec:  m.lastLoadSec,
		UnloadCount:  m.unloadCount,
	}
	if m.vis != nil {
		st.VisionLoadSec = m.vis.LoadDurationS
	}
	if m.eng != nil {
		st.Phase2RAMReady = m.eng.Metrics.Phase2RAMReady.Load()
		st.VisionGateWaitSec = m.eng.Metrics.VisionGateWaitSec
		st.VRAMExperts, st.RAMExperts, st.VRAMExpertSegs, st.RAMExpertSegs = m.eng.Metrics.GetTierCounts()
	}
	return st
}

// UnloadVision releases 100% of Vision encoder VRAM independently without disturbing the loaded LLM Engine.
// Refuses while inference requests are in flight.
func (m *Manager) UnloadVision() error {
	if !m.opMu.TryLock() {
		return fmt.Errorf("cannot unload vision while requests are in flight")
	}
	defer m.opMu.Unlock()
	m.mu.Lock()
	vis := m.vis
	m.vis = nil
	m.mu.Unlock()
	if vis != nil {
		vis.Close()
	}
	return nil
}

// LoadVision independently loads (or reloads) the Vision encoder if MMProjPath was configured.
func (m *Manager) LoadVision() error {
	if m.cfg.MMProjPath == "" {
		return fmt.Errorf("mmproj path not configured")
	}
	m.loadMu.Lock()
	defer m.loadMu.Unlock()
	m.mu.Lock()
	if m.vis != nil {
		m.mu.Unlock()
		return nil
	}
	m.mu.Unlock()

	vis, err := vision.Load(m.cfg.MMProjPath)
	if err != nil {
		return err
	}
	m.mu.Lock()
	if m.vis != nil {
		m.mu.Unlock()
		vis.Close()
		return nil
	}
	m.vis = vis
	m.mu.Unlock()
	return nil
}

// EngineSnapshot returns the currently loaded Engine without triggering a load (nil if unloaded).
func (m *Manager) EngineSnapshot() *engine.Engine {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.eng
}
