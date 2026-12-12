package lifecycle

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"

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

// Config configures the unified Engine + Vision lifecycle manager (lazy-load, idle-unload, parallel startup).
type Config struct {
	EngineOpts    engine.Options
	MMProjPath    string // optional Vision encoder mmproj path
	LazyLoad      bool
	IdleUnloadSec int // 0 = disabled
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

// Manager coordinates gated parallel Engine + Vision loading, lazy-load, /v1/load, /v1/unload, and idle-unload.
type Manager struct {
	cfg Config

	mu          sync.Mutex
	state       State
	eng         *engine.Engine
	vis         *vision.Encoder
	lastActive  time.Time
	lastLoadSec float64
	unloadCount int64
	inFlight    atomic.Int64

	stopCh chan struct{}
	stopWG sync.WaitGroup
}

func NewManager(cfg Config) (*Manager, error) {
	m := &Manager{
		cfg:        cfg,
		state:      StateUnloaded,
		lastActive: time.Now(),
		stopCh:     make(chan struct{}),
	}

	if !cfg.LazyLoad {
		if err := m.Load(); err != nil {
			return nil, err
		}
	}

	if cfg.IdleUnloadSec > 0 {
		m.stopWG.Add(1)
		go m.idleWatchdog()
	}
	return m, nil
}

func (m *Manager) Close() {
	close(m.stopCh)
	m.stopWG.Wait()
	_ = m.Unload()
}

func (m *Manager) idleWatchdog() {
	defer m.stopWG.Done()
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-m.stopCh:
			return
		case <-tick.C:
			m.mu.Lock()
			shouldUnload := m.state == StateReady &&
				m.inFlight.Load() == 0 &&
				time.Since(m.lastActive) >= time.Duration(m.cfg.IdleUnloadSec)*time.Second
			m.mu.Unlock()
			if shouldUnload {
				_ = m.Unload()
			}
		}
	}
}

// Load runs gated parallel startup of Engine + Vision (Section 4.2 #5).
// Both initialize concurrently; Engine waits on visionGate right before sizing Tier 1 Expert Cache.
// If either fails, the other is cleanly unloaded and the gate closed to prevent deadlock.
func (m *Manager) Load() error {
	m.mu.Lock()
	if m.state == StateReady {
		m.mu.Unlock()
		return nil
	}
	m.state = StateLoading
	m.mu.Unlock()

	tStart := time.Now()
	engOpts := m.cfg.EngineOpts

	var vis *vision.Encoder
	var visErr error
	var visWG sync.WaitGroup

	if m.cfg.MMProjPath != "" {
		gate := make(chan struct{})
		engOpts.VisionGate = gate
		visWG.Add(1)
		go func() {
			defer visWG.Done()
			defer close(gate) // always close gate so Engine can never deadlock!
			vis, visErr = vision.Load(m.cfg.MMProjPath)
		}()
	}

	eng, engErr := engine.Load(engOpts)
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
		if engErr != nil {
			return fmt.Errorf("engine load: %w", engErr)
		}
		return fmt.Errorf("vision load: %w", visErr)
	}

	m.mu.Lock()
	m.eng = eng
	m.vis = vis
	m.state = StateReady
	m.lastActive = time.Now()
	m.lastLoadSec = time.Since(tStart).Seconds()
	m.mu.Unlock()
	return nil
}

// Unload cleanly stops Phase 2 background RAM expansion and frees 100% of Engine + Vision VRAM & SysRAM.
// Blocks/refuses if requests are currently in flight.
func (m *Manager) Unload() error {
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
// Caller MUST call Release() when done.
func (m *Manager) Acquire() (*engine.Engine, *vision.Encoder, error) {
	if err := m.Load(); err != nil {
		return nil, nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.state != StateReady || m.eng == nil {
		return nil, nil, fmt.Errorf("engine not ready (state=%s)", m.state)
	}
	m.inFlight.Add(1)
	m.lastActive = time.Now()
	return m.eng, m.vis, nil
}

func (m *Manager) Release() {
	m.mu.Lock()
	m.lastActive = time.Now()
	m.mu.Unlock()
	m.inFlight.Add(-1)
}

func (m *Manager) Status() Status {
	m.mu.Lock()
	defer m.mu.Unlock()
	st := Status{
		State:       m.state,
		Loaded:      m.state == StateReady && m.eng != nil,
		VisionLoaded: m.vis != nil,
		InFlight:    m.inFlight.Load(),
		IdleSec:     time.Since(m.lastActive).Seconds(),
		LastLoadSec: m.lastLoadSec,
		UnloadCount: m.unloadCount,
	}
	if m.vis != nil {
		st.VisionLoadSec = m.vis.LoadDurationS
	}
	if m.eng != nil {
		st.Phase2RAMReady = m.eng.Metrics.Phase2RAMReady.Load()
		st.VisionGateWaitSec = m.eng.Metrics.VisionGateWaitSec
		st.VRAMExperts = m.eng.Metrics.VRAMExpertCount
		st.RAMExperts = m.eng.Metrics.RAMExpertCount
		st.VRAMExpertSegs = m.eng.Metrics.VRAMExpertSegs
		st.RAMExpertSegs = m.eng.Metrics.RAMExpertSegs
	}
	return st
}

// EngineSnapshot returns the currently loaded Engine without triggering a load (nil if unloaded).
func (m *Manager) EngineSnapshot() *engine.Engine {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.eng
}
