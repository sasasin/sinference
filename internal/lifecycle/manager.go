package lifecycle

import (
	"time"

	"github.com/sasasin/sinference-core/elastic"
	corelc "github.com/sasasin/sinference-core/lifecycle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/vision"
)

type State = corelc.State
type Status = corelc.Status

const (
	StateUnloaded  = corelc.StateUnloaded
	StateLoading   = corelc.StateLoading
	StateReady     = corelc.StateReady
	StateUnloading = corelc.StateUnloading
)

// Config configures the Qwen3.8 Engine + Vision lifecycle manager backed by sinference-core/lifecycle.
type Config struct {
	EngineOpts    engine.Options
	MMProjPath    string
	LazyLoad      bool
	IdleUnloadSec int
	Elastic       elastic.Config
}

// Manager wraps sinference-core/lifecycle.Manager with Qwen3.8 Engine and Vision loaders.
type Manager struct {
	core *corelc.Manager
}

func unloadedSnapshot() elastic.Snapshot {
	vTot, _, vFree, _ := engine.ReadSysfsVRAM()
	return elastic.Snapshot{
		Loaded:         false,
		VRAMTotalBytes: vTot,
		VRAMFreeBytes:  vFree,
		RAMAvailBytes:  engine.ReadMemAvailableBytes(),
	}
}

func NewManager(cfg Config) (*Manager, error) {
	var loadVision func() (corelc.VisionEncoder, error)
	if cfg.MMProjPath != "" {
		mmPath := cfg.MMProjPath
		loadVision = func() (corelc.VisionEncoder, error) {
			return vision.Load(mmPath)
		}
	}
	baseOpts := cfg.EngineOpts
	coreMgr, err := corelc.NewManager(corelc.Config{
		LoadEngine: func(visionGate <-chan struct{}) (corelc.Engine, error) {
			opts := baseOpts
			opts.VisionGate = visionGate
			eng, err := engine.Load(opts)
			if err != nil {
				return nil, err
			}
			return eng.WrapCore(), nil
		},
		LoadVision:       loadVision,
		UnloadedSnapshot: unloadedSnapshot,
		LazyLoad:         cfg.LazyLoad,
		IdleUnloadSec:    cfg.IdleUnloadSec,
		Elastic:          cfg.Elastic,
	})
	if err != nil {
		return nil, err
	}
	return &Manager{core: coreMgr}, nil
}

// Core exposes the underlying sinference-core/lifecycle.Manager.
func (m *Manager) Core() *corelc.Manager {
	if m == nil {
		return nil
	}
	return m.core
}

func (m *Manager) Close()                                      { m.core.Close() }
func (m *Manager) Load() error                                 { return m.core.Load() }
func (m *Manager) Unload() error                               { return m.core.Unload() }
func (m *Manager) LoadVision() error                           { return m.core.LoadVision() }
func (m *Manager) UnloadVision() error                         { return m.core.UnloadVision() }
func (m *Manager) Release()                                    { m.core.Release() }
func (m *Manager) Status() Status                              { return m.core.Status() }
func (m *Manager) ElasticStatus() elastic.Status               { return m.core.ElasticStatus() }
func (m *Manager) StepElasticNow(now time.Time) elastic.Action { return m.core.StepElasticNow(now) }
func (m *Manager) SetManualVRAMReserve(reserveMiB uint64) elastic.Status {
	return m.core.SetManualVRAMReserve(reserveMiB)
}

func (m *Manager) Acquire() (*engine.Engine, *vision.Encoder, error) {
	ce, cv, err := m.core.Acquire()
	if err != nil {
		return nil, nil, err
	}
	var eng *engine.Engine
	if wrapped, ok := ce.(*engine.CoreEngine); ok {
		eng = wrapped.Eng
	}
	var vis *vision.Encoder
	if cv != nil {
		vis, _ = cv.(*vision.Encoder)
	}
	return eng, vis, nil
}

func (m *Manager) EngineSnapshot() *engine.Engine {
	if wrapped, ok := m.core.EngineSnapshot().(*engine.CoreEngine); ok {
		return wrapped.Eng
	}
	return nil
}
