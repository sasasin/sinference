package lifecycle

import (
	"bytes"
	"errors"
	"log"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/vision"
)

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func (b *lockedBuffer) Len() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Len()
}

func (b *lockedBuffer) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf.Reset()
}

func TestLifecycleLoadStartReadyReloadAndIdleUnloadLogs(t *testing.T) {
	var buf lockedBuffer
	origOut := log.Writer()
	origFlags := log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() {
		log.SetOutput(origOut)
		log.SetFlags(origFlags)
	}()

	prevDiag := diag.Set(diag.Lifecycle)
	defer diag.Set(prevDiag)

	mgr, err := NewManager(Config{
		MMProjPath:    "/fake/mmproj.gguf",
		LazyLoad:      true,
		IdleUnloadSec: 1,
		Elastic: elastic.Config{
			TickInterval: 20 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	mgr.loadEngineFn = func(opts engine.Options) (*engine.Engine, error) {
		if opts.VisionGate != nil {
			<-opts.VisionGate
		}
		eng := &engine.Engine{}
		eng.Metrics.Phase2RAMReady.Store(true)
		eng.Metrics.VisionGateWaitSec = 0.05
		return eng, nil
	}
	mgr.loadVisionFn = func(string) (*vision.Encoder, error) {
		return &vision.Encoder{LoadDurationS: 0.42}, nil
	}

	// 1. First lazy Acquire triggers load_start -> load_ready with reload=false.
	if _, _, err := mgr.Acquire(); err != nil {
		t.Fatalf("Acquire #1: %v", err)
	}
	mgr.Release()

	out := buf.String()
	for _, want := range []string{
		"[lifecycle] event=load_start reload=false lazy=true vision=true",
		"[lifecycle] event=load_ready reload=false",
		"vision=true vision_s=0.42 gate_wait_s=0.05",
		"vram_experts=0 vram_segs=0 ram_experts=0 ram_segs=0 phase2_ram_ready=true",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("initial load logs missing %q:\n%s", want, out)
		}
	}
	buf.Reset()

	// 2. Subsequent Acquire while already ready must NOT emit load_start/load_ready.
	if _, _, err := mgr.Acquire(); err != nil {
		t.Fatalf("Acquire #2: %v", err)
	}
	mgr.Release()
	if buf.Len() != 0 {
		t.Fatalf("expected no lifecycle logs when already loaded, got %q", buf.String())
	}

	// 3. Backdate lastActive to trigger idleWatchdog idle-unload cleanly.
	mgr.mu.Lock()
	mgr.lastActive = time.Now().Add(-2 * time.Second)
	mgr.mu.Unlock()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if !mgr.Status().Loaded && strings.Contains(buf.String(), "event=idle_unload") {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	out = buf.String()
	for _, want := range []string{
		"[lifecycle] event=idle_unload",
		"timeout_s=1",
		"unload_count=1",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("idle_unload log missing %q:\n%s", want, out)
		}
	}
	buf.Reset()

	// 4. Next Acquire after idle-unload must emit reload=true for load_start and load_ready.
	if _, _, err := mgr.Acquire(); err != nil {
		t.Fatalf("Acquire #3 (reload): %v", err)
	}
	mgr.Release()

	out = buf.String()
	for _, want := range []string{
		"[lifecycle] event=load_start reload=true lazy=true vision=true",
		"[lifecycle] event=load_ready reload=true",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("reload logs missing %q:\n%s", want, out)
		}
	}
}

func TestLifecycleLoadFailedLog(t *testing.T) {
	var buf lockedBuffer
	origOut := log.Writer()
	origFlags := log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() {
		log.SetOutput(origOut)
		log.SetFlags(origFlags)
	}()

	prevDiag := diag.Set(diag.Lifecycle)
	defer diag.Set(prevDiag)

	mgr, err := NewManager(Config{
		LazyLoad: true,
		Elastic: elastic.Config{
			TickInterval: 50 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	mgr.loadEngineFn = func(engine.Options) (*engine.Engine, error) {
		return nil, errors.New("boom")
	}

	if err := mgr.Load(); err == nil {
		t.Fatalf("expected Load error")
	}
	out := buf.String()
	for _, want := range []string{
		"[lifecycle] event=load_start reload=false lazy=true vision=false",
		"[lifecycle] event=load_failed reload=false",
		"err=engine load: boom",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("load_failed logs missing %q:\n%s", want, out)
		}
	}
}

func TestLifecycleLogsSuppressedWhenDiagDisabled(t *testing.T) {
	var buf lockedBuffer
	origOut := log.Writer()
	origFlags := log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() {
		log.SetOutput(origOut)
		log.SetFlags(origFlags)
	}()

	prevDiag := diag.Set(diag.None)
	defer diag.Set(prevDiag)

	mgr, err := NewManager(Config{
		LazyLoad:      true,
		IdleUnloadSec: 1,
		Elastic: elastic.Config{
			TickInterval: 20 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	mgr.loadEngineFn = func(engine.Options) (*engine.Engine, error) {
		return &engine.Engine{}, nil
	}
	if _, _, err := mgr.Acquire(); err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	mgr.Release()

	mgr.mu.Lock()
	mgr.lastActive = time.Now().Add(-2 * time.Second)
	mgr.mu.Unlock()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if !mgr.Status().Loaded {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if mgr.Status().Loaded {
		t.Fatalf("expected idle unload to complete")
	}
	if buf.Len() != 0 {
		t.Fatalf("expected no [lifecycle] logs when diag=off, got %q", buf.String())
	}
}
