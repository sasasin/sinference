package lifecycle

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/tokenizer"
)

func TestPhase6ElasticPressureUnloadAndTransparentReload(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	// Start with fast 4-seg VRAM config, floor=2 segs (1024 MiB), short 2s pressure-unload timer for E2E verification.
	mgr, err := NewManager(Config{
		EngineOpts: engine.Options{
			Shard1Path:          testShard1,
			Shard2Path:          testShard2,
			PLEPath:             testPLE,
			ProfilePath:         testProfile,
			KeepVRAMMiB:         2048,
			MaxVRAMSegments:     4,
			ElasticVRAMFloorMiB: 1024,
			CopyRAMExperts:      false,
			KVResidentCells:     2048,
			DisableSpeculative:  true,
		},
		LazyLoad: false,
		Elastic: elastic.Config{
			VRAMKeepMiB:       1280,
			SysRAMKeepMiB:     0,
			PressureUnloadSec: 2,
			TickInterval:      250 * time.Millisecond,
			DwellDuration:     500 * time.Millisecond,
			QuietDuration:     500 * time.Millisecond,
			StepGapDuration:   500 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	st0 := mgr.ElasticStatus()
	t.Logf("Loaded: vramSegs=%d/%d vramFree=%dMiB vramTotal=%dMiB atVRAMFloor=%v",
		st0.VRAMSegs, st0.VRAMMaxSegs, st0.VRAMFreeMiB, st0.VRAMTotalMiB, st0.AtVRAMFloor)
	if !st0.Loaded || st0.VRAMSegs != 4 {
		t.Fatalf("expected loaded with 4 segs, got %+v", st0)
	}

	// Set manual VRAM reserve higher than total GPU VRAM (simulating extreme external VRAM pressure
	// that cannot be satisfied even after shrinking to floor = 2 segs / 1024 MiB!).
	extremeReserve := st0.VRAMTotalMiB + 2048
	stPostManual := mgr.SetManualVRAMReserve(extremeReserve)
	t.Logf("After extreme manual reserve (%d MiB): vramSegs=%d atVRAMFloor=%v effKeep=%d",
		extremeReserve, stPostManual.VRAMSegs, stPostManual.AtVRAMFloor, stPostManual.EffectiveVRAMKeep)
	if stPostManual.VRAMSegs != 2 || !stPostManual.AtVRAMFloor {
		t.Fatalf("expected immediate shrink to VRAM floor (2 segs, atVRAMFloor=true), got %+v", stPostManual)
	}

	// Wait for Phase 4 extreme-pressure early idle-unload (2s timer driven by real background watchdog!)
	deadline := time.Now().Add(8 * time.Second)
	var stUnloaded elastic.Status
	for time.Now().Before(deadline) {
		stUnloaded = mgr.ElasticStatus()
		if !stUnloaded.Loaded {
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Logf("Post Phase-4 unload: loaded=%v unloadCount=%d reason=%q",
		stUnloaded.Loaded, stUnloaded.PressureUnloadCount, stUnloaded.LastUnloadReason)
	if stUnloaded.Loaded || stUnloaded.PressureUnloadCount < 1 || stUnloaded.LastUnloadReason != "vram" {
		t.Fatalf("Phase 4 extreme-pressure early unload did not fire as expected: %+v", stUnloaded)
	}

	// Clear manual reserve and send a real inference request via Acquire() -> MUST transparently reload & respond!
	mgr.SetManualVRAMReserve(0)
	tReload := time.Now()
	eng, _, err := mgr.Acquire()
	if err != nil {
		t.Fatalf("Acquire after pressure unload: %v", err)
	}
	p := tokenizer.FormatChatPrompt("", "What is the capital of Japan? Answer in one word.", false)
	res, err := eng.Generate(engine.GenerateRequest{
		PromptTokens: eng.Tokenizer.Encode(p, true),
		MaxTokens:    12,
		Sampling:     engine.SamplingParams{Temperature: 0},
	})
	mgr.Release()
	if err != nil {
		t.Fatalf("Generate after transparent reload: %v", err)
	}
	out := eng.Tokenizer.Decode(res.Tokens, true)
	t.Logf("Transparent reload + response in %.2fs: %q", time.Since(tReload).Seconds(), out)
	if !strings.Contains(out, "Tokyo") {
		t.Fatalf("unexpected output after reload: %q", out)
	}
	if stReloaded := mgr.ElasticStatus(); !stReloaded.Loaded || stReloaded.PressureUnloadCount < 1 {
		t.Fatalf("expected loaded=true and preserved unloadCount, got %+v", stReloaded)
	}
}

func TestPhase6ExternalVulkanPressureAutoShrinkAndGrow(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	// Start with 8 VRAM segments (4 GiB) and auto VRAM keep calibrated to trigger on a real 4 GiB external GPU allocation.
	mgr, err := NewManager(Config{
		EngineOpts: engine.Options{
			Shard1Path:          testShard1,
			Shard2Path:          testShard2,
			PLEPath:             testPLE,
			ProfilePath:         testProfile,
			KeepVRAMMiB:         2048,
			MaxVRAMSegments:     8,
			ElasticVRAMFloorMiB: 1024,
			CopyRAMExperts:      false,
			KVResidentCells:     2048,
			DisableSpeculative:  true,
		},
		LazyLoad: false,
		Elastic: elastic.Config{
			VRAMKeepMiB:       1280,
			SysRAMKeepMiB:     0,
			PressureUnloadSec: 30,
			TickInterval:      200 * time.Millisecond,
			DwellDuration:     600 * time.Millisecond,
			QuietDuration:     800 * time.Millisecond,
			StepGapDuration:   400 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	st0 := mgr.ElasticStatus()
	t.Logf("Initial: vramSegs=%d/%d vramFree=%dMiB", st0.VRAMSegs, st0.VRAMMaxSegs, st0.VRAMFreeMiB)
	if st0.VRAMSegs != 8 {
		t.Fatalf("expected 8 initial VRAM segs, got %d", st0.VRAMSegs)
	}

	// Verify idle-only Principle #1: while Acquire() is held, StepElasticNow MUST NOT intervene!
	_, _, err = mgr.Acquire()
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	if act := mgr.StepElasticNow(time.Now()); act != elastic.ActionNone {
		mgr.Release()
		t.Fatalf("elastic intervened while request in flight: %s", act)
	}
	mgr.Release()

	// Calibrate effective keep just below current free VRAM (free - 1500 MiB) so a real 4 GiB external GPU allocation
	// pushes free VRAM ~2.5 GiB below keep -> automatic shrink -> freeing the 4 GiB external app triggers 1-seg/step grow!
	if st0.VRAMFreeMiB < 6000 {
		t.Skipf("not enough free VRAM (%d MiB) for 4 GiB external pressure test", st0.VRAMFreeMiB)
	}
	targetKeep := st0.VRAMFreeMiB - 1500
	mgr.elasticCtrl.SetManualReserve(targetKeep)
	t.Logf("Calibrated keep=%d MiB (free=%d MiB); allocating 4 GiB external Vulkan DEVICE_LOCAL pressure...", targetKeep, st0.VRAMFreeMiB)

	extCtx, err := hsa.NewContext()
	if err != nil {
		t.Fatalf("external hsa.NewContext: %v", err)
	}
	defer extCtx.Close()

	var extBufs []*hsa.Buffer
	for i := range 8 { // 8 x 512 MiB = 4 GiB real GDDR6 VRAM pressure!
		b, err := extCtx.AllocVRAM(512 << 20)
		if err != nil {
			for _, eb := range extBufs {
				eb.Free()
			}
			t.Fatalf("alloc external pressure buf %d: %v", i, err)
		}
		extBufs = append(extBufs, b)
	}

	// Wait for real background watchdog to detect external VRAM pressure and auto-shrink!
	deadline := time.Now().Add(8 * time.Second)
	var stShrunk elastic.Status
	for time.Now().Before(deadline) {
		stShrunk = mgr.ElasticStatus()
		if stShrunk.VRAMShrinkCount > 0 && stShrunk.VRAMSegs < 8 {
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Logf("Under 4 GiB external GPU pressure: vramSegs=%d->%d spillSegs=%d vramFree=%dMiB shrinkCount=%d",
		st0.VRAMSegs, stShrunk.VRAMSegs, stShrunk.SpillSegs, stShrunk.VRAMFreeMiB, stShrunk.VRAMShrinkCount)
	if stShrunk.VRAMSegs >= 8 || stShrunk.VRAMShrinkCount == 0 || stShrunk.SpillSegs == 0 {
		for _, eb := range extBufs {
			eb.Free()
		}
		t.Fatalf("expected automatic VRAM shrink with spill under external GPU pressure, got %+v", stShrunk)
	}

	// Release external 4 GiB GPU pressure -> watchdog MUST automatically grow VRAM back to 8/8 (1 seg per step_gap)!
	for _, eb := range extBufs {
		eb.Free()
	}
	extBufs = nil
	t.Logf("Released 4 GiB external GPU pressure; waiting for automatic 1-seg/step VRAM recovery...")

	deadline = time.Now().Add(12 * time.Second)
	var stGrown elastic.Status
	for time.Now().Before(deadline) {
		stGrown = mgr.ElasticStatus()
		if stGrown.VRAMSegs >= 8 {
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	t.Logf("After external GPU exit: vramSegs=%d/%d spillSegs=%d growCount=%d vramFree=%dMiB",
		stGrown.VRAMSegs, stGrown.VRAMMaxSegs, stGrown.SpillSegs, stGrown.VRAMGrowCount, stGrown.VRAMFreeMiB)
	if stGrown.VRAMSegs != 8 || stGrown.VRAMGrowCount == 0 || stGrown.SpillSegs != 0 {
		t.Fatalf("expected full automatic VRAM recovery & spill reclamation, got %+v", stGrown)
	}
}
