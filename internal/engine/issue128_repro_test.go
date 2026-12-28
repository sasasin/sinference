package engine

import (
	"os"
	"testing"
	"time"
)

func TestIssue128ReproSealKV960KPP2048Spike(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 repro in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	eng, err := Load(Options{
		Shard1Path:       testShard1,
		Shard2Path:       testShard2,
		PLEPath:          testPLE,
		ProfilePath:      testProfile,
		ESPPath:          testESP,
		KeepVRAMMiB:      1280,
		CopyRAMExperts:   true,
		KVResidentCells:  32768,
		KVQuant:          "sealkv42",
		MaxContextLength: 1048576,
	})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer eng.Close()

	st := eng.activeSession
	toks := make([]int32, 20480)
	for i := range toks {
		toks[i] = int32(100 + (i % 5000))
	}
	if _, err := eng.PrefillChunk(st, toks[:16384], false, false); err != nil {
		t.Fatalf("seed 16K: %v", err)
	}
	extendSessionToPos(t, eng, st, 964648)
	if err := eng.SaveCheckpoint(st); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	cp := st.checkpoints[len(st.checkpoints)-1]
	// Reclaim workspace just like Decode/post-ctx_pp does in Issue #63 before chatcmpl-5!
	eng.reclaimAutoSpilledPrefillVRAM(st.Pos)
	if err := eng.RestoreCheckpoint(st, cp); err != nil {
		t.Fatalf("RestoreCheckpoint: %v", err)
	}

	addToks := make([]int32, 20441)
	for i := range addToks {
		addToks[i] = int32(500 + (i % 4000))
	}
	eng.ProfilePrefill = &PrefillProfile{}
	t0 := time.Now()
	if _, err := eng.PrefillChunk(st, addToks, true, false); err != nil {
		t.Fatalf("PrefillChunk(20441): %v", err)
	}
	dt := time.Since(t0).Seconds() * 1000
	p := eng.ProfilePrefill
	wsMaxT := 0
	if eng.pf != nil && eng.pf.ws != nil {
		wsMaxT = eng.pf.ws.MaxTokens()
	}
	t.Logf("Post-Reclaim Result: %.1f ms (%.1f tok/s) | chunks=%d wsMaxT=%d sealMode=%d | Ready=%.1f GDN=%.1f QSA=%.1f MoE=%.1f",
		dt, 20441.0/(dt/1000.0), p.Chunks, wsMaxT, eng.sealPfStageMode, p.ReadyMS, p.GDNMS, p.QSAMS, p.MoEMS)
	if p.Chunks > 2 {
		t.Fatalf("unexpected chunk split regression: chunks=%d (want <= 2)", p.Chunks)
	}
	if wsMaxT < 16384 {
		t.Fatalf("unexpected small wsMaxT: %d (want >= 16384)", wsMaxT)
	}
	if dt >= 5500 {
		t.Fatalf("unexpected spike duration: %.1f ms (want < 5500 ms)", dt)
	}
}
