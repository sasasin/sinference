package server

import (
	"strings"
	"testing"
	"time"
)

func TestPassiveTelemetryDetectsAllAnomalies(t *testing.T) {
	now := time.Date(2026, 12, 29, 20, 0, 0, 0, time.UTC)
	pt := newPassiveTelemetry()
	pt.now = func() time.Time { return now }

	// Normal requests must emit zero warnings.
	for i := 0; i < 6; i++ {
		ws := pt.Observe(TelemetryEvent{
			DecodeToks:    64,
			DecodeSec:     0.5, // 128 tok/s
			Tokens:        []int32{1, 2, 3, 4, 5},
			VRAMUsedBytes: 20 << 30,
			ProcessRSSKB:  4 << 20,
			OSCachedKB:    2 << 20,
		})
		if len(ws) != 0 {
			t.Fatalf("unexpected warning on healthy request %d: %v", i, ws)
		}
	}

	// 1. VRAM monotonic growth (>512 MiB over 5 consecutive increases)
	var vramWarn bool
	for i := 1; i <= 5; i++ {
		ws := pt.Observe(TelemetryEvent{VRAMUsedBytes: (20 << 30) + uint64(i)*150<<20})
		for _, w := range ws {
			if strings.Contains(w, "vram_monotonic_growth") {
				vramWarn = true
			}
		}
	}
	if !vramWarn {
		t.Fatalf("expected vram_monotonic_growth warning")
	}

	// 2. RSS monotonic growth (>1 GiB over 5 consecutive increases)
	var rssWarn bool
	for i := 1; i <= 5; i++ {
		ws := pt.Observe(TelemetryEvent{ProcessRSSKB: (4 << 20) + uint64(i)*300<<10})
		for _, w := range ws {
			if strings.Contains(w, "rss_monotonic_growth") {
				rssWarn = true
			}
		}
	}
	if !rssWarn {
		t.Fatalf("expected rss_monotonic_growth warning")
	}

	// 3. OS page cache bloat (>2 GiB above baseline)
	wsCache := pt.Observe(TelemetryEvent{OSCachedKB: 5 << 20})
	if len(wsCache) == 0 || !strings.Contains(wsCache[0], "pagecache_growth") {
		t.Fatalf("expected pagecache_growth warning, got %v", wsCache)
	}

	// 4. Decode speed drop (<50% of 128 tok/s EMA)
	wsSpeed := pt.Observe(TelemetryEvent{DecodeToks: 64, DecodeSec: 2.0}) // 32 tok/s
	if len(wsSpeed) == 0 || !strings.Contains(wsSpeed[0], "decode_speed_drop") {
		t.Fatalf("expected decode_speed_drop warning, got %v", wsSpeed)
	}

	// 5. Degenerate token repetition (>=64 identical consecutive tokens)
	rep := make([]int32, 70)
	for i := range rep {
		rep[i] = 42
	}
	wsRep := pt.Observe(TelemetryEvent{Tokens: rep})
	if len(wsRep) == 0 || !strings.Contains(wsRep[0], "token_repeat_collapse") {
		t.Fatalf("expected token_repeat_collapse warning, got %v", wsRep)
	}

	// Cooldown suppresses duplicate warning within 60s, re-emits after 61s.
	if wsDup := pt.Observe(TelemetryEvent{Tokens: rep}); len(wsDup) != 0 {
		t.Fatalf("expected cooldown to suppress duplicate warning, got %v", wsDup)
	}
	now = now.Add(61 * time.Second)
	if wsAfter := pt.Observe(TelemetryEvent{Tokens: rep}); len(wsAfter) == 0 {
		t.Fatalf("expected warning after cooldown expired")
	}
}
