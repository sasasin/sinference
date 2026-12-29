package server

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/sinference/internal/envcheck"
)

// TelemetryEvent carries post-request metrics collected completely outside the decode hot path.
type TelemetryEvent struct {
	DecodeToks    int
	DecodeSec     float64
	Tokens        []int32
	VRAMUsedBytes uint64
	ProcessRSSKB  uint64
	OSCachedKB    uint64
}

// PassiveTelemetry monitors completed requests for silent runtime degradation
// (VRAM/RSS leaks, OS page-cache bloat, sudden decode throughput drops, and repetition collapse).
type PassiveTelemetry struct {
	mu       sync.Mutex
	now      func() time.Time
	cooldown time.Duration
	lastWarn map[string]time.Time

	vramStreak int
	vramStart  uint64
	vramPrev   uint64

	rssStreak int
	rssStart  uint64
	rssPrev   uint64

	hasCacheBase bool
	cacheBaseKB  uint64

	tpsEMA     float64
	tpsSamples int
}

func newPassiveTelemetry() *PassiveTelemetry {
	return &PassiveTelemetry{
		now:      time.Now,
		cooldown: 60 * time.Second,
		lastWarn: make(map[string]time.Time),
	}
}

func (pt *PassiveTelemetry) emit(code, msg string, out *[]string) {
	ts := pt.now()
	if last, ok := pt.lastWarn[code]; ok && ts.Sub(last) < pt.cooldown {
		return
	}
	pt.lastWarn[code] = ts
	*out = append(*out, fmt.Sprintf("[telemetry] WARN [%s] %s", code, msg))
}

func hasLongTokenRepeat(tokens []int32, minRun int) (int32, int, bool) {
	if len(tokens) < minRun {
		return 0, 0, false
	}
	run := 1
	for i := 1; i < len(tokens); i++ {
		if tokens[i] == tokens[i-1] {
			run++
			if run >= minRun {
				return tokens[i], run, true
			}
		} else {
			run = 1
		}
	}
	return 0, 0, false
}

// Observe inspects a single completed request event and returns any warning lines to log.
func (pt *PassiveTelemetry) Observe(ev TelemetryEvent) []string {
	if pt == nil {
		return nil
	}
	pt.mu.Lock()
	defer pt.mu.Unlock()

	var warns []string

	// 1. VRAM monotonic growth (5 consecutive increases & >512 MiB above streak start)
	if ev.VRAMUsedBytes > 0 {
		if pt.vramPrev == 0 || ev.VRAMUsedBytes <= pt.vramPrev {
			pt.vramStreak = 0
			pt.vramStart = ev.VRAMUsedBytes
		} else {
			pt.vramStreak++
			if pt.vramStreak >= 5 && ev.VRAMUsedBytes-pt.vramStart > (512<<20) {
				pt.emit("vram_monotonic_growth",
					fmt.Sprintf("VRAM used grew across %d consecutive requests (+%d MiB, now %d MiB)",
						pt.vramStreak, (ev.VRAMUsedBytes-pt.vramStart)>>20, ev.VRAMUsedBytes>>20),
					&warns)
			}
		}
		pt.vramPrev = ev.VRAMUsedBytes
	}

	// 2. Process RSS monotonic growth (5 consecutive increases & >1 GiB above streak start)
	if ev.ProcessRSSKB > 0 {
		if pt.rssPrev == 0 || ev.ProcessRSSKB <= pt.rssPrev {
			pt.rssStreak = 0
			pt.rssStart = ev.ProcessRSSKB
		} else {
			pt.rssStreak++
			if pt.rssStreak >= 5 && ev.ProcessRSSKB-pt.rssStart > (1<<20) {
				pt.emit("rss_monotonic_growth",
					fmt.Sprintf("process RSS grew across %d consecutive requests (+%d MiB, now %d MiB)",
						pt.rssStreak, (ev.ProcessRSSKB-pt.rssStart)>>10, ev.ProcessRSSKB>>10),
					&warns)
			}
		}
		pt.rssPrev = ev.ProcessRSSKB
	}

	// 3. OS page cache bloat (>2 GiB above initial baseline)
	if ev.OSCachedKB > 0 {
		if !pt.hasCacheBase {
			pt.hasCacheBase = true
			pt.cacheBaseKB = ev.OSCachedKB
		} else if ev.OSCachedKB > pt.cacheBaseKB && ev.OSCachedKB-pt.cacheBaseKB > (2<<20) {
			pt.emit("pagecache_growth",
				fmt.Sprintf("OS page cache grew +%d MiB above baseline (now %d MiB; verify O_DIRECT)",
					(ev.OSCachedKB-pt.cacheBaseKB)>>10, ev.OSCachedKB>>10),
				&warns)
		}
	}

	// 4. Sudden decode throughput drop (<50% of established EMA for >=32 generated tokens)
	if ev.DecodeToks >= 32 && ev.DecodeSec > 0 {
		tps := float64(ev.DecodeToks) / ev.DecodeSec
		if pt.tpsSamples < 3 {
			if pt.tpsSamples == 0 {
				pt.tpsEMA = tps
			} else {
				pt.tpsEMA = pt.tpsEMA*0.5 + tps*0.5
			}
			pt.tpsSamples++
		} else {
			if tps < pt.tpsEMA*0.5 {
				pt.emit("decode_speed_drop",
					fmt.Sprintf("decode throughput %.1f tok/s < 50%% of EMA %.1f tok/s", tps, pt.tpsEMA),
					&warns)
			}
			pt.tpsEMA = pt.tpsEMA*0.8 + tps*0.2
		}
	}

	// 5. Degenerate token repetition collapse (>=64 identical consecutive tokens)
	if tok, run, ok := hasLongTokenRepeat(ev.Tokens, 64); ok {
		pt.emit("token_repeat_collapse",
			fmt.Sprintf("token %d repeated %d consecutive times", tok, run),
			&warns)
	}

	return warns
}

func readOSMemSnapshot() (rssKB, cachedKB uint64) {
	if r, _, err := envcheck.ReadSelfSmapsRollup(); err == nil {
		rssKB = r
	}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(line, "Cached:") {
				if fields := strings.Fields(line); len(fields) >= 2 {
					if v, err2 := strconv.ParseUint(fields[1], 10, 64); err2 == nil {
						cachedKB = v
						break
					}
				}
			}
		}
	}
	return rssKB, cachedKB
}
