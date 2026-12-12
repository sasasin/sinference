package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/server"
)

const (
	defaultShard1  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	defaultShard2  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	defaultShard3  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	defaultProfile    = "/home/sasasin/.local/share/strata/components/control/0.1.77.5/data/expert-profile.bin"
	defaultESP        = "/home/sasasin/.local/share/strata/Strata-data/control/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
	defaultMMProj     = "/home/sasasin/.local/share/strata/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
	defaultMTP        = "/home/sasasin/.local/share/strata/Strata-data/mtp/mtp-q2_0.gguf"
	defaultDraftVocab = "/home/sasasin/.local/share/strata/Strata-data/mtp/draft_vocab_ja_en_code.bin"
)

func main() {
	addr := flag.String("listen", "127.0.0.1:8080", "HTTP listen address")
	shard1 := flag.String("shard1", defaultShard1, "path to GGUF shard 1")
	shard2 := flag.String("shard2", defaultShard2, "path to GGUF shard 2")
	shard3 := flag.String("shard3", defaultShard3, "path to GGUF shard 3 (PLE)")
	profile := flag.String("profile", defaultProfile, "path to expert-profile.bin")
	esp := flag.String("esp", defaultESP, "optional path to ESP controlvector GGUF (empty to disable)")
	mmproj := flag.String("mmproj", defaultMMProj, "optional path to Vision mmproj GGUF (empty to disable)")
	mtp := flag.String("mtp", defaultMTP, "optional path to MTP Q2_0 drafter GGUF (empty to disable)")
	draftVocab := flag.String("draft-vocab", defaultDraftVocab, "optional path to 58,625-word narrowed draft vocab binary")
	adaptSwaps := flag.Int("adapt-swaps", 4, "max adaptive VRAM/RAM expert swaps per window (0 = disable adaptive cache)")
	disableSpec := flag.Bool("disable-speculative", false, "disable speculative decoding (MTP + Suffix + Shadow Automaton)")
	keepVRAM := flag.Uint64("vram-keep-mib", 2048, "VRAM headroom to reserve for OS/GUI (MiB)")
	maxVRAMSegs := flag.Int("max-vram-segs", 0, "optional cap on 512 MiB VRAM expert segments (0 = auto fill)")
	copyRAM := flag.Bool("copy-ram-experts", true, "Phase 2 background O_DIRECT copy of complement experts into off-heap mmap segments")
	kvCells := flag.Int("kv-resident", 32768, "VRAM resident KV cells per QSA layer")
	maxCtx := flag.Int("max-ctx", 262144, "maximum context length (262144 native, 1048576 enables 1M YaRN factor=4)")
	kvQuant := flag.String("kv-quant", "int8", "KV cache quantization mode: int8 (default), k8v4 (-22.3% mem), q4_0 (-44.6% mem)")
	optIn := flag.Int("optin", 1, "Prefill quality/speed mode: 1 = fast INT8/Q16 OPTIN (default), 0 = strict deterministic FP32/FP16 Prefill")
	cpuWorkers := flag.Int("cpu-workers", 0, "physical-core AVX2 miss workers (0 = auto)")
	lazyLoad := flag.Bool("lazy-load", false, "start HTTP server immediately and load model on first request or POST /v1/load")
	idleUnload := flag.Int("idle-unload", 0, "automatically unload model after N idle seconds (0 = disabled)")
	elasticVRAMKeep := flag.Uint64("elastic-vram-keep-mib", 0, "declarative target free VRAM headroom in MiB (0 = disabled; typical 1280)")
	elasticSysRAMKeep := flag.Uint64("elastic-sysram-keep-mib", 0, "declarative target MemAvailable SysRAM headroom in MiB (0 = disabled; typical 4096)")
	elasticPressureUnload := flag.Int("elastic-pressure-unload-s", 30, "early idle-unload after N seconds of extreme pressure at floor (0 = disabled)")
	flag.Parse()

	explicitFlags := make(map[string]bool)
	flag.Visit(func(f *flag.Flag) {
		explicitFlags[f.Name] = true
	})
	if err := validateElasticFlags(explicitFlags, *elasticVRAMKeep, *elasticSysRAMKeep, *elasticPressureUnload); err != nil {
		log.Fatalf("flag error: %v", err)
	}

	effKeepVRAM := *keepVRAM
	if *elasticVRAMKeep > 0 {
		effKeepVRAM = *elasticVRAMKeep
	}

	adaptCfg := engine.DefaultAdaptConfig()
	if *adaptSwaps <= 0 {
		adaptCfg.Enabled = false
	} else {
		adaptCfg.MaxSwaps = *adaptSwaps
	}

	elasticCfg := elastic.Config{
		VRAMKeepMiB:       *elasticVRAMKeep,
		SysRAMKeepMiB:     *elasticSysRAMKeep,
		PressureUnloadSec: *elasticPressureUnload,
	}

	log.Printf("sinference starting (listen=%s, lazy=%v, idle-unload=%ds, vram-keep=%d MiB, elastic-vram=%d MiB, elastic-sysram=%d MiB, pressure-unload=%ds, vision=%v, mtp=%v, spec=%v, adapt=%v)",
		*addr, *lazyLoad, *idleUnload, effKeepVRAM, *elasticVRAMKeep, *elasticSysRAMKeep, *elasticPressureUnload, *mmproj != "", *mtp != "", !*disableSpec, adaptCfg.Enabled)

	mgr, err := lifecycle.NewManager(lifecycle.Config{
		EngineOpts: engine.Options{
			Shard1Path:           *shard1,
			Shard2Path:           *shard2,
			Shard3Path:           *shard3,
			ProfilePath:          *profile,
			ESPPath:              *esp,
			MTPPath:              *mtp,
			DraftVocabPath:       *draftVocab,
			KeepVRAMMiB:          effKeepVRAM,
			ElasticSysRAMKeepMiB: *elasticSysRAMKeep,
			MaxVRAMSegments:      *maxVRAMSegs,
			CopyRAMExperts:       *copyRAM,
			KVResidentCells:      *kvCells,
			MaxContextLength:     *maxCtx,
			KVQuant:              *kvQuant,
			DeterministicPrefill: *optIn == 0,
			CPUWorkers:           *cpuWorkers,
			DisableSpeculative:   *disableSpec,
			Adapt:                adaptCfg,
		},
		MMProjPath:    *mmproj,
		LazyLoad:      *lazyLoad,
		IdleUnloadSec: *idleUnload,
		Elastic:       elasticCfg,
	})
	if err != nil {
		log.Fatalf("lifecycle init failed: %v", err)
	}
	defer mgr.Close()

	st := mgr.Status()
	if st.Loaded {
		log.Printf("READY in %.2fs (vision=%.2fs, gateWait=%.2fs) | Tier1 VRAM: %d experts (%d x 512MiB segs) | Tier2 RAM: %d experts (phase2=%v)",
			st.LastLoadSec, st.VisionLoadSec, st.VisionGateWaitSec,
			st.VRAMExperts, st.VRAMExpertSegs, st.RAMExperts, st.Phase2RAMReady)
	} else {
		log.Printf("READY (lazy-load: unloaded, awaiting first request or POST /v1/load)")
	}

	srv := &http.Server{
		Addr:    *addr,
		Handler: server.NewWithManager(mgr),
	}

	go func() {
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		<-sigCh
		log.Printf("shutting down...")
		_ = srv.Close()
	}()

	fmt.Printf("Listening on http://%s\n", *addr)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("server error: %v", err)
	}
}

// validateElasticFlags enforces Section 7.1 #3: declarative elastic flags are strictly mutually exclusive
// with static memory budget flags (rejecting mixed usage with a clear error).
func validateElasticFlags(explicit map[string]bool, elasticVRAMKeep, elasticSysRAMKeep uint64, pressureUnloadSec int) error {
	if pressureUnloadSec < 0 {
		return fmt.Errorf("--elastic-pressure-unload-s must be >= 0 (got %d)", pressureUnloadSec)
	}
	elasticActive := elasticVRAMKeep > 0 || elasticSysRAMKeep > 0 || explicit["elastic-vram-keep-mib"] || explicit["elastic-sysram-keep-mib"]
	if !elasticActive {
		return nil
	}
	staticFlags := []string{
		"vram-keep-mib",
		"vram-reserve-mib",
		"max-vram-segs",
		"resident-budget-gib",
		"ram-experts-gb",
		"ssd-experts",
		"kv-grow",
	}
	var conflicts []string
	for _, sf := range staticFlags {
		if explicit[sf] {
			conflicts = append(conflicts, "--"+sf)
		}
	}
	if len(conflicts) > 0 {
		return fmt.Errorf("elastic memory flags (--elastic-vram-keep-mib / --elastic-sysram-keep-mib) cannot be combined with static memory budget flags: %s", strings.Join(conflicts, ", "))
	}
	return nil
}
