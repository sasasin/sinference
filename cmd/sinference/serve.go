package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/server"
)

func runServe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference serve", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		fmt.Fprintf(errOut, "Usage: sinference serve [flags]\n\n")
		fmt.Fprintf(errOut, "Starts the 3-tier Vulkan 1.4 LLM inference server (OpenAI / Anthropic compatible HTTP API).\n\n")
		fs.PrintDefaults()
	}

	addr := fs.String("listen", "127.0.0.1:8080", "HTTP listen address")
	shard1 := fs.String("shard1", "", "path to GGUF shard 1 (required)")
	shard2 := fs.String("shard2", "", "path to GGUF shard 2 (required)")
	shard3 := fs.String("shard3", "", "path to GGUF shard 3 / PLE (required)")
	profile := fs.String("profile", "", "optional path to expert-profile.bin (STRP format)")
	esp := fs.String("esp", "", "optional path to ESP controlvector GGUF (empty to disable)")
	var cvecScaled cvecScaledFlag
	fs.Var(&cvecScaled, "control-vector-scaled", "repeatable scaled control vector <path:scale> (summed per layer; overrides --esp)")
	cvecRange := fs.String("control-vector-layer-range", "4:44", "control vector layer range <first:last> (inclusive)")
	cvecDir := fs.String("cvec-dir", "per-layer", "control vector direction mode: per-layer or single:L")
	cvecMode := fs.String("cvec-mode", "project", "control vector application mode: project or add")
	mmproj := fs.String("mmproj", "", "path to Vision mmproj GGUF (required)")
	mtp := fs.String("mtp", "", "path to MTP drafter GGUF (required)")
	mtpSpec := fs.Int("mtp-spec", 0, "optional MTP speculative draft depth (0 = default 3)")
	mtpCum := fs.Float64("mtp-cum", 0.0, "optional MTP cumulative probability cutoff (0 = default 0.2)")
	draftVocab := fs.String("draft-vocab", "", "optional path to narrowed draft vocab binary")
	adaptSwaps := fs.Int("adapt-swaps", 4, "max adaptive VRAM/RAM expert swaps per window (0 = disable adaptive cache)")
	adaptDecay := fs.Float64("adapt-decay", 0.99, "adaptive cache exponential decay per window")
	adaptEvery := fs.Int("adapt-every", 16, "adaptive cache evaluation interval in decode windows")
	adaptProfileSave := fs.String("adapt-profile-save", "", "optional path to periodically persist live expert hotness profile (STRP format)")
	disableSpec := fs.Bool("disable-speculative", false, "disable speculative decoding (MTP + Suffix + Shadow Automaton)")
	keepVRAM := fs.Uint64("vram-keep-mib", 2048, "VRAM headroom to reserve for OS/GUI (MiB)")
	maxVRAMSegs := fs.Int("max-vram-segs", 0, "optional cap on 512 MiB VRAM expert segments (0 = auto fill)")
	copyRAM := fs.Bool("copy-ram-experts", true, "Phase 2 background O_DIRECT copy of complement experts into off-heap mmap segments")
	kvCells := fs.Int("kv-resident", 32768, "VRAM resident KV cells per QSA layer")
	maxCtx := fs.Int("max-ctx", 262144, "maximum context length (262144 native, 1048576 enables 1M YaRN factor=4)")
	kvQuant := fs.String("kv-quant", "int8", "KV cache quantization mode: int8 (default), k8v4 (-22.3% mem), q4_0 (-44.6% mem)")
	optIn := fs.Int("optin", 1, "Prefill quality/speed mode: 1 = fast INT8/Q16 OPTIN (default), 0 = strict deterministic FP32/FP16 Prefill")
	cpuWorkers := fs.Int("cpu-workers", 0, "physical-core AVX2 miss workers (0 = auto)")
	auxCPUs := fs.String("aux-cpus", "auto", "auxiliary logical CPU set for background threads (auto, off, or list like 12-23)")
	lazyLoad := fs.Bool("lazy-load", false, "start HTTP server immediately and load model on first request or POST /v1/load")
	idleUnload := fs.Int("idle-unload", 0, "automatically unload model after N idle seconds (0 = disabled)")
	elasticVRAMKeep := fs.Uint64("elastic-vram-keep-mib", 0, "declarative target free VRAM headroom in MiB (0 = disabled; typical 1280)")
	elasticSysRAMKeep := fs.Uint64("elastic-sysram-keep-mib", 0, "declarative target MemAvailable SysRAM headroom in MiB (0 = disabled; typical 4096)")
	elasticPressureUnload := fs.Int("elastic-pressure-unload-s", 30, "early idle-unload after N seconds of extreme pressure at floor (0 = disabled)")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(errOut, "flag error: unexpected positional arguments %v (for boolean flags, use -flag or -flag=true)\n", fs.Args())
		return 2
	}

	explicitFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		explicitFlags[f.Name] = true
	})
	if err := validateElasticFlags(explicitFlags, *elasticVRAMKeep, *elasticSysRAMKeep, *elasticPressureUnload); err != nil {
		fmt.Fprintf(errOut, "flag error: %v\n", err)
		return 2
	}
	if err := validateModelFiles(modelFileArgs{
		Shard1:         *shard1,
		Shard2:         *shard2,
		Shard3:         *shard3,
		MTP:            *mtp,
		MMProj:         *mmproj,
		ESP:            *esp,
		ControlVectors: []engine.ControlVectorSpec(cvecScaled),
		DraftVocab:     *draftVocab,
		Profile:        *profile,
	}); err != nil {
		fmt.Fprintf(errOut, "model file error: %v\n", err)
		return 2
	}

	effKeepVRAM := *keepVRAM
	if *elasticVRAMKeep > 0 {
		effKeepVRAM = *elasticVRAMKeep
	}

	cvecFirst, cvecLast, err := parseLayerRange(*cvecRange)
	if err != nil {
		fmt.Fprintf(errOut, "flag error: %v\n", err)
		return 2
	}
	if _, err := cpuexec.ParseAuxCPUs(*auxCPUs, *cpuWorkers); err != nil {
		fmt.Fprintf(errOut, "flag error: %v\n", err)
		return 2
	}

	adaptCfg := engine.DefaultAdaptConfig()
	if *adaptSwaps <= 0 {
		adaptCfg.Enabled = false
	} else {
		adaptCfg.MaxSwaps = *adaptSwaps
		adaptCfg.Decay = float32(*adaptDecay)
		adaptCfg.Every = *adaptEvery
		adaptCfg.ProfileSavePath = *adaptProfileSave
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
			ControlVectors:       []engine.ControlVectorSpec(cvecScaled),
			CVecLayerFirst:       cvecFirst,
			CVecLayerLast:        cvecLast,
			CVecDir:              *cvecDir,
			CVecMode:             *cvecMode,
			MTPPath:              *mtp,
			MTPSpec:              *mtpSpec,
			MTPCum:               *mtpCum,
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
			AuxCPUs:              *auxCPUs,
			DisableSpeculative:   *disableSpec,
			Adapt:                adaptCfg,
		},
		MMProjPath:    *mmproj,
		LazyLoad:      *lazyLoad,
		IdleUnloadSec: *idleUnload,
		Elastic:       elasticCfg,
	})
	if err != nil {
		fmt.Fprintf(errOut, "lifecycle init failed: %v\n", err)
		return 1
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
		fmt.Fprintf(errOut, "server error: %v\n", err)
		return 1
	}
	return 0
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

type modelFileArgs struct {
	Shard1         string
	Shard2         string
	Shard3         string
	MTP            string
	MMProj         string
	ESP            string
	ControlVectors []engine.ControlVectorSpec
	DraftVocab     string
	Profile        string
}

func checkRegularFile(flagName, path string) error {
	st, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("%s: %q not accessible: %w", flagName, path, err)
	}
	if st.IsDir() {
		return fmt.Errorf("%s: %q is a directory, expected a file", flagName, path)
	}
	return nil
}

// validateModelFiles enforces that core model files (shard1/2/3, mtp, mmproj) are provided and exist,
// and that optional files (esp, control-vector-scaled, draft-vocab, profile) exist when non-empty.
func validateModelFiles(args modelFileArgs) error {
	required := []struct {
		flag string
		path string
	}{
		{"-shard1", args.Shard1},
		{"-shard2", args.Shard2},
		{"-shard3", args.Shard3},
		{"-mtp", args.MTP},
		{"-mmproj", args.MMProj},
	}
	for _, r := range required {
		if strings.TrimSpace(r.path) == "" {
			return fmt.Errorf("%s is required", r.flag)
		}
		if err := checkRegularFile(r.flag, r.path); err != nil {
			return err
		}
	}

	optional := []struct {
		flag string
		path string
	}{
		{"-esp", args.ESP},
		{"-draft-vocab", args.DraftVocab},
		{"-profile", args.Profile},
	}
	for _, o := range optional {
		if strings.TrimSpace(o.path) == "" {
			continue
		}
		if err := checkRegularFile(o.flag, o.path); err != nil {
			return err
		}
	}
	for _, cv := range args.ControlVectors {
		if err := checkRegularFile("-control-vector-scaled", cv.Path); err != nil {
			return err
		}
	}
	return nil
}

// cvecScaledFlag parses repeatable --control-vector-scaled <path:scale> flags.
type cvecScaledFlag []engine.ControlVectorSpec

func (f *cvecScaledFlag) String() string {
	var parts []string
	for _, s := range *f {
		parts = append(parts, fmt.Sprintf("%s:%g", s.Path, s.Scale))
	}
	return strings.Join(parts, ",")
}

func (f *cvecScaledFlag) Set(val string) error {
	idx := strings.LastIndex(val, ":")
	if idx <= 0 || idx >= len(val)-1 {
		return fmt.Errorf("--control-vector-scaled expects <path:scale>, got %q", val)
	}
	sc, err := strconv.ParseFloat(val[idx+1:], 64)
	if err != nil {
		return fmt.Errorf("invalid scale in --control-vector-scaled %q: %w", val, err)
	}
	*f = append(*f, engine.ControlVectorSpec{Path: val[:idx], Scale: sc})
	return nil
}

func parseLayerRange(spec string) (int, int, error) {
	s := strings.TrimSpace(spec)
	if s == "" {
		return 4, 44, nil
	}
	sep := ":"
	if !strings.Contains(s, ":") {
		if strings.Contains(s, "-") {
			sep = "-"
		} else if strings.Contains(s, ",") {
			sep = ","
		}
	}
	parts := strings.Split(s, sep)
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("--control-vector-layer-range expects <first:last>, got %q", spec)
	}
	a, err := strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid layer-range first %q: %w", parts[0], err)
	}
	b, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return 0, 0, fmt.Errorf("invalid layer-range last %q: %w", parts[1], err)
	}
	if a < 0 || b < a {
		return 0, 0, fmt.Errorf("invalid layer-range %d..%d", a, b)
	}
	return a, b, nil
}
