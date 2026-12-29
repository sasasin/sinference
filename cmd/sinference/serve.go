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
	"time"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/envcheck"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/server"
)

func runServe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference serve", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		fmt.Fprintf(errOut, "Usage: sinference serve [flags]\n\n")
		fmt.Fprintf(errOut, "Starts the 3-tier Vulkan 1.4 LLM inference server (OpenAI / Anthropic compatible HTTP API).\n\n")
		printFlagGroup(errOut, fs, "Model & server flags:", []string{
			"listen", "shard1", "shard2", "ple", "mmproj", "mtp",
			"profile", "draft-vocab", "lazy-load", "idle-unload",
			"max-queue", "queue-timeout", "diag", "strict-env", "skip-gpu-post",
		})
		printFlagGroup(errOut, fs, "Memory budget flags (all GPU/SysRAM tiers self-arbitrate inside these headrooms):", []string{
			"elastic-vram-keep-mib", "elastic-sysram-keep-mib", "elastic-pressure-unload-s", "max-ctx",
			"ple-cache-max-mib", "ple-cache-file",
		})
		printFlagGroup(errOut, fs, "Control vector / steering flags:", []string{
			"esp", "control-vector-scaled", "control-vector-layer-range", "cvec-dir", "cvec-mode",
		})
		printFlagGroup(errOut, fs, "Advanced override flags (fixed defaults; override manually only when needed):", []string{
			"max-vram-segs", "kv-resident", "kv-quant", "copy-ram-experts",
			"optin", "cpu-workers", "aux-cpus",
			"mtp-spec", "mtp-cum", "adapt-swaps", "adapt-decay", "adapt-every", "adapt-profile-save",
			"disable-speculative",
		})
	}

	addr := fs.String("listen", "127.0.0.1:8080", "HTTP listen address")
	shard1 := fs.String("shard1", "", "path to GGUF shard 1 (required)")
	shard2 := fs.String("shard2", "", "path to GGUF shard 2 (required)")
	ple := fs.String("ple", "", "path to PLE (n-gram table) GGUF: IQ4_NL, Q8_0, or BF16 (required)")
	profile := fs.String("profile", "", "optional path to expert-profile.bin (STRP format)")
	esp := fs.String("esp", "", "optional path to ESP controlvector GGUF (empty to disable)")
	var cvecScaled cvecScaledFlag
	fs.Var(&cvecScaled, "control-vector-scaled", "repeatable scaled control vector <path:scale> (summed per layer; overrides -esp)")
	cvecRange := fs.String("control-vector-layer-range", "4:44", "control vector layer range <first:last> (inclusive)")
	cvecDir := fs.String("cvec-dir", "per-layer", "control vector direction mode: per-layer or single:L")
	cvecMode := fs.String("cvec-mode", "project", "control vector application mode: project or add")
	mmproj := fs.String("mmproj", "", "path to Vision mmproj GGUF (required)")
	mtp := fs.String("mtp", "", "path to MTP drafter GGUF (required)")
	mtpSpec := fs.Int("mtp-spec", 0, "optional MTP speculative draft depth (0 = default 4)")
	mtpCum := fs.Float64("mtp-cum", 0.0, "optional MTP cumulative probability cutoff (0 = default 0.10)")
	draftVocab := fs.String("draft-vocab", "", "optional path to narrowed draft vocab binary")
	adaptSwaps := fs.Int("adapt-swaps", 4, "max adaptive VRAM/RAM expert swaps per window (0 = disable adaptive cache)")
	adaptDecay := fs.Float64("adapt-decay", 0.99, "adaptive cache exponential decay per window")
	adaptEvery := fs.Int("adapt-every", 16, "adaptive cache evaluation interval in decode windows")
	adaptProfileSave := fs.String("adapt-profile-save", "", "optional path to periodically persist live expert hotness profile (STRP format)")
	disableSpec := fs.Bool("disable-speculative", false, "disable speculative decoding (MTP + Suffix + Shadow Automaton)")
	elasticVRAMKeep := fs.Uint64("elastic-vram-keep-mib", 1280, "target free VRAM headroom reserved for OS/other apps in MiB (0 = disable elastic VRAM arbitration)")
	elasticSysRAMKeep := fs.Uint64("elastic-sysram-keep-mib", 4096, "target MemAvailable SysRAM headroom reserved for OS/other apps in MiB (0 = disable elastic SysRAM arbitration)")
	elasticPressureUnload := fs.Int("elastic-pressure-unload-s", 30, "early idle-unload after N seconds of extreme pressure at floor (0 = disabled)")
	pleCacheMaxMiB := fs.Int("ple-cache-max-mib", -1, "upper cap for elastic 128 MiB PLE hot cache data slabs in MiB (-1 = auto sweet spot, 0 = disable)")
	pleCacheFile := fs.String("ple-cache-file", "", "optional path to persist/preload hot PLE n-gram sets sequentially after Phase 2 (empty = disabled)")
	maxCtx := fs.Int("max-ctx", 262144, "maximum context length (262144 native, 1048576 enables 1M YaRN factor=4)")
	maxVRAMSegs := fs.Int("max-vram-segs", 0, "[advanced] manual upper cap on 512 MiB Tier-1 VRAM expert segments (0 = uncapped within VRAM keep)")
	copyRAM := fs.Bool("copy-ram-experts", true, "[advanced] Phase 2 background O_DIRECT copy of complement experts into off-heap mmap segments")
	kvCells := fs.Int("kv-resident", 32768, "[advanced] fixed VRAM resident KV cells per QSA layer (manual override)")
	kvQuant := fs.String("kv-quant", "int8", "[advanced] KV cache quantization mode: int8 (default), k8v4 (-22.3% mem), q4_0 (-44.6% mem), sealkv4 (-46.0% mem), sealkv42 (-58.3% mem), sealkv2 (-70.6% mem)")
	optIn := fs.Int("optin", 1, "[advanced] Prefill quality/speed mode: 1 = fast INT8/Q16 OPTIN (default), 0 = strict deterministic FP32/FP16 Prefill")
	cpuWorkers := fs.Int("cpu-workers", 0, "[advanced] physical-core AVX2 miss workers (0 = auto)")
	auxCPUs := fs.String("aux-cpus", "auto", "[advanced] auxiliary logical CPU set for background threads (auto, off, or list like 12-23)")
	lazyLoad := fs.Bool("lazy-load", false, "start HTTP server immediately and load model on first request or POST /v1/load")
	idleUnload := fs.Int("idle-unload", 0, "automatically unload model after N idle seconds (0 = disabled)")
	maxQueue := fs.Int("max-queue", 0, "maximum queued inference requests behind the active request (0 = reject immediately with 503)")
	queueTimeout := fs.Int("queue-timeout", 30, "maximum seconds a queued request may wait before returning 503 (0 = wait until disconnect; used when -max-queue > 0)")
	strictEnv := fs.Bool("strict-env", false, "abort startup if environment health check reports any error or degraded state")
	skipGPUPost := fs.Bool("skip-gpu-post", false, "skip lightweight startup GPU POST self-tests")
	var diagCats diagFlag
	fs.Var(&diagCats, "diag", "enable diagnostic logs: all, off, or comma-separated subset of req,elastic,lifecycle,vulkan (repeatable; vulkan shows Mesa conformance warnings)")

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

	if err := validateMemoryFlags(*elasticPressureUnload, *maxVRAMSegs, *kvCells, *maxCtx, *kvQuant); err != nil {
		fmt.Fprintf(errOut, "flag error: %v\n", err)
		return 2
	}
	if *pleCacheMaxMiB < -1 {
		fmt.Fprintf(errOut, "flag error: -ple-cache-max-mib must be >= -1 (got %d)\n", *pleCacheMaxMiB)
		return 2
	}
	if err := validateServerFlags(*maxQueue, *queueTimeout); err != nil {
		fmt.Fprintf(errOut, "flag error: %v\n", err)
		return 2
	}
	if err := validateModelFiles(modelFileArgs{
		Shard1:         *shard1,
		Shard2:         *shard2,
		PLE:            *ple,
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

	effKeepVRAM := *elasticVRAMKeep
	if effKeepVRAM == 0 {
		// When elastic VRAM arbitration is explicitly disabled (-elastic-vram-keep-mib 0),
		// still reserve safe startup OS headroom (2048 MiB) during initial Tier-1 fill.
		effKeepVRAM = 2048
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

	diag.Set(diagCats.mask)
	applyVulkanDiagEnv(diagCats.mask)

	var envOpts envcheck.InspectOptions
	var postFailed bool
	if !*lazyLoad || *strictEnv {
		if probeCtx, errCtx := hsa.NewContext(); errCtx == nil {
			info := probeCtx.Info
			envOpts.HSAInfo = &info
			if !*skipGPUPost {
				postRep := isa.RunGPUPOST(probeCtx, isa.GPUPOSTOptions{Full: false})
				for _, line := range postRep.SummaryLines() {
					log.Print(line)
				}
				if !postRep.Passed {
					postFailed = true
				}
			}
			probeCtx.Close()
		} else {
			fmt.Fprintf(errOut, "HSA init failed during startup envcheck: %v\n", errCtx)
			if *strictEnv {
				return 1
			}
		}
	}
	envRep := envcheck.Inspect(envOpts)
	for _, line := range envRep.SummaryLines() {
		log.Print(line)
	}
	var fpDRM, fpGPU, fpSO string
	if envOpts.HSAInfo != nil {
		fpDRM = envOpts.HSAInfo.DRMCardSysfsDir
		fpGPU = envOpts.HSAInfo.GPUName
		fpSO = envOpts.HSAInfo.HSASoPath
	}
	fp := envcheck.CollectFingerprint(fpDRM, fpGPU, fpSO)
	if verStatus, verDiffs, _ := envcheck.CheckVerifiedEnv("verifylogs/last_verified_env.json", fp); verStatus == "STALE" {
		log.Printf("[envcheck] WARN unverified environment change detected: %s (recommend: go run ./tools/verify gate --env-check)", envcheck.FormatDiffs(verDiffs))
	}
	if postFailed {
		fmt.Fprintf(errOut, "startup aborted: GPU POST failed (use -skip-gpu-post only for emergency diagnostics)\n")
		return 1
	}
	if *strictEnv && envRep.Degraded() {
		fmt.Fprintf(errOut, "startup aborted by -strict-env (%d error(s), %d warning(s))\n", len(envRep.Errors), len(envRep.Warnings))
		return 1
	}

	log.Printf("sinference starting (listen=%s, lazy=%v, idle-unload=%ds, max-queue=%d, queue-timeout=%ds, diag=%s, elastic-vram=%d MiB, elastic-sysram=%d MiB, pressure-unload=%ds, max-ctx=%d, kv-resident=%d, kv-quant=%s, vision=%v, mtp=%v, spec=%v, adapt=%v)",
		*addr, *lazyLoad, *idleUnload, *maxQueue, *queueTimeout, diagCats.mask.String(), *elasticVRAMKeep, *elasticSysRAMKeep, *elasticPressureUnload, *maxCtx, *kvCells, *kvQuant, *mmproj != "", *mtp != "", !*disableSpec, adaptCfg.Enabled)

	mgr, err := lifecycle.NewManager(lifecycle.Config{
		EngineOpts: engine.Options{
			Shard1Path:           *shard1,
			Shard2Path:           *shard2,
			PLEPath:              *ple,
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
			DisablePLECache:      *pleCacheMaxMiB == 0,
			PLECacheMaxMiB:       max(0, *pleCacheMaxMiB),
			PLECacheFile:         strings.TrimSpace(*pleCacheFile),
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
		Addr: *addr,
		Handler: server.NewWithManagerOptions(mgr, server.Options{
			MaxQueue:     *maxQueue,
			QueueTimeout: time.Duration(*queueTimeout) * time.Second,
		}),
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

func printFlagGroup(w io.Writer, fs *flag.FlagSet, header string, names []string) {
	fmt.Fprintf(w, "%s\n", header)
	for _, name := range names {
		f := fs.Lookup(name)
		if f == nil {
			continue
		}
		typeName, usage := flag.UnquoteUsage(f)
		if typeName != "" {
			fmt.Fprintf(w, "  -%s %s\n", f.Name, typeName)
		} else {
			fmt.Fprintf(w, "  -%s\n", f.Name)
		}
		if f.DefValue != "" && f.DefValue != "false" {
			fmt.Fprintf(w, "    \t%s (default %s)\n", usage, f.DefValue)
		} else {
			fmt.Fprintf(w, "    \t%s\n", usage)
		}
	}
	fmt.Fprintln(w)
}

func validateMemoryFlags(pressureUnloadSec, maxVRAMSegs, kvResident, maxCtx int, kvQuant string) error {
	if pressureUnloadSec < 0 {
		return fmt.Errorf("-elastic-pressure-unload-s must be >= 0 (got %d)", pressureUnloadSec)
	}
	if maxVRAMSegs < 0 {
		return fmt.Errorf("-max-vram-segs must be >= 0 (got %d)", maxVRAMSegs)
	}
	if kvResident <= 0 {
		return fmt.Errorf("-kv-resident must be > 0 (got %d)", kvResident)
	}
	if maxCtx < 2048 {
		return fmt.Errorf("-max-ctx must be >= 2048 (got %d)", maxCtx)
	}
	switch strings.ToLower(strings.TrimSpace(kvQuant)) {
	case "int8", "k8v4", "q4_0", "sealkv4", "sealkv42", "sealkv2":
	default:
		return fmt.Errorf("-kv-quant must be one of int8, k8v4, q4_0, sealkv4, sealkv42, sealkv2 (got %q)", kvQuant)
	}
	return nil
}

func validateServerFlags(maxQueue, queueTimeout int) error {
	if maxQueue < 0 {
		return fmt.Errorf("-max-queue must be >= 0 (got %d)", maxQueue)
	}
	if queueTimeout < 0 {
		return fmt.Errorf("-queue-timeout must be >= 0 (got %d)", queueTimeout)
	}
	return nil
}

type modelFileArgs struct {
	Shard1         string
	Shard2         string
	PLE            string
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

// validateModelFiles enforces that core model files (shard1/2, ple, mtp, mmproj) are provided and exist,
// and that optional files (esp, control-vector-scaled, draft-vocab, profile) exist when non-empty.
func validateModelFiles(args modelFileArgs) error {
	required := []struct {
		flag string
		path string
	}{
		{"-shard1", args.Shard1},
		{"-shard2", args.Shard2},
		{"-ple", args.PLE},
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

const mesaIgnoreConformanceEnv = "MESA_VK_IGNORE_CONFORMANCE_WARNING"

// applyVulkanDiagEnv configures Mesa's Vulkan conformance warning env var from -diag before Vulkan dlopen:
//   - when vulkan (or all) is enabled: explicitly sets MESA_VK_IGNORE_CONFORMANCE_WARNING=0 so warnings are shown.
//   - otherwise: sets =1 only if the user did not already set the env var explicitly.
func applyVulkanDiagEnv(mask diag.Category) {
	if mask&diag.Vulkan != 0 {
		_ = os.Setenv(mesaIgnoreConformanceEnv, "0")
		return
	}
	if _, exists := os.LookupEnv(mesaIgnoreConformanceEnv); !exists {
		_ = os.Setenv(mesaIgnoreConformanceEnv, "1")
	}
}

// diagFlag parses -diag values (all, off, or comma-separated subset of req,elastic,lifecycle,vulkan; repeatable).
type diagFlag struct {
	mask diag.Category
}

func (f *diagFlag) String() string {
	return f.mask.String()
}

func (f *diagFlag) Set(val string) error {
	m, err := diag.Parse(val)
	if err != nil {
		return err
	}
	if m == diag.None {
		f.mask = diag.None
	} else {
		f.mask |= m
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
