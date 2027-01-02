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

	"github.com/sasasin/sinference-core/diag"
	"github.com/sasasin/sinference-core/elastic"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/envcheck"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/lifecycle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/modelpath"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/mtpconvert"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/server"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type serveFlags struct {
	addr                  *string
	modelDir              *string
	shard1                *string
	shard2                *string
	ple                   *string
	profile               *string
	esp                   *string
	cvecScaled            cvecScaledFlag
	cvecRange             *string
	cvecDir               *string
	cvecMode              *string
	mmproj                *string
	mtp                   *string
	mtpSpec               *int
	mtpCum                *float64
	draftVocab            *string
	adaptSwaps            *int
	adaptDecay            *float64
	adaptEvery            *int
	adaptProfileSave      *string
	disableSpec           *bool
	elasticVRAMKeep       *uint64
	elasticSysRAMKeep     *uint64
	elasticPressureUnload *int
	pleCacheMaxMiB        *int
	pleCacheFile          *string
	maxCtx                *int
	maxVRAMSegs           *int
	copyRAM               *bool
	kvCells               *int
	kvQuant               *string
	optIn                 *int
	cpuWorkers            *int
	auxCPUs               *string
	lazyLoad              *bool
	idleUnload            *int
	maxQueue              *int
	queueTimeout          *int
	strictEnv             *bool
	skipGPUPost           *bool
	diagCats              diagFlag
}

func registerServeFlags(fs *flag.FlagSet) *serveFlags {
	f := &serveFlags{
		addr:                  fs.String("listen", "127.0.0.1:8080", "HTTP listen address"),
		modelDir:              fs.String("model-dir", "", "model search directory (default: SINFERENCE_MODELS_DIR or Hugging Face cache)"),
		shard1:                fs.String("shard1", "", "path to GGUF shard 1 (default: auto-discover)"),
		shard2:                fs.String("shard2", "", "path to GGUF shard 2 (default: auto-discover)"),
		ple:                   fs.String("ple", "", "path or quant (iq4_nl|q8_0|bf16) for PLE GGUF (default: auto-discover)"),
		profile:               fs.String("profile", "", "optional path to expert-profile.bin (STRP format)"),
		esp:                   fs.String("esp", "", "optional path to ESP controlvector GGUF (empty to disable)"),
		cvecRange:             fs.String("control-vector-layer-range", "4:44", "control vector layer range <first:last> (inclusive)"),
		cvecDir:               fs.String("cvec-dir", "per-layer", "control vector direction mode: per-layer or single:L"),
		cvecMode:              fs.String("cvec-mode", "project", "control vector application mode: project or add"),
		mmproj:                fs.String("mmproj", "", "path to Vision mmproj GGUF (default: auto-discover)"),
		mtp:                   fs.String("mtp", "", "path or type (iq4_nl|q2_0|q8_0) for MTP drafter GGUF (default: auto-discover/convert)"),
		mtpSpec:               fs.Int("mtp-spec", 0, "optional MTP speculative draft depth (0 = default 4)"),
		mtpCum:                fs.Float64("mtp-cum", 0.0, "optional MTP cumulative probability cutoff (0 = default 0.10)"),
		draftVocab:            fs.String("draft-vocab", "", "optional path to narrowed draft vocab binary"),
		adaptSwaps:            fs.Int("adapt-swaps", 4, "max adaptive VRAM/RAM expert swaps per window (0 = disable adaptive cache)"),
		adaptDecay:            fs.Float64("adapt-decay", 0.99, "adaptive cache exponential decay per window"),
		adaptEvery:            fs.Int("adapt-every", 16, "adaptive cache evaluation interval in decode windows"),
		adaptProfileSave:      fs.String("adapt-profile-save", "", "optional path to periodically persist live expert hotness profile (STRP format)"),
		disableSpec:           fs.Bool("disable-speculative", false, "disable speculative decoding (MTP + Suffix + Shadow Automaton)"),
		elasticVRAMKeep:       fs.Uint64("elastic-vram-keep-mib", 1280, "target free VRAM headroom reserved for OS/other apps in MiB (0 = disable elastic VRAM arbitration)"),
		elasticSysRAMKeep:     fs.Uint64("elastic-sysram-keep-mib", 4096, "target MemAvailable SysRAM headroom reserved for OS/other apps in MiB (0 = disable elastic SysRAM arbitration)"),
		elasticPressureUnload: fs.Int("elastic-pressure-unload-s", 30, "early idle-unload after N seconds of extreme pressure at floor (0 = disabled)"),
		pleCacheMaxMiB:        fs.Int("ple-cache-max-mib", -1, "upper cap for elastic 128 MiB PLE hot cache data slabs in MiB (-1 = auto sweet spot, 0 = disable)"),
		pleCacheFile:          fs.String("ple-cache-file", "", "optional path to persist/preload hot PLE n-gram sets sequentially after Phase 2 (empty = disabled)"),
		maxCtx:                fs.Int("max-ctx", 262144, "maximum context length (262144 native, 1048576 enables 1M YaRN factor=4)"),
		maxVRAMSegs:           fs.Int("max-vram-segs", 0, "[advanced] manual upper cap on 512 MiB Tier-1 VRAM expert segments (0 = uncapped within VRAM keep)"),
		copyRAM:               fs.Bool("copy-ram-experts", true, "[advanced] Phase 2 background O_DIRECT copy of complement experts into off-heap mmap segments"),
		kvCells:               fs.Int("kv-resident", 32768, "[advanced] fixed VRAM resident KV cells per QSA layer (manual override)"),
		kvQuant:               fs.String("kv-quant", "int8", "[advanced] KV cache quantization mode: int8 (default), k8v4 (-22.3% mem), q4_0 (-44.6% mem), sealkv4 (-46.0% mem), sealkv42 (-58.3% mem), sealkv2 (-70.6% mem)"),
		optIn:                 fs.Int("optin", 1, "[advanced] Prefill quality/speed mode: 1 = fast INT8/Q16 OPTIN (default), 0 = strict deterministic FP32/FP16 Prefill"),
		cpuWorkers:            fs.Int("cpu-workers", 0, "[advanced] physical-core AVX2 miss workers (0 = auto)"),
		auxCPUs:               fs.String("aux-cpus", "auto", "[advanced] auxiliary logical CPU set for background threads (auto, off, or list like 12-23)"),
		lazyLoad:              fs.Bool("lazy-load", false, "start HTTP server immediately and load model on first request or POST /v1/load"),
		idleUnload:            fs.Int("idle-unload", 0, "automatically unload model after N idle seconds (0 = disabled)"),
		maxQueue:              fs.Int("max-queue", 0, "maximum queued inference requests behind the active request (0 = reject immediately with 503)"),
		queueTimeout:          fs.Int("queue-timeout", 30, "maximum seconds a queued request may wait before returning 503 (0 = wait until disconnect; used when -max-queue > 0)"),
		strictEnv:             fs.Bool("strict-env", false, "abort startup if environment health check reports any error or degraded state"),
		skipGPUPost:           fs.Bool("skip-gpu-post", false, "skip lightweight startup GPU POST self-tests"),
	}
	fs.Var(&f.cvecScaled, "control-vector-scaled", "repeatable scaled control vector <path:scale> (summed per layer; overrides -esp)")
	fs.Var(&f.diagCats, "diag", "enable diagnostic logs: all, off, or comma-separated subset of req,elastic,lifecycle (repeatable)")
	return f
}

type resolvedServeModels struct {
	Shard1         string
	Shard2         string
	PLE            string
	PLEQuant       string
	MMProj         string
	MTP            string
	MTPType        string
	MTPBF16        string
	PendingMTPConv bool
}

func resolveServeMTP(f *serveFlags, rm *resolvedServeModels) (missingRel string, err error) {
	if *f.disableSpec && strings.TrimSpace(*f.mtp) == "" {
		return "", nil
	}
	p, mt, needConv, mErr := modelpath.ResolveMTP(*f.modelDir, *f.mtp)
	if mErr != nil {
		return "", mErr
	}
	rm.MTPType = mt
	if !needConv {
		rm.MTP = p
		return "", nil
	}
	bf16Path, bErr := modelpath.ResolveMTPBF16(*f.modelDir, "")
	if bErr != nil {
		if modelpath.EffectiveModelDir(*f.modelDir) == "" {
			return modelpath.RelMTPBF16, bErr
		}
		return "", fmt.Errorf("-mtp: quantized MTP (%s) not found and BF16 source missing: %w", mt, bErr)
	}
	rm.MTPBF16 = bf16Path
	rm.PendingMTPConv = true
	return "", nil
}

func resolveServeModels(f *serveFlags) (resolvedServeModels, error) {
	var rm resolvedServeModels
	var errs []string
	var missingRel []string
	useHFCache := modelpath.EffectiveModelDir(*f.modelDir) == ""

	resolveCore := func(explicit, rel string, fn func(string, string) (string, error), dst *string) {
		p, err := fn(*f.modelDir, explicit)
		if err != nil {
			errs = append(errs, err.Error())
			if useHFCache && strings.TrimSpace(explicit) == "" {
				missingRel = append(missingRel, rel)
			}
			return
		}
		*dst = p
	}
	resolveCore(*f.shard1, modelpath.RelShard1, modelpath.ResolveShard1, &rm.Shard1)
	resolveCore(*f.shard2, modelpath.RelShard2, modelpath.ResolveShard2, &rm.Shard2)
	resolveCore(*f.mmproj, modelpath.RelMMProj, modelpath.ResolveMMProj, &rm.MMProj)

	plePath, pleQuant, pleErr := modelpath.ResolvePLE(*f.modelDir, *f.ple)
	if pleErr != nil {
		errs = append(errs, pleErr.Error())
		if useHFCache && strings.TrimSpace(*f.ple) == "" {
			defaultRel, _ := modelpath.RelPLE("IQ4_NL")
			missingRel = append(missingRel, defaultRel)
		}
	} else {
		rm.PLE = plePath
		rm.PLEQuant = pleQuant
	}

	if miss, mtpErr := resolveServeMTP(f, &rm); mtpErr != nil {
		errs = append(errs, mtpErr.Error())
		if miss != "" {
			missingRel = append(missingRel, miss)
		}
	}

	if err := validateOptionalFiles(optionalFileArgs{
		ESP:            *f.esp,
		ControlVectors: []engine.ControlVectorSpec(f.cvecScaled),
		DraftVocab:     *f.draftVocab,
		Profile:        *f.profile,
	}); err != nil {
		errs = append(errs, err.Error())
	}

	if len(errs) == 0 {
		return rm, nil
	}
	if len(missingRel) > 0 {
		return rm, fmt.Errorf("%s\n\nDownload missing files with:\n  %s", strings.Join(errs, "\n"), modelpath.DownloadHint(missingRel))
	}
	return rm, errors.New(strings.Join(errs, "\n"))
}

func ensureConvertedMTP(bf16Path, expertType string, errOut io.Writer) (string, error) {
	outPath, err := modelpath.DefaultMTPOutputPath(expertType, expertType)
	if err != nil {
		return "", err
	}
	t, err := mtpconvert.ParseExpertType(expertType)
	if err != nil {
		return "", err
	}
	log.Printf("[mtp] quantized MTP (%s) not cached; converting %s -> %s ...", expertType, bf16Path, outPath)
	stats, err := mtpconvert.Convert(mtpconvert.Options{
		InputPath:  bf16Path,
		OutputPath: outPath,
		GateUpType: t,
		DownType:   t,
		Logf: func(format string, args ...any) {
			_, _ = fmt.Fprintf(errOut, "[mtpconvert] "+format+"\n", args...)
		},
	})
	if err != nil {
		return "", fmt.Errorf("auto-convert MTP failed: %w", err)
	}
	log.Printf("[mtp] converted %s (%.1f MiB) in %.2fs", outPath, float64(stats.OutputBytes)/(1024*1024), stats.Elapsed.Seconds())
	return outPath, nil
}

func validateServeFlags(f *serveFlags) (resolvedServeModels, int, int, error) {
	var zero resolvedServeModels
	if err := validateMemoryFlags(*f.elasticPressureUnload, *f.maxVRAMSegs, *f.kvCells, *f.maxCtx, *f.kvQuant); err != nil {
		return zero, 0, 0, fmt.Errorf("flag error: %w", err)
	}
	if *f.pleCacheMaxMiB < -1 {
		return zero, 0, 0, fmt.Errorf("flag error: -ple-cache-max-mib must be >= -1 (got %d)", *f.pleCacheMaxMiB)
	}
	if err := validateServerFlags(*f.maxQueue, *f.queueTimeout); err != nil {
		return zero, 0, 0, fmt.Errorf("flag error: %w", err)
	}
	cvecFirst, cvecLast, err := parseLayerRange(*f.cvecRange)
	if err != nil {
		return zero, 0, 0, fmt.Errorf("flag error: %w", err)
	}
	if _, err := cpuexec.ParseAuxCPUs(*f.auxCPUs, *f.cpuWorkers); err != nil {
		return zero, 0, 0, fmt.Errorf("flag error: %w", err)
	}
	resolved, err := resolveServeModels(f)
	if err != nil {
		return zero, 0, 0, fmt.Errorf("model file error: %w", err)
	}
	return resolved, cvecFirst, cvecLast, nil
}

func probeStartupHSA(f *serveFlags, envOpts *envcheck.InspectOptions, errOut io.Writer) (postFailed bool, err error) {
	if *f.lazyLoad && !*f.strictEnv {
		return false, nil
	}
	probeCtx, errCtx := hsa.NewContext()
	if errCtx != nil {
		_, _ = fmt.Fprintf(errOut, "HSA init failed during startup envcheck: %v\n", errCtx)
		if *f.strictEnv {
			return false, errors.New("HSA init failed under -strict-env")
		}
		return false, nil
	}
	defer probeCtx.Close()
	info := probeCtx.Info
	envOpts.HSAInfo = &info
	if *f.skipGPUPost {
		return false, nil
	}
	postRep := isa.RunGPUPOST(probeCtx, isa.GPUPOSTOptions{Full: false})
	for _, line := range postRep.SummaryLines() {
		log.Print(line)
	}
	return !postRep.Passed, nil
}

func runStartupEnvCheck(f *serveFlags, errOut io.Writer) error {
	var envOpts envcheck.InspectOptions
	postFailed, err := probeStartupHSA(f, &envOpts, errOut)
	if err != nil {
		return err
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
		_, _ = fmt.Fprintf(errOut, "startup aborted: GPU POST failed (use -skip-gpu-post only for emergency diagnostics)\n")
		return errors.New("GPU POST failed")
	}
	if *f.strictEnv && envRep.Degraded() {
		_, _ = fmt.Fprintf(errOut, "startup aborted by -strict-env (%d error(s), %d warning(s))\n", len(envRep.Errors), len(envRep.Warnings))
		return errors.New("strict-env check failed")
	}
	return nil
}

func buildLifecycleConfig(f *serveFlags, rm resolvedServeModels, cvecFirst, cvecLast int) lifecycle.Config {
	effKeepVRAM := *f.elasticVRAMKeep
	if effKeepVRAM == 0 {
		// When elastic VRAM arbitration is explicitly disabled (-elastic-vram-keep-mib 0),
		// still reserve safe startup OS headroom (2048 MiB) during initial Tier-1 fill.
		effKeepVRAM = 2048
	}
	adaptCfg := engine.DefaultAdaptConfig()
	if *f.adaptSwaps <= 0 {
		adaptCfg.Enabled = false
	} else {
		adaptCfg.MaxSwaps = *f.adaptSwaps
		adaptCfg.Decay = float32(*f.adaptDecay)
		adaptCfg.Every = *f.adaptEvery
		adaptCfg.ProfileSavePath = *f.adaptProfileSave
	}
	return lifecycle.Config{
		EngineOpts: engine.Options{
			Shard1Path:           rm.Shard1,
			Shard2Path:           rm.Shard2,
			PLEPath:              rm.PLE,
			ProfilePath:          *f.profile,
			ESPPath:              *f.esp,
			ControlVectors:       []engine.ControlVectorSpec(f.cvecScaled),
			CVecLayerFirst:       cvecFirst,
			CVecLayerLast:        cvecLast,
			CVecDir:              *f.cvecDir,
			CVecMode:             *f.cvecMode,
			MTPPath:              rm.MTP,
			MTPSpec:              *f.mtpSpec,
			MTPCum:               *f.mtpCum,
			DraftVocabPath:       *f.draftVocab,
			KeepVRAMMiB:          effKeepVRAM,
			ElasticSysRAMKeepMiB: *f.elasticSysRAMKeep,
			MaxVRAMSegments:      *f.maxVRAMSegs,
			CopyRAMExperts:       *f.copyRAM,
			KVResidentCells:      *f.kvCells,
			MaxContextLength:     *f.maxCtx,
			KVQuant:              *f.kvQuant,
			DeterministicPrefill: *f.optIn == 0,
			CPUWorkers:           *f.cpuWorkers,
			AuxCPUs:              *f.auxCPUs,
			DisableSpeculative:   *f.disableSpec,
			Adapt:                adaptCfg,
			DisablePLECache:      *f.pleCacheMaxMiB == 0,
			PLECacheMaxMiB:       max(0, *f.pleCacheMaxMiB),
			PLECacheFile:         strings.TrimSpace(*f.pleCacheFile),
		},
		MMProjPath:    rm.MMProj,
		LazyLoad:      *f.lazyLoad,
		IdleUnloadSec: *f.idleUnload,
		Elastic: elastic.Config{
			VRAMKeepMiB:       *f.elasticVRAMKeep,
			SysRAMKeepMiB:     *f.elasticSysRAMKeep,
			PressureUnloadSec: *f.elasticPressureUnload,
		},
	}
}

func runServe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference-qwen38fn-r9700 serve", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() { printServeUsage(errOut, fs) }
	f := registerServeFlags(fs)

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		_, _ = fmt.Fprintf(errOut, "flag error: unexpected positional arguments %v (for boolean flags, use -flag or -flag=true)\n", fs.Args())
		return 2
	}

	resolved, cvecFirst, cvecLast, err := validateServeFlags(f)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "%v\n", err)
		return 2
	}
	diag.Set(f.diagCats.mask)
	if err := runStartupEnvCheck(f, errOut); err != nil {
		return 1
	}
	if resolved.PendingMTPConv {
		outPath, convErr := ensureConvertedMTP(resolved.MTPBF16, resolved.MTPType, errOut)
		if convErr != nil {
			_, _ = fmt.Fprintf(errOut, "%v\n", convErr)
			return 1
		}
		resolved.MTP = outPath
	}
	log.Printf("[models] shard1=%s shard2=%s ple=%s (%s) mmproj=%s mtp=%s",
		resolved.Shard1, resolved.Shard2, resolved.PLE, resolved.PLEQuant, resolved.MMProj, resolved.MTP)
	lcCfg := buildLifecycleConfig(f, resolved, cvecFirst, cvecLast)
	log.Printf("sinference-qwen38fn-r9700 starting (listen=%s, lazy=%v, idle-unload=%ds, max-queue=%d, queue-timeout=%ds, diag=%s, elastic-vram=%d MiB, elastic-sysram=%d MiB, pressure-unload=%ds, max-ctx=%d, kv-resident=%d, kv-quant=%s, vision=%v, mtp=%v, spec=%v, adapt=%v)",
		*f.addr, *f.lazyLoad, *f.idleUnload, *f.maxQueue, *f.queueTimeout, f.diagCats.mask.String(), *f.elasticVRAMKeep, *f.elasticSysRAMKeep, *f.elasticPressureUnload, *f.maxCtx, *f.kvCells, *f.kvQuant, resolved.MMProj != "", resolved.MTP != "", !*f.disableSpec, lcCfg.EngineOpts.Adapt.Enabled)

	mgr, err := lifecycle.NewManager(lcCfg)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "lifecycle init failed: %v\n", err)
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
		Addr: *f.addr,
		Handler: server.NewWithManagerOptions(mgr, server.Options{
			MaxQueue:     *f.maxQueue,
			QueueTimeout: time.Duration(*f.queueTimeout) * time.Second,
		}),
	}
	go func() {
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		<-sigCh
		log.Printf("shutting down...")
		_ = srv.Close()
	}()
	fmt.Printf("Listening on http://%s\n", *f.addr)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		_, _ = fmt.Fprintf(errOut, "server error: %v\n", err)
		return 1
	}
	return 0
}

func printServeUsage(errOut io.Writer, fs *flag.FlagSet) {
	_, _ = fmt.Fprintf(errOut, "Usage: sinference-qwen38fn-r9700 serve [flags]\n\n")
	_, _ = fmt.Fprintf(errOut, "Starts the 3-tier Raw HSA / RDNA4 LLM inference server (OpenAI / Anthropic compatible HTTP API).\n\n")
	printFlagGroup(errOut, fs, "Model & server flags:", []string{
		"listen", "model-dir", "shard1", "shard2", "ple", "mmproj", "mtp",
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

func printFlagGroup(w io.Writer, fs *flag.FlagSet, header string, names []string) {
	_, _ = fmt.Fprintf(w, "%s\n", header)
	for _, name := range names {
		f := fs.Lookup(name)
		if f == nil {
			continue
		}
		typeName, usage := flag.UnquoteUsage(f)
		if typeName != "" {
			_, _ = fmt.Fprintf(w, "  -%s %s\n", f.Name, typeName)
		} else {
			_, _ = fmt.Fprintf(w, "  -%s\n", f.Name)
		}
		if f.DefValue != "" && f.DefValue != "false" {
			_, _ = fmt.Fprintf(w, "    \t%s (default %s)\n", usage, f.DefValue)
		} else {
			_, _ = fmt.Fprintf(w, "    \t%s\n", usage)
		}
	}
	_, _ = fmt.Fprintln(w)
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

type optionalFileArgs struct {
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

// validateOptionalFiles verifies that optional files exist and are regular files when non-empty.
func validateOptionalFiles(args optionalFileArgs) error {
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

// diagFlag parses -diag values (all, off, or comma-separated subset of req,elastic,lifecycle; repeatable).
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
