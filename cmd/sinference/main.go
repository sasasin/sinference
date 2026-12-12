package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/server"
)

const (
	defaultShard1  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	defaultShard2  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	defaultShard3  = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	defaultProfile = "/home/sasasin/.local/share/strata/components/control/0.1.77.5/data/expert-profile.bin"
	defaultESP     = "/home/sasasin/.local/share/strata/Strata-data/control/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
)

func main() {
	addr := flag.String("listen", "127.0.0.1:8080", "HTTP listen address")
	shard1 := flag.String("shard1", defaultShard1, "path to GGUF shard 1")
	shard2 := flag.String("shard2", defaultShard2, "path to GGUF shard 2")
	shard3 := flag.String("shard3", defaultShard3, "path to GGUF shard 3 (PLE)")
	profile := flag.String("profile", defaultProfile, "path to expert-profile.bin")
	esp := flag.String("esp", defaultESP, "optional path to ESP controlvector GGUF (empty to disable)")
	keepVRAM := flag.Uint64("vram-keep-mib", 2048, "VRAM headroom to reserve for OS/GUI (MiB)")
	maxVRAMSegs := flag.Int("max-vram-segs", 0, "optional cap on 512 MiB VRAM expert segments (0 = auto fill)")
	copyRAM := flag.Bool("copy-ram-experts", true, "copy complement experts into off-heap 512 MiB mmap segments")
	kvCells := flag.Int("kv-resident", 32768, "VRAM resident KV cells per QSA layer")
	cpuWorkers := flag.Int("cpu-workers", 0, "physical-core AVX2 miss workers (0 = auto)")
	flag.Parse()

	log.Printf("sinference starting (listen=%s, vram-keep=%d MiB, kv-resident=%d)", *addr, *keepVRAM, *kvCells)
	eng, err := engine.Load(engine.Options{
		Shard1Path:      *shard1,
		Shard2Path:      *shard2,
		Shard3Path:      *shard3,
		ProfilePath:     *profile,
		ESPPath:         *esp,
		KeepVRAMMiB:     *keepVRAM,
		MaxVRAMSegments: *maxVRAMSegs,
		CopyRAMExperts:  *copyRAM,
		KVResidentCells: *kvCells,
		CPUWorkers:      *cpuWorkers,
	})
	if err != nil {
		log.Fatalf("engine load failed: %v", err)
	}
	defer eng.Close()

	log.Printf("READY in %.2fs | Tier1 VRAM: %d experts (%d x 512MiB segs) | Tier2 RAM: %d experts (%d x 512MiB segs)",
		eng.Metrics.LoadDurationSec,
		eng.Metrics.VRAMExpertCount, eng.Metrics.VRAMExpertSegs,
		eng.Metrics.RAMExpertCount, eng.Metrics.RAMExpertSegs)

	srv := &http.Server{
		Addr:    *addr,
		Handler: server.New(eng),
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
