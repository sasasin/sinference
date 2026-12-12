package engine

import (
	"math"
	"os"
	"path/filepath"
	"syscall"
	"testing"

	"github.com/sasasin/sinference/internal/iouring"
)

const testESPPath = "/home/sasasin/.local/share/strata/Strata-data/control/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"

func TestPhase18AdaptProfileSaveReloadAndIOUringBatch(t *testing.T) {
	// 1. AdaptiveCache SaveProfile -> LoadExpertProfile round-trip in exact STRP binary format
	ac := &AdaptiveCache{
		scores: make([]float32, 48*512),
	}
	ac.scores[7*512+123] = 999.0
	ac.scores[3*512+42] = 500.0
	ac.scores[0*512+1] = 100.0

	pPath := filepath.Join(t.TempDir(), "adapt-profile.bin")
	if err := ac.SaveProfile(pPath, 48, 512); err != nil {
		t.Fatalf("SaveProfile: %v", err)
	}
	loaded, err := LoadExpertProfile(pPath, 48, 512)
	if err != nil {
		t.Fatalf("LoadExpertProfile: %v", err)
	}
	if len(loaded) != 48*512 {
		t.Fatalf("loaded len=%d want %d", len(loaded), 48*512)
	}
	if loaded[0].Layer != 7 || loaded[0].Expert != 123 || loaded[1].Layer != 3 || loaded[1].Expert != 42 || loaded[2].Layer != 0 || loaded[2].Expert != 1 {
		t.Fatalf("unexpected top-3 reloaded ranks: %+v", loaded[:3])
	}
	t.Logf("[AdaptProfileSave] Top-3 round-trip exact: %+v", loaded[:3])

	// 2. io_uring 64-blob async O_DIRECT batch reader exactness check
	tmpFile := filepath.Join(t.TempDir(), "direct_test.bin")
	refData := make([]byte, 256*1024)
	for i := range refData {
		refData[i] = byte((i*31 + 17) & 0xFF)
	}
	if err := os.WriteFile(tmpFile, refData, 0o644); err != nil {
		t.Fatalf("write temp: %v", err)
	}
	df, _, err := iouring.OpenDirect(tmpFile)
	if err != nil {
		t.Skipf("O_DIRECT unavailable on tempdir: %v", err)
	}
	defer df.Close()
	ring, err := iouring.NewRing(128)
	if err != nil {
		t.Skipf("io_uring unavailable: %v", err)
	}
	defer ring.Close()
	arena, err := syscall.Mmap(-1, 0, 2<<20, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap arena: %v", err)
	}
	defer syscall.Munmap(arena)

	// 64 unaligned sub-ranges spanning the file
	jobs := make([]ioUringBlobJob, 64)
	for i := 0; i < 64; i++ {
		off := uint64(i*3911 + 137)
		sz := 1733
		jobs[i] = ioUringBlobJob{fileOff: off, dst: make([]byte, sz)}
	}
	if err := readBlobsDirectIOUring(ring, int(df.Fd()), jobs, arena); err != nil {
		t.Fatalf("readBlobsDirectIOUring: %v", err)
	}
	for i, j := range jobs {
		want := refData[j.fileOff : j.fileOff+uint64(len(j.dst))]
		for k := range want {
			if j.dst[k] != want[k] {
				t.Fatalf("job[%d] byte[%d] mismatch: got %x want %x", i, k, j.dst[k], want[k])
			}
		}
	}
	t.Logf("[io_uring 64-blob O_DIRECT] 64 unaligned blobs bit-identical PASS")
}

func TestPhase18ESPAddModeSingleLayerAndMultiVector(t *testing.T) {
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}
	if _, err := os.Stat(testESPPath); err != nil {
		t.Skipf("ESP control vector not present: %v", err)
	}

	// Load engine with repeatable scaled vectors (0.01 + 0.01 = 0.02), layer-range 10..20, single:15, mode=add!
	eng, err := Load(Options{
		Shard1Path: testShard1,
		Shard2Path: testShard2,
		Shard3Path: testShard3,
		ControlVectors: []ControlVectorSpec{
			{Path: testESPPath, Scale: 0.01},
			{Path: testESPPath, Scale: 0.01},
		},
		CVecLayerFirst:  10,
		CVecLayerLast:   20,
		CVecDir:          "single:15",
		CVecMode:         "add",
		MaxVRAMSegments:  8,
		MaxContextLength: 4096,
		KVResidentCells:  4096,
	})
	if err != nil {
		t.Fatalf("engine.Load with ESP add+single:15+multi-vec: %v", err)
	}
	defer eng.Close()

	if !eng.espLoaded || !eng.espModeAdd || eng.espDigest == "" {
		t.Fatalf("ESP state invalid: loaded=%v add=%v digest=%q", eng.espLoaded, eng.espModeAdd, eng.espDigest)
	}
	// Verify layer range [10..20] populated with identical single:15 BDA & outside range is 0!
	if eng.espDirs[9] != 0 || eng.espDirs[21] != 0 || eng.espDirs[10] == 0 || eng.espDirs[10] != eng.espDirs[20] {
		t.Fatalf("single:15 layer-range [10..20] mismatch: d9=%x d10=%x d20=%x d21=%x",
			eng.espDirs[9], eng.espDirs[10], eng.espDirs[20], eng.espDirs[21])
	}

	// Compare PrefillChunk (espOn=true, add mode) vs ForwardBatch (espOn=true, add mode) on a 40-token prompt!
	prompt := "<|im_start|>user\nExplain Vulkan Wave32 briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	toks := eng.Tokenizer.Encode(prompt, true)

	st1 := eng.activeSession
	eng.ResetSession(st1, true)
	lgPrefill, err := eng.PrefillChunk(st1, toks, true, true)
	if err != nil {
		t.Fatalf("PrefillChunk(ESP add): %v", err)
	}
	pfCopy := append([]float32(nil), lgPrefill...)

	// Reference: token-by-token ForwardBatch (uses HCWriteNormBatch / Megakernel add mode!)
	eng.ResetSession(st1, true)
	var lgDec []float32
	for off := 0; off < len(toks); off += 4 {
		end := off + 4
		if end > len(toks) {
			end = len(toks)
		}
		isLast := end == len(toks)
		out, err := eng.ForwardBatch(st1, toks[off:end], isLast, true, true)
		if err != nil {
			t.Fatalf("ForwardBatch(ESP add): %v", err)
		}
		if isLast {
			lgDec = out[(end-off-1)*eng.Cfg.VocabSize:]
		}
	}

	// Verify Prefill add-mode logits match Decode add-mode logits (top-1 match & low KL)!
	topPF, topDec := 0, 0
	for i := 1; i < len(pfCopy); i++ {
		if pfCopy[i] > pfCopy[topPF] {
			topPF = i
		}
		if lgDec[i] > lgDec[topDec] {
			topDec = i
		}
	}
	var maxL float64 = -1e30
	for _, v := range lgDec {
		if float64(v) > maxL {
			maxL = float64(v)
		}
	}
	var sumP, sumQ, maxPF float64
	maxPF = -1e30
	for _, v := range pfCopy {
		if float64(v) > maxPF {
			maxPF = float64(v)
		}
	}
	for i := range lgDec {
		sumP += math.Exp(float64(lgDec[i]) - maxL)
		sumQ += math.Exp(float64(pfCopy[i]) - maxPF)
	}
	var kl float64
	for i := range lgDec {
		p := math.Exp(float64(lgDec[i])-maxL) / sumP
		q := math.Exp(float64(pfCopy[i])-maxPF) / sumQ
		if p > 1e-12 && q > 1e-12 {
			kl += p * math.Log(p/q)
		}
	}
	t.Logf("[ESP add+single:15+2xScaled] Prefill vs Decode: top1=%d/%d KL=%.6f digest=%s", topPF, topDec, kl, eng.espDigest)
	if topPF != topDec || kl > 0.01 {
		t.Fatalf("ESP add mode Prefill vs Decode divergence: top1=%d/%d KL=%.6f", topPF, topDec, kl)
	}
}
