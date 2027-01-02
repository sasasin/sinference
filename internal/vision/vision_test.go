package vision

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

var testMMProj = testutil.MMProj()

func TestVisionEncoderGPUvsCPUAndSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testMMProj); err != nil {
		t.Skipf("mmproj not present: %v", err)
	}
	enc, err := Load(testMMProj)
	if err != nil {
		t.Fatalf("vision.Load: %v", err)
	}
	defer enc.Close()
	t.Logf("Vision GPU loaded in %.2fs (VRAM=%.1f MiB, layers=%d, d=%d -> proj=%d)",
		enc.LoadDurationS, float64(enc.VRAMBytes)/(1<<20), enc.Cfg.BlockCount, enc.Cfg.HiddenDim, enc.Cfg.ProjDim)

	// 1. Exact GPU vs CPU oracle parity on 64x64 (4x4=16 patches -> 2x2=4 merged tokens [2560])
	const w64, h64 = 64, 64
	rgb := make([]float32, 3*w64*h64)
	for i := range rgb {
		rgb[i] = float32(math.Sin(float64(i)*0.07)) * 0.8
	}

	tCPU := time.Now()
	cpuToks, err := enc.EncodeImageCPU(rgb, w64, h64)
	cpuMS := float64(time.Since(tCPU).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("EncodeImageCPU: %v", err)
	}

	// Warmup + timed GPU run
	_, err = enc.EncodeImage(rgb, w64, h64)
	if err != nil {
		t.Fatalf("EncodeImage GPU warmup: %v", err)
	}
	tGPU := time.Now()
	gpuToks, err := enc.EncodeImage(rgb, w64, h64)
	gpuMS := float64(time.Since(tGPU).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("EncodeImage GPU: %v", err)
	}
	if len(gpuToks) != 4 || len(gpuToks[0]) != 2560 {
		t.Fatalf("unexpected GPU output shape: %d x %d", len(gpuToks), len(gpuToks[0]))
	}

	var dot, normA, normB, maxDiff float64
	for ti := range cpuToks {
		for d := range cpuToks[ti] {
			a := float64(cpuToks[ti][d])
			b := float64(gpuToks[ti][d])
			if math.IsNaN(b) || math.IsInf(b, 0) {
				t.Fatalf("NaN/Inf in GPU output at tok=%d dim=%d", ti, d)
			}
			dot += a * b
			normA += a * a
			normB += b * b
			if diff := math.Abs(a - b); diff > maxDiff {
				maxDiff = diff
			}
		}
	}
	cos := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	t.Logf("[GPU vs CPU 64x64] cos=%.7f maxDiff=%.2e | CPU=%.1f ms vs GPU=%.2f ms (%.1fx speedup!)",
		cos, maxDiff, cpuMS, gpuMS, cpuMS/gpuMS)
	if cos < 0.99999 || maxDiff > 1e-2 {
		t.Fatalf("GPU vs CPU parity failed: cos=%.7f maxDiff=%.2e", cos, maxDiff)
	}

	// 2. Benchmark 384x384 and 768x768 on GPU!
	for _, sz := range []int{384, 768} {
		img := make([]float32, 3*sz*sz)
		for i := range img {
			img[i] = float32((i%255)-127) / 127.0
		}
		_, _ = enc.EncodeImage(img, sz, sz) // grow workspace once
		ts := time.Now()
		out, err := enc.EncodeImage(img, sz, sz)
		ms := float64(time.Since(ts).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("EncodeImage(%dx%d): %v", sz, sz, err)
		}
		wantTok := (sz / 32) * (sz / 32)
		if len(out) != wantTok {
			t.Fatalf("%dx%d: got %d tokens, want %d", sz, sz, len(out), wantTok)
		}
		t.Logf("[GPU Benchmark %dx%d] %d patches -> %d visual tokens in %.1f ms", sz, sz, (sz/16)*(sz/16), len(out), ms)
	}

	// 3. Test PNG EncodeImageBytes (arbitrary resolution auto-resized to multiple of 32)
	rgba := image.NewRGBA(image.Rect(0, 0, 100, 75))
	for y := range 75 {
		for x := range 100 {
			rgba.Set(x, y, color.RGBA{R: 220, G: 30, B: 30, A: 255})
		}
	}
	var pngBuf bytes.Buffer
	if err := png.Encode(&pngBuf, rgba); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	toks, mw, mh, err := enc.EncodeImageBytes(pngBuf.Bytes())
	if err != nil {
		t.Fatalf("EncodeImageBytes: %v", err)
	}
	if len(toks) != mw*mh || mw <= 0 || mh <= 0 {
		t.Fatalf("unexpected EncodeImageBytes result: len=%d mw=%d mh=%d", len(toks), mw, mh)
	}
	t.Logf("[PNG 100x75] EncodeImageBytes -> grid=%dx%d (%d visual tokens) OK", mw, mh, len(toks))
}
