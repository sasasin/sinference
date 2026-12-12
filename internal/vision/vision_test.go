package vision

import (
	"math"
	"os"
	"testing"
)

const testMMProj = "/home/sasasin/.local/share/strata/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"

func TestVisionEncoderLoadAndEncode(t *testing.T) {
	if _, err := os.Stat(testMMProj); err != nil {
		t.Skipf("mmproj not present: %v", err)
	}
	enc, err := Load(testMMProj)
	if err != nil {
		t.Fatalf("vision.Load: %v", err)
	}
	defer enc.Close()
	t.Logf("Vision loaded in %.2fs (VRAM=%.1f MiB, layers=%d, d=%d -> proj=%d)",
		enc.LoadDurationS, float64(enc.VRAMBytes)/(1<<20), enc.Cfg.BlockCount, enc.Cfg.HiddenDim, enc.Cfg.ProjDim)

	// 32x32 RGB image -> 2x2 patches -> 1 merged visual token [2560]
	rgb := make([]float32, 3*32*32)
	for i := range rgb {
		rgb[i] = float32((i%17)-8) * 0.1
	}
	toks, err := enc.EncodeImage(rgb, 32, 32)
	if err != nil {
		t.Fatalf("EncodeImage: %v", err)
	}
	if len(toks) != 1 || len(toks[0]) != 2560 {
		t.Fatalf("unexpected output shape: %d x %d", len(toks), len(toks[0]))
	}
	var sq float64
	for i, v := range toks[0] {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("NaN/Inf at dim %d", i)
		}
		sq += float64(v) * float64(v)
	}
	t.Logf("EncodeImage(32x32) -> 1 visual token [2560], rms=%.4f OK", math.Sqrt(sq/2560.0))
}
