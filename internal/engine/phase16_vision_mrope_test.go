package engine

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/vision"
)

var testMMProjPath = testutil.MMProj()

func makeSolidPNG(t *testing.T, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	return buf.Bytes()
}

func TestPhase16MRoPEPositionMath(t *testing.T) {
	// 10 text tokens + 4x4 image (16 tokens) + 5 text tokens = 31 tokens
	spans := []ImageSpan{{TokenOffset: 10, GridW: 4, GridH: 4}}
	pos3D, delta := BuildMRoPEPositions(31, spans)
	if len(pos3D) != 31*3 {
		t.Fatalf("pos3D len=%d want 93", len(pos3D))
	}
	if pos3D[9*3] != 9 || pos3D[9*3+1] != 9 || pos3D[9*3+2] != 9 {
		t.Fatalf("tok 9 pos3D=%v want [9 9 9]", pos3D[9*3:10*3])
	}
	// Image token (my=2, mx=3) -> index 10 + 2*4 + 3 = 21 -> (10, 12, 13)
	if pos3D[21*3] != 10 || pos3D[21*3+1] != 12 || pos3D[21*3+2] != 13 {
		t.Fatalf("img(2,3) pos3D=%v want [10 12 13]", pos3D[21*3:22*3])
	}
	// Post-image text token 26: cur advanced from 10 by max(4,4)=4 -> (14, 14, 14)
	if pos3D[26*3] != 14 || pos3D[26*3+1] != 14 || pos3D[26*3+2] != 14 {
		t.Fatalf("tok 26 pos3D=%v want [14 14 14]", pos3D[26*3:27*3])
	}
	if delta != -12 {
		t.Fatalf("mropeDelta=%d want -12", delta)
	}
	pNil, d0 := BuildMRoPEPositions(10, nil)
	if pNil != nil || d0 != 0 {
		t.Fatalf("pure text returned (%v, %d), want (nil, 0)", pNil, d0)
	}
}

func TestPhase16VisionGPUMRoPEE2E(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}
	if _, err := os.Stat(testMMProjPath); err != nil {
		t.Skipf("mmproj not present: %v", err)
	}

	vis, err := vision.Load(testMMProjPath)
	if err != nil {
		t.Fatalf("vision.Load: %v", err)
	}
	defer vis.Close()

	eng, err := Load(Options{
		Shard1Path:       testShard1,
		Shard2Path:       testShard2,
		PLEPath:          testPLE,
		MaxContextLength: 4096,
		KVResidentCells:  4096,
	})
	if err != nil {
		t.Fatalf("engine.Load: %v", err)
	}
	defer eng.Close()

	runImageColorCheck := func(name string, col color.RGBA, wantSubstr string) {
		t.Helper()
		pngBytes := makeSolidPNG(t, 128, 128, col)
		embeds, mw, mh, err := vis.EncodeImageBytes(pngBytes)
		if err != nil {
			t.Fatalf("%s EncodeImageBytes: %v", name, err)
		}
		prompt := "<|im_start|>user\n<|vision_start|>" + strings.Repeat("<|image_pad|>", len(embeds)) +
			"<|vision_end|>What is the single main color of this image? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
		ids := eng.Tokenizer.Encode(prompt, true)
		imgStart := -1
		for i, id := range ids {
			if id == TokenImagePad {
				imgStart = i
				break
			}
		}
		if imgStart < 0 {
			t.Fatalf("%s: no TokenImagePad found in tokenized prompt", name)
		}
		res, err := eng.Generate(GenerateRequest{
			PromptTokens: ids,
			ImageSpans: []ImageSpan{{
				TokenOffset: imgStart,
				GridW:       mw,
				GridH:       mh,
				Embeds:      embeds,
			}},
			MaxTokens: 24,
			Sampling:  SamplingParams{Temperature: 0},
		})
		if err != nil {
			t.Fatalf("%s Generate: %v", name, err)
		}
		ans := strings.TrimSpace(eng.Tokenizer.Decode(res.Tokens, true))
		t.Logf("[%s %dx%d (%d img toks)] prompt=%d toks -> answer=%q (prefill=%.1fms decode=%.1fms)",
			name, mw*32, mh*32, len(embeds), len(ids), ans, res.PrefillMS, res.DecodeMS)
		if !strings.Contains(strings.ToLower(ans), wantSubstr) {
			t.Fatalf("%s: expected answer containing %q, got %q", name, wantSubstr, ans)
		}
	}

	// Test 1: Solid red 128x128 (4x4=16 visual tokens -> exercises PrefillChunk + 3D M-RoPE!)
	runImageColorCheck("SolidRed", color.RGBA{R: 235, G: 20, B: 20, A: 255}, "red")
	// Test 2: Solid blue 128x128 (same dimensions & token IDs -> verifies ImageDigest isolation + blue recognition!)
	runImageColorCheck("SolidBlue", color.RGBA{R: 20, G: 40, B: 235, A: 255}, "blue")
	// Test 3: Solid green 128x128
	runImageColorCheck("SolidGreen", color.RGBA{R: 20, G: 215, B: 30, A: 255}, "green")
}
