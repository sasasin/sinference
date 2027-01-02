package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-core/chat"
	"github.com/sasasin/sinference-core/chat/qwen"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/vision"
)

var (
	testMMProj = testutil.MMProj()
	testS1     = testutil.Shard1()
	testS2     = testutil.Shard2()
	testPLE    = testutil.PLE()
)

func TestMultimodalContentParsingErrorsWithoutVision(t *testing.T) {
	srv := New(nil)
	// OpenAI image_url without loaded vision encoder must return clear error
	oaiBody, _ := json.Marshal(map[string]any{
		"model": ModelID,
		"messages": []any{map[string]any{
			"role": "user",
			"content": []any{
				map[string]any{"type": "text", "text": "describe"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,AAAA"}},
			},
		}},
	})
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(oaiBody)))
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "vision encoder is not loaded") {
		t.Fatalf("expected vision-not-loaded error, got %d: %s", rec.Code, rec.Body.String())
	}
	// Anthropic image without loaded vision encoder
	anthBody, _ := json.Marshal(map[string]any{
		"model": ModelID,
		"messages": []any{map[string]any{
			"role": "user",
			"content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "AAAA"}},
			},
		}},
	})
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/messages", bytes.NewReader(anthBody)))
	if rec2.Code != http.StatusBadRequest || !strings.Contains(rec2.Body.String(), "vision encoder is not loaded") {
		t.Fatalf("expected anthropic vision-not-loaded error, got %d: %s", rec2.Code, rec2.Body.String())
	}
}

func TestAttachImageSpans(t *testing.T) {
	ids := []int32{1, 2, engine.TokenImagePad, engine.TokenImagePad, 3, engine.TokenImagePad, 4}
	imgs := []chat.EncodedImage{
		{GridW: 2, GridH: 1, Embeds: [][]float32{{1}, {2}}},
		{GridW: 1, GridH: 1, Embeds: [][]float32{{3}}},
	}
	spans, err := qwen.NewCodec(qwenSpecialTokens()).AttachImageSpans(ids, imgs)
	if err != nil {
		t.Fatalf("AttachImageSpans: %v", err)
	}
	if len(spans) != 2 || spans[0].TokenOffset != 2 || len(spans[0].Embeds) != 2 || spans[1].TokenOffset != 5 || len(spans[1].Embeds) != 1 {
		t.Fatalf("unexpected spans: %+v", spans)
	}
}

func TestHTTPMultimodalOpenAIAndAnthropicE2E(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testS1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}
	if _, err := os.Stat(testMMProj); err != nil {
		t.Skipf("mmproj not present: %v", err)
	}

	vis, err := vision.Load(testMMProj)
	if err != nil {
		t.Fatalf("vision.Load: %v", err)
	}
	defer vis.Close()

	eng, err := engine.Load(engine.Options{
		Shard1Path:       testS1,
		Shard2Path:       testS2,
		PLEPath:          testPLE,
		MaxContextLength: 4096,
		KVResidentCells:  4096,
	})
	if err != nil {
		t.Fatalf("engine.Load: %v", err)
	}
	defer eng.Close()

	srv := New(eng)
	srv.SetVision(vis)

	// Build a 128x128 solid bright yellow PNG
	img := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for y := range 128 {
		for x := range 128 {
			img.Set(x, y, color.RGBA{R: 250, G: 235, B: 20, A: 255})
		}
	}
	var pngBuf bytes.Buffer
	if err := png.Encode(&pngBuf, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	b64 := base64.StdEncoding.EncodeToString(pngBuf.Bytes())

	// 1. OpenAI /v1/chat/completions multimodal request
	oaBody, _ := json.Marshal(map[string]any{
		"model":       ModelID,
		"temperature": 0.0,
		"max_tokens":  20,
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + b64}},
					map[string]any{"type": "text", "text": "What color is this solid image? Reply with one word."},
				},
			},
		},
	})
	req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(oaBody))
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("OpenAI multimodal HTTP %d: %s", rec.Code, rec.Body.String())
	}
	var oaResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &oaResp); err != nil || len(oaResp.Choices) == 0 {
		t.Fatalf("invalid OpenAI response: %s", rec.Body.String())
	}
	t.Logf("[HTTP OpenAI /v1/chat/completions] Yellow PNG -> %q", oaResp.Choices[0].Message.Content)
	if !strings.Contains(strings.ToLower(oaResp.Choices[0].Message.Content), "yellow") {
		t.Fatalf("OpenAI multimodal expected yellow, got %q", oaResp.Choices[0].Message.Content)
	}

	// 2. Anthropic /v1/messages multimodal request
	anthBody, _ := json.Marshal(map[string]any{
		"model":       ModelID,
		"temperature": 0.0,
		"max_tokens":  20,
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": b64}},
					map[string]any{"type": "text", "text": "What color is this solid image? Reply with one word."},
				},
			},
		},
	})
	req2 := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/messages", bytes.NewReader(anthBody))
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("Anthropic multimodal HTTP %d: %s", rec2.Code, rec2.Body.String())
	}
	var anthResp struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &anthResp); err != nil || len(anthResp.Content) == 0 {
		t.Fatalf("invalid Anthropic response: %s", rec2.Body.String())
	}
	t.Logf("[HTTP Anthropic /v1/messages] Yellow PNG -> %q", anthResp.Content[0].Text)
	if !strings.Contains(strings.ToLower(anthResp.Content[0].Text), "yellow") {
		t.Fatalf("Anthropic multimodal expected yellow, got %q", anthResp.Content[0].Text)
	}
}
