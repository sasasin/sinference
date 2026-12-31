package server

import (
	"bufio"
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/testutil"
	"github.com/sasasin/sinference/internal/vision"
)

func TestParserThinkAndToolCall(t *testing.T) {
	raw := "Let me check the weather.\n</think>\nI will check now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
	p := ParseAssistantOutput(raw, true)
	if p.Reasoning != "Let me check the weather." {
		t.Fatalf("reasoning = %q", p.Reasoning)
	}
	if p.Content != "I will check now." {
		t.Fatalf("content = %q", p.Content)
	}
	if len(p.ToolCalls) != 1 || p.ToolCalls[0].Name != "get_weather" {
		t.Fatalf("tool calls = %+v", p.ToolCalls)
	}
	if p.ToolCalls[0].Arguments["city"] != "Tokyo" || p.ToolCalls[0].Arguments["days"] != float64(3) {
		t.Fatalf("args = %+v", p.ToolCalls[0].Arguments)
	}
}

func TestHTTPServerMultiProtocolE2E(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	s1 := testutil.Shard1()
	s2 := testutil.Shard2()
	s3 := testutil.PLE()
	prof := testutil.Profile()
	if _, err := os.Stat(s1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	eng, err := engine.Load(engine.Options{
		Shard1Path:      s1,
		Shard2Path:      s2,
		PLEPath:         s3,
		ProfilePath:     prof,
		KeepVRAMMiB:     2048,
		MaxVRAMSegments: 8,
		CopyRAMExperts:  false,
		KVResidentCells: 2048,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	srv := New(eng)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// 1. /health
	resp, err := testHTTPGet(t, ts.URL+"/health")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/health failed: %v %v", resp, err)
	}
	_ = resp.Body.Close()

	// 2. OpenAI /v1/chat/completions (non-streaming)
	body := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"What is the capital of Japan? Answer in one short sentence."}],"temperature":0,"max_tokens":16}`
	resp, err = testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	var oai map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&oai)
	_ = resp.Body.Close()
	choices := oai["choices"].([]any)
	msg := choices[0].(map[string]any)["message"].(map[string]any)
	content := msg["content"].(string)
	t.Logf("OpenAI /v1/chat/completions -> %q", content)
	if !strings.Contains(content, "Tokyo") {
		t.Fatalf("unexpected OpenAI response: %q", content)
	}

	// 3. Anthropic /v1/messages
	anthBody := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"日本の首都はどこですか？一文で答えてください。"}],"temperature":0,"max_tokens":16}`
	resp, err = testHTTPPost(t, ts.URL+"/v1/messages", "application/json", strings.NewReader(anthBody))
	if err != nil {
		t.Fatal(err)
	}
	var anth map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&anth)
	_ = resp.Body.Close()
	blocks := anth["content"].([]any)
	aText := blocks[0].(map[string]any)["text"].(string)
	t.Logf("Anthropic /v1/messages -> %q", aText)
	if !strings.Contains(aText, "東京") {
		t.Fatalf("unexpected Anthropic response: %q", aText)
	}

	// 4. OpenAI /v1/responses
	respBody := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","input":"2+2=","temperature":0,"max_output_tokens":8}`
	resp, err = testHTTPPost(t, ts.URL+"/v1/responses", "application/json", bytes.NewBufferString(respBody))
	if err != nil {
		t.Fatal(err)
	}
	var rObj map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&rObj)
	_ = resp.Body.Close()
	t.Logf("OpenAI /v1/responses -> %q", rObj["output_text"])
	if !strings.Contains(rObj["output_text"].(string), "4") {
		t.Fatalf("unexpected Responses output: %v", rObj["output_text"])
	}

	// 5. /metrics (Prometheus)
	resp, err = testHTTPGet(t, ts.URL+"/metrics")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/metrics failed")
	}
	_ = resp.Body.Close()

	// 6. GET /v1/elastic
	resp, err = testHTTPGet(t, ts.URL+"/v1/elastic")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/v1/elastic failed: %v %v", resp, err)
	}
	var el elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&el)
	_ = resp.Body.Close()
	if !el.Loaded || el.VRAMSegs == 0 {
		t.Fatalf("unexpected /v1/elastic status: %+v", el)
	}
}

func TestElasticEndpointsSafeWhenUnloaded(t *testing.T) {
	mgr, err := lifecycle.NewManager(lifecycle.Config{
		LazyLoad: true,
		Elastic: elastic.Config{
			VRAMKeepMiB:       1280,
			SysRAMKeepMiB:     4096,
			PressureUnloadSec: 30,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	ts := httptest.NewServer(NewWithManager(mgr))
	defer ts.Close()

	// GET /v1/elastic when unloaded must return 200 with loaded:false and configured thresholds
	resp, err := testHTTPGet(t, ts.URL+"/v1/elastic")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("GET /v1/elastic failed: %v %v", resp, err)
	}
	var st elastic.Status
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatalf("decode /v1/elastic: %v", err)
	}
	_ = resp.Body.Close()
	if st.Loaded || !st.Enabled || st.VRAMKeepMiB != 1280 || st.VRAMLowMiB != 1088 || st.VRAMHighMiB != 2304 {
		t.Fatalf("unexpected unloaded /v1/elastic: %+v", st)
	}

	// POST /v1/vram {"reserve_mib": 3072} -> effective_vram_keep_mib = max(1280, 3072) = 3072
	resp, err = testHTTPPost(t, ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": 3072}`))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("POST /v1/vram failed: %v %v", resp, err)
	}
	var st2 elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&st2)
	_ = resp.Body.Close()
	if st2.ManualReserveMiB != 3072 || st2.EffectiveVRAMKeep != 3072 {
		t.Fatalf("unexpected /v1/vram response: %+v", st2)
	}

	// Clearing manual reserve -> effective_vram_keep_mib returns to 1280
	resp, err = testHTTPPost(t, ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": 0}`))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("POST /v1/vram clear failed: %v %v", resp, err)
	}
	var st3 elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&st3)
	_ = resp.Body.Close()
	if st3.ManualReserveMiB != 0 || st3.EffectiveVRAMKeep != 1280 {
		t.Fatalf("unexpected /v1/vram clear response: %+v", st3)
	}

	// Negative reserve_mib rejected with 400
	resp, err = testHTTPPost(t, ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": -1}`))
	if err != nil || resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for negative reserve_mib, got %v %v", resp, err)
	}
	_ = resp.Body.Close()
}

func TestPhase15MultiTurnThinkPrefixMatch(t *testing.T) {
	turn1 := RenderChatML([]ChatMessage{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "What is 2+2?"},
	}, nil, false)
	turn1Full := turn1 + "4<|im_end|>\n"
	turn2 := RenderChatML([]ChatMessage{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "What is 2+2?"},
		{Role: "assistant", Content: "4"},
		{Role: "user", Content: "And 3+3?"},
	}, nil, false)
	if !strings.HasPrefix(turn2, turn1Full) {
		t.Fatalf("Turn 2 broke Turn 1 prefix cache!\nturn1Full:\n%q\nturn2:\n%q", turn1Full, turn2)
	}

	turn1Think := RenderChatML([]ChatMessage{
		{Role: "user", Content: "Solve 2+2."},
	}, nil, true)
	turn1ThinkFull := turn1Think + "2+2 is 4.\n</think>\n\n4<|im_end|>\n"
	turn2Think := RenderChatML([]ChatMessage{
		{Role: "user", Content: "Solve 2+2."},
		{Role: "assistant", ReasoningContent: "2+2 is 4.", Content: "4"},
		{Role: "user", Content: "Now 3+3."},
	}, nil, true)
	if !strings.HasPrefix(turn2Think, turn1ThinkFull) {
		t.Fatalf("Turn 2 (thinking) broke Turn 1 prefix cache!\nturn1ThinkFull:\n%q\nturn2Think:\n%q", turn1ThinkFull, turn2Think)
	}
}

func TestOpenAIChatSSEDefersFirstChunkUntilPrefillComplete(t *testing.T) {
	const prefillDelay = 60 * time.Millisecond
	var prefillFinishedUnixNano atomic.Int64

	srv := newStubServer(Options{}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 {
			return make([]int32, 128)
		},
		maxCtx: func(_ *engine.Engine) int { return 4096 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			time.Sleep(prefillDelay)
			prefillFinishedUnixNano.Store(time.Now().UnixNano())
			if req.OnToken != nil {
				req.OnToken(1, "Hello")
				req.OnToken(2, " world")
			}
			return &engine.GenerateResult{
				PromptTokens: 128,
				CachedPrefix: 64,
				Tokens:       []int32{1, 2},
				Text:         "Hello world",
				FinishReason: "stop",
			}, nil
		},
	})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	reqBody := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`
	start := time.Now()
	resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("post failed: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d, want 200", resp.StatusCode)
	}

	var firstChunkAt time.Time
	var chunks []map[string]any
	sawDone := false
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			break
		}
		if firstChunkAt.IsZero() {
			firstChunkAt = time.Now()
		}
		var obj map[string]any
		if err := json.Unmarshal([]byte(payload), &obj); err != nil {
			t.Fatalf("unmarshal chunk %q: %v", payload, err)
		}
		chunks = append(chunks, obj)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	if !sawDone {
		t.Fatalf("missing data: [DONE]")
	}

	pfDone := prefillFinishedUnixNano.Load()
	if pfDone == 0 {
		t.Fatalf("prefill did not run")
	}
	if firstChunkAt.UnixNano() < pfDone {
		t.Fatalf("first SSE chunk arrived before prefill finished (elapsed=%v, prefillDelay=%v)", firstChunkAt.Sub(start), prefillDelay)
	}
	if len(chunks) != 4 {
		t.Fatalf("got %d chunks, want 4: %+v", len(chunks), chunks)
	}

	// Chunk 0: first real token must carry role="assistant" + content="Hello".
	c0 := chunks[0]["choices"].([]any)[0].(map[string]any)
	d0 := c0["delta"].(map[string]any)
	if d0["role"] != "assistant" || d0["content"] != "Hello" || c0["finish_reason"] != nil {
		t.Fatalf("unexpected chunk 0: %+v", c0)
	}

	// Chunk 1: subsequent token must not repeat role.
	c1 := chunks[1]["choices"].([]any)[0].(map[string]any)
	d1 := c1["delta"].(map[string]any)
	if _, hasRole := d1["role"]; hasRole || d1["content"] != " world" || c1["finish_reason"] != nil {
		t.Fatalf("unexpected chunk 1: %+v", c1)
	}

	// Chunk 2: finish chunk has empty delta and finish_reason="stop".
	c2 := chunks[2]["choices"].([]any)[0].(map[string]any)
	d2 := c2["delta"].(map[string]any)
	if len(d2) != 0 || c2["finish_reason"] != "stop" {
		t.Fatalf("unexpected chunk 2: %+v", c2)
	}

	// Chunk 3: usage chunk includes prompt_tokens_details.cached_tokens.
	usage := chunks[3]["usage"].(map[string]any)
	if usage["prompt_tokens"].(float64) != 128 || usage["completion_tokens"].(float64) != 2 || usage["total_tokens"].(float64) != 130 {
		t.Fatalf("unexpected usage counts: %+v", usage)
	}
	details := usage["prompt_tokens_details"].(map[string]any)
	if details["cached_tokens"].(float64) != 64 {
		t.Fatalf("cached_tokens=%v, want 64", details["cached_tokens"])
	}
}

func TestOpenAIChatSSEEmptyAndThinkingRolePlacement(t *testing.T) {
	t.Run("empty_generation_emits_role_on_finish_chunk", func(t *testing.T) {
		srv := newStubServer(Options{}, &backendHooks{
			acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
				return nil, nil, func() {}, nil
			},
			encode: func(_ *engine.Engine, _ string) []int32 { return []int32{1, 2, 3} },
			maxCtx: func(_ *engine.Engine) int { return 4096 },
			generate: func(_ *engine.Engine, _ engine.GenerateRequest) (*engine.GenerateResult, error) {
				return &engine.GenerateResult{
					PromptTokens: 3,
					CachedPrefix: 0,
					Tokens:       nil,
					FinishReason: "stop",
				}, nil
			},
		})
		rec := httptest.NewRecorder()
		req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`))
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		var chunks []map[string]any
		for _, line := range strings.Split(rec.Body.String(), "\n") {
			if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
				continue
			}
			var obj map[string]any
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &obj); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			chunks = append(chunks, obj)
		}
		if len(chunks) != 2 {
			t.Fatalf("got %d chunks, want 2: %+v", len(chunks), chunks)
		}
		c0 := chunks[0]["choices"].([]any)[0].(map[string]any)
		d0 := c0["delta"].(map[string]any)
		if d0["role"] != "assistant" || c0["finish_reason"] != "stop" {
			t.Fatalf("unexpected empty finish chunk: %+v", c0)
		}
		details := chunks[1]["usage"].(map[string]any)["prompt_tokens_details"].(map[string]any)
		if details["cached_tokens"].(float64) != 0 {
			t.Fatalf("cached_tokens=%v, want 0", details["cached_tokens"])
		}
	})

	t.Run("thinking_first_chunk_carries_role", func(t *testing.T) {
		srv := newStubServer(Options{}, &backendHooks{
			acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
				return nil, nil, func() {}, nil
			},
			encode: func(_ *engine.Engine, _ string) []int32 { return []int32{1, 2, 3} },
			maxCtx: func(_ *engine.Engine) int { return 4096 },
			generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
				if req.OnToken != nil {
					req.OnToken(1, "plan\n</think>\nanswer")
				}
				return &engine.GenerateResult{
					PromptTokens: 3,
					CachedPrefix: 2,
					Tokens:       []int32{1},
					FinishReason: "stop",
				}, nil
			},
		})
		rec := httptest.NewRecorder()
		req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"enable_thinking":true,"stream":true}`))
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		var chunks []map[string]any
		for _, line := range strings.Split(rec.Body.String(), "\n") {
			if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
				continue
			}
			var obj map[string]any
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &obj); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			chunks = append(chunks, obj)
		}
		if len(chunks) < 3 {
			t.Fatalf("expected at least 3 chunks, got %d: %+v", len(chunks), chunks)
		}
		d0 := chunks[0]["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)
		if d0["role"] != "assistant" || d0["reasoning_content"] == "" {
			t.Fatalf("expected role + reasoning_content in chunk 0, got %+v", d0)
		}
		for i := 1; i < len(chunks); i++ {
			d := chunks[i]["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)
			if _, hasRole := d["role"]; hasRole {
				t.Fatalf("chunk %d unexpectedly repeated role: %+v", i, d)
			}
		}
	})
}

func TestOpenAIUsageCachedTokensNonStreamingAndResponses(t *testing.T) {
	srv := newStubServer(Options{}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 {
			return make([]int32, 200)
		},
		maxCtx: func(_ *engine.Engine) int { return 4096 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			if req.OnToken != nil {
				req.OnToken(1, "ok")
			}
			return &engine.GenerateResult{
				PromptTokens: 200,
				CachedPrefix: 150,
				Tokens:       []int32{1},
				Text:         "ok",
				FinishReason: "stop",
			}, nil
		},
	})

	// 1. /v1/chat/completions (non-streaming)
	recChat := httptest.NewRecorder()
	srv.ServeHTTP(recChat, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false}`)))
	if recChat.Code != http.StatusOK {
		t.Fatalf("chat status=%d body=%s", recChat.Code, recChat.Body.String())
	}
	var chatResp map[string]any
	if err := json.Unmarshal(recChat.Body.Bytes(), &chatResp); err != nil {
		t.Fatalf("unmarshal chat: %v", err)
	}
	chatDetails := chatResp["usage"].(map[string]any)["prompt_tokens_details"].(map[string]any)
	if chatDetails["cached_tokens"].(float64) != 150 {
		t.Fatalf("chat cached_tokens=%v, want 150", chatDetails["cached_tokens"])
	}

	// 2. /v1/responses (non-streaming)
	recResp := httptest.NewRecorder()
	srv.ServeHTTP(recResp, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/responses",
		strings.NewReader(`{"model":"m","input":"hi","stream":false}`)))
	if recResp.Code != http.StatusOK {
		t.Fatalf("responses status=%d body=%s", recResp.Code, recResp.Body.String())
	}
	var respObj map[string]any
	if err := json.Unmarshal(recResp.Body.Bytes(), &respObj); err != nil {
		t.Fatalf("unmarshal responses: %v", err)
	}
	respDetails := respObj["usage"].(map[string]any)["input_tokens_details"].(map[string]any)
	if respDetails["cached_tokens"].(float64) != 150 {
		t.Fatalf("responses cached_tokens=%v, want 150", respDetails["cached_tokens"])
	}

	// 3. /v1/responses (streaming)
	recStream := httptest.NewRecorder()
	srv.ServeHTTP(recStream, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/responses",
		strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
	if recStream.Code != http.StatusOK {
		t.Fatalf("responses stream status=%d body=%s", recStream.Code, recStream.Body.String())
	}
	var completed map[string]any
	for _, line := range strings.Split(recStream.Body.String(), "\n") {
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var evt map[string]any
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &evt); err == nil {
			if evt["type"] == "response.completed" {
				completed = evt["response"].(map[string]any)
			}
		}
	}
	if completed == nil {
		t.Fatalf("missing response.completed event: %s", recStream.Body.String())
	}
	streamDetails := completed["usage"].(map[string]any)["input_tokens_details"].(map[string]any)
	if streamDetails["cached_tokens"].(float64) != 150 {
		t.Fatalf("responses stream cached_tokens=%v, want 150", streamDetails["cached_tokens"])
	}
}
