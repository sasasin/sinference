package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
)

func TestPhase17StreamParserSplitTags(t *testing.T) {
	raw := "Thinking step 1.\n</think>\n\nHello world!\n<tool_call>\n<function=search>\n<parameter=q>\nVulkan 1.4\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>\n<tool_call>{\"name\":\"ping\",\"arguments\":{\"host\":\"localhost\"}}</tool_call>"

	// Feed 2 bytes at a time to stress-test split tags across arbitrary token boundaries!
	p := NewStreamParser(true)
	var reasoning, content strings.Builder
	var calls []ToolCall
	collect := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				reasoning.WriteString(ev.Text)
			case StreamEventContent:
				content.WriteString(ev.Text)
			case StreamEventToolCall:
				calls = append(calls, ev.ToolCall)
			}
		}
	}
	for i := 0; i < len(raw); i += 2 {
		end := min(i+2, len(raw))
		collect(p.Feed(raw[i:end]))
	}
	collect(p.Flush())

	if strings.TrimSpace(reasoning.String()) != "Thinking step 1." {
		t.Fatalf("reasoning=%q", reasoning.String())
	}
	if strings.TrimSpace(content.String()) != "Hello world!" {
		t.Fatalf("content=%q", content.String())
	}
	if len(calls) != 2 {
		t.Fatalf("expected 2 tool calls, got %d: %+v", len(calls), calls)
	}
	if calls[0].Name != "search" || calls[0].Arguments["q"] != "Vulkan 1.4" || calls[0].Arguments["limit"] != float64(5) {
		t.Fatalf("call[0]=%+v", calls[0])
	}
	if calls[1].Name != "ping" || calls[1].Arguments["host"] != "localhost" {
		t.Fatalf("call[1]=%+v", calls[1])
	}
}

func TestPhase17ChatTemplateShard1Compliance(t *testing.T) {
	msgs := []ChatMessage{
		{Role: "system", Content: "Be helpful."},
		{Role: "user", Content: "Check Tokyo and Osaka weather."},
		{
			Role:             "assistant",
			ReasoningContent: "Need two calls.",
			Content:          "Checking both.",
			ToolCalls: []ToolCall{
				{ID: "call_1", Name: "weather", Arguments: map[string]any{"city": "Tokyo"}},
				{ID: "call_2", Name: "weather", Arguments: map[string]any{"city": "Osaka"}},
			},
		},
		{Role: "tool", Content: `{"temp":22}`},
		{Role: "tool", Content: `{"temp":24}`},
	}
	tools := []any{map[string]any{"type": "function", "function": map[string]any{"name": "weather"}}}
	rendered := RenderChatMLWithOptions(msgs, tools, true, ChatTemplateOptions{ReasoningEffort: "low"})

	// 1. Reasoning effort guidance present
	if !strings.Contains(rendered, "Reasoning effort is set to low.") {
		t.Fatalf("missing reasoning_effort low instruction in:\n%s", rendered)
	}
	// 2. <IMPORTANT> tool reminder present
	if !strings.Contains(rendered, "<IMPORTANT>") {
		t.Fatalf("missing <IMPORTANT> block")
	}
	// 3. Historical assistant tool_calls serialized as Qwen3.8 XML
	if !strings.Contains(rendered, "<function=weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>") {
		t.Fatalf("missing historical XML tool_call in:\n%s", rendered)
	}
	// 4. Consecutive tool messages merged into ONE <|im_start|>user turn!
	wantMergedTools := "<|im_start|>user\n<tool_response>\n{\"temp\":22}\n</tool_response>\n<tool_response>\n{\"temp\":24}\n</tool_response><|im_end|>\n"
	if !strings.Contains(rendered, wantMergedTools) {
		t.Fatalf("consecutive tool responses were not merged per Shard 1 template:\n%s", rendered)
	}
}

func TestPhase17HTTP3ProtocolStreamingCancelAndMetrics(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testS1); err != nil {
		t.Skipf("model shards not present: %v", err)
	}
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

	// 1. OpenAI /v1/chat/completions SSE stream with enable_thinking + stream_options.include_usage + stop string
	oaBody, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"temperature":     0.0,
		"max_tokens":      48,
		"stream":          true,
		"enable_thinking": true,
		"stream_options":  map[string]any{"include_usage": true},
		"messages":        []any{map[string]any{"role": "user", "content": "Say hello in one word."}},
	})
	req1 := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(oaBody))
	rec1 := httptest.NewRecorder()
	srv.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("OpenAI SSE HTTP %d: %s", rec1.Code, rec1.Body.String())
	}
	body1 := rec1.Body.String()
	if !strings.Contains(body1, `"reasoning_content"`) || !strings.Contains(body1, `"usage"`) || !strings.Contains(body1, "data: [DONE]") {
		t.Fatalf("OpenAI SSE missing reasoning_content/usage/[DONE]: %s", body1[:min(len(body1), 600)])
	}
	t.Logf("[OpenAI SSE] reasoning_content + usage + [DONE] PASS (%d B)", len(body1))

	// 2. OpenAI /v1/responses SSE streaming (stream: true!)
	respBody, _ := json.Marshal(map[string]any{
		"model":             ModelID,
		"temperature":       0.0,
		"max_output_tokens": 24,
		"stream":            true,
		"input":             "What is 3 + 4? Reply with the number only.",
	})
	req2 := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/responses", bytes.NewReader(respBody))
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("Responses SSE HTTP %d: %s", rec2.Code, rec2.Body.String())
	}
	body2 := rec2.Body.String()
	if !strings.Contains(body2, "event: response.created") || !strings.Contains(body2, "event: response.output_text.delta") || !strings.Contains(body2, "event: response.completed") {
		t.Fatalf("Responses SSE missing expected events: %s", body2)
	}
	if !strings.Contains(body2, "7") {
		t.Fatalf("Responses SSE missing answer '7': %s", body2)
	}
	t.Logf("[Responses SSE] created + output_text.delta + completed PASS (%d B)", len(body2))

	// 3. Anthropic /v1/messages SSE streaming with thinking enabled + stop_sequences!
	anthBody, _ := json.Marshal(map[string]any{
		"model":          ModelID,
		"temperature":    0.0,
		"max_tokens":     48,
		"stream":         true,
		"thinking":       map[string]any{"type": "enabled"},
		"stop_sequences": []string{"STOP_NOW"},
		"messages":       []any{map[string]any{"role": "user", "content": "Output: ALPHA STOP_NOW BETA"}},
	})
	req3 := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/messages", bytes.NewReader(anthBody))
	rec3 := httptest.NewRecorder()
	srv.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("Anthropic SSE HTTP %d: %s", rec3.Code, rec3.Body.String())
	}
	body3 := rec3.Body.String()
	if !strings.Contains(body3, `"thinking_delta"`) || !strings.Contains(body3, "event: message_delta") || !strings.Contains(body3, "event: message_stop") {
		t.Fatalf("Anthropic SSE missing thinking_delta/message_delta/message_stop: %s", body3[:min(len(body3), 600)])
	}
	t.Logf("[Anthropic SSE] thinking_delta + message_delta + message_stop PASS (%d B)", len(body3))

	// 4. Request cancellation propagation (pre-cancelled context must return immediately without hanging)
	cCtx, cancel := context.WithCancel(context.Background())
	cancel()
	req4 := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/responses", bytes.NewReader(respBody)).WithContext(cCtx)
	rec4 := httptest.NewRecorder()
	srv.ServeHTTP(rec4, req4)
	t.Logf("[Cancellation] pre-cancelled request exited cleanly (status=%d, body=%dB)", rec4.Code, rec4.Body.Len())

	// 5. GET /metrics vLLM Prometheus compatibility + tier experts
	req5 := httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/metrics", nil)
	rec5 := httptest.NewRecorder()
	srv.ServeHTTP(rec5, req5)
	met := rec5.Body.String()
	for _, want := range []string{
		"vllm:num_requests_running",
		"vllm:prompt_tokens_total",
		"vllm:generation_tokens_total",
		"vllm:time_to_first_token_seconds",
		"vllm:time_per_output_token_seconds",
		`sinference_tier_experts{tier="vram"}`,
	} {
		if !strings.Contains(met, want) {
			t.Fatalf("/metrics missing %q:\n%s", want, met)
		}
	}
	t.Logf("[Metrics] vLLM Prometheus + per-tier expert metrics PASS")
}
