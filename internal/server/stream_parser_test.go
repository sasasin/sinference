package server

import (
	"bytes"
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vision"
)

func runStreamParserChunked(raw string, startedInThink bool, chunkSize int) (reasoning, content string, calls []ToolCall, hasCalls bool) {
	p := NewStreamParser(startedInThink)
	var rBuf, cBuf strings.Builder
	collect := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				rBuf.WriteString(ev.Text)
			case StreamEventContent:
				cBuf.WriteString(ev.Text)
			case StreamEventToolCall:
				calls = append(calls, ev.ToolCall)
			}
		}
	}
	if chunkSize <= 0 || chunkSize >= len(raw) {
		collect(p.Feed(raw))
	} else {
		for i := 0; i < len(raw); i += chunkSize {
			end := min(i+chunkSize, len(raw))
			collect(p.Feed(raw[i:end]))
		}
	}
	collect(p.Flush())
	return rBuf.String(), cBuf.String(), calls, p.HasToolCalls()
}

func TestStreamParserToolCallInsideUnclosedThinking(t *testing.T) {
	raw := "Pod と Service は稼働している。次にアプリのログを確認する。\n\n" +
		"<tool_call>\n<function=bash>\n<parameter=command>\nkubectl -n sreader logs deployment/sreader --tail=200\n</parameter>\n<parameter=timeout>\n90\n</parameter>\n</function>\n</tool_call>"

	for _, cs := range []int{1, 2, 3, 7, 19, len(raw)} {
		reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
		if !hasCalls || len(calls) != 1 {
			t.Fatalf("chunk=%d: expected 1 tool call, got %d (hasCalls=%v)", cs, len(calls), hasCalls)
		}
		if strings.TrimSpace(reasoning) != "Pod と Service は稼働している。次にアプリのログを確認する。" {
			t.Fatalf("chunk=%d: unexpected reasoning=%q", cs, reasoning)
		}
		if strings.TrimSpace(content) != "" {
			t.Fatalf("chunk=%d: expected empty content, got %q", cs, content)
		}
		if calls[0].ID != "call_1" || calls[0].Name != "bash" {
			t.Fatalf("chunk=%d: unexpected call=%+v", cs, calls[0])
		}
		if calls[0].Arguments["command"] != "kubectl -n sreader logs deployment/sreader --tail=200" {
			t.Fatalf("chunk=%d: command=%q", cs, calls[0].Arguments["command"])
		}
		if calls[0].Arguments["timeout"] != float64(90) {
			t.Fatalf("chunk=%d: timeout=%#v", cs, calls[0].Arguments["timeout"])
		}
	}

	// Non-streaming ParseAssistantOutput must match identically.
	parsed := ParseAssistantOutput(raw, true)
	if parsed.Reasoning != "Pod と Service は稼働している。次にアプリのログを確認する。" {
		t.Fatalf("ParseAssistantOutput reasoning=%q", parsed.Reasoning)
	}
	if parsed.Content != "" {
		t.Fatalf("ParseAssistantOutput content=%q", parsed.Content)
	}
	if len(parsed.ToolCalls) != 1 || parsed.ToolCalls[0].Name != "bash" {
		t.Fatalf("ParseAssistantOutput toolCalls=%+v", parsed.ToolCalls)
	}
}

func TestStreamParserMultipleToolCallsWithoutCloseThink(t *testing.T) {
	raw := "Need two checks.\n\n" +
		"<tool_call>\n<function=read>\n<parameter=path>\na.go\n</parameter>\n</function>\n</tool_call>\n" +
		"<tool_call>{\"name\":\"ls\",\"arguments\":{\"path\":\".\"}}</tool_call>"

	for _, cs := range []int{1, 2, 5, len(raw)} {
		reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
		if !hasCalls || len(calls) != 2 {
			t.Fatalf("chunk=%d: expected 2 calls, got %d: %+v", cs, len(calls), calls)
		}
		if strings.TrimSpace(reasoning) != "Need two checks." {
			t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
		}
		if strings.TrimSpace(content) != "" {
			t.Fatalf("chunk=%d: content=%q", cs, content)
		}
		if calls[0].Name != "read" || calls[0].Arguments["path"] != "a.go" {
			t.Fatalf("chunk=%d: call[0]=%+v", cs, calls[0])
		}
		if calls[1].Name != "ls" || calls[1].Arguments["path"] != "." {
			t.Fatalf("chunk=%d: call[1]=%+v", cs, calls[1])
		}
	}
}

func TestStreamParserToolCallMentionsInsideThinkingNotMisparsed(t *testing.T) {
	t.Run("unclosed mention before close think then real tool call", func(t *testing.T) {
		raw := "The prompt requires <tool_call> tags for functions.\n</think>\n" +
			"<tool_call>\n<function=bash>\n<parameter=command>\necho ok\n</parameter>\n</function>\n</tool_call>"
		for _, cs := range []int{1, 2, 4, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if strings.TrimSpace(reasoning) != "The prompt requires <tool_call> tags for functions." {
				t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
			}
			if strings.TrimSpace(content) != "" {
				t.Fatalf("chunk=%d: content=%q", cs, content)
			}
			if !hasCalls || len(calls) != 1 || calls[0].Name != "bash" || calls[0].Arguments["command"] != "echo ok" {
				t.Fatalf("chunk=%d: calls=%+v", cs, calls)
			}
		}
	})

	t.Run("invalid closed tool_call mention stays in reasoning", func(t *testing.T) {
		raw := "Writing <tool_call>not a call</tool_call> is invalid.\n</think>\nFinal answer."
		for _, cs := range []int{1, 2, 5, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if strings.TrimSpace(reasoning) != "Writing <tool_call>not a call</tool_call> is invalid." {
				t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
			}
			if strings.TrimSpace(content) != "Final answer." {
				t.Fatalf("chunk=%d: content=%q", cs, content)
			}
			if hasCalls || len(calls) != 0 {
				t.Fatalf("chunk=%d: unexpected calls=%+v", cs, calls)
			}
		}
	})

	t.Run("unclosed mention followed by real tool call without close think", func(t *testing.T) {
		raw := "I should emit a <tool_call> now:\n<tool_call>\n<function=bash>\n<parameter=command>\nwhoami\n</parameter>\n</function>\n</tool_call>"
		for _, cs := range []int{1, 2, 6, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if strings.TrimSpace(reasoning) != "I should emit a <tool_call> now:" {
				t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
			}
			if strings.TrimSpace(content) != "" {
				t.Fatalf("chunk=%d: content=%q", cs, content)
			}
			if !hasCalls || len(calls) != 1 || calls[0].Name != "bash" || calls[0].Arguments["command"] != "whoami" {
				t.Fatalf("chunk=%d: calls=%+v", cs, calls)
			}
		}
	})

	t.Run("truncated unclosed tool_call in thinking stays reasoning on Flush", func(t *testing.T) {
		raw := "Let me check <tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /tmp/test"
		for _, cs := range []int{1, 3, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if hasCalls || len(calls) != 0 {
				t.Fatalf("chunk=%d: truncated speculative call must not execute: %+v", cs, calls)
			}
			if reasoning != raw {
				t.Fatalf("chunk=%d: reasoning=%q want=%q", cs, reasoning, raw)
			}
			if content != "" {
				t.Fatalf("chunk=%d: content=%q", cs, content)
			}
		}
	})
}

func TestStreamParserToolCallInThinkingWithLiteralTagsAndTrailingCloseThink(t *testing.T) {
	t.Run("parameter value contains literal </think> and <tool_call>", func(t *testing.T) {
		cmd := `grep -E "</think>|<tool_call>" internal/server/stream_parser.go`
		raw := "Checking parser tags.\n\n" +
			"<tool_call>\n<function=bash>\n<parameter=command>\n" + cmd + "\n</parameter>\n</function>\n</tool_call>"
		for _, cs := range []int{1, 2, 5, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if strings.TrimSpace(reasoning) != "Checking parser tags." {
				t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
			}
			if strings.TrimSpace(content) != "" {
				t.Fatalf("chunk=%d: content=%q", cs, content)
			}
			if !hasCalls || len(calls) != 1 || calls[0].Name != "bash" || calls[0].Arguments["command"] != cmd {
				t.Fatalf("chunk=%d: calls=%+v", cs, calls)
			}
		}
	})

	t.Run("stray </think> after implicit close is stripped", func(t *testing.T) {
		raw := "Thinking...\n\n<tool_call>\n<function=ping>\n<parameter=host>\nlocalhost\n</parameter>\n</function>\n</tool_call>\n</think>"
		for _, cs := range []int{1, 2, 4, len(raw)} {
			reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
			if strings.TrimSpace(reasoning) != "Thinking..." {
				t.Fatalf("chunk=%d: reasoning=%q", cs, reasoning)
			}
			if strings.TrimSpace(content) != "" {
				t.Fatalf("chunk=%d: expected stray </think> to be stripped, got content=%q", cs, content)
			}
			if !hasCalls || len(calls) != 1 || calls[0].Name != "ping" {
				t.Fatalf("chunk=%d: calls=%+v", cs, calls)
			}
		}
	})
}

func TestServerToolCallInsideUnclosedThinkingAcrossEndpoints(t *testing.T) {
	rawOut := "ログを確認する。\n\n<tool_call>\n<function=bash>\n<parameter=command>\necho hello\n</parameter>\n</function>\n</tool_call>"

	srv := newStubServer(Options{}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 {
			return []int32{1, 2, 3}
		},
		maxCtx: func(_ *engine.Engine) int { return 4096 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			if req.OnToken != nil {
				for i := 0; i < len(rawOut); i += 3 {
					end := min(i+3, len(rawOut))
					if !req.OnToken(int32(i+1), rawOut[i:end]) {
						break
					}
				}
			}
			return &engine.GenerateResult{
				PromptTokens: 3,
				Tokens:       []int32{10, 11, 12},
				Text:         rawOut,
				FinishReason: "stop",
			}, nil
		},
	})

	// 1. OpenAI /v1/chat/completions streaming
	oaiStreamReq, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"stream":          true,
		"enable_thinking": true,
		"messages":        []any{map[string]any{"role": "user", "content": "check logs"}},
	})
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(oaiStreamReq)))
	if rec.Code != http.StatusOK {
		t.Fatalf("OpenAI SSE HTTP %d: %s", rec.Code, rec.Body.String())
	}
	sse := rec.Body.String()
	if !strings.Contains(sse, `"reasoning_content"`) {
		t.Fatalf("OpenAI SSE missing reasoning_content: %s", sse)
	}
	if !strings.Contains(sse, `"tool_calls"`) || !strings.Contains(sse, `"name":"bash"`) {
		t.Fatalf("OpenAI SSE missing parsed tool_calls: %s", sse)
	}
	if !strings.Contains(sse, `"finish_reason":"tool_calls"`) {
		t.Fatalf("OpenAI SSE expected finish_reason=tool_calls: %s", sse)
	}

	// 2. OpenAI /v1/chat/completions non-streaming
	oaiReq, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"stream":          false,
		"enable_thinking": true,
		"messages":        []any{map[string]any{"role": "user", "content": "check logs"}},
	})
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(oaiReq)))
	if rec2.Code != http.StatusOK {
		t.Fatalf("OpenAI JSON HTTP %d: %s", rec2.Code, rec2.Body.String())
	}
	var oaiResp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				ToolCalls        []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &oaiResp); err != nil {
		t.Fatalf("decode OpenAI JSON: %v", err)
	}
	if len(oaiResp.Choices) != 1 || oaiResp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("unexpected finish_reason: %+v", oaiResp)
	}
	if oaiResp.Choices[0].Message.ReasoningContent != "ログを確認する。" {
		t.Fatalf("unexpected reasoning_content: %q", oaiResp.Choices[0].Message.ReasoningContent)
	}
	if len(oaiResp.Choices[0].Message.ToolCalls) != 1 || oaiResp.Choices[0].Message.ToolCalls[0].Function.Name != "bash" {
		t.Fatalf("unexpected tool_calls: %+v", oaiResp.Choices[0].Message.ToolCalls)
	}

	// 3. Anthropic /v1/messages streaming
	anthReq, _ := json.Marshal(map[string]any{
		"model":    ModelID,
		"stream":   true,
		"thinking": map[string]any{"type": "enabled"},
		"messages": []any{map[string]any{"role": "user", "content": "check logs"}},
	})
	rec3 := httptest.NewRecorder()
	srv.ServeHTTP(rec3, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/messages", bytes.NewReader(anthReq)))
	if rec3.Code != http.StatusOK {
		t.Fatalf("Anthropic SSE HTTP %d: %s", rec3.Code, rec3.Body.String())
	}
	anthSSE := rec3.Body.String()
	if !strings.Contains(anthSSE, `"thinking_delta"`) || !strings.Contains(anthSSE, `"type":"tool_use"`) || !strings.Contains(anthSSE, `"stop_reason":"tool_use"`) {
		t.Fatalf("Anthropic SSE missing thinking_delta/tool_use/stop_reason: %s", anthSSE)
	}

	// 4. OpenAI /v1/responses streaming
	respReq, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"stream":          true,
		"enable_thinking": true,
		"input":           "check logs",
	})
	rec4 := httptest.NewRecorder()
	srv.ServeHTTP(rec4, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/responses", bytes.NewReader(respReq)))
	if rec4.Code != http.StatusOK {
		t.Fatalf("Responses SSE HTTP %d: %s", rec4.Code, rec4.Body.String())
	}
	respSSE := rec4.Body.String()
	if !strings.Contains(respSSE, "event: response.reasoning_summary_text.delta") || !strings.Contains(respSSE, `"type":"function_call"`) {
		t.Fatalf("Responses SSE missing reasoning/function_call: %s", respSSE)
	}
}

func TestStreamParserProseToolCallMentionStreamsImmediately(t *testing.T) {
	t.Run("content inline code mention does not stall until EOF", func(t *testing.T) {
		p := NewStreamParser(false)
		var out strings.Builder
		feed := func(s string) {
			for _, ev := range p.Feed(s) {
				if ev.Kind != StreamEventContent {
					t.Fatalf("unexpected non-content event: %+v", ev)
				}
				out.WriteString(ev.Text)
			}
		}
		feed("画像入力（vision）、ストリーミング、`")
		feed("<tool_call>")
		// Immediately after the closing backtick arrives, <tool_call> and the backtick must stream without waiting for Flush or </tool_call>.
		feed("` によるツール呼び出しに対応しています。")
		if !strings.Contains(out.String(), "`<tool_call>` によるツール呼び出しに対応しています。") {
			t.Fatalf("expected immediate streaming after prose <tool_call> mention, got before Flush: %q", out.String())
		}
		for _, ev := range p.Flush() {
			if ev.Kind != StreamEventContent {
				t.Fatalf("unexpected flush event: %+v", ev)
			}
			out.WriteString(ev.Text)
		}
		want := "画像入力（vision）、ストリーミング、`<tool_call>` によるツール呼び出しに対応しています。"
		if out.String() != want {
			t.Fatalf("got=%q want=%q", out.String(), want)
		}
		if p.HasToolCalls() {
			t.Fatalf("expected HasToolCalls=false")
		}
	})

	t.Run("thinking inline mention does not stall until </think>", func(t *testing.T) {
		p := NewStreamParser(true)
		var rBuf strings.Builder
		feed := func(s string) {
			for _, ev := range p.Feed(s) {
				if ev.Kind != StreamEventReasoning {
					t.Fatalf("unexpected non-reasoning event: %+v", ev)
				}
				rBuf.WriteString(ev.Text)
			}
		}
		feed("ツールコールのパース（thinking 内の ")
		feed("<tool_call>")
		feed("）も recent fix。")
		if !strings.Contains(rBuf.String(), "thinking 内の <tool_call>）も recent fix。") {
			t.Fatalf("expected immediate reasoning streaming after prose <tool_call>, got before </think>: %q", rBuf.String())
		}
	})

	t.Run("trailing bare <tool_call> at EOF is preserved on Flush", func(t *testing.T) {
		raw := "画像入力（vision）、ストリーミング、`<tool_call>"
		for _, cs := range []int{1, 2, 5, len(raw)} {
			_, content, calls, hasCalls := runStreamParserChunked(raw, false, cs)
			if hasCalls || len(calls) != 0 {
				t.Fatalf("chunk=%d: unexpected calls=%+v", cs, calls)
			}
			if content != raw {
				t.Fatalf("chunk=%d: content=%q want=%q", cs, content, raw)
			}
		}
	})

	t.Run("empty, partial-xml-prefix, and invalid-json mentions stay intact then real call parses", func(t *testing.T) {
		raw := "Use `<tool_call>` or <tool_call></tool_call> or <tool_call><foo> or <tool_call>{bad}</tool_call>.\n" +
			"<tool_call>\n<function=bash>\n<parameter=command>\necho ok\n</parameter>\n</function>\n</tool_call>"
		wantContent := "Use `<tool_call>` or <tool_call></tool_call> or <tool_call><foo> or <tool_call>{bad}</tool_call>."
		for _, cs := range []int{1, 2, 3, 7, len(raw)} {
			_, content, calls, hasCalls := runStreamParserChunked(raw, false, cs)
			if strings.TrimSpace(content) != wantContent {
				t.Fatalf("chunk=%d: content=%q want=%q", cs, strings.TrimSpace(content), wantContent)
			}
			if !hasCalls || len(calls) != 1 || calls[0].Name != "bash" || calls[0].Arguments["command"] != "echo ok" {
				t.Fatalf("chunk=%d: calls=%+v", cs, calls)
			}
		}
	})
}

func TestStreamParserNeverReentersThinkFromContent(t *testing.T) {
	// Reproduces session 01a28b99 L091: prose after </think> quotes "<think>" in Markdown code.
	raw := "回答の構成を決める。\n</think>\n\n" +
		"- 末尾は `<|im_start|>assistant\\n` で開き、`enableThinking` なら `<think>\n…\n` をそのまま開く\n\n" +
		"## 3. トークン化と入力チェック\n\n`encodePrompt` でトークン化します。"

	wantContent := "- 末尾は `<|im_start|>assistant\\n` で開き、`enableThinking` なら `<think>\n…\n` をそのまま開く\n\n" +
		"## 3. トークン化と入力チェック\n\n`encodePrompt` でトークン化します。"

	for _, cs := range []int{1, 2, 5, 13, len(raw)} {
		reasoning, content, calls, hasCalls := runStreamParserChunked(raw, true, cs)
		if hasCalls || len(calls) != 0 {
			t.Fatalf("chunk=%d: unexpected calls=%+v", cs, calls)
		}
		if strings.TrimSpace(reasoning) != "回答の構成を決める。" {
			t.Fatalf("chunk=%d: reasoning polluted by content <think>: %q", cs, reasoning)
		}
		if strings.TrimSpace(content) != wantContent {
			t.Fatalf("chunk=%d: content=%q want=%q", cs, content, wantContent)
		}
	}

	// Non-thinking mode must also treat literal <think> as plain content.
	nonThinkRaw := "Templates open `<think>` when enabled."
	reasoning, content, _, _ := runStreamParserChunked(nonThinkRaw, false, 3)
	if reasoning != "" || content != nonThinkRaw {
		t.Fatalf("non-thinking mode: reasoning=%q content=%q", reasoning, content)
	}
}

func TestParseToolCallBlockRejectsPlaceholderToolNames(t *testing.T) {
	// Reproduces session 01a28b99 L089: prose example "<tool_call><function=…></function></tool_call>"
	// must not fire ToolCall(name="…").
	invalidBlocks := []string{
		"Explanation: `<tool_call>\n<function=…>\n</function>\n</tool_call>` formats calls.",
		"Explanation: `<tool_call>\n<function=example name>\n</function>\n</tool_call>`.",
		"Explanation: `<tool_call>{\"name\":\"…\",\"arguments\":{}}</tool_call>`.",
		"Explanation: `<tool_call>\n<function=--->\n</function>\n</tool_call>`.",
	}
	for _, raw := range invalidBlocks {
		parsed := ParseAssistantOutput(raw, false)
		if len(parsed.ToolCalls) != 0 {
			t.Fatalf("raw=%q should not parse as tool call, got %+v", raw, parsed.ToolCalls)
		}
		if parsed.Content != raw {
			t.Fatalf("raw=%q should remain intact in content, got %q", raw, parsed.Content)
		}
	}

	// Valid identifier styles must still parse.
	for _, name := range []string{"bash", "mcp__playwright__browser_click", "ns.tool-v1:run/2"} {
		raw := "<tool_call>\n<function=" + name + ">\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>"
		parsed := ParseAssistantOutput(raw, false)
		if len(parsed.ToolCalls) != 1 || parsed.ToolCalls[0].Name != name {
			t.Fatalf("valid name %q failed to parse: %+v", name, parsed.ToolCalls)
		}
	}
}

func TestFeedTokenAndParseTokenOutputIsolatePlainBPETagsFromSpecialTokens(t *testing.T) {
	tok := loadTestTokenizer(t)

	// Build a realistic token stream where:
	// 1) Thinking explains "</think>" and "<tool_call><function=bash></function></tool_call>" using ordinary BPE tokens (parseSpecial=false)
	// 2) Real special token TokenThinkEnd (248069) closes thinking
	// 3) Content explains "<think>" and "<tool_call><function=example></function></tool_call>" using ordinary BPE tokens
	// 4) Real special tokens TokenToolCallStart (248058) ... TokenToolCallEnd (248059) invoke bash
	var ids []int32
	ids = append(ids, tok.Encode("テンプレートは `</think>` で閉じ、`<tool_call>\n<function=bash></function>\n</tool_call>` で呼ぶ。\n", false)...)
	ids = append(ids, tokenizer.TokenThinkEnd)
	ids = append(ids, tok.Encode("\n\n本文でも `<think>` や `<tool_call>\n<function=example></function>\n</tool_call>` を説明できる。\n\n", false)...)
	ids = append(ids, tokenizer.TokenToolCallStart)
	ids = append(ids, tok.Encode("\n<function=bash>\n<parameter=command>\necho real\n</parameter>\n</function>\n", false)...)
	ids = append(ids, tokenizer.TokenToolCallEnd)

	// 1. Direct ParseTokenOutput
	parsed := ParseTokenOutput(tok, ids, true)
	wantThink := "テンプレートは `</think>` で閉じ、`<tool_call>\n<function=bash></function>\n</tool_call>` で呼ぶ。"
	wantContent := "本文でも `<think>` や `<tool_call>\n<function=example></function>\n</tool_call>` を説明できる。"
	if parsed.Reasoning != wantThink {
		t.Fatalf("ParseTokenOutput reasoning=%q want=%q", parsed.Reasoning, wantThink)
	}
	if parsed.Content != wantContent {
		t.Fatalf("ParseTokenOutput content=%q want=%q", parsed.Content, wantContent)
	}
	if len(parsed.ToolCalls) != 1 || parsed.ToolCalls[0].Name != "bash" || parsed.ToolCalls[0].Arguments["command"] != "echo real" {
		t.Fatalf("ParseTokenOutput toolCalls=%+v", parsed.ToolCalls)
	}

	// 2. Speculative tool call inside unclosed thinking using real special tokens
	var unclosedIDs []int32
	unclosedIDs = append(unclosedIDs, tok.Encode("思考中に `</think>` と書いても閉じず、直にツールを呼ぶ。\n\n", false)...)
	unclosedIDs = append(unclosedIDs, tokenizer.TokenToolCallStart)
	unclosedIDs = append(unclosedIDs, tok.Encode("\n<function=bash>\n<parameter=command>\nwhoami\n</parameter>\n</function>\n", false)...)
	unclosedIDs = append(unclosedIDs, tokenizer.TokenToolCallEnd)
	parsedUnclosed := ParseTokenOutput(tok, unclosedIDs, true)
	if parsedUnclosed.Reasoning != "思考中に `</think>` と書いても閉じず、直にツールを呼ぶ。" {
		t.Fatalf("unclosed thinking reasoning=%q", parsedUnclosed.Reasoning)
	}
	if len(parsedUnclosed.ToolCalls) != 1 || parsedUnclosed.ToolCalls[0].Name != "bash" || parsedUnclosed.ToolCalls[0].Arguments["command"] != "whoami" {
		t.Fatalf("unclosed thinking toolCalls=%+v", parsedUnclosed.ToolCalls)
	}

	// 3. HTTP /v1/chat/completions (streaming + non-streaming) with real Tokenizer attached to stub engine
	stubEng := &engine.Engine{Tokenizer: tok}
	srv := newStubServer(Options{}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return stubEng, nil, func() {}, nil
		},
		maxCtx: func(_ *engine.Engine) int { return 4096 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			if req.OnToken != nil {
				var pending []byte
				for _, id := range ids {
					pending = append(pending, tok.DecodeTokenBytes(id)...)
					if id == tokenizer.TokenThinkEnd || id == tokenizer.TokenToolCallStart || id == tokenizer.TokenToolCallEnd {
						chunk := string(pending)
						pending = pending[:0]
						if !req.OnToken(id, chunk) {
							break
						}
						continue
					}
					if n := safeUTF8ValidLen(pending); n > 0 {
						chunk := string(pending[:n])
						copy(pending, pending[n:])
						pending = pending[:len(pending)-n]
						if !req.OnToken(id, chunk) {
							break
						}
					}
				}
				if len(pending) > 0 {
					req.OnToken(-1, string(pending))
				}
			}
			return &engine.GenerateResult{
				PromptTokens: len(req.PromptTokens),
				Tokens:       ids,
				FinishReason: "stop",
			}, nil
		},
	})

	// Non-streaming HTTP check
	reqBody, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"stream":          false,
		"enable_thinking": true,
		"messages":        []any{map[string]any{"role": "user", "content": "explain tags"}},
	})
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ReasoningContent string `json:"reasoning_content"`
				Content          string `json:"content"`
				ToolCalls        []struct {
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("unexpected finish_reason: %+v", resp)
	}
	if resp.Choices[0].Message.ReasoningContent != wantThink {
		t.Fatalf("HTTP non-stream reasoning=%q want=%q", resp.Choices[0].Message.ReasoningContent, wantThink)
	}
	if resp.Choices[0].Message.Content != wantContent {
		t.Fatalf("HTTP non-stream content=%q want=%q", resp.Choices[0].Message.Content, wantContent)
	}
	if len(resp.Choices[0].Message.ToolCalls) != 1 || resp.Choices[0].Message.ToolCalls[0].Function.Name != "bash" {
		t.Fatalf("HTTP non-stream tool_calls=%+v", resp.Choices[0].Message.ToolCalls)
	}

	// Streaming HTTP check
	streamBody, _ := json.Marshal(map[string]any{
		"model":           ModelID,
		"stream":          true,
		"enable_thinking": true,
		"messages":        []any{map[string]any{"role": "user", "content": "explain tags"}},
	})
	recStream := httptest.NewRecorder()
	srv.ServeHTTP(recStream, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(streamBody)))
	if recStream.Code != http.StatusOK {
		t.Fatalf("SSE HTTP %d: %s", recStream.Code, recStream.Body.String())
	}
	var sseReason, sseContent strings.Builder
	var sseToolNames []string
	var sseFinish string
	for _, line := range strings.Split(recStream.Body.String(), "\n") {
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				FinishReason *string `json:"finish_reason"`
				Delta        struct {
					ReasoningContent string `json:"reasoning_content"`
					Content          string `json:"content"`
					ToolCalls        []struct {
						Function struct {
							Name string `json:"name"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err != nil {
			t.Fatalf("decode SSE chunk %q: %v", line, err)
		}
		for _, ch := range chunk.Choices {
			sseReason.WriteString(ch.Delta.ReasoningContent)
			sseContent.WriteString(ch.Delta.Content)
			for _, tc := range ch.Delta.ToolCalls {
				sseToolNames = append(sseToolNames, tc.Function.Name)
			}
			if ch.FinishReason != nil {
				sseFinish = *ch.FinishReason
			}
		}
	}
	if strings.TrimSpace(sseReason.String()) != wantThink {
		t.Fatalf("HTTP SSE reasoning=%q want=%q", sseReason.String(), wantThink)
	}
	if strings.TrimSpace(sseContent.String()) != wantContent {
		t.Fatalf("HTTP SSE content=%q want=%q", sseContent.String(), wantContent)
	}
	if len(sseToolNames) != 1 || sseToolNames[0] != "bash" || sseFinish != "tool_calls" {
		t.Fatalf("HTTP SSE tools=%v finish=%q", sseToolNames, sseFinish)
	}
}

func TestServerRequestCompletionDiagnosticLog(t *testing.T) {
	var logBuf bytes.Buffer
	origOut := log.Writer()
	log.SetOutput(&logBuf)
	defer log.SetOutput(origOut)

	prevDiag := diag.Set(diag.None)
	defer diag.Set(prevDiag)

	srv := newStubServer(Options{}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 {
			return make([]int32, 128)
		},
		maxCtx: func(_ *engine.Engine) int { return 4096 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			if req.OnToken != nil {
				req.OnToken(10, "hello")
			}
			return &engine.GenerateResult{
				PromptTokens: 128,
				CachedPrefix: 64,
				Tokens:       []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
				Text:         "hello",
				PrefillMS:    12.5,
				DecodeMS:     34.2,
				FinishReason: "stop",
				StopToken:    tokenizer.TokenEOS,
				StopSource:   "spec_gpu+mtp",
			}, nil
		},
	})

	body, _ := json.Marshal(map[string]any{
		"model":    ModelID,
		"stream":   true,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	})
	// Default (diag.None): [req] log must be suppressed.
	recOff := httptest.NewRecorder()
	srv.ServeHTTP(recOff, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))
	if recOff.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", recOff.Code, recOff.Body.String())
	}
	if logBuf.Len() != 0 {
		t.Fatalf("expected no [req] log when diag=off, got %q", logBuf.String())
	}

	// Enabled (diag.Req): [req] log must be emitted.
	diag.Set(diag.Req)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
	}

	line := logBuf.String()
	for _, want := range []string{
		"[req] id=chatcmpl-2 ep=/v1/chat/completions stream=true",
		"prompt=128 cached=64 gen=10",
		"prefill_ms=12.5 prefill_tps=5120.0",
		"decode_ms=34.2 decode_tps=292.4",
		"finish=stop raw_finish=stop",
		`stop_tok=248046("<|im_end|>")`,
		"stop_src=spec_gpu+mtp",
		"tail_toks=[3 4 5 6 7 8 9 10]",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("diagnostic log missing %q:\n%s", want, line)
		}
	}

	if got := formatStopToken(nil, tokenizer.TokenBOS); got != `248044("<|endoftext|>")` {
		t.Fatalf("formatStopToken(TokenBOS)=%q", got)
	}
	if got := formatStopToken(nil, 0); got != "none" {
		t.Fatalf("formatStopToken(0)=%q", got)
	}
}
