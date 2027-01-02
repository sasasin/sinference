package server

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sinference-core/chat"
)

type piSessionEntry struct {
	Type     string          `json:"type"`
	ID       string          `json:"id"`
	ParentID string          `json:"parentId"`
	Message  json.RawMessage `json:"message"`
}

type piToolDef struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Parameters  any    `json:"parameters"`
}

type piMessage struct {
	Role       string            `json:"role"`
	Content    json.RawMessage   `json:"content"`
	Sections   map[string]string `json:"sections"`
	ToolsAdded []piToolDef       `json:"toolsAdded"`
	ToolCallID string            `json:"toolCallId"`
	ToolName   string            `json:"toolName"`
	StopReason string            `json:"stopReason"`
	Usage      struct {
		Input  int `json:"input"`
		Output int `json:"output"`
	} `json:"usage"`
}

type piContentPart struct {
	Type      string         `json:"type"`
	Text      string         `json:"text"`
	Thinking  string         `json:"thinking"`
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type piExportedTurn struct {
	Turn           int     `json:"turn"`
	RecordedInput  int     `json:"recorded_input"`
	RecordedOutput int     `json:"recorded_output"`
	StopReason     string  `json:"stop_reason"`
	PromptTokens   []int32 `json:"prompt_tokens"`
	ReqJSONBytes   int     `json:"req_json_bytes"`
	JSONDecodeMS   float64 `json:"json_decode_ms"`
	RenderMS       float64 `json:"render_ms"`
	TokenizeMS     float64 `json:"tokenize_ms"`
	CommonWithPrev int     `json:"common_with_prev"`
	DeltaFromPrev  int     `json:"delta_from_prev"`
}

type piExportedScenario struct {
	SessionPath string           `json:"session_path"`
	NumTurns    int              `json:"num_turns"`
	Turns       []piExportedTurn `json:"turns"`
}

// buildPiSystemPrompt joins Pi's system sections in canonical order.
func buildPiSystemPrompt(rawContent json.RawMessage, sections map[string]string) string {
	var s string
	if err := json.Unmarshal(rawContent, &s); err == nil && strings.TrimSpace(s) != "" {
		return s
	}
	order := []string{
		"preamble", "tools", "rules", "docs", "addendum",
		"project_context", "skills", "model", "cwd",
		"nihongo", "thinking-language", "codemode",
	}
	seen := make(map[string]bool, len(sections))
	var parts []string
	for _, k := range order {
		if v, ok := sections[k]; ok && strings.TrimSpace(v) != "" {
			parts = append(parts, v)
			seen[k] = true
		}
	}
	var extra []string
	for k := range sections {
		if !seen[k] {
			extra = append(extra, k)
		}
	}
	sort.Strings(extra)
	for _, k := range extra {
		if v := sections[k]; strings.TrimSpace(v) != "" {
			parts = append(parts, v)
		}
	}
	return strings.Join(parts, "\n\n")
}

func extractPiParts(raw json.RawMessage) []piContentPart {
	if len(raw) == 0 {
		return nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if s == "" {
			return nil
		}
		return []piContentPart{{Type: "text", Text: s}}
	}
	var parts []piContentPart
	if err := json.Unmarshal(raw, &parts); err == nil {
		return parts
	}
	return nil
}

// TestPiSessionFrontendBench replays every turn of a Pi agent session JSONL through the exact
// HTTP/JSON/ChatML/Tokenizer frontend path, measures per-stage host overhead, verifies prompt token counts,
// and optionally exports the tokenized multi-turn scenario for GPU engine profiling.
//
// Run:
//
//	SINFERENCE_PI_SESSION_JSONL=/path/to/session.jsonl \
//	SINFERENCE_PI_SCENARIO_OUT=/path/to/scenario.json \
//	go test -v -timeout 10m ./internal/server -run TestPiSessionFrontendBench
type benchOpenAIChatRequest struct {
	Messages []struct {
		Role             string `json:"role"`
		Content          any    `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
		ToolCallID       string `json:"tool_call_id"`
		ToolCalls        []struct {
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"messages"`
	Tools           []any  `json:"tools"`
	EnableThinking  *bool  `json:"enable_thinking"`
	ReasoningEffort string `json:"reasoning_effort"`
}

func benchExtractTextParts(raw any) ([]PromptSegment, error) {
	switch v := raw.(type) {
	case string:
		if v == "" {
			return nil, nil
		}
		return []PromptSegment{{Text: v, ParseSpecial: false}}, nil
	case []any:
		var pb chat.PromptSegmentBuilder
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				if t, ok := m["text"].(string); ok {
					pb.AddText(t)
				}
			}
		}
		return pb.Segs, nil
	default:
		return nil, nil
	}
}

func benchParseToolCalls(raw []struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}) []ToolCall {
	if len(raw) == 0 {
		return nil
	}
	out := make([]ToolCall, 0, len(raw))
	for i, tc := range raw {
		if tc.Function.Name == "" {
			continue
		}
		args := map[string]any{}
		if s := strings.TrimSpace(tc.Function.Arguments); s != "" {
			_ = json.Unmarshal([]byte(s), &args)
		}
		id := tc.ID
		if id == "" {
			id = fmt.Sprintf("call_%d", i+1)
		}
		out = append(out, ToolCall{ID: id, Name: tc.Function.Name, Arguments: args, ArgsJSON: tc.Function.Arguments})
	}
	return out
}

func TestPiSessionFrontendBench(t *testing.T) {
	sessPath := strings.TrimSpace(os.Getenv("SINFERENCE_PI_SESSION_JSONL"))
	if sessPath == "" {
		t.Skip("set SINFERENCE_PI_SESSION_JSONL to run Pi session frontend benchmark")
	}

	tok := loadTestTokenizer(t)

	f, err := os.Open(sessPath)
	if err != nil {
		t.Fatalf("open session: %v", err)
	}
	defer func() { _ = f.Close() }()

	var entries []piSessionEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var e piSessionEntry
		if err := json.Unmarshal(line, &e); err != nil {
			t.Fatalf("unmarshal session line: %v", err)
		}
		entries = append(entries, e)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan session: %v", err)
	}

	// Build cumulative OpenAI chat/completions payloads for every assistant turn.
	var openAITools []any
	var history []map[string]any

	type turnInput struct {
		turn           int
		reqBytes       []byte
		recordedInput  int
		recordedOutput int
		stopReason     string
	}
	var turns []turnInput

	for _, e := range entries {
		if e.Type != "message" || len(e.Message) == 0 {
			continue
		}
		var m piMessage
		if err := json.Unmarshal(e.Message, &m); err != nil {
			t.Fatalf("unmarshal message: %v", err)
		}
		switch m.Role {
		case "system":
			sysText := buildPiSystemPrompt(m.Content, m.Sections)
			if sysText != "" {
				history = append(history, map[string]any{
					"role":    "developer",
					"content": sysText,
				})
			}
			for _, td := range m.ToolsAdded {
				openAITools = append(openAITools, map[string]any{
					"type": "function",
					"function": map[string]any{
						"name":        td.Name,
						"description": td.Description,
						"parameters":  td.Parameters,
					},
				})
			}
		case "user":
			parts := extractPiParts(m.Content)
			var sb strings.Builder
			for _, p := range parts {
				if p.Type == "text" {
					sb.WriteString(p.Text)
				}
			}
			history = append(history, map[string]any{
				"role":    "user",
				"content": sb.String(),
			})
		case "toolResult":
			parts := extractPiParts(m.Content)
			var sb strings.Builder
			for _, p := range parts {
				if p.Type == "text" {
					sb.WriteString(p.Text)
				}
			}
			history = append(history, map[string]any{
				"role":         "tool",
				"tool_call_id": m.ToolCallID,
				"content":      sb.String(),
			})
		case "assistant":
			// Snapshot request BEFORE appending this assistant's reply!
			// Skip aborted turns with 0 input tokens.
			if m.Usage.Input > 0 {
				payload := map[string]any{
					"model":            ModelID,
					"messages":         history,
					"tools":            openAITools,
					"max_tokens":       16384,
					"stream":           true,
					"enable_thinking":  true,
					"reasoning_effort": "high",
					"stream_options":   map[string]any{"include_usage": true},
				}
				rb, err := json.Marshal(payload)
				if err != nil {
					t.Fatalf("marshal request: %v", err)
				}
				turns = append(turns, turnInput{
					turn:           len(turns) + 1,
					reqBytes:       rb,
					recordedInput:  m.Usage.Input,
					recordedOutput: m.Usage.Output,
					stopReason:     m.StopReason,
				})
			}

			// Now append assistant reply to history (unless aborted and empty).
			if m.StopReason == "aborted" {
				continue
			}
			parts := extractPiParts(m.Content)
			var thinkSB, textSB strings.Builder
			var tcs []map[string]any
			for _, p := range parts {
				switch p.Type {
				case "thinking":
					thinkSB.WriteString(p.Thinking)
				case "text":
					textSB.WriteString(p.Text)
				case "toolCall":
					ab, _ := json.Marshal(p.Arguments)
					tcs = append(tcs, map[string]any{
						"id":   p.ID,
						"type": "function",
						"function": map[string]any{
							"name":      p.Name,
							"arguments": string(ab),
						},
					})
				}
			}
			asstMsg := map[string]any{
				"role":    "assistant",
				"content": textSB.String(),
			}
			if thinkSB.Len() > 0 {
				asstMsg["reasoning_content"] = thinkSB.String()
			}
			if len(tcs) > 0 {
				asstMsg["tool_calls"] = tcs
			}
			history = append(history, asstMsg)
		}
	}

	t.Logf("Reconstructed %d LLM request turns from %s", len(turns), sessPath)

	var exported []piExportedTurn
	var prevIDs []int32
	var segCache PromptSegmentCache
	var totalJSONMS, totalRenderMS, totalTokMS, totalCacheTokMS float64
	var maxTokMS, maxCacheTokMS float64

	for _, ti := range turns {
		t0 := time.Now()
		var req benchOpenAIChatRequest
		if err := json.Unmarshal(ti.reqBytes, &req); err != nil {
			t.Fatalf("turn %d json.Unmarshal: %v", ti.turn, err)
		}
		msgs := make([]ChatMessage, 0, len(req.Messages))
		for _, m := range req.Messages {
			parts, err := benchExtractTextParts(m.Content)
			if err != nil {
				t.Fatalf("turn %d benchExtractTextParts: %v", ti.turn, err)
			}
			msgs = append(msgs, ChatMessage{
				Role:             m.Role,
				Content:          chat.JoinPromptSegments(parts),
				Parts:            parts,
				ReasoningContent: m.ReasoningContent,
				ToolCallID:       m.ToolCallID,
				ToolCalls:        benchParseToolCalls(m.ToolCalls),
			})
		}
		jsonMS := float64(time.Since(t0).Microseconds()) / 1000.0

		t1 := time.Now()
		enableThink := req.EnableThinking != nil && *req.EnableThinking
		segs := RenderChatMLSegmentsWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: req.ReasoningEffort})
		renderMS := float64(time.Since(t1).Microseconds()) / 1000.0

		t2 := time.Now()
		ids := EncodePromptSegments(tok, segs)
		tokMS := float64(time.Since(t2).Microseconds()) / 1000.0

		t3 := time.Now()
		cachedIDs := segCache.Encode(tok, segs)
		cacheTokMS := float64(time.Since(t3).Microseconds()) / 1000.0
		if len(cachedIDs) != len(ids) {
			t.Fatalf("turn %d PromptSegmentCache len mismatch: got %d want %d", ti.turn, len(cachedIDs), len(ids))
		}
		for i := range ids {
			if cachedIDs[i] != ids[i] {
				t.Fatalf("turn %d PromptSegmentCache mismatch at %d: got %d want %d", ti.turn, i, cachedIDs[i], ids[i])
			}
		}

		common := 0
		lim := min(len(ids), len(prevIDs))
		for common < lim && prevIDs[common] == ids[common] {
			common++
		}
		delta := len(ids) - common

		totalJSONMS += jsonMS
		totalRenderMS += renderMS
		totalTokMS += tokMS
		totalCacheTokMS += cacheTokMS
		if tokMS > maxTokMS {
			maxTokMS = tokMS
		}
		if cacheTokMS > maxCacheTokMS {
			maxCacheTokMS = cacheTokMS
		}

		if ti.turn <= 5 || ti.turn%15 == 0 || ti.turn == len(turns) {
			t.Logf("T%03d | req=%6.1fKB | rec_in=%6d got_in=%6d (diff=%+5d) | common=%6d delta=%5d | json=%5.1fms render=%4.1fms tok_cold=%5.1fms tok_cache=%4.2fms",
				ti.turn, float64(len(ti.reqBytes))/1024.0, ti.recordedInput, len(ids), len(ids)-ti.recordedInput,
				common, delta, jsonMS, renderMS, tokMS, cacheTokMS)
		}

		exported = append(exported, piExportedTurn{
			Turn:           ti.turn,
			RecordedInput:  ti.recordedInput,
			RecordedOutput: ti.recordedOutput,
			StopReason:     ti.stopReason,
			PromptTokens:   ids,
			ReqJSONBytes:   len(ti.reqBytes),
			JSONDecodeMS:   jsonMS,
			RenderMS:       renderMS,
			TokenizeMS:     tokMS,
			CommonWithPrev: common,
			DeltaFromPrev:  delta,
		})
		prevIDs = ids
	}

	t.Logf("=== Frontend Summary across %d turns ===", len(exported))
	t.Logf("Total JSON+MsgParse: %.1f ms (avg %.1f ms/turn)", totalJSONMS, totalJSONMS/float64(len(exported)))
	t.Logf("Total ChatML Render: %.1f ms (avg %.1f ms/turn)", totalRenderMS, totalRenderMS/float64(len(exported)))
	t.Logf("Total Tokenize (cold fast BPE): %.1f ms (avg %.1f ms/turn, max %.1f ms)", totalTokMS, totalTokMS/float64(len(exported)), maxTokMS)
	t.Logf("Total Tokenize (segment cache): %.1f ms (avg %.2f ms/turn, max %.2f ms)", totalCacheTokMS, totalCacheTokMS/float64(len(exported)), maxCacheTokMS)
	t.Logf("Total Host Frontend: %.1f ms (%.2f s)", totalJSONMS+totalRenderMS+totalTokMS, (totalJSONMS+totalRenderMS+totalTokMS)/1000.0)

	// Bucket summary by prompt length
	type bucket struct {
		label  string
		lo, hi int
	}
	for _, b := range []bucket{
		{"14K..60K", 1, 60000},
		{"60K..140K", 60001, 140000},
		{"140K..190K", 140001, 190000},
		{"190K..240K", 190001, 240000},
	} {
		var js, rs, ts []float64
		for _, et := range exported {
			if len(et.PromptTokens) >= b.lo && len(et.PromptTokens) <= b.hi {
				js = append(js, et.JSONDecodeMS)
				rs = append(rs, et.RenderMS)
				ts = append(ts, et.TokenizeMS)
			}
		}
		if len(ts) == 0 {
			continue
		}
		sort.Float64s(js)
		sort.Float64s(rs)
		sort.Float64s(ts)
		mid := len(ts) / 2
		t.Logf("  [%10s] n=%2d | med json=%5.1fms render=%4.1fms tokenize=%6.1fms (sum=%6.1fms, max_tok=%6.1fms)",
			b.label, len(ts), js[mid], rs[mid], ts[mid], js[mid]+rs[mid]+ts[mid], ts[len(ts)-1])
	}

	if outPath := strings.TrimSpace(os.Getenv("SINFERENCE_PI_SCENARIO_OUT")); outPath != "" {
		scOut := piExportedScenario{
			SessionPath: sessPath,
			NumTurns:    len(exported),
			Turns:       exported,
		}
		data, err := json.Marshal(scOut)
		if err != nil {
			t.Fatalf("marshal exported scenario: %v", err)
		}
		if err := os.WriteFile(outPath, data, 0o644); err != nil {
			t.Fatalf("write scenario %s: %v", outPath, err)
		}
		t.Logf("Wrote tokenized scenario (%d turns, %.2f MiB) -> %s", len(exported), float64(len(data))/(1024*1024), outPath)
	}
}
