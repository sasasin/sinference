package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sasasin/sinference/internal/engine"
)

const ModelID = "Qwen3.8-Flash-Next-UD-IQ2_XS"

// Server exposes OpenAI (/v1/chat/completions, /v1/responses, /v1/models), Anthropic (/v1/messages),
// and observability (/health, /metrics) endpoints over net/http.
type Server struct {
	eng      *engine.Engine
	reqSeq   atomic.Int64
	started  time.Time
	mux      *http.ServeMux
}

func New(eng *engine.Engine) *Server {
	s := &Server{
		eng:     eng,
		started: time.Now(),
		mux:     http.NewServeMux(),
	}
	s.mux.HandleFunc("GET /health", s.handleHealth)
	s.mux.HandleFunc("GET /metrics", s.handleMetrics)
	s.mux.HandleFunc("GET /v1/models", s.handleModels)
	s.mux.HandleFunc("POST /v1/chat/completions", s.handleChatCompletions)
	s.mux.HandleFunc("POST /v1/responses", s.handleResponses)
	s.mux.HandleFunc("POST /v1/messages", s.handleAnthropicMessages)
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "ok",
		"model":            ModelID,
		"uptime_sec":       time.Since(s.started).Seconds(),
		"vram_experts":     s.eng.Metrics.VRAMExpertCount,
		"ram_experts":      s.eng.Metrics.RAMExpertCount,
		"vram_expert_segs": s.eng.Metrics.VRAMExpertSegs,
		"ram_expert_segs":  s.eng.Metrics.RAMExpertSegs,
	})
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]any{
			{
				"id":       ModelID,
				"object":   "model",
				"created":  s.started.Unix(),
				"owned_by": "sinference",
			},
		},
	})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	m := &s.eng.Metrics
	hits := m.ExpertVRAMHits.Load()
	misses := m.ExpertRAMMisses.Load()
	hitRate := 0.0
	if hits+misses > 0 {
		hitRate = float64(hits) / float64(hits+misses)
	}
	if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
		writeJSON(w, http.StatusOK, map[string]any{
			"prompt_tokens_total":   m.TotalPromptTokens.Load(),
			"gen_tokens_total":      m.TotalGenTokens.Load(),
			"expert_vram_hits":      hits,
			"expert_ram_misses":     misses,
			"expert_vram_hit_rate":  hitRate,
			"vram_expert_count":     m.VRAMExpertCount,
			"ram_expert_count":      m.RAMExpertCount,
			"load_duration_sec":     m.LoadDurationSec,
			"last_prefill_tok_per_s": m.LastPrefillTokPerS,
			"last_decode_tok_per_s":  m.LastDecodeTokPerS,
		})
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintf(w, "# TYPE sinference_prompt_tokens_total counter\nsinference_prompt_tokens_total %d\n", m.TotalPromptTokens.Load())
	fmt.Fprintf(w, "# TYPE sinference_generation_tokens_total counter\nsinference_generation_tokens_total %d\n", m.TotalGenTokens.Load())
	fmt.Fprintf(w, "# TYPE sinference_expert_vram_hits_total counter\nsinference_expert_vram_hits_total %d\n", hits)
	fmt.Fprintf(w, "# TYPE sinference_expert_ram_misses_total counter\nsinference_expert_ram_misses_total %d\n", misses)
	fmt.Fprintf(w, "# TYPE sinference_expert_vram_hit_ratio gauge\nsinference_expert_vram_hit_ratio %.6f\n", hitRate)
	fmt.Fprintf(w, "# TYPE sinference_last_prefill_tok_per_sec gauge\nsinference_last_prefill_tok_per_sec %.2f\n", m.LastPrefillTokPerS)
	fmt.Fprintf(w, "# TYPE sinference_last_decode_tok_per_sec gauge\nsinference_last_decode_tok_per_sec %.2f\n", m.LastDecodeTokPerS)
}

func extractTextContent(raw any) string {
	switch v := raw.(type) {
	case string:
		return v
	case []any:
		var sb strings.Builder
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				if t, ok := m["text"].(string); ok {
					sb.WriteString(t)
				}
			}
		}
		return sb.String()
	default:
		return ""
	}
}

// --- OpenAI /v1/chat/completions ---

type openAIChatRequest struct {
	Model                       string `json:"model"`
	Messages                    []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
	Tools                       []any    `json:"tools"`
	MaxTokens                   int      `json:"max_tokens"`
	MaxCompletionTokens         int      `json:"max_completion_tokens"`
	Temperature                 *float64 `json:"temperature"`
	ThinkingTemperature         *float64 `json:"thinking_temperature"`
	TopP                        *float64 `json:"top_p"`
	TopK                        *int     `json:"top_k"`
	Seed                        *uint64  `json:"seed"`
	Stream                      bool     `json:"stream"`
	EnableThinking              *bool    `json:"enable_thinking"`
	ExperimentalSpeedProjection bool     `json:"experimental_speed_projection"`
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req openAIChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": err.Error()}})
		return
	}
	msgs := make([]ChatMessage, 0, len(req.Messages))
	for _, m := range req.Messages {
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: extractTextContent(m.Content)})
	}
	enableThink := false
	if req.EnableThinking != nil {
		enableThink = *req.EnableThinking
	}
	maxTok := req.MaxTokens
	if req.MaxCompletionTokens > 0 {
		maxTok = req.MaxCompletionTokens
	}
	if maxTok <= 0 {
		maxTok = 256
	}
	sp := engine.DefaultSamplingParams()
	if req.Temperature != nil {
		sp.Temperature = *req.Temperature
	}
	if req.ThinkingTemperature != nil {
		sp.ThinkingTemperature = *req.ThinkingTemperature
	}
	if req.TopP != nil {
		sp.TopP = *req.TopP
	}
	if req.TopK != nil {
		sp.TopK = *req.TopK
	}
	if req.Seed != nil {
		sp.Seed = *req.Seed
	}

	promptStr := RenderChatML(msgs, req.Tools, enableThink)
	promptIDs := s.eng.Tokenizer.Encode(promptStr, true)
	reqID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if !req.Stream {
		res, err := s.eng.Generate(engine.GenerateRequest{
			PromptTokens: promptIDs,
			MaxTokens:    maxTok,
			Sampling:     sp,
			ESPOn:        req.ExperimentalSpeedProjection,
		})
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]any{"message": err.Error()}})
			return
		}
		rawOut := s.eng.Tokenizer.Decode(res.Tokens, false)
		parsed := ParseAssistantOutput(rawOut, enableThink)
		finish := res.FinishReason
		msg := map[string]any{
			"role":    "assistant",
			"content": parsed.Content,
		}
		if parsed.Reasoning != "" {
			msg["reasoning_content"] = parsed.Reasoning
		}
		if len(parsed.ToolCalls) > 0 {
			finish = "tool_calls"
			tcs := make([]map[string]any, len(parsed.ToolCalls))
			for i, tc := range parsed.ToolCalls {
				tcs[i] = map[string]any{
					"id":   tc.ID,
					"type": "function",
					"function": map[string]any{
						"name":      tc.Name,
						"arguments": tc.ArgsJSON,
					},
				}
			}
			msg["tool_calls"] = tcs
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":      reqID,
			"object":  "chat.completion",
			"created": created,
			"model":   ModelID,
			"choices": []map[string]any{
				{
					"index":         0,
					"message":       msg,
					"finish_reason": finish,
				},
			},
			"usage": map[string]any{
				"prompt_tokens":     res.PromptTokens,
				"completion_tokens": len(res.Tokens),
				"total_tokens":      res.PromptTokens + len(res.Tokens),
			},
		})
		return
	}

	// Streaming SSE
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)

	sendChunk := func(delta map[string]any, finish *string) {
		payload := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   ModelID,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finish,
				},
			},
		}
		b, _ := json.Marshal(payload)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}

	sendChunk(map[string]any{"role": "assistant"}, nil)
	inThink := enableThink
	res, err := s.eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ExperimentalSpeedProjection,
		OnToken: func(tok int32, text string) bool {
			if text == "<think>" {
				inThink = true
				return true
			}
			if text == "</think>" {
				inThink = false
				return true
			}
			if inThink {
				sendChunk(map[string]any{"reasoning_content": text}, nil)
			} else {
				sendChunk(map[string]any{"content": text}, nil)
			}
			return true
		},
	})
	if err == nil {
		fin := res.FinishReason
		sendChunk(map[string]any{}, &fin)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

// --- OpenAI /v1/responses ---

type openAIResponsesRequest struct {
	Model           string   `json:"model"`
	Input           any      `json:"input"`
	Instructions    string   `json:"instructions"`
	MaxOutputTokens int      `json:"max_output_tokens"`
	Temperature     *float64 `json:"temperature"`
	Stream          bool     `json:"stream"`
	ESP             bool     `json:"experimental_speed_projection"`
}

func (s *Server) handleResponses(w http.ResponseWriter, r *http.Request) {
	var req openAIResponsesRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	var msgs []ChatMessage
	if req.Instructions != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: req.Instructions})
	}
	switch v := req.Input.(type) {
	case string:
		msgs = append(msgs, ChatMessage{Role: "user", Content: v})
	case []any:
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				role, _ := m["role"].(string)
				if role == "" {
					role = "user"
				}
				msgs = append(msgs, ChatMessage{Role: role, Content: extractTextContent(m["content"])})
			}
		}
	}
	maxTok := req.MaxOutputTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	sp := engine.DefaultSamplingParams()
	if req.Temperature != nil {
		sp.Temperature = *req.Temperature
	}
	promptIDs := s.eng.Tokenizer.Encode(RenderChatML(msgs, nil, false), true)
	respID := fmt.Sprintf("resp_%d", s.reqSeq.Add(1))

	res, err := s.eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ESP,
	})
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	parsed := ParseAssistantOutput(s.eng.Tokenizer.Decode(res.Tokens, false), false)
	writeJSON(w, http.StatusOK, map[string]any{
		"id":          respID,
		"object":      "response",
		"status":      "completed",
		"model":       ModelID,
		"output_text": parsed.Content,
		"output": []map[string]any{
			{
				"type":   "message",
				"role":   "assistant",
				"status": "completed",
				"content": []map[string]any{
					{"type": "output_text", "text": parsed.Content},
				},
			},
		},
		"usage": map[string]any{
			"input_tokens":  res.PromptTokens,
			"output_tokens": len(res.Tokens),
			"total_tokens":  res.PromptTokens + len(res.Tokens),
		},
	})
}

// --- Anthropic /v1/messages ---

type anthropicRequest struct {
	Model       string `json:"model"`
	System      any    `json:"system"`
	Messages    []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
	Tools       []any    `json:"tools"`
	MaxTokens   int      `json:"max_tokens"`
	Temperature *float64 `json:"temperature"`
	TopP        *float64 `json:"top_p"`
	TopK        *int     `json:"top_k"`
	Stream      bool     `json:"stream"`
	Thinking    *struct {
		Type string `json:"type"`
	} `json:"thinking"`
	ESP bool `json:"experimental_speed_projection"`
}

func (s *Server) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	var req anthropicRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "message": err.Error()}})
		return
	}
	var msgs []ChatMessage
	if sys := extractTextContent(req.System); sys != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: sys})
	}
	for _, m := range req.Messages {
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: extractTextContent(m.Content)})
	}
	enableThink := req.Thinking != nil && req.Thinking.Type == "enabled"
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	sp := engine.DefaultSamplingParams()
	if req.Temperature != nil {
		sp.Temperature = *req.Temperature
	}
	if req.TopP != nil {
		sp.TopP = *req.TopP
	}
	if req.TopK != nil {
		sp.TopK = *req.TopK
	}

	promptIDs := s.eng.Tokenizer.Encode(RenderChatML(msgs, req.Tools, enableThink), true)
	msgID := fmt.Sprintf("msg_%d", s.reqSeq.Add(1))

	if !req.Stream {
		res, err := s.eng.Generate(engine.GenerateRequest{
			PromptTokens: promptIDs,
			MaxTokens:    maxTok,
			Sampling:     sp,
			ESPOn:        req.ESP,
		})
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"type": "error", "error": map[string]any{"type": "api_error", "message": err.Error()}})
			return
		}
		parsed := ParseAssistantOutput(s.eng.Tokenizer.Decode(res.Tokens, false), enableThink)
		var content []map[string]any
		if parsed.Reasoning != "" {
			content = append(content, map[string]any{"type": "thinking", "thinking": parsed.Reasoning})
		}
		if parsed.Content != "" || len(parsed.ToolCalls) == 0 {
			content = append(content, map[string]any{"type": "text", "text": parsed.Content})
		}
		stopReason := "end_turn"
		if res.FinishReason == "length" {
			stopReason = "max_tokens"
		}
		if len(parsed.ToolCalls) > 0 {
			stopReason = "tool_use"
			for _, tc := range parsed.ToolCalls {
				content = append(content, map[string]any{
					"type":  "tool_use",
					"id":    tc.ID,
					"name":  tc.Name,
					"input": tc.Arguments,
				})
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":          msgID,
			"type":        "message",
			"role":        "assistant",
			"model":       ModelID,
			"content":     content,
			"stop_reason": stopReason,
			"usage": map[string]any{
				"input_tokens":  res.PromptTokens,
				"output_tokens": len(res.Tokens),
			},
		})
		return
	}

	// Anthropic SSE stream
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	flusher, _ := w.(http.Flusher)
	sendEvt := func(evt string, data any) {
		b, _ := json.Marshal(data)
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", evt, b)
		if flusher != nil {
			flusher.Flush()
		}
	}
	sendEvt("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": msgID, "type": "message", "role": "assistant", "model": ModelID,
			"content": []any{}, "usage": map[string]any{"input_tokens": len(promptIDs), "output_tokens": 0},
		},
	})
	sendEvt("content_block_start", map[string]any{
		"type": "content_block_start", "index": 0,
		"content_block": map[string]any{"type": "text", "text": ""},
	})
	res, err := s.eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ESP,
		OnToken: func(_ int32, text string) bool {
			sendEvt("content_block_delta", map[string]any{
				"type": "content_block_delta", "index": 0,
				"delta": map[string]any{"type": "text_delta", "text": text},
			})
			return true
		},
	})
	sendEvt("content_block_stop", map[string]any{"type": "content_block_stop", "index": 0})
	outToks := 0
	if err == nil && res != nil {
		outToks = len(res.Tokens)
	}
	sendEvt("message_delta", map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
		"usage": map[string]any{"output_tokens": outToks},
	})
	sendEvt("message_stop", map[string]any{"type": "message_stop"})
}
