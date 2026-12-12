package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/vision"
)

const ModelID = "Qwen3.8-Flash-Next-UD-IQ2_XS"

// Server exposes OpenAI (/v1/chat/completions, /v1/responses, /v1/models), Anthropic (/v1/messages),
// lifecycle (/v1/load, /v1/unload, /load, /unload), and observability (/health, /metrics) endpoints.
type Server struct {
	eng     *engine.Engine
	vis     *vision.Encoder
	mgr     *lifecycle.Manager
	reqSeq  atomic.Int64
	started time.Time
	mux     *http.ServeMux
}

// SetVision attaches a standalone Vision encoder when Server is constructed via New(eng).
func (s *Server) SetVision(vis *vision.Encoder) {
	s.vis = vis
}

func New(eng *engine.Engine) *Server {
	s := &Server{
		eng:     eng,
		started: time.Now(),
		mux:     http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

func NewWithManager(mgr *lifecycle.Manager) *Server {
	s := &Server{
		mgr:     mgr,
		started: time.Now(),
		mux:     http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

func (s *Server) registerRoutes() {
	s.mux.HandleFunc("GET /health", s.handleHealth)
	s.mux.HandleFunc("GET /metrics", s.handleMetrics)
	s.mux.HandleFunc("GET /v1/models", s.handleModels)
	s.mux.HandleFunc("POST /v1/load", s.handleLoad)
	s.mux.HandleFunc("POST /load", s.handleLoad)
	s.mux.HandleFunc("POST /v1/unload", s.handleUnload)
	s.mux.HandleFunc("POST /unload", s.handleUnload)
	s.mux.HandleFunc("POST /v1/vision/load", s.handleVisionLoad)
	s.mux.HandleFunc("POST /v1/vision/unload", s.handleVisionUnload)
	s.mux.HandleFunc("GET /v1/elastic", s.handleElastic)
	s.mux.HandleFunc("POST /v1/vram", s.handleVRAMReserve)
	s.mux.HandleFunc("POST /v1/chat/completions", s.handleChatCompletions)
	s.mux.HandleFunc("POST /v1/responses", s.handleResponses)
	s.mux.HandleFunc("POST /v1/messages", s.handleAnthropicMessages)
}

func (s *Server) acquireEngine() (*engine.Engine, *vision.Encoder, func(), error) {
	if s.mgr != nil {
		eng, vis, err := s.mgr.Acquire()
		if err != nil {
			return nil, nil, nil, err
		}
		return eng, vis, s.mgr.Release, nil
	}
	return s.eng, s.vis, func() {}, nil
}

func (s *Server) snapshotEngine() *engine.Engine {
	if s.mgr != nil {
		return s.mgr.EngineSnapshot()
	}
	return s.eng
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) handleLoad(w http.ResponseWriter, _ *http.Request) {
	if s.mgr == nil {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ready", "loaded": true})
		return
	}
	if err := s.mgr.Load(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, s.mgr.Status())
}

func (s *Server) handleUnload(w http.ResponseWriter, _ *http.Request) {
	if s.mgr == nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "lifecycle manager not configured"})
		return
	}
	if err := s.mgr.Unload(); err != nil {
		writeJSON(w, http.StatusConflict, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, s.mgr.Status())
}

func (s *Server) handleVisionLoad(w http.ResponseWriter, _ *http.Request) {
	if s.mgr == nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "lifecycle manager not configured"})
		return
	}
	if err := s.mgr.LoadVision(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, s.mgr.Status())
}

func (s *Server) handleVisionUnload(w http.ResponseWriter, _ *http.Request) {
	if s.mgr == nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "lifecycle manager not configured"})
		return
	}
	if err := s.mgr.UnloadVision(); err != nil {
		writeJSON(w, http.StatusConflict, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, s.mgr.Status())
}

func (s *Server) handleElastic(w http.ResponseWriter, _ *http.Request) {
	if s.mgr != nil {
		writeJSON(w, http.StatusOK, s.mgr.ElasticStatus())
		return
	}
	if s.eng != nil {
		es := s.eng.ElasticSnapshot()
		writeJSON(w, http.StatusOK, elastic.Status{
			Enabled:             false,
			Loaded:              true,
			VRAMTotalMiB:        es.VRAMTotalBytes >> 20,
			VRAMFreeMiB:         es.VRAMFreeBytes >> 20,
			VRAMMappedBytes:     es.VRAMMappedBytes,
			VRAMFloorSegBytes:   es.VRAMFloorSegBytes,
			VRAMMaxSegBytes:     es.VRAMMaxSegBytes,
			VRAMSegs:            es.VRAMSegs,
			VRAMMaxSegs:         es.VRAMMaxSegs,
			OwnRegionBytes:      es.OwnRegionBytes,
			OwnRegionShed:       es.OwnRegionShed,
			AtVRAMFloor:         es.AtVRAMFloor,
			RAMAvailMiB:         es.RAMAvailBytes >> 20,
			RAMMappedBytes:      es.RAMMappedBytes,
			RAMLoadedSegs:       es.RAMLoadedSegs,
			RAMTotalSegs:        es.RAMTotalSegs,
			SpillBytes:          es.SpillBytes,
			SpillSegs:           es.SpillSegs,
			SpillExperts:        es.SpillExperts,
			AtRAMFloor:          es.AtRAMFloor,
			VRAMExperts:         es.VRAMExperts,
			RAMExperts:          es.RAMExperts,
			SSDExperts:          es.SSDExperts,
			SpillCompactions:    es.SpillCompactions,
			SpillReclaimedBytes: es.SpillReclaimedBytes,
		})
		return
	}
	vTot, _, vFree, _ := engine.ReadSysfsVRAM()
	writeJSON(w, http.StatusOK, elastic.Status{
		Enabled:      false,
		Loaded:       false,
		VRAMTotalMiB: vTot >> 20,
		VRAMFreeMiB:  vFree >> 20,
		RAMAvailMiB:  engine.ReadMemAvailableBytes() >> 20,
	})
}

type vramReserveRequest struct {
	ReserveMiB *int64 `json:"reserve_mib"`
}

func (s *Server) handleVRAMReserve(w http.ResponseWriter, r *http.Request) {
	if s.mgr == nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "lifecycle manager not configured"})
		return
	}
	var req vramReserveRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf("invalid JSON: %v", err)})
		return
	}
	if req.ReserveMiB == nil || *req.ReserveMiB < 0 {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "reserve_mib must be a non-negative integer"})
		return
	}
	st := s.mgr.SetManualVRAMReserve(uint64(*req.ReserveMiB))
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	if s.mgr != nil {
		st := s.mgr.Status()
		writeJSON(w, http.StatusOK, map[string]any{
			"status":               "ok",
			"model":                ModelID,
			"uptime_sec":           time.Since(s.started).Seconds(),
			"state":                st.State,
			"loaded":               st.Loaded,
			"vision_loaded":        st.VisionLoaded,
			"phase2_ram_ready":     st.Phase2RAMReady,
			"vram_experts":         st.VRAMExperts,
			"ram_experts":          st.RAMExperts,
			"vram_expert_segs":     st.VRAMExpertSegs,
			"ram_expert_segs":      st.RAMExpertSegs,
			"last_load_sec":        st.LastLoadSec,
			"vision_load_sec":      st.VisionLoadSec,
			"vision_gate_wait_sec": st.VisionGateWaitSec,
			"unload_count":         st.UnloadCount,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "ok",
		"model":            ModelID,
		"uptime_sec":       time.Since(s.started).Seconds(),
		"state":            "ready",
		"loaded":           true,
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
	eng := s.snapshotEngine()
	if eng == nil {
		if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
			writeJSON(w, http.StatusOK, map[string]any{"loaded": false})
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		fmt.Fprintln(w, "sinference_loaded 0")
		return
	}
	m := &eng.Metrics
	hits := m.ExpertVRAMHits.Load()
	misses := m.ExpertRAMMisses.Load()
	hitRate := 0.0
	if hits+misses > 0 {
		hitRate = float64(hits) / float64(hits+misses)
	}
	specWins := m.SpecWindows.Load()
	specDraft := m.SpecDraftTokens.Load()
	specAcc := m.SpecAcceptedTokens.Load()
	specAccRate := 0.0
	if specDraft > 0 {
		specAccRate = float64(specAcc) / float64(specDraft)
	}
	suffixHits := m.SuffixHits.Load()
	adaptSwaps := m.AdaptSwaps.Load()
	if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
		writeJSON(w, http.StatusOK, map[string]any{
			"loaded":                 true,
			"phase2_ram_ready":       m.Phase2RAMReady.Load(),
			"prompt_tokens_total":    m.TotalPromptTokens.Load(),
			"gen_tokens_total":       m.TotalGenTokens.Load(),
			"expert_vram_hits":       hits,
			"expert_ram_misses":      misses,
			"expert_vram_hit_rate":   hitRate,
			"vram_expert_count":      m.VRAMExpertCount,
			"ram_expert_count":       m.RAMExpertCount,
			"load_duration_sec":      m.LoadDurationSec,
			"last_prefill_tok_per_s": m.LastPrefillTokPerS,
			"last_decode_tok_per_s":  m.LastDecodeTokPerS,
			"spec_windows":           specWins,
			"spec_draft_tokens":      specDraft,
			"spec_accepted_tokens":   specAcc,
			"spec_acceptance_rate":   specAccRate,
			"suffix_hits":            suffixHits,
			"adapt_swaps":            adaptSwaps,
		})
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintln(w, "sinference_loaded 1")
	fmt.Fprintf(w, "# TYPE sinference_prompt_tokens_total counter\nsinference_prompt_tokens_total %d\n", m.TotalPromptTokens.Load())
	fmt.Fprintf(w, "# TYPE sinference_generation_tokens_total counter\nsinference_generation_tokens_total %d\n", m.TotalGenTokens.Load())
	fmt.Fprintf(w, "# TYPE sinference_expert_vram_hits_total counter\nsinference_expert_vram_hits_total %d\n", hits)
	fmt.Fprintf(w, "# TYPE sinference_expert_ram_misses_total counter\nsinference_expert_ram_misses_total %d\n", misses)
	fmt.Fprintf(w, "# TYPE sinference_expert_vram_hit_ratio gauge\nsinference_expert_vram_hit_ratio %.6f\n", hitRate)
	fmt.Fprintf(w, "# TYPE sinference_last_prefill_tok_per_sec gauge\nsinference_last_prefill_tok_per_sec %.2f\n", m.LastPrefillTokPerS)
	fmt.Fprintf(w, "# TYPE sinference_last_decode_tok_per_sec gauge\nsinference_last_decode_tok_per_sec %.2f\n", m.LastDecodeTokPerS)
	fmt.Fprintf(w, "# TYPE sinference_spec_windows_total counter\nsinference_spec_windows_total %d\n", specWins)
	fmt.Fprintf(w, "# TYPE sinference_spec_draft_tokens_total counter\nsinference_spec_draft_tokens_total %d\n", specDraft)
	fmt.Fprintf(w, "# TYPE sinference_spec_accepted_tokens_total counter\nsinference_spec_accepted_tokens_total %d\n", specAcc)
	fmt.Fprintf(w, "# TYPE sinference_spec_acceptance_ratio gauge\nsinference_spec_acceptance_ratio %.6f\n", specAccRate)
	fmt.Fprintf(w, "# TYPE sinference_suffix_hits_total counter\nsinference_suffix_hits_total %d\n", suffixHits)
	fmt.Fprintf(w, "# TYPE sinference_adapt_swaps_total counter\nsinference_adapt_swaps_total %d\n", adaptSwaps)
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

type openAIChatRequest struct {
	Model    string `json:"model"`
	Messages []struct {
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
	eng, vis, release, err := s.acquireEngine()
	if err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": map[string]any{"message": err.Error()}})
		return
	}
	defer release()

	msgs := make([]ChatMessage, 0, len(req.Messages))
	var allImgs []encodedImage
	for _, m := range req.Messages {
		txt, imgs, err := extractMultimodalContent(m.Content, vis)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": err.Error()}})
			return
		}
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: txt})
		allImgs = append(allImgs, imgs...)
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

	promptIDs := eng.Tokenizer.Encode(RenderChatML(msgs, req.Tools, enableThink), true)
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": err.Error()}})
		return
	}
	reqID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if !req.Stream {
		res, err := eng.Generate(engine.GenerateRequest{
			PromptTokens: promptIDs,
			ImageSpans:   imgSpans,
			MaxTokens:    maxTok,
			Sampling:     sp,
			ESPOn:        req.ExperimentalSpeedProjection,
		})
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]any{"message": err.Error()}})
			return
		}
		parsed := ParseAssistantOutput(eng.Tokenizer.Decode(res.Tokens, false), enableThink)
		finish := res.FinishReason
		msg := map[string]any{"role": "assistant", "content": parsed.Content}
		if parsed.Reasoning != "" {
			msg["reasoning_content"] = parsed.Reasoning
		}
		if len(parsed.ToolCalls) > 0 {
			finish = "tool_calls"
			tcs := make([]map[string]any, len(parsed.ToolCalls))
			for i, tc := range parsed.ToolCalls {
				tcs[i] = map[string]any{
					"id": tc.ID, "type": "function",
					"function": map[string]any{"name": tc.Name, "arguments": tc.ArgsJSON},
				}
			}
			msg["tool_calls"] = tcs
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id": reqID, "object": "chat.completion", "created": created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": finish}},
			"usage":   map[string]any{"prompt_tokens": res.PromptTokens, "completion_tokens": len(res.Tokens), "total_tokens": res.PromptTokens + len(res.Tokens)},
		})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)
	sendChunk := func(delta map[string]any, finish *string) {
		payload := map[string]any{
			"id": reqID, "object": "chat.completion.chunk", "created": created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		}
		b, _ := json.Marshal(payload)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}
	sendChunk(map[string]any{"role": "assistant"}, nil)
	inThink := enableThink
	res, err := eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs,
		ImageSpans:   imgSpans,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ExperimentalSpeedProjection,
		OnToken: func(_ int32, text string) bool {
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
	eng, vis, release, err := s.acquireEngine()
	if err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": err.Error()})
		return
	}
	defer release()

	var msgs []ChatMessage
	var allImgs []encodedImage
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
				txt, imgs, err := extractMultimodalContent(m["content"], vis)
				if err != nil {
					writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
					return
				}
				msgs = append(msgs, ChatMessage{Role: role, Content: txt})
				allImgs = append(allImgs, imgs...)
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
	promptIDs := eng.Tokenizer.Encode(RenderChatML(msgs, nil, false), true)
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	respID := fmt.Sprintf("resp_%d", s.reqSeq.Add(1))

	res, err := eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs, ImageSpans: imgSpans, MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP,
	})
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	parsed := ParseAssistantOutput(eng.Tokenizer.Decode(res.Tokens, false), false)
	writeJSON(w, http.StatusOK, map[string]any{
		"id": respID, "object": "response", "status": "completed", "model": ModelID,
		"output_text": parsed.Content,
		"output": []map[string]any{{
			"type": "message", "role": "assistant", "status": "completed",
			"content": []map[string]any{{"type": "output_text", "text": parsed.Content}},
		}},
		"usage": map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens), "total_tokens": res.PromptTokens + len(res.Tokens)},
	})
}

type anthropicRequest struct {
	Model    string `json:"model"`
	System   any    `json:"system"`
	Messages []struct {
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
	eng, vis, release, err := s.acquireEngine()
	if err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"type": "error", "error": map[string]any{"type": "overloaded_error", "message": err.Error()}})
		return
	}
	defer release()

	var msgs []ChatMessage
	var allImgs []encodedImage
	if sys := extractTextContent(req.System); sys != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: sys})
	}
	for _, m := range req.Messages {
		txt, imgs, err := extractMultimodalContent(m.Content, vis)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "message": err.Error()}})
			return
		}
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: txt})
		allImgs = append(allImgs, imgs...)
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
	promptIDs := eng.Tokenizer.Encode(RenderChatML(msgs, req.Tools, enableThink), true)
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "message": err.Error()}})
		return
	}
	msgID := fmt.Sprintf("msg_%d", s.reqSeq.Add(1))

	if !req.Stream {
		res, err := eng.Generate(engine.GenerateRequest{
			PromptTokens: promptIDs, ImageSpans: imgSpans, MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP,
		})
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"type": "error", "error": map[string]any{"type": "api_error", "message": err.Error()}})
			return
		}
		parsed := ParseAssistantOutput(eng.Tokenizer.Decode(res.Tokens, false), enableThink)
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
				content = append(content, map[string]any{"type": "tool_use", "id": tc.ID, "name": tc.Name, "input": tc.Arguments})
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id": msgID, "type": "message", "role": "assistant", "model": ModelID,
			"content": content, "stop_reason": stopReason,
			"usage": map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens)},
		})
		return
	}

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
	res, err := eng.Generate(engine.GenerateRequest{
		PromptTokens: promptIDs, ImageSpans: imgSpans, MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP,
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
		"type": "message_delta", "delta": map[string]any{"stop_reason": "end_turn"},
		"usage": map[string]any{"output_tokens": outToks},
	})
	sendEvt("message_stop", map[string]any{"type": "message_stop"})
}
