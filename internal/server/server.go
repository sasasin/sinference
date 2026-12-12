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
	es := eng.ElasticSnapshot()
	activeReqs := m.ActiveRequests.Load()
	ttftSec := m.LastPrefillMS / 1000.0
	tpotSec := 0.0
	if m.LastDecodeTokPerS > 0 {
		tpotSec = 1.0 / m.LastDecodeTokPerS
	}
	if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
		writeJSON(w, http.StatusOK, map[string]any{
			"loaded":                 true,
			"phase2_ram_ready":       m.Phase2RAMReady.Load(),
			"active_requests":        activeReqs,
			"total_requests":         m.TotalRequests.Load(),
			"prompt_tokens_total":    m.TotalPromptTokens.Load(),
			"gen_tokens_total":       m.TotalGenTokens.Load(),
			"expert_vram_hits":       hits,
			"expert_ram_misses":      misses,
			"expert_vram_hit_rate":   hitRate,
			"vram_expert_count":      es.VRAMExperts,
			"ram_expert_count":       es.RAMExperts,
			"spill_expert_count":     es.SpillExperts,
			"ssd_expert_count":       es.SSDExperts,
			"load_duration_sec":      m.LoadDurationSec,
			"last_prefill_ms":        m.LastPrefillMS,
			"last_decode_ms":         m.LastDecodeMS,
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
	fmt.Fprintf(w, "# TYPE sinference_tier_experts gauge\nsinference_tier_experts{tier=\"vram\"} %d\nsinference_tier_experts{tier=\"ram\"} %d\nsinference_tier_experts{tier=\"spill\"} %d\nsinference_tier_experts{tier=\"ssd\"} %d\n",
		es.VRAMExperts, es.RAMExperts, es.SpillExperts, es.SSDExperts)
	fmt.Fprintf(w, "# TYPE sinference_last_prefill_ms gauge\nsinference_last_prefill_ms %.2f\n", m.LastPrefillMS)
	fmt.Fprintf(w, "# TYPE sinference_last_decode_ms gauge\nsinference_last_decode_ms %.2f\n", m.LastDecodeMS)
	fmt.Fprintf(w, "# TYPE sinference_last_prefill_tok_per_sec gauge\nsinference_last_prefill_tok_per_sec %.2f\n", m.LastPrefillTokPerS)
	fmt.Fprintf(w, "# TYPE sinference_last_decode_tok_per_sec gauge\nsinference_last_decode_tok_per_sec %.2f\n", m.LastDecodeTokPerS)
	fmt.Fprintf(w, "# TYPE sinference_spec_windows_total counter\nsinference_spec_windows_total %d\n", specWins)
	fmt.Fprintf(w, "# TYPE sinference_spec_draft_tokens_total counter\nsinference_spec_draft_tokens_total %d\n", specDraft)
	fmt.Fprintf(w, "# TYPE sinference_spec_accepted_tokens_total counter\nsinference_spec_accepted_tokens_total %d\n", specAcc)
	fmt.Fprintf(w, "# TYPE sinference_spec_acceptance_ratio gauge\nsinference_spec_acceptance_ratio %.6f\n", specAccRate)
	fmt.Fprintf(w, "# TYPE sinference_suffix_hits_total counter\nsinference_suffix_hits_total %d\n", suffixHits)
	fmt.Fprintf(w, "# TYPE sinference_adapt_swaps_total counter\nsinference_adapt_swaps_total %d\n", adaptSwaps)
	// vLLM-compatible Prometheus metrics (Spec §8 / observability parity)
	fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{model_name=%q} %d\n", ModelID, activeReqs)
	fmt.Fprintf(w, "# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total{model_name=%q} %d\n", ModelID, m.TotalPromptTokens.Load())
	fmt.Fprintf(w, "# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{model_name=%q} %d\n", ModelID, m.TotalGenTokens.Load())
	fmt.Fprintf(w, "# TYPE vllm:time_to_first_token_seconds gauge\nvllm:time_to_first_token_seconds{model_name=%q} %.6f\n", ModelID, ttftSec)
	fmt.Fprintf(w, "# TYPE vllm:time_per_output_token_seconds gauge\nvllm:time_per_output_token_seconds{model_name=%q} %.6f\n", ModelID, tpotSec)
	fmt.Fprintf(w, "# TYPE vllm:gpu_cache_usage_perc gauge\nvllm:gpu_cache_usage_perc{model_name=%q} %.6f\n", ModelID, hitRate)
}

func parseStopField(raw any) []string {
	switch v := raw.(type) {
	case string:
		if v != "" {
			return []string{v}
		}
	case []any:
		var out []string
		for _, item := range v {
			if s, ok := item.(string); ok && s != "" {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

func parseOpenAIToolCalls(raw []struct {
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

func resultRawText(eng *engine.Engine, res *engine.GenerateResult) string {
	if res.Text != "" || res.StoppedString != "" {
		return res.Text
	}
	return eng.Tokenizer.Decode(res.Tokens, false)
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
	Tools               []any    `json:"tools"`
	MaxTokens           int      `json:"max_tokens"`
	MaxCompletionTokens int      `json:"max_completion_tokens"`
	Temperature         *float64 `json:"temperature"`
	ThinkingTemperature *float64 `json:"thinking_temperature"`
	TopP                *float64 `json:"top_p"`
	TopK                *int     `json:"top_k"`
	Seed                *uint64  `json:"seed"`
	Stop                any      `json:"stop"`
	PresencePenalty     *float64 `json:"presence_penalty"`
	FrequencyPenalty    *float64 `json:"frequency_penalty"`
	RepetitionPenalty   *float64 `json:"repetition_penalty"`
	Stream              bool     `json:"stream"`
	StreamOptions       *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	EnableThinking              *bool  `json:"enable_thinking"`
	ReasoningEffort             string `json:"reasoning_effort"`
	ExperimentalSpeedProjection bool   `json:"experimental_speed_projection"`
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
		msgs = append(msgs, ChatMessage{
			Role:             m.Role,
			Content:          txt,
			ReasoningContent: m.ReasoningContent,
			ToolCallID:       m.ToolCallID,
			ToolCalls:        parseOpenAIToolCalls(m.ToolCalls),
		})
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
	if req.PresencePenalty != nil {
		sp.PresencePenalty = *req.PresencePenalty
	}
	if req.FrequencyPenalty != nil {
		sp.FrequencyPenalty = *req.FrequencyPenalty
	}
	if req.RepetitionPenalty != nil {
		sp.RepetitionPenalty = *req.RepetitionPenalty
	}
	stopStrs := parseStopField(req.Stop)

	rendered := RenderChatMLWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: req.ReasoningEffort})
	promptIDs := eng.Tokenizer.Encode(rendered, true)
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": map[string]any{"message": err.Error()}})
		return
	}
	reqID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if !req.Stream {
		res, err := eng.Generate(engine.GenerateRequest{
			Ctx:          r.Context(),
			PromptTokens: promptIDs,
			ImageSpans:   imgSpans,
			MaxTokens:    maxTok,
			Sampling:     sp,
			ESPOn:        req.ExperimentalSpeedProjection,
			StopStrings:  stopStrs,
		})
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]any{"message": err.Error()}})
			return
		}
		parsed := ParseAssistantOutput(resultRawText(eng, res), enableThink)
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
	sendRaw := func(payload map[string]any) {
		b, _ := json.Marshal(payload)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}
	sendChunk := func(delta map[string]any, finish *string) {
		sendRaw(map[string]any{
			"id": reqID, "object": "chat.completion.chunk", "created": created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		})
	}
	sendChunk(map[string]any{"role": "assistant"}, nil)

	spParser := NewStreamParser(enableThink)
	tcIndex := 0
	emitEvents := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				sendChunk(map[string]any{"reasoning_content": ev.Text}, nil)
			case StreamEventContent:
				sendChunk(map[string]any{"content": ev.Text}, nil)
			case StreamEventToolCall:
				sendChunk(map[string]any{
					"tool_calls": []map[string]any{{
						"index": tcIndex,
						"id":    ev.ToolCall.ID,
						"type":  "function",
						"function": map[string]any{
							"name":      ev.ToolCall.Name,
							"arguments": ev.ToolCall.ArgsJSON,
						},
					}},
				}, nil)
				tcIndex++
			}
		}
	}

	res, err := eng.Generate(engine.GenerateRequest{
		Ctx:          r.Context(),
		PromptTokens: promptIDs,
		ImageSpans:   imgSpans,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ExperimentalSpeedProjection,
		StopStrings:  stopStrs,
		OnToken: func(_ int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			emitEvents(spParser.Feed(text))
			return true
		},
	})
	if err == nil {
		emitEvents(spParser.Flush())
		fin := res.FinishReason
		if spParser.HasToolCalls() {
			fin = "tool_calls"
		}
		sendChunk(map[string]any{}, &fin)
		if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
			sendRaw(map[string]any{
				"id": reqID, "object": "chat.completion.chunk", "created": created, "model": ModelID,
				"choices": []any{},
				"usage": map[string]any{
					"prompt_tokens":     res.PromptTokens,
					"completion_tokens": len(res.Tokens),
					"total_tokens":      res.PromptTokens + len(res.Tokens),
				},
			})
		}
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

type openAIResponsesRequest struct {
	Model               string   `json:"model"`
	Input               any      `json:"input"`
	Instructions        string   `json:"instructions"`
	Tools               []any    `json:"tools"`
	MaxOutputTokens     int      `json:"max_output_tokens"`
	Temperature         *float64 `json:"temperature"`
	ThinkingTemperature *float64 `json:"thinking_temperature"`
	TopP                *float64 `json:"top_p"`
	TopK                *int     `json:"top_k"`
	Seed                *uint64  `json:"seed"`
	Stop                any      `json:"stop"`
	PresencePenalty     *float64 `json:"presence_penalty"`
	FrequencyPenalty    *float64 `json:"frequency_penalty"`
	RepetitionPenalty   *float64 `json:"repetition_penalty"`
	Reasoning           *struct {
		Effort string `json:"effort"`
	} `json:"reasoning"`
	EnableThinking *bool `json:"enable_thinking"`
	Stream         bool  `json:"stream"`
	ESP            bool  `json:"experimental_speed_projection"`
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
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			typ, _ := m["type"].(string)
			switch typ {
			case "function_call":
				name, _ := m["name"].(string)
				callID, _ := m["call_id"].(string)
				argStr, _ := m["arguments"].(string)
				args := map[string]any{}
				if argStr != "" {
					_ = json.Unmarshal([]byte(argStr), &args)
				}
				tc := ToolCall{ID: callID, Name: name, Arguments: args, ArgsJSON: argStr}
				if len(msgs) > 0 && msgs[len(msgs)-1].Role == "assistant" {
					msgs[len(msgs)-1].ToolCalls = append(msgs[len(msgs)-1].ToolCalls, tc)
				} else {
					msgs = append(msgs, ChatMessage{Role: "assistant", ToolCalls: []ToolCall{tc}})
				}
			case "function_call_output":
				outStr, _ := m["output"].(string)
				callID, _ := m["call_id"].(string)
				msgs = append(msgs, ChatMessage{Role: "tool", Content: outStr, ToolCallID: callID})
			default:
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
	enableThink := req.Reasoning != nil
	if req.EnableThinking != nil {
		enableThink = *req.EnableThinking
	}
	effort := ""
	if req.Reasoning != nil {
		effort = req.Reasoning.Effort
	}
	maxTok := req.MaxOutputTokens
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
	if req.PresencePenalty != nil {
		sp.PresencePenalty = *req.PresencePenalty
	}
	if req.FrequencyPenalty != nil {
		sp.FrequencyPenalty = *req.FrequencyPenalty
	}
	if req.RepetitionPenalty != nil {
		sp.RepetitionPenalty = *req.RepetitionPenalty
	}
	stopStrs := parseStopField(req.Stop)

	rendered := RenderChatMLWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: effort})
	promptIDs := eng.Tokenizer.Encode(rendered, true)
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	respID := fmt.Sprintf("resp_%d", s.reqSeq.Add(1))

	buildOutput := func(parsed ParsedOutput) []map[string]any {
		var out []map[string]any
		if parsed.Reasoning != "" {
			out = append(out, map[string]any{
				"type": "reasoning", "status": "completed",
				"summary": []map[string]any{{"type": "summary_text", "text": parsed.Reasoning}},
			})
		}
		if parsed.Content != "" || len(parsed.ToolCalls) == 0 {
			out = append(out, map[string]any{
				"type": "message", "role": "assistant", "status": "completed",
				"content": []map[string]any{{"type": "output_text", "text": parsed.Content}},
			})
		}
		for _, tc := range parsed.ToolCalls {
			out = append(out, map[string]any{
				"type": "function_call", "call_id": tc.ID, "name": tc.Name,
				"arguments": tc.ArgsJSON, "status": "completed",
			})
		}
		return out
	}

	if !req.Stream {
		res, err := eng.Generate(engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: stopStrs,
		})
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return
		}
		parsed := ParseAssistantOutput(resultRawText(eng, res), enableThink)
		writeJSON(w, http.StatusOK, map[string]any{
			"id": respID, "object": "response", "status": "completed", "model": ModelID,
			"output_text": parsed.Content,
			"output":      buildOutput(parsed),
			"usage":       map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens), "total_tokens": res.PromptTokens + len(res.Tokens)},
		})
		return
	}

	// OpenAI Responses SSE streaming
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)
	sendEvt := func(evt string, data any) {
		b, _ := json.Marshal(data)
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", evt, b)
		if flusher != nil {
			flusher.Flush()
		}
	}
	baseResp := map[string]any{"id": respID, "object": "response", "status": "in_progress", "model": ModelID, "output": []any{}}
	sendEvt("response.created", map[string]any{"type": "response.created", "response": baseResp})
	sendEvt("response.in_progress", map[string]any{"type": "response.in_progress", "response": baseResp})

	spParser := NewStreamParser(enableThink)
	var accReasoning, accContent strings.Builder
	var accCalls []ToolCall
	itemIdx := 0
	msgOpen := false
	emitEvents := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				accReasoning.WriteString(ev.Text)
				sendEvt("response.reasoning_summary_text.delta", map[string]any{
					"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": ev.Text,
				})
			case StreamEventContent:
				if !msgOpen {
					msgOpen = true
					sendEvt("response.output_item.added", map[string]any{
						"type": "response.output_item.added", "output_index": itemIdx,
						"item": map[string]any{"type": "message", "role": "assistant", "status": "in_progress", "content": []any{}},
					})
				}
				accContent.WriteString(ev.Text)
				sendEvt("response.output_text.delta", map[string]any{
					"type": "response.output_text.delta", "output_index": itemIdx, "content_index": 0, "delta": ev.Text,
				})
			case StreamEventToolCall:
				if msgOpen {
					itemIdx++
					msgOpen = false
				}
				accCalls = append(accCalls, ev.ToolCall)
				sendEvt("response.output_item.added", map[string]any{
					"type": "response.output_item.added", "output_index": itemIdx,
					"item": map[string]any{"type": "function_call", "call_id": ev.ToolCall.ID, "name": ev.ToolCall.Name, "arguments": "", "status": "in_progress"},
				})
				sendEvt("response.function_call_arguments.delta", map[string]any{
					"type": "response.function_call_arguments.delta", "output_index": itemIdx, "call_id": ev.ToolCall.ID, "delta": ev.ToolCall.ArgsJSON,
				})
				sendEvt("response.function_call_arguments.done", map[string]any{
					"type": "response.function_call_arguments.done", "output_index": itemIdx, "call_id": ev.ToolCall.ID, "arguments": ev.ToolCall.ArgsJSON,
				})
				itemIdx++
			}
		}
	}

	res, err := eng.Generate(engine.GenerateRequest{
		Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
		MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: stopStrs,
		OnToken: func(_ int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			emitEvents(spParser.Feed(text))
			return true
		},
	})
	if err == nil {
		emitEvents(spParser.Flush())
		parsed := ParsedOutput{
			Reasoning: strings.TrimSpace(accReasoning.String()),
			Content:   strings.TrimSpace(accContent.String()),
			ToolCalls: accCalls,
		}
		sendEvt("response.completed", map[string]any{
			"type": "response.completed",
			"response": map[string]any{
				"id": respID, "object": "response", "status": "completed", "model": ModelID,
				"output_text": parsed.Content,
				"output":      buildOutput(parsed),
				"usage":       map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens), "total_tokens": res.PromptTokens + len(res.Tokens)},
			},
		})
	}
}

type anthropicRequest struct {
	Model    string `json:"model"`
	System   any    `json:"system"`
	Messages []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
	Tools               []any    `json:"tools"`
	MaxTokens           int      `json:"max_tokens"`
	Temperature         *float64 `json:"temperature"`
	ThinkingTemperature *float64 `json:"thinking_temperature"`
	TopP                *float64 `json:"top_p"`
	TopK                *int     `json:"top_k"`
	Seed                *uint64  `json:"seed"`
	StopSequences       []string `json:"stop_sequences"`
	PresencePenalty     *float64 `json:"presence_penalty"`
	FrequencyPenalty    *float64 `json:"frequency_penalty"`
	RepetitionPenalty   *float64 `json:"repetition_penalty"`
	Stream              bool     `json:"stream"`
	Thinking            *struct {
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
		// Parse Anthropic structured blocks: text, thinking, image, tool_use, tool_result
		if blocks, ok := m.Content.([]any); ok {
			var textSB, thinkSB strings.Builder
			var tcs []ToolCall
			var toolResults []ChatMessage
			var imgBlocks []any
			for _, b := range blocks {
				bm, ok := b.(map[string]any)
				if !ok {
					continue
				}
				bt, _ := bm["type"].(string)
				switch bt {
				case "thinking":
					if th, ok := bm["thinking"].(string); ok {
						thinkSB.WriteString(th)
					}
				case "tool_use":
					id, _ := bm["id"].(string)
					name, _ := bm["name"].(string)
					inp, _ := bm["input"].(map[string]any)
					if inp == nil {
						inp = map[string]any{}
					}
					jb, _ := json.Marshal(inp)
					tcs = append(tcs, ToolCall{ID: id, Name: name, Arguments: inp, ArgsJSON: string(jb)})
				case "tool_result":
					id, _ := bm["tool_use_id"].(string)
					resTxt := extractTextContent(bm["content"])
					toolResults = append(toolResults, ChatMessage{Role: "tool", Content: resTxt, ToolCallID: id})
				case "image":
					imgBlocks = append(imgBlocks, bm)
				case "text":
					if t, ok := bm["text"].(string); ok {
						if len(imgBlocks) > 0 {
							imgBlocks = append(imgBlocks, bm)
						} else {
							textSB.WriteString(t)
						}
					}
				}
			}
			if len(imgBlocks) > 0 {
				txt, imgs, err := extractMultimodalContent(imgBlocks, vis)
				if err != nil {
					writeJSON(w, http.StatusBadRequest, map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "message": err.Error()}})
					return
				}
				textSB.WriteString(txt)
				allImgs = append(allImgs, imgs...)
			}
			if len(toolResults) > 0 {
				msgs = append(msgs, toolResults...)
				if textSB.Len() > 0 {
					msgs = append(msgs, ChatMessage{Role: m.Role, Content: textSB.String()})
				}
			} else {
				msgs = append(msgs, ChatMessage{
					Role:             m.Role,
					Content:          textSB.String(),
					ReasoningContent: thinkSB.String(),
					ToolCalls:        tcs,
				})
			}
			continue
		}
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
	if req.PresencePenalty != nil {
		sp.PresencePenalty = *req.PresencePenalty
	}
	if req.FrequencyPenalty != nil {
		sp.FrequencyPenalty = *req.FrequencyPenalty
	}
	if req.RepetitionPenalty != nil {
		sp.RepetitionPenalty = *req.RepetitionPenalty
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
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: req.StopSequences,
		})
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]any{"type": "error", "error": map[string]any{"type": "api_error", "message": err.Error()}})
			return
		}
		parsed := ParseAssistantOutput(resultRawText(eng, res), enableThink)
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
		if res.StoppedString != "" {
			stopReason = "stop_sequence"
		}
		if len(parsed.ToolCalls) > 0 {
			stopReason = "tool_use"
			for _, tc := range parsed.ToolCalls {
				content = append(content, map[string]any{"type": "tool_use", "id": tc.ID, "name": tc.Name, "input": tc.Arguments})
			}
		}
		respObj := map[string]any{
			"id": msgID, "type": "message", "role": "assistant", "model": ModelID,
			"content": content, "stop_reason": stopReason,
			"usage": map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens)},
		}
		if res.StoppedString != "" {
			respObj["stop_sequence"] = res.StoppedString
		}
		writeJSON(w, http.StatusOK, respObj)
		return
	}

	// Anthropic Messages SSE streaming with dynamic thinking / text / tool_use content blocks
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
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

	spParser := NewStreamParser(enableThink)
	blockIdx := -1
	curBlockType := "" // "", "thinking", "text"
	closeBlock := func() {
		if curBlockType != "" {
			sendEvt("content_block_stop", map[string]any{"type": "content_block_stop", "index": blockIdx})
			curBlockType = ""
		}
	}
	ensureBlock := func(kind string) {
		if curBlockType == kind {
			return
		}
		closeBlock()
		blockIdx++
		curBlockType = kind
		if kind == "thinking" {
			sendEvt("content_block_start", map[string]any{
				"type": "content_block_start", "index": blockIdx,
				"content_block": map[string]any{"type": "thinking", "thinking": ""},
			})
		} else {
			sendEvt("content_block_start", map[string]any{
				"type": "content_block_start", "index": blockIdx,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
		}
	}
	emitEvents := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				ensureBlock("thinking")
				sendEvt("content_block_delta", map[string]any{
					"type": "content_block_delta", "index": blockIdx,
					"delta": map[string]any{"type": "thinking_delta", "thinking": ev.Text},
				})
			case StreamEventContent:
				ensureBlock("text")
				sendEvt("content_block_delta", map[string]any{
					"type": "content_block_delta", "index": blockIdx,
					"delta": map[string]any{"type": "text_delta", "text": ev.Text},
				})
			case StreamEventToolCall:
				closeBlock()
				blockIdx++
				sendEvt("content_block_start", map[string]any{
					"type": "content_block_start", "index": blockIdx,
					"content_block": map[string]any{"type": "tool_use", "id": ev.ToolCall.ID, "name": ev.ToolCall.Name, "input": map[string]any{}},
				})
				sendEvt("content_block_delta", map[string]any{
					"type": "content_block_delta", "index": blockIdx,
					"delta": map[string]any{"type": "input_json_delta", "partial_json": ev.ToolCall.ArgsJSON},
				})
				sendEvt("content_block_stop", map[string]any{"type": "content_block_stop", "index": blockIdx})
			}
		}
	}

	res, err := eng.Generate(engine.GenerateRequest{
		Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
		MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: req.StopSequences,
		OnToken: func(_ int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			emitEvents(spParser.Feed(text))
			return true
		},
	})
	if err == nil {
		emitEvents(spParser.Flush())
	}
	closeBlock()
	outToks := 0
	stopReason := "end_turn"
	var stopSeq any
	if err == nil && res != nil {
		outToks = len(res.Tokens)
		if res.FinishReason == "length" {
			stopReason = "max_tokens"
		}
		if res.StoppedString != "" {
			stopReason = "stop_sequence"
			stopSeq = res.StoppedString
		}
		if spParser.HasToolCalls() {
			stopReason = "tool_use"
		}
	}
	deltaObj := map[string]any{"stop_reason": stopReason, "stop_sequence": stopSeq}
	sendEvt("message_delta", map[string]any{
		"type":  "message_delta",
		"delta": deltaObj,
		"usage": map[string]any{"output_tokens": outToks},
	})
	sendEvt("message_stop", map[string]any{"type": "message_stop"})
}
