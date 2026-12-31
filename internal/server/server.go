package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
	"github.com/sasasin/sinference/internal/tokenizer"
	"github.com/sasasin/sinference/internal/vision"
)

const (
	ModelID              = "Qwen3.8-Flash-Next-UD-IQ2_XS"
	DefaultQueueTimeout  = 30 * time.Second
	DefaultRetryAfterSec = 2
	DefaultMaxBodyBytes  = 64 << 20 // 64 MiB
)

// Options configures HTTP server request admission, queueing, and payload limits.
type Options struct {
	MaxQueue      int           // max waiting inference requests behind the active request (0 = reject immediately with 503)
	QueueTimeout  time.Duration // max wait time in queue when MaxQueue > 0 (0 = wait until client disconnects)
	RetryAfterSec int           // Retry-After header seconds on 503 responses (<= 0 defaults to DefaultRetryAfterSec)
	MaxBodyBytes  int64         // max JSON request body size in bytes (<= 0 defaults to DefaultMaxBodyBytes)
}

func (o Options) normalized() Options {
	if o.MaxQueue < 0 {
		o.MaxQueue = 0
	}
	if o.QueueTimeout < 0 {
		o.QueueTimeout = 0
	}
	if o.RetryAfterSec <= 0 {
		o.RetryAfterSec = DefaultRetryAfterSec
	}
	if o.MaxBodyBytes <= 0 {
		o.MaxBodyBytes = DefaultMaxBodyBytes
	}
	return o
}

// backendHooks allows unit tests to inject lightweight inference/tokenization/vision stubs
// while exercising the full HTTP handler, admission gate, and SSE protocol logic.
type backendHooks struct {
	acquire  func() (*engine.Engine, *vision.Encoder, func(), error)
	encode   func(eng *engine.Engine, rendered string) []int32
	maxCtx   func(eng *engine.Engine) int
	generate func(eng *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error)
	decode   func(eng *engine.Engine, toks []int32) string
	onVision func()
}

// Server exposes OpenAI (/v1/chat/completions, /v1/responses, /v1/models), Anthropic (/v1/messages),
// lifecycle (/v1/load, /v1/unload, /load, /unload), and observability (/health, /metrics) endpoints.
type Server struct {
	eng           *engine.Engine
	vis           *vision.Encoder
	mgr           *lifecycle.Manager
	gate          *admissionGate
	retryAfterSec int
	maxBodyBytes  int64
	hooks         *backendHooks
	segCache      PromptSegmentCache
	reqSeq        atomic.Int64
	started       time.Time
	telemetry     *PassiveTelemetry
	mux           *http.ServeMux
}

// SetVision attaches a standalone Vision encoder when Server is constructed via New(eng).
func (s *Server) SetVision(vis *vision.Encoder) {
	s.vis = vis
}

func New(eng *engine.Engine) *Server {
	return NewWithOptions(eng, Options{})
}

func NewWithOptions(eng *engine.Engine, opts Options) *Server {
	opts = opts.normalized()
	s := &Server{
		eng:           eng,
		gate:          newAdmissionGate(opts.MaxQueue, opts.QueueTimeout),
		retryAfterSec: opts.RetryAfterSec,
		maxBodyBytes:  opts.MaxBodyBytes,
		started:       time.Now(),
		telemetry:     newPassiveTelemetry(),
		mux:           http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

func NewWithManager(mgr *lifecycle.Manager) *Server {
	return NewWithManagerOptions(mgr, Options{})
}

func NewWithManagerOptions(mgr *lifecycle.Manager, opts Options) *Server {
	opts = opts.normalized()
	s := &Server{
		mgr:           mgr,
		gate:          newAdmissionGate(opts.MaxQueue, opts.QueueTimeout),
		retryAfterSec: opts.RetryAfterSec,
		maxBodyBytes:  opts.MaxBodyBytes,
		started:       time.Now(),
		telemetry:     newPassiveTelemetry(),
		mux:           http.NewServeMux(),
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
	if s.hooks != nil && s.hooks.acquire != nil {
		return s.hooks.acquire()
	}
	if s.mgr != nil {
		eng, vis, err := s.mgr.Acquire()
		if err != nil {
			return nil, nil, nil, err
		}
		return eng, vis, s.mgr.Release, nil
	}
	return s.eng, s.vis, func() {}, nil
}

func (s *Server) encodePromptSegments(eng *engine.Engine, segs []PromptSegment) []int32 {
	if s.hooks != nil && s.hooks.encode != nil {
		return s.hooks.encode(eng, joinPromptSegments(segs))
	}
	return s.segCache.Encode(eng.Tokenizer, segs)
}

func (s *Server) maxContextLength(eng *engine.Engine) int {
	if s.hooks != nil && s.hooks.maxCtx != nil {
		return s.hooks.maxCtx(eng)
	}
	return eng.MaxContextLength()
}

func (s *Server) runGenerate(eng *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	if s.hooks != nil && s.hooks.generate != nil {
		return s.hooks.generate(eng, req)
	}
	return eng.Generate(req)
}

func (s *Server) resultRawText(eng *engine.Engine, res *engine.GenerateResult) string {
	if res.Text != "" || res.StoppedString != "" {
		return res.Text
	}
	if s.hooks != nil && s.hooks.decode != nil {
		return s.hooks.decode(eng, res.Tokens)
	}
	return eng.Tokenizer.Decode(res.Tokens, false)
}

func (s *Server) useTokenStreamParser(eng *engine.Engine, stopStrs []string) bool {
	return len(stopStrs) == 0 && eng != nil && eng.Tokenizer != nil
}

func (s *Server) parseResult(eng *engine.Engine, res *engine.GenerateResult, enableThink bool, stopStrs []string) ParsedOutput {
	if s.useTokenStreamParser(eng, stopStrs) && (s.hooks == nil || s.hooks.decode == nil) && len(res.Tokens) > 0 && res.StoppedString == "" {
		return ParseTokenOutput(eng.Tokenizer, res.Tokens, enableThink)
	}
	return ParseAssistantOutput(s.resultRawText(eng, res), enableThink)
}

func formatStopToken(eng *engine.Engine, stopTok int32) string {
	if stopTok == 0 {
		return "none"
	}
	if eng != nil && eng.Tokenizer != nil {
		return fmt.Sprintf("%d(%q)", stopTok, string(eng.Tokenizer.DecodeTokenBytes(stopTok)))
	}
	switch stopTok {
	case tokenizer.TokenEOS:
		return fmt.Sprintf("%d(\"<|im_end|>\")", stopTok)
	case tokenizer.TokenBOS:
		return fmt.Sprintf("%d(\"<|endoftext|>\")", stopTok)
	default:
		return strconv.Itoa(int(stopTok))
	}
}

func (s *Server) logRequestCompletion(endpoint, reqID string, stream bool, eng *engine.Engine, sp engine.SamplingParams, res *engine.GenerateResult, apiFinish string) {
	if res == nil {
		return
	}
	if s.telemetry != nil {
		rssKB, cachedKB := readOSMemSnapshot()
		var vramUsed uint64
		if _, used, _, ok := engine.ReadSysfsVRAM(); ok {
			vramUsed = used
		}
		ev := TelemetryEvent{
			DecodeToks:    len(res.Tokens),
			DecodeSec:     res.DecodeMS / 1000.0,
			Tokens:        res.Tokens,
			VRAMUsedBytes: vramUsed,
			ProcessRSSKB:  rssKB,
			OSCachedKB:    cachedKB,
		}
		for _, w := range s.telemetry.Observe(ev) {
			log.Print(w)
		}
	}
	if !diag.Enabled(diag.Req) {
		return
	}
	tail := res.Tokens
	if len(tail) > 8 {
		tail = tail[len(tail)-8:]
	}
	src := res.StopSource
	if src == "" {
		src = "-"
	}
	prefillTPS := res.PrefillTokPerS
	if prefillTPS == 0 && res.PrefillMS > 0 {
		if prefilled := res.PromptTokens - res.CachedPrefix; prefilled > 0 {
			prefillTPS = float64(prefilled) / (res.PrefillMS / 1000.0)
		}
	}
	decodeTPS := res.DecodeTokPerS
	if decodeTPS == 0 && res.DecodeMS > 0 && len(res.Tokens) > 0 {
		decodeTPS = float64(len(res.Tokens)) / (res.DecodeMS / 1000.0)
	}
	diag.Printf(diag.Req, "[req] id=%s ep=%s stream=%v prompt=%d cached=%d gen=%d prefill_ms=%.1f prefill_tps=%.1f decode_ms=%.1f decode_tps=%.1f finish=%s raw_finish=%s stop_tok=%s stop_src=%s temp=%.2f top_k=%d top_p=%.2f tail_toks=%v",
		reqID, endpoint, stream, res.PromptTokens, res.CachedPrefix, len(res.Tokens),
		res.PrefillMS, prefillTPS, res.DecodeMS, decodeTPS, apiFinish, res.FinishReason,
		formatStopToken(eng, res.StopToken), src, sp.Temperature, sp.TopK, sp.TopP, tail)
}

func (s *Server) decodeRequestBody(w http.ResponseWriter, r *http.Request, dst any) (int, error) {
	r.Body = http.MaxBytesReader(w, r.Body, s.maxBodyBytes)
	if err := json.NewDecoder(r.Body).Decode(dst); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return http.StatusRequestEntityTooLarge, fmt.Errorf("request body exceeds maximum size (%d bytes)", maxErr.Limit)
		}
		return http.StatusBadRequest, err
	}
	return 0, nil
}

func (s *Server) writeOpenAIError(w http.ResponseWriter, status int, errType, code, msg string) {
	errObj := map[string]any{"message": msg}
	if errType != "" {
		errObj["type"] = errType
	}
	if code != "" {
		errObj["code"] = code
	}
	writeJSON(w, status, map[string]any{"error": errObj})
}

func (s *Server) writeAnthropicError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"type":  "error",
		"error": map[string]any{"type": errType, "message": msg},
	})
}

func (s *Server) writeBusyError(w http.ResponseWriter, anthropic bool, msg string) {
	w.Header().Set("Retry-After", strconv.Itoa(s.retryAfterSec))
	if anthropic {
		s.writeAnthropicError(w, http.StatusServiceUnavailable, "overloaded_error", msg)
		return
	}
	s.writeOpenAIError(w, http.StatusServiceUnavailable, "server_error", "server_busy", msg)
}

func (s *Server) validatePromptTokens(promptLen, maxCtx int) error {
	if promptLen == 0 {
		return fmt.Errorf("empty prompt tokens")
	}
	if maxCtx > 0 && promptLen > maxCtx {
		return &engine.ContextLengthError{PromptTokens: promptLen, MaxContext: maxCtx}
	}
	return nil
}

func (s *Server) acquireGate(w http.ResponseWriter, r *http.Request, anthropic bool) (func(), bool) {
	rel, err := s.gate.Acquire(r.Context())
	if err == nil {
		return rel, true
	}
	if errors.Is(err, errServerBusy) || errors.Is(err, errQueueTimeout) {
		s.writeBusyError(w, anthropic, err.Error())
		return nil, false
	}
	// Request context canceled while waiting; client is already gone.
	return nil, false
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
	gs := s.gate.Stats()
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
			"in_flight":            st.InFlight,
			"queued_requests":      gs.Waiting,
			"max_queue":            gs.MaxQueue,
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
	var vExp, rExp, vSegs, rSegs int
	if s.eng != nil {
		vExp, rExp, vSegs, rSegs = s.eng.Metrics.GetTierCounts()
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "ok",
		"model":            ModelID,
		"uptime_sec":       time.Since(s.started).Seconds(),
		"state":            "ready",
		"loaded":           s.eng != nil,
		"in_flight":        gs.Active,
		"queued_requests":  gs.Waiting,
		"max_queue":        gs.MaxQueue,
		"vram_experts":     vExp,
		"ram_experts":      rExp,
		"vram_expert_segs": vSegs,
		"ram_expert_segs":  rSegs,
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
	gs := s.gate.Stats()
	eng := s.snapshotEngine()
	if eng == nil {
		if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
			writeJSON(w, http.StatusOK, map[string]any{
				"loaded":                       false,
				"active_requests":              gs.Active,
				"queued_requests":              gs.Waiting,
				"max_queue":                    gs.MaxQueue,
				"rejected_requests_total":      gs.Rejected,
				"queue_timeout_requests_total": gs.TimedOut,
			})
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		_, _ = fmt.Fprintln(w, "sinference_loaded 0")
		_, _ = fmt.Fprintf(w, "# TYPE sinference_queued_requests gauge\nsinference_queued_requests %d\n", gs.Waiting)
		_, _ = fmt.Fprintf(w, "# TYPE sinference_max_queue gauge\nsinference_max_queue %d\n", gs.MaxQueue)
		_, _ = fmt.Fprintf(w, "# TYPE sinference_rejected_requests_total counter\nsinference_rejected_requests_total %d\n", gs.Rejected)
		_, _ = fmt.Fprintf(w, "# TYPE sinference_queue_timeout_requests_total counter\nsinference_queue_timeout_requests_total %d\n", gs.TimedOut)
		_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{model_name=%q} %d\n", ModelID, gs.Active)
		_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{model_name=%q} %d\n", ModelID, gs.Waiting)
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
	lastPrefillMS := m.LastPrefillMS()
	lastDecodeMS := m.LastDecodeMS()
	lastPrefillTPS := m.LastPrefillTokPerS()
	lastDecodeTPS := m.LastDecodeTokPerS()
	ttftSec := lastPrefillMS / 1000.0
	tpotSec := 0.0
	if lastDecodeTPS > 0 {
		tpotSec = 1.0 / lastDecodeTPS
	}
	if r.URL.Query().Get("format") == "json" || strings.Contains(r.Header.Get("Accept"), "application/json") {
		writeJSON(w, http.StatusOK, map[string]any{
			"loaded":                       true,
			"phase2_ram_ready":             m.Phase2RAMReady.Load(),
			"active_requests":              activeReqs,
			"queued_requests":              gs.Waiting,
			"max_queue":                    gs.MaxQueue,
			"rejected_requests_total":      gs.Rejected,
			"queue_timeout_requests_total": gs.TimedOut,
			"total_requests":               m.TotalRequests.Load(),
			"prompt_tokens_total":          m.TotalPromptTokens.Load(),
			"gen_tokens_total":             m.TotalGenTokens.Load(),
			"expert_vram_hits":             hits,
			"expert_ram_misses":            misses,
			"expert_vram_hit_rate":         hitRate,
			"vram_expert_count":            es.VRAMExperts,
			"ram_expert_count":             es.RAMExperts,
			"spill_expert_count":           es.SpillExperts,
			"ssd_expert_count":             es.SSDExperts,
			"load_duration_sec":            m.LoadDurationSec,
			"last_prefill_ms":              lastPrefillMS,
			"last_decode_ms":               lastDecodeMS,
			"last_prefill_tok_per_s":       lastPrefillTPS,
			"last_decode_tok_per_s":        lastDecodeTPS,
			"spec_windows":                 specWins,
			"spec_draft_tokens":            specDraft,
			"spec_accepted_tokens":         specAcc,
			"spec_acceptance_rate":         specAccRate,
			"suffix_hits":                  suffixHits,
			"adapt_swaps":                  adaptSwaps,
		})
		return
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = fmt.Fprintln(w, "sinference_loaded 1")
	_, _ = fmt.Fprintf(w, "# TYPE sinference_queued_requests gauge\nsinference_queued_requests %d\n", gs.Waiting)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_max_queue gauge\nsinference_max_queue %d\n", gs.MaxQueue)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_rejected_requests_total counter\nsinference_rejected_requests_total %d\n", gs.Rejected)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_queue_timeout_requests_total counter\nsinference_queue_timeout_requests_total %d\n", gs.TimedOut)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_prompt_tokens_total counter\nsinference_prompt_tokens_total %d\n", m.TotalPromptTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE sinference_generation_tokens_total counter\nsinference_generation_tokens_total %d\n", m.TotalGenTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE sinference_expert_vram_hits_total counter\nsinference_expert_vram_hits_total %d\n", hits)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_expert_ram_misses_total counter\nsinference_expert_ram_misses_total %d\n", misses)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_expert_vram_hit_ratio gauge\nsinference_expert_vram_hit_ratio %.6f\n", hitRate)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_tier_experts gauge\nsinference_tier_experts{tier=\"vram\"} %d\nsinference_tier_experts{tier=\"ram\"} %d\nsinference_tier_experts{tier=\"spill\"} %d\nsinference_tier_experts{tier=\"ssd\"} %d\n",
		es.VRAMExperts, es.RAMExperts, es.SpillExperts, es.SSDExperts)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_last_prefill_ms gauge\nsinference_last_prefill_ms %.2f\n", lastPrefillMS)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_last_decode_ms gauge\nsinference_last_decode_ms %.2f\n", lastDecodeMS)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_last_prefill_tok_per_sec gauge\nsinference_last_prefill_tok_per_sec %.2f\n", lastPrefillTPS)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_last_decode_tok_per_sec gauge\nsinference_last_decode_tok_per_sec %.2f\n", lastDecodeTPS)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_spec_windows_total counter\nsinference_spec_windows_total %d\n", specWins)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_spec_draft_tokens_total counter\nsinference_spec_draft_tokens_total %d\n", specDraft)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_spec_accepted_tokens_total counter\nsinference_spec_accepted_tokens_total %d\n", specAcc)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_spec_acceptance_ratio gauge\nsinference_spec_acceptance_ratio %.6f\n", specAccRate)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_suffix_hits_total counter\nsinference_suffix_hits_total %d\n", suffixHits)
	_, _ = fmt.Fprintf(w, "# TYPE sinference_adapt_swaps_total counter\nsinference_adapt_swaps_total %d\n", adaptSwaps)
	// vLLM-compatible Prometheus metrics (Spec §8 / observability parity)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{model_name=%q} %d\n", ModelID, activeReqs)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{model_name=%q} %d\n", ModelID, gs.Waiting)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total{model_name=%q} %d\n", ModelID, m.TotalPromptTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{model_name=%q} %d\n", ModelID, m.TotalGenTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE vllm:time_to_first_token_seconds gauge\nvllm:time_to_first_token_seconds{model_name=%q} %.6f\n", ModelID, ttftSec)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:time_per_output_token_seconds gauge\nvllm:time_per_output_token_seconds{model_name=%q} %.6f\n", ModelID, tpotSec)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:gpu_cache_usage_perc gauge\nvllm:gpu_cache_usage_perc{model_name=%q} %.6f\n", ModelID, hitRate)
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

func openAIChatUsage(res *engine.GenerateResult) map[string]any {
	cached := max(res.CachedPrefix, 0)
	return map[string]any{
		"prompt_tokens":     res.PromptTokens,
		"completion_tokens": len(res.Tokens),
		"total_tokens":      res.PromptTokens + len(res.Tokens),
		"prompt_tokens_details": map[string]any{
			"cached_tokens": cached,
		},
	}
}

func openAIResponsesUsage(res *engine.GenerateResult) map[string]any {
	cached := max(res.CachedPrefix, 0)
	return map[string]any{
		"input_tokens":  res.PromptTokens,
		"output_tokens": len(res.Tokens),
		"total_tokens":  res.PromptTokens + len(res.Tokens),
		"input_tokens_details": map[string]any{
			"cached_tokens": cached,
		},
	}
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req openAIChatRequest
	if status, err := s.decodeRequestBody(w, r, &req); err != nil {
		s.writeOpenAIError(w, status, "invalid_request_error", "", err.Error())
		return
	}
	releaseGate, ok := s.acquireGate(w, r, false)
	if !ok {
		return
	}
	defer releaseGate()

	eng, vis, releaseEng, err := s.acquireEngine()
	if err != nil {
		s.writeBusyError(w, false, err.Error())
		return
	}
	defer releaseEng()

	msgs := make([]ChatMessage, 0, len(req.Messages))
	var allImgs []encodedImage
	for _, m := range req.Messages {
		if s.hooks != nil && s.hooks.onVision != nil {
			if _, ok := m.Content.([]any); ok {
				s.hooks.onVision()
			}
		}
		parts, imgs, err := extractMultimodalParts(m.Content, vis)
		if err != nil {
			s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
			return
		}
		msgs = append(msgs, ChatMessage{
			Role:             m.Role,
			Content:          joinPromptSegments(parts),
			Parts:            parts,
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

	segs := RenderChatMLSegmentsWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: req.ReasoningEffort})
	promptIDs := s.encodePromptSegments(eng, segs)
	if err := s.validatePromptTokens(len(promptIDs), s.maxContextLength(eng)); err != nil {
		code := ""
		var ctxErr *engine.ContextLengthError
		if errors.As(err, &ctxErr) {
			code = "context_length_exceeded"
		}
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", code, err.Error())
		return
	}
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	if r.Context().Err() != nil {
		return
	}
	reqID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if !req.Stream {
		res, err := s.runGenerate(eng, engine.GenerateRequest{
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
			var ctxErr *engine.ContextLengthError
			if errors.As(err, &ctxErr) {
				s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "context_length_exceeded", err.Error())
				return
			}
			s.writeOpenAIError(w, http.StatusInternalServerError, "server_error", "", err.Error())
			return
		}
		parsed := s.parseResult(eng, res, enableThink, stopStrs)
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
		s.logRequestCompletion("/v1/chat/completions", reqID, false, eng, sp, res, finish)
		writeJSON(w, http.StatusOK, map[string]any{
			"id": reqID, "object": "chat.completion", "created": created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": finish}},
			"usage":   openAIChatUsage(res),
		})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)
	sendRaw := func(payload map[string]any) {
		b, _ := json.Marshal(payload)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}
	roleSent := false
	sendChunk := func(delta map[string]any, finish *string) {
		if !roleSent {
			delta["role"] = "assistant"
			roleSent = true
		}
		sendRaw(map[string]any{
			"id": reqID, "object": "chat.completion.chunk", "created": created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		})
	}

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

	tokenMode := s.useTokenStreamParser(eng, stopStrs)
	res, err := s.runGenerate(eng, engine.GenerateRequest{
		Ctx:          r.Context(),
		PromptTokens: promptIDs,
		ImageSpans:   imgSpans,
		MaxTokens:    maxTok,
		Sampling:     sp,
		ESPOn:        req.ExperimentalSpeedProjection,
		StopStrings:  stopStrs,
		OnToken: func(tok int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			if tokenMode {
				emitEvents(spParser.FeedToken(tok, text))
			} else {
				emitEvents(spParser.Feed(text))
			}
			return true
		},
	})
	if err != nil {
		if r.Context().Err() == nil {
			sendRaw(map[string]any{
				"error": map[string]any{"message": err.Error(), "type": "server_error"},
			})
		}
	} else {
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
				"usage":   openAIChatUsage(res),
			})
		}
		s.logRequestCompletion("/v1/chat/completions", reqID, true, eng, sp, res, fin)
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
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
	if status, err := s.decodeRequestBody(w, r, &req); err != nil {
		s.writeOpenAIError(w, status, "invalid_request_error", "", err.Error())
		return
	}
	releaseGate, ok := s.acquireGate(w, r, false)
	if !ok {
		return
	}
	defer releaseGate()

	eng, vis, releaseEng, err := s.acquireEngine()
	if err != nil {
		s.writeBusyError(w, false, err.Error())
		return
	}
	defer releaseEng()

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
				if s.hooks != nil && s.hooks.onVision != nil {
					if _, ok := m["content"].([]any); ok {
						s.hooks.onVision()
					}
				}
				parts, imgs, err := extractMultimodalParts(m["content"], vis)
				if err != nil {
					s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
					return
				}
				msgs = append(msgs, ChatMessage{Role: role, Content: joinPromptSegments(parts), Parts: parts})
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

	segs := RenderChatMLSegmentsWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: effort})
	promptIDs := s.encodePromptSegments(eng, segs)
	if err := s.validatePromptTokens(len(promptIDs), s.maxContextLength(eng)); err != nil {
		code := ""
		var ctxErr *engine.ContextLengthError
		if errors.As(err, &ctxErr) {
			code = "context_length_exceeded"
		}
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", code, err.Error())
		return
	}
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	if r.Context().Err() != nil {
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
		res, err := s.runGenerate(eng, engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: stopStrs,
		})
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			var ctxErr *engine.ContextLengthError
			if errors.As(err, &ctxErr) {
				s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "context_length_exceeded", err.Error())
				return
			}
			s.writeOpenAIError(w, http.StatusInternalServerError, "server_error", "", err.Error())
			return
		}
		parsed := s.parseResult(eng, res, enableThink, stopStrs)
		s.logRequestCompletion("/v1/responses", respID, false, eng, sp, res, "completed")
		writeJSON(w, http.StatusOK, map[string]any{
			"id": respID, "object": "response", "status": "completed", "model": ModelID,
			"output_text": parsed.Content,
			"output":      buildOutput(parsed),
			"usage":       openAIResponsesUsage(res),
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
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", evt, b)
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

	tokenMode := s.useTokenStreamParser(eng, stopStrs)
	res, err := s.runGenerate(eng, engine.GenerateRequest{
		Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
		MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: stopStrs,
		OnToken: func(tok int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			if tokenMode {
				emitEvents(spParser.FeedToken(tok, text))
			} else {
				emitEvents(spParser.Feed(text))
			}
			return true
		},
	})
	if err != nil {
		if r.Context().Err() == nil {
			sendEvt("error", map[string]any{
				"type": "error", "code": "server_error", "message": err.Error(),
			})
			sendEvt("response.failed", map[string]any{
				"type": "response.failed",
				"response": map[string]any{
					"id": respID, "object": "response", "status": "failed", "model": ModelID,
					"error": map[string]any{"code": "server_error", "message": err.Error()},
				},
			})
		}
		return
	}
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
			"usage":       openAIResponsesUsage(res),
		},
	})
	s.logRequestCompletion("/v1/responses", respID, true, eng, sp, res, "completed")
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
	if status, err := s.decodeRequestBody(w, r, &req); err != nil {
		s.writeAnthropicError(w, status, "invalid_request_error", err.Error())
		return
	}
	releaseGate, ok := s.acquireGate(w, r, true)
	if !ok {
		return
	}
	defer releaseGate()

	eng, vis, releaseEng, err := s.acquireEngine()
	if err != nil {
		s.writeBusyError(w, true, err.Error())
		return
	}
	defer releaseEng()

	var msgs []ChatMessage
	var allImgs []encodedImage
	if sys := extractTextContent(req.System); sys != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: sys})
	}
	for _, m := range req.Messages {
		// Parse Anthropic structured blocks: text, thinking, image, tool_use, tool_result
		if blocks, ok := m.Content.([]any); ok {
			var contentParts promptSegmentBuilder
			var thinkSB strings.Builder
			var tcs []ToolCall
			var toolResults []ChatMessage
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
					if s.hooks != nil && s.hooks.onVision != nil {
						s.hooks.onVision()
					}
					parts, imgs, err := extractMultimodalParts([]any{bm}, vis)
					if err != nil {
						s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
						return
					}
					contentParts.addParts(parts)
					allImgs = append(allImgs, imgs...)
				case "text":
					if t, ok := bm["text"].(string); ok {
						contentParts.addText(t)
					}
				}
			}
			if len(toolResults) > 0 {
				msgs = append(msgs, toolResults...)
				if len(contentParts.segs) > 0 {
					msgs = append(msgs, ChatMessage{Role: m.Role, Content: joinPromptSegments(contentParts.segs), Parts: contentParts.segs})
				}
			} else {
				msgs = append(msgs, ChatMessage{
					Role:             m.Role,
					Content:          joinPromptSegments(contentParts.segs),
					Parts:            contentParts.segs,
					ReasoningContent: thinkSB.String(),
					ToolCalls:        tcs,
				})
			}
			continue
		}
		parts, imgs, err := extractMultimodalParts(m.Content, vis)
		if err != nil {
			s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
			return
		}
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: joinPromptSegments(parts), Parts: parts})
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
	promptIDs := s.encodePromptSegments(eng, RenderChatMLSegments(msgs, req.Tools, enableThink))
	if err := s.validatePromptTokens(len(promptIDs), s.maxContextLength(eng)); err != nil {
		s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	imgSpans, err := attachImageSpans(promptIDs, allImgs)
	if err != nil {
		s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	if r.Context().Err() != nil {
		return
	}
	msgID := fmt.Sprintf("msg_%d", s.reqSeq.Add(1))

	if !req.Stream {
		res, err := s.runGenerate(eng, engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: req.StopSequences,
		})
		if err != nil {
			if r.Context().Err() != nil {
				return
			}
			var ctxErr *engine.ContextLengthError
			if errors.As(err, &ctxErr) {
				s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
				return
			}
			s.writeAnthropicError(w, http.StatusInternalServerError, "api_error", err.Error())
			return
		}
		parsed := s.parseResult(eng, res, enableThink, req.StopSequences)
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
		s.logRequestCompletion("/v1/messages", msgID, false, eng, sp, res, stopReason)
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
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", evt, b)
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

	tokenMode := s.useTokenStreamParser(eng, req.StopSequences)
	res, err := s.runGenerate(eng, engine.GenerateRequest{
		Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
		MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: req.StopSequences,
		OnToken: func(tok int32, text string) bool {
			if r.Context().Err() != nil {
				return false
			}
			if tokenMode {
				emitEvents(spParser.FeedToken(tok, text))
			} else {
				emitEvents(spParser.Feed(text))
			}
			return true
		},
	})
	if err != nil {
		if r.Context().Err() == nil {
			closeBlock()
			sendEvt("error", map[string]any{
				"type":  "error",
				"error": map[string]any{"type": "api_error", "message": err.Error()},
			})
		}
		return
	}
	emitEvents(spParser.Flush())
	closeBlock()
	outToks := 0
	stopReason := "end_turn"
	var stopSeq any
	if res != nil {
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
	s.logRequestCompletion("/v1/messages", msgID, true, eng, sp, res, stopReason)
}
