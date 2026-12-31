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

type requestLogEntry struct {
	endpoint  string
	reqID     string
	stream    bool
	eng       *engine.Engine
	sampling  engine.SamplingParams
	res       *engine.GenerateResult
	apiFinish string
}

func (s *Server) logRequestCompletion(entry requestLogEntry) {
	res := entry.res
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
	sp := entry.sampling
	diag.Printf(diag.Req, "[req] id=%s ep=%s stream=%v prompt=%d cached=%d gen=%d prefill_ms=%.1f prefill_tps=%.1f decode_ms=%.1f decode_tps=%.1f finish=%s raw_finish=%s stop_tok=%s stop_src=%s temp=%.2f top_k=%d top_p=%.2f tail_toks=%v",
		entry.reqID, entry.endpoint, entry.stream, res.PromptTokens, res.CachedPrefix, len(res.Tokens),
		res.PrefillMS, prefillTPS, res.DecodeMS, decodeTPS, entry.apiFinish, res.FinishReason,
		formatStopToken(entry.eng, res.StopToken), src, sp.Temperature, sp.TopK, sp.TopP, tail)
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

type samplingOverrides struct {
	temperature         *float64
	thinkingTemperature *float64
	topP                *float64
	topK                *int
	seed                *uint64
	presencePenalty     *float64
	frequencyPenalty    *float64
	repetitionPenalty   *float64
}

func (o samplingOverrides) build() engine.SamplingParams {
	sp := engine.DefaultSamplingParams()
	if o.temperature != nil {
		sp.Temperature = *o.temperature
	}
	if o.thinkingTemperature != nil {
		sp.ThinkingTemperature = *o.thinkingTemperature
	}
	if o.topP != nil {
		sp.TopP = *o.topP
	}
	if o.topK != nil {
		sp.TopK = *o.topK
	}
	if o.seed != nil {
		sp.Seed = *o.seed
	}
	if o.presencePenalty != nil {
		sp.PresencePenalty = *o.presencePenalty
	}
	if o.frequencyPenalty != nil {
		sp.FrequencyPenalty = *o.frequencyPenalty
	}
	if o.repetitionPenalty != nil {
		sp.RepetitionPenalty = *o.repetitionPenalty
	}
	return sp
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
	_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{model_name=%q} %d\n", ModelID, activeReqs)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{model_name=%q} %d\n", ModelID, gs.Waiting)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total{model_name=%q} %d\n", ModelID, m.TotalPromptTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{model_name=%q} %d\n", ModelID, m.TotalGenTokens.Load())
	_, _ = fmt.Fprintf(w, "# TYPE vllm:time_to_first_token_seconds gauge\nvllm:time_to_first_token_seconds{model_name=%q} %.6f\n", ModelID, ttftSec)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:time_per_output_token_seconds gauge\nvllm:time_per_output_token_seconds{model_name=%q} %.6f\n", ModelID, tpotSec)
	_, _ = fmt.Fprintf(w, "# TYPE vllm:gpu_cache_usage_perc gauge\nvllm:gpu_cache_usage_perc{model_name=%q} %.6f\n", ModelID, hitRate)
}
