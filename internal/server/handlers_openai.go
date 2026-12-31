package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/vision"
)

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

func (s *Server) parseChatMessages(req *openAIChatRequest, vis *vision.Encoder) ([]ChatMessage, []encodedImage, error) {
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
			return nil, nil, err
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
	return msgs, allImgs, nil
}

func (s *Server) writeOpenAIValidateErr(w http.ResponseWriter, err error) {
	code := ""
	var ctxErr *engine.ContextLengthError
	if errors.As(err, &ctxErr) {
		code = "context_length_exceeded"
	}
	s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", code, err.Error())
}

type chatCallCtx struct {
	w           http.ResponseWriter
	r           *http.Request
	eng         *engine.Engine
	reqID       string
	created     int64
	genReq      engine.GenerateRequest
	enableThink bool
	includeUse  bool
}

func (s *Server) handleChatNonStream(c chatCallCtx) {
	res, err := s.runGenerate(c.eng, c.genReq)
	if err != nil {
		if c.r.Context().Err() != nil {
			return
		}
		var ctxErr *engine.ContextLengthError
		if errors.As(err, &ctxErr) {
			s.writeOpenAIError(c.w, http.StatusBadRequest, "invalid_request_error", "context_length_exceeded", err.Error())
			return
		}
		s.writeOpenAIError(c.w, http.StatusInternalServerError, "server_error", "", err.Error())
		return
	}
	parsed := s.parseResult(c.eng, res, c.enableThink, c.genReq.StopStrings)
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
	s.logRequestCompletion(requestLogEntry{
		endpoint: "/v1/chat/completions", reqID: c.reqID, stream: false,
		eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: finish,
	})
	writeJSON(c.w, http.StatusOK, map[string]any{
		"id": c.reqID, "object": "chat.completion", "created": c.created, "model": ModelID,
		"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": finish}},
		"usage":   openAIChatUsage(res),
	})
}

func (s *Server) handleChatStream(c chatCallCtx) {
	w := c.w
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
			"id": c.reqID, "object": "chat.completion.chunk", "created": c.created, "model": ModelID,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		})
	}
	spParser := NewStreamParser(c.enableThink)
	tcIndex := 0
	emitEvents := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				sendChunk(map[string]any{"reasoning_content": ev.Text}, nil)
			case StreamEventContent:
				sendChunk(map[string]any{"content": ev.Text}, nil)
			case StreamEventToolCall:
				sendChunk(map[string]any{"tool_calls": []map[string]any{{
					"index": tcIndex, "id": ev.ToolCall.ID, "type": "function",
					"function": map[string]any{"name": ev.ToolCall.Name, "arguments": ev.ToolCall.ArgsJSON},
				}}}, nil)
				tcIndex++
			}
		}
	}
	tokenMode := s.useTokenStreamParser(c.eng, c.genReq.StopStrings)
	c.genReq.OnToken = func(tok int32, text string) bool {
		if c.r.Context().Err() != nil {
			return false
		}
		if tokenMode {
			emitEvents(spParser.FeedToken(tok, text))
		} else {
			emitEvents(spParser.Feed(text))
		}
		return true
	}
	res, err := s.runGenerate(c.eng, c.genReq)
	if err != nil {
		if c.r.Context().Err() == nil {
			sendRaw(map[string]any{"error": map[string]any{"message": err.Error(), "type": "server_error"}})
		}
	} else {
		emitEvents(spParser.Flush())
		fin := res.FinishReason
		if spParser.HasToolCalls() {
			fin = "tool_calls"
		}
		sendChunk(map[string]any{}, &fin)
		if c.includeUse {
			sendRaw(map[string]any{
				"id": c.reqID, "object": "chat.completion.chunk", "created": c.created, "model": ModelID,
				"choices": []any{}, "usage": openAIChatUsage(res),
			})
		}
		s.logRequestCompletion(requestLogEntry{
			endpoint: "/v1/chat/completions", reqID: c.reqID, stream: true,
			eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: fin,
		})
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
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

	msgs, allImgs, err := s.parseChatMessages(&req, vis)
	if err != nil {
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	enableThink := req.EnableThinking != nil && *req.EnableThinking
	maxTok := req.MaxTokens
	if req.MaxCompletionTokens > 0 {
		maxTok = req.MaxCompletionTokens
	}
	if maxTok <= 0 {
		maxTok = 256
	}
	sp := samplingOverrides{
		req.Temperature, req.ThinkingTemperature, req.TopP, req.TopK,
		req.Seed, req.PresencePenalty, req.FrequencyPenalty, req.RepetitionPenalty,
	}.build()
	stopStrs := parseStopField(req.Stop)
	segs := RenderChatMLSegmentsWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: req.ReasoningEffort})
	promptIDs := s.encodePromptSegments(eng, segs)
	if err := s.validatePromptTokens(len(promptIDs), s.maxContextLength(eng)); err != nil {
		s.writeOpenAIValidateErr(w, err)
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
	cc := chatCallCtx{
		w: w, r: r, eng: eng,
		reqID:       fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1)),
		created:     time.Now().Unix(),
		enableThink: enableThink,
		includeUse:  req.StreamOptions != nil && req.StreamOptions.IncludeUsage,
		genReq: engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ExperimentalSpeedProjection, StopStrings: stopStrs,
		},
	}
	if !req.Stream {
		s.handleChatNonStream(cc)
		return
	}
	s.handleChatStream(cc)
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

func (s *Server) parseResponsesInput(req *openAIResponsesRequest, vis *vision.Encoder) ([]ChatMessage, []encodedImage, error) {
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
			var imgs []encodedImage
			var err error
			msgs, imgs, err = s.appendResponsesItem(msgs, m, vis)
			if err != nil {
				return nil, nil, err
			}
			allImgs = append(allImgs, imgs...)
		}
	}
	return msgs, allImgs, nil
}

func (s *Server) appendResponsesItem(msgs []ChatMessage, m map[string]any, vis *vision.Encoder) ([]ChatMessage, []encodedImage, error) {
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
		return msgs, nil, nil
	case "function_call_output":
		outStr, _ := m["output"].(string)
		callID, _ := m["call_id"].(string)
		return append(msgs, ChatMessage{Role: "tool", Content: outStr, ToolCallID: callID}), nil, nil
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
			return nil, nil, err
		}
		return append(msgs, ChatMessage{Role: role, Content: joinPromptSegments(parts), Parts: parts}), imgs, nil
	}
}

func buildResponsesOutput(parsed ParsedOutput) []map[string]any {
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

func (s *Server) handleResponsesNonStream(c chatCallCtx) {
	res, err := s.runGenerate(c.eng, c.genReq)
	if err != nil {
		if c.r.Context().Err() != nil {
			return
		}
		var ctxErr *engine.ContextLengthError
		if errors.As(err, &ctxErr) {
			s.writeOpenAIError(c.w, http.StatusBadRequest, "invalid_request_error", "context_length_exceeded", err.Error())
			return
		}
		s.writeOpenAIError(c.w, http.StatusInternalServerError, "server_error", "", err.Error())
		return
	}
	parsed := s.parseResult(c.eng, res, c.enableThink, c.genReq.StopStrings)
	s.logRequestCompletion(requestLogEntry{
		endpoint: "/v1/responses", reqID: c.reqID, stream: false,
		eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: "completed",
	})
	writeJSON(c.w, http.StatusOK, map[string]any{
		"id": c.reqID, "object": "response", "status": "completed", "model": ModelID,
		"output_text": parsed.Content,
		"output":      buildResponsesOutput(parsed),
		"usage":       openAIResponsesUsage(res),
	})
}

func (s *Server) handleResponsesStream(c chatCallCtx) {
	w := c.w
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
	baseResp := map[string]any{"id": c.reqID, "object": "response", "status": "in_progress", "model": ModelID, "output": []any{}}
	sendEvt("response.created", map[string]any{"type": "response.created", "response": baseResp})
	sendEvt("response.in_progress", map[string]any{"type": "response.in_progress", "response": baseResp})

	spParser := NewStreamParser(c.enableThink)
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
	tokenMode := s.useTokenStreamParser(c.eng, c.genReq.StopStrings)
	c.genReq.OnToken = func(tok int32, text string) bool {
		if c.r.Context().Err() != nil {
			return false
		}
		if tokenMode {
			emitEvents(spParser.FeedToken(tok, text))
		} else {
			emitEvents(spParser.Feed(text))
		}
		return true
	}
	res, err := s.runGenerate(c.eng, c.genReq)
	if err != nil {
		if c.r.Context().Err() == nil {
			sendEvt("error", map[string]any{"type": "error", "code": "server_error", "message": err.Error()})
			sendEvt("response.failed", map[string]any{
				"type": "response.failed",
				"response": map[string]any{
					"id": c.reqID, "object": "response", "status": "failed", "model": ModelID,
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
			"id": c.reqID, "object": "response", "status": "completed", "model": ModelID,
			"output_text": parsed.Content,
			"output":      buildResponsesOutput(parsed),
			"usage":       openAIResponsesUsage(res),
		},
	})
	s.logRequestCompletion(requestLogEntry{
		endpoint: "/v1/responses", reqID: c.reqID, stream: true,
		eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: "completed",
	})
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

	msgs, allImgs, err := s.parseResponsesInput(&req, vis)
	if err != nil {
		s.writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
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
	sp := samplingOverrides{
		req.Temperature, req.ThinkingTemperature, req.TopP, req.TopK,
		req.Seed, req.PresencePenalty, req.FrequencyPenalty, req.RepetitionPenalty,
	}.build()
	stopStrs := parseStopField(req.Stop)
	segs := RenderChatMLSegmentsWithOptions(msgs, req.Tools, enableThink, ChatTemplateOptions{ReasoningEffort: effort})
	promptIDs := s.encodePromptSegments(eng, segs)
	if err := s.validatePromptTokens(len(promptIDs), s.maxContextLength(eng)); err != nil {
		s.writeOpenAIValidateErr(w, err)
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
	cc := chatCallCtx{
		w: w, r: r, eng: eng,
		reqID:       fmt.Sprintf("resp_%d", s.reqSeq.Add(1)),
		enableThink: enableThink,
		genReq: engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: stopStrs,
		},
	}
	if !req.Stream {
		s.handleResponsesNonStream(cc)
		return
	}
	s.handleResponsesStream(cc)
}
