package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/vision"
)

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

func (s *Server) parseAnthropicBlocks(role string, blocks []any, vis *vision.Encoder) ([]ChatMessage, []encodedImage, error) {
	var contentParts promptSegmentBuilder
	var thinkSB strings.Builder
	var tcs []ToolCall
	var toolResults []ChatMessage
	var allImgs []encodedImage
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
			toolResults = append(toolResults, ChatMessage{Role: "tool", Content: extractTextContent(bm["content"]), ToolCallID: id})
		case "image":
			if s.hooks != nil && s.hooks.onVision != nil {
				s.hooks.onVision()
			}
			parts, imgs, err := extractMultimodalParts([]any{bm}, vis)
			if err != nil {
				return nil, nil, err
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
		out := toolResults
		if len(contentParts.segs) > 0 {
			out = append(out, ChatMessage{Role: role, Content: joinPromptSegments(contentParts.segs), Parts: contentParts.segs})
		}
		return out, allImgs, nil
	}
	return []ChatMessage{{
		Role: role, Content: joinPromptSegments(contentParts.segs), Parts: contentParts.segs,
		ReasoningContent: thinkSB.String(), ToolCalls: tcs,
	}}, allImgs, nil
}

func (s *Server) parseAnthropicMessages(req *anthropicRequest, vis *vision.Encoder) ([]ChatMessage, []encodedImage, error) {
	var msgs []ChatMessage
	var allImgs []encodedImage
	if sys := extractTextContent(req.System); sys != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: sys})
	}
	for _, m := range req.Messages {
		if blocks, ok := m.Content.([]any); ok {
			parsed, imgs, err := s.parseAnthropicBlocks(m.Role, blocks, vis)
			if err != nil {
				return nil, nil, err
			}
			msgs = append(msgs, parsed...)
			allImgs = append(allImgs, imgs...)
			continue
		}
		parts, imgs, err := extractMultimodalParts(m.Content, vis)
		if err != nil {
			return nil, nil, err
		}
		msgs = append(msgs, ChatMessage{Role: m.Role, Content: joinPromptSegments(parts), Parts: parts})
		allImgs = append(allImgs, imgs...)
	}
	return msgs, allImgs, nil
}

func (s *Server) handleAnthropicNonStream(c chatCallCtx) {
	res, err := s.runGenerate(c.eng, c.genReq)
	if err != nil {
		if c.r.Context().Err() != nil {
			return
		}
		var ctxErr *engine.ContextLengthError
		if errors.As(err, &ctxErr) {
			s.writeAnthropicError(c.w, http.StatusBadRequest, "invalid_request_error", err.Error())
			return
		}
		s.writeAnthropicError(c.w, http.StatusInternalServerError, "api_error", err.Error())
		return
	}
	parsed := s.parseResult(c.eng, res, c.enableThink, c.genReq.StopStrings)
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
		"id": c.reqID, "type": "message", "role": "assistant", "model": ModelID,
		"content": content, "stop_reason": stopReason,
		"usage": map[string]any{"input_tokens": res.PromptTokens, "output_tokens": len(res.Tokens)},
	}
	if res.StoppedString != "" {
		respObj["stop_sequence"] = res.StoppedString
	}
	s.logRequestCompletion(requestLogEntry{
		endpoint: "/v1/messages", reqID: c.reqID, stream: false,
		eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: stopReason,
	})
	writeJSON(c.w, http.StatusOK, respObj)
}

func (s *Server) handleAnthropicStream(c chatCallCtx) {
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
	sendEvt("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": c.reqID, "type": "message", "role": "assistant", "model": ModelID,
			"content": []any{}, "usage": map[string]any{"input_tokens": len(c.genReq.PromptTokens), "output_tokens": 0},
		},
	})
	spParser := NewStreamParser(c.enableThink)
	blockIdx := -1
	curBlockType := ""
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
			return
		}
		sendEvt("content_block_start", map[string]any{
			"type": "content_block_start", "index": blockIdx,
			"content_block": map[string]any{"type": "text", "text": ""},
		})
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
			closeBlock()
			sendEvt("error", map[string]any{"type": "error", "error": map[string]any{"type": "api_error", "message": err.Error()}})
		}
		return
	}
	emitEvents(spParser.Flush())
	closeBlock()
	outToks, stopReason, stopSeq := anthropicStreamStop(res, spParser.HasToolCalls())
	sendEvt("message_delta", map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": stopReason, "stop_sequence": stopSeq},
		"usage": map[string]any{"output_tokens": outToks},
	})
	sendEvt("message_stop", map[string]any{"type": "message_stop"})
	s.logRequestCompletion(requestLogEntry{
		endpoint: "/v1/messages", reqID: c.reqID, stream: true,
		eng: c.eng, sampling: c.genReq.Sampling, res: res, apiFinish: stopReason,
	})
}

func anthropicStreamStop(res *engine.GenerateResult, hasTools bool) (int, string, any) {
	if res == nil {
		return 0, "end_turn", nil
	}
	stopReason := "end_turn"
	var stopSeq any
	if res.FinishReason == "length" {
		stopReason = "max_tokens"
	}
	if res.StoppedString != "" {
		stopReason = "stop_sequence"
		stopSeq = res.StoppedString
	}
	if hasTools {
		stopReason = "tool_use"
	}
	return len(res.Tokens), stopReason, stopSeq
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

	msgs, allImgs, err := s.parseAnthropicMessages(&req, vis)
	if err != nil {
		s.writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	enableThink := req.Thinking != nil && req.Thinking.Type == "enabled"
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	sp := samplingOverrides{
		req.Temperature, req.ThinkingTemperature, req.TopP, req.TopK,
		req.Seed, req.PresencePenalty, req.FrequencyPenalty, req.RepetitionPenalty,
	}.build()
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
	cc := chatCallCtx{
		w: w, r: r, eng: eng,
		reqID:       fmt.Sprintf("msg_%d", s.reqSeq.Add(1)),
		enableThink: enableThink,
		genReq: engine.GenerateRequest{
			Ctx: r.Context(), PromptTokens: promptIDs, ImageSpans: imgSpans,
			MaxTokens: maxTok, Sampling: sp, ESPOn: req.ESP, StopStrings: req.StopSequences,
		},
	}
	if !req.Stream {
		s.handleAnthropicNonStream(cc)
		return
	}
	s.handleAnthropicStream(cc)
}
