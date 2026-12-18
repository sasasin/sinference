package server

import "strings"

// StreamEventKind classifies incremental assistant stream deltas across OpenAI / Responses / Anthropic SSE.
type StreamEventKind int

const (
	StreamEventContent StreamEventKind = iota
	StreamEventReasoning
	StreamEventToolCall
)

// StreamEvent is one parsed delta emitted by StreamParser.
type StreamEvent struct {
	Kind     StreamEventKind
	Text     string
	ToolCall ToolCall
}

type spState int

const (
	spStateContent spState = iota
	spStateThink
	spStateToolCall
)

// StreamParser incrementally parses <think>...</think> and <tool_call>...</tool_call> blocks
// from arbitrary streaming token chunks, holding back only partial tag prefixes so tags split
// across BPE tokens are never leaked to clients.
type StreamParser struct {
	state              spState
	buf                string
	toolBuf            strings.Builder
	callNum            int
	stripLeadNL        bool // strips leading \r\n right after </think>
	emittedToolCall    bool
	toolFromThink      bool // true while speculatively buffering <tool_call> encountered inside <think>
	implicitThinkClose bool // true after a <tool_call> implicitly closed an unclosed <think> block
}

// NewStreamParser creates a streaming parser. Set startedInThink=true when the prompt ended with "<think>\n".
func NewStreamParser(startedInThink bool) *StreamParser {
	st := spStateContent
	if startedInThink {
		st = spStateThink
	}
	return &StreamParser{state: st}
}

// HasToolCalls reports whether at least one structured tool call has been emitted.
func (p *StreamParser) HasToolCalls() bool {
	return p.emittedToolCall
}

// partialTagSuffixLen returns the length of the longest suffix of s that is a proper prefix of any tag in tags.
func partialTagSuffixLen(s string, tags ...string) int {
	maxHold := 0
	for _, tag := range tags {
		lim := len(tag) - 1
		if lim > len(s) {
			lim = len(s)
		}
		for n := lim; n >= 1; n-- {
			if n <= maxHold {
				break
			}
			if strings.HasSuffix(s, tag[:n]) {
				maxHold = n
				break
			}
		}
	}
	return maxHold
}

// inOpenParameter reports whether s has an unclosed <parameter=...> block,
// so literal </think> text inside a tool parameter value is not mistaken for the end of thinking.
func inOpenParameter(s string) bool {
	pStart := strings.LastIndex(s, "<parameter=")
	if pStart < 0 {
		return false
	}
	return strings.LastIndex(s, "</parameter>") < pStart
}

// looksLikeToolCallStart reports whether the buffered text after <tool_call> already starts
// a structured Qwen XML or JSON tool call payload.
func looksLikeToolCallStart(s string) bool {
	trimmed := strings.TrimSpace(s)
	return strings.HasPrefix(trimmed, "<function=") || strings.HasPrefix(trimmed, "{")
}

// findValidThinkCloseInTool returns the byte index of the first </think> in buf that is not
// inside an open <parameter=...> block, or -1 if none exists.
func findValidThinkCloseInTool(prefix, buf string) int {
	const closeThinkTag = "</think>"
	searchFrom := 0
	for {
		rel := strings.Index(buf[searchFrom:], closeThinkTag)
		if rel < 0 {
			return -1
		}
		idx := searchFrom + rel
		if !inOpenParameter(prefix + buf[:idx]) {
			return idx
		}
		searchFrom = idx + len(closeThinkTag)
	}
}

// findNestedToolOpenInThink returns the byte index of a nested <tool_call> in buf when the
// outer <tool_call> encountered during thinking has not yet started a structured tool call.
func findNestedToolOpenInThink(prefix, buf string) int {
	const openToolTag = "<tool_call>"
	idx := strings.Index(buf, openToolTag)
	if idx < 0 {
		return -1
	}
	if looksLikeToolCallStart(prefix + buf[:idx]) {
		return -1
	}
	return idx
}

// Feed ingests the next UTF-8 text chunk and returns all complete events ready to stream.
func (p *StreamParser) Feed(chunk string) []StreamEvent {
	if chunk == "" {
		return nil
	}
	p.buf += chunk
	var events []StreamEvent

	for len(p.buf) > 0 {
		switch p.state {
		case spStateThink:
			const closeTag = "</think>"
			const toolTag = "<tool_call>"
			tIdx := strings.Index(p.buf, closeTag)
			cIdx := strings.Index(p.buf, toolTag)
			if tIdx >= 0 && (cIdx < 0 || tIdx < cIdx) {
				if tIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:tIdx]})
				}
				p.buf = p.buf[tIdx+len(closeTag):]
				p.state = spStateContent
				p.stripLeadNL = true
				continue
			}
			if cIdx >= 0 {
				if cIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:cIdx]})
				}
				p.buf = p.buf[cIdx+len(toolTag):]
				p.toolBuf.Reset()
				p.toolFromThink = true
				p.state = spStateToolCall
				continue
			}
			hold := partialTagSuffixLen(p.buf, closeTag, toolTag)
			emitLen := len(p.buf) - hold
			if emitLen > 0 {
				events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:emitLen]})
				p.buf = p.buf[emitLen:]
			}
			return events

		case spStateContent:
			if p.stripLeadNL {
				trimmed := strings.TrimLeft(p.buf, "\r\n")
				if trimmed == "" {
					p.buf = ""
					return events
				}
				p.buf = trimmed
				p.stripLeadNL = false
			}
			const thinkTag = "<think>"
			const closeThinkTag = "</think>"
			const toolTag = "<tool_call>"
			tIdx := strings.Index(p.buf, thinkTag)
			cIdx := strings.Index(p.buf, toolTag)
			ctIdx := -1
			if p.implicitThinkClose {
				ctIdx = strings.Index(p.buf, closeThinkTag)
			}
			// Find earliest opening/closing tag relevant to spStateContent
			bestIdx := -1
			bestKind := 0 // 1: <think>, 2: <tool_call>, 3: stray </think> after implicit close
			if tIdx >= 0 {
				bestIdx = tIdx
				bestKind = 1
			}
			if cIdx >= 0 && (bestIdx < 0 || cIdx < bestIdx) {
				bestIdx = cIdx
				bestKind = 2
			}
			if ctIdx >= 0 && (bestIdx < 0 || ctIdx < bestIdx) {
				bestIdx = ctIdx
				bestKind = 3
			}
			switch bestKind {
			case 1:
				if tIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:tIdx]})
				}
				p.buf = p.buf[tIdx+len(thinkTag):]
				p.implicitThinkClose = false
				p.state = spStateThink
				continue
			case 2:
				if cIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:cIdx]})
				}
				p.buf = p.buf[cIdx+len(toolTag):]
				p.toolBuf.Reset()
				p.toolFromThink = false
				p.state = spStateToolCall
				continue
			case 3:
				if ctIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:ctIdx]})
				}
				p.buf = p.buf[ctIdx+len(closeThinkTag):]
				p.implicitThinkClose = false
				p.stripLeadNL = true
				continue
			}
			var hold int
			if p.implicitThinkClose {
				hold = partialTagSuffixLen(p.buf, thinkTag, toolTag, closeThinkTag)
			} else {
				hold = partialTagSuffixLen(p.buf, thinkTag, toolTag)
			}
			emitLen := len(p.buf) - hold
			if emitLen > 0 {
				events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:emitLen]})
				p.buf = p.buf[emitLen:]
			}
			return events

		case spStateToolCall:
			const endTag = "</tool_call>"
			if !p.toolFromThink {
				if idx := strings.Index(p.buf, endTag); idx >= 0 {
					p.toolBuf.WriteString(p.buf[:idx])
					p.buf = p.buf[idx+len(endTag):]
					block := strings.TrimSpace(p.toolBuf.String())
					p.toolBuf.Reset()
					if tc, ok := parseToolCallBlock(block, p.callNum); ok {
						p.callNum++
						p.emittedToolCall = true
						events = append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
					} else if block != "" {
						events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + block + "</tool_call>"})
					}
					p.state = spStateContent
					p.stripLeadNL = true
					continue
				}
				hold := partialTagSuffixLen(p.buf, endTag)
				emitLen := len(p.buf) - hold
				if emitLen > 0 {
					p.toolBuf.WriteString(p.buf[:emitLen])
					p.buf = p.buf[emitLen:]
				}
				return events
			}

			// Speculative <tool_call> encountered while inside <think> without a preceding </think>.
			const closeThinkTag = "</think>"
			const openToolTag = "<tool_call>"
			prefix := p.toolBuf.String()
			eIdx := strings.Index(p.buf, endTag)
			tIdx := findValidThinkCloseInTool(prefix, p.buf)
			oIdx := findNestedToolOpenInThink(prefix, p.buf)

			bestIdx := -1
			bestKind := 0 // 1: </tool_call>, 2: </think>, 3: nested <tool_call>
			if eIdx >= 0 {
				bestIdx = eIdx
				bestKind = 1
			}
			if tIdx >= 0 && (bestIdx < 0 || tIdx < bestIdx) {
				bestIdx = tIdx
				bestKind = 2
			}
			if oIdx >= 0 && (bestIdx < 0 || oIdx < bestIdx) {
				bestIdx = oIdx
				bestKind = 3
			}
			switch bestKind {
			case 1:
				p.toolBuf.WriteString(p.buf[:eIdx])
				rawInner := p.toolBuf.String()
				block := strings.TrimSpace(rawInner)
				p.buf = p.buf[eIdx+len(endTag):]
				p.toolBuf.Reset()
				p.toolFromThink = false
				if tc, ok := parseToolCallBlock(block, p.callNum); ok {
					p.callNum++
					p.emittedToolCall = true
					events = append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
					p.state = spStateContent
					p.stripLeadNL = true
					p.implicitThinkClose = true
				} else {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + rawInner + "</tool_call>"})
					p.state = spStateThink
				}
				continue
			case 2:
				// The earlier <tool_call> was just a mention inside thinking; </think> closes thinking normally.
				events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + prefix + p.buf[:tIdx]})
				p.toolBuf.Reset()
				p.toolFromThink = false
				p.buf = p.buf[tIdx+len(closeThinkTag):]
				p.state = spStateContent
				p.stripLeadNL = true
				continue
			case 3:
				// The earlier <tool_call> was a plain mention in thinking; restart speculative capture at the new <tool_call>.
				events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + prefix + p.buf[:oIdx]})
				p.toolBuf.Reset()
				p.buf = p.buf[oIdx+len(openToolTag):]
				continue
			}

			hold := partialTagSuffixLen(p.buf, endTag, closeThinkTag, openToolTag)
			emitLen := len(p.buf) - hold
			if emitLen > 0 {
				p.toolBuf.WriteString(p.buf[:emitLen])
				p.buf = p.buf[emitLen:]
			}
			return events
		}
	}
	return events
}

// Flush drains any remaining held-back bytes at end of generation.
func (p *StreamParser) Flush() []StreamEvent {
	var events []StreamEvent
	switch p.state {
	case spStateThink:
		if p.buf != "" {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf})
			p.buf = ""
		}
	case spStateContent:
		if p.buf != "" {
			txt := p.buf
			if p.stripLeadNL {
				txt = strings.TrimLeft(txt, "\r\n")
			}
			if txt != "" {
				events = append(events, StreamEvent{Kind: StreamEventContent, Text: txt})
			}
			p.buf = ""
		}
	case spStateToolCall:
		p.toolBuf.WriteString(p.buf)
		p.buf = ""
		rawInner := p.toolBuf.String()
		p.toolBuf.Reset()
		if p.toolFromThink {
			p.toolFromThink = false
			// Unclosed <tool_call> seen during thinking: never execute a truncated speculative call;
			// preserve it as reasoning (splitting at any </think> if present).
			full := "<tool_call>" + rawInner
			if idx := strings.Index(full, "</think>"); idx >= 0 {
				if idx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: full[:idx]})
				}
				after := strings.TrimLeft(full[idx+len("</think>"):], "\r\n")
				if after != "" {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: after})
				}
			} else {
				events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: full})
			}
			return events
		}
		rem := strings.TrimSpace(rawInner)
		if rem != "" {
			if tc, ok := parseToolCallBlock(rem, p.callNum); ok {
				p.callNum++
				p.emittedToolCall = true
				events = append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
			} else {
				events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + rem})
			}
		}
	}
	return events
}
