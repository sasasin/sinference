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
	state           spState
	buf             string
	toolBuf         strings.Builder
	callNum         int
	stripLeadNL     bool // strips leading \r\n right after </think>
	emittedToolCall bool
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
			if idx := strings.Index(p.buf, closeTag); idx >= 0 {
				if idx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:idx]})
				}
				p.buf = p.buf[idx+len(closeTag):]
				p.state = spStateContent
				p.stripLeadNL = true
				continue
			}
			hold := partialTagSuffixLen(p.buf, closeTag)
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
			const toolTag = "<tool_call>"
			tIdx := strings.Index(p.buf, thinkTag)
			cIdx := strings.Index(p.buf, toolTag)
			// Find earliest opening tag
			if tIdx >= 0 && (cIdx < 0 || tIdx < cIdx) {
				if tIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:tIdx]})
				}
				p.buf = p.buf[tIdx+len(thinkTag):]
				p.state = spStateThink
				continue
			}
			if cIdx >= 0 {
				if cIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:cIdx]})
				}
				p.buf = p.buf[cIdx+len(toolTag):]
				p.toolBuf.Reset()
				p.state = spStateToolCall
				continue
			}
			hold := partialTagSuffixLen(p.buf, thinkTag, toolTag)
			emitLen := len(p.buf) - hold
			if emitLen > 0 {
				events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:emitLen]})
				p.buf = p.buf[emitLen:]
			}
			return events

		case spStateToolCall:
			const endTag = "</tool_call>"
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
		rem := strings.TrimSpace(p.toolBuf.String())
		p.toolBuf.Reset()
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
