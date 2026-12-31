package server

import (
	"strings"

	"github.com/sasasin/sinference/internal/tokenizer"
)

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
	toolHeaderOK       bool // true once the buffered <tool_call> payload starts with "<function=" or "{"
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
		lim := min(len(tag)-1, len(s))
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

// Feed ingests the next UTF-8 text chunk and returns all complete events ready to stream.
func (p *StreamParser) Feed(chunk string) []StreamEvent {
	if chunk == "" {
		return nil
	}
	p.buf += chunk
	var events []StreamEvent
	for len(p.buf) > 0 {
		var evts []StreamEvent
		var cont bool
		switch p.state {
		case spStateThink:
			evts, cont = p.feedThink()
		case spStateContent:
			evts, cont = p.feedContent()
		case spStateToolCall:
			evts, cont = p.feedToolCall()
		}
		events = append(events, evts...)
		if !cont {
			return events
		}
	}
	return events
}

func (p *StreamParser) feedThink() ([]StreamEvent, bool) {
	const closeTag = "</think>"
	const toolTag = "<tool_call>"
	tIdx := strings.Index(p.buf, closeTag)
	cIdx := strings.Index(p.buf, toolTag)
	var events []StreamEvent
	if tIdx >= 0 && (cIdx < 0 || tIdx < cIdx) {
		if tIdx > 0 {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:tIdx]})
		}
		p.buf = p.buf[tIdx+len(closeTag):]
		p.state = spStateContent
		p.stripLeadNL = true
		return events, true
	}
	if cIdx >= 0 {
		if cIdx > 0 {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:cIdx]})
		}
		p.buf = p.buf[cIdx+len(toolTag):]
		p.toolBuf.Reset()
		p.toolFromThink = true
		p.toolHeaderOK = false
		p.state = spStateToolCall
		return events, true
	}
	hold := partialTagSuffixLen(p.buf, closeTag, toolTag)
	if emitLen := len(p.buf) - hold; emitLen > 0 {
		events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: p.buf[:emitLen]})
		p.buf = p.buf[emitLen:]
	}
	return events, false
}

func (p *StreamParser) feedContent() ([]StreamEvent, bool) {
	if p.stripLeadNL {
		trimmed := strings.TrimLeft(p.buf, "\r\n")
		if trimmed == "" {
			p.buf = ""
			return nil, false
		}
		p.buf = trimmed
		p.stripLeadNL = false
	}
	const closeThinkTag = "</think>"
	const toolTag = "<tool_call>"
	cIdx := strings.Index(p.buf, toolTag)
	ctIdx := -1
	if p.implicitThinkClose {
		ctIdx = strings.Index(p.buf, closeThinkTag)
	}
	var events []StreamEvent
	if cIdx >= 0 && (ctIdx < 0 || cIdx < ctIdx) {
		if cIdx > 0 {
			events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:cIdx]})
		}
		p.buf = p.buf[cIdx+len(toolTag):]
		p.toolBuf.Reset()
		p.toolFromThink = false
		p.toolHeaderOK = false
		p.state = spStateToolCall
		return events, true
	}
	if ctIdx >= 0 {
		if ctIdx > 0 {
			events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:ctIdx]})
		}
		p.buf = p.buf[ctIdx+len(closeThinkTag):]
		p.implicitThinkClose = false
		p.stripLeadNL = true
		return events, true
	}
	hold := partialTagSuffixLen(p.buf, toolTag)
	if p.implicitThinkClose {
		hold = partialTagSuffixLen(p.buf, toolTag, closeThinkTag)
	}
	if emitLen := len(p.buf) - hold; emitLen > 0 {
		events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:emitLen]})
		p.buf = p.buf[emitLen:]
	}
	return events, false
}

func (p *StreamParser) checkToolHeader() ([]StreamEvent, bool) {
	if p.toolHeaderOK {
		return nil, false
	}
	candidate := p.toolBuf.String() + p.buf
	trimmed := strings.TrimLeft(candidate, " \t\r\n")
	if trimmed == "" {
		return nil, false
	}
	const xmlPrefix = "<function="
	if strings.HasPrefix(trimmed, xmlPrefix) || trimmed[0] == '{' {
		p.toolHeaderOK = true
		return nil, false
	}
	if strings.HasPrefix(xmlPrefix, trimmed) {
		return nil, false
	}
	p.toolBuf.Reset()
	p.buf = candidate
	if p.toolFromThink {
		p.toolFromThink = false
		p.state = spStateThink
		return []StreamEvent{{Kind: StreamEventReasoning, Text: "<tool_call>"}}, true
	}
	p.state = spStateContent
	return []StreamEvent{{Kind: StreamEventContent, Text: "<tool_call>"}}, true
}

func (p *StreamParser) feedToolCall() ([]StreamEvent, bool) {
	if evts, reset := p.checkToolHeader(); reset {
		return evts, true
	}
	if !p.toolFromThink {
		return p.feedToolCallStandard()
	}
	return p.feedToolCallFromThink()
}

func (p *StreamParser) feedToolCallStandard() ([]StreamEvent, bool) {
	const endTag = "</tool_call>"
	if idx := strings.Index(p.buf, endTag); idx >= 0 {
		p.toolBuf.WriteString(p.buf[:idx])
		rawInner := p.toolBuf.String()
		p.buf = p.buf[idx+len(endTag):]
		p.toolBuf.Reset()
		p.toolHeaderOK = false
		p.state = spStateContent
		if tc, ok := parseToolCallBlock(strings.TrimSpace(rawInner), p.callNum); ok {
			p.callNum++
			p.emittedToolCall = true
			p.stripLeadNL = true
			return []StreamEvent{{Kind: StreamEventToolCall, ToolCall: tc}}, true
		}
		return []StreamEvent{{Kind: StreamEventContent, Text: "<tool_call>" + rawInner + "</tool_call>"}}, true
	}
	hold := partialTagSuffixLen(p.buf, endTag)
	if emitLen := len(p.buf) - hold; emitLen > 0 {
		p.toolBuf.WriteString(p.buf[:emitLen])
		p.buf = p.buf[emitLen:]
	}
	return nil, false
}

func (p *StreamParser) feedToolCallFromThink() ([]StreamEvent, bool) {
	const endTag = "</tool_call>"
	const closeThinkTag = "</think>"
	eIdx := strings.Index(p.buf, endTag)
	tIdx := -1
	if strings.Contains(p.buf, closeThinkTag) {
		tIdx = findValidThinkCloseInTool(p.toolBuf.String(), p.buf)
	}
	if eIdx >= 0 && (tIdx < 0 || eIdx < tIdx) {
		p.toolBuf.WriteString(p.buf[:eIdx])
		rawInner := p.toolBuf.String()
		p.buf = p.buf[eIdx+len(endTag):]
		p.toolBuf.Reset()
		p.toolFromThink = false
		p.toolHeaderOK = false
		if tc, ok := parseToolCallBlock(strings.TrimSpace(rawInner), p.callNum); ok {
			p.callNum++
			p.emittedToolCall = true
			p.state = spStateContent
			p.stripLeadNL = true
			p.implicitThinkClose = true
			return []StreamEvent{{Kind: StreamEventToolCall, ToolCall: tc}}, true
		}
		p.state = spStateThink
		return []StreamEvent{{Kind: StreamEventReasoning, Text: "<tool_call>" + rawInner + "</tool_call>"}}, true
	}
	if tIdx >= 0 {
		text := "<tool_call>" + p.toolBuf.String() + p.buf[:tIdx]
		p.toolBuf.Reset()
		p.toolFromThink = false
		p.toolHeaderOK = false
		p.buf = p.buf[tIdx+len(closeThinkTag):]
		p.state = spStateContent
		p.stripLeadNL = true
		return []StreamEvent{{Kind: StreamEventReasoning, Text: text}}, true
	}
	hold := partialTagSuffixLen(p.buf, endTag, closeThinkTag)
	if emitLen := len(p.buf) - hold; emitLen > 0 {
		p.toolBuf.WriteString(p.buf[:emitLen])
		p.buf = p.buf[emitLen:]
	}
	return nil, false
}

func (p *StreamParser) checkPlainToolHeader() []StreamEvent {
	if p.toolHeaderOK {
		return nil
	}
	raw := p.toolBuf.String()
	trimmed := strings.TrimLeft(raw, " \t\r\n")
	if trimmed == "" {
		return nil
	}
	const xmlPrefix = "<function="
	if strings.HasPrefix(trimmed, xmlPrefix) || trimmed[0] == '{' {
		p.toolHeaderOK = true
		return nil
	}
	if strings.HasPrefix(xmlPrefix, trimmed) {
		return nil
	}
	p.toolBuf.Reset()
	if p.toolFromThink {
		p.toolFromThink = false
		p.state = spStateThink
		return []StreamEvent{{Kind: StreamEventReasoning, Text: "<tool_call>" + raw}}
	}
	p.state = spStateContent
	return []StreamEvent{{Kind: StreamEventContent, Text: "<tool_call>" + raw}}
}

// feedPlainTokenText processes text from a non-control BPE token (or trailing UTF-8 prefix before a control token)
// without interpreting plain text substrings like "</think>" or "<tool_call>" as control tags.
func (p *StreamParser) feedPlainTokenText(text string) []StreamEvent {
	if text == "" {
		return nil
	}
	switch p.state {
	case spStateThink:
		return []StreamEvent{{Kind: StreamEventReasoning, Text: text}}
	case spStateContent:
		if p.stripLeadNL {
			trimmed := strings.TrimLeft(text, "\r\n")
			if trimmed == "" {
				return nil
			}
			text = trimmed
			p.stripLeadNL = false
		}
		return []StreamEvent{{Kind: StreamEventContent, Text: text}}
	case spStateToolCall:
		p.toolBuf.WriteString(text)
		return p.checkPlainToolHeader()
	}
	return nil
}

func (p *StreamParser) plainControlPrefix(text, tag string) []StreamEvent {
	if prefix := strings.TrimSuffix(text, tag); prefix != "" && prefix != text {
		return p.feedPlainTokenText(prefix)
	}
	return nil
}

func (p *StreamParser) feedTokenThinkEnd(text string) []StreamEvent {
	events := p.plainControlPrefix(text, "</think>")
	switch p.state {
	case spStateThink:
		p.state = spStateContent
		p.stripLeadNL = true
	case spStateToolCall:
		if p.toolFromThink && !inOpenParameter(p.toolBuf.String()) {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + p.toolBuf.String()})
			p.toolBuf.Reset()
			p.toolFromThink = false
			p.toolHeaderOK = false
			p.state = spStateContent
			p.stripLeadNL = true
		} else {
			events = append(events, p.feedPlainTokenText("</think>")...)
		}
	case spStateContent:
		if p.implicitThinkClose {
			p.implicitThinkClose = false
			p.stripLeadNL = true
		} else {
			events = append(events, p.feedPlainTokenText("</think>")...)
		}
	}
	return events
}

func (p *StreamParser) feedTokenToolCallStart(text string) []StreamEvent {
	events := p.plainControlPrefix(text, "<tool_call>")
	switch p.state {
	case spStateThink:
		p.toolBuf.Reset()
		p.toolFromThink = true
		p.toolHeaderOK = false
		p.state = spStateToolCall
	case spStateContent:
		p.stripLeadNL = false
		p.toolBuf.Reset()
		p.toolFromThink = false
		p.toolHeaderOK = false
		p.state = spStateToolCall
	case spStateToolCall:
		if p.toolHeaderOK {
			events = append(events, p.feedPlainTokenText("<tool_call>")...)
			break
		}
		raw := p.toolBuf.String()
		p.toolBuf.Reset()
		kind := StreamEventContent
		if p.toolFromThink {
			kind = StreamEventReasoning
		}
		events = append(events, StreamEvent{Kind: kind, Text: "<tool_call>" + raw})
	}
	return events
}

func (p *StreamParser) feedTokenToolCallEnd(text string) []StreamEvent {
	events := p.plainControlPrefix(text, "</tool_call>")
	if p.state != spStateToolCall {
		return append(events, p.feedPlainTokenText("</tool_call>")...)
	}
	rawInner := p.toolBuf.String()
	p.toolBuf.Reset()
	wasFromThink := p.toolFromThink
	p.toolFromThink = false
	p.toolHeaderOK = false
	if tc, ok := parseToolCallBlock(strings.TrimSpace(rawInner), p.callNum); ok {
		p.callNum++
		p.emittedToolCall = true
		p.state = spStateContent
		p.stripLeadNL = true
		if wasFromThink {
			p.implicitThinkClose = true
		}
		return append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
	}
	if wasFromThink {
		p.state = spStateThink
		return append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + rawInner + "</tool_call>"})
	}
	p.state = spStateContent
	return append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + rawInner + "</tool_call>"})
}

// FeedToken ingests a single decoded token (ID + UTF-8 text) from the engine when StopStrings is empty.
func (p *StreamParser) FeedToken(tok int32, text string) []StreamEvent {
	switch tok {
	case tokenizer.TokenThinkEnd:
		return p.feedTokenThinkEnd(text)
	case tokenizer.TokenToolCallStart:
		return p.feedTokenToolCallStart(text)
	case tokenizer.TokenToolCallEnd:
		return p.feedTokenToolCallEnd(text)
	default:
		return p.feedPlainTokenText(text)
	}
}

func (p *StreamParser) flushToolCall() []StreamEvent {
	p.toolBuf.WriteString(p.buf)
	p.buf = ""
	rawInner := p.toolBuf.String()
	p.toolBuf.Reset()
	p.toolHeaderOK = false
	if p.toolFromThink {
		p.toolFromThink = false
		full := "<tool_call>" + rawInner
		idx := strings.Index(full, "</think>")
		if idx < 0 {
			return []StreamEvent{{Kind: StreamEventReasoning, Text: full}}
		}
		var events []StreamEvent
		if idx > 0 {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: full[:idx]})
		}
		if after := strings.TrimLeft(full[idx+len("</think>"):], "\r\n"); after != "" {
			events = append(events, StreamEvent{Kind: StreamEventContent, Text: after})
		}
		return events
	}
	if rem := strings.TrimSpace(rawInner); rem != "" {
		if tc, ok := parseToolCallBlock(rem, p.callNum); ok {
			p.callNum++
			p.emittedToolCall = true
			return []StreamEvent{{Kind: StreamEventToolCall, ToolCall: tc}}
		}
	}
	return []StreamEvent{{Kind: StreamEventContent, Text: "<tool_call>" + rawInner}}
}

// Flush drains any remaining held-back bytes at end of generation.
func (p *StreamParser) Flush() []StreamEvent {
	switch p.state {
	case spStateThink:
		if p.buf == "" {
			return nil
		}
		txt := p.buf
		p.buf = ""
		return []StreamEvent{{Kind: StreamEventReasoning, Text: txt}}
	case spStateContent:
		if p.buf == "" {
			return nil
		}
		txt := p.buf
		if p.stripLeadNL {
			txt = strings.TrimLeft(txt, "\r\n")
		}
		p.buf = ""
		if txt == "" {
			return nil
		}
		return []StreamEvent{{Kind: StreamEventContent, Text: txt}}
	case spStateToolCall:
		return p.flushToolCall()
	}
	return nil
}
