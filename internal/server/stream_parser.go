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
				p.toolHeaderOK = false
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
			// Qwen3.8 thinking occurs at most once at turn start; never re-enter spStateThink
			// when prose/code in content literally mentions "<think>".
			const closeThinkTag = "</think>"
			const toolTag = "<tool_call>"
			cIdx := strings.Index(p.buf, toolTag)
			ctIdx := -1
			if p.implicitThinkClose {
				ctIdx = strings.Index(p.buf, closeThinkTag)
			}
			if cIdx >= 0 && (ctIdx < 0 || cIdx < ctIdx) {
				if cIdx > 0 {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:cIdx]})
				}
				p.buf = p.buf[cIdx+len(toolTag):]
				p.toolBuf.Reset()
				p.toolFromThink = false
				p.toolHeaderOK = false
				p.state = spStateToolCall
				continue
			}
			if ctIdx >= 0 {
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
				hold = partialTagSuffixLen(p.buf, toolTag, closeThinkTag)
			} else {
				hold = partialTagSuffixLen(p.buf, toolTag)
			}
			emitLen := len(p.buf) - hold
			if emitLen > 0 {
				events = append(events, StreamEvent{Kind: StreamEventContent, Text: p.buf[:emitLen]})
				p.buf = p.buf[emitLen:]
			}
			return events

		case spStateToolCall:
			// Early exit if the text after <tool_call> cannot possibly start a structured
			// XML (<function=...) or JSON ({...) tool call — e.g. prose/Markdown mentions like
			// "`<tool_call>` によるツール呼び出し" — so streaming never stalls waiting for </tool_call>.
			if !p.toolHeaderOK {
				candidate := p.toolBuf.String() + p.buf
				trimmed := strings.TrimLeft(candidate, " \t\r\n")
				if trimmed != "" {
					const xmlPrefix = "<function="
					if strings.HasPrefix(trimmed, xmlPrefix) || trimmed[0] == '{' {
						p.toolHeaderOK = true
					} else if !strings.HasPrefix(xmlPrefix, trimmed) {
						if p.toolFromThink {
							events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>"})
							p.toolFromThink = false
							p.state = spStateThink
						} else {
							events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>"})
							p.state = spStateContent
						}
						p.toolBuf.Reset()
						p.buf = candidate
						continue
					}
				}
			}

			const endTag = "</tool_call>"
			if !p.toolFromThink {
				if idx := strings.Index(p.buf, endTag); idx >= 0 {
					p.toolBuf.WriteString(p.buf[:idx])
					rawInner := p.toolBuf.String()
					p.buf = p.buf[idx+len(endTag):]
					block := strings.TrimSpace(rawInner)
					p.toolBuf.Reset()
					p.toolHeaderOK = false
					if tc, ok := parseToolCallBlock(block, p.callNum); ok {
						p.callNum++
						p.emittedToolCall = true
						events = append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
						p.stripLeadNL = true
					} else {
						events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + rawInner + "</tool_call>"})
					}
					p.state = spStateContent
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
			eIdx := strings.Index(p.buf, endTag)
			tIdx := -1
			if strings.Contains(p.buf, closeThinkTag) {
				tIdx = findValidThinkCloseInTool(p.toolBuf.String(), p.buf)
			}

			if eIdx >= 0 && (tIdx < 0 || eIdx < tIdx) {
				p.toolBuf.WriteString(p.buf[:eIdx])
				rawInner := p.toolBuf.String()
				block := strings.TrimSpace(rawInner)
				p.buf = p.buf[eIdx+len(endTag):]
				p.toolBuf.Reset()
				p.toolFromThink = false
				p.toolHeaderOK = false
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
			}
			if tIdx >= 0 {
				// The earlier <tool_call> was just a mention inside thinking; </think> closes thinking normally.
				events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + p.toolBuf.String() + p.buf[:tIdx]})
				p.toolBuf.Reset()
				p.toolFromThink = false
				p.toolHeaderOK = false
				p.buf = p.buf[tIdx+len(closeThinkTag):]
				p.state = spStateContent
				p.stripLeadNL = true
				continue
			}

			hold := partialTagSuffixLen(p.buf, endTag, closeThinkTag)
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

// feedPlainTokenText processes text from a non-control BPE token (or trailing UTF-8 prefix before a control token)
// without interpreting plain text substrings like "</think>" or "<tool_call>" as control tags.
func (p *StreamParser) feedPlainTokenText(text string) []StreamEvent {
	if text == "" {
		return nil
	}
	var events []StreamEvent
	switch p.state {
	case spStateThink:
		events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: text})
	case spStateContent:
		if p.stripLeadNL {
			trimmed := strings.TrimLeft(text, "\r\n")
			if trimmed == "" {
				return nil
			}
			text = trimmed
			p.stripLeadNL = false
		}
		events = append(events, StreamEvent{Kind: StreamEventContent, Text: text})
	case spStateToolCall:
		p.toolBuf.WriteString(text)
		if !p.toolHeaderOK {
			raw := p.toolBuf.String()
			trimmed := strings.TrimLeft(raw, " \t\r\n")
			if trimmed != "" {
				const xmlPrefix = "<function="
				if strings.HasPrefix(trimmed, xmlPrefix) || trimmed[0] == '{' {
					p.toolHeaderOK = true
				} else if !strings.HasPrefix(xmlPrefix, trimmed) {
					p.toolBuf.Reset()
					if p.toolFromThink {
						p.toolFromThink = false
						p.state = spStateThink
						events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + raw})
					} else {
						p.state = spStateContent
						events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + raw})
					}
				}
			}
		}
	}
	return events
}

// FeedToken ingests a single decoded token (ID + UTF-8 text) from the engine when StopStrings is empty.
// Control transitions (</think>, <tool_call>, </tool_call>) are driven strictly by Qwen special token IDs,
// so ordinary BPE text mentioning "</think>", "<think>", or "<tool_call>" inside prose/code never misfires.
func (p *StreamParser) FeedToken(tok int32, text string) []StreamEvent {
	var events []StreamEvent
	switch tok {
	case tokenizer.TokenThinkEnd:
		if prefix := strings.TrimSuffix(text, "</think>"); prefix != "" && prefix != text {
			events = append(events, p.feedPlainTokenText(prefix)...)
		}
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

	case tokenizer.TokenToolCallStart:
		if prefix := strings.TrimSuffix(text, "<tool_call>"); prefix != "" && prefix != text {
			events = append(events, p.feedPlainTokenText(prefix)...)
		}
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
			if !p.toolHeaderOK {
				raw := p.toolBuf.String()
				p.toolBuf.Reset()
				if p.toolFromThink {
					events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + raw})
				} else {
					events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + raw})
				}
			} else {
				events = append(events, p.feedPlainTokenText("<tool_call>")...)
			}
		}
		return events

	case tokenizer.TokenToolCallEnd:
		if prefix := strings.TrimSuffix(text, "</tool_call>"); prefix != "" && prefix != text {
			events = append(events, p.feedPlainTokenText(prefix)...)
		}
		if p.state != spStateToolCall {
			events = append(events, p.feedPlainTokenText("</tool_call>")...)
			return events
		}
		rawInner := p.toolBuf.String()
		p.toolBuf.Reset()
		wasFromThink := p.toolFromThink
		p.toolFromThink = false
		p.toolHeaderOK = false
		if tc, ok := parseToolCallBlock(strings.TrimSpace(rawInner), p.callNum); ok {
			p.callNum++
			p.emittedToolCall = true
			events = append(events, StreamEvent{Kind: StreamEventToolCall, ToolCall: tc})
			p.state = spStateContent
			p.stripLeadNL = true
			if wasFromThink {
				p.implicitThinkClose = true
			}
		} else if wasFromThink {
			events = append(events, StreamEvent{Kind: StreamEventReasoning, Text: "<tool_call>" + rawInner + "</tool_call>"})
			p.state = spStateThink
		} else {
			events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + rawInner + "</tool_call>"})
			p.state = spStateContent
		}
		return events
	}

	return p.feedPlainTokenText(text)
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
		p.toolHeaderOK = false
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
				return events
			}
		}
		events = append(events, StreamEvent{Kind: StreamEventContent, Text: "<tool_call>" + rawInner})
	}
	return events
}
