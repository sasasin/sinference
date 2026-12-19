package server

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/sasasin/sinference/internal/tokenizer"
)

func safeUTF8ValidLen(b []byte) int {
	lim := len(b)
	if lim == 0 {
		return 0
	}
	start := lim - 1
	for start >= 0 && start >= lim-3 && !utf8.RuneStart(b[start]) {
		start--
	}
	if start >= 0 && utf8.RuneStart(b[start]) {
		r, sz := utf8.DecodeRune(b[start:lim])
		if r == utf8.RuneError && sz == 1 && !utf8.FullRune(b[start:lim]) {
			return start
		}
	}
	return lim
}

// ToolCall represents a parsed structured tool invocation.
type ToolCall struct {
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
	ArgsJSON  string         `json:"-"`
}

// ParsedOutput splits raw assistant text into reasoning, content, and structured tool calls.
type ParsedOutput struct {
	Reasoning string
	Content   string
	ToolCalls []ToolCall
}

// ParseAssistantOutput extracts <think>...</think> and <tool_call><function=...><parameter=...></tool_call>.
// It delegates to StreamParser so streaming and non-streaming parsing stay identical, including
// fallback extraction when a model emits <tool_call>...</tool_call> without a preceding </think>.
func ParseAssistantOutput(raw string, startedInThink bool) ParsedOutput {
	p := NewStreamParser(startedInThink)
	var reasoningBuf, contentBuf strings.Builder
	var out ParsedOutput
	collect := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				reasoningBuf.WriteString(ev.Text)
			case StreamEventContent:
				contentBuf.WriteString(ev.Text)
			case StreamEventToolCall:
				out.ToolCalls = append(out.ToolCalls, ev.ToolCall)
			}
		}
	}
	collect(p.Feed(raw))
	collect(p.Flush())
	out.Reasoning = strings.TrimSpace(reasoningBuf.String())
	out.Content = strings.TrimSpace(contentBuf.String())
	return out
}

// ParseTokenOutput parses generated token IDs using token-level special-token boundaries,
// so plain BPE text like "</think>" or "<tool_call>" written in prose/code explanations
// never triggers premature thinking closure or fake tool calls.
func ParseTokenOutput(tok *tokenizer.Tokenizer, ids []int32, startedInThink bool) ParsedOutput {
	p := NewStreamParser(startedInThink)
	var reasoningBuf, contentBuf strings.Builder
	var out ParsedOutput
	collect := func(evts []StreamEvent) {
		for _, ev := range evts {
			switch ev.Kind {
			case StreamEventReasoning:
				reasoningBuf.WriteString(ev.Text)
			case StreamEventContent:
				contentBuf.WriteString(ev.Text)
			case StreamEventToolCall:
				out.ToolCalls = append(out.ToolCalls, ev.ToolCall)
			}
		}
	}
	var utf8Pending []byte
	for _, id := range ids {
		utf8Pending = append(utf8Pending, tok.DecodeTokenBytes(id)...)
		if len(utf8Pending) == 0 {
			continue
		}
		if id == tokenizer.TokenThinkEnd || id == tokenizer.TokenToolCallStart || id == tokenizer.TokenToolCallEnd {
			chunk := string(utf8Pending)
			utf8Pending = utf8Pending[:0]
			collect(p.FeedToken(id, chunk))
			continue
		}
		if n := safeUTF8ValidLen(utf8Pending); n > 0 {
			chunk := string(utf8Pending[:n])
			copy(utf8Pending, utf8Pending[n:])
			utf8Pending = utf8Pending[:len(utf8Pending)-n]
			collect(p.FeedToken(id, chunk))
		}
	}
	if len(utf8Pending) > 0 {
		collect(p.FeedToken(-1, string(utf8Pending)))
	}
	collect(p.Flush())
	out.Reasoning = strings.TrimSpace(reasoningBuf.String())
	out.Content = strings.TrimSpace(contentBuf.String())
	return out
}

// isValidToolName validates that a parsed tool name is a plausible ASCII function identifier
// (e.g. "bash", "mcp__playwright__click", "ns.tool-v1") rather than prose placeholders like "…".
func isValidToolName(name string) bool {
	if len(name) == 0 || len(name) > 128 {
		return false
	}
	hasAlnum := false
	for i := 0; i < len(name); i++ {
		c := name[i]
		switch {
		case (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'):
			hasAlnum = true
		case c == '_' || c == '-' || c == '.' || c == ':' || c == '/':
		default:
			return false
		}
	}
	return hasAlnum
}

func parseToolCallBlock(block string, idx int) (ToolCall, bool) {
	block = strings.TrimSpace(block)
	// Format 1: Qwen3.8 XML: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
	if strings.HasPrefix(block, "<function=") {
		after := block[len("<function="):]
		gt := strings.IndexByte(after, '>')
		if gt < 0 {
			return ToolCall{}, false
		}
		name := strings.TrimSpace(after[:gt])
		if !isValidToolName(name) {
			return ToolCall{}, false
		}
		body := after[gt+1:]
		if fEnd := strings.Index(body, "</function>"); fEnd >= 0 {
			body = body[:fEnd]
		}
		args := make(map[string]any)
		for {
			pStart := strings.Index(body, "<parameter=")
			if pStart < 0 {
				break
			}
			pa := body[pStart+len("<parameter="):]
			pgt := strings.IndexByte(pa, '>')
			if pgt < 0 {
				break
			}
			pName := strings.TrimSpace(pa[:pgt])
			pRest := pa[pgt+1:]
			pEnd := strings.Index(pRest, "</parameter>")
			if pEnd < 0 {
				break
			}
			pValRaw := strings.Trim(pRest[:pEnd], "\r\n")
			// Try parsing JSON primitive/object/array; fall back to raw string
			var parsed any
			if err := json.Unmarshal([]byte(pValRaw), &parsed); err == nil {
				args[pName] = parsed
			} else {
				args[pName] = pValRaw
			}
			body = pRest[pEnd+len("</parameter>"):]
		}
		b, _ := json.Marshal(args)
		return ToolCall{
			ID:        fmt.Sprintf("call_%d", idx+1),
			Name:      name,
			Arguments: args,
			ArgsJSON:  string(b),
		}, true
	}

	// Format 2: JSON fallback {"name": ..., "arguments": {...}}
	var j struct {
		Name      string         `json:"name"`
		Arguments map[string]any `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(block), &j); err == nil && isValidToolName(strings.TrimSpace(j.Name)) {
		j.Name = strings.TrimSpace(j.Name)
		if j.Arguments == nil {
			j.Arguments = map[string]any{}
		}
		b, _ := json.Marshal(j.Arguments)
		return ToolCall{
			ID:        fmt.Sprintf("call_%d", idx+1),
			Name:      j.Name,
			Arguments: j.Arguments,
			ArgsJSON:  string(b),
		}, true
	}
	return ToolCall{}, false
}

// PromptSegment is a piece of a rendered ChatML prompt with explicit special-token parsing mode.
// Template control markup uses ParseSpecial=true; untrusted payload text (user/system/tool/assistant text,
// reasoning, and tool arguments) uses ParseSpecial=false so literal control strings like "<|im_end|>",
// "</think>", or "<tool_call>" inside code/logs are tokenized as ordinary BPE text instead of control tokens.
type PromptSegment struct {
	Text         string
	ParseSpecial bool
}

// ChatMessage is a normalized message across OpenAI / Responses / Anthropic endpoints.
type ChatMessage struct {
	Role             string
	Content          string
	Parts            []PromptSegment // optional structured content parts (e.g. text + multimodal image spans)
	ReasoningContent string
	ToolCalls        []ToolCall
	ToolCallID       string
}

// ChatTemplateOptions controls Shard 1 chat_template.jinja extensions such as reasoning_effort.
type ChatTemplateOptions struct {
	ReasoningEffort string // "", "low", "medium", "high", "xhigh"
}

type promptSegmentBuilder struct {
	segs []PromptSegment
}

func (b *promptSegmentBuilder) add(text string, parseSpecial bool) {
	if text == "" {
		return
	}
	if n := len(b.segs); n > 0 && b.segs[n-1].ParseSpecial == parseSpecial {
		b.segs[n-1].Text += text
		return
	}
	b.segs = append(b.segs, PromptSegment{Text: text, ParseSpecial: parseSpecial})
}

func (b *promptSegmentBuilder) addText(text string) {
	b.add(text, false)
}

func (b *promptSegmentBuilder) addSpecial(markup string) {
	b.add(markup, true)
}

func (b *promptSegmentBuilder) addParts(parts []PromptSegment) {
	for _, p := range parts {
		b.add(p.Text, p.ParseSpecial)
	}
}

func joinPromptSegments(segs []PromptSegment) string {
	var sb strings.Builder
	for _, s := range segs {
		sb.WriteString(s.Text)
	}
	return sb.String()
}

// trimPromptSegments trims leading/trailing Unicode whitespace from text segments while preserving special segments.
func trimPromptSegments(parts []PromptSegment) []PromptSegment {
	if len(parts) == 0 {
		return nil
	}
	out := make([]PromptSegment, len(parts))
	copy(out, parts)
	for len(out) > 0 && !out[0].ParseSpecial {
		t := strings.TrimLeftFunc(out[0].Text, unicode.IsSpace)
		if t != "" {
			out[0].Text = t
			break
		}
		out = out[1:]
	}
	for len(out) > 0 && !out[len(out)-1].ParseSpecial {
		t := strings.TrimRightFunc(out[len(out)-1].Text, unicode.IsSpace)
		if t != "" {
			out[len(out)-1].Text = t
			break
		}
		out = out[:len(out)-1]
	}
	return out
}

// EncodePromptSegments tokenizes rendered ChatML segments while only recognizing special tokens
// in template/multimodal control segments.
func EncodePromptSegments(tok *tokenizer.Tokenizer, segs []PromptSegment) []int32 {
	var out []int32
	for _, seg := range segs {
		if seg.Text == "" {
			continue
		}
		out = append(out, tok.Encode(seg.Text, seg.ParseSpecial)...)
	}
	return out
}

type cachedPromptSegment struct {
	text         string
	parseSpecial bool
	ids          []int32
}

// PromptSegmentCache reuses exact tokenized slices for unchanged (Text, ParseSpecial) segments
// across multi-turn requests while keeping memory bounded to the latest request.
type PromptSegmentCache struct {
	mu     sync.Mutex
	tok    *tokenizer.Tokenizer
	prev   []cachedPromptSegment
	byHash map[uint64][]cachedPromptSegment
}

func hashPromptSegment(seg PromptSegment) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	var h uint64 = offset64
	if seg.ParseSpecial {
		h ^= 1
	}
	h *= prime64
	for i := 0; i < len(seg.Text); i++ {
		h ^= uint64(seg.Text[i])
		h *= prime64
	}
	return h
}

// Encode tokenizes segs bit-identically to EncodePromptSegments, reusing cached token slices
// for any segment whose (Text, ParseSpecial) matches the previous request.
func (c *PromptSegmentCache) Encode(tok *tokenizer.Tokenizer, segs []PromptSegment) []int32 {
	if c == nil || tok == nil {
		return EncodePromptSegments(tok, segs)
	}
	c.mu.Lock()
	var prev []cachedPromptSegment
	var byHash map[uint64][]cachedPromptSegment
	if c.tok == tok {
		prev = c.prev
		byHash = c.byHash
	} else {
		c.tok = tok
		c.prev = nil
		c.byHash = nil
	}
	c.mu.Unlock()

	nextSegs := make([]cachedPromptSegment, 0, len(segs))
	nextMap := make(map[uint64][]cachedPromptSegment, len(segs))
	estCap := 0
	for i, seg := range segs {
		if seg.Text == "" {
			continue
		}
		if i < len(prev) && prev[i].parseSpecial == seg.ParseSpecial && prev[i].text == seg.Text {
			estCap += len(prev[i].ids)
		} else {
			estCap += len(seg.Text)/3 + 4
		}
	}
	out := make([]int32, 0, estCap)

	idx := 0
	for _, seg := range segs {
		if seg.Text == "" {
			continue
		}
		var ids []int32
		hit := false
		if idx < len(prev) && prev[idx].parseSpecial == seg.ParseSpecial && prev[idx].text == seg.Text {
			ids = prev[idx].ids
			hit = true
		}
		h := hashPromptSegment(seg)
		if !hit && byHash != nil {
			for _, cand := range byHash[h] {
				if cand.parseSpecial == seg.ParseSpecial && cand.text == seg.Text {
					ids = cand.ids
					hit = true
					break
				}
			}
		}
		if !hit {
			ids = tok.Encode(seg.Text, seg.ParseSpecial)
		}
		out = append(out, ids...)
		entry := cachedPromptSegment{text: seg.Text, parseSpecial: seg.ParseSpecial, ids: ids}
		nextSegs = append(nextSegs, entry)
		dup := false
		for _, ex := range nextMap[h] {
			if ex.parseSpecial == seg.ParseSpecial && ex.text == seg.Text {
				dup = true
				break
			}
		}
		if !dup {
			nextMap[h] = append(nextMap[h], entry)
		}
		idx++
	}

	c.mu.Lock()
	if c.tok == tok {
		c.prev = nextSegs
		c.byHash = nextMap
	}
	c.mu.Unlock()
	return out
}

// RenderChatML formats messages and optional tool definitions using Qwen3.8 ChatML syntax.
func RenderChatML(msgs []ChatMessage, tools []any, enableThinking bool) string {
	return RenderChatMLWithOptions(msgs, tools, enableThinking, ChatTemplateOptions{})
}

// RenderChatMLSegments formats messages and optional tool definitions into segments with explicit
// special-token parsing boundaries.
func RenderChatMLSegments(msgs []ChatMessage, tools []any, enableThinking bool) []PromptSegment {
	return RenderChatMLSegmentsWithOptions(msgs, tools, enableThinking, ChatTemplateOptions{})
}

// RenderChatMLWithOptions implements Shard 1 chat_template.jinja and returns the concatenated string.
func RenderChatMLWithOptions(msgs []ChatMessage, tools []any, enableThinking bool, opts ChatTemplateOptions) string {
	return joinPromptSegments(RenderChatMLSegmentsWithOptions(msgs, tools, enableThinking, opts))
}

// RenderChatMLSegmentsWithOptions implements Shard 1 chat_template.jinja:
//   - Merges leading system/developer messages
//   - Optional reasoning_effort system guidance when enableThinking==true
//   - Tool definitions + <IMPORTANT> XML tool-calling instructions
//   - Historical assistant <think>\n...\n</think>\n\n preservation + historical XML tool_calls
//   - Consecutive role=="tool" messages merged into a single <|im_start|>user\n<tool_response>... turn
//   - Only template control tokens (and multimodal vision tokens in Parts) have ParseSpecial=true
func RenderChatMLSegmentsWithOptions(msgs []ChatMessage, tools []any, enableThinking bool, opts ChatTemplateOptions) []PromptSegment {
	var sysParts []string
	var nonSys []ChatMessage
	for _, m := range msgs {
		if m.Role == "system" || m.Role == "developer" {
			content := m.Content
			if content == "" && len(m.Parts) > 0 {
				content = joinPromptSegments(m.Parts)
			}
			if t := strings.TrimSpace(content); t != "" {
				sysParts = append(sysParts, t)
			}
		} else {
			nonSys = append(nonSys, m)
		}
	}
	mergedSys := strings.Join(sysParts, "\n")

	var reasoningInstr string
	if enableThinking && opts.ReasoningEffort != "" {
		eff := strings.ToLower(strings.TrimSpace(opts.ReasoningEffort))
		if eff == "high" {
			eff = "xhigh"
		}
		switch eff {
		case "xhigh":
			reasoningInstr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
		case "low":
			reasoningInstr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
		}
	}

	var b promptSegmentBuilder
	if len(tools) > 0 {
		b.addSpecial("<|im_start|>")
		b.addText("system\n")
		if reasoningInstr != "" {
			b.addText(reasoningInstr)
			b.addText("\n\n")
		}
		b.addText("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, tool := range tools {
			tb, _ := json.Marshal(tool)
			b.addText("\n")
			b.addText(string(tb))
		}
		b.addText("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n")
		b.addSpecial("<tool_call>")
		b.addText("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n")
		b.addSpecial("</tool_call>")
		b.addText("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ")
		b.addSpecial("<tool_call>")
		b.addSpecial("</tool_call>")
		b.addText(" XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
		if mergedSys != "" {
			b.addText("\n\n")
			b.addText(mergedSys)
		}
		b.addSpecial("<|im_end|>")
		b.addText("\n")
	} else if mergedSys != "" || reasoningInstr != "" {
		b.addSpecial("<|im_start|>")
		b.addText("system\n")
		if reasoningInstr != "" {
			b.addText(reasoningInstr)
			if mergedSys != "" {
				b.addText("\n\n")
			}
		}
		b.addText(mergedSys)
		b.addSpecial("<|im_end|>")
		b.addText("\n")
	}

	for i := 0; i < len(nonSys); i++ {
		m := nonSys[i]
		role := m.Role
		if role == "tool" {
			// Match Shard 1 chat_template.jinja lines 159-170: merge consecutive tool responses into ONE user turn!
			if i == 0 || nonSys[i-1].Role != "tool" {
				b.addSpecial("<|im_start|>")
				b.addText("user")
			}
			b.addText("\n")
			b.addSpecial("<tool_response>")
			b.addText("\n")
			if len(m.Parts) > 0 {
				b.addParts(trimPromptSegments(m.Parts))
			} else {
				b.addText(strings.TrimSpace(m.Content))
			}
			b.addText("\n")
			b.addSpecial("</tool_response>")
			if i == len(nonSys)-1 || nonSys[i+1].Role != "tool" {
				b.addSpecial("<|im_end|>")
				b.addText("\n")
			}
			continue
		}
		if role == "assistant" {
			// Match Shard 1 chat_template.jinja line 120: preserve <think>\n...\n</think>\n\n so multi-turn prefix cache matches!
			b.addSpecial("<|im_start|>")
			b.addText("assistant\n")
			b.addSpecial("<think>")
			b.addText("\n")
			if rc := strings.TrimSpace(m.ReasoningContent); rc != "" {
				b.addText(rc)
			}
			b.addText("\n")
			b.addSpecial("</think>")
			b.addText("\n\n")
			contentTrim := strings.TrimSpace(m.Content)
			if contentTrim == "" && len(m.Parts) > 0 {
				trimmedParts := trimPromptSegments(m.Parts)
				contentTrim = strings.TrimSpace(joinPromptSegments(trimmedParts))
				b.addParts(trimmedParts)
			} else {
				b.addText(contentTrim)
			}
			// Match Shard 1 lines 124-157: serialize historical tool_calls as Qwen3.8 XML
			for ti, tc := range m.ToolCalls {
				if ti == 0 {
					if contentTrim != "" {
						b.addText("\n\n")
					}
				} else {
					b.addText("\n")
				}
				b.addSpecial("<tool_call>")
				b.addText("\n<function=")
				b.addText(tc.Name)
				b.addText(">\n")
				if len(tc.Arguments) > 0 {
					keys := make([]string, 0, len(tc.Arguments))
					for k := range tc.Arguments {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					for _, k := range keys {
						v := tc.Arguments[k]
						b.addText("<parameter=")
						b.addText(k)
						b.addText(">\n")
						if s, ok := v.(string); ok {
							b.addText(s)
						} else {
							ab, _ := json.Marshal(v)
							b.addText(string(ab))
						}
						b.addText("\n</parameter>\n")
					}
				}
				b.addText("</function>\n")
				b.addSpecial("</tool_call>")
			}
			b.addSpecial("<|im_end|>")
			b.addText("\n")
			continue
		}
		b.addSpecial("<|im_start|>")
		b.addText(role)
		b.addText("\n")
		if len(m.Parts) > 0 {
			b.addParts(m.Parts)
		} else {
			b.addText(m.Content)
		}
		b.addSpecial("<|im_end|>")
		b.addText("\n")
	}

	b.addSpecial("<|im_start|>")
	b.addText("assistant\n")
	if enableThinking {
		b.addSpecial("<think>")
		b.addText("\n")
	} else {
		b.addSpecial("<think>")
		b.addText("\n\n")
		b.addSpecial("</think>")
		b.addText("\n\n")
	}
	return b.segs
}
