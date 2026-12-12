package server

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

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
func ParseAssistantOutput(raw string, startedInThink bool) ParsedOutput {
	var out ParsedOutput
	rest := raw

	if startedInThink {
		if idx := strings.Index(rest, "</think>"); idx >= 0 {
			out.Reasoning = strings.TrimSpace(rest[:idx])
			rest = strings.TrimLeft(rest[idx+len("</think>"):], "\r\n")
		} else {
			out.Reasoning = strings.TrimSpace(rest)
			return out
		}
	} else if sIdx := strings.Index(rest, "<think>"); sIdx >= 0 {
		before := rest[:sIdx]
		after := rest[sIdx+len("<think>"):]
		if eIdx := strings.Index(after, "</think>"); eIdx >= 0 {
			out.Reasoning = strings.TrimSpace(after[:eIdx])
			rest = strings.TrimLeft(before+after[eIdx+len("</think>"):], "\r\n")
		}
	}

	// Extract all <tool_call>...</tool_call> blocks
	var contentBuf strings.Builder
	callNum := 0
	for {
		sIdx := strings.Index(rest, "<tool_call>")
		if sIdx < 0 {
			contentBuf.WriteString(rest)
			break
		}
		contentBuf.WriteString(rest[:sIdx])
		after := rest[sIdx+len("<tool_call>"):]
		eIdx := strings.Index(after, "</tool_call>")
		if eIdx < 0 {
			contentBuf.WriteString(rest[sIdx:])
			break
		}
		block := strings.TrimSpace(after[:eIdx])
		rest = after[eIdx+len("</tool_call>"):]
		if tc, ok := parseToolCallBlock(block, callNum); ok {
			callNum++
			out.ToolCalls = append(out.ToolCalls, tc)
		}
	}

	out.Content = strings.TrimSpace(contentBuf.String())
	return out
}

func parseToolCallBlock(block string, idx int) (ToolCall, bool) {
	// Format 1: Qwen3.8 XML: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
	fStart := strings.Index(block, "<function=")
	if fStart >= 0 {
		after := block[fStart+len("<function="):]
		gt := strings.IndexByte(after, '>')
		if gt < 0 {
			return ToolCall{}, false
		}
		name := strings.TrimSpace(after[:gt])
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
	if err := json.Unmarshal([]byte(block), &j); err == nil && j.Name != "" {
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

// ChatMessage is a normalized message across OpenAI / Responses / Anthropic endpoints.
type ChatMessage struct {
	Role             string
	Content          string
	ReasoningContent string
	ToolCalls        []ToolCall
	ToolCallID       string
}

// ChatTemplateOptions controls Shard 1 chat_template.jinja extensions such as reasoning_effort.
type ChatTemplateOptions struct {
	ReasoningEffort string // "", "low", "medium", "high", "xhigh"
}

// RenderChatML formats messages and optional tool definitions using Qwen3.8 ChatML syntax.
func RenderChatML(msgs []ChatMessage, tools []any, enableThinking bool) string {
	return RenderChatMLWithOptions(msgs, tools, enableThinking, ChatTemplateOptions{})
}

// RenderChatMLWithOptions implements Shard 1 chat_template.jinja:
//   - Merges leading system/developer messages
//   - Optional reasoning_effort system guidance when enableThinking==true
//   - Tool definitions + <IMPORTANT> XML tool-calling instructions
//   - Historical assistant <think>\n...\n</think>\n\n preservation + historical XML tool_calls
//   - Consecutive role=="tool" messages merged into a single <|im_start|>user\n<tool_response>... turn
func RenderChatMLWithOptions(msgs []ChatMessage, tools []any, enableThinking bool, opts ChatTemplateOptions) string {
	var sysParts []string
	var nonSys []ChatMessage
	for _, m := range msgs {
		if m.Role == "system" || m.Role == "developer" {
			if t := strings.TrimSpace(m.Content); t != "" {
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

	var sb strings.Builder
	if len(tools) > 0 {
		sb.WriteString("<|im_start|>system\n")
		if reasoningInstr != "" {
			sb.WriteString(reasoningInstr)
			sb.WriteString("\n\n")
		}
		sb.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, tool := range tools {
			b, _ := json.Marshal(tool)
			sb.WriteByte('\n')
			sb.Write(b)
		}
		sb.WriteString("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
		if mergedSys != "" {
			sb.WriteString("\n\n")
			sb.WriteString(mergedSys)
		}
		sb.WriteString("<|im_end|>\n")
	} else if mergedSys != "" || reasoningInstr != "" {
		sb.WriteString("<|im_start|>system\n")
		if reasoningInstr != "" {
			sb.WriteString(reasoningInstr)
			if mergedSys != "" {
				sb.WriteString("\n\n")
			}
		}
		sb.WriteString(mergedSys)
		sb.WriteString("<|im_end|>\n")
	}

	for i := 0; i < len(nonSys); i++ {
		m := nonSys[i]
		role := m.Role
		if role == "tool" {
			// Match Shard 1 chat_template.jinja lines 159-170: merge consecutive tool responses into ONE user turn!
			if i == 0 || nonSys[i-1].Role != "tool" {
				sb.WriteString("<|im_start|>user")
			}
			sb.WriteString("\n<tool_response>\n")
			sb.WriteString(strings.TrimSpace(m.Content))
			sb.WriteString("\n</tool_response>")
			if i == len(nonSys)-1 || nonSys[i+1].Role != "tool" {
				sb.WriteString("<|im_end|>\n")
			}
			continue
		}
		if role == "assistant" {
			// Match Shard 1 chat_template.jinja line 120: preserve <think>\n...\n</think>\n\n so multi-turn prefix cache matches!
			sb.WriteString("<|im_start|>assistant\n<think>\n")
			if rc := strings.TrimSpace(m.ReasoningContent); rc != "" {
				sb.WriteString(rc)
			}
			sb.WriteString("\n</think>\n\n")
			contentTrim := strings.TrimSpace(m.Content)
			sb.WriteString(contentTrim)
			// Match Shard 1 lines 124-157: serialize historical tool_calls as Qwen3.8 XML
			for ti, tc := range m.ToolCalls {
				if ti == 0 {
					if contentTrim != "" {
						sb.WriteString("\n\n<tool_call>\n<function=")
					} else {
						sb.WriteString("<tool_call>\n<function=")
					}
				} else {
					sb.WriteString("\n<tool_call>\n<function=")
				}
				sb.WriteString(tc.Name)
				sb.WriteString(">\n")
				if len(tc.Arguments) > 0 {
					keys := make([]string, 0, len(tc.Arguments))
					for k := range tc.Arguments {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					for _, k := range keys {
						v := tc.Arguments[k]
						sb.WriteString("<parameter=")
						sb.WriteString(k)
						sb.WriteString(">\n")
						if s, ok := v.(string); ok {
							sb.WriteString(s)
						} else {
							b, _ := json.Marshal(v)
							sb.Write(b)
						}
						sb.WriteString("\n</parameter>\n")
					}
				}
				sb.WriteString("</function>\n</tool_call>")
			}
			sb.WriteString("<|im_end|>\n")
			continue
		}
		sb.WriteString("<|im_start|>")
		sb.WriteString(role)
		sb.WriteByte('\n')
		sb.WriteString(m.Content)
		sb.WriteString("<|im_end|>\n")
	}

	sb.WriteString("<|im_start|>assistant\n")
	if enableThinking {
		sb.WriteString("<think>\n")
	} else {
		sb.WriteString("<think>\n\n</think>\n\n")
	}
	return sb.String()
}
