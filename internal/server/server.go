package server

import (
	"time"

	"github.com/sasasin/sinference-core/chat"
	"github.com/sasasin/sinference-core/chat/qwen"
	"github.com/sasasin/sinference-core/elastic"
	coresrv "github.com/sasasin/sinference-core/server"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/lifecycle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/vision"
)

const ModelID = "Qwen3.8-Flash-Next-UD-IQ2_XS"

// Options configures HTTP server request admission, queueing, and payload limits.
type Options struct {
	MaxQueue      int
	QueueTimeout  time.Duration
	RetryAfterSec int
	MaxBodyBytes  int64
}

// Type aliases to sinference-core/chat for Qwen3.8 server tests and callers.
type (
	ToolCall            = chat.ToolCall
	ParsedOutput        = chat.ParsedOutput
	StreamEventKind     = chat.StreamEventKind
	StreamEvent         = chat.StreamEvent
	PromptSegment       = chat.PromptSegment
	ChatMessage         = chat.ChatMessage
	ChatTemplateOptions = chat.ChatTemplateOptions
	PromptSegmentCache  = chat.PromptSegmentCache
	StreamParser        = qwen.StreamParser
)

const (
	StreamEventContent   = chat.StreamEventContent
	StreamEventReasoning = chat.StreamEventReasoning
	StreamEventToolCall  = chat.StreamEventToolCall
)

// Server wraps sinference-core/server.Server with Qwen3.8 codec and telemetry hooks.
type Server = coresrv.Server

func qwenSpecialTokens() qwen.SpecialTokens {
	return qwen.SpecialTokens{
		BOS:           tokenizer.TokenBOS,
		EOS:           tokenizer.TokenEOS,
		ImagePad:      engine.TokenImagePad,
		ToolCallStart: tokenizer.TokenToolCallStart,
		ToolCallEnd:   tokenizer.TokenToolCallEnd,
		ThinkStart:    tokenizer.TokenThinkStart,
		ThinkEnd:      tokenizer.TokenThinkEnd,
	}
}

func readVRAMUsed() uint64 {
	_, used, _, ok := engine.ReadSysfsVRAM()
	if !ok {
		return 0
	}
	return used
}

func readUnloadedElastic() elastic.Snapshot {
	vTot, _, vFree, _ := engine.ReadSysfsVRAM()
	return elastic.Snapshot{
		Loaded:         false,
		VRAMTotalBytes: vTot,
		VRAMFreeBytes:  vFree,
		RAMAvailBytes:  engine.ReadMemAvailableBytes(),
	}
}

func coreOpts(opts Options) coresrv.Options {
	return coresrv.Options{
		ModelID:             ModelID,
		OwnedBy:             "sinference",
		Codec:               qwen.NewCodec(qwenSpecialTokens()),
		ReadVRAMUsed:        readVRAMUsed,
		ReadUnloadedElastic: readUnloadedElastic,
		MaxQueue:            opts.MaxQueue,
		QueueTimeout:        opts.QueueTimeout,
		RetryAfterSec:       opts.RetryAfterSec,
		MaxBodyBytes:        opts.MaxBodyBytes,
	}
}

func New(eng *engine.Engine) *Server {
	return NewWithOptions(eng, Options{})
}

func NewWithOptions(eng *engine.Engine, opts Options) *Server {
	var b coresrv.Backend
	if eng != nil {
		b = eng.WrapCore()
	}
	return coresrv.New(b, coreOpts(opts))
}

func NewWithManager(mgr *lifecycle.Manager) *Server {
	return NewWithManagerOptions(mgr, Options{})
}

func NewWithManagerOptions(mgr *lifecycle.Manager, opts Options) *Server {
	return coresrv.NewWithManager(mgr.Core(), coreOpts(opts))
}

// Qwen3.8 chat/parser helper forwarders used by Qwen3.8 integration and frontend benchmarks.
func NewStreamParser(startedInThink bool) *StreamParser {
	return qwen.NewStreamParserWithTokens(startedInThink, qwenSpecialTokens())
}
func ParseAssistantOutput(raw string, startedInThink bool) ParsedOutput {
	return qwen.ParseAssistantOutput(raw, startedInThink)
}
func ParseTokenOutput(tok chat.Tokenizer, ids []int32, startedInThink bool) ParsedOutput {
	return qwen.ParseTokenOutputWithTokens(tok, ids, startedInThink, qwenSpecialTokens())
}
func RenderChatML(msgs []ChatMessage, tools []any, enableThinking bool) string {
	return qwen.RenderChatML(msgs, tools, enableThinking)
}
func RenderChatMLSegments(msgs []ChatMessage, tools []any, enableThinking bool) []PromptSegment {
	return qwen.RenderChatMLSegments(msgs, tools, enableThinking)
}
func RenderChatMLWithOptions(msgs []ChatMessage, tools []any, enableThinking bool, opts ChatTemplateOptions) string {
	return qwen.RenderChatMLWithOptions(msgs, tools, enableThinking, opts)
}
func RenderChatMLSegmentsWithOptions(msgs []ChatMessage, tools []any, enableThinking bool, opts ChatTemplateOptions) []PromptSegment {
	return qwen.RenderChatMLSegmentsWithOptions(msgs, tools, enableThinking, opts)
}
func EncodePromptSegments(tok chat.Tokenizer, segs []PromptSegment) []int32 {
	return chat.EncodePromptSegments(tok, segs)
}

// SetVisionHelper attaches a Vision encoder cleanly in Qwen3.8 tests (Server.SetVision takes core VisionBackend).
func SetVision(s *Server, vis *vision.Encoder) {
	if vis == nil {
		s.SetVision(nil)
		return
	}
	s.SetVision(vis)
}
