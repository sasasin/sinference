package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
)

func TestParserThinkAndToolCall(t *testing.T) {
	raw := "Let me check the weather.\n</think>\nI will check now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
	p := ParseAssistantOutput(raw, true)
	if p.Reasoning != "Let me check the weather." {
		t.Fatalf("reasoning = %q", p.Reasoning)
	}
	if p.Content != "I will check now." {
		t.Fatalf("content = %q", p.Content)
	}
	if len(p.ToolCalls) != 1 || p.ToolCalls[0].Name != "get_weather" {
		t.Fatalf("tool calls = %+v", p.ToolCalls)
	}
	if p.ToolCalls[0].Arguments["city"] != "Tokyo" || p.ToolCalls[0].Arguments["days"] != float64(3) {
		t.Fatalf("args = %+v", p.ToolCalls[0].Arguments)
	}
}

func TestHTTPServerMultiProtocolE2E(t *testing.T) {
	const (
		s1   = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
		s2   = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
		s3   = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
		prof = "/home/sasasin/.local/share/strata/components/control/0.1.77.5/data/expert-profile.bin"
	)
	if _, err := os.Stat(s1); err != nil {
		t.Skipf("model not present: %v", err)
	}
	eng, err := engine.Load(engine.Options{
		Shard1Path:      s1,
		Shard2Path:      s2,
		Shard3Path:      s3,
		ProfilePath:     prof,
		KeepVRAMMiB:     2048,
		MaxVRAMSegments: 8,
		CopyRAMExperts:  false,
		KVResidentCells: 2048,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	srv := New(eng)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// 1. /health
	resp, err := http.Get(ts.URL + "/health")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/health failed: %v %v", resp, err)
	}
	resp.Body.Close()

	// 2. OpenAI /v1/chat/completions (non-streaming)
	body := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"What is the capital of Japan? Answer in one short sentence."}],"temperature":0,"max_tokens":16}`
	resp, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	var oai map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&oai)
	resp.Body.Close()
	choices := oai["choices"].([]any)
	msg := choices[0].(map[string]any)["message"].(map[string]any)
	content := msg["content"].(string)
	t.Logf("OpenAI /v1/chat/completions -> %q", content)
	if !strings.Contains(content, "Tokyo") {
		t.Fatalf("unexpected OpenAI response: %q", content)
	}

	// 3. Anthropic /v1/messages
	anthBody := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"日本の首都はどこですか？一文で答えてください。"}],"temperature":0,"max_tokens":16}`
	resp, err = http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(anthBody))
	if err != nil {
		t.Fatal(err)
	}
	var anth map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&anth)
	resp.Body.Close()
	blocks := anth["content"].([]any)
	aText := blocks[0].(map[string]any)["text"].(string)
	t.Logf("Anthropic /v1/messages -> %q", aText)
	if !strings.Contains(aText, "東京") {
		t.Fatalf("unexpected Anthropic response: %q", aText)
	}

	// 4. OpenAI /v1/responses
	respBody := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","input":"2+2=","temperature":0,"max_output_tokens":8}`
	resp, err = http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewBufferString(respBody))
	if err != nil {
		t.Fatal(err)
	}
	var rObj map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&rObj)
	resp.Body.Close()
	t.Logf("OpenAI /v1/responses -> %q", rObj["output_text"])
	if !strings.Contains(rObj["output_text"].(string), "4") {
		t.Fatalf("unexpected Responses output: %v", rObj["output_text"])
	}

	// 5. /metrics (Prometheus)
	resp, err = http.Get(ts.URL + "/metrics")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/metrics failed")
	}
	resp.Body.Close()

	// 6. GET /v1/elastic
	resp, err = http.Get(ts.URL + "/v1/elastic")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/v1/elastic failed: %v %v", resp, err)
	}
	var el elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&el)
	resp.Body.Close()
	if !el.Loaded || el.VRAMSegs == 0 {
		t.Fatalf("unexpected /v1/elastic status: %+v", el)
	}
}

func TestElasticEndpointsSafeWhenUnloaded(t *testing.T) {
	mgr, err := lifecycle.NewManager(lifecycle.Config{
		LazyLoad: true,
		Elastic: elastic.Config{
			VRAMKeepMiB:       1280,
			SysRAMKeepMiB:     4096,
			PressureUnloadSec: 30,
		},
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Close()

	ts := httptest.NewServer(NewWithManager(mgr))
	defer ts.Close()

	// GET /v1/elastic when unloaded must return 200 with loaded:false and configured thresholds
	resp, err := http.Get(ts.URL + "/v1/elastic")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("GET /v1/elastic failed: %v %v", resp, err)
	}
	var st elastic.Status
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatalf("decode /v1/elastic: %v", err)
	}
	resp.Body.Close()
	if st.Loaded || !st.Enabled || st.VRAMKeepMiB != 1280 || st.VRAMLowMiB != 1088 || st.VRAMHighMiB != 2304 {
		t.Fatalf("unexpected unloaded /v1/elastic: %+v", st)
	}

	// POST /v1/vram {"reserve_mib": 3072} -> effective_vram_keep_mib = max(1280, 3072) = 3072
	resp, err = http.Post(ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": 3072}`))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("POST /v1/vram failed: %v %v", resp, err)
	}
	var st2 elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&st2)
	resp.Body.Close()
	if st2.ManualReserveMiB != 3072 || st2.EffectiveVRAMKeep != 3072 {
		t.Fatalf("unexpected /v1/vram response: %+v", st2)
	}

	// Clearing manual reserve -> effective_vram_keep_mib returns to 1280
	resp, err = http.Post(ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": 0}`))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("POST /v1/vram clear failed: %v %v", resp, err)
	}
	var st3 elastic.Status
	_ = json.NewDecoder(resp.Body).Decode(&st3)
	resp.Body.Close()
	if st3.ManualReserveMiB != 0 || st3.EffectiveVRAMKeep != 1280 {
		t.Fatalf("unexpected /v1/vram clear response: %+v", st3)
	}

	// Negative reserve_mib rejected with 400
	resp, err = http.Post(ts.URL+"/v1/vram", "application/json", strings.NewReader(`{"reserve_mib": -1}`))
	if err != nil || resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for negative reserve_mib, got %v %v", resp, err)
	}
	resp.Body.Close()
}

func TestPhase15MultiTurnThinkPrefixMatch(t *testing.T) {
	turn1 := RenderChatML([]ChatMessage{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "What is 2+2?"},
	}, nil, false)
	turn1Full := turn1 + "4<|im_end|>\n"
	turn2 := RenderChatML([]ChatMessage{
		{Role: "system", Content: "You are concise."},
		{Role: "user", Content: "What is 2+2?"},
		{Role: "assistant", Content: "4"},
		{Role: "user", Content: "And 3+3?"},
	}, nil, false)
	if !strings.HasPrefix(turn2, turn1Full) {
		t.Fatalf("Turn 2 broke Turn 1 prefix cache!\nturn1Full:\n%q\nturn2:\n%q", turn1Full, turn2)
	}

	turn1Think := RenderChatML([]ChatMessage{
		{Role: "user", Content: "Solve 2+2."},
	}, nil, true)
	turn1ThinkFull := turn1Think + "2+2 is 4.\n</think>\n\n4<|im_end|>\n"
	turn2Think := RenderChatML([]ChatMessage{
		{Role: "user", Content: "Solve 2+2."},
		{Role: "assistant", ReasoningContent: "2+2 is 4.", Content: "4"},
		{Role: "user", Content: "Now 3+3."},
	}, nil, true)
	if !strings.HasPrefix(turn2Think, turn1ThinkFull) {
		t.Fatalf("Turn 2 (thinking) broke Turn 1 prefix cache!\nturn1ThinkFull:\n%q\nturn2Think:\n%q", turn1ThinkFull, turn2Think)
	}
}
