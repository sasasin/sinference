package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/testutil"
	"github.com/sasasin/sinference/internal/vision"
)

func TestAdmissionGateRejectImmediateDefault(t *testing.T) {
	g := newAdmissionGate(0, 30*time.Second)
	rel, err := g.Acquire(context.Background())
	if err != nil {
		t.Fatalf("first Acquire failed: %v", err)
	}
	if st := g.Stats(); st.Active != 1 || st.Waiting != 0 || st.MaxQueue != 0 {
		t.Fatalf("unexpected active stats: %+v", st)
	}
	if _, err := g.Acquire(context.Background()); !errors.Is(err, errServerBusy) {
		t.Fatalf("expected errServerBusy, got %v", err)
	}
	if st := g.Stats(); st.Rejected != 1 {
		t.Fatalf("expected rejected=1, got %+v", st)
	}
	rel()
	rel() // idempotent double release must be safe
	if st := g.Stats(); st.Active != 0 || st.Waiting != 0 {
		t.Fatalf("expected idle stats after release: %+v", st)
	}
}

func TestAdmissionGateStrictFIFOAndCancelAndTimeout(t *testing.T) {
	g := newAdmissionGate(3, 5*time.Second)
	rel0, err := g.Acquire(context.Background())
	if err != nil {
		t.Fatalf("rel0: %v", err)
	}

	var orderMu sync.Mutex
	var order []int
	enqueued := make(chan int, 3)
	var wg sync.WaitGroup

	// Enqueue waiters 1, 2 (will cancel), 3 in deterministic order.
	ctx2, cancel2 := context.WithCancel(context.Background())
	waitForWaiting := func(want int) {
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if g.Stats().Waiting == want {
				return
			}
			time.Sleep(2 * time.Millisecond)
		}
		t.Fatalf("timed out waiting for Waiting==%d (got %d)", want, g.Stats().Waiting)
	}

	launch := func(id int, ctx context.Context) {
		wg.Go(func() {
			enqueued <- id
			rel, err := g.Acquire(ctx)
			if err != nil {
				return
			}
			orderMu.Lock()
			order = append(order, id)
			orderMu.Unlock()
			time.Sleep(15 * time.Millisecond)
			rel()
		})
	}

	launch(1, context.Background())
	<-enqueued
	waitForWaiting(1)

	launch(2, ctx2)
	<-enqueued
	waitForWaiting(2)

	launch(3, context.Background())
	<-enqueued
	waitForWaiting(3)

	// 4th waiter exceeds maxQueue=3 -> immediate errServerBusy
	if _, err := g.Acquire(context.Background()); !errors.Is(err, errServerBusy) {
		t.Fatalf("expected errServerBusy when queue full, got %v", err)
	}

	// Cancel waiter 2 while queued -> must leave queue immediately!
	cancel2()
	waitForWaiting(2)

	// Release holder -> 1 then 3 must run in strict FIFO order
	rel0()
	wg.Wait()

	if len(order) != 2 || order[0] != 1 || order[1] != 3 {
		t.Fatalf("expected strict FIFO order [1 3], got %v", order)
	}

	// Verify queue timeout
	gTO := newAdmissionGate(1, 40*time.Millisecond)
	relA, err := gTO.Acquire(context.Background())
	if err != nil {
		t.Fatalf("gTO acquire A: %v", err)
	}
	t0 := time.Now()
	if _, err := gTO.Acquire(context.Background()); !errors.Is(err, errQueueTimeout) {
		t.Fatalf("expected errQueueTimeout, got %v", err)
	}
	if elapsed := time.Since(t0); elapsed < 30*time.Millisecond {
		t.Fatalf("timeout fired too early: %v", elapsed)
	}
	if st := gTO.Stats(); st.TimedOut != 1 || st.Waiting != 0 {
		t.Fatalf("unexpected timeout stats: %+v", st)
	}
	relA()
}

func newStubServer(opts Options, hooks *backendHooks) *Server {
	s := NewWithOptions(nil, opts)
	s.hooks = hooks
	return s
}

func TestServerReject503WithRetryAfterAndNoPrework(t *testing.T) {
	started := make(chan struct{})
	releaseFirst := make(chan struct{})
	var acquireCalls, encodeCalls, visionCalls atomic.Int32

	s := newStubServer(Options{MaxQueue: 0, RetryAfterSec: 3}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			acquireCalls.Add(1)
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, rendered string) []int32 {
			encodeCalls.Add(1)
			return []int32{1, 2, 3, 4}
		},
		maxCtx: func(_ *engine.Engine) int { return 1024 },
		onVision: func() {
			visionCalls.Add(1)
		},
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			close(started)
			<-releaseFirst
			if req.OnToken != nil {
				req.OnToken(10, "ok")
			}
			return &engine.GenerateResult{Tokens: []int32{10}, Text: "ok", PromptTokens: len(req.PromptTokens), FinishReason: "stop"}, nil
		},
	})
	ts := httptest.NewServer(s)
	defer ts.Close()

	// Start request 1 and wait until it is actively generating.
	type postResult struct {
		status int
		body   []byte
	}
	firstDone := make(chan postResult, 1)
	go func() {
		resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"first"}],"stream":true}`))
		if err != nil {
			t.Errorf("first req failed: %v", err)
			return
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		firstDone <- postResult{status: resp.StatusCode, body: body}
	}()
	<-started

	// While request 1 is busy, test all 3 endpoints (streaming & non-streaming, including multimodal content array).
	cases := []struct {
		name     string
		path     string
		body     string
		wantType string
	}{
		{
			name:     "openai chat stream busy",
			path:     "/v1/chat/completions",
			body:     `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"stream":true}`,
			wantType: "server_error",
		},
		{
			name:     "openai responses stream busy",
			path:     "/v1/responses",
			body:     `{"model":"m","input":"hi","stream":true}`,
			wantType: "server_error",
		},
		{
			name:     "anthropic messages stream busy",
			path:     "/v1/messages",
			body:     `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`,
			wantType: "overloaded_error",
		},
	}

	for _, tc := range cases {
		resp, err := testHTTPPost(t, ts.URL+tc.path, "application/json", strings.NewReader(tc.body))
		if err != nil {
			t.Fatalf("%s: post failed: %v", tc.name, err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("%s: status=%d, want 503 (body=%s)", tc.name, resp.StatusCode, string(raw))
		}
		if gotRA := resp.Header.Get("Retry-After"); gotRA != "3" {
			t.Fatalf("%s: Retry-After=%q, want 3", tc.name, gotRA)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "application/json") {
			t.Fatalf("%s: Content-Type=%q, want application/json (must not emit SSE!)", tc.name, ct)
		}
		if !strings.Contains(string(raw), tc.wantType) {
			t.Fatalf("%s: body %s missing %q", tc.name, string(raw), tc.wantType)
		}
	}

	// Verify rejected requests did NOT call acquireEngine, Tokenizer.Encode, or Vision!
	if acquireCalls.Load() != 1 || encodeCalls.Load() != 1 || visionCalls.Load() != 0 {
		t.Fatalf("rejected requests ran pre-work! acquire=%d encode=%d vision=%d",
			acquireCalls.Load(), encodeCalls.Load(), visionCalls.Load())
	}

	// Check /metrics and /health visibility while busy
	mResp, err := testHTTPGet(t, ts.URL+"/metrics?format=json")
	if err != nil {
		t.Fatalf("/metrics json: %v", err)
	}
	var mJSON map[string]any
	_ = json.NewDecoder(mResp.Body).Decode(&mJSON)
	_ = mResp.Body.Close()
	if mJSON["rejected_requests_total"].(float64) != 3 || mJSON["max_queue"].(float64) != 0 {
		t.Fatalf("unexpected metrics json: %+v", mJSON)
	}

	hResp, err := testHTTPGet(t, ts.URL+"/health")
	if err != nil {
		t.Fatalf("/health: %v", err)
	}
	var hJSON map[string]any
	_ = json.NewDecoder(hResp.Body).Decode(&hJSON)
	_ = hResp.Body.Close()
	if hJSON["in_flight"].(float64) != 1 || hJSON["queued_requests"].(float64) != 0 || hJSON["max_queue"].(float64) != 0 {
		t.Fatalf("unexpected health json: %+v", hJSON)
	}

	close(releaseFirst)
	r1 := <-firstDone
	if r1.status != http.StatusOK || !strings.Contains(string(r1.body), "data: [DONE]") {
		t.Fatalf("first request failed: status=%d body=%s", r1.status, string(r1.body))
	}
}

func TestServerVisionRunsOnlyAfterGateAcquired(t *testing.T) {
	firstRunning := make(chan struct{})
	releaseFirst := make(chan struct{})
	var llmActive atomic.Bool
	var visionOverlap atomic.Bool

	s := newStubServer(Options{MaxQueue: 2, QueueTimeout: 5 * time.Second}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 { return []int32{1, 2} },
		maxCtx: func(_ *engine.Engine) int { return 1024 },
		onVision: func() {
			if llmActive.Load() {
				visionOverlap.Store(true)
			}
		},
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			if !llmActive.CompareAndSwap(false, true) {
				t.Errorf("concurrent generate detected")
			}
			defer llmActive.Store(false)
			select {
			case <-firstRunning:
			default:
				close(firstRunning)
				<-releaseFirst
			}
			return &engine.GenerateResult{Tokens: []int32{1}, Text: "done", PromptTokens: len(req.PromptTokens), FinishReason: "stop"}, nil
		},
	})
	ts := httptest.NewServer(s)
	defer ts.Close()

	var wg sync.WaitGroup
	wg.Go(func() {
		resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"llm1"}]}`))
		if err == nil {
			_ = resp.Body.Close()
		}
	})
	<-firstRunning

	// Second request with structured multimodal content arrives while LLM is active.
	wg.Go(func() {
		resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"img"}]}]}`))
		if err != nil {
			t.Errorf("second req failed: %v", err)
			return
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("second req status=%d, want 200", resp.StatusCode)
		}
	})

	// Give second request time to enter the queue while first is still running.
	time.Sleep(40 * time.Millisecond)
	if visionOverlap.Load() {
		t.Fatalf("vision pre-work ran concurrently with active LLM inference!")
	}
	close(releaseFirst)
	wg.Wait()
	if visionOverlap.Load() {
		t.Fatalf("vision pre-work overlapped with LLM inference!")
	}
}

func TestServerMaxCtxPrecheckReturns400BeforeSSE(t *testing.T) {
	var genCalls atomic.Int32
	s := newStubServer(Options{MaxQueue: 0}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 {
			return make([]int32, 200) // exceeds maxCtx=100
		},
		maxCtx: func(_ *engine.Engine) int { return 100 },
		generate: func(_ *engine.Engine, _ engine.GenerateRequest) (*engine.GenerateResult, error) {
			genCalls.Add(1)
			return nil, errors.New("should not be called")
		},
	})
	ts := httptest.NewServer(s)
	defer ts.Close()

	endpoints := []struct {
		path string
		body string
	}{
		{"/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"long"}],"stream":false}`},
		{"/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"long"}],"stream":true}`},
		{"/v1/responses", `{"model":"m","input":"long","stream":false}`},
		{"/v1/responses", `{"model":"m","input":"long","stream":true}`},
		{"/v1/messages", `{"model":"m","messages":[{"role":"user","content":"long"}],"stream":false}`},
		{"/v1/messages", `{"model":"m","messages":[{"role":"user","content":"long"}],"stream":true}`},
	}

	for _, ep := range endpoints {
		resp, err := testHTTPPost(t, ts.URL+ep.path, "application/json", strings.NewReader(ep.body))
		if err != nil {
			t.Fatalf("%s: %v", ep.path, err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s (%s): status=%d, want 400 (body=%s)", ep.path, ep.body, resp.StatusCode, string(raw))
		}
		if !strings.Contains(string(raw), "exceeds maximum context length") {
			t.Fatalf("%s: unexpected body=%s", ep.path, string(raw))
		}
	}
	if genCalls.Load() != 0 {
		t.Fatalf("Generate was called %d times despite maxCtx overflow!", genCalls.Load())
	}
}

func TestServerStreamErrorPropagationAll3Protocols(t *testing.T) {
	s := newStubServer(Options{MaxQueue: 0}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 { return []int32{1, 2, 3} },
		maxCtx: func(_ *engine.Engine) int { return 1024 },
		generate: func(_ *engine.Engine, _ engine.GenerateRequest) (*engine.GenerateResult, error) {
			return nil, errors.New("simulated GPU failure")
		},
	})
	ts := httptest.NewServer(s)
	defer ts.Close()

	// 1. OpenAI chat completions SSE: must include error payload before [DONE]
	resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if !strings.Contains(string(body), "simulated GPU failure") || !strings.Contains(string(body), "data: [DONE]") {
		t.Fatalf("OpenAI chat SSE did not propagate error: %s", string(body))
	}

	// 2. OpenAI responses SSE: must emit event: error + response.failed and NOT response.completed
	resp, err = testHTTPPost(t, ts.URL+"/v1/responses", "application/json",
		strings.NewReader(`{"model":"m","input":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if !strings.Contains(string(body), "event: error") || !strings.Contains(string(body), "event: response.failed") || strings.Contains(string(body), "event: response.completed") {
		t.Fatalf("OpenAI responses SSE did not propagate error properly: %s", string(body))
	}

	// 3. Anthropic messages SSE: must emit event: error and NOT fake stop_reason=end_turn / message_stop
	resp, err = testHTTPPost(t, ts.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if !strings.Contains(string(body), "event: error") || strings.Contains(string(body), "end_turn") || strings.Contains(string(body), "message_stop") {
		t.Fatalf("Anthropic messages SSE did not propagate error properly: %s", string(body))
	}
}

func TestServerRequestBodyLimit413(t *testing.T) {
	s := newStubServer(Options{MaxBodyBytes: 128}, &backendHooks{})
	ts := httptest.NewServer(s)
	defer ts.Close()

	oversized := `{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("a", 512) + `"}]}`
	resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(oversized))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status=%d, want 413", resp.StatusCode)
	}
}

func TestServerQueueTimeout503AndPrometheusWaitingMetric(t *testing.T) {
	firstStarted := make(chan struct{})
	releaseFirst := make(chan struct{})

	s := newStubServer(Options{MaxQueue: 2, QueueTimeout: 120 * time.Millisecond, RetryAfterSec: 4}, &backendHooks{
		acquire: func() (*engine.Engine, *vision.Encoder, func(), error) {
			return nil, nil, func() {}, nil
		},
		encode: func(_ *engine.Engine, _ string) []int32 { return []int32{1, 2} },
		maxCtx: func(_ *engine.Engine) int { return 1024 },
		generate: func(_ *engine.Engine, req engine.GenerateRequest) (*engine.GenerateResult, error) {
			close(firstStarted)
			<-releaseFirst
			return &engine.GenerateResult{Tokens: []int32{1}, Text: "ok", PromptTokens: len(req.PromptTokens), FinishReason: "stop"}, nil
		},
	})
	ts := httptest.NewServer(s)
	defer ts.Close()

	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hold"}]}`))
		if err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
		}
	}()
	<-firstStarted

	// Launch waiter that will sit in queue and hit QueueTimeout -> 503 + Retry-After
	type waiterResult struct {
		status     int
		retryAfter string
		body       []byte
	}
	waiterDone := make(chan waiterResult, 1)
	go func() {
		resp, err := testHTTPPost(t, ts.URL+"/v1/messages", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"wait"}],"stream":true}`))
		if err != nil {
			t.Errorf("waiter post: %v", err)
			return
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		waiterDone <- waiterResult{
			status:     resp.StatusCode,
			retryAfter: resp.Header.Get("Retry-After"),
			body:       body,
		}
	}()

	// Poll until Prometheus /metrics shows vllm:num_requests_waiting == 1
	sawWaiting := false
	deadline := time.Now().Add(100 * time.Millisecond)
	for time.Now().Before(deadline) {
		r, err := testHTTPGet(t, ts.URL+"/metrics")
		if err == nil {
			raw, _ := io.ReadAll(r.Body)
			_ = r.Body.Close()
			if strings.Contains(string(raw), `vllm:num_requests_waiting{model_name="Qwen3.8-Flash-Next-UD-IQ2_XS"} 1`) {
				sawWaiting = true
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	if !sawWaiting {
		t.Fatalf("did not observe vllm:num_requests_waiting == 1 while request was queued")
	}

	wResp := <-waiterDone
	if wResp.status != http.StatusServiceUnavailable {
		t.Fatalf("waiter status=%d, want 503 (body=%s)", wResp.status, string(wResp.body))
	}
	if wResp.retryAfter != "4" {
		t.Fatalf("Retry-After=%q, want 4", wResp.retryAfter)
	}
	if !strings.Contains(string(wResp.body), "overloaded_error") {
		t.Fatalf("expected Anthropic overloaded_error body, got %s", string(wResp.body))
	}

	// Verify queue_timeout_requests_total incremented
	mResp, err := testHTTPGet(t, ts.URL+"/metrics?format=json")
	if err != nil {
		t.Fatal(err)
	}
	var mJSON map[string]any
	_ = json.NewDecoder(mResp.Body).Decode(&mJSON)
	_ = mResp.Body.Close()
	if mJSON["queue_timeout_requests_total"].(float64) != 1 || mJSON["queued_requests"].(float64) != 0 {
		t.Fatalf("unexpected metrics after timeout: %+v", mJSON)
	}

	close(releaseFirst)
	<-firstDone
}

func TestRealEngineConcurrentMetricsRaceFreeAndMaxQueue0(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	s1 := testutil.Shard1()
	s2 := testutil.Shard2()
	s3 := testutil.PLE()
	prof := testutil.Profile()
	if _, err := os.Stat(s1); err != nil {
		t.Skipf("model not present: %v", err)
	}

	eng, err := engine.Load(engine.Options{
		Shard1Path:      s1,
		Shard2Path:      s2,
		PLEPath:         s3,
		ProfilePath:     prof,
		KeepVRAMMiB:     2048,
		MaxVRAMSegments: 4,
		CopyRAMExperts:  false,
		KVResidentCells: 2048,
	})
	if err != nil {
		t.Fatalf("engine.Load: %v", err)
	}
	defer eng.Close()

	// Default Options: MaxQueue=0 (reject immediately with 503 + Retry-After)
	srv := NewWithOptions(eng, Options{MaxQueue: 0})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Poll /metrics and /health continuously during inference to verify zero data races under `go test -race`.
	ctx, cancel := context.WithCancel(context.Background())
	var pollWG sync.WaitGroup
	pollWG.Go(func() {
		for ctx.Err() == nil {
			if r, err := testHTTPGet(t, ts.URL+"/metrics?format=json"); err == nil {
				_, _ = io.Copy(io.Discard, r.Body)
				_ = r.Body.Close()
			}
			if r, err := testHTTPGet(t, ts.URL+"/metrics"); err == nil {
				_, _ = io.Copy(io.Discard, r.Body)
				_ = r.Body.Close()
			}
			if r, err := testHTTPGet(t, ts.URL+"/health"); err == nil {
				_, _ = io.Copy(io.Discard, r.Body)
				_ = r.Body.Close()
			}
			time.Sleep(10 * time.Millisecond)
		}
	})

	// Launch 2 concurrent requests: 1 must succeed (200), the other must get 503 + Retry-After.
	type resInfo struct {
		status     int
		retryAfter string
	}
	results := make(chan resInfo, 2)
	for range 2 {
		go func() {
			body := `{"model":"Qwen3.8-Flash-Next-UD-IQ2_XS","messages":[{"role":"user","content":"Count from 1 to 20 separated by spaces."}],"temperature":0,"max_tokens":32}`
			resp, err := testHTTPPost(t, ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				t.Errorf("post failed: %v", err)
				results <- resInfo{status: -1}
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			results <- resInfo{status: resp.StatusCode, retryAfter: resp.Header.Get("Retry-After")}
		}()
	}

	got200, got503 := 0, 0
	for range 2 {
		r := <-results
		switch r.status {
		case http.StatusOK:
			got200++
		case http.StatusServiceUnavailable:
			got503++
			if r.retryAfter == "" {
				t.Errorf("503 response missing Retry-After header")
			}
		default:
			t.Errorf("unexpected status=%d", r.status)
		}
	}
	cancel()
	pollWG.Wait()

	if got200 != 1 || got503 != 1 {
		t.Fatalf("expected 1x200 and 1x503 with -max-queue=0, got 200=%d 503=%d", got200, got503)
	}
}
