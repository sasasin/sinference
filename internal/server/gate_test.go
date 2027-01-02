package server

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/engine"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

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
