package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/elastic"
	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/lifecycle"
)

// TestIssue63ExternalBenchWithProfiler launches an in-process OpenAI-compatible HTTP server
// (identical to `sinference serve` in Issue #63) wrapped in a per-request profiling middleware
// that attaches sinference's built-in 10ns GPUProfiler, PrefillProfile, and DecodeProfile,
// and executes external serving benchmarks (`llama-benchy` / `NVIDIA AIPerf`) directly against it.
//
// Gated by SINFERENCE_ISSUE63_BENCH (skipped when unset or under -short):
//   - SINFERENCE_ISSUE63_BENCH=benchy_empty | benchy_depth | aiperf | all
//   - SINFERENCE_KV_QUANT=sealkv42 (default) | int8 | sealkv4 | sealkv2
//   - SINFERENCE_ISSUE63_GPUPROF=1 (default: 1; set 0 for uninstrumented clean run)
//   - SINFERENCE_ISSUE63_DEPTHS="16384,65536,131072,262144,524288,983040" (optional override)
//   - SINFERENCE_ISSUE63_DISABLE_SPEC=1 (optional: disable MTP/speculative decoding)
//   - SINFERENCE_ISSUE63_TOKENIZER=Qwen/Qwen3.8-Flash-Next (optional override)
func TestIssue63ExternalBenchWithProfiler(t *testing.T) {
	mode := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE63_BENCH"))
	if mode == "" || testing.Short() {
		t.Skip("set SINFERENCE_ISSUE63_BENCH=benchy_empty|benchy_depth|aiperf|all (without -short) to run")
	}

	rootDir := filepath.Join("..", "..")
	shard1 := filepath.Join(rootDir, "models", "UD-IQ2_XS", "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf")
	shard2 := filepath.Join(rootDir, "models", "UD-IQ2_XS", "Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf")
	ple := filepath.Join(rootDir, "models", "engram", "Qwen3.8-Flash-Next-engram-BF16.gguf_file")
	mmproj := filepath.Join(rootDir, "models", "mmproj-BF16.gguf")
	mtp := filepath.Join(rootDir, "models", "mtp-iq4_nl.gguf")
	profile := filepath.Join(rootDir, "models", "expert-profile.bin")
	if _, err := os.Stat(shard1); err != nil {
		t.Skipf("local model not present (%s): %v", shard1, err)
	}

	kvQuant := strings.TrimSpace(os.Getenv("SINFERENCE_KV_QUANT"))
	if kvQuant == "" {
		kvQuant = "sealkv42"
	}
	enableGPUProf := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE63_GPUPROF")) != "0"
	disableSpec := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE63_DISABLE_SPEC")) == "1"
	tokenizerRef := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE63_TOKENIZER"))
	if tokenizerRef == "" {
		// Prefer local HF cache tokenizer.json in a temp dir to avoid slow/flaky remote fetches in aiperf/llama-benchy.
		if home, err := os.UserHomeDir(); err == nil {
			matches, _ := filepath.Glob(filepath.Join(home, ".cache", "huggingface", "hub", "models--Qwen--Qwen3.8-Flash-Next", "snapshots", "*", "tokenizer.json"))
			if len(matches) > 0 {
				tokDir := filepath.Join(t.TempDir(), "qwen38_tok")
				if err := os.MkdirAll(tokDir, 0o755); err == nil {
					if err := os.Symlink(matches[0], filepath.Join(tokDir, "tokenizer.json")); err == nil {
						_ = os.WriteFile(filepath.Join(tokDir, "tokenizer_config.json"), []byte(`{"tokenizer_class":"Qwen2TokenizerFast"}`), 0o644)
						tokenizerRef = tokDir
					}
				}
			}
		}
		if tokenizerRef == "" {
			tokenizerRef = "Qwen/Qwen3.8-Flash-Next"
		}
	}

	prevDiag := diag.Set(diag.All)
	defer diag.Set(prevDiag)

	elCfg := elastic.Config{
		VRAMKeepMiB:       1280,
		SysRAMKeepMiB:     4096,
		PressureUnloadSec: 30,
	}

	mgr, err := lifecycle.NewManager(lifecycle.Config{
		EngineOpts: engine.Options{
			Shard1Path:         shard1,
			Shard2Path:         shard2,
			PLEPath:            ple,
			MTPPath:            mtp,
			ProfilePath:        profile,
			KeepVRAMMiB:          uint64(elCfg.VRAMKeepMiB),
			ElasticSysRAMKeepMiB: uint64(elCfg.SysRAMKeepMiB),
			CopyRAMExperts:     true,
			KVResidentCells:    32768,
			MaxContextLength:   1048576,
			KVQuant:            kvQuant,
			DisableSpeculative: disableSpec,
			Adapt:              engine.DefaultAdaptConfig(),
		},
		MMProjPath: mmproj,
		Elastic:    elCfg,
	})
	if err != nil {
		t.Fatalf("lifecycle.NewManager: %v", err)
	}
	defer mgr.Close()

	// Wait until phase2_ram_ready == true (matches Issue #63 methodology).
	deadline := time.Now().Add(90 * time.Second)
	for {
		st := mgr.Status()
		if st.Loaded && st.Phase2RAMReady {
			t.Logf("[Issue63 Env] READY kvQuant=%s gpuProf=%v spec=%v vram=%d(%d segs) ram=%d(%d segs)",
				kvQuant, enableGPUProf, !disableSpec, st.VRAMExperts, st.VRAMExpertSegs, st.RAMExperts, st.RAMExpertSegs)
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for phase2_ram_ready (status=%+v)", st)
		}
		time.Sleep(250 * time.Millisecond)
	}

	eng := mgr.EngineSnapshot()
	if eng == nil {
		t.Fatal("mgr.EngineSnapshot() returned nil after READY")
	}

	var gp *engine.GPUProfiler
	if enableGPUProf {
		// 262,144 timestamp queries covers ~131K GPU dispatches per request (enough for 128K-960K without overflow).
		gp, err = eng.NewGPUProfiler(262144)
		if err != nil {
			t.Fatalf("eng.NewGPUProfiler: %v", err)
		}
		defer gp.Close()
		eng.AttachGPUProfiler(gp)
		defer eng.AttachGPUProfiler(nil)
	}

	srv := NewWithManagerOptions(mgr, Options{MaxQueue: 5, QueueTimeout: 30 * time.Second})
	var reqSeq atomic.Int64
	wrapped := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !enableGPUProf || !strings.HasPrefix(r.URL.Path, "/v1/chat/completions") {
			srv.ServeHTTP(w, r)
			return
		}
		id := reqSeq.Add(1)
		pfProf := &engine.PrefillProfile{}
		decProf := &engine.DecodeProfile{}
		eng.ProfilePrefill = pfProf
		eng.ProfileDecode = decProf
		gp.Reset()

		t0 := time.Now()
		srv.ServeHTTP(w, r)
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0

		eng.ProfilePrefill = nil
		eng.ProfileDecode = nil
		gp.SetWallMS(wallMS)

		// Skip tiny warmup probes (<200 ms) from full table spam; always log summary line.
		t.Logf("[Issue63 Prof Req#%d] wall=%.1fms | PF(tok=%d ch=%d): Ready=%.1f Emb=%.1f PLE=%.1f GDN=%.1f QSA=%.1f Rtr=%.1f MoE=%.1f LM=%.1f ms | DEC(steps=%d tok=%d): GDN=%.1f Q1=%.1f QIdx=%.1f Q2=%.1f CPU=%.1f LM=%.1f MTP=%.1f Com=%.1f Adapt=%.1f ms",
			id, wallMS,
			pfProf.Tokens, pfProf.Chunks,
			pfProf.ReadyMS, pfProf.EmbMS, pfProf.PLEMS, pfProf.GDNMS, pfProf.QSAMS, pfProf.RouterMS, pfProf.MoEMS, pfProf.LMHeadMS,
			decProf.Steps, decProf.Tokens,
			decProf.GDNPartAMS, decProf.QSAPart1MS, decProf.QSAIdxMS, decProf.QSAPart2MS,
			decProf.CPUMissMS, decProf.LMHeadMS, decProf.MTPDraftMS, decProf.CommitMS, decProf.AdaptSwapMS)
		if wallMS >= 500.0 {
			t.Logf("\n%s", gp.FormatSummary(fmt.Sprintf("Issue63 Req#%d (kv=%s, PF=%d tok, DEC=%d tok)", id, kvQuant, pfProf.Tokens, decProf.Tokens), 18))
		}
	})

	ts := httptest.NewServer(wrapped)
	defer ts.Close()
	t.Logf("[Issue63 Server] listening at %s", ts.URL)

	runCmd := func(name string, args ...string) {
		t.Helper()
		t.Logf("[Issue63 Exec] %s %s", name, strings.Join(args, " "))
		cmd := exec.Command(name, args...)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		err := cmd.Run()
		t.Logf("[Issue63 Output: %s]\n%s", name, out.String())
		if err != nil {
			t.Fatalf("%s failed: %v", name, err)
		}
	}

	wantEmpty := mode == "benchy_empty" || mode == "all"
	wantDepth := mode == "benchy_depth" || mode == "all"
	wantAIPerf := mode == "aiperf" || mode == "all"

	if wantEmpty {
		runCmd("uvx", "llama-benchy",
			"--base-url", ts.URL+"/v1",
			"--model", "Qwen3.8-Flash-Next-UD-IQ2_XS",
			"--tokenizer", tokenizerRef,
			"--pp", "2048", "16384",
			"--tg", "128",
			"--runs", "1",
			"--no-cache")
	}

	if wantDepth {
		depths := []string{"16384", "65536", "131072", "262144", "524288", "983040"}
		if env := strings.TrimSpace(os.Getenv("SINFERENCE_ISSUE63_DEPTHS")); env != "" {
			depths = nil
			for _, p := range strings.Split(env, ",") {
				if p = strings.TrimSpace(p); p != "" {
					if _, err := strconv.Atoi(p); err == nil {
						depths = append(depths, p)
					}
				}
			}
		}
		args := []string{
			"llama-benchy",
			"--base-url", ts.URL + "/v1",
			"--model", "Qwen3.8-Flash-Next-UD-IQ2_XS",
			"--tokenizer", tokenizerRef,
			"--enable-prefix-caching",
			"--depth",
		}
		args = append(args, depths...)
		args = append(args, "--pp", "2048", "--tg", "128", "--runs", "1", "--no-warmup")
		runCmd("uvx", args...)
	}

	if wantAIPerf {
		tmpDir := t.TempDir()
		prosePath := filepath.Join(tmpDir, "prose.jsonl")
		jsonPath := filepath.Join(tmpDir, "json.jsonl")
		writeJSONL := func(path string, prompts []string) {
			var sb strings.Builder
			for _, p := range prompts {
				b, _ := json.Marshal(map[string]string{"text": p})
				sb.Write(b)
				sb.WriteByte('\n')
			}
			if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
				t.Fatalf("write %s: %v", path, err)
			}
		}
		writeJSONL(prosePath, []string{
			"Explain in clear technical prose how modern GPU memory hierarchies balance L2 cache capacity, DRAM bandwidth, and compute occupancy when executing sparse attention workloads.",
			"Describe the architectural trade-offs between grouped-query attention and multi-head latent attention for long-context transformer inference on workstation GPUs.",
			"Summarize the main engineering challenges in overlapping PCIe host-to-device transfers with GPU compute queues during large Mixture-of-Experts inference.",
		})
		jsonPrompt := "Return ONLY a valid JSON object (no markdown fences, no commentary) representing a distributed GPU inference cluster inventory with fields: cluster_id (string), region (string), nodes (array of 4 objects, each with hostname, gpu_model, vram_gib, pcie_gen, status, active_models array of 2 objects with name, kv_quant, max_ctx_tokens, and p95_itl_ms)."
		writeJSONL(jsonPath, []string{
			"[Scenario 1] " + jsonPrompt,
			"[Scenario 2] " + jsonPrompt,
			"[Scenario 3] " + jsonPrompt,
		})

		runAIPerf := func(label, file string, count int, extra ...string) {
			args := []string{
				"--python", "3.12", "aiperf", "profile",
				"--ui-type", "simple",
				"--model", "Qwen3.8-Flash-Next-UD-IQ2_XS",
				"--tokenizer", tokenizerRef,
				"--url", ts.URL,
				"--endpoint-type", "chat",
				"--streaming",
				"--use-server-token-count",
				"--input-file", file,
				"--custom-dataset-type", "single_turn",
				"--concurrency", "1",
				"--request-count", strconv.Itoa(count),
				"--output-tokens-mean", "256",
				"--output-tokens-stddev", "0",
				"--request-timeout-seconds", "600",
				"--artifact-dir", filepath.Join(tmpDir, "out_"+label),
			}
			args = append(args, extra...)
			runCmd("uvx", args...)
		}
		runAIPerf("prose_default", prosePath, 3)
		runAIPerf("json_default", jsonPath, 3)
		runAIPerf("json_greedy", jsonPath, 3, "--extra-inputs", `{"temperature":0.0}`)
	}
}
