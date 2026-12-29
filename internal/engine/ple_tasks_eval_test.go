package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
	"unicode"

	"github.com/sasasin/sinference/internal/testutil"
	"github.com/sasasin/sinference/internal/tokenizer"
)

func isASCIIAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func isASCIIWord(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
			return false
		}
	}
	return true
}

func gradeQAAnswer(output string, accepts []string) bool {
	clean := strings.TrimSpace(output)
	cleanLow := strings.ToLower(clean)
	for _, acc := range accepts {
		a := strings.TrimSpace(acc)
		if a == "" {
			continue
		}
		aLow := strings.ToLower(a)
		if isASCIIAllDigits(a) {
			// Ensure numeric answers are not matched inside a larger number (e.g., "18" in "1868").
			re := regexp.MustCompile(`(^|[^0-9])` + regexp.QuoteMeta(a) + `([^0-9]|$)`)
			if re.MatchString(clean) {
				return true
			}
			continue
		}
		if len(a) <= 2 && isASCIIWord(a) {
			// Short chemical symbols like "W", "K", "Au" must match as standalone tokens.
			re := regexp.MustCompile(`(?i)(^|[^a-z0-9])` + regexp.QuoteMeta(a) + `([^a-z0-9]|$)`)
			if re.MatchString(clean) {
				return true
			}
			continue
		}
		if strings.Contains(cleanLow, aLow) {
			return true
		}
	}
	return false
}

func normalizeSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

type toolGradeResult struct {
	RawJSON     bool   `json:"raw_json"`
	ParsedJSON  bool   `json:"parsed_json"`
	ToolMatch   bool   `json:"tool_match"`
	ExactPass   bool   `json:"exact_pass"`
	FailureNote string `json:"failure_note,omitempty"`
}

func extractJSONObject(s string) (string, bool) {
	trim := strings.TrimSpace(s)
	if strings.HasPrefix(trim, "{") && strings.HasSuffix(trim, "}") {
		return trim, true
	}
	// Strip markdown fence if model wrapped JSON
	start := strings.Index(trim, "{")
	end := strings.LastIndex(trim, "}")
	if start >= 0 && end > start {
		return trim[start : end+1], false
	}
	return "", false
}

func gradeToolCall(output string, tc pleToolTask) toolGradeResult {
	res := toolGradeResult{}
	js, isRaw := extractJSONObject(output)
	res.RawJSON = isRaw
	if js == "" {
		res.FailureNote = "no JSON object found"
		return res
	}
	var obj map[string]any
	dec := json.NewDecoder(strings.NewReader(js))
	dec.UseNumber()
	if err := dec.Decode(&obj); err != nil {
		res.FailureNote = "json parse error: " + err.Error()
		return res
	}
	res.ParsedJSON = true

	nameVal, _ := obj["name"].(string)
	if strings.TrimSpace(nameVal) != tc.WantTool {
		res.FailureNote = fmt.Sprintf("tool name=%q want %q", nameVal, tc.WantTool)
		return res
	}
	res.ToolMatch = true

	args, ok := obj["arguments"].(map[string]any)
	if !ok {
		res.FailureNote = "missing or non-object arguments"
		return res
	}
	for _, k := range tc.WantKeys {
		if _, exists := args[k]; !exists {
			res.FailureNote = fmt.Sprintf("missing required key %q", k)
			return res
		}
	}
	for k, want := range tc.WantStrings {
		v, ok := args[k].(string)
		if !ok {
			res.FailureNote = fmt.Sprintf("arg %q not string (%T)", k, args[k])
			return res
		}
		if normalizeSpaces(strings.TrimRight(v, "/")) != normalizeSpaces(strings.TrimRight(want, "/")) {
			// Allow exact match without trailing-slash normalization too
			if normalizeSpaces(v) != normalizeSpaces(want) {
				res.FailureNote = fmt.Sprintf("arg %q=%q want %q", k, v, want)
				return res
			}
		}
	}
	for k, want := range tc.WantInts {
		num, ok := args[k].(json.Number)
		if !ok {
			res.FailureNote = fmt.Sprintf("arg %q not number (%T)", k, args[k])
			return res
		}
		iv, err := num.Int64()
		if err != nil || int(iv) != want {
			res.FailureNote = fmt.Sprintf("arg %q=%v want %d", k, num, want)
			return res
		}
	}
	for k, want := range tc.WantBools {
		bv, ok := args[k].(bool)
		if !ok {
			res.FailureNote = fmt.Sprintf("arg %q not bool (%T)", k, args[k])
			return res
		}
		if bv != want {
			res.FailureNote = fmt.Sprintf("arg %q=%v want %v", k, bv, want)
			return res
		}
	}
	res.ExactPass = true
	return res
}

func extractPythonCode(output string, funcName string) string {
	// Prefer fenced ```python ... ``` or ``` ... ``` block containing def funcName
	re := regexp.MustCompile("(?s)```(?:python|py)?\\s*\n(.*?)```")
	matches := re.FindAllStringSubmatch(output, -1)
	for _, m := range matches {
		if strings.Contains(m[1], "def "+funcName) {
			return m[1]
		}
	}
	if len(matches) > 0 {
		return matches[0][1]
	}
	// Fallback: slice from "def <funcName>" or "import "/"from "
	if idx := strings.Index(output, "def "+funcName); idx >= 0 {
		// Look back for preceding import lines
		prefix := output[:idx]
		lines := strings.Split(prefix, "\n")
		var imports []string
		for _, ln := range lines {
			t := strings.TrimSpace(ln)
			if strings.HasPrefix(t, "import ") || strings.HasPrefix(t, "from ") {
				imports = append(imports, ln)
			}
		}
		if len(imports) > 0 {
			return strings.Join(imports, "\n") + "\n" + output[idx:]
		}
		return output[idx:]
	}
	return output
}

func gradePythonTask(output string, tc pleCodeTask) (bool, string) {
	code := extractPythonCode(output, tc.FuncName)
	prelude := "from __future__ import annotations\nimport math, re, heapq, bisect, itertools, functools\nfrom collections import defaultdict, deque, Counter, OrderedDict\nfrom typing import List, Dict, Tuple, Set, Optional, Any\n\n"
	script := prelude + code + "\n\n" + tc.TestsPy + "\n"

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "python3", "-")
	cmd.Stdin = strings.NewReader(script)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if len(msg) > 200 {
			msg = msg[len(msg)-200:]
		}
		return false, msg
	}
	return true, ""
}

func stripTrailingSpecial(s string) string {
	s = strings.TrimSpace(s)
	// Trim any trailing non-printable runes
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) })
}

// TestPLEStep2And3Benchmark executes Issue #16 Step 2 (200 auto-graded tasks: 100 QA, 60 Tool-Calling, 40 Coding)
// and Step 3 (36 blind A/B prompts with exact-match diffing & randomized blind pairs) across IQ4_NL, Q8_0, and BF16
// at temperature=0. Set SINFERENCE_EVAL_OUT=/path/to/dir to save full outputs and blind A/B packets.
func TestPLEStep2And3Benchmark(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-loading test in -short")
	}
	if _, err := os.Stat(testShard1); err != nil {
		t.Skipf("local model not present: %v", err)
	}
	variants := []string{"IQ4_NL", "Q8_0", "BF16"}
	for _, v := range variants {
		if _, err := os.Stat(testutil.PLEForQuant(v)); err != nil {
			t.Skipf("PLE %s not present at %s", v, testutil.PLEForQuant(v))
		}
	}

	suite := os.Getenv("SINFERENCE_EVAL_SUITE") // "", "step2", "step3"
	runStep2 := suite == "" || strings.Contains(suite, "step2")
	runStep3 := suite == "" || strings.Contains(suite, "step3")
	outDir := os.Getenv("SINFERENCE_EVAL_OUT")

	qaTasks := step2QATasks()
	toolTasks := step2ToolTasks()
	codeTasks := step2CodeTasks()
	abPrompts := step3BlindABPrompts()

	type variantRun struct {
		Variant     string                     `json:"variant"`
		QAPassJA    int                        `json:"qa_pass_ja"`
		QATotalJA   int                        `json:"qa_total_ja"`
		QAPassEN    int                        `json:"qa_pass_en"`
		QATotalEN   int                        `json:"qa_total_en"`
		QAOutputs   map[string]string          `json:"qa_outputs"`
		QAPassed    map[string]bool            `json:"qa_passed"`
		ToolRawJSON int                        `json:"tool_raw_json"`
		ToolParsed  int                        `json:"tool_parsed"`
		ToolNameOK  int                        `json:"tool_name_ok"`
		ToolExactOK int                        `json:"tool_exact_ok"`
		ToolTotal   int                        `json:"tool_total"`
		ToolOutputs map[string]string          `json:"tool_outputs"`
		ToolGrades  map[string]toolGradeResult `json:"tool_grades"`
		CodePass    int                        `json:"code_pass"`
		CodeTotal   int                        `json:"code_total"`
		CodeOutputs map[string]string          `json:"code_outputs"`
		CodePassed  map[string]bool            `json:"code_passed"`
		ABOutputs   map[string]string          `json:"ab_outputs"`
		TotalToks   int                        `json:"total_tokens"`
		ElapsedSec  float64                    `json:"elapsed_sec"`
	}

	runs := make(map[string]*variantRun, len(variants))
	greedy := SamplingParams{Temperature: 0}

	for _, v := range variants {
		tStart := time.Now()
		eng, err := Load(Options{
			Shard1Path:           testShard1,
			Shard2Path:           testShard2,
			PLEPath:              testutil.PLEForQuant(v),
			ProfilePath:          testProfile,
			MTPPath:              testMTP,
			DraftVocabPath:       testDraftVocab,
			KeepVRAMMiB:          1280,
			ElasticSysRAMKeepMiB: 4096,
			CopyRAMExperts:       true,
			KVResidentCells:      32768,
			MaxContextLength:     262144,
			Adapt:                DefaultAdaptConfig(),
		})
		if err != nil {
			t.Fatalf("Load(%s): %v", v, err)
		}
		eng.WaitPhase2RAM()

		vr := &variantRun{
			Variant:     v,
			QAOutputs:   make(map[string]string),
			QAPassed:    make(map[string]bool),
			ToolOutputs: make(map[string]string),
			ToolGrades:  make(map[string]toolGradeResult),
			CodeOutputs: make(map[string]string),
			CodePassed:  make(map[string]bool),
			ABOutputs:   make(map[string]string),
		}

		genOne := func(sys, user string, maxTok int) string {
			eng.ResetSession(eng.activeSession, false)
			prompt := tokenizer.FormatChatPrompt(sys, user, false)
			toks := eng.Tokenizer.Encode(prompt, true)
			res, err := eng.Generate(GenerateRequest{
				PromptTokens: toks,
				MaxTokens:    maxTok,
				Sampling:     greedy,
			})
			if err != nil {
				t.Fatalf("[%s] Generate error: %v", v, err)
			}
			vr.TotalToks += len(res.Tokens)
			return stripTrailingSpecial(eng.Tokenizer.Decode(res.Tokens, true))
		}

		if runStep2 {
			// 2-1. Knowledge & Proper Noun QA (100)
			for _, tc := range qaTasks {
				sys := "You are a concise, accurate encyclopedia assistant. Answer directly with no extra explanation."
				if tc.Lang == "ja" {
					sys = "あなたは正確で簡潔な百科事典アシスタントです。余計な説明を省き、答えのみを簡潔に回答してください。"
				}
				out := genOne(sys, tc.Prompt, 32)
				ok := gradeQAAnswer(out, tc.Accept)
				vr.QAOutputs[tc.ID] = out
				vr.QAPassed[tc.ID] = ok
				if tc.Lang == "ja" {
					vr.QATotalJA++
					if ok {
						vr.QAPassJA++
					}
				} else {
					vr.QATotalEN++
					if ok {
						vr.QAPassEN++
					}
				}
			}

			// 2-2. Tool Calling & JSON Strictness (60)
			for _, tc := range toolTasks {
				out := genOne(pleToolSystemPrompt, tc.Prompt, 96)
				gr := gradeToolCall(out, tc)
				vr.ToolOutputs[tc.ID] = out
				vr.ToolGrades[tc.ID] = gr
				vr.ToolTotal++
				if gr.RawJSON {
					vr.ToolRawJSON++
				}
				if gr.ParsedJSON {
					vr.ToolParsed++
				}
				if gr.ToolMatch {
					vr.ToolNameOK++
				}
				if gr.ExactPass {
					vr.ToolExactOK++
				}
			}

			// 2-3. Coding Pass@1 (40)
			codeSys := "You are an expert Python programmer. Return ONLY a clean, self-contained Python implementation inside a single ```python code block with no extra commentary."
			for _, tc := range codeTasks {
				out := genOne(codeSys, tc.Prompt, 256)
				ok, _ := gradePythonTask(out, tc)
				vr.CodeOutputs[tc.ID] = out
				vr.CodePassed[tc.ID] = ok
				vr.CodeTotal++
				if ok {
					vr.CodePass++
				}
			}
		}

		if runStep3 {
			abSys := "You are a knowledgeable, accurate software engineer and technical writer. Give clear, concise, technically accurate answers."
			for _, tc := range abPrompts {
				out := genOne(abSys, tc.Prompt, 320)
				vr.ABOutputs[tc.ID] = out
			}
		}

		vr.ElapsedSec = time.Since(tStart).Seconds()
		runs[v] = vr
		t.Logf("[%s] Finished %d generated tokens in %.1fs (%.1f tok/s) | QA=%d/%d (JA %d/%d, EN %d/%d) | Tool=%d/%d (parsed %d, name %d) | Code=%d/%d",
			v, vr.TotalToks, vr.ElapsedSec, float64(vr.TotalToks)/math.Max(vr.ElapsedSec, 0.001),
			vr.QAPassJA+vr.QAPassEN, vr.QATotalJA+vr.QATotalEN, vr.QAPassJA, vr.QATotalJA, vr.QAPassEN, vr.QATotalEN,
			vr.ToolExactOK, vr.ToolTotal, vr.ToolParsed, vr.ToolNameOK, vr.CodePass, vr.CodeTotal)
		eng.Close()
	}

	rIQ4, rQ8, rBF := runs["IQ4_NL"], runs["Q8_0"], runs["BF16"]

	if runStep2 {
		t.Logf("")
		t.Logf("=== Step 2 Auto-Graded Task Benchmark Summary (temperature=0) ===")
		t.Logf("%-22s | %12s | %12s | %12s", "Task", "IQ4_NL", "Q8_0", "BF16")
		t.Logf("%-22s | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%)",
			"QA Japanese",
			rIQ4.QAPassJA, rIQ4.QATotalJA, 100*float64(rIQ4.QAPassJA)/float64(max(1, rIQ4.QATotalJA)),
			rQ8.QAPassJA, rQ8.QATotalJA, 100*float64(rQ8.QAPassJA)/float64(max(1, rQ8.QATotalJA)),
			rBF.QAPassJA, rBF.QATotalJA, 100*float64(rBF.QAPassJA)/float64(max(1, rBF.QATotalJA)))
		t.Logf("%-22s | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%)",
			"QA English",
			rIQ4.QAPassEN, rIQ4.QATotalEN, 100*float64(rIQ4.QAPassEN)/float64(max(1, rIQ4.QATotalEN)),
			rQ8.QAPassEN, rQ8.QATotalEN, 100*float64(rQ8.QAPassEN)/float64(max(1, rQ8.QATotalEN)),
			rBF.QAPassEN, rBF.QATotalEN, 100*float64(rBF.QAPassEN)/float64(max(1, rBF.QATotalEN)))
		t.Logf("%-22s | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%)",
			"QA Total (100)",
			rIQ4.QAPassJA+rIQ4.QAPassEN, rIQ4.QATotalJA+rIQ4.QATotalEN, 100*float64(rIQ4.QAPassJA+rIQ4.QAPassEN)/float64(max(1, rIQ4.QATotalJA+rIQ4.QATotalEN)),
			rQ8.QAPassJA+rQ8.QAPassEN, rQ8.QATotalJA+rQ8.QATotalEN, 100*float64(rQ8.QAPassJA+rQ8.QAPassEN)/float64(max(1, rQ8.QATotalJA+rQ8.QATotalEN)),
			rBF.QAPassJA+rBF.QAPassEN, rBF.QATotalJA+rBF.QATotalEN, 100*float64(rBF.QAPassJA+rBF.QAPassEN)/float64(max(1, rBF.QATotalJA+rBF.QATotalEN)))
		t.Logf("%-22s | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%)",
			"Tool Exact Pass (60)",
			rIQ4.ToolExactOK, rIQ4.ToolTotal, 100*float64(rIQ4.ToolExactOK)/float64(max(1, rIQ4.ToolTotal)),
			rQ8.ToolExactOK, rQ8.ToolTotal, 100*float64(rQ8.ToolExactOK)/float64(max(1, rQ8.ToolTotal)),
			rBF.ToolExactOK, rBF.ToolTotal, 100*float64(rBF.ToolExactOK)/float64(max(1, rBF.ToolTotal)))
		t.Logf("%-22s | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%) | %4d/%-3d(%4.1f%%)",
			"Coding Pass@1 (40)",
			rIQ4.CodePass, rIQ4.CodeTotal, 100*float64(rIQ4.CodePass)/float64(max(1, rIQ4.CodeTotal)),
			rQ8.CodePass, rQ8.CodeTotal, 100*float64(rQ8.CodePass)/float64(max(1, rQ8.CodeTotal)),
			rBF.CodePass, rBF.CodeTotal, 100*float64(rBF.CodePass)/float64(max(1, rBF.CodeTotal)))

		// Log per-question disagreements between IQ4_NL and BF16/Q8_0
		qaDiff, toolDiff, codeDiff := 0, 0, 0
		for _, tc := range qaTasks {
			if rIQ4.QAPassed[tc.ID] != rBF.QAPassed[tc.ID] || rIQ4.QAPassed[tc.ID] != rQ8.QAPassed[tc.ID] {
				qaDiff++
				t.Logf("  [QA diff %s] IQ4=%v(%q) | Q8=%v(%q) | BF16=%v(%q)",
					tc.ID, rIQ4.QAPassed[tc.ID], rIQ4.QAOutputs[tc.ID], rQ8.QAPassed[tc.ID], rQ8.QAOutputs[tc.ID], rBF.QAPassed[tc.ID], rBF.QAOutputs[tc.ID])
			}
		}
		for _, tc := range toolTasks {
			if rIQ4.ToolGrades[tc.ID].ExactPass != rBF.ToolGrades[tc.ID].ExactPass || rIQ4.ToolGrades[tc.ID].ExactPass != rQ8.ToolGrades[tc.ID].ExactPass {
				toolDiff++
				t.Logf("  [Tool diff %s] IQ4=%v(%s) | Q8=%v(%s) | BF16=%v(%s)",
					tc.ID, rIQ4.ToolGrades[tc.ID].ExactPass, rIQ4.ToolGrades[tc.ID].FailureNote,
					rQ8.ToolGrades[tc.ID].ExactPass, rQ8.ToolGrades[tc.ID].FailureNote,
					rBF.ToolGrades[tc.ID].ExactPass, rBF.ToolGrades[tc.ID].FailureNote)
			}
		}
		for _, tc := range codeTasks {
			if rIQ4.CodePassed[tc.ID] != rBF.CodePassed[tc.ID] || rIQ4.CodePassed[tc.ID] != rQ8.CodePassed[tc.ID] {
				codeDiff++
				t.Logf("  [Code diff %s (%s)] IQ4=%v | Q8=%v | BF16=%v",
					tc.ID, tc.FuncName, rIQ4.CodePassed[tc.ID], rQ8.CodePassed[tc.ID], rBF.CodePassed[tc.ID])
			}
		}
		t.Logf("Disagreement counts (pass/fail differs across 3 PLEs): QA=%d/100, Tool=%d/60, Code=%d/40", qaDiff, toolDiff, codeDiff)
	}

	if runStep3 {
		exactIQ4BF, exactIQ4Q8, exactQ8BF := 0, 0, 0
		for _, p := range abPrompts {
			if rIQ4.ABOutputs[p.ID] == rBF.ABOutputs[p.ID] {
				exactIQ4BF++
			}
			if rIQ4.ABOutputs[p.ID] == rQ8.ABOutputs[p.ID] {
				exactIQ4Q8++
			}
			if rQ8.ABOutputs[p.ID] == rBF.ABOutputs[p.ID] {
				exactQ8BF++
			}
		}
		t.Logf("")
		t.Logf("=== Step 3 Blind A/B Exact-Match Triage (%d prompts, temperature=0) ===", len(abPrompts))
		t.Logf("  IQ4_NL == BF16 exact match: %d/%d (%.1f%%) | differing: %d", exactIQ4BF, len(abPrompts), 100*float64(exactIQ4BF)/float64(len(abPrompts)), len(abPrompts)-exactIQ4BF)
		t.Logf("  IQ4_NL == Q8_0 exact match: %d/%d (%.1f%%) | differing: %d", exactIQ4Q8, len(abPrompts), 100*float64(exactIQ4Q8)/float64(len(abPrompts)), len(abPrompts)-exactIQ4Q8)
		t.Logf("  Q8_0   == BF16 exact match: %d/%d (%.1f%%) | differing: %d", exactQ8BF, len(abPrompts), 100*float64(exactQ8BF)/float64(len(abPrompts)), len(abPrompts)-exactQ8BF)

		if outDir != "" {
			if err := os.MkdirAll(outDir, 0o755); err != nil {
				t.Fatalf("mkdir %s: %v", outDir, err)
			}
			// Save full raw results
			rawB, _ := json.MarshalIndent(runs, "", "  ")
			_ = os.WriteFile(filepath.Join(outDir, "step2_step3_full.json"), rawB, 0o644)

			// Build randomized blind A/B packets for differing outputs (IQ4_NL vs BF16 and IQ4_NL vs Q8_0)
			writeBlindPacket := func(tag, leftName, rightName string, leftOut, rightOut map[string]string, seed int64) {
				rng := rand.New(rand.NewSource(seed))
				type blindItem struct {
					ID        string `json:"id"`
					Category  string `json:"category"`
					Prompt    string `json:"prompt"`
					ResponseA string `json:"response_a"`
					ResponseB string `json:"response_b"`
				}
				type blindKey struct {
					ID string `json:"id"`
					A  string `json:"a"`
					B  string `json:"b"`
				}
				var items []blindItem
				var keys []blindKey
				for _, p := range abPrompts {
					lo, ro := leftOut[p.ID], rightOut[p.ID]
					if lo == ro {
						continue
					}
					if rng.Intn(2) == 0 {
						items = append(items, blindItem{ID: p.ID, Category: p.Category, Prompt: p.Prompt, ResponseA: lo, ResponseB: ro})
						keys = append(keys, blindKey{ID: p.ID, A: leftName, B: rightName})
					} else {
						items = append(items, blindItem{ID: p.ID, Category: p.Category, Prompt: p.Prompt, ResponseA: ro, ResponseB: lo})
						keys = append(keys, blindKey{ID: p.ID, A: rightName, B: leftName})
					}
				}
				ib, _ := json.MarshalIndent(items, "", "  ")
				kb, _ := json.MarshalIndent(keys, "", "  ")
				_ = os.WriteFile(filepath.Join(outDir, "blind_"+tag+".json"), ib, 0o644)
				_ = os.WriteFile(filepath.Join(outDir, "blind_key_"+tag+".json"), kb, 0o644)
				t.Logf("  Wrote blind packet %s (%d differing items) to %s", tag, len(items), outDir)
			}
			writeBlindPacket("iq4_vs_bf16", "IQ4_NL", "BF16", rIQ4.ABOutputs, rBF.ABOutputs, 20261216)
			writeBlindPacket("iq4_vs_q8", "IQ4_NL", "Q8_0", rIQ4.ABOutputs, rQ8.ABOutputs, 20261217)
		}
	} else if outDir != "" {
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", outDir, err)
		}
		rawB, _ := json.MarshalIndent(runs, "", "  ")
		_ = os.WriteFile(filepath.Join(outDir, "step2_full.json"), rawB, 0o644)
	}
}
