package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/modelpath"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/oracle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

func runOracle(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference-qwen38fn-r9700 oracle", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference-qwen38fn-r9700 oracle [-model-dir <dir>] [-shard1 <s1.gguf>] [-shard2 <s2.gguf>] [-ple <ple.gguf|iq4_nl|q8_0|bf16>] [flags]\n\n")
		_, _ = fmt.Fprintf(errOut, "Runs the CPU FP32/FP64 reference forward oracle.\n\n")
		fs.PrintDefaults()
	}

	modelDir := fs.String("model-dir", "", "model search directory (default: SINFERENCE_MODELS_DIR or Hugging Face cache)")
	shard1 := fs.String("shard1", "", "path to GGUF shard 1 (default: auto-discover)")
	shard2 := fs.String("shard2", "", "path to GGUF shard 2 (default: auto-discover)")
	ple := fs.String("ple", "", "path or quant (iq4_nl|q8_0|bf16) for PLE GGUF (default: auto-discover)")
	espPath := fs.String("esp", "", "optional path to ESP control vector GGUF (empty to disable)")
	prompt := fs.String("prompt", "What is the capital of Japan? Answer in one short sentence.", "user prompt")
	maxTok := fs.Int("max-tokens", 24, "maximum tokens to generate")
	think := fs.Bool("think", false, "enable <think> block")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	s1Path, err := modelpath.ResolveShard1(*modelDir, *shard1)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "model file error: %v\n", err)
		return 2
	}
	s2Path, err := modelpath.ResolveShard2(*modelDir, *shard2)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "model file error: %v\n", err)
		return 2
	}
	plePath, _, err := modelpath.ResolvePLE(*modelDir, *ple)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "model file error: %v\n", err)
		return 2
	}
	useESP := strings.TrimSpace(*espPath) != ""
	if useESP {
		if err := checkRegularFile("-esp", *espPath); err != nil {
			_, _ = fmt.Fprintf(errOut, "model file error: %v\n", err)
			return 2
		}
	}

	tLoad := time.Now()
	paths := oracle.LoadPaths{
		Shard1: s1Path,
		Shard2: s2Path,
		PLE:    plePath,
		ESP:    *espPath,
	}
	m, err := oracle.LoadModel(paths)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "LoadModel error: %v\n", err)
		return 1
	}
	defer m.Close()
	fmt.Printf("Loaded qwen4exp model in %.2fs (esp=%v)\n", time.Since(tLoad).Seconds(), useESP)

	formatted := tokenizer.FormatChatPrompt("", *prompt, *think)
	promptIDs := m.Tokenizer.Encode(formatted, true)
	fmt.Printf("Prompt (%d tokens): %q\n", len(promptIDs), *prompt)

	st := oracle.NewState(m.Cfg)
	tPrefill := time.Now()
	var logits []float32
	for i, tid := range promptIDs {
		logits, err = m.ForwardToken(st, tid, i == len(promptIDs)-1, useESP)
		if err != nil {
			_, _ = fmt.Fprintf(errOut, "prefill token %d error: %v\n", i, err)
			return 1
		}
	}
	fmt.Printf("Prefill %d tokens in %.2fs (%.2f tok/s)\n",
		len(promptIDs), time.Since(tPrefill).Seconds(), float64(len(promptIDs))/time.Since(tPrefill).Seconds())

	fmt.Print("Output: ")
	var genIDs []int32
	tDec := time.Now()
	for step := 0; step < *maxTok; step++ {
		nextID, maxLogit := oracle.Argmax(logits)
		_ = maxLogit
		if nextID == tokenizer.TokenEOS || nextID == tokenizer.TokenBOS {
			break
		}
		genIDs = append(genIDs, nextID)
		fmt.Print(string(m.Tokenizer.DecodeTokenBytes(nextID)))
		logits, err = m.ForwardToken(st, nextID, true, useESP)
		if err != nil {
			_, _ = fmt.Fprintf(errOut, "\ndecode step %d error: %v\n", step, err)
			return 1
		}
	}
	fmt.Printf("\nGenerated %d tokens in %.2fs (%.2f tok/s)\n",
		len(genIDs), time.Since(tDec).Seconds(), float64(len(genIDs))/time.Since(tDec).Seconds())
	return 0
}
