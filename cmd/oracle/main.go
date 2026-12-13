package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sasasin/sinference/internal/oracle"
	"github.com/sasasin/sinference/internal/tokenizer"
)

func checkOracleFile(flagName, path string) error {
	st, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("%s: %q not accessible: %w", flagName, path, err)
	}
	if st.IsDir() {
		return fmt.Errorf("%s: %q is a directory, expected a file", flagName, path)
	}
	return nil
}

func main() {
	shard1 := flag.String("shard1", "", "path to GGUF shard 1 (required)")
	shard2 := flag.String("shard2", "", "path to GGUF shard 2 (required)")
	shard3 := flag.String("shard3", "", "path to GGUF shard 3 / PLE (required)")
	espPath := flag.String("esp", "", "optional path to ESP control vector GGUF (empty to disable)")
	prompt := flag.String("prompt", "What is the capital of Japan? Answer in one short sentence.", "user prompt")
	maxTok := flag.Int("max-tokens", 24, "maximum tokens to generate")
	think := flag.Bool("think", false, "enable <think> block")
	flag.Parse()

	for _, r := range []struct{ flag, path string }{
		{"-shard1", *shard1},
		{"-shard2", *shard2},
		{"-shard3", *shard3},
	} {
		if strings.TrimSpace(r.path) == "" {
			fmt.Fprintf(os.Stderr, "model file error: %s is required\n", r.flag)
			os.Exit(2)
		}
		if err := checkOracleFile(r.flag, r.path); err != nil {
			fmt.Fprintf(os.Stderr, "model file error: %v\n", err)
			os.Exit(2)
		}
	}
	useESP := strings.TrimSpace(*espPath) != ""
	if useESP {
		if err := checkOracleFile("-esp", *espPath); err != nil {
			fmt.Fprintf(os.Stderr, "model file error: %v\n", err)
			os.Exit(2)
		}
	}

	tLoad := time.Now()
	paths := oracle.LoadPaths{
		Shard1: *shard1,
		Shard2: *shard2,
		Shard3: *shard3,
		ESP:    *espPath,
	}
	m, err := oracle.LoadModel(paths)
	if err != nil {
		fmt.Fprintf(os.Stderr, "LoadModel error: %v\n", err)
		os.Exit(1)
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
			fmt.Fprintf(os.Stderr, "prefill token %d error: %v\n", i, err)
			os.Exit(1)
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
			fmt.Fprintf(os.Stderr, "\ndecode step %d error: %v\n", step, err)
			os.Exit(1)
		}
	}
	fmt.Printf("\nGenerated %d tokens in %.2fs (%.2f tok/s)\n",
		len(genIDs), time.Since(tDec).Seconds(), float64(len(genIDs))/time.Since(tDec).Seconds())
}
