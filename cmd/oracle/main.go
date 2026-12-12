package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/sasasin/sinference/internal/oracle"
	"github.com/sasasin/sinference/internal/tokenizer"
)

const (
	defaultShard1 = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	defaultShard2 = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	defaultShard3 = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	defaultESP    = "/home/sasasin/.local/share/strata/Strata-data/control/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
)

func main() {
	prompt := flag.String("prompt", "What is the capital of Japan? Answer in one short sentence.", "user prompt")
	maxTok := flag.Int("max-tokens", 24, "maximum tokens to generate")
	think := flag.Bool("think", false, "enable <think> block")
	esp := flag.Bool("esp", false, "enable ESP control vector (layers 4..44)")
	flag.Parse()

	tLoad := time.Now()
	paths := oracle.LoadPaths{
		Shard1: defaultShard1,
		Shard2: defaultShard2,
		Shard3: defaultShard3,
	}
	if *esp {
		paths.ESP = defaultESP
	}
	m, err := oracle.LoadModel(paths)
	if err != nil {
		fmt.Fprintf(os.Stderr, "LoadModel error: %v\n", err)
		os.Exit(1)
	}
	defer m.Close()
	fmt.Printf("Loaded qwen4exp model in %.2fs (esp=%v)\n", time.Since(tLoad).Seconds(), *esp)

	formatted := tokenizer.FormatChatPrompt("", *prompt, *think)
	promptIDs := m.Tokenizer.Encode(formatted, true)
	fmt.Printf("Prompt (%d tokens): %q\n", len(promptIDs), *prompt)

	st := oracle.NewState(m.Cfg)
	tPrefill := time.Now()
	var logits []float32
	for i, tid := range promptIDs {
		logits, err = m.ForwardToken(st, tid, i == len(promptIDs)-1, *esp)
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
		logits, err = m.ForwardToken(st, nextID, true, *esp)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\ndecode step %d error: %v\n", step, err)
			os.Exit(1)
		}
	}
	fmt.Printf("\nGenerated %d tokens in %.2fs (%.2f tok/s)\n",
		len(genIDs), time.Since(tDec).Seconds(), float64(len(genIDs))/time.Since(tDec).Seconds())
}
