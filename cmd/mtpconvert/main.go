package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/sasasin/sinference/internal/mtpconvert"
)

func main() {
	inPath := flag.String("in", "", "input BF16 MTP GGUF path (e.g. mtp-Qwen3.8-Flash-Next-shared-BF16.gguf)")
	outPath := flag.String("out", "", "output sinference MTP Q2_0 GGUF path (e.g. mtp-q2_0.gguf)")
	workers := flag.Int("workers", 0, "number of quantization worker goroutines (0 = all CPU cores)")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: %s -in <shared-BF16.gguf> -out <mtp-q2_0.gguf> [-workers N]\n\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "Converts Unsloth/llama.cpp Qwen3.8-Flash-Next BF16 MTP GGUF into sinference-compatible Q2_0 (Type 42) mtp-q2_0.gguf.\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	if *inPath == "" || *outPath == "" {
		flag.Usage()
		os.Exit(2)
	}

	stats, err := mtpconvert.Convert(mtpconvert.Options{
		InputPath:  *inPath,
		OutputPath: *outPath,
		Workers:    *workers,
		Logf: func(format string, args ...any) {
			fmt.Fprintf(os.Stderr, "[mtpconvert] "+format+"\n", args...)
		},
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "mtpconvert error: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("Converted %s (%.2f MiB) -> %s (%.2f MiB)\n",
		*inPath, float64(stats.InputBytes)/(1024*1024),
		*outPath, float64(stats.OutputBytes)/(1024*1024))
	fmt.Printf("Tensors: %d | Q2_0 blocks: %d | Elapsed: %.2fs\n",
		stats.TensorCount, stats.QuantizedBlocks, stats.Elapsed.Seconds())
}
