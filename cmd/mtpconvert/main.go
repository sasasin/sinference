package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/sasasin/sinference/internal/mtpconvert"
)

func main() {
	inPath := flag.String("in", "", "input BF16 MTP GGUF path (e.g. mtp-Qwen3.8-Flash-Next-shared-BF16.gguf)")
	outPath := flag.String("out", "", "output sinference MTP GGUF path (e.g. mtp-q2_0.gguf)")
	expertType := flag.String("expert-type", "q2_0", "expert quantization type for both gate_up and down (q2_0, iq4_nl, q8_0)")
	gateUpTypeFlag := flag.String("gate-up-type", "", "override quantization type for gate_up_proj (q2_0, iq4_nl, q8_0)")
	downTypeFlag := flag.String("down-type", "", "override quantization type for down_proj (q2_0, iq4_nl, q8_0)")
	workers := flag.Int("workers", 0, "number of quantization worker goroutines (0 = all CPU cores)")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: %s -in <shared-BF16.gguf> -out <mtp.gguf> [-expert-type q2_0|iq4_nl|q8_0] [-gate-up-type ...] [-down-type ...] [-workers N]\n\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "Converts Unsloth/llama.cpp Qwen3.8-Flash-Next BF16 MTP GGUF into sinference-compatible quantized MTP GGUF.\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	if *inPath == "" || *outPath == "" {
		flag.Usage()
		os.Exit(2)
	}

	baseType, err := mtpconvert.ParseExpertType(*expertType)
	if err != nil {
		fmt.Fprintf(os.Stderr, "mtpconvert error: %v\n", err)
		os.Exit(2)
	}
	guType, dnType := baseType, baseType
	if *gateUpTypeFlag != "" {
		if guType, err = mtpconvert.ParseExpertType(*gateUpTypeFlag); err != nil {
			fmt.Fprintf(os.Stderr, "mtpconvert error: %v\n", err)
			os.Exit(2)
		}
	}
	if *downTypeFlag != "" {
		if dnType, err = mtpconvert.ParseExpertType(*downTypeFlag); err != nil {
			fmt.Fprintf(os.Stderr, "mtpconvert error: %v\n", err)
			os.Exit(2)
		}
	}

	stats, err := mtpconvert.Convert(mtpconvert.Options{
		InputPath:  *inPath,
		OutputPath: *outPath,
		GateUpType: guType,
		DownType:   dnType,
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
	fmt.Printf("Tensors: %d | Expert types: gate_up=%s down=%s | Blocks: %d | Elapsed: %.2fs\n",
		stats.TensorCount, guType, dnType, stats.QuantizedBlocks, stats.Elapsed.Seconds())
}
