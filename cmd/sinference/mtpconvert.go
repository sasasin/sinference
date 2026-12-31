package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/sasasin/sinference/internal/mtpconvert"
)

func runMTPConvert(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference mtpconvert", flag.ContinueOnError)
	fs.SetOutput(errOut)
	inPath := fs.String("in", "", "input BF16 MTP GGUF path (e.g. ./models/MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf)")
	outPath := fs.String("out", "", "output sinference MTP GGUF path (e.g. ./models/mtp-iq4_nl.gguf)")
	expertType := fs.String("expert-type", "q2_0", "expert quantization type for both gate_up and down (q2_0, iq4_nl, q8_0)")
	gateUpTypeFlag := fs.String("gate-up-type", "", "override quantization type for gate_up_proj (q2_0, iq4_nl, q8_0)")
	downTypeFlag := fs.String("down-type", "", "override quantization type for down_proj (q2_0, iq4_nl, q8_0)")
	workers := fs.Int("workers", 0, "number of quantization worker goroutines (0 = all CPU cores)")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference mtpconvert -in <shared-BF16.gguf> -out <mtp.gguf> [-expert-type q2_0|iq4_nl|q8_0] [-gate-up-type ...] [-down-type ...] [-workers N]\n\n")
		_, _ = fmt.Fprintf(errOut, "Converts Unsloth/llama.cpp Qwen3.8-Flash-Next BF16 MTP GGUF into sinference-compatible quantized MTP GGUF.\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	if *inPath == "" || *outPath == "" {
		fs.Usage()
		return 2
	}

	baseType, err := mtpconvert.ParseExpertType(*expertType)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
		return 2
	}
	guType, dnType := baseType, baseType
	if *gateUpTypeFlag != "" {
		if guType, err = mtpconvert.ParseExpertType(*gateUpTypeFlag); err != nil {
			_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
			return 2
		}
	}
	if *downTypeFlag != "" {
		if dnType, err = mtpconvert.ParseExpertType(*downTypeFlag); err != nil {
			_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
			return 2
		}
	}

	stats, err := mtpconvert.Convert(mtpconvert.Options{
		InputPath:  *inPath,
		OutputPath: *outPath,
		GateUpType: guType,
		DownType:   dnType,
		Workers:    *workers,
		Logf: func(format string, args ...any) {
			_, _ = fmt.Fprintf(errOut, "[mtpconvert] "+format+"\n", args...)
		},
	})
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
		return 1
	}

	fmt.Printf("Converted %s (%.2f MiB) -> %s (%.2f MiB)\n",
		*inPath, float64(stats.InputBytes)/(1024*1024),
		*outPath, float64(stats.OutputBytes)/(1024*1024))
	fmt.Printf("Tensors: %d | Expert types: gate_up=%s down=%s | Blocks: %d | Elapsed: %.2fs\n",
		stats.TensorCount, guType, dnType, stats.QuantizedBlocks, stats.Elapsed.Seconds())
	return 0
}
