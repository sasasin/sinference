package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/modelpath"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/mtpconvert"
)

func expertTypeCLIString(t gguf.TensorType) string {
	switch t {
	case gguf.TypeIQ4_NL:
		return "iq4_nl"
	case gguf.TypeQ2_0:
		return "q2_0"
	case gguf.TypeQ8_0:
		return "q8_0"
	default:
		return strings.ToLower(t.String())
	}
}

func resolveMTPConvertTypes(expertType, gateUpFlag, downFlag string) (guType, dnType gguf.TensorType, err error) {
	baseType, err := mtpconvert.ParseExpertType(expertType)
	if err != nil {
		return 0, 0, err
	}
	guType, dnType = baseType, baseType
	if gateUpFlag != "" {
		if guType, err = mtpconvert.ParseExpertType(gateUpFlag); err != nil {
			return 0, 0, err
		}
	}
	if downFlag != "" {
		if dnType, err = mtpconvert.ParseExpertType(downFlag); err != nil {
			return 0, 0, err
		}
	}
	return guType, dnType, nil
}

func runMTPConvert(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference-qwen38fn-r9700 mtpconvert", flag.ContinueOnError)
	fs.SetOutput(errOut)
	modelDir := fs.String("model-dir", "", "model search directory (default: SINFERENCE_MODELS_DIR or Hugging Face cache)")
	inPath := fs.String("in", "", "input BF16 MTP GGUF path (default: auto-discover from -model-dir or Hugging Face cache)")
	outPath := fs.String("out", "", "output sinference MTP GGUF path (default: $XDG_CACHE_HOME/sinference/mtp/mtp-<type>.gguf)")
	expertType := fs.String("expert-type", modelpath.DefaultMTPType, "expert quantization type for both gate_up and down (iq4_nl, q2_0, q8_0)")
	gateUpTypeFlag := fs.String("gate-up-type", "", "override quantization type for gate_up_proj (iq4_nl, q2_0, q8_0)")
	downTypeFlag := fs.String("down-type", "", "override quantization type for down_proj (iq4_nl, q2_0, q8_0)")
	workers := fs.Int("workers", 0, "number of quantization worker goroutines (0 = all CPU cores)")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference-qwen38fn-r9700 mtpconvert [-model-dir <dir>] [-in <shared-BF16.gguf>] [-out <mtp.gguf>] [-expert-type iq4_nl|q2_0|q8_0] [-gate-up-type ...] [-down-type ...] [-workers N]\n\n")
		_, _ = fmt.Fprintf(errOut, "Converts Unsloth/llama.cpp Qwen3.8-Flash-Next BF16 MTP GGUF into sinference-compatible quantized MTP GGUF.\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	guType, dnType, err := resolveMTPConvertTypes(*expertType, *gateUpTypeFlag, *downTypeFlag)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
		return 2
	}

	resolvedIn, err := modelpath.ResolveMTPBF16(*modelDir, *inPath)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
		return 2
	}
	resolvedOut := strings.TrimSpace(*outPath)
	if resolvedOut == "" {
		resolvedOut, err = modelpath.DefaultMTPOutputPath(expertTypeCLIString(guType), expertTypeCLIString(dnType))
		if err != nil {
			_, _ = fmt.Fprintf(errOut, "mtpconvert error: %v\n", err)
			return 2
		}
	}

	stats, err := mtpconvert.Convert(mtpconvert.Options{
		InputPath:  resolvedIn,
		OutputPath: resolvedOut,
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
		resolvedIn, float64(stats.InputBytes)/(1024*1024),
		resolvedOut, float64(stats.OutputBytes)/(1024*1024))
	fmt.Printf("Tensors: %d | Expert types: gate_up=%s down=%s | Blocks: %d | Elapsed: %.2fs\n",
		stats.TensorCount, guType, dnType, stats.QuantizedBlocks, stats.Elapsed.Seconds())
	return 0
}
