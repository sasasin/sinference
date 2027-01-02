package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stderr))
}

func printTopUsage(w io.Writer) {
	_, _ = fmt.Fprintf(w, "Usage: sinference-qwen38fn-r9700 <command> [flags]\n\n")
	_, _ = fmt.Fprintf(w, "Commands:\n")
	_, _ = fmt.Fprintf(w, "  serve        Start the 3-tier Raw HSA / RDNA4 LLM inference HTTP server (OpenAI / Anthropic API)\n")
	_, _ = fmt.Fprintf(w, "  mtpconvert   Convert Unsloth BF16 MTP GGUF into sinference quantized MTP GGUF\n")
	_, _ = fmt.Fprintf(w, "  oracle       Run the CPU FP32/FP64 reference forward oracle\n")
	_, _ = fmt.Fprintf(w, "  hsaprobe     Run Raw HSA / RDNA4 GPU microprobes\n")
	_, _ = fmt.Fprintf(w, "  doctor       Inspect OS/BIOS/FW/io_uring health and run side-effect probes\n")
	_, _ = fmt.Fprintf(w, "  help         Show help for a subcommand (e.g. 'sinference-qwen38fn-r9700 help serve')\n")
	_, _ = fmt.Fprintf(w, "\nRun 'sinference-qwen38fn-r9700 <command> -h' for command-specific flags.\n")
}

func run(args []string, errOut io.Writer) int {
	if len(args) == 0 {
		printTopUsage(errOut)
		return 2
	}
	sub := args[0]
	rest := args[1:]

	switch sub {
	case "-h", "--help":
		printTopUsage(errOut)
		return 0
	case "help":
		if len(rest) == 0 {
			printTopUsage(errOut)
			return 0
		}
		return run([]string{rest[0], "-h"}, errOut)
	case "serve":
		return runServe(rest, errOut)
	case "mtpconvert":
		return runMTPConvert(rest, errOut)
	case "oracle":
		return runOracle(rest, errOut)
	case "hsaprobe":
		return runHSAProbe(rest, errOut)
	case "doctor":
		return runDoctor(rest, errOut)
	default:
		_, _ = fmt.Fprintf(errOut, "unknown command %q\n\n", sub)
		printTopUsage(errOut)
		return 2
	}
}
