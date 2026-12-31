package main

import (
	"bytes"
	"context"
	"os/exec"
	"strings"
)

// CheckISAResult records whether a candidate instruction encodes on gfx1201.
type CheckISAResult struct {
	Instruction string `json:"instruction"`
	Supported   bool   `json:"supported"`
	Encoding    string `json:"encoding,omitempty"`
	Error       string `json:"error,omitempty"`
}

func splitNonEmptyLines(s string) []string {
	var out []string
	for _, line := range strings.Split(s, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		out = append(out, line)
	}
	return out
}

func parseLLVMMCOutput(inst, stdout, stderr string, runErr error) CheckISAResult {
	if runErr == nil {
		var enc string
		for _, line := range strings.Split(stdout, "\n") {
			if _, after, ok := strings.Cut(line, "encoding:"); ok {
				enc = strings.TrimSpace(after)
				break
			}
		}
		return CheckISAResult{
			Instruction: inst,
			Supported:   true,
			Encoding:    enc,
		}
	}
	errMsg := strings.TrimSpace(stderr)
	for _, line := range strings.Split(errMsg, "\n") {
		if _, after, ok := strings.Cut(line, "error:"); ok {
			errMsg = strings.TrimSpace(after)
			break
		}
	}
	if errMsg == "" {
		errMsg = runErr.Error()
	}
	return CheckISAResult{
		Instruction: inst,
		Supported:   false,
		Error:       errMsg,
	}
}

func checkISAInstructions(llvmMC string, lines []string) ([]CheckISAResult, error) {
	results := make([]CheckISAResult, 0, len(lines))
	for _, inst := range lines {
		cmd := exec.CommandContext(context.Background(), llvmMC, "-arch=amdgcn", "-mcpu=gfx1201", "-show-encoding")
		cmd.Stdin = strings.NewReader(inst + "\n")
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		err := cmd.Run()
		results = append(results, parseLLVMMCOutput(inst, outBuf.String(), errBuf.String(), err))
	}
	return results, nil
}
