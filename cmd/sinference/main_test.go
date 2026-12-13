package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/engine"
)

func TestValidateElasticFlagsMutualExclusion(t *testing.T) {
	// Valid: purely static flags
	if err := validateElasticFlags(map[string]bool{"vram-keep-mib": true, "max-vram-segs": true}, 0, 0, 30); err != nil {
		t.Fatalf("static-only flags rejected: %v", err)
	}
	// Valid: purely elastic flags
	if err := validateElasticFlags(map[string]bool{"elastic-vram-keep-mib": true, "elastic-sysram-keep-mib": true}, 1280, 4096, 30); err != nil {
		t.Fatalf("elastic-only flags rejected: %v", err)
	}
	// Invalid: elastic + --vram-keep-mib
	err := validateElasticFlags(map[string]bool{"elastic-vram-keep-mib": true, "vram-keep-mib": true}, 1280, 0, 30)
	if err == nil || !strings.Contains(err.Error(), "--vram-keep-mib") {
		t.Fatalf("expected mutual exclusion error for --vram-keep-mib, got %v", err)
	}
	// Invalid: elastic + --max-vram-segs
	err = validateElasticFlags(map[string]bool{"elastic-sysram-keep-mib": true, "max-vram-segs": true}, 0, 4096, 30)
	if err == nil || !strings.Contains(err.Error(), "--max-vram-segs") {
		t.Fatalf("expected mutual exclusion error for --max-vram-segs, got %v", err)
	}
	// Invalid: negative pressure unload seconds
	if err := validateElasticFlags(map[string]bool{}, 0, 0, -1); err == nil {
		t.Fatalf("expected error for negative pressure-unload-s")
	}
}

func TestValidateModelFiles(t *testing.T) {
	dir := t.TempDir()
	touch := func(name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("ok"), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return p
	}
	base := func() modelFileArgs {
		return modelFileArgs{
			Shard1: touch("s1.gguf"),
			Shard2: touch("s2.gguf"),
			Shard3: touch("s3.gguf"),
			MTP:    touch("mtp.gguf"),
			MMProj: touch("mmproj.gguf"),
		}
	}

	// 1. Valid with only required files (ESP, DraftVocab, Profile omitted)
	if err := validateModelFiles(base()); err != nil {
		t.Fatalf("required-only args rejected: %v", err)
	}

	// 2. Valid with all optional files present
	full := base()
	full.ESP = touch("esp.gguf")
	full.DraftVocab = touch("vocab.bin")
	full.Profile = touch("profile.bin")
	full.ControlVectors = []engine.ControlVectorSpec{{Path: touch("cv.gguf"), Scale: 0.5}}
	if err := validateModelFiles(full); err != nil {
		t.Fatalf("full args rejected: %v", err)
	}

	// 3. Missing required flags must fail
	missingCases := []struct {
		name  string
		mut   func(*modelFileArgs)
		match string
	}{
		{"empty shard1", func(a *modelFileArgs) { a.Shard1 = "" }, "-shard1"},
		{"empty shard2", func(a *modelFileArgs) { a.Shard2 = "" }, "-shard2"},
		{"empty shard3", func(a *modelFileArgs) { a.Shard3 = "" }, "-shard3"},
		{"empty mtp", func(a *modelFileArgs) { a.MTP = "" }, "-mtp"},
		{"empty mmproj", func(a *modelFileArgs) { a.MMProj = "" }, "-mmproj"},
		{"missing shard1", func(a *modelFileArgs) { a.Shard1 = filepath.Join(dir, "nope.gguf") }, "-shard1"},
		{"missing mtp", func(a *modelFileArgs) { a.MTP = filepath.Join(dir, "nope.gguf") }, "-mtp"},
		{"missing mmproj", func(a *modelFileArgs) { a.MMProj = filepath.Join(dir, "nope.gguf") }, "-mmproj"},
		{"dir as shard2", func(a *modelFileArgs) { a.Shard2 = dir }, "-shard2"},
		{"missing esp", func(a *modelFileArgs) { a.ESP = filepath.Join(dir, "nope.gguf") }, "-esp"},
		{"missing draft-vocab", func(a *modelFileArgs) { a.DraftVocab = filepath.Join(dir, "nope.bin") }, "-draft-vocab"},
		{"missing profile", func(a *modelFileArgs) { a.Profile = filepath.Join(dir, "nope.bin") }, "-profile"},
		{"missing cvec", func(a *modelFileArgs) {
			a.ControlVectors = []engine.ControlVectorSpec{{Path: filepath.Join(dir, "nope.gguf"), Scale: 1.0}}
		}, "-control-vector-scaled"},
	}
	for _, tc := range missingCases {
		a := base()
		tc.mut(&a)
		err := validateModelFiles(a)
		if err == nil || !strings.Contains(err.Error(), tc.match) {
			t.Errorf("%s: expected error containing %q, got %v", tc.name, tc.match, err)
		}
	}
}

func TestSubcommandDispatch(t *testing.T) {
	cases := []struct {
		name     string
		args     []string
		wantCode int
		wantOut  string
	}{
		{"no args", nil, 2, "Usage: sinference <command>"},
		{"top help flag", []string{"-h"}, 0, "serve"},
		{"help cmd", []string{"help"}, 0, "mtpconvert"},
		{"help serve", []string{"help", "serve"}, 0, "Usage: sinference serve"},
		{"help mtpconvert", []string{"help", "mtpconvert"}, 0, "Usage: sinference mtpconvert"},
		{"help oracle", []string{"help", "oracle"}, 0, "Usage: sinference oracle"},
		{"help vkprobe", []string{"help", "vkprobe"}, 0, "Usage: sinference vkprobe"},
		{"unknown cmd", []string{"bogus"}, 2, `unknown command "bogus"`},
		{"serve missing required", []string{"serve"}, 2, "-shard1 is required"},
		{"serve bool space arg", []string{"serve", "-lazy-load", "true", "-idle-unload", "600"}, 2, "unexpected positional arguments"},
		{"mtpconvert missing required", []string{"mtpconvert"}, 2, "Usage: sinference mtpconvert"},
		{"oracle missing required", []string{"oracle"}, 2, "-shard1 is required"},
	}
	for _, tc := range cases {
		var buf bytes.Buffer
		got := run(tc.args, &buf)
		if got != tc.wantCode {
			t.Errorf("%s: exit code=%d, want %d (out=%q)", tc.name, got, tc.wantCode, buf.String())
		}
		if !strings.Contains(buf.String(), tc.wantOut) {
			t.Errorf("%s: output %q does not contain %q", tc.name, buf.String(), tc.wantOut)
		}
	}
}
