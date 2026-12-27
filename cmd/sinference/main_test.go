package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/diag"
	"github.com/sasasin/sinference/internal/engine"
)

func TestValidateMemoryFlags(t *testing.T) {
	// Valid defaults & manual overrides
	if err := validateMemoryFlags(30, 0, 32768, 262144, "int8"); err != nil {
		t.Fatalf("valid defaults rejected: %v", err)
	}
	if err := validateMemoryFlags(0, 20, 16384, 1048576, "k8v4"); err != nil {
		t.Fatalf("valid manual overrides rejected: %v", err)
	}
	if err := validateMemoryFlags(15, 0, 32768, 262144, "q4_0"); err != nil {
		t.Fatalf("valid q4_0 rejected: %v", err)
	}
	// Invalid values
	if err := validateMemoryFlags(-1, 0, 32768, 262144, "int8"); err == nil {
		t.Fatalf("expected error for negative pressure-unload-s")
	}
	if err := validateMemoryFlags(30, -1, 32768, 262144, "int8"); err == nil {
		t.Fatalf("expected error for negative max-vram-segs")
	}
	if err := validateMemoryFlags(30, 0, 0, 262144, "int8"); err == nil {
		t.Fatalf("expected error for kv-resident <= 0")
	}
	if err := validateMemoryFlags(30, 0, 32768, 512, "int8"); err == nil {
		t.Fatalf("expected error for max-ctx < 2048")
	}
	if err := validateMemoryFlags(30, 0, 32768, 262144, "fp8"); err == nil {
		t.Fatalf("expected error for invalid kv-quant")
	}
}

func TestValidateServerFlags(t *testing.T) {
	if err := validateServerFlags(0, 30); err != nil {
		t.Fatalf("valid defaults rejected: %v", err)
	}
	if err := validateServerFlags(4, 0); err != nil {
		t.Fatalf("valid max-queue=4, queue-timeout=0 rejected: %v", err)
	}
	if err := validateServerFlags(-1, 30); err == nil {
		t.Fatalf("expected error for negative max-queue")
	}
	if err := validateServerFlags(0, -1); err == nil {
		t.Fatalf("expected error for negative queue-timeout")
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
			PLE:    touch("ple.gguf"),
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
		{"empty ple", func(a *modelFileArgs) { a.PLE = "" }, "-ple"},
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
		{"help serve", []string{"help", "serve"}, 0, "Memory budget flags"},
		{"help serve max-queue", []string{"help", "serve"}, 0, "-max-queue"},
		{"help serve queue-timeout", []string{"help", "serve"}, 0, "-queue-timeout"},
		{"help serve diag", []string{"help", "serve"}, 0, "-diag"},
		{"serve invalid diag", []string{"serve", "-diag", "bogus"}, 2, `unknown -diag category "bogus"`},
		{"serve mixed off and req diag", []string{"serve", "-diag", "off,req"}, 2, "cannot combine off/none"},
		{"serve valid diag all reaches file validation", []string{"serve", "-diag", "all"}, 2, "-shard1 is required"},
		{"serve valid diag subset reaches file validation", []string{"serve", "-diag", "req,elastic"}, 2, "-shard1 is required"},
		{"serve valid diag vulkan reaches file validation", []string{"serve", "-diag", "vulkan"}, 2, "-shard1 is required"},
		{"serve repeatable diag reaches file validation", []string{"serve", "-diag", "req", "-diag", "lifecycle"}, 2, "-shard1 is required"},
		{"serve negative max-queue", []string{"serve", "-max-queue", "-1"}, 2, "-max-queue must be >= 0"},
		{"serve negative queue-timeout", []string{"serve", "-queue-timeout", "-5"}, 2, "-queue-timeout must be >= 0"},
		{"serve removed vram-keep-mib", []string{"serve", "-vram-keep-mib", "2048"}, 2, "flag provided but not defined: -vram-keep-mib"},
		{"serve removed shard3", []string{"serve", "-shard3", "foo.gguf"}, 2, "flag provided but not defined: -shard3"},
		{"oracle removed shard3", []string{"oracle", "-shard3", "foo.gguf"}, 2, "flag provided but not defined: -shard3"},
		{"help mtpconvert", []string{"help", "mtpconvert"}, 0, "Usage: sinference mtpconvert"},
		{"help oracle", []string{"help", "oracle"}, 0, "Usage: sinference oracle"},
		{"help hsaprobe", []string{"help", "hsaprobe"}, 0, "Usage: sinference hsaprobe"},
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

func TestDiagFlagRepeatableAndReset(t *testing.T) {
	var f diagFlag
	if f.String() != "off" || f.mask != diag.None {
		t.Fatalf("default diagFlag = %q (%v), want off", f.String(), f.mask)
	}
	if err := f.Set("req"); err != nil {
		t.Fatalf("Set(req): %v", err)
	}
	if err := f.Set("elastic,lifecycle"); err != nil {
		t.Fatalf("Set(elastic,lifecycle): %v", err)
	}
	if f.mask != diag.Req|diag.Elastic|diag.Lifecycle || f.String() != "req,elastic,lifecycle" {
		t.Fatalf("after partial Set = %q (%v), want req,elastic,lifecycle", f.String(), f.mask)
	}
	if err := f.Set("vulkan"); err != nil {
		t.Fatalf("Set(vulkan): %v", err)
	}
	if f.mask != diag.All || f.String() != "all" {
		t.Fatalf("after repeatable Set = %q (%v), want all", f.String(), f.mask)
	}
	if err := f.Set("off"); err != nil {
		t.Fatalf("Set(off): %v", err)
	}
	if f.mask != diag.None || f.String() != "off" {
		t.Fatalf("after reset off = %q (%v), want off", f.String(), f.mask)
	}
}

func TestApplyVulkanDiagEnv(t *testing.T) {
	restoreEnv := func() {
		origVal, existed := os.LookupEnv(mesaIgnoreConformanceEnv)
		t.Cleanup(func() {
			if existed {
				_ = os.Setenv(mesaIgnoreConformanceEnv, origVal)
			} else {
				_ = os.Unsetenv(mesaIgnoreConformanceEnv)
			}
		})
	}
	restoreEnv()

	// 1. Default (diag=off) with unset env -> suppresses Mesa conformance warning (=1).
	_ = os.Unsetenv(mesaIgnoreConformanceEnv)
	applyVulkanDiagEnv(diag.None)
	if got := os.Getenv(mesaIgnoreConformanceEnv); got != "1" {
		t.Fatalf("diag=off unset env: got %q, want %q", got, "1")
	}

	// 2. Default (diag=off) with explicit user env=0 -> respects user's explicit env.
	_ = os.Setenv(mesaIgnoreConformanceEnv, "0")
	applyVulkanDiagEnv(diag.Req)
	if got := os.Getenv(mesaIgnoreConformanceEnv); got != "0" {
		t.Fatalf("diag=req with explicit env=0: got %q, want %q", got, "0")
	}

	// 3. Explicit -diag vulkan overrides even existing env=1 -> sets =0.
	_ = os.Setenv(mesaIgnoreConformanceEnv, "1")
	applyVulkanDiagEnv(diag.Vulkan)
	if got := os.Getenv(mesaIgnoreConformanceEnv); got != "0" {
		t.Fatalf("diag=vulkan with env=1: got %q, want %q", got, "0")
	}

	// 4. -diag all sets =0 even when env was unset.
	_ = os.Unsetenv(mesaIgnoreConformanceEnv)
	applyVulkanDiagEnv(diag.All)
	if got := os.Getenv(mesaIgnoreConformanceEnv); got != "0" {
		t.Fatalf("diag=all with unset env: got %q, want %q", got, "0")
	}
}
