package main

import (
	"bytes"
	"encoding/binary"
	"flag"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference-core/diag"
	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/modelpath"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

func isolateModelEnv(t *testing.T) (tmp, hfHub, xdgCache string) {
	t.Helper()
	tmp = t.TempDir()
	hfHome := filepath.Join(tmp, "hf")
	hfHub = filepath.Join(hfHome, "hub")
	xdgCache = filepath.Join(tmp, "cache")
	t.Setenv("HOME", tmp)
	t.Setenv("HF_HOME", hfHome)
	t.Setenv("XDG_CACHE_HOME", xdgCache)
	t.Setenv("XDG_DATA_HOME", filepath.Join(tmp, "data"))
	t.Setenv("SINFERENCE_MODELS_DIR", "")
	return tmp, hfHub, xdgCache
}

func touchFile(t *testing.T, path string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte("ok"), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return path
}

func writeSyntheticBF16MTP(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	const (
		dim   = 64
		hcDim = 128
		rank  = 32
		ffDim = 64
		nExp  = 4
	)
	type srcTensor struct {
		name string
		dims []uint64
		typ  gguf.TensorType
		data []byte
	}
	var srcs []srcTensor
	addF32 := func(name string, dims []uint64, val float32) {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		b := make([]byte, n*4)
		for i := range int(n) {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(val))
		}
		srcs = append(srcs, srcTensor{name: "blk.48." + name, dims: dims, typ: gguf.TypeF32, data: b})
	}
	addBF16 := func(name string, dims []uint64, val float32) {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		b := make([]byte, n*2)
		bits := quant.F32ToBF16(val)
		for i := range int(n) {
			binary.LittleEndian.PutUint16(b[i*2:], bits)
		}
		srcs = append(srcs, srcTensor{name: "blk.48." + name, dims: dims, typ: gguf.TypeBF16, data: b})
	}

	addF32("nextn.enorm.weight", []uint64{dim}, 1.0)
	addF32("nextn.hnorm.weight", []uint64{hcDim}, 1.0)
	addF32("nextn.hc_head_norm.weight", []uint64{hcDim}, 1.0)
	addF32("hc_attn_norm.weight", []uint64{hcDim}, 1.0)
	addF32("hc_ffn_norm.weight", []uint64{hcDim}, 1.0)
	addF32("attn_q_norm.weight", []uint64{32}, 1.0)
	addF32("attn_k_norm.weight", []uint64{32}, 1.0)
	addF32("indexer.q_norm.weight", []uint64{16}, 1.0)
	addF32("indexer.k_norm.weight", []uint64{16}, 1.0)
	addBF16("nextn.eh_proj.weight", []uint64{2 * dim, dim}, 0.25)
	addBF16("indexer.q_proj.weight", []uint64{dim, 16}, 0.25)
	addBF16("indexer.k_proj.weight", []uint64{dim, 8}, 0.25)
	addF32("ffn_gate_inp.weight", []uint64{dim, nExp}, 0.125)
	addF32("ffn_gate_inp_shexp.weight", []uint64{dim, 1}, 0.125)
	addBF16("nextn.hc_head_down.weight", []uint64{hcDim, rank}, 0.25)
	addBF16("nextn.hc_head_up.weight", []uint64{rank, hcDim}, 0.25)
	addBF16("hc_attn_inject.weight", []uint64{hcDim, 4}, 0.25)
	addBF16("hc_attn_down.weight", []uint64{hcDim, rank}, 0.25)
	addBF16("hc_attn_up.weight", []uint64{rank, hcDim}, 0.25)
	addBF16("hc_ffn_inject.weight", []uint64{hcDim, 4}, 0.25)
	addBF16("hc_ffn_down.weight", []uint64{hcDim, rank}, 0.25)
	addBF16("hc_ffn_up.weight", []uint64{rank, hcDim}, 0.25)
	addBF16("attn_q.weight", []uint64{dim, dim * 2}, 0.125)
	addBF16("attn_k.weight", []uint64{dim, dim / 2}, 0.125)
	addBF16("attn_v.weight", []uint64{dim, dim / 2}, 0.125)
	addBF16("attn_output.weight", []uint64{dim, dim}, 0.125)
	addBF16("ffn_gate_shexp.weight", []uint64{dim, ffDim}, 0.125)
	addBF16("ffn_up_shexp.weight", []uint64{dim, ffDim}, 0.125)
	addBF16("ffn_down_shexp.weight", []uint64{ffDim, dim}, 0.125)
	addBF16("ffn_gate_exps.weight", []uint64{dim, ffDim, nExp}, 0.125)
	addBF16("ffn_up_exps.weight", []uint64{dim, ffDim, nExp}, 0.125)
	addBF16("ffn_down_exps.weight", []uint64{ffDim, dim, nExp}, 0.125)

	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	specs := make([]gguf.WriteTensorSpec, len(srcs))
	for i, s := range srcs {
		specs[i] = gguf.WriteTensorSpec{Name: s.name, Dims: s.dims, Type: s.typ}
	}
	gw, err := gguf.NewWriter(f, 32, []gguf.KVEntry{
		{Key: "general.architecture", Type: gguf.ValString, Value: "qwen4exp"},
	}, specs)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range srcs {
		if err := gw.WriteTensor(s.name, s.data); err != nil {
			t.Fatal(err)
		}
	}
	if err := gw.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestValidateMemoryFlags(t *testing.T) {
	if err := validateMemoryFlags(30, 0, 32768, 262144, "int8"); err != nil {
		t.Fatalf("valid defaults rejected: %v", err)
	}
	if err := validateMemoryFlags(0, 20, 16384, 1048576, "k8v4"); err != nil {
		t.Fatalf("valid manual overrides rejected: %v", err)
	}
	if err := validateMemoryFlags(15, 0, 32768, 262144, "q4_0"); err != nil {
		t.Fatalf("valid q4_0 rejected: %v", err)
	}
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

func TestValidateOptionalFiles(t *testing.T) {
	dir := t.TempDir()
	if err := validateOptionalFiles(optionalFileArgs{}); err != nil {
		t.Fatalf("empty optional args rejected: %v", err)
	}
	esp := touchFile(t, filepath.Join(dir, "esp.gguf"))
	vocab := touchFile(t, filepath.Join(dir, "vocab.bin"))
	prof := touchFile(t, filepath.Join(dir, "profile.bin"))
	if err := validateOptionalFiles(optionalFileArgs{ESP: esp, DraftVocab: vocab, Profile: prof}); err != nil {
		t.Fatalf("valid optional args rejected: %v", err)
	}
	if err := validateOptionalFiles(optionalFileArgs{ESP: filepath.Join(dir, "nope.gguf")}); err == nil || !strings.Contains(err.Error(), "-esp") {
		t.Fatalf("expected -esp error, got %v", err)
	}
	if err := validateOptionalFiles(optionalFileArgs{DraftVocab: filepath.Join(dir, "nope.bin")}); err == nil || !strings.Contains(err.Error(), "-draft-vocab") {
		t.Fatalf("expected -draft-vocab error, got %v", err)
	}
	if err := validateOptionalFiles(optionalFileArgs{Profile: filepath.Join(dir, "nope.bin")}); err == nil || !strings.Contains(err.Error(), "-profile") {
		t.Fatalf("expected -profile error, got %v", err)
	}
}

func TestResolveServeModelsAndAutoConvertMTP(t *testing.T) {
	_, hfHub, xdgCache := isolateModelEnv(t)
	repoBase := filepath.Join(hfHub, modelpath.RepoCacheDir)
	touchFile(t, filepath.Join(repoBase, "refs", "main"))
	if err := os.WriteFile(filepath.Join(repoBase, "refs", "main"), []byte("rev1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	snap := filepath.Join(repoBase, "snapshots", "rev1")
	s1 := touchFile(t, filepath.Join(snap, filepath.FromSlash(modelpath.RelShard1)))
	s2 := touchFile(t, filepath.Join(snap, filepath.FromSlash(modelpath.RelShard2)))
	mm := touchFile(t, filepath.Join(snap, filepath.FromSlash(modelpath.RelMMProj)))
	relIQ4, _ := modelpath.RelPLE("IQ4_NL")
	relQ8, _ := modelpath.RelPLE("Q8_0")
	pleIQ4 := touchFile(t, filepath.Join(snap, filepath.FromSlash(relIQ4)))
	pleQ8 := touchFile(t, filepath.Join(snap, filepath.FromSlash(relQ8)))
	bf16 := filepath.Join(snap, filepath.FromSlash(modelpath.RelMTPBF16))
	writeSyntheticBF16MTP(t, bf16)

	parseServe := func(args ...string) *serveFlags {
		fs := flag.NewFlagSet("test", flag.ContinueOnError)
		f := registerServeFlags(fs)
		if err := fs.Parse(args); err != nil {
			t.Fatalf("parse %v: %v", args, err)
		}
		return f
	}

	// Default auto-discovery selects IQ4_NL PLE and marks MTP for auto-convert.
	rm, err := resolveServeModels(parseServe())
	if err != nil {
		t.Fatalf("resolveServeModels(default): %v", err)
	}
	if rm.Shard1 != s1 || rm.Shard2 != s2 || rm.MMProj != mm || rm.PLE != pleIQ4 || rm.PLEQuant != "IQ4_NL" {
		t.Fatalf("unexpected resolved paths: %+v", rm)
	}
	if !rm.PendingMTPConv || rm.MTPBF16 != bf16 || rm.MTPType != "iq4_nl" {
		t.Fatalf("expected pending iq4_nl auto-convert, got %+v", rm)
	}

	// -ple q8_0 shorthand switches to Q8_0; -disable-speculative skips MTP auto-convert.
	rm, err = resolveServeModels(parseServe("-ple", "q8_0", "-disable-speculative"))
	if err != nil {
		t.Fatalf("resolveServeModels(q8_0+no-spec): %v", err)
	}
	if rm.PLE != pleQ8 || rm.PLEQuant != "Q8_0" || rm.PendingMTPConv || rm.MTP != "" {
		t.Fatalf("unexpected q8_0/no-spec result: %+v", rm)
	}

	// ensureConvertedMTP converts synthetic BF16 MTP into XDG cache and subsequent resolve reuses it.
	var logBuf bytes.Buffer
	outPath, err := ensureConvertedMTP(bf16, "iq4_nl", &logBuf)
	if err != nil {
		t.Fatalf("ensureConvertedMTP: %v", err)
	}
	wantOut := filepath.Join(xdgCache, "sinference", "mtp", "mtp-iq4_nl.gguf")
	if outPath != wantOut {
		t.Fatalf("outPath = %q, want %q", outPath, wantOut)
	}
	rm, err = resolveServeModels(parseServe())
	if err != nil {
		t.Fatalf("resolveServeModels(after convert): %v", err)
	}
	if rm.PendingMTPConv || rm.MTP != wantOut || rm.MTPType != "iq4_nl" {
		t.Fatalf("expected cached MTP reuse, got %+v", rm)
	}
}

func TestMTPConvertAutoPaths(t *testing.T) {
	_, hfHub, xdgCache := isolateModelEnv(t)
	repoBase := filepath.Join(hfHub, modelpath.RepoCacheDir)
	if err := os.MkdirAll(filepath.Join(repoBase, "refs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoBase, "refs", "main"), []byte("r1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	bf16 := filepath.Join(repoBase, "snapshots", "r1", filepath.FromSlash(modelpath.RelMTPBF16))
	writeSyntheticBF16MTP(t, bf16)

	var buf bytes.Buffer
	if code := run([]string{"mtpconvert"}, &buf); code != 0 {
		t.Fatalf("mtpconvert auto exit=%d, out=%q", code, buf.String())
	}
	wantOut := filepath.Join(xdgCache, "sinference", "mtp", "mtp-iq4_nl.gguf")
	if _, err := os.Stat(wantOut); err != nil {
		t.Fatalf("expected auto-converted file at %s: %v", wantOut, err)
	}
}

func TestSubcommandDispatch(t *testing.T) {
	isolateModelEnv(t)
	cases := []struct {
		name     string
		args     []string
		wantCode int
		wantOut  string
	}{
		{"no args", nil, 2, "Usage: sinference-qwen38fn-r9700 <command>"},
		{"top help flag", []string{"-h"}, 0, "serve"},
		{"help cmd", []string{"help"}, 0, "mtpconvert"},
		{"help serve", []string{"help", "serve"}, 0, "-model-dir"},
		{"help serve max-queue", []string{"help", "serve"}, 0, "-max-queue"},
		{"help serve queue-timeout", []string{"help", "serve"}, 0, "-queue-timeout"},
		{"help serve diag", []string{"help", "serve"}, 0, "-diag"},
		{"serve invalid diag", []string{"serve", "-diag", "bogus"}, 2, `unknown -diag category "bogus"`},
		{"serve mixed off and req diag", []string{"serve", "-diag", "off,req"}, 2, "cannot combine off/none"},
		{"serve valid diag all reaches model discovery", []string{"serve", "-diag", "all"}, 2, "uvx hf download"},
		{"serve valid diag subset reaches model discovery", []string{"serve", "-diag", "req,elastic"}, 2, "uvx hf download"},
		{"serve repeatable diag reaches model discovery", []string{"serve", "-diag", "req", "-diag", "lifecycle"}, 2, "uvx hf download"},
		{"serve negative max-queue", []string{"serve", "-max-queue", "-1"}, 2, "-max-queue must be >= 0"},
		{"serve negative queue-timeout", []string{"serve", "-queue-timeout", "-5"}, 2, "-queue-timeout must be >= 0"},
		{"serve removed vram-keep-mib", []string{"serve", "-vram-keep-mib", "2048"}, 2, "flag provided but not defined: -vram-keep-mib"},
		{"serve removed shard3", []string{"serve", "-shard3", "foo.gguf"}, 2, "flag provided but not defined: -shard3"},
		{"oracle removed shard3", []string{"oracle", "-shard3", "foo.gguf"}, 2, "flag provided but not defined: -shard3"},
		{"help mtpconvert", []string{"help", "mtpconvert"}, 0, "-model-dir"},
		{"help mtpconvert default iq4_nl", []string{"help", "mtpconvert"}, 0, "default \"iq4_nl\""},
		{"help oracle", []string{"help", "oracle"}, 0, "-model-dir"},
		{"help hsaprobe", []string{"help", "hsaprobe"}, 0, "Usage: sinference-qwen38fn-r9700 hsaprobe"},
		{"unknown cmd", []string{"bogus"}, 2, `unknown command "bogus"`},
		{"serve missing models", []string{"serve"}, 2, "uvx hf download"},
		{"serve bool space arg", []string{"serve", "-lazy-load", "true", "-idle-unload", "600"}, 2, "unexpected positional arguments"},
		{"mtpconvert missing bf16", []string{"mtpconvert"}, 2, "uvx hf download"},
		{"oracle missing models", []string{"oracle"}, 2, "uvx hf download"},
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
