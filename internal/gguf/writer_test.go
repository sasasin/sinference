package gguf

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestWriterRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.gguf")

	f32Data := make([]byte, 16*4)
	for i := range f32Data {
		f32Data[i] = byte(i*7 + 3)
	}
	bf16Data := make([]byte, 32*16*2)
	for i := range bf16Data {
		bf16Data[i] = byte((i*13 + 5) & 0xFF)
	}
	q2Data := make([]byte, 18*4)
	for i := range q2Data {
		q2Data[i] = byte((i*17 + 1) & 0xFF)
	}

	kvs := []KVEntry{
		{Key: "general.architecture", Type: ValString, Value: "qwen4exp_mtp"},
		{Key: "general.alignment", Type: ValUint32, Value: uint32(32)},
		{Key: "test.count", Type: ValUint64, Value: uint64(42)},
	}
	specs := []WriteTensorSpec{
		{Name: "t.norm", Dims: []uint64{16}, Type: TypeF32},
		{Name: "t.mat", Dims: []uint64{32, 16}, Type: TypeBF16},
		{Name: "t.exp", Dims: []uint64{64, 4}, Type: TypeQ2_0},
	}

	outFile, err := os.Create(path)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	gw, err := NewWriter(outFile, 32, kvs, specs)
	if err != nil {
		t.Fatalf("NewWriter: %v", err)
	}
	if err := gw.WriteTensor("t.norm", f32Data); err != nil {
		t.Fatalf("WriteTensor t.norm: %v", err)
	}
	if err := gw.WriteTensor("t.mat", bf16Data); err != nil {
		t.Fatalf("WriteTensor t.mat: %v", err)
	}
	w, sz, err := gw.BeginTensor("t.exp")
	if err != nil {
		t.Fatalf("BeginTensor t.exp: %v", err)
	}
	if sz != uint64(len(q2Data)) {
		t.Fatalf("size mismatch: got %d, want %d", sz, len(q2Data))
	}
	if _, err := w.Write(q2Data[:36]); err != nil {
		t.Fatalf("stream part 1: %v", err)
	}
	if _, err := w.Write(q2Data[36:]); err != nil {
		t.Fatalf("stream part 2: %v", err)
	}
	if err := gw.EndTensor(uint64(len(q2Data))); err != nil {
		t.Fatalf("EndTensor: %v", err)
	}
	if err := gw.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if err := outFile.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	gf, err := Open(path, OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = gf.Close() }()

	if arch, ok := gf.String("general.architecture"); !ok || arch != "qwen4exp_mtp" {
		t.Fatalf("metadata arch=%q ok=%v", arch, ok)
	}
	if cnt, ok := gf.Uint64("test.count"); !ok || cnt != 42 {
		t.Fatalf("metadata test.count=%d ok=%v", cnt, ok)
	}
	if len(gf.Tensors) != 3 {
		t.Fatalf("tensor count=%d, want 3", len(gf.Tensors))
	}

	check := func(name string, want []byte) {
		t.Helper()
		ti, ok := gf.TensorMap[name]
		if !ok {
			t.Fatalf("missing tensor %s", name)
		}
		if ti.FileOffset%32 != 0 {
			t.Fatalf("tensor %s FileOffset=%d not 32B aligned", name, ti.FileOffset)
		}
		got, err := gf.RawBytes(ti)
		if err != nil {
			t.Fatalf("RawBytes(%s): %v", name, err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("tensor %s payload mismatch", name)
		}
	}
	check("t.norm", f32Data)
	check("t.mat", bf16Data)
	check("t.exp", q2Data)
}
