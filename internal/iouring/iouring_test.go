package iouring

import (
	"bytes"
	"os"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
)

func TestPLEReaderDirectIO(t *testing.T) {
	const shard3Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	if _, err := os.Stat(shard3Path); err != nil {
		t.Skipf("shard3 not present: %v", err)
	}
	gf, err := gguf.Open(shard3Path, gguf.OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatal(err)
	}
	defer gf.Close()
	ti := gf.TensorMap["per_layer_token_embd.weight"]
	if ti == nil {
		t.Fatal("missing per_layer_token_embd.weight")
	}

	pr, err := NewPLEReader(shard3Path, ti.FileOffset, 90, 64)
	if err != nil {
		t.Fatalf("NewPLEReader: %v", err)
	}
	defer pr.Close()
	t.Logf("PLEReader O_DIRECT=%v baseOffset=%d", pr.IsDirect(), ti.FileOffset)

	rows := []uint64{0, 1, 45, 46, 1234567, 20000003, 1234567, 319999999}
	got := make([]byte, len(rows)*90)
	if err := pr.ReadRows(rows, got); err != nil {
		t.Fatalf("ReadRows: %v", err)
	}

	var ref [90]byte
	for i, r := range rows {
		off := int64(ti.FileOffset + r*90)
		if _, err := gf.ReadAt(ref[:], off); err != nil {
			t.Fatalf("ReadAt(%d): %v", r, err)
		}
		if !bytes.Equal(got[i*90:(i+1)*90], ref[:]) {
			t.Fatalf("row %d (id=%d) mismatch between io_uring O_DIRECT and pread", i, r)
		}
	}
}
