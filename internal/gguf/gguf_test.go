package gguf

import (
	"os"
	"sort"
	"testing"
)

const (
	shard1Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	shard3Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
	mtpPath    = "/home/sasasin/.local/share/strata/Strata-data/mtp/mtp-q2_0.gguf"
	mmprojPath = "/home/sasasin/.local/share/strata/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
	espPath    = "/home/sasasin/.local/share/strata/Strata-data/control/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
)

func TestInspectLocalModelFiles(t *testing.T) {
	if _, err := os.Stat(shard1Path); err != nil {
		t.Skipf("local model not present: %v", err)
	}

	s1, err := Open(shard1Path, OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatalf("open shard1: %v", err)
	}
	defer s1.Close()

	keys := make([]string, 0, len(s1.Metadata))
	for k := range s1.Metadata {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	t.Logf("=== Shard 1 Metadata (%d keys, %d tensors) ===", len(keys), len(s1.Tensors))
	for _, k := range keys {
		if k == "tokenizer.chat_template" {
			t.Logf("  %s = <len=%d>", k, len(s1.Metadata[k].(string)))
		} else {
			t.Logf("  %s = %v", k, s1.Metadata[k])
		}
	}

	s2, err := Open(shard2Path, OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatalf("open shard2: %v", err)
	}
	defer s2.Close()
	if len(s2.Tensors) != 1223 {
		t.Fatalf("shard2 tensor count = %d, want 1223", len(s2.Tensors))
	}
	typeCounts := map[TensorType]int{}
	for _, ti := range s2.Tensors {
		typeCounts[ti.Type]++
	}
	t.Logf("=== Shard 2 (%d tensors, dataOffset=%d) ===", len(s2.Tensors), s2.DataOffset)
	for tt, c := range typeCounts {
		t.Logf("  type %-8s: %d tensors", tt, c)
		if _, _, ok := tt.BlockSpec(); !ok {
			t.Fatalf("unsupported tensor type in shard2: %s", tt)
		}
	}
	// Print sample layer 0, 1, 3, and non-layer tensor names/shapes
	for _, ti := range s2.Tensors {
		if len(ti.Name) < 6 || ti.Name[:6] == "blk.0." || ti.Name[:6] == "blk.1." || ti.Name[:6] == "blk.3." || ti.Name[:4] != "blk." {
			t.Logf("  tensor %-42s dims=%v type=%s bytes=%d", ti.Name, ti.Dims, ti.Type, ti.SizeBytes)
		}
	}

	s3, err := Open(shard3Path, OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatalf("open shard3: %v", err)
	}
	defer s3.Close()
	t.Logf("=== Shard 3 (%d tensors, dataOffset=%d) ===", len(s3.Tensors), s3.DataOffset)
	for _, ti := range s3.Tensors {
		t.Logf("  tensor %-42s dims=%v type=%s bytes=%d fileOff=%d", ti.Name, ti.Dims, ti.Type, ti.SizeBytes, ti.FileOffset)
	}

	esp, err := Open(espPath, OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatalf("open esp: %v", err)
	}
	defer esp.Close()
	t.Logf("=== ESP (%d tensors) ===", len(esp.Tensors))
	for k, v := range esp.Metadata {
		t.Logf("  %s = %v", k, v)
	}

	if _, err := os.Stat(mtpPath); err == nil {
		mtp, err := Open(mtpPath, OpenOptions{SkipLargeArrays: true})
		if err != nil {
			t.Fatalf("open mtp: %v", err)
		}
		defer mtp.Close()
		t.Logf("=== MTP (%d tensors, dataOffset=%d) ===", len(mtp.Tensors), mtp.DataOffset)
		for _, ti := range mtp.Tensors {
			if _, _, ok := ti.Type.BlockSpec(); !ok {
				t.Fatalf("unsupported tensor type in mtp: %s (%s)", ti.Name, ti.Type)
			}
			t.Logf("  mtp %-42s dims=%v type=%s bytes=%d", ti.Name, ti.Dims, ti.Type, ti.SizeBytes)
		}
	}

	if _, err := os.Stat(mmprojPath); err == nil {
		mm, err := Open(mmprojPath, OpenOptions{SkipLargeArrays: true})
		if err != nil {
			t.Fatalf("open mmproj: %v", err)
		}
		defer mm.Close()
		t.Logf("=== Vision mmproj (%d tensors, dataOffset=%d) ===", len(mm.Tensors), mm.DataOffset)
		for _, ti := range mm.Tensors {
			if _, _, ok := ti.Type.BlockSpec(); !ok {
				t.Fatalf("unsupported tensor type in mmproj: %s (%s)", ti.Name, ti.Type)
			}
		}
	}
}
