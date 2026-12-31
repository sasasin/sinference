package tokenizer

import (
	"os"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/testutil"
)

func TestFastBPEBitExactAgainstSlow(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	shard1 := testutil.ModelPath("UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf")
	if _, err := os.Stat(shard1); err != nil {
		t.Skipf("local shard1 not present: %v", err)
	}
	f, err := gguf.Open(shard1, gguf.OpenOptions{SkipLargeArrays: false, Mmap: true})
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer func() { _ = f.Close() }()
	tok, err := LoadFromGGUF(f)
	if err != nil {
		t.Fatalf("LoadFromGGUF: %v", err)
	}
	if !tok.fastBPEOK {
		t.Fatalf("expected fastBPEOK == true on Qwen3.8 tokenizer")
	}

	samples := []string{
		"Hello, world! It's 2026-12-19T12:34:56Z, and we're testing fast integer-ID BPE.",
		"日本語の混在テキスト：プロファイラ基盤・投機的サンプリング・Vulkan 1.4 計算シェーダ（RDNA4 / Wave32）🚀✨",
		"```go\nfunc foo(x []int32) map[uint64]string { return map[uint64]string{0xDEADBEEF: \"<|im_start|>literal\"} }\n```",
		"<|im_start|>user\nTest special tokens: <think>\n思考中...\n</think>\n<tool_call>\n<function=read>\n<parameter=path>/tmp/a.go</parameter>\n</function>\n</tool_call><|im_end|>\n",
		strings.Repeat("日本語とEnglishと1234567890と記号!@#$%^&*()_+-=[]{}|;':\",./<>?の繰り返し\n", 50),
	}

	for _, parseSpecial := range []bool{false, true} {
		for idx, s := range samples {
			tok.fastBPEOK = true
			fastIDs := tok.Encode(s, parseSpecial)
			tok.fastBPEOK = false
			slowIDs := tok.Encode(s, parseSpecial)
			tok.fastBPEOK = true
			if len(fastIDs) != len(slowIDs) {
				t.Fatalf("sample=%d parseSpecial=%v len mismatch: fast=%d slow=%d", idx, parseSpecial, len(fastIDs), len(slowIDs))
			}
			for i := range fastIDs {
				if fastIDs[i] != slowIDs[i] {
					t.Fatalf("sample=%d parseSpecial=%v mismatch at %d: fast=%d slow=%d", idx, parseSpecial, i, fastIDs[i], slowIDs[i])
				}
			}
		}
	}
}
