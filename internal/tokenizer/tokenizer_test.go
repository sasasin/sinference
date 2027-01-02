package tokenizer

import (
	"os"
	"testing"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

var shard1Path = testutil.Shard1()

func TestTokenizerRoundTrip(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	if _, err := os.Stat(shard1Path); err != nil {
		t.Skipf("shard1 not present: %v", err)
	}
	f, err := gguf.Open(shard1Path, gguf.OpenOptions{SkipLargeArrays: false})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()

	tok, err := LoadFromGGUF(f)
	if err != nil {
		t.Fatal(err)
	}
	if tok.VocabSize() != 248320 {
		t.Fatalf("vocab size = %d, want 248320", tok.VocabSize())
	}

	cases := []string{
		"Hello, world!",
		"What is the capital of Japan?",
		"日本の首都はどこですか？東京です。123456",
		"func main() {\n    fmt.Println(\"sinference\")\n}\n",
		FormatChatPrompt("You are a helpful assistant.", "Hello!", false),
		FormatChatPrompt("", "こんにちは！", true),
	}
	for _, s := range cases {
		ids := tok.Encode(s, true)
		dec := tok.Decode(ids, false)
		if dec != s {
			t.Fatalf("round-trip mismatch:\n  in : %q\n  out: %q\n  ids: %v", s, dec, ids)
		}
		t.Logf("len=%2d ids=%v text=%q", len(ids), ids, s)
	}

	// Verify exact special token IDs
	sp := tok.Encode("<|endoftext|><|im_start|><|im_end|><|image_pad|><think></think>", true)
	want := []int32{TokenBOS, TokenIMStart, TokenIMEnd, TokenImagePad, TokenThinkStart, TokenThinkEnd}
	if len(sp) != len(want) {
		t.Fatalf("special ids = %v, want %v", sp, want)
	}
	for i := range want {
		if sp[i] != want[i] {
			t.Fatalf("special[%d] = %d, want %d", i, sp[i], want[i])
		}
	}
}
