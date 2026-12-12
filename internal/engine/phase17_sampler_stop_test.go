package engine

import (
	"testing"
)

func TestPhase17PenaltiesAndUTF8StopEmitter(t *testing.T) {
	// 1. Verify Presence / Frequency / Repetition penalties alter top-1 cleanly and restore original logits!
	logits := []float32{5.0, 4.5, 4.0, -2.0}
	orig := append([]float32(nil), logits...)
	counts := map[int32]int{0: 3}

	// Without penalties: greedy picks 0
	if got := SampleWithPenalties(logits, counts, SamplingParams{Temperature: 0, RepetitionPenalty: 1.0}, false, 0); got != 0 {
		t.Fatalf("no-penalty greedy got %d, want 0", got)
	}
	// With presence_penalty=1.0: token 0 drops 5.0 -> 4.0 < 4.5 -> picks 1!
	if got := SampleWithPenalties(logits, counts, SamplingParams{Temperature: 0, PresencePenalty: 1.0, RepetitionPenalty: 1.0}, false, 0); got != 1 {
		t.Fatalf("presence_penalty greedy got %d, want 1", got)
	}
	// With frequency_penalty=0.5 (count=3 -> -1.5): token 0 drops 5.0 -> 3.5 < 4.5 -> picks 1!
	if got := SampleWithPenalties(logits, counts, SamplingParams{Temperature: 0, FrequencyPenalty: 0.5, RepetitionPenalty: 1.0}, false, 0); got != 1 {
		t.Fatalf("frequency_penalty greedy got %d, want 1", got)
	}
	// With repetition_penalty=1.25: positive 5.0 / 1.25 = 4.0 < 4.5 -> picks 1!
	if got := SampleWithPenalties(logits, counts, SamplingParams{Temperature: 0, RepetitionPenalty: 1.25}, false, 0); got != 1 {
		t.Fatalf("repetition_penalty greedy got %d, want 1", got)
	}
	// Verify original logits slice was restored bit-for-bit!
	for i := range orig {
		if logits[i] != orig[i] {
			t.Fatalf("logits[%d] mutated: %v != %v", i, logits[i], orig[i])
		}
	}

	// 2. Verify UTF-8 multi-byte rune safety across split BPE bytes ("日本語" = 9 bytes split 1 byte at a time!)
	var emittedChunks []string
	em := newTokenStreamEmitter([]string{"END!"}, func(_ int32, text string) bool {
		emittedChunks = append(emittedChunks, text)
		return true
	})
	raw := []byte("日本語テストEND!TRAILING")
	for i, b := range raw {
		cont := em.Push(int32(i), []byte{b})
		if !cont {
			break
		}
	}
	em.Flush()
	if em.stoppedStr != "END!" {
		t.Fatalf("expected stoppedStr='END!', got %q", em.stoppedStr)
	}
	if got := em.emitted.String(); got != "日本語テスト" {
		t.Fatalf("emitted=%q, want '日本語テスト'", got)
	}
	// Every single streamed chunk must be valid UTF-8 (zero replacement chars!)
	for i, ch := range emittedChunks {
		for _, r := range ch {
			if r == '\uFFFD' {
				t.Fatalf("chunk %d contained U+FFFD broken UTF-8: %q", i, ch)
			}
		}
	}
}
