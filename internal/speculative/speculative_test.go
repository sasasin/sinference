package speculative

import (
	"reflect"
	"testing"

	"github.com/sasasin/sinference/internal/tokenizer"
)

func TestSuffixV2AndWideSuffix(t *testing.T) {
	sd := NewSuffixDrafter()
	// Repeated 20-token sequence in prompt
	seq := []int32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200}
	sd.Append(seq)
	// Now append prefix [10, 20, 30] and query with baseTok=40 (4-gram match -> Wide Suffix T=16!)
	sd.Append([]int32{10, 20, 30})
	drafts, isWide := sd.Draft(40, WideSuffixMaxK)
	if !isWide {
		t.Fatalf("expected Wide Suffix hit on 4-gram match")
	}
	want := seq[4 : 4+WideSuffixMaxK]
	if !reflect.DeepEqual(drafts, want) {
		t.Fatalf("got %v, want %v", drafts, want)
	}

	// DraftWithMinOrder(minOrder=5) must ignore a 4-gram match and only fire on >=5-gram matches!
	d5, ord5, _ := sd.DraftWithMinOrder(40, 5, WideSuffixMaxK)
	if len(d5) != 0 || ord5 != 0 {
		t.Fatalf("expected no match for 4-gram when minOrder=5, got order=%d drafts=%v", ord5, d5)
	}
	sd.Append([]int32{40})
	d5b, ord5b, wide5b := sd.DraftWithMinOrder(50, 5, WideSuffixMaxK)
	if ord5b != 5 || !wide5b || len(d5b) != WideSuffixMaxK {
		t.Fatalf("expected 5-gram wide match, got order=%d wide=%v len=%d", ord5b, wide5b, len(d5b))
	}
}

func TestShadowAutomatonJSONAndDiff(t *testing.T) {
	// Byte-level toy encoder/decoder for unit test
	enc := func(s string) []int32 {
		out := make([]int32, len(s))
		for i := 0; i < len(s); i++ {
			out[i] = int32(s[i])
		}
		return out
	}
	dec := func(toks []int32) string {
		b := make([]byte, len(toks))
		for i, tk := range toks {
			b[i] = byte(tk)
		}
		return string(b)
	}

	sa := NewShadowAutomaton(enc, dec)
	sa.SetSource("func hello() {\n\tfmt.Println(\"world\")\n}\n")

	// Mode 1: JSON-escaped fragment
	recentJSON := enc(`{"code": "func hello() {\n\tfmt.Pr`)
	dJSON := sa.DraftJSONOrDiff(recentJSON, 15)
	if len(dJSON) == 0 || dec(dJSON) != `intln(\"world\"` {
		t.Fatalf("unexpected JSON shadow draft: %q", dec(dJSON))
	}

	// Mode 2: Unified diff line continuation
	recentDiff := enc("@@ -1,3 +1,3 @@\n-func hello(")
	dDiff := sa.DraftJSONOrDiff(recentDiff, 15)
	if len(dDiff) == 0 || dec(dDiff) != ") {\n" {
		t.Fatalf("unexpected diff shadow draft: %q", dec(dDiff))
	}
}

func TestVerifyWindowLosslessAndThinkBoundary(t *testing.T) {
	const vocab = 16
	// Construct logits where logits[i] strongly prefers argmax = wantTok[i]
	makeLogits := func(want []int32) []float32 {
		out := make([]float32, len(want)*vocab)
		for i, w := range want {
			out[i*vocab+int(w)] = 10.0
		}
		return out
	}
	// Sampler that depends on inThinking: returns argmax normally, or argmax+1 if inThinking==false && token==5
	greedy := func(row []float32, inThink bool, pos uint64) int32 {
		best := 0
		for i := 1; i < len(row); i++ {
			if row[i] > row[best] {
				best = i
			}
		}
		if !inThink && best == 5 {
			return 6 // simulate post-</think> temperature choice differing from thinking temperature!
		}
		return int32(best)
	}

	// Case 1: All 3 drafts accepted + bonus token
	res1 := VerifyWindow(makeLogits([]int32{2, 3, 4, 7}), VerifyWindowConfig{VocabSize: vocab, Drafts: []int32{2, 3, 4}, BasePos: 10}, greedy)
	if res1.CommitCount != 4 || res1.LastRIndex != 3 || !reflect.DeepEqual(res1.EmittedTokens, []int32{2, 3, 4, 7}) {
		t.Fatalf("case 1 failed: %+v", res1)
	}

	// Case 2: Rejection at draft[1]
	res2 := VerifyWindow(makeLogits([]int32{2, 9, 4, 7}), VerifyWindowConfig{VocabSize: vocab, Drafts: []int32{2, 3, 4}, BasePos: 10}, greedy)
	if res2.CommitCount != 2 || res2.LastRIndex != 1 || !reflect.DeepEqual(res2.EmittedTokens, []int32{2, 9}) {
		t.Fatalf("case 2 failed: %+v", res2)
	}

	// Case 3: </think> boundary truncation (use real TokenThinkEnd)
	thinkEnd := tokenizer.TokenThinkEnd
	sampleThink := func(row []float32, inThink bool, pos uint64) int32 {
		if int(row[0]) == 999 {
			return thinkEnd
		}
		if !inThink {
			return int32(row[1]) // answer-phase token
		}
		return int32(row[2]) // thinking-phase token
	}
	// T = 4: logits[0] -> </think>, logits[1] -> answer=11 (thinking would be 22), drafts = [</think>, 22, 33]
	lg := make([]float32, 4*vocab)
	lg[0*vocab+0] = 999
	lg[1*vocab+1] = 11
	lg[1*vocab+2] = 22
	res3 := VerifyWindow(lg, VerifyWindowConfig{VocabSize: vocab, Drafts: []int32{thinkEnd, 22, 33}, BasePos: 100, InThinking: true, HasThinkingTempSplit: true}, sampleThink)
	if !res3.TruncatedAtThinkEnd || res3.CommitCount != 2 || res3.EndThinking != false || !reflect.DeepEqual(res3.EmittedTokens, []int32{thinkEnd, 11}) {
		t.Fatalf("case 3 </think> boundary failed: %+v", res3)
	}
}
