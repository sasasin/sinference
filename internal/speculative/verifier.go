package speculative

import "github.com/sasasin/sinference/internal/tokenizer"

// SamplerFunc samples a single token ID given logits[vocabSize], whether we are inside <think>, and the deterministic token position.
type SamplerFunc func(logits []float32, inThinking bool, pos uint64) int32

// StochasticVerifyFunc performs lossless Leviathan/Chen rejection sampling against draftTok at (inThinking, pos),
// returning (accepted, emittedToken).
type StochasticVerifyFunc func(logits []float32, draftTok int32, inThinking bool, pos uint64) (accepted bool, tok int32)

// VerifyWindowConfig groups window layout and thinking-phase parameters for speculative verification.
type VerifyWindowConfig struct {
	VocabSize            int
	Drafts               []int32
	BasePos              uint64
	InThinking           bool
	HasThinkingTempSplit bool
}

// VerifyWindowStochastic performs exact lossless Leviathan/Chen stochastic speculative verification
// for a window [baseTok, draft[0], ..., draft[K-1]], preserving exact target marginal distribution p(x)
// and exact </think> phase temperature boundary truncation (Spec §3.4).
func VerifyWindowStochastic(
	logits []float32,
	cfg VerifyWindowConfig,
	verify StochasticVerifyFunc,
	sampleBonus SamplerFunc,
) VerifyResult {
	vocabSize := cfg.VocabSize
	drafts := cfg.Drafts
	basePos := cfg.BasePos
	hasThinkingTempSplit := cfg.HasThinkingTempSplit
	K := len(drafts)
	curThinking := cfg.InThinking
	emitted := make([]int32, 0, K+1)

	for i := range K {
		row := logits[i*vocabSize : (i+1)*vocabSize]
		pos := basePos + 1 + uint64(i)
		accepted, targetTok := verify(row, drafts[i], curThinking, pos)
		emitted = append(emitted, targetTok)

		prevThinking := curThinking
		switch targetTok {
		case tokenizer.TokenThinkStart:
			curThinking = true
		case tokenizer.TokenThinkEnd:
			curThinking = false
		}

		if !accepted {
			return VerifyResult{
				EmittedTokens: emitted,
				CommitCount:   i + 1,
				LastRIndex:    i,
				NextBaseTok:   targetTok,
				EndThinking:   curThinking,
			}
		}

		if hasThinkingTempSplit && prevThinking && targetTok == tokenizer.TokenThinkEnd {
			nextRow := logits[(i+1)*vocabSize : (i+2)*vocabSize]
			nextTok := sampleBonus(nextRow, false, basePos+1+uint64(i+1))
			emitted = append(emitted, nextTok)
			endThink := false
			if nextTok == tokenizer.TokenThinkStart {
				endThink = true
			}
			return VerifyResult{
				EmittedTokens:       emitted,
				CommitCount:         i + 2,
				LastRIndex:          i + 1,
				NextBaseTok:         nextTok,
				EndThinking:         endThink,
				TruncatedAtThinkEnd: true,
			}
		}
	}

	bonusRow := logits[K*vocabSize : (K+1)*vocabSize]
	bonusTok := sampleBonus(bonusRow, curThinking, basePos+1+uint64(K))
	emitted = append(emitted, bonusTok)
	switch bonusTok {
	case tokenizer.TokenThinkStart:
		curThinking = true
	case tokenizer.TokenThinkEnd:
		curThinking = false
	}
	return VerifyResult{
		EmittedTokens: emitted,
		CommitCount:   K + 1,
		LastRIndex:    K,
		NextBaseTok:   bonusTok,
		EndThinking:   curThinking,
	}
}

// VerifyResult reports the exact lossless verification outcome for a window [baseTok, draft[0], ..., draft[K-1]].
type VerifyResult struct {
	// EmittedTokens are the newly verified tokens AFTER baseTok (i.e. accepted drafts + 1 correction/bonus token),
	// all guaranteed mathematically identical to T=1 sequential sampling with deterministic (seed, pos)!
	EmittedTokens []int32
	// CommitCount is the exact number of window tokens [baseTok, draft[0..acceptedDrafts-1]] to commit into SessionState (in [1..T]).
	CommitCount int
	// LastRIndex is the window index in [0..T-1] whose Layer-47 residual R corresponds to the token immediately before NextBaseTok.
	LastRIndex int
	// NextBaseTok is the last token in EmittedTokens, ready to become the next window's baseTok (unless stopped).
	NextBaseTok int32
	// EndThinking is the updated inThinking state after NextBaseTok.
	EndThinking bool
	// TruncatedAtThinkEnd is true if acceptance was stopped right after </think> so the next token uses answer temperature!
	TruncatedAtThinkEnd bool
}

// VerifyWindow performs exact lossless verification of a speculative window of length T = 1 + len(drafts).
// logits is flat [T * vocabSize], where logits[i*vocabSize : (i+1)*vocabSize] is the target distribution AFTER window[0..i].
// basePos is the position of window[0] (baseTok), so logits[0] predicts position basePos+1 (drafts[0]).
// hasThinkingTempSplit should be true when ThinkingTemperature >= 0 && ThinkingTemperature != Temperature (Section 3.4).
func VerifyWindow(
	logits []float32,
	cfg VerifyWindowConfig,
	sample SamplerFunc,
) VerifyResult {
	vocabSize := cfg.VocabSize
	drafts := cfg.Drafts
	basePos := cfg.BasePos
	hasThinkingTempSplit := cfg.HasThinkingTempSplit
	K := len(drafts)
	curThinking := cfg.InThinking
	emitted := make([]int32, 0, K+1)

	for i := range K {
		row := logits[i*vocabSize : (i+1)*vocabSize]
		pos := basePos + 1 + uint64(i)
		targetTok := sample(row, curThinking, pos)
		emitted = append(emitted, targetTok)

		prevThinking := curThinking
		switch targetTok {
		case tokenizer.TokenThinkStart:
			curThinking = true
		case tokenizer.TokenThinkEnd:
			curThinking = false
		}

		if targetTok != drafts[i] {
			// Rejected draft[i]: commit baseTok + drafts[0..i-1] (count = i+1); targetTok becomes next baseTok!
			return VerifyResult{
				EmittedTokens: emitted,
				CommitCount:   i + 1,
				LastRIndex:    i,
				NextBaseTok:   targetTok,
				EndThinking:   curThinking,
			}
		}

		// Section 3.4: If </think> was accepted AND thinking_temperature differs from answer temperature,
		// truncate acceptance RIGHT HERE so the very next token is sampled cleanly with post-</think> temperature!
		if hasThinkingTempSplit && prevThinking && targetTok == tokenizer.TokenThinkEnd {
			// We accept </think> (drafts[i]) AND we can still sample the immediate next token from logits[i+1]
			// using curThinking==false (post-</think> temperature!), committing baseTok + drafts[0..i] (count = i+2)!
			nextRow := logits[(i+1)*vocabSize : (i+2)*vocabSize]
			nextTok := sample(nextRow, false, basePos+1+uint64(i+1))
			emitted = append(emitted, nextTok)
			endThink := false
			if nextTok == tokenizer.TokenThinkStart {
				endThink = true
			}
			return VerifyResult{
				EmittedTokens:       emitted,
				CommitCount:         i + 2,
				LastRIndex:          i + 1,
				NextBaseTok:         nextTok,
				EndThinking:         endThink,
				TruncatedAtThinkEnd: true,
			}
		}
	}

	// All K drafts accepted! Sample 1 free bonus token from logits[K]!
	bonusRow := logits[K*vocabSize : (K+1)*vocabSize]
	bonusTok := sample(bonusRow, curThinking, basePos+1+uint64(K))
	emitted = append(emitted, bonusTok)
	switch bonusTok {
	case tokenizer.TokenThinkStart:
		curThinking = true
	case tokenizer.TokenThinkEnd:
		curThinking = false
	}
	return VerifyResult{
		EmittedTokens: emitted,
		CommitCount:   K + 1,
		LastRIndex:    K,
		NextBaseTok:   bonusTok,
		EndThinking:   curThinking,
	}
}

// VerifyWindowTopIDs verifies a greedy speculative window directly from GPU-computed argmax token IDs
// (topIDs[0..K]) without copying or scanning multi-megabyte FP32 logits on the CPU.
func VerifyWindowTopIDs(topIDs []int32, drafts []int32, inThinking bool) VerifyResult {
	K := len(drafts)
	curThinking := inThinking
	emitted := make([]int32, 0, K+1)
	for i := range K {
		targetTok := topIDs[i]
		emitted = append(emitted, targetTok)
		switch targetTok {
		case tokenizer.TokenThinkStart:
			curThinking = true
		case tokenizer.TokenThinkEnd:
			curThinking = false
		}
		if targetTok != drafts[i] {
			return VerifyResult{
				EmittedTokens: emitted,
				CommitCount:   i + 1,
				LastRIndex:    i,
				NextBaseTok:   targetTok,
				EndThinking:   curThinking,
			}
		}
	}
	bonusTok := topIDs[K]
	emitted = append(emitted, bonusTok)
	switch bonusTok {
	case tokenizer.TokenThinkStart:
		curThinking = true
	case tokenizer.TokenThinkEnd:
		curThinking = false
	}
	return VerifyResult{
		EmittedTokens: emitted,
		CommitCount:   K + 1,
		LastRIndex:    K,
		NextBaseTok:   bonusTok,
		EndThinking:   curThinking,
	}
}
