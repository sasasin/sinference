package speculative

import "strings"

const (
	SuffixMaxOrder  = 6
	SuffixMaxWays   = 16
	WideSuffixMaxK  = 15 // T = 1 (base) + 15 (drafts) = 16 max verify window!
	ShortSuffixMaxK = 6
)

// SuffixDrafter implements Suffix V2 (6-gram / 16-way recency ring) + Wide Suffix (T=16) +
// Shadow Automaton for JSON tool-call / unified diff prediction (Section 3.4 & 6.2 #5).
type SuffixDrafter struct {
	tokens []int32
	// n-gram hash -> ring of up to SuffixMaxWays most recent end positions in tokens
	index [SuffixMaxOrder + 1]map[uint64][]int
}

func NewSuffixDrafter() *SuffixDrafter {
	sd := &SuffixDrafter{}
	for n := 2; n <= SuffixMaxOrder; n++ {
		sd.index[n] = make(map[uint64][]int, 1024)
	}
	return sd
}

func (sd *SuffixDrafter) Reset() {
	sd.tokens = sd.tokens[:0]
	for n := 2; n <= SuffixMaxOrder; n++ {
		clear(sd.index[n])
	}
}

func hashNGram(toks []int32) uint64 {
	var h uint64 = 14695981039346656037
	for _, t := range toks {
		h ^= uint64(uint32(t))
		h *= 1099511628211
	}
	return h
}

// Append indexes newly committed tokens into the 2..6-gram 16-way recency tables.
func (sd *SuffixDrafter) Append(newToks []int32) {
	for _, t := range newToks {
		pos := len(sd.tokens)
		sd.tokens = append(sd.tokens, t)
		for n := 2; n <= SuffixMaxOrder; n++ {
			if pos+1 < n {
				break
			}
			h := hashNGram(sd.tokens[pos+1-n : pos+1])
			ring := sd.index[n][h]
			if len(ring) >= SuffixMaxWays {
				copy(ring, ring[1:])
				ring[len(ring)-1] = pos
			} else {
				ring = append(ring, pos)
			}
			sd.index[n][h] = ring
		}
	}
}

// DraftAfter proposes continuation tokens given a pending suffix sequence (e.g. [baseTok, mtpDrafts...]),
// requiring at least minOrder-gram match (default 3) so MTP drafts can be extended for FREE on prompt/context phrases!
func (sd *SuffixDrafter) DraftAfter(pending []int32, minOrder int, maxExtra int) []int32 {
	if maxExtra <= 0 || len(pending) == 0 || len(sd.tokens)+len(pending) < minOrder {
		return nil
	}
	if minOrder < 2 {
		minOrder = 2
	}
	tailLen := SuffixMaxOrder
	if len(sd.tokens)+len(pending) < tailLen {
		tailLen = len(sd.tokens) + len(pending)
	}
	var tail [SuffixMaxOrder]int32
	if len(pending) >= tailLen {
		copy(tail[:tailLen], pending[len(pending)-tailLen:])
	} else {
		needHist := tailLen - len(pending)
		copy(tail[:needHist], sd.tokens[len(sd.tokens)-needHist:])
		copy(tail[needHist:tailLen], pending)
	}
	for n := tailLen; n >= minOrder; n-- {
		h := hashNGram(tail[tailLen-n : tailLen])
		ring := sd.index[n][h]
		if len(ring) == 0 {
			continue
		}
		for i := len(ring) - 1; i >= 0; i-- {
			endPos := ring[i]
			if endPos+1 >= len(sd.tokens) {
				continue
			}
			startPos := endPos + 1 - n
			if startPos < 0 {
				continue
			}
			match := true
			for j := 0; j < n; j++ {
				if sd.tokens[startPos+j] != tail[tailLen-n+j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			avail := len(sd.tokens) - (endPos + 1)
			limit := maxExtra
			if n < 4 && limit > 4 {
				limit = 4
			}
			if avail < limit {
				limit = avail
			}
			if limit <= 0 {
				continue
			}
			out := make([]int32, limit)
			copy(out, sd.tokens[endPos+1:endPos+1+limit])
			return out
		}
	}
	return nil
}

// Draft proposes up to maxDraft continuation tokens given the current token history (including the pending baseTok).
// Returns (draftTokens, isWideHit). Wide Suffix (up to 15 tokens) triggers on 4+ gram matches or Shadow hits!
func (sd *SuffixDrafter) Draft(baseTok int32, maxDraft int) ([]int32, bool) {
	out, _, isWide := sd.DraftWithMinOrder(baseTok, 2, maxDraft)
	return out, isWide
}

// DraftWithMinOrder proposes up to maxDraft continuation tokens requiring at least a minOrder-gram match.
// Returns (draftTokens, matchedOrder, isWideHit). Raising minOrder on long contexts (e.g. 5-6 at >=4K/16K tokens
// when MTP is active) prevents noisy 2/3/4-gram collisions from hijacking MTP with low-acceptance WideSuffix bursts.
func (sd *SuffixDrafter) DraftWithMinOrder(baseTok int32, minOrder int, maxDraft int) ([]int32, int, bool) {
	if minOrder < 2 {
		minOrder = 2
	}
	if minOrder > SuffixMaxOrder {
		minOrder = SuffixMaxOrder
	}
	if maxDraft <= 0 || len(sd.tokens)+1 < minOrder {
		return nil, 0, false
	}
	if maxDraft > WideSuffixMaxK {
		maxDraft = WideSuffixMaxK
	}

	// Build temporary tail ending with baseTok (without mutating index yet)
	tailLen := SuffixMaxOrder
	if len(sd.tokens)+1 < tailLen {
		tailLen = len(sd.tokens) + 1
	}
	var tail [SuffixMaxOrder]int32
	prevCount := tailLen - 1
	copy(tail[:prevCount], sd.tokens[len(sd.tokens)-prevCount:])
	tail[prevCount] = baseTok

	// Search longest n-gram match first (tailLen .. minOrder)
	for n := tailLen; n >= minOrder; n-- {
		h := hashNGram(tail[tailLen-n : tailLen])
		ring := sd.index[n][h]
		if len(ring) == 0 {
			continue
		}
		// Pick most recent exact match (verify tokens to avoid hash collision!) with at least 1 continuation token
		for i := len(ring) - 1; i >= 0; i-- {
			endPos := ring[i]
			if endPos+1 >= len(sd.tokens) {
				continue
			}
			startPos := endPos + 1 - n
			if startPos < 0 {
				continue
			}
			match := true
			for j := 0; j < n; j++ {
				if sd.tokens[startPos+j] != tail[tailLen-n+j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			avail := len(sd.tokens) - (endPos + 1)
			limit := ShortSuffixMaxK
			isWide := false
			if n >= 4 {
				limit = WideSuffixMaxK
				isWide = true
			}
			if limit > maxDraft {
				limit = maxDraft
			}
			if avail > limit {
				avail = limit
			}
			if avail >= 1 {
				out := make([]int32, avail)
				copy(out, sd.tokens[endPos+1:endPos+1+avail])
				return out, n, isWide
			}
		}
	}
	return nil, 0, false
}

// ShadowAutomaton predicts deterministic escaped JSON / unified diff continuations from source text in the prompt!
type ShadowAutomaton struct {
	sourceText string
	encoder    func(string) []int32
	decoder    func([]int32) string
}

func NewShadowAutomaton(encoder func(string) []int32, decoder func([]int32) string) *ShadowAutomaton {
	return &ShadowAutomaton{encoder: encoder, decoder: decoder}
}

func (sa *ShadowAutomaton) SetSource(promptText string) {
	sa.sourceText = promptText
}

// DraftJSONOrDiff inspects the trailing generated text; when editing/quoting prompt text inside a JSON string
// (with \" / \n escapes) or unified diff (+/- lines), proposes up to maxDraft tokens!
func (sa *ShadowAutomaton) DraftJSONOrDiff(recentTokens []int32, maxDraft int) []int32 {
	if sa == nil || sa.sourceText == "" || len(recentTokens) < 4 || maxDraft <= 0 {
		return nil
	}
	if maxDraft > WideSuffixMaxK {
		maxDraft = WideSuffixMaxK
	}
	tailToks := recentTokens
	if len(tailToks) > 24 {
		tailToks = tailToks[len(tailToks)-24:]
	}
	tail := sa.decoder(tailToks)
	if len(tail) < 10 {
		return nil
	}

	// Mode 1: JSON-escaped substring match (unescape trailing fragment, locate in sourceText, re-escape continuation!)
	if strings.Contains(tail, `\"`) || strings.Contains(tail, `\n`) {
		anchor := tail
		if len(anchor) > 32 {
			anchor = anchor[len(anchor)-32:]
		}
		unesc := unescapeJSONFrag(anchor)
		if len(unesc) >= 10 {
			if idx := strings.LastIndex(sa.sourceText, unesc); idx >= 0 {
				after := sa.sourceText[idx+len(unesc):]
				if len(after) > 80 {
					after = after[:80]
				}
				if len(after) >= 4 {
					escCont := escapeJSONFrag(after)
					toks := sa.encoder(escCont)
					if len(toks) > maxDraft {
						toks = toks[:maxDraft]
					}
					if len(toks) >= 2 {
						return toks
					}
				}
			}
		}
	}

	// Mode 2: Unified diff line continuation (after "\n " or "\n-" or "\n+")
	if nl := strings.LastIndexByte(tail, '\n'); nl >= 0 && nl+2 < len(tail) {
		prefix := tail[nl+1]
		if prefix == ' ' || prefix == '-' || prefix == '+' {
			frag := tail[nl+2:]
			if len(frag) >= 8 {
				if idx := strings.LastIndex(sa.sourceText, frag); idx >= 0 {
					after := sa.sourceText[idx+len(frag):]
					if endNL := strings.IndexByte(after, '\n'); endNL > 0 {
						cont := after[:endNL+1]
						if len(cont) >= 4 {
							toks := sa.encoder(cont)
							if len(toks) > maxDraft {
								toks = toks[:maxDraft]
							}
							if len(toks) >= 2 {
								return toks
							}
						}
					}
				}
			}
		}
	}
	return nil
}

func unescapeJSONFrag(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) {
			switch s[i+1] {
			case 'n':
				b.WriteByte('\n')
				i++
				continue
			case 't':
				b.WriteByte('\t')
				i++
				continue
			case '"':
				b.WriteByte('"')
				i++
				continue
			case '\\':
				b.WriteByte('\\')
				i++
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

func escapeJSONFrag(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 16)
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\n':
			b.WriteString(`\n`)
		case '\t':
			b.WriteString(`\t`)
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}
