package tokenizer

import (
	"fmt"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sasasin/sinference/internal/gguf"
)

const (
	TokenBOS           int32 = 248044 // <|endoftext|>
	TokenPAD           int32 = 248044 // <|endoftext|>
	TokenIMStart       int32 = 248045 // <|im_start|>
	TokenIMEnd         int32 = 248046 // <|im_end|>
	TokenEOS           int32 = 248046 // <|im_end|>
	TokenImagePad      int32 = 248056 // <|image_pad|>
	TokenToolCallStart int32 = 248058 // <tool_call>
	TokenToolCallEnd   int32 = 248059 // </tool_call>
	TokenThinkStart    int32 = 248068 // <think>
	TokenThinkEnd      int32 = 248069 // </think>
)

type specialEntry struct {
	text string
	id   int32
}

type mergeEntry struct {
	rank     int
	mergedID int32
}

// Tokenizer implements the qwen35 GPT-2 byte-level BPE tokenizer.
type Tokenizer struct {
	tokens     []string
	tokenTypes []int32
	vocab      map[string]int32
	merges     map[string]int
	specials   []specialEntry
	specialMax int

	byteToRune [256]rune
	runeToByte map[rune]byte

	// Fast integer-ID BPE tables (zero string allocations in hot Encode path)
	rawVocab    map[string]int32
	byteTokenID [256]int32
	mergePairs  map[uint64]mergeEntry
	fastBPEOK   bool
}

// LoadFromGGUF builds a Tokenizer from Shard 1 GGUF metadata.
func LoadFromGGUF(f *gguf.File) (*Tokenizer, error) {
	tokens, ok := f.StringSlice("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		return nil, fmt.Errorf("missing tokenizer.ggml.tokens in %s", f.Path)
	}
	mergesRaw, ok := f.StringSlice("tokenizer.ggml.merges")
	if !ok {
		return nil, fmt.Errorf("missing tokenizer.ggml.merges in %s", f.Path)
	}
	tokenTypes, _ := f.Int32Slice("tokenizer.ggml.token_type")

	tok := &Tokenizer{
		tokens:     tokens,
		tokenTypes: tokenTypes,
		vocab:      make(map[string]int32, len(tokens)),
		merges:     make(map[string]int, len(mergesRaw)),
		runeToByte: make(map[rune]byte, 256),
		rawVocab:   make(map[string]int32, len(tokens)),
		mergePairs: make(map[uint64]mergeEntry, len(mergesRaw)),
	}
	tok.initByteTables()

	var rawBuf []byte
	for i, s := range tokens {
		id := int32(i)
		tok.vocab[s] = id
		if len(s) > 0 {
			rawBuf = rawBuf[:0]
			allMapped := true
			for _, r := range s {
				if b, ok := tok.runeToByte[r]; ok {
					rawBuf = append(rawBuf, b)
				} else {
					allMapped = false
					break
				}
			}
			if allMapped {
				tok.rawVocab[string(rawBuf)] = id
			}
		}
		if i < len(tokenTypes) && (tokenTypes[i] == 3 || tokenTypes[i] == 4) && len(s) > 0 {
			tok.specials = append(tok.specials, specialEntry{text: s, id: id})
			if len(s) > tok.specialMax {
				tok.specialMax = len(s)
			}
		}
	}
	// Longest special token first for greedy match
	sort.Slice(tok.specials, func(i, j int) bool {
		if len(tok.specials[i].text) != len(tok.specials[j].text) {
			return len(tok.specials[i].text) > len(tok.specials[j].text)
		}
		return tok.specials[i].id < tok.specials[j].id
	})

	fastOK := true
	for b := 0; b < 256; b++ {
		if id, ok := tok.vocab[string(tok.byteToRune[b])]; ok {
			tok.byteTokenID[b] = id
		} else {
			tok.byteTokenID[b] = -1
			fastOK = false
		}
	}

	for rank, m := range mergesRaw {
		tok.merges[m] = rank
		if fastOK {
			sp := strings.IndexByte(m, ' ')
			if sp <= 0 || sp+1 >= len(m) {
				fastOK = false
				continue
			}
			a, b := m[:sp], m[sp+1:]
			idA, okA := tok.vocab[a]
			idB, okB := tok.vocab[b]
			idM, okM := tok.vocab[a+b]
			if !okA || !okB || !okM {
				fastOK = false
				continue
			}
			key := uint64(uint32(idA))<<32 | uint64(uint32(idB))
			if prev, exists := tok.mergePairs[key]; !exists || rank < prev.rank {
				tok.mergePairs[key] = mergeEntry{rank: rank, mergedID: idM}
			}
		}
	}
	tok.fastBPEOK = fastOK
	return tok, nil
}

func (t *Tokenizer) VocabSize() int {
	return len(t.tokens)
}

func (t *Tokenizer) IsSpecial(id int32) bool {
	if int(id) < 0 || int(id) >= len(t.tokenTypes) {
		return false
	}
	tt := t.tokenTypes[id]
	return tt == 3 || tt == 4
}

func (t *Tokenizer) initByteTables() {
	var bs []int
	for b := 33; b <= 126; b++ {
		bs = append(bs, b)
	}
	for b := 161; b <= 172; b++ {
		bs = append(bs, b)
	}
	for b := 174; b <= 255; b++ {
		bs = append(bs, b)
	}
	present := [256]bool{}
	cs := make([]int, len(bs))
	copy(cs, bs)
	for _, b := range bs {
		present[b] = true
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !present[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	for i := range bs {
		b := byte(bs[i])
		r := rune(cs[i])
		t.byteToRune[b] = r
		t.runeToByte[r] = b
	}
}

// Encode converts text into token IDs, optionally recognizing special tokens (like <|im_start|>).
func (t *Tokenizer) Encode(text string, parseSpecial bool) []int32 {
	if len(text) == 0 {
		return nil
	}
	var out []int32
	if !parseSpecial || len(t.specials) == 0 {
		t.encodeNormal(text, &out)
		return out
	}

	pos := 0
	lastNormal := 0
	for pos < len(text) {
		matched := false
		// Fast filter: all Qwen special tokens start with '<'
		if text[pos] == '<' {
			rem := text[pos:]
			for _, sp := range t.specials {
				if strings.HasPrefix(rem, sp.text) {
					if pos > lastNormal {
						t.encodeNormal(text[lastNormal:pos], &out)
					}
					out = append(out, sp.id)
					pos += len(sp.text)
					lastNormal = pos
					matched = true
					break
				}
			}
		}
		if !matched {
			pos++
		}
	}
	if lastNormal < len(text) {
		t.encodeNormal(text[lastNormal:], &out)
	}
	return out
}

func (t *Tokenizer) encodeNormal(text string, out *[]int32) {
	pieces := pretokenizeQwen35(text)
	for _, piece := range pieces {
		t.bpeEncodePiece(piece, out)
	}
}

func (t *Tokenizer) bpeEncodePiece(piece string, out *[]int32) {
	n := len(piece)
	if n == 0 {
		return
	}
	if t.fastBPEOK {
		if n == 1 {
			*out = append(*out, t.byteTokenID[piece[0]])
			return
		}
		if id, ok := t.rawVocab[piece]; ok {
			*out = append(*out, id)
			return
		}
		var stackBuf [64]int32
		var ids []int32
		if n <= len(stackBuf) {
			ids = stackBuf[:n]
		} else {
			ids = make([]int32, n)
		}
		for i := 0; i < n; i++ {
			ids[i] = t.byteTokenID[piece[i]]
		}
		for len(ids) > 1 {
			bestRank := int(^uint(0) >> 1)
			bestIdx := -1
			var bestMerged int32
			for i := 0; i < len(ids)-1; i++ {
				key := uint64(uint32(ids[i]))<<32 | uint64(uint32(ids[i+1]))
				if me, ok := t.mergePairs[key]; ok && me.rank < bestRank {
					bestRank = me.rank
					bestIdx = i
					bestMerged = me.mergedID
				}
			}
			if bestIdx < 0 {
				break
			}
			a, b := ids[bestIdx], ids[bestIdx+1]
			dst := ids[:0]
			for i := 0; i < len(ids); {
				if i+1 < len(ids) && ids[i] == a && ids[i+1] == b {
					dst = append(dst, bestMerged)
					i += 2
				} else {
					dst = append(dst, ids[i])
					i++
				}
			}
			ids = dst
		}
		*out = append(*out, ids...)
		return
	}
	t.bpeEncodePieceSlow(piece, out)
}

func (t *Tokenizer) bpeEncodePieceSlow(piece string, out *[]int32) {
	// Convert UTF-8 bytes to GPT-2 unicode symbols
	syms := make([]string, len(piece))
	for i := 0; i < len(piece); i++ {
		syms[i] = string(t.byteToRune[piece[i]])
	}

	// Fast path: whole piece already in vocab
	if len(syms) > 1 {
		var sb strings.Builder
		sb.Grow(len(piece) * 2)
		for _, s := range syms {
			sb.WriteString(s)
		}
		if id, ok := t.vocab[sb.String()]; ok {
			*out = append(*out, id)
			return
		}
	}

	for len(syms) > 1 {
		bestRank := int(^uint(0) >> 1)
		bestIdx := -1
		for i := 0; i < len(syms)-1; i++ {
			pair := syms[i] + " " + syms[i+1]
			if rank, ok := t.merges[pair]; ok && rank < bestRank {
				bestRank = rank
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		merged := syms[bestIdx] + syms[bestIdx+1]
		// Merge all non-overlapping occurrences of (syms[bestIdx], syms[bestIdx+1])
		a, b := syms[bestIdx], syms[bestIdx+1]
		dst := syms[:0]
		for i := 0; i < len(syms); {
			if i+1 < len(syms) && syms[i] == a && syms[i+1] == b {
				dst = append(dst, merged)
				i += 2
			} else {
				dst = append(dst, syms[i])
				i++
			}
		}
		syms = dst
	}

	for _, s := range syms {
		if id, ok := t.vocab[s]; ok {
			*out = append(*out, id)
		} else {
			// Fallback byte-by-byte
			for _, r := range s {
				if id, ok := t.vocab[string(r)]; ok {
					*out = append(*out, id)
				}
			}
		}
	}
}

// Decode converts token IDs back to UTF-8 text.
func (t *Tokenizer) Decode(ids []int32, skipSpecial bool) string {
	var out []byte
	for _, id := range ids {
		if int(id) < 0 || int(id) >= len(t.tokens) {
			continue
		}
		if t.IsSpecial(id) {
			if !skipSpecial {
				out = append(out, t.tokens[id]...)
			}
			continue
		}
		tokStr := t.tokens[id]
		for _, r := range tokStr {
			if b, ok := t.runeToByte[r]; ok {
				out = append(out, b)
			} else {
				out = utf8.AppendRune(out, r)
			}
		}
	}
	return string(out)
}

// DecodeToken decodes a single token ID into its raw byte sequence (useful for streaming UTF-8).
func (t *Tokenizer) DecodeTokenBytes(id int32) []byte {
	if int(id) < 0 || int(id) >= len(t.tokens) {
		return nil
	}
	if t.IsSpecial(id) {
		return []byte(t.tokens[id])
	}
	var out []byte
	for _, r := range t.tokens[id] {
		if b, ok := t.runeToByte[r]; ok {
			out = append(out, b)
		} else {
			out = utf8.AppendRune(out, r)
		}
	}
	return out
}

// FormatChatPrompt formats a simple user/system prompt using the Qwen3.8 ChatML template.
func FormatChatPrompt(system string, user string, enableThinking bool) string {
	var sb strings.Builder
	if system != "" {
		sb.WriteString("<|im_start|>system\n")
		sb.WriteString(system)
		sb.WriteString("<|im_end|>\n")
	}
	sb.WriteString("<|im_start|>user\n")
	sb.WriteString(user)
	sb.WriteString("<|im_end|>\n<|im_start|>assistant\n")
	if enableThinking {
		sb.WriteString("<think>\n")
	} else {
		sb.WriteString("<think>\n\n</think>\n\n")
	}
	return sb.String()
}

// pretokenizeQwen35 implements the exact Qwen2/Qwen3/Qwen3.5 regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func pretokenizeQwen35(s string) []string {
	var pieces []string
	i := 0
	n := len(s)
	for i < n {
		// 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if s[i] == '\'' && i+1 < n {
			c1 := s[i+1] | 0x20
			if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
				pieces = append(pieces, s[i:i+2])
				i += 2
				continue
			}
			if i+2 < n {
				c2 := s[i+2] | 0x20
				if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
					pieces = append(pieces, s[i:i+3])
					i += 3
					continue
				}
			}
		}

		r, w := utf8.DecodeRuneInString(s[i:])

		// 2. [^\r\n\p{L}\p{N}]?\p{L}+
		if unicode.IsLetter(r) {
			j := i + w
			for j < n {
				r2, w2 := utf8.DecodeRuneInString(s[j:])
				if !unicode.IsLetter(r2) {
					break
				}
				j += w2
			}
			pieces = append(pieces, s[i:j])
			i = j
			continue
		}
		if r != '\r' && r != '\n' && !unicode.IsNumber(r) && i+w < n {
			rNext, wNext := utf8.DecodeRuneInString(s[i+w:])
			if unicode.IsLetter(rNext) {
				j := i + w + wNext
				for j < n {
					r2, w2 := utf8.DecodeRuneInString(s[j:])
					if !unicode.IsLetter(r2) {
						break
					}
					j += w2
				}
				pieces = append(pieces, s[i:j])
				i = j
				continue
			}
		}

		// 3. Single digit: \p{N}
		if unicode.IsNumber(r) {
			pieces = append(pieces, s[i:i+w])
			i += w
			continue
		}

		// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
		if (!unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)) ||
			(r == ' ' && i+w < n && func() bool {
				rn, _ := utf8.DecodeRuneInString(s[i+w:])
				return !unicode.IsSpace(rn) && !unicode.IsLetter(rn) && !unicode.IsNumber(rn)
			}()) {
			j := i + w
			if r == ' ' {
				_, wn := utf8.DecodeRuneInString(s[j:])
				j += wn
			}
			for j < n {
				r2, w2 := utf8.DecodeRuneInString(s[j:])
				if unicode.IsSpace(r2) || unicode.IsLetter(r2) || unicode.IsNumber(r2) {
					break
				}
				j += w2
			}
			for j < n && (s[j] == '\r' || s[j] == '\n') {
				j++
			}
			pieces = append(pieces, s[i:j])
			i = j
			continue
		}

		// 5/6/7. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
		if unicode.IsSpace(r) {
			j := i
			lastNL := -1
			for j < n {
				r2, w2 := utf8.DecodeRuneInString(s[j:])
				if !unicode.IsSpace(r2) {
					break
				}
				if r2 == '\r' || r2 == '\n' {
					lastNL = j + w2
				}
				j += w2
			}
			if lastNL > i {
				// \s*[\r\n]+
				pieces = append(pieces, s[i:lastNL])
				i = lastNL
				continue
			}
			// No newlines in s[i:j]. If followed by non-space and len > 1 char, \s+(?!\S) stops before last space rune
			if j < n {
				_, lastW := utf8.DecodeLastRuneInString(s[i:j])
				if j-lastW > i {
					pieces = append(pieces, s[i:j-lastW])
					i = j - lastW
					continue
				}
			}
			pieces = append(pieces, s[i:j])
			i = j
			continue
		}

		// Fallback single rune
		pieces = append(pieces, s[i:i+w])
		i += w
	}
	return pieces
}
