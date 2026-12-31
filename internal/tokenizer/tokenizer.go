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

	tok.populateVocabAndSpecials(tokens, tokenTypes)
	tok.populateMerges(mergesRaw)
	return tok, nil
}

func (t *Tokenizer) populateVocabAndSpecials(tokens []string, tokenTypes []int32) {
	var rawBuf []byte
	for i, s := range tokens {
		id := int32(i)
		t.vocab[s] = id
		if len(s) > 0 {
			rawBuf = t.decodeRawTokenBytes(rawBuf, s)
			if rawBuf != nil {
				t.rawVocab[string(rawBuf)] = id
			}
		}
		if i < len(tokenTypes) && (tokenTypes[i] == 3 || tokenTypes[i] == 4) && len(s) > 0 {
			t.specials = append(t.specials, specialEntry{text: s, id: id})
			if len(s) > t.specialMax {
				t.specialMax = len(s)
			}
		}
	}
	// Longest special token first for greedy match
	sort.Slice(t.specials, func(i, j int) bool {
		if len(t.specials[i].text) != len(t.specials[j].text) {
			return len(t.specials[i].text) > len(t.specials[j].text)
		}
		return t.specials[i].id < t.specials[j].id
	})
}

func (t *Tokenizer) decodeRawTokenBytes(buf []byte, s string) []byte {
	buf = buf[:0]
	for _, r := range s {
		b, ok := t.runeToByte[r]
		if !ok {
			return nil
		}
		buf = append(buf, b)
	}
	return buf
}

func (t *Tokenizer) populateMerges(mergesRaw []string) {
	fastOK := true
	for b := range 256 {
		if id, ok := t.vocab[string(t.byteToRune[b])]; ok {
			t.byteTokenID[b] = id
		} else {
			t.byteTokenID[b] = -1
			fastOK = false
		}
	}
	for rank, m := range mergesRaw {
		t.merges[m] = rank
		if !fastOK {
			continue
		}
		if !t.registerFastMerge(rank, m) {
			fastOK = false
		}
	}
	t.fastBPEOK = fastOK
}

func (t *Tokenizer) registerFastMerge(rank int, m string) bool {
	sp := strings.IndexByte(m, ' ')
	if sp <= 0 || sp+1 >= len(m) {
		return false
	}
	a, b := m[:sp], m[sp+1:]
	idA, okA := t.vocab[a]
	idB, okB := t.vocab[b]
	idM, okM := t.vocab[a+b]
	if !okA || !okB || !okM {
		return false
	}
	key := uint64(uint32(idA))<<32 | uint64(uint32(idB))
	if prev, exists := t.mergePairs[key]; !exists || rank < prev.rank {
		t.mergePairs[key] = mergeEntry{rank: rank, mergedID: idM}
	}
	return true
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
	for b := range 256 {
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
		// Fast filter: all Qwen special tokens start with '<'
		if text[pos] == '<' {
			if sp, ok := t.matchSpecialPrefix(text[pos:]); ok {
				if pos > lastNormal {
					t.encodeNormal(text[lastNormal:pos], &out)
				}
				out = append(out, sp.id)
				pos += len(sp.text)
				lastNormal = pos
				continue
			}
		}
		pos++
	}
	if lastNormal < len(text) {
		t.encodeNormal(text[lastNormal:], &out)
	}
	return out
}

func (t *Tokenizer) matchSpecialPrefix(rem string) (specialEntry, bool) {
	for _, sp := range t.specials {
		if strings.HasPrefix(rem, sp.text) {
			return sp, true
		}
	}
	return specialEntry{}, false
}

func (t *Tokenizer) encodeNormal(text string, out *[]int32) {
	pieces := pretokenizeQwen35(text)
	for _, piece := range pieces {
		t.bpeEncodePiece(piece, out)
	}
}

func (t *Tokenizer) bpeEncodePiece(piece string, out *[]int32) {
	if len(piece) == 0 {
		return
	}
	if t.fastBPEOK {
		t.bpeEncodePieceFast(piece, out)
		return
	}
	t.bpeEncodePieceSlow(piece, out)
}

func (t *Tokenizer) bpeEncodePieceFast(piece string, out *[]int32) {
	n := len(piece)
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
	if n > len(stackBuf) {
		ids = make([]int32, n)
	} else {
		ids = stackBuf[:n]
	}
	for i := range n {
		ids[i] = t.byteTokenID[piece[i]]
	}
	for len(ids) > 1 {
		bestIdx, bestMerged := t.findBestFastMerge(ids)
		if bestIdx < 0 {
			break
		}
		ids = mergeTokenPair(ids, ids[bestIdx], ids[bestIdx+1], bestMerged)
	}
	*out = append(*out, ids...)
}

func (t *Tokenizer) findBestFastMerge(ids []int32) (int, int32) {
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
	return bestIdx, bestMerged
}

func mergeTokenPair(ids []int32, a, b, merged int32) []int32 {
	dst := ids[:0]
	for i := 0; i < len(ids); {
		if i+1 < len(ids) && ids[i] == a && ids[i+1] == b {
			dst = append(dst, merged)
			i += 2
		} else {
			dst = append(dst, ids[i])
			i++
		}
	}
	return dst
}

func (t *Tokenizer) bpeEncodePieceSlow(piece string, out *[]int32) {
	syms := make([]string, len(piece))
	for i := 0; i < len(piece); i++ {
		syms[i] = string(t.byteToRune[piece[i]])
	}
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
		bestIdx := t.findBestSlowMerge(syms)
		if bestIdx < 0 {
			break
		}
		syms = mergeStringPair(syms, syms[bestIdx], syms[bestIdx+1])
	}
	t.emitSlowSyms(syms, out)
}

func (t *Tokenizer) findBestSlowMerge(syms []string) int {
	bestRank := int(^uint(0) >> 1)
	bestIdx := -1
	for i := 0; i < len(syms)-1; i++ {
		if rank, ok := t.merges[syms[i]+" "+syms[i+1]]; ok && rank < bestRank {
			bestRank = rank
			bestIdx = i
		}
	}
	return bestIdx
}

func mergeStringPair(syms []string, a, b string) []string {
	merged := a + b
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
	return dst
}

func (t *Tokenizer) emitSlowSyms(syms []string, out *[]int32) {
	for _, s := range syms {
		if id, ok := t.vocab[s]; ok {
			*out = append(*out, id)
			continue
		}
		for _, r := range s {
			if id, ok := t.vocab[string(r)]; ok {
				*out = append(*out, id)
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
	for i < len(s) {
		n := nextPretokenLen(s[i:])
		pieces = append(pieces, s[i:i+n])
		i += n
	}
	return pieces
}

func nextPretokenLen(s string) int {
	if n := matchContraction(s); n > 0 {
		return n
	}
	r, w := utf8.DecodeRuneInString(s)
	if n := matchLetterRun(s, r, w); n > 0 {
		return n
	}
	if unicode.IsNumber(r) {
		return w
	}
	if n := matchPunctRun(s, r, w); n > 0 {
		return n
	}
	if unicode.IsSpace(r) {
		return matchWhitespaceRun(s)
	}
	return w
}

func matchContraction(s string) int {
	if s[0] != '\'' || len(s) < 2 {
		return 0
	}
	c1 := s[1] | 0x20
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		return 2
	}
	if len(s) >= 3 {
		c2 := s[2] | 0x20
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			return 3
		}
	}
	return 0
}

func scanLettersFrom(s string, start int) int {
	j := start
	for j < len(s) {
		r2, w2 := utf8.DecodeRuneInString(s[j:])
		if !unicode.IsLetter(r2) {
			break
		}
		j += w2
	}
	return j
}

func matchLetterRun(s string, r rune, w int) int {
	if unicode.IsLetter(r) {
		return scanLettersFrom(s, w)
	}
	if r == '\r' || r == '\n' || unicode.IsNumber(r) || w >= len(s) {
		return 0
	}
	rNext, wNext := utf8.DecodeRuneInString(s[w:])
	if !unicode.IsLetter(rNext) {
		return 0
	}
	return scanLettersFrom(s, w+wNext)
}

func isPunctRune(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func matchPunctRun(s string, r rune, w int) int {
	j := w
	switch {
	case isPunctRune(r):
	case r == ' ' && w < len(s):
		rn, wn := utf8.DecodeRuneInString(s[w:])
		if !isPunctRune(rn) {
			return 0
		}
		j = w + wn
	default:
		return 0
	}
	for j < len(s) {
		r2, w2 := utf8.DecodeRuneInString(s[j:])
		if !isPunctRune(r2) {
			break
		}
		j += w2
	}
	for j < len(s) && (s[j] == '\r' || s[j] == '\n') {
		j++
	}
	return j
}

func matchWhitespaceRun(s string) int {
	j := 0
	lastNL := -1
	for j < len(s) {
		r2, w2 := utf8.DecodeRuneInString(s[j:])
		if !unicode.IsSpace(r2) {
			break
		}
		if r2 == '\r' || r2 == '\n' {
			lastNL = j + w2
		}
		j += w2
	}
	if lastNL > 0 {
		return lastNL
	}
	if j < len(s) {
		_, lastW := utf8.DecodeLastRuneInString(s[:j])
		if j-lastW > 0 {
			return j - lastW
		}
	}
	return j
}
