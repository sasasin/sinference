package engine

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-core/speculative"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
)

// GenerateRequest describes a generation call to the engine.
type GenerateRequest struct {
	Ctx          context.Context
	PromptTokens []int32
	ImageSpans   []ImageSpan
	MaxTokens    int
	Sampling     SamplingParams
	ESPOn        bool
	StopTokens   []int32
	StopStrings  []string
	OnToken      func(tok int32, text string) bool
}

// GenerateResult returns generated tokens and timing stats.
type GenerateResult struct {
	Tokens         []int32
	Text           string
	StoppedString  string
	StopToken      int32
	StopSource     string
	PromptTokens   int
	CachedPrefix   int
	PrefillMS      float64
	PrefillTokPerS float64
	DecodeMS       float64
	DecodeTokPerS  float64
	FinishReason   string
}

type tokenStreamEmitter struct {
	stops      []string
	maxStopLen int
	pending    []byte
	emitted    strings.Builder
	onToken    func(tok int32, text string) bool
	stoppedStr string
	aborted    bool
}

func newTokenStreamEmitter(stops []string, onToken func(int32, string) bool) *tokenStreamEmitter {
	var clean []string
	maxL := 0
	for _, s := range stops {
		if s == "" {
			continue
		}
		clean = append(clean, s)
		if len(s) > maxL {
			maxL = len(s)
		}
	}
	return &tokenStreamEmitter{stops: clean, maxStopLen: maxL, onToken: onToken}
}

func safeUTF8PrefixLen(b []byte, lim int) int {
	if lim <= 0 {
		return 0
	}
	if lim > len(b) {
		lim = len(b)
	}
	start := lim - 1
	for start >= 0 && start >= lim-3 && !utf8.RuneStart(b[start]) {
		start--
	}
	if start >= 0 && utf8.RuneStart(b[start]) {
		r, sz := utf8.DecodeRune(b[start:lim])
		if r == utf8.RuneError && sz == 1 && !utf8.FullRune(b[start:lim]) {
			return start
		}
	}
	return lim
}

func (em *tokenStreamEmitter) checkStopPrefix(tok int32) bool {
	if len(em.stops) == 0 {
		return false
	}
	bestIdx, bestStop := -1, ""
	pStr := string(em.pending)
	for _, s := range em.stops {
		if idx := strings.Index(pStr, s); idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx, bestStop = idx, s
		}
	}
	if bestIdx < 0 {
		return false
	}
	em.stoppedStr = bestStop
	if bestIdx > 0 {
		chunk := string(em.pending[:bestIdx])
		em.emitted.WriteString(chunk)
		if em.onToken != nil {
			em.onToken(tok, chunk)
		}
	}
	em.pending = em.pending[:0]
	return true
}

func (em *tokenStreamEmitter) Push(tok int32, raw []byte) bool {
	em.pending = append(em.pending, raw...)
	if em.checkStopPrefix(tok) {
		return false
	}
	holdBack := max(em.maxStopLen-1, 0)
	if len(em.pending) > holdBack {
		emitLen := safeUTF8PrefixLen(em.pending, len(em.pending)-holdBack)
		if emitLen > 0 {
			chunk := string(em.pending[:emitLen])
			em.emitted.WriteString(chunk)
			copy(em.pending, em.pending[emitLen:])
			em.pending = em.pending[:len(em.pending)-emitLen]
			if em.onToken != nil && !em.onToken(tok, chunk) {
				em.aborted = true
				return false
			}
		}
	}
	return true
}

func (em *tokenStreamEmitter) Flush() {
	if em.stoppedStr != "" || em.aborted || len(em.pending) == 0 {
		em.pending = em.pending[:0]
		return
	}
	chunk := string(em.pending)
	em.pending = em.pending[:0]
	em.emitted.WriteString(chunk)
	if em.onToken != nil {
		em.onToken(-1, chunk)
	}
}

type generateRun struct {
	e                 *Engine
	req               GenerateRequest
	st                *SessionState
	common            int
	lastR             []float32
	inThinking        bool
	maxTok            int
	emitter           *tokenStreamEmitter
	hasPenalties      bool
	genCounts         map[int32]int
	penIdx            map[int32]int
	penCount          int
	gen               []int32
	savedThinkEndCP   bool
	finishReason      string
	stopToken         int32
	stopSource        string
	stoppedEarly      bool
	hasThinkTempSplit bool
	isPureGreedy      bool
	baseTok           int32
	topIDsBuf         [MaxBatchT]int32
	suffix            *speculative.SuffixDrafter
	shadow            *speculative.ShadowAutomaton
	suffixCooldown    int
	suffixStreak      int
	gpuRValid         bool
}

func (r *generateRun) isStop(t int32) bool {
	return t == tokenizer.TokenEOS || t == tokenizer.TokenBOS || slices.Contains(r.req.StopTokens, t)
}

func (r *generateRun) addGenCount(tok int32) {
	if !r.hasPenalties {
		return
	}
	r.genCounts[tok]++
	if r.e.hPenaltyEntries == nil {
		return
	}
	if idx, ok := r.penIdx[tok]; ok {
		r.e.hPenaltyEntries[idx*2+1] = uint32(r.genCounts[tok])
	} else if r.penCount < isa.GPUSampleMaxPenalties {
		r.penIdx[tok] = r.penCount
		r.e.hPenaltyEntries[r.penCount*2] = uint32(tok)
		r.e.hPenaltyEntries[r.penCount*2+1] = uint32(r.genCounts[tok])
		r.penCount++
	}
}

func (r *generateRun) emitStopOrPush(tok int32, source string) bool {
	if r.isStop(tok) {
		r.finishReason, r.stopToken, r.stopSource, r.stoppedEarly = "stop", tok, source, true
		return false
	}
	r.gen = append(r.gen, tok)
	r.addGenCount(tok)
	r.inThinking = UpdateThinkingState(r.inThinking, tok)
	if !r.emitter.Push(tok, r.e.Tokenizer.DecodeTokenBytes(tok)) {
		r.finishReason = "stop"
		r.stopSource = "stop_string"
		if r.emitter.aborted {
			r.stopSource = "client_abort"
		}
		r.stoppedEarly = true
		return false
	}
	return true
}

func (e *Engine) resolvePrefixReuse(st *SessionState, req GenerateRequest, reqImgDigest string) int {
	reqESPKey := ""
	if req.ESPOn {
		reqESPKey = e.espDigest
	}
	if st.ESPOn != req.ESPOn || st.ESPKey != reqESPKey || st.ImageDigest != reqImgDigest || len(st.Tokens) == 0 {
		return 0
	}
	lim := min(len(req.PromptTokens), len(st.Tokens))
	common := 0
	for common < lim && st.Tokens[common] == req.PromptTokens[common] {
		common++
	}
	maxReuse := min(common, len(req.PromptTokens)-1)
	if maxReuse == len(st.Tokens) && maxReuse > 0 {
		return maxReuse
	}
	if maxReuse > 0 {
		if cp := findBestCheckpoint(st, req.PromptTokens, maxReuse, req.ESPOn, reqESPKey); cp != nil {
			if err := e.RestoreCheckpoint(st, cp); err == nil {
				return cp.Pos
			}
		}
	}
	return 0
}

func (e *Engine) predictPrefillTailRem(st *SessionState, prompt []int32, common, toPrefillLen int) int {
	hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
	predMax := 16384
	if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() > predMax {
		predMax = e.pf.ws.MaxTokens()
	}
	if st.residentCells >= 512 && predMax > st.residentCells-4 {
		predMax = max(((st.residentCells-4)/4)*4, 256)
	}
	if predMax < 256 || toPrefillLen <= predMax {
		return 0
	}
	remLen := toPrefillLen
	if hasPLE && e.pleType == gguf.TypeBF16 && predMax >= 4096 && e.shouldAllowPLEHeadStart(prompt, common, toPrefillLen, predMax) {
		if ps := planPrefillSpans(toPrefillLen, predMax, true); len(ps) >= 2 {
			remLen = toPrefillLen - (ps[0].End - ps[0].Start)
		}
	}
	if remLen > predMax {
		if r := remLen % predMax; r >= 1 && r <= MaxBatchT {
			return r
		}
	}
	return 0
}

func (r *generateRun) prefillWithTailCoalesce(toPrefill []int32, tailRem int) ([]float32, error) {
	e := r.e
	mainPart := toPrefill[:len(toPrefill)-tailRem]
	tailPart := toPrefill[len(toPrefill)-tailRem:]
	if _, err := e.PrefillChunk(r.st, mainPart, false, r.req.ESPOn); err != nil {
		return nil, fmt.Errorf("PrefillChunk(%d tokens): %w", len(mainPart), err)
	}
	var prevLastR []float32
	if e.mtp != nil && !e.disableSpeculative && len(r.st.LastR) >= e.Cfg.HCD {
		prevLastR = append([]float32(nil), r.st.LastR[:e.Cfg.HCD]...)
	}
	tailBasePos := r.common + len(mainPart)
	tailLogits, err := e.ForwardBatch(r.st, tailPart, true, r.req.ESPOn, true)
	if err != nil {
		return nil, fmt.Errorf("prefill tail coalesce (%d tokens): %w", len(tailPart), err)
	}
	if e.mtp != nil && !e.disableSpeculative {
		if len(prevLastR) == e.Cfg.HCD && tailBasePos > 0 {
			_ = e.mtp.PopulateKV(tailPart[0], prevLastR, tailBasePos-1)
		}
		if len(tailPart) > 1 {
			_ = e.mtp.PopulateKVBatch(tailPart[1:], r.st.LastR[:(len(tailPart)-1)*e.Cfg.HCD], tailBasePos)
		}
	}
	lastIdx := len(tailPart) - 1
	copy(r.lastR, r.st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
	e.Metrics.PrefillTailCoalesced.Add(1)
	if e.adapt != nil && len(toPrefill) >= 16 {
		e.adapt.WarmFromPrefill(e)
	}
	return tailLogits[lastIdx*e.Cfg.VocabSize : (lastIdx+1)*e.Cfg.VocabSize], nil
}

func (r *generateRun) prefillShortChunks(toPrefill []int32) ([]float32, error) {
	e := r.e
	prevChunkR := make([]float32, e.Cfg.HCD)
	hasPrevChunkR := false
	var logits []float32
	for off := 0; off < len(toPrefill); {
		if r.req.Ctx != nil {
			if err := r.req.Ctx.Err(); err != nil {
				return nil, err
			}
		}
		end := min(off+MaxBatchT, len(toPrefill))
		chunk := toPrefill[off:end]
		isLastChunk := end == len(toPrefill)
		chunkLogits, err := e.ForwardBatch(r.st, chunk, isLastChunk, r.req.ESPOn, true)
		if err != nil {
			return nil, fmt.Errorf("prefill chunk [%d:%d]: %w", r.common+off, r.common+end, err)
		}
		if e.mtp != nil && !e.disableSpeculative {
			if hasPrevChunkR {
				_ = e.mtp.PopulateKV(chunk[0], prevChunkR, r.common+off-1)
			}
			if len(chunk) > 1 {
				_ = e.mtp.PopulateKVBatch(chunk[1:], r.st.LastR[:(len(chunk)-1)*e.Cfg.HCD], r.common+off)
			}
			lastIdx := len(chunk) - 1
			copy(prevChunkR, r.st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
			hasPrevChunkR = true
		}
		if isLastChunk {
			lastIdx := len(chunk) - 1
			logits = chunkLogits[lastIdx*e.Cfg.VocabSize : (lastIdx+1)*e.Cfg.VocabSize]
			copy(r.lastR, r.st.LastR[lastIdx*e.Cfg.HCD:(lastIdx+1)*e.Cfg.HCD])
		}
		off = end
	}
	return logits, nil
}

func (r *generateRun) prefillPrompt(toPrefill []int32) ([]float32, error) {
	if len(toPrefill) < prefill.MinPrefillTokens {
		return r.prefillShortChunks(toPrefill)
	}
	if tailRem := r.e.predictPrefillTailRem(r.st, r.req.PromptTokens, r.common, len(toPrefill)); tailRem > 0 {
		return r.prefillWithTailCoalesce(toPrefill, tailRem)
	}
	logits, err := r.e.PrefillChunk(r.st, toPrefill, true, r.req.ESPOn)
	if err != nil {
		return nil, fmt.Errorf("PrefillChunk(%d tokens): %w", len(toPrefill), err)
	}
	copy(r.lastR, r.st.LastR[:r.e.Cfg.HCD])
	if r.e.adapt != nil && len(toPrefill) >= 16 {
		r.e.adapt.WarmFromPrefill(r.e)
	}
	return logits, nil
}

func (r *generateRun) proposeSuffixOrShadow(maxD int) ([]int32, bool) {
	e := r.e
	if e.mtp != nil && r.suffixCooldown > 0 {
		r.suffixCooldown--
		return nil, false
	}
	minOrd := 2
	if e.mtp != nil {
		switch {
		case r.st.Pos >= 16384:
			minOrd = 6
		case r.st.Pos >= 4096:
			minOrd = 5
		default:
			minOrd = 4
		}
	}
	sd, matchOrd, isWide := r.suffix.DraftWithMinOrder(r.baseTok, minOrd, maxD)
	if len(sd) >= 2 || isWide {
		if e.mtp != nil && r.suffixStreak == 0 {
			if r.st.Pos >= 16384 && len(sd) > 8 {
				sd = sd[:8]
			} else if r.st.Pos >= 1024 && matchOrd == 4 && len(sd) > 6 {
				sd = sd[:6]
			}
		}
		e.Metrics.SuffixHits.Add(1)
		return sd, true
	}
	if sh := r.shadow.DraftJSONOrDiff(r.gen, maxD); len(sh) >= 2 {
		if e.mtp != nil && r.suffixStreak == 0 && r.st.Pos >= 4096 && len(sh) > 8 {
			sh = sh[:8]
		}
		e.Metrics.SuffixHits.Add(1)
		return sh, true
	}
	return nil, false
}

func (r *generateRun) proposeMTPDraft(maxD int) (drafts []int32, draftDistSteps int, draftDistBDA uint64, usedMTP bool) {
	e := r.e
	if e.mtp == nil || r.st.MRoPEDelta != 0 {
		return nil, 0, 0, false
	}
	tMTP := time.Now()
	specK := MTPDefaultSpec
	if e.mtpSpecOverride > 0 {
		specK = e.mtpSpecOverride
	}
	specK = min(specK, maxD)
	var mtpSamp *MTPDraftSampling
	if !r.isPureGreedy && effectiveTemperature(r.req.Sampling, r.inThinking) > 0 {
		mtpSamp = &MTPDraftSampling{Params: r.req.Sampling, InThinking: r.inThinking, StartPos: uint64(r.st.Pos) + 1}
	}
	minCum := float32(MTPDefaultCum)
	if mtpSamp != nil {
		minCum = 0.0
	}
	if e.mtpCumOverride > 0 {
		minCum = e.mtpCumOverride
	}
	var md []int32
	var errMTP error
	if r.gpuRValid {
		md, errMTP = e.mtp.DraftFromGPURWithSampling(r.baseTok, r.lastR, r.st.Pos-1, specK, minCum, mtpSamp)
	} else {
		md, errMTP = e.mtp.DraftWithSampling(r.baseTok, r.lastR, r.st.Pos-1, specK, minCum, mtpSamp)
	}
	r.gpuRValid = false
	if errMTP == nil {
		usedMTP = true
		drafts, draftDistSteps, draftDistBDA = r.finalizeMTPDraft(md, maxD)
	}
	if e.ProfileDecode != nil {
		e.ProfileDecode.MTPDraftMS += float64(time.Since(tMTP).Microseconds()) / 1000.0
		e.ProfileDecode.MTPDraftCalls++
		e.ProfileDecode.MTPActiveSteps += e.mtp.lastActiveSteps
		e.ProfileDecode.MTPGPUExecSteps += e.mtp.lastGPUExecSteps
	}
	return drafts, draftDistSteps, draftDistBDA, usedMTP
}

func (r *generateRun) finalizeMTPDraft(md []int32, maxD int) (drafts []int32, draftDistSteps int, draftDistBDA uint64) {
	if len(md) == 0 {
		return nil, 0, 0
	}
	e := r.e
	drafts = md
	if e.mtp.lastDraftDistSteps > 0 && e.mtp.scDraftDist != nil {
		draftDistSteps, draftDistBDA = e.mtp.lastDraftDistSteps, e.mtp.scDraftDist.Addr
	}
	if capExtra := min(7-len(drafts), maxD-len(drafts)); capExtra > 0 {
		var pend [24]int32
		pend[0] = r.baseTok
		nP := 1 + copy(pend[1:], drafts)
		if ext := r.suffix.DraftAfter(pend[:nP], 6, capExtra); len(ext) > 0 {
			drafts = append(drafts, ext...)
		}
	}
	return drafts, draftDistSteps, draftDistBDA
}

func (r *generateRun) proposeDrafts(rem int) (drafts []int32, usedSuffix bool, distSteps int, distBDA uint64) {
	tDH := time.Now()
	maxD := min(rem-1, speculative.WideSuffixMaxK)
	drafts, usedSuffix = r.proposeSuffixOrShadow(maxD)
	if r.e.ProfileDecode != nil {
		r.e.ProfileDecode.DraftHostMS += float64(time.Since(tDH).Microseconds()) / 1000.0
	}
	usedMTP := false
	if len(drafts) == 0 {
		drafts, distSteps, distBDA, usedMTP = r.proposeMTPDraft(maxD)
	}
	if len(drafts) > 0 && !usedMTP && r.e.mtp != nil && r.st.Pos > 0 {
		r.e.mtp.EnqueueKV([]int32{r.baseTok}, r.lastR, r.st.Pos-1)
		r.gpuRValid = false
	}
	return drafts, usedSuffix, distSteps, distBDA
}

func (r *generateRun) verifySpecWindow(win, drafts []int32, basePos uint64, distSteps int, distBDA uint64) (speculative.VerifyResult, string, error) {
	e := r.e
	switch {
	case r.isPureGreedy:
		if _, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: win, computeLogits: true, espOn: r.req.ESPOn, greedyArgmax: true, outTopIDs: r.topIDsBuf[:len(win)]}); err != nil {
			return speculative.VerifyResult{}, "", fmt.Errorf("spec verify batch (T=%d): %w", len(win), err)
		}
		tVer := time.Now()
		vr := speculative.VerifyWindowTopIDs(r.topIDsBuf[:len(win)], drafts, r.inThinking, tokenizer.TokenThinkStart, tokenizer.TokenThinkEnd)
		if e.ProfileDecode != nil {
			e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
		}
		return vr, "spec_greedy", nil
	case e.canUseGPUSampling(r.req.Sampling, r.penCount):
		e.prepareGPUSampleParam(gpuSampleParamArgs{sp: r.req.Sampling, batchT: len(win), drafts: drafts, startPos: basePos + 1, inThinking: r.inThinking, hasThinkTempSplit: r.hasThinkTempSplit, isSpeculative: true, basePenCount: r.penCount, penIdx: r.penIdx, draftDistSteps: distSteps, draftDistAddr: distBDA})
		if _, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: win, computeLogits: true, espOn: r.req.ESPOn, gpuSample: true}); err != nil {
			return speculative.VerifyResult{}, "", fmt.Errorf("spec verify batch gpu-sample (T=%d): %w", len(win), err)
		}
		tVer := time.Now()
		vr := e.readGPUSampleResult()
		if e.ProfileDecode != nil {
			e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
		}
		return vr, "spec_gpu", nil
	default:
		winLogits, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: win, computeLogits: true, espOn: r.req.ESPOn, borrowLogits: true})
		if err != nil {
			return speculative.VerifyResult{}, "", fmt.Errorf("spec verify batch (T=%d): %w", len(win), err)
		}
		tVer := time.Now()
		var winCounts map[int32]int
		if r.hasPenalties {
			winCounts = make(map[int32]int, len(r.genCounts)+len(drafts))
			maps.Copy(winCounts, r.genCounts)
		}
		vr := speculative.VerifyWindowStochastic(
			winLogits, speculative.VerifyWindowConfig{VocabSize: e.Cfg.VocabSize, Drafts: drafts, BasePos: basePos, InThinking: r.inThinking, HasThinkingTempSplit: r.hasThinkTempSplit, ThinkStartToken: tokenizer.TokenThinkStart, ThinkEndToken: tokenizer.TokenThinkEnd},
			func(row []float32, draftTok int32, inThink bool, pos uint64) (bool, int32) {
				var qDist *isa.DraftDistStep
				if stepIdx := int(pos - (basePos + 1)); stepIdx >= 0 && stepIdx < distSteps && e.mtp != nil && e.mtp.hDraftDist != nil {
					qDist = &e.mtp.hDraftDist[stepIdx]
				}
				ok, tok := VerifyDraftTokenStochasticFullDistWithPenalties(row, StochasticVerifyArgs{Counts: winCounts, DraftTok: draftTok, QDist: qDist, Params: r.req.Sampling, InThinking: inThink, Pos: pos})
				if r.hasPenalties {
					winCounts[tok]++
				}
				return ok, tok
			},
			func(row []float32, inThink bool, pos uint64) int32 {
				return SampleWithPenalties(row, winCounts, r.req.Sampling, inThink, pos)
			},
		)
		if e.ProfileDecode != nil {
			e.ProfileDecode.VerifyMS += float64(time.Since(tVer).Microseconds()) / 1000.0
		}
		return vr, "spec_cpu", nil
	}
}

func (r *generateRun) runSpecStep(drafts []int32, usedSuffix bool, distSteps int, distBDA uint64) error {
	e := r.e
	win := make([]int32, 1+len(drafts))
	win[0] = r.baseTok
	copy(win[1:], drafts)
	basePos := uint64(r.st.Pos)
	vr, specPath, err := r.verifySpecWindow(win, drafts, basePos, distSteps, distBDA)
	if err != nil {
		return err
	}
	if err := e.CommitBatch(r.st, vr.CommitCount); err != nil {
		return fmt.Errorf("spec commit (k=%d): %w", vr.CommitCount, err)
	}
	r.suffix.Append(win[:vr.CommitCount])
	e.Metrics.SpecWindows.Add(1)
	e.Metrics.SpecDraftTokens.Add(int64(len(drafts)))
	e.Metrics.SpecAcceptedTokens.Add(int64(vr.CommitCount - 1))
	if usedSuffix {
		if vr.CommitCount-1 >= 2 {
			r.suffixStreak++
			r.suffixCooldown = 0
		} else {
			r.suffixStreak = 0
			r.suffixCooldown = 4
		}
		specPath += "+suffix"
	} else {
		specPath += "+mtp"
	}
	for _, tok := range vr.EmittedTokens {
		if !r.emitStopOrPush(tok, specPath) {
			break
		}
		if len(r.gen) >= r.maxTok {
			r.stopSource, r.stoppedEarly = "max_tokens", true
			break
		}
	}
	if r.stoppedEarly {
		return nil
	}
	prevPendLen := 0
	if e.mtp != nil {
		prevPendLen = len(e.mtp.pendToks)
		if vr.CommitCount > 1 {
			e.mtp.EnqueueKV(win[1:vr.CommitCount], r.st.LastR[:(vr.CommitCount-1)*e.Cfg.HCD], int(basePos))
		}
	}
	copy(r.lastR, r.st.LastR[vr.LastRIndex*e.Cfg.HCD:(vr.LastRIndex+1)*e.Cfg.HCD])
	r.baseTok, r.inThinking = vr.NextBaseTok, vr.EndThinking
	r.gpuRValid = e.mtp != nil && prevPendLen == 0 && vr.CommitCount-1 <= 6 && vr.LastRIndex == vr.CommitCount-1
	if e.checkpointIntv > 0 && !r.savedThinkEndCP && len(r.gen) >= 128 && slices.Contains(win[1:vr.CommitCount], tokenizer.TokenThinkEnd) {
		copy(r.st.LastR[:e.Cfg.HCD], r.lastR)
		if e.mtp != nil {
			_ = e.mtp.FlushPendingKV()
		}
		r.gpuRValid = false
		_ = e.SaveCheckpoint(r.st)
		r.savedThinkEndCP = true
	}
	return nil
}

func (r *generateRun) runT1Step(wantThinkEndBoundary bool) error {
	e := r.e
	r.suffix.Append([]int32{r.baseTok})
	var nextID int32
	t1Path := "t1_cpu"
	switch {
	case r.isPureGreedy:
		t1Path = "t1_greedy"
		if _, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: []int32{r.baseTok}, computeLogits: true, espOn: r.req.ESPOn, commit: true, greedyArgmax: true, outTopIDs: r.topIDsBuf[:1]}); err != nil {
			return fmt.Errorf("decode step: %w", err)
		}
		nextID = r.topIDsBuf[0]
	case e.canUseGPUSampling(r.req.Sampling, r.penCount):
		t1Path = "t1_gpu"
		e.prepareGPUSampleParam(gpuSampleParamArgs{sp: r.req.Sampling, batchT: 1, startPos: uint64(r.st.Pos) + 1, inThinking: r.inThinking, hasThinkTempSplit: r.hasThinkTempSplit, basePenCount: r.penCount, penIdx: r.penIdx})
		if _, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: []int32{r.baseTok}, computeLogits: true, espOn: r.req.ESPOn, commit: true, gpuSample: true}); err != nil {
			return fmt.Errorf("decode step gpu-sample: %w", err)
		}
		nextID = int32(e.hSampleOut.NextBaseTok)
	default:
		stepLogits, err := e.forwardBatchCore(r.st, forwardBatchArgs{tokens: []int32{r.baseTok}, computeLogits: true, espOn: r.req.ESPOn, commit: true, borrowLogits: true})
		if err != nil {
			return fmt.Errorf("decode step: %w", err)
		}
		nextID = SampleWithPenalties(stepLogits, r.genCounts, r.req.Sampling, r.inThinking, uint64(r.st.Pos))
	}
	if e.mtp != nil && !e.disableSpeculative {
		needBackfill := (len(e.mtp.pendToks) == 0 && e.mtp.kvPos <= r.st.Pos-2) ||
			(len(e.mtp.pendToks) > 0 && e.mtp.pendStartPos+len(e.mtp.pendToks) <= r.st.Pos-2)
		if r.st.Pos >= 2 && needBackfill {
			e.mtp.EnqueueKV([]int32{r.baseTok}, r.lastR, r.st.Pos-2)
		}
		copy(r.lastR, r.st.LastR[:e.Cfg.HCD])
		r.gpuRValid = len(e.mtp.pendToks) == 0
	}
	if wantThinkEndBoundary {
		if e.mtp != nil {
			_ = e.mtp.FlushPendingKV()
		}
		r.gpuRValid = false
		_ = e.SaveCheckpoint(r.st)
		r.savedThinkEndCP = true
	}
	if !r.emitStopOrPush(nextID, t1Path) {
		return nil
	}
	r.baseTok = nextID
	return nil
}

func (r *generateRun) initDecodeDrafters() {
	tDraftInit := time.Now()
	if r.st.suffix == nil {
		r.st.suffix = speculative.NewSuffixDrafter()
	}
	r.st.suffix.SyncTokens(r.req.PromptTokens, r.common)
	r.suffix = r.st.suffix
	r.shadow = speculative.NewShadowAutomaton(
		func(s string) []int32 { return r.e.Tokenizer.Encode(s, false) },
		func(toks []int32) string { return r.e.Tokenizer.Decode(toks, false) },
	)
	r.shadow.SetSourceTokens(r.req.PromptTokens)
	if r.e.ProfileDecode != nil {
		r.e.ProfileDecode.DraftInitMS += float64(time.Since(tDraftInit).Microseconds()) / 1000.0
	}
}

func (r *generateRun) runDecodeLoop() error {
	e := r.e
	r.initDecodeDrafters()
	for !r.stoppedEarly && len(r.gen) < r.maxTok {
		if r.req.Ctx != nil {
			if err := r.req.Ctx.Err(); err != nil {
				return err
			}
		}
		if e.maxCtx > 0 && r.st.Pos >= e.maxCtx {
			r.finishReason, r.stopSource = "length", "max_ctx"
			break
		}
		rem := r.maxTok - len(r.gen)
		if e.maxCtx > 0 {
			rem = min(rem, e.maxCtx-r.st.Pos)
		}
		wantThinkEndT1 := e.checkpointIntv > 0 && !r.savedThinkEndCP && r.baseTok == tokenizer.TokenThinkEnd && len(r.gen) >= 128
		var drafts []int32
		var usedSuffix bool
		var distSteps int
		var distBDA uint64
		if !e.disableSpeculative && rem > 1 && !wantThinkEndT1 {
			drafts, usedSuffix, distSteps, distBDA = r.proposeDrafts(rem)
		}
		if len(drafts) > 0 {
			if err := r.runSpecStep(drafts, usedSuffix, distSteps, distBDA); err != nil {
				return err
			}
		} else if err := r.runT1Step(wantThinkEndT1); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) attachImageSpans(st *SessionState, req GenerateRequest, reqImgDigest string) func() {
	if len(req.ImageSpans) == 0 {
		return func() {}
	}
	st.ImageDigest = reqImgDigest
	imgMap := make(map[int][]float32)
	for _, sp := range req.ImageSpans {
		for k, vec := range sp.Embeds {
			if len(vec) == e.Cfg.D {
				imgMap[sp.TokenOffset+k] = vec
			}
		}
	}
	pos3D, mropeDelta := BuildMRoPEPositions(len(req.PromptTokens), req.ImageSpans)
	st.activeImgEmbeds, st.activePos3D, st.MRoPEDelta = imgMap, pos3D, mropeDelta
	return func() { st.activeImgEmbeds, st.activePos3D = nil, nil }
}

func (e *Engine) newGenerateRun(req GenerateRequest, st *SessionState, common int) *generateRun {
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 256
	}
	hasPenalties := req.Sampling.HasPenalties()
	r := &generateRun{
		e: e, req: req, st: st, common: common, lastR: make([]float32, e.Cfg.HCD),
		maxTok: maxTok, emitter: newTokenStreamEmitter(req.StopStrings, req.OnToken),
		hasPenalties: hasPenalties, finishReason: "length",
		hasThinkTempSplit: req.Sampling.ThinkingTemperature >= 0 && req.Sampling.ThinkingTemperature != req.Sampling.Temperature,
		isPureGreedy:      !hasPenalties && req.Sampling.Temperature <= 0 && req.Sampling.ThinkingTemperature <= 0,
	}
	if hasPenalties {
		r.genCounts, r.penIdx = make(map[int32]int, 64), make(map[int32]int, 64)
	}
	return r
}

func checkCtxErr(ctx context.Context) error {
	if ctx != nil {
		return ctx.Err()
	}
	return nil
}

// Generate runs prefill (with automatic prefix cache reuse) and decode.
func (e *Engine) Generate(req GenerateRequest) (*GenerateResult, error) {
	if err := checkCtxErr(req.Ctx); err != nil {
		return nil, err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := checkCtxErr(req.Ctx); err != nil {
		return nil, err
	}
	e.Metrics.ActiveRequests.Add(1)
	defer e.Metrics.ActiveRequests.Add(-1)
	e.Metrics.TotalRequests.Add(1)
	if e.cpuPool != nil {
		e.cpuPool.SetActive(true)
		defer e.cpuPool.SetActive(false)
	}
	if e.pinHostCore0 {
		defer cpuexec.PinCurrentThreadToCore(0)()
	}
	if len(req.PromptTokens) == 0 {
		return nil, fmt.Errorf("empty prompt tokens")
	}
	if e.maxCtx > 0 && len(req.PromptTokens) > e.maxCtx {
		return nil, &ContextLengthError{PromptTokens: len(req.PromptTokens), MaxContext: e.maxCtx}
	}
	st := e.activeSession
	st.activeCtx = req.Ctx
	defer func() { st.activeCtx = nil }()

	reqImgDigest := computeImageDigest(req.ImageSpans)
	common := e.resolvePrefixReuse(st, req, reqImgDigest)
	if common == 0 {
		e.ResetSession(st, req.ESPOn)
		if e.mtp != nil {
			e.mtp.Reset()
		}
	}
	defer e.attachImageSpans(st, req, reqImgDigest)()

	r := e.newGenerateRun(req, st, common)
	tPrefill := time.Now()
	logits, err := r.prefillPrompt(req.PromptTokens[common:])
	if err != nil {
		return nil, err
	}
	prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0
	st.activeImgEmbeds, st.activePos3D = nil, nil
	if e.checkpointIntv > 0 && st.Pos >= 128 {
		_ = e.SaveCheckpoint(st)
	}
	toPrefillLen := len(req.PromptTokens) - common
	e.Metrics.TotalPromptTokens.Add(int64(toPrefillLen))
	prefillTokPerS := 0.0
	if prefillMS > 0 {
		prefillTokPerS = float64(toPrefillLen) / (prefillMS / 1000.0)
	}
	e.Metrics.SetLastPrefill(prefillMS, prefillTokPerS)
	for _, tid := range req.PromptTokens {
		r.inThinking = UpdateThinkingState(r.inThinking, tid)
	}
	e.reclaimAutoSpilledPrefillVRAM(st.Pos)

	tDecode := time.Now()
	firstTok := SampleWithPenalties(logits, r.genCounts, req.Sampling, r.inThinking, uint64(st.Pos))
	if r.emitStopOrPush(firstTok, "first_token") {
		r.baseTok = firstTok
		if err := r.runDecodeLoop(); err != nil {
			return nil, err
		}
	}
	if r.finishReason == "length" && r.stopSource == "" {
		r.stopSource = "max_tokens"
	}
	r.emitter.Flush()
	decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
	e.Metrics.TotalGenTokens.Add(int64(len(r.gen)))
	decodeTokPerS := 0.0
	if decodeMS > 0 && len(r.gen) > 0 {
		decodeTokPerS = float64(len(r.gen)) / (decodeMS / 1000.0)
	}
	e.Metrics.SetLastDecode(decodeMS, decodeTokPerS)
	return &GenerateResult{
		Tokens: r.gen, Text: r.emitter.emitted.String(), StoppedString: r.emitter.stoppedStr,
		StopToken: r.stopToken, StopSource: r.stopSource, PromptTokens: len(req.PromptTokens),
		CachedPrefix: common, PrefillMS: prefillMS, PrefillTokPerS: prefillTokPerS,
		DecodeMS: decodeMS, DecodeTokPerS: decodeTokPerS, FinishReason: r.finishReason,
	}, nil
}
