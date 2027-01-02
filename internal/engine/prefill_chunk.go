package engine

import (
	"fmt"
	"math"
	"os"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (e *Engine) headAlignPrefill(st *SessionState, tokens []int32, espOn bool) ([]int32, error) {
	if e.Cfg.CompressRatio <= 1 || st.Pos <= 0 {
		return tokens, nil
	}
	headRem := (e.Cfg.CompressRatio - st.Pos%e.Cfg.CompressRatio) % e.Cfg.CompressRatio
	if headRem == 0 || len(tokens) < 64 || len(tokens) <= headRem || (st.Pos+len(tokens)) <= (e.Cfg.IdxTopK+e.Cfg.CompressRatio-1) {
		return tokens, nil
	}
	var prevLastR []float32
	if e.mtp != nil && !e.disableSpeculative && len(st.LastR) >= e.Cfg.HCD {
		prevLastR = make([]float32, e.Cfg.HCD)
		copy(prevLastR, st.LastR[:e.Cfg.HCD])
	}
	headBasePos := st.Pos
	headPart := tokens[:headRem]
	if _, err := e.ForwardBatch(st, headPart, false, espOn, true); err != nil {
		return nil, fmt.Errorf("PrefillChunk head-align (%d tokens): %w", headRem, err)
	}
	if err := e.waitPendingCommit(); err != nil {
		return nil, err
	}
	if e.mtp != nil && !e.disableSpeculative {
		if len(e.mtp.pendToks) > 0 {
			_ = e.mtp.FlushPendingKV()
		}
		if len(prevLastR) == e.Cfg.HCD && headBasePos > 0 {
			_ = e.mtp.PopulateKV(headPart[0], prevLastR, headBasePos-1)
		}
		if headRem > 1 {
			_ = e.mtp.PopulateKVBatch(headPart[1:], st.LastR[:(headRem-1)*e.Cfg.HCD], headBasePos)
		}
	}
	if headRem > 1 {
		copy(st.LastR[:e.Cfg.HCD], st.LastR[(headRem-1)*e.Cfg.HCD:headRem*e.Cfg.HCD])
	}
	return tokens[headRem:], nil
}

func (e *Engine) buildPrefillPLEInput(st *SessionState, tokens []int32) (bool, []int32, int, int) {
	hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
	predMax := 18432
	if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() > predMax {
		predMax = e.pf.ws.MaxTokens()
	}
	if st.residentCells >= 512 && predMax > st.residentCells-4 {
		predMax = max(((st.residentCells-4)/4)*4, 256)
	}
	if !hasPLE {
		return false, nil, 0, predMax
	}
	plePrefixLen := min(len(st.Tokens), 2)
	pleToks := make([]int32, plePrefixLen+len(tokens))
	if plePrefixLen > 0 {
		copy(pleToks[:plePrefixLen], st.Tokens[len(st.Tokens)-plePrefixLen:])
	}
	copy(pleToks[plePrefixLen:], tokens)
	return true, pleToks, plePrefixLen, predMax
}

func (e *Engine) computePrefillNeedWS(st *SessionState, tokens []int32, predSpans []prefill.ChunkSpan, predMax int) int {
	need := len(tokens)
	maxSpan := 0
	for _, sp := range predSpans {
		maxSpan = max(maxSpan, sp.End-sp.Start)
	}
	if maxSpan > 0 && maxSpan < need {
		need = maxSpan
	}
	if e.kvQuant.IsSealKV() && e.optInFast && e.sealUseINT8Rot() && len(tokens) >= 2048 && (st.Pos+len(tokens)+3)/4 > 150000 {
		need = max(need, min(predMax, 16384))
	}
	return need
}

func (e *Engine) takePrefillPLECh0(pleToks []int32, plePrefixLen int, span0 prefill.ChunkSpan, preChunk0Ch *chan pleCompactRes, preChunk0Len int) chan pleCompactRes {
	ch0Len := span0.End - span0.Start
	if *preChunk0Ch != nil && preChunk0Len == ch0Len {
		ch := *preChunk0Ch
		*preChunk0Ch = nil
		return ch
	}
	if *preChunk0Ch != nil {
		r := <-*preChunk0Ch
		r.release()
		*preChunk0Ch = nil
	}
	return e.startPLECompactRead(pleToks, plePrefixLen+span0.Start, ch0Len)
}

func (e *Engine) PrefillChunk(st *SessionState, tokens []int32, computeLastLogits, espOn bool) ([]float32, error) {
	if err := e.waitPendingCommit(); err != nil {
		return nil, err
	}
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("PrefillChunk: empty tokens")
	}
	st.kvPromoteStep = 0
	tokens, err := e.headAlignPrefill(st, tokens, espOn)
	if err != nil {
		return nil, err
	}
	hasPLE, pleToks, plePrefixLen, predMax := e.buildPrefillPLEInput(st, tokens)
	allowHeadStart := (st.Pos <= 0 || len(tokens) > 24576) && e.shouldAllowPLEHeadStart(pleToks, plePrefixLen, len(tokens), predMax)
	predSpans := planPrefillSpans(len(tokens), predMax, allowHeadStart)
	needWSTokens := e.computePrefillNeedWS(st, tokens, predSpans, predMax)

	var preChunk0Ch, curPLECh chan pleCompactRes
	preChunk0Len := 0
	if hasPLE && len(predSpans) > 0 {
		preChunk0Len = predSpans[0].End - predSpans[0].Start
		preChunk0Ch = e.startPLECompactRead(pleToks, plePrefixLen, preChunk0Len)
	}
	defer func() {
		if preChunk0Ch != nil {
			r := <-preChunk0Ch
			r.release()
		}
		if curPLECh != nil {
			r := <-curPLECh
			r.release()
		}
	}()
	ps, err := e.ensurePrefillReadyTimed(needWSTokens)
	if err != nil {
		return nil, err
	}
	maxChunk := ps.ws.MaxTokens()
	if st.residentCells >= 512 && maxChunk > st.residentCells-4 {
		maxChunk = max(((st.residentCells-4)/4)*4, 256)
	}
	spans := e.resplitSealKVSpans(st, ps.ws, planPrefillSpans(len(tokens), maxChunk, allowHeadStart))
	if hasPLE && len(spans) > 0 {
		curPLECh = e.takePrefillPLECh0(pleToks, plePrefixLen, spans[0], &preChunk0Ch, preChunk0Len)
	}
	return e.runPrefillSpansArgs(ps, st, prefillSpansArgs{
		tokens: tokens, spans: spans, pleToks: pleToks, plePrefixLen: plePrefixLen,
		hasPLE: hasPLE, computeLastLogits: computeLastLogits, espOn: espOn, curPLECh: &curPLECh,
	})
}

func (e *Engine) ensurePrefillReadyTimed(needWSTokens int) (*prefillState, error) {
	var tReady time.Time
	if e.ProfilePrefill != nil {
		tReady = time.Now()
	}
	prevSpilled := e.pfAutoSpilledSegs
	ps, err := e.ensurePrefillReady(needWSTokens)
	if err != nil {
		return nil, err
	}
	if e.ProfilePrefill != nil {
		e.ProfilePrefill.ReadyMS += float64(time.Since(tReady).Microseconds()) / 1000.0
		if d := e.pfAutoSpilledSegs - prevSpilled; d > 0 {
			e.ProfilePrefill.SpillSegs += d
		}
	}
	return ps, nil
}

type prefillSpansArgs struct {
	tokens            []int32
	spans             []prefill.ChunkSpan
	pleToks           []int32
	plePrefixLen      int
	hasPLE            bool
	computeLastLogits bool
	espOn             bool
	curPLECh          *chan pleCompactRes
}

func (e *Engine) afterPrefillSpan(st *SessionState, a prefillSpansArgs, sp prefill.ChunkSpan, isLast bool, lastCPBucket *int) {
	if a.hasPLE && (len(a.spans) > 1 || sp.End-sp.Start >= 4096) {
		e.maybeGrowPLECacheOnDemand()
	}
	if e.checkpointIntv > 0 && !isLast {
		if curBucket := st.Pos / e.checkpointIntv; curBucket > *lastCPBucket {
			_ = e.SaveCheckpoint(st)
			*lastCPBucket = curBucket
		}
	}
}

func (e *Engine) runPrefillSpansArgs(ps *prefillState, st *SessionState, a prefillSpansArgs) ([]float32, error) {
	var lastLogits []float32
	lastCPBucket := 0
	if e.checkpointIntv > 0 {
		lastCPBucket = st.Pos / e.checkpointIntv
	}
	for ci, sp := range a.spans {
		if st.activeCtx != nil {
			if err := st.activeCtx.Err(); err != nil {
				return nil, err
			}
		}
		isLast := ci == len(a.spans)-1
		inPLE := *a.curPLECh
		*a.curPLECh = nil
		var onPLEConsumed func()
		if a.hasPLE && !isLast {
			nextSp := a.spans[ci+1]
			onPLEConsumed = func() {
				*a.curPLECh = e.startPLECompactRead(a.pleToks, a.plePrefixLen+nextSp.Start, nextSp.End-nextSp.Start)
			}
		}
		lg, err := e.prefillSingleChunk(ps, st, prefillSingleChunkArgs{
			tokens: a.tokens[sp.Start:sp.End], computeLastLogits: a.computeLastLogits && isLast,
			espOn: a.espOn, prefetchedPLE: inPLE, onPLEConsumed: onPLEConsumed,
		})
		if err != nil {
			return nil, fmt.Errorf("PrefillChunk[%d:%d]: %w", sp.Start, sp.End, err)
		}
		if isLast {
			lastLogits = lg
		}
		e.afterPrefillSpan(st, a, sp, isLast, &lastCPBucket)
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	return lastLogits, nil
}

func usePrefillSDMA(T int) bool {
	switch os.Getenv("SINFERENCE_PREFILL_SDMA") {
	case "0":
		return false
	case "1":
		return true
	default:
		return T <= 8192
	}
}

func (e *Engine) makePrefillExpertSource(eid int, loc *ExpertLoc) prefill.ExpertSource {
	src := prefill.ExpertSource{
		ExpertID: eid, GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
		GateSize: loc.GateSize, UpSize: loc.UpSize, DownSize: loc.DownSize,
	}
	if loc.Tier == TierRAM && loc.GTTBDAGate != 0 && loc.SegIdx >= 0 && loc.SegIdx < len(e.ramSegs) {
		seg := e.ramSegs[loc.SegIdx]
		src.GTTGatePtr, src.GTTUpPtr, src.GTTDownPtr = seg.GTTPtrOf(loc.PtrGate), seg.GTTPtrOf(loc.PtrUp), seg.GTTPtrOf(loc.PtrDown)
	}
	return src
}

type prefillSingleChunkArgs struct {
	tokens            []int32
	computeLastLogits bool
	espOn             bool
	prefetchedPLE     chan pleCompactRes
	onPLEConsumed     func()
}

type preStreamRes struct {
	half     int
	slotByID [512]int
	slots    []prefill.RingSlotInfo
}

type prefillChunkRun struct {
	e                  *Engine
	ps                 *prefillState
	st                 *SessionState
	tokens             []int32
	computeLastLogits  bool
	espOn              bool
	T                  int
	basePos            int
	oldTokLen          int
	embRB              uint64
	prof               *PrefillProfile
	t0                 time.Time
	needMTP            bool
	pleCh              chan pleCompactRes
	onPLEConsumed      func()
	chunkPos3DAddr     uint64
	pendingSem         uint64
	prevPreHalfFreeSem uint64
	lastMoEHalf        int
	idxSyncWG          sync.WaitGroup
	idxPrePackedWrote  [64]bool
	prevLayerFusedHC   bool
	canSingleFlush     bool
}

func (r *prefillChunkRun) stageAndUploadEmbeddings() (uint64, error) {
	e := r.e
	ws := r.ps.ws
	cfg := &e.Cfg
	hasChunkImages := false
	if len(r.st.activeImgEmbeds) > 0 {
		for t := range r.T {
			if r.st.activeImgEmbeds[r.basePos+t] != nil {
				hasChunkImages = true
				break
			}
		}
	}
	useGPUIQ4XSEmb := !hasChunkImages && e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0
	if len(r.st.activePos3D) > 0 || r.st.MRoPEDelta != 0 {
		for t := range r.T {
			p3 := r.st.ropePos3D(r.basePos + t)
			ws.HPos3D[t*3+0], ws.HPos3D[t*3+1], ws.HPos3D[t*3+2] = p3[0], p3[1], p3[2]
		}
		r.chunkPos3DAddr = ws.Pos3D.Addr
	}
	if err := r.stageEmbWorkers(useGPUIQ4XSEmb, hasChunkImages); err != nil {
		return 0, err
	}
	if r.prof != nil {
		r.prof.EmbMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	return r.submitEmbUploadCB(useGPUIQ4XSEmb)
}

func (r *prefillChunkRun) stageEmbWorkerRange(start, end int, useGPUIQ4XSEmb, hasChunkImages bool) error {
	e := r.e
	ws := r.ps.ws
	if useGPUIQ4XSEmb {
		rb := int(r.embRB)
		for t := start; t < end; t++ {
			embOff := uint64(r.tokens[t]) * r.embRB
			copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+r.embRB])
		}
		return nil
	}
	cfg := &e.Cfg
	for t := start; t < end; t++ {
		if hasChunkImages {
			if imgVec := r.st.activeImgEmbeds[r.basePos+t]; imgVec != nil {
				copy(ws.HHostR[t*cfg.D:(t+1)*cfg.D], imgVec)
				continue
			}
		}
		embOff := uint64(r.tokens[t]) * r.embRB
		if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+r.embRB], ws.HHostR[t*cfg.D:(t+1)*cfg.D]); err != nil {
			return err
		}
	}
	return nil
}

func (r *prefillChunkRun) stageEmbWorkers(useGPUIQ4XSEmb, hasChunkImages bool) error {
	const embWorkers = 16
	var embWG sync.WaitGroup
	embChunk := (r.T + embWorkers - 1) / embWorkers
	var embErr error
	var embErrOnce sync.Once
	for w := range embWorkers {
		s := w * embChunk
		if s >= r.T {
			break
		}
		embWG.Add(1)
		go func(start, end int) {
			defer embWG.Done()
			if err := r.stageEmbWorkerRange(start, end, useGPUIQ4XSEmb, hasChunkImages); err != nil {
				embErrOnce.Do(func() { embErr = err })
			}
		}(s, min(s+embChunk, r.T))
	}
	embWG.Wait()
	return embErr
}

func (r *prefillChunkRun) submitEmbUploadCB(useGPUIQ4XSEmb bool) (uint64, error) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	embCB := ps.cbShExp[1]
	e.hsaCtx.BeginCmd(embCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(embCB, "Prefill/EmbUpload", -1)
	}
	if useGPUIQ4XSEmb {
		pcEmb := isa.PrefillBroadcastEmbIQ4XSPushConst{RawAddr: ws.HostR.Addr, LutAddr: e.lutIQ4BDA, DstAddr: ws.RFull.Addr, T: uint32(r.T), D: uint32(cfg.D)}
		_ = e.hsaCtx.RecordDispatch(embCB, ps.pBroadcastEmbIQ4XS, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), hsa.D3(uint32(cfg.D/256), uint32(r.T), 1))
	} else {
		pcEmb := isa.PrefillBroadcastEmbPushConst{SrcAddr: ws.HostR.Addr, DstAddr: ws.RFull.Addr, T: uint32(r.T), D: uint32(cfg.D)}
		_ = e.hsaCtx.RecordDispatch(embCB, ps.pBroadcastEmb, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), hsa.D3(uint32((cfg.D/4+127)/128), uint32(r.T), 1))
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(embCB)
	}
	if err := e.hsaCtx.EndCmd(embCB); err != nil {
		return 0, err
	}
	e.semSeq++
	embSig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, embCB, nil, 0, e.semGPU, embSig); err != nil {
		return 0, err
	}
	return embSig, nil
}

func (r *prefillChunkRun) execPreStreamBatch(layerIdx, preHalf, halfRing, maxPre int, useHotOrder bool) preStreamRes {
	e := r.e
	res := preStreamRes{half: preHalf}
	for i := range res.slotByID {
		res.slotByID[i] = -1
	}
	srcs := e.collectPreStreamSources(layerIdx, maxPre, useHotOrder)
	if len(srcs) == 0 {
		return res
	}
	var tStr time.Time
	if e.GPUProf != nil {
		tStr = time.Now()
	}
	var usedSDMA bool
	if usePrefillSDMA(r.T) {
		res.slots, usedSDMA = r.ps.ring.StreamBatchSDMA(srcs, preHalf*halfRing, 16)
	} else {
		res.slots = r.ps.ring.StreamBatchParallel(srcs, preHalf*halfRing, 16)
	}
	if e.GPUProf != nil {
		lbl := "ReBAR_PreStream16t"
		if usedSDMA {
			lbl = "ReBAR_PreStreamSDMA2"
		}
		e.GPUProf.RecordCPU("Prefill/MoE", lbl, float64(time.Since(tStr).Microseconds()))
	}
	for i, sl := range res.slots {
		res.slotByID[sl.ExpertID] = i
	}
	return res
}

func (r *prefillChunkRun) launchPreStream(layerIdx, preHalf int, waitFreeSem uint64) chan preStreamRes {
	if r.T < 64 || r.ps.ring == nil {
		return nil
	}
	halfRing := r.ps.ring.NumSlots() / 2
	if halfRing < 1 {
		return nil
	}
	maxPre := halfRing
	useHotOrder := false
	if r.T < 4096 {
		maxPre = min(max(r.T/16, 16), halfRing)
		useHotOrder = r.e.adapt != nil
	}
	ch := make(chan preStreamRes, 1)
	go func() {
		if waitFreeSem > 0 {
			_ = r.e.hsaCtx.WaitTimeline(r.e.semGPU, waitFreeSem, math.MaxUint64)
		}
		ch <- r.execPreStreamBatch(layerIdx, preHalf, halfRing, maxPre, useHotOrder)
	}()
	return ch
}

func (e *Engine) collectPreStreamSources(layerIdx, maxPre int, useHotOrder bool) []prefill.ExpertSource {
	type preEnt struct {
		src          prefill.ExpertSource
		gType, dType gguf.TensorType
		score        float32
	}
	var ents []preEnt
	cfg := &e.Cfg
	baseFlat := layerIdx * cfg.ExpertCount
	e.locMu.RLock()
	for eid := 0; eid < cfg.ExpertCount; eid++ {
		flat := baseFlat + eid
		loc := &e.expertLocs[flat]
		if loc.Tier != TierVRAM && loc.PtrGate != nil {
			var sc float32
			if useHotOrder && flat < len(e.adapt.scores) {
				sc = e.adapt.scores[flat]
			}
			ents = append(ents, preEnt{src: e.makePrefillExpertSource(eid, loc), gType: loc.GateType, dType: loc.DownType, score: sc})
		}
	}
	e.locMu.RUnlock()
	sort.Slice(ents, func(i, j int) bool {
		if useHotOrder && ents[i].score != ents[j].score {
			return ents[i].score > ents[j].score
		}
		if ents[i].gType != ents[j].gType {
			return ents[i].gType > ents[j].gType
		}
		if ents[i].dType != ents[j].dType {
			return ents[i].dType > ents[j].dType
		}
		return ents[i].src.ExpertID < ents[j].src.ExpertID
	})
	cnt := min(len(ents), maxPre)
	if cnt == 0 {
		return nil
	}
	srcs := make([]prefill.ExpertSource, cnt)
	for i := range cnt {
		srcs[i] = ents[i].src
	}
	return srcs
}

func (r *prefillChunkRun) submitWaitCBAWithPre(preLayer int, shExpCB, kvAsyncCB *hsa.PM4Recorder) (chan preStreamRes, uint64, error) {
	e := r.e
	if r.pendingSem == 0 && preLayer < 0 && shExpCB == nil {
		if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
			return nil, 0, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
		return nil, 0, nil
	}
	e.semSeq++
	routerSig := e.semSeq
	var waitS *hsa.Timeline
	if r.pendingSem != 0 {
		waitS = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, e.cbA, waitS, r.pendingSem, e.semGPU, routerSig); err != nil {
		return nil, 0, err
	}
	var shExpSig uint64
	if shExpCB != nil {
		e.semSeq++
		shExpSig = e.semSeq
		if err := e.hsaCtx.SubmitTimeline(0, shExpCB, e.semGPU, routerSig, e.semGPU, shExpSig); err != nil {
			return nil, 0, err
		}
	}
	if kvAsyncCB != nil {
		e.kvSemSeq++
		kvGathSig := e.kvSemSeq
		if err := e.hsaCtx.SubmitTimeline(e.kvQueue, kvAsyncCB, e.semGPU, routerSig, e.kvSem, kvGathSig); err != nil {
			return nil, 0, err
		}
		e.kvPrefetchSig, e.kvPrefetchLayer = kvGathSig, -2
	}
	var preCh chan preStreamRes
	if preLayer >= 0 {
		preCh = r.launchPreStream(preLayer, 1-r.lastMoEHalf, r.prevPreHalfFreeSem)
		r.prevPreHalfFreeSem = 0
	}
	if err := e.hsaCtx.WaitTimeline(e.semGPU, routerSig, math.MaxUint64); err != nil {
		if preCh != nil {
			<-preCh
		}
		return nil, 0, err
	}
	r.pendingSem = 0
	if e.GPUProf != nil && shExpCB == nil {
		_ = e.GPUProf.Flush()
	}
	return preCh, shExpSig, nil
}

func (r *prefillChunkRun) submitWaitCBA() error {
	_, _, err := r.submitWaitCBAWithPre(-1, nil, nil)
	return err
}

func (r *prefillChunkRun) launchMTPEmbStaging() chan struct{} {
	e := r.e
	ws := r.ps.ws
	cfg := &e.Cfg
	if !r.needMTP || r.T <= 1 || e.tokenEmbdInfo.Type != gguf.TypeIQ4_XS || cfg.D%256 != 0 || e.mtp.preFcNormEmbGPU == 0 || r.ps.pMTPEmbNormF16 == nil {
		return nil
	}
	done := make(chan struct{})
	subToks := r.tokens[1:]
	rb := int(r.embRB)
	go func() {
		defer close(done)
		nSub := len(subToks)
		nW := min(nSub, 12)
		var wg sync.WaitGroup
		ch := (nSub + nW - 1) / nW
		for w := 0; w < nW; w++ {
			s := w * ch
			if s >= nSub {
				break
			}
			en := min(s+ch, nSub)
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				for t := start; t < end; t++ {
					embOff := uint64(subToks[t]) * r.embRB
					copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+r.embRB])
				}
			}(s, en)
		}
		wg.Wait()
	}()
	return done
}

func (r *prefillChunkRun) buildLayerFusedHC(l int) *moeFusedHCParams {
	e := r.e
	if !e.optInFast || !r.canSingleFlush || r.ps.pWaveReduceHC == nil || l+1 >= e.Cfg.BlockCount || e.layers[l+1].hasPLE || l+1 < 2 || l+1 > 46 {
		return nil
	}
	var espAddr uint64
	var espSc float32
	espAdd := false
	if r.espOn && e.espLoaded && e.espDirs[l] != 0 {
		espAddr, espSc, espAdd = e.espDirs[l], e.espScales[l], e.espModeAdd
	}
	return &moeFusedHCParams{normBDA: e.layers[l+1].hcAttnNorm, espAddr: espAddr, espSc: espSc, espAdd: espAdd, useQ16In: true, useQ16Out: true}
}

func (r *prefillChunkRun) prepareLayerPLE(l int, gl *gpuLayer) (uint64, error) {
	if !gl.hasPLE {
		return 0, nil
	}
	pleRawBytes, err := r.stageLayerPLE()
	if err != nil || !gl.isQSA {
		return pleRawBytes, err
	}
	e := r.e
	if r.prof != nil {
		r.t0 = time.Now()
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/PLE", l)
	}
	r.recordLayerPLE(e.cbA, gl, pleRawBytes)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return 0, err
	}
	if err := r.submitWaitCBA(); err != nil {
		return 0, err
	}
	if r.prof != nil {
		r.prof.PLEMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	return pleRawBytes, nil
}

func (r *prefillChunkRun) submitDeferredSealQ2(cb *hsa.PM4Recorder) error {
	if cb == nil {
		return nil
	}
	e := r.e
	e.kvSemSeq++
	kvGathSig := e.kvSemSeq
	var waitSemQ2 *hsa.Timeline
	if r.pendingSem != 0 {
		waitSemQ2 = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(e.kvQueue, cb, waitSemQ2, r.pendingSem, e.kvSem, kvGathSig); err != nil {
		return err
	}
	e.kvPrefetchSig, e.kvPrefetchLayer = kvGathSig, -2
	return nil
}

func (r *prefillChunkRun) runLayer(l int) error {
	e := r.e
	gl := &e.layers[l]
	pleRawBytes, err := r.prepareLayerPLE(l, gl)
	if err != nil {
		return err
	}
	hasPrevAttn := l > 0 && !gl.hasPLE
	espLayerAttn := l - 1
	if !hasPrevAttn {
		espLayerAttn = -1
	}
	hc := prefillHCReadArgs{
		T: r.T, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject,
		hasPrev: hasPrevAttn, useQ16In: e.optInFast && l >= 2, useQ16Out: e.optInFast && l >= 1 && l <= 46,
		prevIsQ16: e.optInFast && l >= 2, skipHCWriteNorm: r.prevLayerFusedHC, espLayer: espLayerAttn, espOn: r.espOn, s8Block: 256,
	}
	useQ16FFN := e.optInFast && l >= 1 && l <= 46
	var preCh chan preStreamRes
	var shExpSig uint64
	var deferredSealQ2CB *hsa.PM4Recorder
	if !gl.isQSA {
		preCh, shExpSig, err = r.runPrefillGDNLayer(l, gl, pleRawBytes, hc)
	} else {
		preCh, shExpSig, deferredSealQ2CB, err = r.runPrefillQSALayer(l, gl, hc, useQ16FFN)
	}
	if err != nil {
		return err
	}
	var preSlots []prefill.RingSlotInfo
	var preSlotByID *[512]int
	preHalf := -1
	if preCh != nil {
		res := <-preCh
		preHalf, preSlots, preSlotByID = res.half, res.slots, &res.slotByID
	}
	var mtpEmbDone chan struct{}
	if l == e.Cfg.BlockCount-1 {
		mtpEmbDone = r.launchMTPEmbStaging()
	}
	defer func() {
		if mtpEmbDone != nil {
			<-mtpEmbDone
		}
	}()
	var hcFusedDone bool
	r.pendingSem, r.prevPreHalfFreeSem, r.lastMoEHalf, hcFusedDone, err = e.runPrefillMoELayer(r.ps, prefillMoEArgs{
		l: l, T: r.T, compressDmQ16: useQ16FFN, fusedHC: r.buildLayerFusedHC(l),
		shExpWaitSem: shExpSig, preHalf: preHalf, preSlots: preSlots, preSlotByID: preSlotByID,
	})
	r.prevLayerFusedHC = hcFusedDone
	if err != nil {
		return fmt.Errorf("layer %d MoE: %w", l, err)
	}
	return r.submitDeferredSealQ2(deferredSealQ2CB)
}

func (r *prefillChunkRun) finalizeOutput() ([]float32, error) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	r.st.Pos += r.T
	if r.prof != nil {
		r.t0 = time.Now()
	}
	fusedMTP := r.needMTP && r.T > 1 && e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0 && e.mtp.preFcNormEmbGPU != 0 && ps.pMTPEmbNormF16 != nil && (r.T-1) <= ws.MaxTokens()
	if !r.computeLastLogits && !r.needMTP && r.pendingSem > 0 {
		if err := e.hsaCtx.WaitTimeline(e.semGPU, r.pendingSem, math.MaxUint64); err != nil {
			return nil, err
		}
		r.pendingSem = 0
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
	}
	if r.computeLastLogits || r.needMTP {
		if err := r.runLMHeadAndMTP(fusedMTP); err != nil {
			return nil, err
		}
	}
	if e.kvQuant.IsSealKV() {
		if err := e.waitKVPrefetch(); err != nil {
			return nil, err
		}
		e.sealStageActive = false
	}
	if r.prof != nil {
		r.prof.LMHeadMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	if !r.computeLastLogits {
		return nil, nil
	}
	out := make([]float32, cfg.VocabSize)
	copy(out, e.hLogits[:cfg.VocabSize])
	return out, nil
}

func (r *prefillChunkRun) recordLMHeadWithMTP(fusedMTP bool) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	fl := uint32(1)
	var normWAddr, xnOutAddr, espAddr uint64
	var espSc float32
	if fusedMTP {
		fl |= 2 | 64
		normWAddr, xnOutAddr = e.mtp.preFcNormHidGPU, ws.Buf10K.Addr
	}
	if r.espOn && e.espLoaded && e.espDirs[cfg.BlockCount-1] != 0 {
		espAddr, espSc = e.espDirs[cfg.BlockCount-1], e.espScales[cfg.BlockCount-1]
		fl |= 32
		if e.espModeAdd {
			fl |= 128
		}
	}
	pcFl := isa.PrefillHCWriteNormPushConst{
		RFullAddr: ws.RFull.Addr, PrevOutAddr: ws.PrevOut.Addr, PrevInjAddr: ws.PrevInj.Addr,
		NormWAddr: normWAddr, XNOutAddr: xnOutAddr, ESPDirAddr: espAddr, ESPScale: espSc, T: uint32(r.T), Flags: fl,
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFl), uint64(uint32(unsafe.Sizeof(pcFl))), hsa.D3(uint32(r.T), 1, 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	lastRByteOff := uint64(r.T-1) * uint64(cfg.HCD) * 4
	e.cmdCopyBytes(e.cbA, ws.RFull.Addr+lastRByteOff, e.scRHost.Addr, uint64(cfg.HCD*4))
	if r.computeLastLogits {
		e.cmdCopyBytes(e.cbA, ws.RFull.Addr+lastRByteOff, e.scR.Addr, uint64(cfg.HCD*4))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		e.recordHCReadBatch(e.cbA, hcReadBatchArgs{T: 1, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, espLayer: -1})
		e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, e.scLogits.Addr, 1)
	}
	if fusedMTP {
		if e.GPUProf != nil {
			e.GPUProf.SetScope("Prefill/MTPKV", -1)
		}
		e.recordMTPKVPrefillBody(e.cbA, ps, mtpPrefillBodyArgs{subN: r.T - 1, startPos: r.basePos, useGPUIQ4XS: true, hidAlreadyNormed: true})
	}
}

func (r *prefillChunkRun) recordLMHeadNoMTP() {
	e := r.e
	ws := r.ps.ws
	cfg := &e.Cfg
	switch {
	case !r.espOn || !e.espLoaded:
		e.hESPFlag[0] = 0
	case e.espModeAdd:
		e.hESPFlag[0] = 2
	default:
		e.hESPFlag[0] = 1
	}
	e.cmdCopyBytes(e.cbA, ws.RFull.Addr+uint64(r.T-1)*uint64(cfg.HCD)*4, e.scR.Addr, uint64(cfg.HCD*4))
	e.cmdCopyBytes(e.cbA, ws.PrevOut.Addr+uint64(r.T-1)*uint64(cfg.D)*4, e.scPrevOut.Addr, uint64(cfg.D*4))
	e.cmdCopyBytes(e.cbA, ws.PrevInj.Addr+uint64(r.T-1)*4*4, e.scPrevInj.Addr, 16)
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	e.recordHCReadBatch(e.cbA, hcReadBatchArgs{T: 1, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, hasPrev: 1, espLayer: cfg.BlockCount - 1})
	e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, cfg.HCD)
	e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, e.scLogits.Addr, 1)
}

func (r *prefillChunkRun) runLMHeadAndMTP(fusedMTP bool) error {
	e := r.e
	ws := r.ps.ws
	cfg := &e.Cfg
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/LMHead", -1)
	}
	if r.needMTP {
		r.recordLMHeadWithMTP(fusedMTP)
	} else {
		r.recordLMHeadNoMTP()
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := r.submitWaitCBA(); err != nil {
		return err
	}
	if r.needMTP && fusedMTP {
		if e.mtp.idxQKProj.bda != 0 {
			e.mtp.recordIdxKFlat(r.basePos, ws.HHostIdxK[:(r.T-1)*cfg.IdxKeyDim], r.T-1)
		}
		e.mtp.kvPos = r.basePos + (r.T - 1)
	} else if r.needMTP && r.T > 1 {
		var nextLastR [10240]float32
		copy(nextLastR[:cfg.HCD], e.hR[:cfg.HCD])
		if err := e.populateMTPKVPrefill(r.ps, r.tokens[1:], r.basePos); err != nil {
			return fmt.Errorf("populateMTPKVPrefill: %w", err)
		}
		copy(r.st.LastR[:cfg.HCD], nextLastR[:cfg.HCD])
		return nil
	}
	copy(r.st.LastR[:cfg.HCD], e.hR[:cfg.HCD])
	return nil
}

func (r *prefillChunkRun) preallocQSAS8Pools() error {
	e := r.e
	cfg := &e.Cfg
	totalBChunk := (r.basePos + r.T) / cfg.CompressRatio
	if !e.optInFast || (r.basePos+r.T) <= (cfg.IdxTopK+cfg.CompressRatio-1) || r.basePos%cfg.CompressRatio != 0 || totalBChunk <= 0 {
		return nil
	}
	if err := e.ensureQSAScoreBuffersWithBudget(r.st, r.ps.ws, totalBChunk); err != nil {
		return err
	}
	for ql := 0; ql < cfg.BlockCount && ql < len(r.st.idxPoolS8Buf); ql++ {
		if e.layers[ql].isQSA && e.layers[ql].idxKNormGPU != 0 && e.layers[ql].idxQNormGPU != 0 && (r.st.idxPoolS8Buf[ql] == nil || r.st.idxPoolS8Cap[ql] < totalBChunk) {
			_ = e.ensureSessionIdxPoolS8(r.st, ql, totalBChunk)
		}
	}
	return nil
}

func (e *Engine) prefillSingleChunk(ps *prefillState, st *SessionState, a prefillSingleChunkArgs) ([]float32, error) {
	cfg := &e.Cfg
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	r := &prefillChunkRun{
		e: e, ps: ps, st: st, tokens: a.tokens, computeLastLogits: a.computeLastLogits, espOn: a.espOn,
		T: len(a.tokens), basePos: st.Pos, oldTokLen: len(st.Tokens), embRB: embRB, prof: e.ProfilePrefill,
		needMTP: e.mtp != nil && !e.disableSpeculative, onPLEConsumed: a.onPLEConsumed,
		lastMoEHalf: 1, canSingleFlush: e.prefillCanSingleFlush(ps.ws, len(a.tokens)),
	}
	st.Tokens = append(st.Tokens, a.tokens...)
	if r.prof != nil {
		r.prof.Chunks++
		r.prof.Tokens += r.T
		r.t0 = time.Now()
	}
	if r.needMTP && r.basePos > 0 && len(st.LastR) >= cfg.HCD {
		_ = e.mtp.PopulateKV(a.tokens[0], st.LastR[:cfg.HCD], r.basePos-1)
	}
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		r.pleCh = a.prefetchedPLE
		if r.pleCh == nil {
			r.pleCh = e.startPLECompactRead(st.Tokens, r.oldTokLen, r.T)
		}
		defer func() {
			if r.pleCh != nil {
				res := <-r.pleCh
				res.release()
			}
		}()
	}
	embSig, err := r.stageAndUploadEmbeddings()
	if err != nil {
		return nil, err
	}
	r.pendingSem, r.prevPreHalfFreeSem = embSig, embSig
	defer r.idxSyncWG.Wait()
	defer func() { _ = e.waitKVPrefetch() }()
	if err := r.preallocQSAS8Pools(); err != nil {
		return nil, err
	}
	for l := 0; l < cfg.BlockCount; l++ {
		if err := r.runLayer(l); err != nil {
			return nil, err
		}
	}
	return r.finalizeOutput()
}
