package engine

import (
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// DecodeProfile accumulates per-stage wall milliseconds when attached to Engine.ProfileDecode.
type DecodeProfile struct {
	Steps           int
	Tokens          int
	EmbMS           float64
	PLEMS           float64
	GDNPartAMS      float64
	QSAPart1MS      float64
	QSAIdxMS        float64
	QSAIdxPrepMS    float64
	QSAIdxScoMS     float64
	QSAIdxTopKMS    float64
	QSAIdxSelMS     float64
	QSAPart2MS      float64
	RouterMS        float64
	MoEWallMS       float64
	CPUMissMS       float64
	LMHeadMS        float64
	LogitsCopyMS    float64
	CommitMS        float64
	AdaptSwapMS     float64
	VerifyMS        float64
	MTPDraftMS      float64
	MTPDraftCalls   int
	MTPActiveSteps  int
	MTPGPUExecSteps int
	MTPPopKVMS      float64
	DraftHostMS     float64
	DraftInitMS     float64
	Long1CBHits     int
	WideT9PlusCalls int
	KVPageHits      int64
	KVPageMisses    int64
	KVPrepMS        float64
}

func cpuBatchDims(T, nHeads, keyDim, nBlocks int) cpuexec.QSAIndexDims {
	return cpuexec.QSAIndexDims{BatchT: T, NHeads: nHeads, KeyDim: keyDim, NBlocks: nBlocks}
}

func topKArgs(stride, topK, batchT int) cpuexec.TopKBatchArgs {
	return cpuexec.TopKBatchArgs{ScoreStride: stride, TopK: topK, BatchT: batchT}
}

func (e *Engine) initShard2ExpertRaw() {
	e.shard2ExpRaw = make([]struct {
		gRaw, uRaw, dRaw []byte
		gSz, uSz, dSz    uint64
	}, e.Cfg.BlockCount)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		gTi := e.shard2.TensorMap[p+"ffn_gate_exps.weight"]
		uTi := e.shard2.TensorMap[p+"ffn_up_exps.weight"]
		dTi := e.shard2.TensorMap[p+"ffn_down_exps.weight"]
		if gTi == nil || uTi == nil || dTi == nil {
			continue
		}
		gRaw, _ := e.shard2.RawBytes(gTi)
		uRaw, _ := e.shard2.RawBytes(uTi)
		dRaw, _ := e.shard2.RawBytes(dTi)
		e.shard2ExpRaw[l].gRaw = gRaw
		e.shard2ExpRaw[l].uRaw = uRaw
		e.shard2ExpRaw[l].dRaw = dRaw
		e.shard2ExpRaw[l].gSz = gTi.SizeBytes / uint64(e.Cfg.ExpertCount)
		e.shard2ExpRaw[l].uSz = uTi.SizeBytes / uint64(e.Cfg.ExpertCount)
		e.shard2ExpRaw[l].dSz = dTi.SizeBytes / uint64(e.Cfg.ExpertCount)
	}
}

func (e *Engine) shard2ExpertPtrs(layer int, eid uint64) (unsafe.Pointer, unsafe.Pointer, unsafe.Pointer) {
	if layer < 0 || layer >= len(e.shard2ExpRaw) {
		return nil, nil, nil
	}
	lr := &e.shard2ExpRaw[layer]
	if len(lr.gRaw) == 0 {
		return nil, nil, nil
	}
	return unsafe.Pointer(&lr.gRaw[eid*lr.gSz]), unsafe.Pointer(&lr.uRaw[eid*lr.uSz]), unsafe.Pointer(&lr.dRaw[eid*lr.dSz])
}

type forwardBatchArgs struct {
	tokens        []int32
	computeLogits bool
	espOn         bool
	commit        bool
	greedyArgmax  bool
	gpuSample     bool
	borrowLogits  bool
	outTopIDs     []int32
}

type forwardBatchState struct {
	e                   *Engine
	st                  *SessionState
	args                forwardBatchArgs
	T                   int
	basePos             int
	oldTokLen           int
	prof                *DecodeProfile
	t0                  time.Time
	pleMisses           plecache.PLESetMisses
	pleDone             chan struct{}
	pleErr              error
	batchPos3DAddr      uint64
	hasPrev             uint32
	pendingCPUMiss      bool
	skipNextPartA       bool
	megaInFlightSig     uint64
	megaChainWait       uint64
	cbPair              [2]*hsa.PM4Recorder
	cbSig               [2]uint64
	cbSlot              int
	useMega             bool
	usePreRec           bool
	layerGPUIdxPrepared bool
}

func (s *forwardBatchState) acquireCB() (*hsa.PM4Recorder, int, error) {
	slot := s.cbSlot
	if s.cbSig[slot] != 0 {
		if err := s.e.hsaCtx.WaitTimeline(s.e.semGPU, s.cbSig[slot], math.MaxUint64); err != nil {
			return nil, 0, err
		}
		s.cbSig[slot] = 0
	}
	s.cbSlot = 1 - slot
	return s.cbPair[slot], slot, nil
}

func (s *forwardBatchState) finishPLEMisses() error {
	if s.pleDone == nil {
		return nil
	}
	var tJoin time.Time
	if s.prof != nil {
		tJoin = time.Now()
	}
	<-s.pleDone
	s.pleDone = nil
	if s.pleErr != nil {
		return s.pleErr
	}
	errDQ := s.e.dequantPLEMissedSets(&s.pleMisses, s.e.pleMissScratch)
	if s.prof != nil {
		s.prof.PLEMS += float64(time.Since(tJoin).Microseconds()) / 1000.0
	}
	return errDQ
}

func (s *forwardBatchState) startPLEBatchRead() error {
	e := s.e
	cfg := &e.Cfg
	if cfg.PLELayer >= cfg.BlockCount || !e.layers[cfg.PLELayer].hasPLE {
		return nil
	}
	var tPLESync time.Time
	if s.prof != nil {
		tPLESync = time.Now()
	}
	var keys2Buf, keys3Buf [MaxBatchT]uint64
	for t := range s.T {
		keys2Buf[t], keys3Buf[t] = e.pleHashKeys(s.st.Tokens, s.oldTokLen+t)
	}
	var allHit bool
	var errPLE error
	s.pleMisses, allHit, errPLE = e.pleReader.TryReadSetsDirect(keys2Buf[:s.T], keys3Buf[:s.T], e.dequantPLESetToEmb)
	if errPLE != nil {
		return errPLE
	}
	if !allHit {
		needBytes := (s.pleMisses.NMiss2 + s.pleMisses.NMiss3) * 8 * int(e.pleRowBytes)
		if len(e.pleMissScratch) < needBytes {
			e.pleMissScratch = make([]byte, MaxBatchT*16*int(e.pleRowBytes))
		}
		missArg := s.pleMisses
		s.pleDone = make(chan struct{})
		go func() {
			s.pleErr = e.pleReader.ReadMissedSets(&missArg, cfg.PLEHeadSizes, cfg.PLEHeadOffsets, e.pleMissScratch)
			close(s.pleDone)
		}()
	}
	if s.prof != nil {
		s.prof.PLEMS += float64(time.Since(tPLESync).Microseconds()) / 1000.0
	}
	return nil
}

func (s *forwardBatchState) encodeBatchEmbeddings() error {
	e := s.e
	cfg := &e.Cfg
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	var emb [2560]float32
	for t := range s.T {
		if imgVec := s.st.activeImgEmbeds[s.basePos+t]; imgVec != nil {
			copy(emb[:], imgVec)
		} else {
			embOff := uint64(s.args.tokens[t]) * embRB
			if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
				return err
			}
		}
		tBase := t * cfg.HCD
		for c := 0; c < cfg.HC; c++ {
			copy(e.hR[tBase+c*cfg.D:tBase+(c+1)*cfg.D], emb[:])
		}
	}
	if len(s.st.activePos3D) > 0 || s.st.MRoPEDelta != 0 {
		for t := range s.T {
			p3 := s.st.ropePos3D(s.basePos + t)
			e.hPos3D[t*3+0], e.hPos3D[t*3+1], e.hPos3D[t*3+2] = p3[0], p3[1], p3[2]
		}
		s.batchPos3DAddr = e.scPos3D.Addr
	}
	if s.prof != nil {
		s.prof.EmbMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	return nil
}

func (s *forwardBatchState) updateESPFlag() {
	e := s.e
	switch {
	case !s.args.espOn || !e.espLoaded:
		e.hESPFlag[0] = 0
	case e.espModeAdd:
		e.hESPFlag[0] = 2
	default:
		e.hESPFlag[0] = 1
	}
}

func (s *forwardBatchState) runLayerPartA(gl *gpuLayer, l int) (bool, error) {
	if gl.hasPLE {
		if err := s.runPLELayerStep(gl, l); err != nil {
			return false, err
		}
	}
	if gl.isQSA {
		return s.runQSALayerStep(l)
	}
	if s.prof != nil {
		s.t0 = time.Now()
	}
	if s.useMega {
		return true, s.runGDNMegaStep(l)
	}
	return false, s.runGDNClassicStep(l)
}

func (s *forwardBatchState) runLayerLoop() error {
	for l := 0; l < s.e.Cfg.BlockCount; l++ {
		gl := &s.e.layers[l]
		if s.skipNextPartA {
			s.skipNextPartA = false
		} else {
			done, err := s.runLayerPartA(gl, l)
			if err != nil {
				return err
			}
			if done {
				continue
			}
		}
		skip, err := s.runNonMegaMoELayer(gl, l)
		if err != nil {
			return err
		}
		s.skipNextPartA = skip
	}
	return nil
}

// ForwardBatch executes T tokens (1 <= T <= MaxBatchT) through all 48 layers in ONE Phase-4 optimized batched pass!
// If commit == true, recurrent/conv/KV/PLE states are committed immediately (used for T=1 decode and prompt prefill).
// If commit == false (speculative verify window), states are held tentatively until CommitBatch(st, acceptedK) is called.
// Returns flat logits [T * VocabSize] if computeLogits == true, and populates st.LastR[:T*HCD] with layer-47 final R!
func (e *Engine) ForwardBatch(st *SessionState, tokens []int32, computeLogits, espOn, commit bool) ([]float32, error) {
	return e.forwardBatchCore(st, forwardBatchArgs{tokens: tokens, computeLogits: computeLogits, espOn: espOn, commit: commit})
}

func (s *forwardBatchState) prepareBatchExecution() error {
	e := s.e
	cfg := &e.Cfg
	s.st.Tokens = append(s.st.Tokens, s.args.tokens...)
	s.updateESPFlag()
	if !s.args.commit {
		s.st.pendingT, s.st.pendingOldPos, s.st.pendingOldTokLen = s.T, s.basePos, s.oldTokLen
		for l := 0; l < cfg.BlockCount; l++ {
			if e.layers[l].isQSA {
				s.st.pendingIdxKLen[l] = s.st.idxKRaw[l].Len()
				s.st.pendingIdxPoolLen[l] = len(s.st.idxPooled[l])
			}
		}
	}
	if s.prof != nil {
		s.prof.Steps++
		s.prof.Tokens += s.T
		s.t0 = time.Now()
	}
	if err := s.startPLEBatchRead(); err != nil {
		return err
	}
	if err := s.encodeBatchEmbeddings(); err != nil {
		return err
	}
	s.useMega = e.mega != nil && !e.disableMegakernel && s.st == e.activeSession && s.T <= MaxBatchT
	e.flushExpTableDirty()
	s.usePreRec = s.st == e.activeSession && ((s.T == 1) == s.args.commit) && e.GPUProf == nil && (s.T <= 5 || s.useMega)
	if s.usePreRec && s.useMega && !e.mega.preRecRecorded[s.T-1] {
		if err := e.ensurePreRecGDN(s.st, s.T); err != nil {
			s.usePreRec = false
		}
	}
	if e.pendingCommitSig != 0 {
		if s.useMega {
			s.megaChainWait = e.pendingCommitSig
			e.pendingCommitSig = 0
		} else if err := e.waitPendingCommit(); err != nil {
			return err
		}
	}
	if s.prof != nil && s.T >= 9 {
		s.prof.WideT9PlusCalls++
	}
	return nil
}

func (s *forwardBatchState) drainBatchAndAdvance() error {
	e := s.e
	for slot := range 2 {
		if s.cbSig[slot] != 0 {
			if err := e.hsaCtx.WaitTimeline(e.semGPU, s.cbSig[slot], math.MaxUint64); err != nil {
				return err
			}
			s.cbSig[slot] = 0
		}
	}
	if s.layerGPUIdxPrepared {
		e.scheduleAsyncKVPromote(s.st, s.basePos, s.T, s.prof)
	}
	if s.args.commit {
		s.st.Pos += s.T
		if e.adapt != nil {
			e.adapt.StepWindow(e)
			e.Metrics.AdaptSwaps.Store(e.adapt.TotalSwaps())
		}
	}
	return nil
}

func (s *forwardBatchState) canUseFastChain47() (bool, bool) {
	e := s.e
	cfg := &e.Cfg
	shortCtxAll := (s.basePos + s.T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
	useSingleCB := len(e.ramSegs) > 0 && s.T <= MaxBatchT
	longCtxGPU1CB := !shortCtxAll && e.gpuDecodeIdxEnabled() && useSingleCB
	kvOK := e.kvQuant == KVQuantINT8 || (e.kvQuant.IsSealKV() && useSingleCB)
	eligible := s.useMega && s.usePreRec && (shortCtxAll || longCtxGPU1CB) && s.batchPos3DAddr == 0 && kvOK && s.args.computeLogits
	return eligible, shortCtxAll
}

func (e *Engine) forwardBatchCore(st *SessionState, args forwardBatchArgs) ([]float32, error) {
	T := len(args.tokens)
	if T < 1 || T > MaxBatchT {
		return nil, fmt.Errorf("ForwardBatch: invalid batch size T=%d (must be 1..%d)", T, MaxBatchT)
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	if e.pfAutoSpilledSegs > 0 || e.kvPfStageK != nil {
		e.reclaimAutoSpilledPrefillVRAMForSession(st, st.Pos)
	}
	s := &forwardBatchState{
		e: e, st: st, args: args, T: T, basePos: st.Pos, oldTokLen: len(st.Tokens), prof: e.ProfileDecode,
		cbPair: [2]*hsa.PM4Recorder{e.cbA, e.cbB},
	}
	defer func() {
		if s.pleDone != nil {
			<-s.pleDone
		}
	}()
	if err := s.prepareBatchExecution(); err != nil {
		return nil, err
	}
	if eligible, shortCtxAll := s.canUseFastChain47(); eligible {
		handled, out, err := s.tryFastChain47(shortCtxAll, len(e.ramSegs) > 0 && T <= MaxBatchT)
		if err != nil || handled {
			return out, err
		}
	}
	if err := s.runLayerLoop(); err != nil {
		return nil, err
	}
	if err := s.drainBatchAndAdvance(); err != nil {
		return nil, err
	}
	return s.finalizeForwardBatchOutput()
}

// dequantPLESetToEmb dequantizes one 8-row PLE set (either 2-gram heads 0..7 or 3-gram heads 8..15)
// directly from rawSet (slab slice or O_DIRECT miss buffer) into e.hPLEEmb for the first matching token
// and copies the decoded 1,280 floats to any duplicate tokens sharing the same n-gram set in the batch.
func (e *Engine) dequantPLESetToEmb(is3g bool, uniqIdx int, rawSet []byte, tokMap []int) error {
	rb := int(e.pleRowBytes)
	headBase := 0
	if is3g {
		headBase = 8 * 160
	}
	firstTok := -1
	for t, u := range tokMap {
		if u != uniqIdx {
			continue
		}
		dstBase := t*e.Cfg.D + headBase
		if firstTok < 0 {
			firstTok = t
			for h := range 8 {
				if err := quant.DequantizeRow(e.pleType, rawSet[h*rb:(h+1)*rb], e.hPLEEmb[dstBase+h*160:dstBase+(h+1)*160]); err != nil {
					return err
				}
			}
		} else {
			srcBase := firstTok*e.Cfg.D + headBase
			copy(e.hPLEEmb[dstBase:dstBase+8*160], e.hPLEEmb[srcBase:srcBase+8*160])
		}
	}
	return nil
}

func (e *Engine) dequantPLEMissedSets(m *plecache.PLESetMisses, missRaw []byte) error {
	sb := int(e.pleRowBytes) * 8
	map2 := m.Map2[:m.T]
	map3 := m.Map3[:m.T]
	off := 0
	for i := 0; i < m.NMiss2; i++ {
		if err := e.dequantPLESetToEmb(false, m.Miss2[i], missRaw[off:off+sb], map2); err != nil {
			return err
		}
		off += sb
	}
	for i := 0; i < m.NMiss3; i++ {
		if err := e.dequantPLESetToEmb(true, m.Miss3[i], missRaw[off:off+sb], map3); err != nil {
			return err
		}
		off += sb
	}
	return nil
}

func (e *Engine) truncateSessionQSAForCommit(st *SessionState, newNKV int) {
	cfg := &e.Cfg
	newPools := newNKV / cfg.CompressRatio
	for l := 0; l < cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		st.idxKRaw[l].Truncate(newNKV)
		st.idxKRaw[l].PrunePooled(newNKV, cfg.CompressRatio, false)
		if len(st.idxPooled[l]) > newPools*cfg.IdxKeyDim {
			st.idxPooled[l] = st.idxPooled[l][:newPools*cfg.IdxKeyDim]
		}
		if len(st.idxPooledS8[l]) > newPools*cfg.IdxKeyDim {
			st.idxPooledS8[l] = st.idxPooledS8[l][:newPools*cfg.IdxKeyDim]
		}
		if len(st.idxPooledSc[l]) > newPools {
			st.idxPooledSc[l] = st.idxPooledSc[l][:newPools]
		}
	}
}

func (e *Engine) recordCommitCB(st *SessionState, acceptedK int) (*hsa.PM4Recorder, error) {
	if e.useDGCCommit() {
		e.ensureDGCCommitSession(st)
		e.dgcCommit.patchCommitK(uint32(acceptedK))
		return e.dgcCommit.cbCommitDGC, nil
	}
	cfg := &e.Cfg
	e.hsaCtx.BeginCmd(e.cbCommit)
	pcPLE := isa.PLEBatchPushConst{
		HistAddr: st.pleConvHistBuf.Addr, PendingAddr: st.plePendingBuf.Addr,
		BatchT: uint32(acceptedK),
	}
	_ = e.hsaCtx.RecordDispatch(e.cbCommit, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
	for l := 0; l < cfg.BlockCount; l++ {
		gIdx := e.gdnLayerIdx[l]
		if gIdx < 0 {
			continue
		}
		pcConv := isa.GDNConvBatchPushConst{
			QKVInAddr: e.scGDNQKV[gIdx].Addr, HistAddr: st.gdnHistBufs[l].Addr,
			Channels: uint32(cfg.HCD), BatchT: uint32(acceptedK),
		}
		_ = e.hsaCtx.RecordDispatch(e.cbCommit, e.pipeGDNConvCom, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		var pcCom struct {
			StateAddr uint64
			LogAddr   uint64
			AcceptedK uint32
			Pad       uint32
		}
		pcCom.StateAddr = st.gdnStateBufs[l].Addr
		pcCom.LogAddr = e.scGDNLog[gIdx].Addr
		pcCom.AcceptedK = uint32(acceptedK)
		_ = e.hsaCtx.RecordDispatch(e.cbCommit, e.pipeGDNStateCom, unsafe.Pointer(&pcCom), uint64(24), hsa.D3(uint32(cfg.SSMTimeRank), 4, 1))
	}
	if err := e.hsaCtx.EndCmd(e.cbCommit); err != nil {
		return nil, err
	}
	return e.cbCommit, nil
}

// CommitBatch finalizes exact bit-identical recurrent, conv, PLE, and Indexer state for acceptedK in [1..pendingT]
// after a tentative ForwardBatch(..., commit=false) speculative verify window!
func (e *Engine) CommitBatch(st *SessionState, acceptedK int) error {
	if st.pendingT <= 0 {
		return nil
	}
	tCom := time.Now()
	if acceptedK < 1 || acceptedK > st.pendingT {
		return fmt.Errorf("CommitBatch: invalid acceptedK=%d for pendingT=%d", acceptedK, st.pendingT)
	}
	st.Pos = st.pendingOldPos + acceptedK
	st.Tokens = st.Tokens[:st.pendingOldTokLen+acceptedK]
	e.truncateSessionQSAForCommit(st, st.Pos)

	if e.commitCBSig != 0 {
		if err := e.hsaCtx.WaitTimeline(e.semGPU, e.commitCBSig, math.MaxUint64); err != nil {
			return err
		}
		e.commitCBSig, e.pendingCommitSig = 0, 0
	}
	commitCB, err := e.recordCommitCB(st, acceptedK)
	if err != nil {
		return err
	}
	e.semSeq++
	commitSig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(e.commitQueue, commitCB, nil, 0, e.semGPU, commitSig); err != nil {
		return err
	}
	e.pendingCommitSig, e.commitCBSig = commitSig, commitSig
	if e.ProfileDecode != nil {
		e.ProfileDecode.CommitMS += float64(time.Since(tCom).Microseconds()) / 1000.0
	}
	st.pendingT = 0
	if e.adapt != nil {
		tAd := time.Now()
		e.adapt.StepWindow(e)
		e.Metrics.AdaptSwaps.Store(e.adapt.TotalSwaps())
		if e.ProfileDecode != nil {
			e.ProfileDecode.AdaptSwapMS += float64(time.Since(tAd).Microseconds()) / 1000.0
		}
	}
	return nil
}

// ForwardToken executes one complete 48-layer forward step using Phase 4 optimized pipelines.
func (e *Engine) ForwardToken(st *SessionState, tokenID int32, computeLogits, espOn bool) ([]float32, error) {
	return e.ForwardBatch(st, []int32{tokenID}, computeLogits, espOn, true)
}
